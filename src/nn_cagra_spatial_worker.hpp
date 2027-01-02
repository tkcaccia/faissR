// SPDX-License-Identifier: MIT
#ifndef FAISSR_NN_CAGRA_SPATIAL_WORKER_HPP
#define FAISSR_NN_CAGRA_SPATIAL_WORKER_HPP

#include "nn_cagra_spatial_schedule.hpp"
#include "nn_cagra_distribution.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <utility>

namespace faissr {

// All fields must be copied from the R objects on the calling thread.
// The caller owns the fresh scratch directory and the final ordered merge.
struct SpatialSource {
  std::string path, scratch;
  std::uint64_t offset;
  float scale;
};

inline std::string spatial_stream(const SpatialSource& input, int group,
                                  bool extra) {
  const auto name = "candidates-" + std::to_string(group + 1) +
                    (extra ? "-other.bin" : "-primary.bin");
  return (std::filesystem::path(input.scratch) / name).string();
}

inline void spatial_read_ids(const SpatialSource& input, int index,
    int rows, int n, int* ids) {
  if (!rows) return;
  const auto path = std::filesystem::path(input.scratch) /
                    ("partition-" + std::to_string(index) + ".u32");
  static_assert(sizeof(int) == sizeof(std::uint32_t));
  if (std::filesystem::file_size(path) != 4ULL * rows)
    throw std::runtime_error("Spatial CAGRA membership size changed");
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(ids), 4LL * rows) ||
      ids[0] < 1 || ids[rows - 1] > n ||
      std::adjacent_find(ids, ids + rows, std::greater_equal<int>()) !=
        ids + rows)
    throw std::runtime_error("Invalid spatial CAGRA membership");
}

struct SpatialWriteTimes {
  double wait_seconds = 0, pack_seconds = 0, write_seconds = 0;
};

// Only the Linux compact cuVS build uses this writer. Each file is new
// scratch, and every rank owns fixed disjoint byte ranges in it.
class SpatialCandidateFile {
  int fd = -1;

 public:
  SpatialCandidateFile() = default;
  SpatialCandidateFile(const SpatialCandidateFile&) = delete;
  SpatialCandidateFile& operator=(const SpatialCandidateFile&) = delete;
  ~SpatialCandidateFile() { if (fd >= 0) ::close(fd); }

  void create(const std::string& path) {
    fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0)
      throw std::runtime_error("Cannot create fresh spatial CAGRA results");
  }

  void write(const std::uint32_t* data, std::size_t bytes,
             std::int64_t offset) const {
    static_assert(sizeof(off_t) >= 8, "Spatial CAGRA needs 64-bit offsets");
    auto* p = reinterpret_cast<const char*>(data);
    while (bytes) {
      const auto n = ::pwrite(fd, p, bytes, offset);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0)
        throw std::runtime_error("Cannot save spatial CAGRA result");
      p += n;
      bytes -= n;
      offset += n;
    }
  }

  void finish() {
    if (::close(std::exchange(fd, -1)) != 0)
      throw std::runtime_error("Cannot finish spatial results");
  }
};

inline CompactCagraStats spatial_group_fit(const SpatialSchedule& schedule,
    const SpatialSource& input, int group, int threads,
    const std::function<void()>& interrupt,
    const std::vector<int>& devices = {},
    SpatialWriteTimes* timing = nullptr) {
  const auto& b = schedule.budget;
  const auto& g = schedule.groups.at(group);
  const int n = g.queries();
  if (threads < 1 || threads > b.workers ||
      !std::isfinite(input.scale) || input.scale <= 0)
    throw std::invalid_argument("Invalid spatial CAGRA worker settings");
  std::vector<int> view(n);
  spatial_read_ids(input, g.logical, g.primary, b.rows, view.data());
  spatial_read_ids(input, g.logical + schedule.partitions, g.extras,
    b.rows, view.data() + g.primary);
  int p = 0;
  for (int q = g.primary; q < n && p < g.primary; ++q) {
    while (p < g.primary && view[p] < view[q]) ++p;
    if (p < g.primary && view[p] == view[q])
      throw std::runtime_error("Overlapping primary and extra memberships");
  }
  // The compact kernel indexes the prefix. Rotate the ordered primary IDs
  // so every tile keeps self suppression and owner recovery in local IDs.
  // Every admitted query visits every tile of its original partition.
  std::rotate(view.begin(), view.begin() + g.offset, view.begin() + g.primary);
  const int tail = g.primary - g.offset;
  std::vector<CompactQueryWindow> windows{{0, tail}};
  if (g.offset) windows.push_back({tail, g.offset});
  if (g.extras) windows.push_back({g.primary, g.extras});
  const int width = 2 * b.k + 1;
  const int copies = b.replicas;
  if ((copies > 1 || !devices.empty()) && int(devices.size()) != copies)
    throw std::invalid_argument("Invalid spatial CAGRA query team");
  SpatialCandidateFile streams[2];
  for (int i = 0; i < 1 + (g.extras > 0); ++i)
    streams[i].create(spatial_stream(input, group, i != 0));

  // The planner reserves one output batch per card before forming teams.
  // Reuse it across all three windows. Only the owner changes range.next.
  struct Writer {
    std::mutex lock;
    std::vector<std::uint32_t> records;
    SpatialWriteTimes elapsed;
  };
  std::vector<Writer> writers(copies);
  for (auto& w : writers)
    w.records.resize(std::size_t(b.batch) * width);
  struct Range { int first, end, rank, next; };
  std::vector<Range> ranges;
  for (const auto& window : windows) {
    const int parts = std::min(copies, window.rows);
    for (int r = 0; r < parts; ++r) {
      const auto q = cagra_query_range(window.rows, g.plan.batch_rows,
                                       parts, r);
      const int start = window.first + q.first;
      ranges.push_back({start, start + q.rows, r, start});
    }
  }
  const auto emit = [&](int first, int count, const std::uint32_t* ids,
                        const float* scores) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const bool extra = first >= g.primary;
    auto range = std::find_if(ranges.begin(), ranges.end(),
      [first](const auto& r) { return r.first <= first && first < r.end; });
    if (range == ranges.end() || count < 1 || count > b.batch ||
        count > range->end - first)
      throw std::runtime_error("Invalid spatial CAGRA batch range");
    auto& w = writers[range->rank];
    std::lock_guard<std::mutex> guard(w.lock);
    const auto packing = Clock::now();
    if (first != range->next)
      throw std::runtime_error("Out-of-order spatial CAGRA batch");
    for (int i = 0; i < count; ++i) {
      auto* dest = w.records.data() + std::size_t(i) * width;
      dest[0] = view[first + i];
      for (int j = 0; j < b.k; ++j) {
        const auto at = i * b.k + j;
        const auto id = ids[at];
        if (!id || id > static_cast<unsigned>(g.references) ||
            view[id - 1] == view[first + i] || !std::isfinite(scores[at]) ||
            scores[at] < 0)
          throw std::runtime_error("Invalid spatial CAGRA neighbor");
        dest[2 * j + 1] = view[id - 1];
        std::memcpy(dest + 2 * j + 2, scores + at, sizeof(float));
      }
    }
    const auto writing = Clock::now();
    const int pos = extra ? first - g.primary :
      (first < tail ? first + g.offset : first - tail);
    streams[extra].write(w.records.data(), 4ULL * count * width,
                         4LL * width * pos);
    range->next += count;
    using Seconds = std::chrono::duration<double>;
    w.elapsed.wait_seconds += Seconds(packing - start).count();
    w.elapsed.pack_seconds += Seconds(writing - packing).count();
    w.elapsed.write_seconds += Seconds(Clock::now() - writing).count();
  };
  const auto verify = [&](const CompactCagraPlan& plan) {
    if (plan.shard_sizes != g.plan.shard_sizes ||
        plan.planned_peak_device_bytes > b.device ||
        plan.planned_peak_host_build_bytes > b.host)
      throw std::runtime_error("Spatial CAGRA plan changed after admission");
  };
  auto result = compact_cagra_file_self(input.path, input.offset, n, b.columns,
    b.k, b.batch, g.plan.build_shard_rows_cap, threads, b.host, b.device,
    0, emit, interrupt, 0, verify, true, {true, g.plan.layout_budget_bytes},
    true, {0, g.references, input.scale, true, view.data(), b.rows, true,
           copies > 1 ? &devices : nullptr, g.primary},
    b.profile, windows);
  for (const auto& r : ranges)
    if (r.next != r.end)
      throw std::runtime_error("Incomplete spatial CAGRA group");
  if (result.cached_reference_bytes != 4ULL * g.references * b.columns)
    throw std::runtime_error("Spatial CAGRA cache mismatch");
  for (int i = 0; i < 1 + (g.extras > 0); ++i) streams[i].finish();
  if (timing) {
    *timing = {};
    for (const auto& w : writers) {
      timing->wait_seconds += w.elapsed.wait_seconds;
      timing->pack_seconds += w.elapsed.pack_seconds;
      timing->write_seconds += w.elapsed.write_seconds;
    }
  }
  return result;
}

}  // namespace faissr
#endif
