#ifndef FAISSR_NN_CAGRA_COMPACT_HPP
#define FAISSR_NN_CAGRA_COMPACT_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "nn_cagra_rerank.hpp"

namespace faissr {

struct CompactCagraProfile {
  int search_width = 4;
  int search_queue = 512;
  int nn_descent_iterations = 20;
  int search_candidates = 0;
  int rerank_shortlist = 0;
};

inline void compact_merge_shortlist(CompactNeighbor* kept, int capacity,
    const std::vector<CompactNeighbor>& incoming) {
  if (incoming.empty() || !(incoming.front() < kept[capacity - 1])) return;
  // Find how many existing entries survive in the sorted top-capacity list.
  int low = std::max(0, capacity - static_cast<int>(incoming.size()));
  int high = capacity;
  while (low < high) {
    const int old_rank = low + (high - low) / 2;
    const int new_rank = capacity - old_rank - 1;
    if (incoming[new_rank] < kept[old_rank]) high = old_rank;
    else low = old_rank + 1;
  }
  int old_count = low;
  int new_count = capacity - old_count;
  // Merge backwards so the remaining existing entries stay readable.
  for (int write = capacity; new_count > 0;) {
    --write;
    if (old_count > 0 && incoming[new_count - 1] < kept[old_count - 1])
      kept[write] = kept[--old_count];
    else
      kept[write] = incoming[--new_count];
  }
}

inline int compact_cagra_candidate_count(int k,
    const CompactCagraProfile& profile) {
  const int maximum = std::max(128, 2 * k + 1);
  const int candidates = profile.search_candidates == 0 ?
    maximum : profile.search_candidates;
  if (candidates <= k || candidates > maximum)
    throw std::runtime_error("Invalid compact CAGRA candidate count");
  return candidates;
}

struct CompactCagraPlan {
  int stride, batch_rows, candidates, shortlist, shards;
  double retained_device_bytes, planned_peak_device_bytes, host_input_and_batch_bytes;
  double build_bytes_per_row, planned_peak_host_build_bytes;
  int build_shard_rows_cap;
  std::vector<int> shard_sizes;
  std::uint64_t layout_budget_bytes;
};

struct CompactCagraLayout {
  bool progressive = false;
  std::uint64_t saved_budget_bytes = 0;
};

constexpr int compact_cagra_degree = 32;
constexpr double compact_mib = 1024.0 * 1024.0;
// cuVS estimates 13 * intermediate_degree + 912 host bytes per row.
// Reserve the two uint32 adjacency lists and allowance for allocator overhead.
constexpr int compact_nd_degree = 2 * compact_cagra_degree;
constexpr double compact_nd_host_bytes_per_row = 1.125 *
  (13.0 * compact_nd_degree + 912.0 +
    sizeof(std::uint32_t) * (compact_nd_degree + compact_cagra_degree));
constexpr int compact_input_tile_bytes = 16 * 1024 * 1024;
constexpr int compact_residual_tile_rows = 65536;
constexpr int compact_shard_view_bytes = 16;

inline int compact_input_tile_rows(int rows, int columns) {
  return std::min(rows, compact_input_tile_bytes / (4 * columns));
}

inline CompactCagraPlan compact_cagra_plan(int rows, int columns, int k,
    int batch_rows, int shard_rows_cap, double host_limit, double device_limit,
    double free_device_bytes, int locked_shards = 0, bool ordered_rerank = false,
    int threads = 1, CompactCagraLayout layout = {}, bool bounded_rerank = false,
    CompactCagraProfile profile = {}) {
  if (rows < 2 || columns < 1 || columns > 4096 || k < 1 || k >= rows ||
      k > 1023 || batch_rows < 1 || batch_rows > 4096 || shard_rows_cap < 1 ||
      !std::isfinite(host_limit) || host_limit <= 0 ||
      !std::isfinite(device_limit) || device_limit <= 0 ||
      !std::isfinite(free_device_bytes) || free_device_bytes <= 0 || locked_shards < 0 ||
      threads < 1 || (bounded_rerank && !ordered_rerank)) {
    throw std::runtime_error("Invalid compact CAGRA shape or memory limits");
  }
  const int stride = (columns + 15) / 16 * 16;
  const int batch = std::min(batch_rows, rows);
  const int default_candidates = std::max(128, 2 * k + 1);
  const int default_shortlist = std::max(192, default_candidates + k);
  const int candidates = compact_cagra_candidate_count(k, profile);
  const int shortlist = profile.rerank_shortlist == 0 ?
    default_shortlist : profile.rerank_shortlist;
  if (shortlist < candidates || shortlist > default_shortlist) {
    throw std::runtime_error("Invalid compact CAGRA candidate or shortlist size");
  }
  const int minimum_rows = 2 * candidates;
  const double retained_row = stride + 4 * compact_cagra_degree;
  const double retained = static_cast<double>(rows) * retained_row;
  const double shard_table = static_cast<double>(rows / minimum_rows) * compact_shard_view_bytes;
  const double device_batch = static_cast<double>(batch) * (5 * stride + 8 * candidates) +
    (bounded_rerank ? 8.0 * batch * shortlist + 2.0 * batch + shard_table +
      2.0 * std::min(rows, compact_residual_tile_rows) : 0.0);
  const double source_buffer = 4.0 * columns *
    (ordered_rerank ? compact_input_tile_rows(rows, columns) : rows);
  const double host = source_buffer +
    8.0 * batch * (candidates + shortlist + k) +
    (ordered_rerank ? 16.0 * batch * shortlist + 4.0 * batch * columns +
      static_cast<double>(threads) * compact_read_window_bytes : 0.0) +
    (bounded_rerank ? 2.0 * rows + 9.0 * batch * shortlist + 2.0 * batch + shard_table +
      4.0 * threads * k : 0.0);
  if (host > host_limit) {
    throw std::runtime_error("Compact CAGRA input and batch estimate exceeds host memory limit");
  }
  const auto host_build_row = ordered_rerank ? compact_nd_host_bytes_per_row : 0;
  const auto host_shard_limit = ordered_rerank ?
    std::floor((host_limit - host) / host_build_row) : rows;
  const auto build_cap = static_cast<int>(std::min({
    static_cast<double>(rows), static_cast<double>(shard_rows_cap),
    host_shard_limit}));
  if (build_cap < minimum_rows) {
    throw std::runtime_error("Compact NN-descent build exceeds host or shard limit");
  }
  const double build_row = 2.2 * stride * sizeof(float) +
    12 * compact_cagra_degree + stride;
  constexpr std::uint64_t exact_budget_max = 9007199254740991ULL;
  const double usable = std::min(device_limit, 0.94 * free_device_bytes - 256 * compact_mib);
  if (usable <= 0 || usable > exact_budget_max || layout.saved_budget_bytes > exact_budget_max ||
      layout.saved_budget_bytes > device_limit ||
      (layout.saved_budget_bytes != 0 && !layout.progressive) ||
      (layout.progressive && locked_shards && !layout.saved_budget_bytes)) {
    throw std::runtime_error("Invalid compact CAGRA shard layout budget");
  }
  const auto layout_budget = layout.saved_budget_bytes ? layout.saved_budget_bytes :
    static_cast<std::uint64_t>(usable);
  const double available = layout_budget - retained - device_batch;
  // When building any one shard, its eventual compact payload is not retained
  // yet. This bounds the seed layout even if a shard is built last.
  const double seed_build_row = layout.progressive ? build_row - retained_row : build_row;
  const double shard_limit = std::min(static_cast<double>(build_cap),
    std::floor(available / seed_build_row));
  if (shard_limit < minimum_rows) {
    throw std::runtime_error("Compact CAGRA has insufficient device memory for a build shard");
  }
  const auto limit = static_cast<std::int64_t>(shard_limit);
  const int minimum_shards = static_cast<int>((rows + limit - 1) / limit);
  if (!layout.progressive && locked_shards && locked_shards < minimum_shards) {
    throw std::runtime_error("Saved compact CAGRA shard plan exceeds current device headroom");
  }
  const int seed_shards = !layout.progressive && locked_shards ? locked_shards : minimum_shards;
  if (rows / seed_shards < minimum_rows) {
    throw std::runtime_error("Compact CAGRA build shards would have too few candidates");
  }
  std::vector<int> sizes(seed_shards);
  for (int i = 0; i < seed_shards; ++i) {
    sizes[i] = std::int64_t(i + 1) * rows / seed_shards - std::int64_t(i) * rows / seed_shards;
  }
  const auto largest = sizes.back();
  double peak = retained + device_batch + largest * build_row;
  if (layout.progressive) {
    // Start from valid partitions and combine adjacent groups while their
    // predecessor payload plus build workspace fits. Leave every tail large
    // enough for the shortlist.
    std::vector<int> expanded;
    peak = retained + device_batch;
    int done = 0;
    std::size_t cursor = 0;
    while (cursor < sizes.size()) {
      const int cap = static_cast<int>(std::min(static_cast<double>(build_cap),
        std::floor((layout_budget - device_batch - done * retained_row) / build_row)));
      int count = sizes[cursor++];
      if (count > cap) throw std::runtime_error("Invalid compact progressive shard capacity");
      while (cursor < sizes.size()) {
        if (sizes[cursor] <= cap - count) {
          count += sizes[cursor++];
        } else {
          const int take = std::min(cap - count, sizes[cursor] - minimum_rows);
          count += take;
          sizes[cursor] -= take;
          break;
        }
      }
      peak = std::max(peak, device_batch + done * retained_row + count * build_row);
      done += count;
      expanded.push_back(count);
    }
    sizes = std::move(expanded);
  }
  if (peak > usable || (locked_shards && sizes.size() != static_cast<std::size_t>(locked_shards))) {
    throw std::runtime_error("Saved compact CAGRA shard plan exceeds current device headroom or differs");
  }
  const auto maximum_shard = *std::max_element(sizes.begin(), sizes.end());
  return {stride, batch, candidates, shortlist, static_cast<int>(sizes.size()),
    retained, peak, host, build_row, host + maximum_shard * host_build_row,
    build_cap, std::move(sizes), layout.progressive ? layout_budget : 0};
}

// The ordered reader sorts k IDs per worker. A cached search replaces
// those IDs with a row-tagged set. Replicas split the team's workers,
// and a worker can only own a row in its own replica's current batch.
inline double compact_cached_buffers(const CompactCagraPlan& plan, int k,
    int threads, int copies = 1) {
  if (threads < 1 || copies < 1 || copies > threads ||
      plan.batch_rows < 1 || plan.batch_rows > 4096)
    throw std::invalid_argument("Invalid compact CAGRA cached team");
  const auto slots = std::uint64_t{1} << compact_seed_bits(k);
  const auto workers = std::min<std::uint64_t>(threads,
    std::uint64_t(plan.batch_rows) * copies);
  // At most INT_MAX workers x 2,048 slots. Promote before multiplying.
  return plan.host_input_and_batch_bytes - 4.0 * k * threads +
    workers * slots * sizeof(std::uint64_t);
}

// Find the suffix whose uploads can populate the rerank cache directly.
// Charge the entire allocation alongside each remaining NN-descent build.
// The prefix is read after the build releases its workspace, as before.
inline int compact_cache_upload_rows(const CompactCagraPlan& plan, double cache,
                                     double host, double& peak) {
  int retained = 0;
  for (auto i = plan.shard_sizes.rbegin(); i != plan.shard_sizes.rend(); ++i) {
    const double bytes = plan.host_input_and_batch_bytes + cache +
      *i * compact_nd_host_bytes_per_row;
    if (bytes + 256 * compact_mib > host) break;
    peak = std::max(peak, bytes);
    retained += *i;
  }
  return retained;
}

// The search cache can always wait until construction releases its staging.
// Routed groups reserve their ID view and callback buffers outside this
// limit. Keep the existing 70% rule for unrestricted reference waves.
inline bool compact_cache_fits(const CompactCagraPlan& plan, double cache,
    double host, bool routed, int k, int threads, int copies = 1) {
  const double buffers = compact_cached_buffers(plan, k, threads, copies);
  const double build = plan.planned_peak_host_build_bytes;
  if (!std::isfinite(host) || !std::isfinite(cache) || !std::isfinite(buffers) ||
      !std::isfinite(build) || cache <= 0 || buffers < 0 || build < 0 ||
      build > host || cache + buffers + 256 * compact_mib > host)
    return false;
  return cache <= 0.7 * host || (routed && cache + buffers <= .85 * host);
}

struct CompactReferenceLayout {
  std::vector<int> shard_sizes;
  CompactCagraPlan largest_shard;
};

inline CompactReferenceLayout compact_reference_layout(int rows, int columns, int k,
    int batch, int shard_cap, int threads, double host, double device, double free_device,
    bool bounded_rerank = false, bool retain_multiple_shards = false,
    CompactCagraProfile profile = {}) {
  if (k < 1 || k > 1023) throw std::runtime_error("Invalid compact reference width");
  const int minimum = 2 * compact_cagra_candidate_count(k, profile);
  int lower = minimum;
  int upper = retain_multiple_shards ? rows : std::min(rows, shard_cap);
  if (upper < lower || shard_cap < minimum) {
    throw std::runtime_error("Compact reference waves have too few rows");
  }
  // A reference pass can retain several compact indexes if their payload
  // and the largest build stage fit the same device workspace.
  const auto fit_pass = [&](int count) {
    return compact_cagra_plan(count, columns, k, batch,
      std::min(shard_cap, count), host, device, free_device,
      retain_multiple_shards ? 0 : 1, true, threads,
      {retain_multiple_shards, 0}, bounded_rerank, profile);
  };
  fit_pass(minimum);
  while (lower < upper) {
    const int middle = lower + (upper - lower + 1) / 2;
    try {
      fit_pass(middle);
      lower = middle;
    } catch (const std::runtime_error&) {
      upper = middle - 1;
    }
  }
  const int shards = 1 + (rows - 1) / lower;
  if (rows / shards < minimum) {
    throw std::runtime_error("Balanced compact reference shards would be too small");
  }
  const int largest = 1 + (rows - 1) / shards;
  std::vector<int> shape(shards, rows / shards);
  std::fill_n(shape.begin(), rows % shards, largest);
  auto model = fit_pass(largest);
  if (retain_multiple_shards && shape.back() != largest) fit_pass(shape.back());
  return {std::move(shape), std::move(model)};
}

struct CompactCagraStats {
  CompactCagraPlan plan;
  double scan_seconds, build_seconds, pack_seconds, search_seconds, rerank_seconds;
  std::uint64_t rerank_read_calls, rerank_requested_bytes;
  std::uint64_t rerank_skipped_candidates;
  std::uint64_t cached_reference_bytes = 0;
  double cache_stage_seconds = 0;
  int reused_reference_rows = 0;
  std::uint64_t owners_checked = 0, owners_expanded = 0, owners_changed = 0;
  double expansion_seconds = 0;
  double replication_seconds = 0;
  std::uint64_t merged_rows = 0, overlapped_batches = 0;
  std::uint64_t shortlist_download_bytes = 0;
  std::vector<int> query_rows_by_device{};
  std::uint64_t tie_index_bytes = 0, recovered_zero_links = 0;
  const char* candidate_order() const {
    return cached_reference_bytes ? "cached_reference" : "in_place_radix";
  }
  const char* shortlist_merge() const {
    return merged_rows ? "cuda_bitonic" : "host_pair";
  }
};

using CompactCagraSink = std::function<void(int, int, const std::uint32_t*, const float*)>;

struct CompactReferenceWave {
  int first = 0;
  int rows = 0;
  float scale = 0;
  bool cache_reference = false;
  const int* source_row_ids = nullptr;
  int physical_rows = 0;
  bool reserved_view = false;
  const std::vector<int>* devices = nullptr;
  int primary_rows = 0;  // Rotated, split regions can extend past the cache.
};


struct CompactQueryWindow {
  int first, rows;
};

inline void validate_compact_query_windows(
    const std::vector<CompactQueryWindow>& windows, int first, int rows) {
  if (windows.empty()) return;
  if (windows.front().first != first)
    throw std::runtime_error("Compact CAGRA query windows start at a different row");
  int end = first;
  for (const auto& window : windows) {
    if (window.first < end || window.first >= rows ||
        window.rows < 1 || window.rows > rows - window.first)
      throw std::runtime_error("Compact CAGRA query windows overlap or exceed the input");
    end = window.first + window.rows;
  }
}

float compact_cagra_file_scale(const std::string& path, std::uint64_t offset,
    int rows, int columns, const std::function<void()>& interrupt);

// Output rows use one-based indices and Euclidean distances from the original
// float32 data. The consumer owns the graph format and commits the batch.
CompactCagraStats compact_cagra_file_self(const std::string& path, std::uint64_t offset,
    int rows, int columns, int k, int batch_rows, int shard_rows_cap, int threads,
    double host_limit, double device_limit, int first_query, const CompactCagraSink& sink,
    const std::function<void()>& interrupt, int locked_shards = 0,
    const std::function<void(const CompactCagraPlan&)>& plan_ready = {},
    bool ordered_rerank = false, CompactCagraLayout layout = {},
    bool bounded_rerank = false, CompactReferenceWave wave = {},
    CompactCagraProfile profile = {},
    const std::vector<CompactQueryWindow>& query_windows = {});

} // namespace faissr

#endif
