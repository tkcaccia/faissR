#ifndef FAISSR_NN_CAGRA_RERANK_HPP
#define FAISSR_NN_CAGRA_RERANK_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <unistd.h>
#endif

namespace faissr {

using CompactNeighbor = std::pair<float, std::uint32_t>;
constexpr std::uint32_t missing_compact_id = std::numeric_limits<std::uint32_t>::max();
constexpr int compact_read_window_bytes = 64 * 1024;

struct CompactReadStats {
  std::uint64_t calls, bytes;
  bool complete;
};

struct CompactReadLayout {
  std::uint64_t offset = 0;
  std::uint64_t page_bytes = 0;

  bool gap_stays_in_touched_pages(int last, int next, int row_bytes) const {
    if (!page_bytes) return false;
    const auto tail = offset + (std::uint64_t{1} + last) * row_bytes - 1;
    const auto head = offset + static_cast<std::uint64_t>(next) * row_bytes;
    const auto mask = ~(page_bytes - 1);
    return (head & mask) <= (tail & mask) + page_bytes;
  }
};

#if defined(__unix__) || defined(__APPLE__)
inline bool compact_read_file_rows(int fd, std::uint64_t base, int columns,
                                   int first, int count, float* buffer) {
  auto offset = static_cast<off_t>(base + 4ULL * first * columns);
  auto size = std::size_t(count) * columns * sizeof(float);
  char* bytes = reinterpret_cast<char*>(buffer);
  while (size) {
    const auto loaded = ::pread(fd, bytes, size, offset);
    if (loaded < 0 && errno == EINTR) continue;
    if (loaded <= 0) return false;
    bytes += loaded;
    size -= loaded;
    offset += loaded;
  }
  return true;
}

#endif

inline double compact_squared_distance(const float* query, const float* candidate,
                                       int columns) {
  double sum = 0;
  #pragma omp simd reduction(+:sum)
  for (int col = 0; col < columns; ++col) {
    const double delta = static_cast<double>(query[col]) - candidate[col];
    sum += delta * delta;
  }
  return sum;
}

// Group by reference ID in place. Distances are written to independent
// candidate slots, so the order of requests for the same row is immaterial.
inline void compact_sort_reference_rows(std::uint64_t* first,
                                        std::size_t count, int shift = 56) {
  if (count <= 256) {
    std::sort(first, first + count);
    return;
  }
  std::array<std::size_t, 256> sizes{}, starts{}, next{};
  const auto bucket = [shift](std::uint64_t key) {
    return (key >> shift) & 255u;
  };
  for (std::size_t i = 0; i < count; ++i) ++sizes[bucket(first[i])];
  for (std::size_t i = 1; i < sizes.size(); ++i) {
    starts[i] = starts[i - 1] + sizes[i - 1];
  }
  next = starts;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const auto end = starts[i] + sizes[i];
    while (next[i] < end) {
      auto& key = first[next[i]];
      const auto target = bucket(key);
      if (target == i) ++next[i];
      else std::swap(key, first[next[target]++]);
    }
    if (shift > 32 && sizes[i] > 1) {
      compact_sort_reference_rows(first + starts[i], sizes[i], shift - 8);
    }
  }
}

// The high word orders requests by input row. Each worker coalesces repeated
// and adjacent rows into bounded reads. Coalesce across a gap only when
// that range stays within pages already touched by candidate rows.
template<class RangeReader>
CompactReadStats compact_ordered_scores(const RangeReader& read, const float* queries,
    int count, int columns, int shortlist, int threads,
    const std::vector<CompactNeighbor>& candidates, std::vector<std::uint64_t>& io_order,
    std::vector<double>& scores, std::vector<float>& buffers,
    const std::vector<std::uint8_t>* read_slot = nullptr,
    CompactReadLayout layout = {}) {
  io_order.clear();
  for (int row = 0; row < count; ++row) {
    for (int rank = 0; rank < shortlist; ++rank) {
      const auto slot = static_cast<std::uint32_t>(row * shortlist + rank);
      const auto id = candidates[slot].second;
      if (id == missing_compact_id) break;
      if (read_slot && !(*read_slot)[slot]) continue;
      io_order.push_back((static_cast<std::uint64_t>(id) << 32) | slot);
    }
  }
  if (!io_order.empty()) {
    compact_sort_reference_rows(io_order.data(), io_order.size());
  }
  const int jobs = std::min<std::size_t>(threads, io_order.size());
  if (!jobs) return {0, 0, true};
  const int row_bytes = columns * int(sizeof(float));
  const int window = compact_read_window_bytes / row_bytes;
  std::uint64_t calls = 0, bytes = 0;
  int failed = 0;
  #pragma omp parallel for num_threads(jobs) schedule(static) reduction(+:calls,bytes,failed)
  for (int job = 0; job < jobs; ++job) {
    float* buffer = buffers.data() + std::size_t(job) * (compact_read_window_bytes / sizeof(float));
    const auto end = io_order.size() * (job + 1) / jobs;
    for (auto i = io_order.size() * job / jobs; i < end;) {
      const int first = static_cast<int>(io_order[i] >> 32);
      int last = first;
      auto next = i + 1;
      while (next < end) {
        const int id = static_cast<int>(io_order[next] >> 32);
        if (id - first >= window || (id - last > 1 &&
            !layout.gap_stays_in_touched_pages(last, id, row_bytes))) break;
        last = id;
        ++next;
      }
      const int length = last - first + 1;
      ++calls;
      bytes += static_cast<std::uint64_t>(length) * row_bytes;
      if (!read(first, length, buffer)) {
        ++failed;
        break;
      }
      for (; i < next; ++i) {
        const auto slot = static_cast<std::uint32_t>(io_order[i]);
        const auto id = static_cast<int>(io_order[i] >> 32);
        scores[slot] = compact_squared_distance(
          queries + std::size_t(slot / shortlist) * columns,
          buffer + std::size_t(id - first) * columns, columns);
      }
    }
  }
  return {calls, bytes, failed == 0};
}

constexpr double compact_residual_units = 256.0;
constexpr double compact_bound_padding = 1e-9;
constexpr std::uint16_t compact_unbounded_residual = UINT16_MAX;

// Shared by cache admission and the actual set. Check the planner's
// supported range before doubling k or using it to compute a shift.
inline unsigned compact_seed_bits(int k) {
  if (k < 1 || k > 1023)
    throw std::invalid_argument("Invalid compact CAGRA seed count");
  unsigned bits = 1;
  while ((1u << bits) < 2u * unsigned(k)) ++bits;
  return bits;
}

// Cached candidates need no ordered read requests. Complete each row in
// one worker while its query, bounds and shortlist are still hot.
inline CompactReadStats compact_cached_bounded_scores(const float* reference,
    const float* queries, int count, int columns, int k, int shortlist,
    int threads, double scale, const std::vector<CompactNeighbor>& candidates,
    const std::vector<float>& lower_squared,
    const std::vector<std::uint16_t>& residuals, std::vector<double>& scores,
    std::uint64_t& skipped, std::uint32_t reference_first) {
  const double infinity = std::numeric_limits<double>::infinity();
  const double rounding = 8.0 * (columns + 4) * std::numeric_limits<double>::epsilon();
  // Distinct seeds are required for a finite cutoff. An exact open-addressed
  // set replaces sorting. A slot's high word is the owning row plus one.
  const unsigned bits = compact_seed_bits(k);
  const unsigned mask = (1u << bits) - 1;
  const int workers = std::max(1, std::min(count, threads));
  int invalid = 0;
  std::uint64_t pruned = 0;
  #pragma omp parallel num_threads(workers) if(workers > 1) reduction(+:pruned,invalid)
  {
    std::vector<std::uint64_t> seeds(mask + 1, 0);
    #pragma omp for schedule(static)
    for (int row = 0; row < count; ++row) {
      const auto start = std::size_t(row) * shortlist;
      const auto* input = candidates.data() + start;
      const auto* query = queries + std::size_t(row) * columns;
      auto* out = scores.data() + start;
      std::fill_n(out, shortlist, infinity);
      constexpr int lookahead = 8;
      std::array<int, lookahead> pending;
      int n = 0;
      const auto score = [&](int rank) {
        const auto id = input[rank].second;
        out[rank] = compact_squared_distance(query,
          reference + std::size_t(id - reference_first) * columns, columns);
      };
      const auto enqueue = [&](int rank, std::uint32_t id) {
#if defined(__GNUC__) || defined(__clang__)
        const auto* target = reference + std::size_t(id - reference_first) * columns;
        for (int col = 0; col < columns; col += 16)
          __builtin_prefetch(target + col, 0, 2);
#else
        (void)id;
#endif
        if (n >= lookahead) score(pending[n % lookahead]);
        pending[n++ % lookahead] = rank;
      };
      const auto drain = [&] {
        for (int i = std::max(0, n - lookahead); i < n; ++i)
          score(pending[i % lookahead]);
        n = 0;
      };
      const auto tag = (static_cast<std::uint64_t>(row) + 1) << 32;
      bool unique = true;
      int rank = 0;
      for (; rank < k; ++rank) {
        const auto id = input[rank].second;
        if (id == missing_compact_id) break;
        if (id < reference_first || id - reference_first >= residuals.size()) {
          ++invalid;
          break;
        }
        enqueue(rank, id);
        if (unique) {
          unsigned at = (id * 2654435769u) >> (32 - bits);
          while (seeds[at] >= tag && seeds[at] != (tag | id))
            at = (at + 1) & mask;
          unique = seeds[at] != (tag | id);
          seeds[at] = tag | id;
        }
      }
      drain();
      if (rank < k) continue;
      double upper = 0;
      for (int i = 0; i < k; ++i) upper = std::max(upper, out[i]);
      upper = unique ? std::sqrt(upper) * scale * (1 + rounding) +
        compact_bound_padding : infinity;
      for (; rank < shortlist; ++rank) {
        const auto id = input[rank].second;
        if (id == missing_compact_id) break;
        if (id < reference_first || id - reference_first >= residuals.size()) {
          ++invalid;
          break;
        }
        const auto residual = residuals[id - reference_first];
        const double uncertainty = residual == compact_unbounded_residual ?
          infinity : residual / compact_residual_units + compact_bound_padding;
        const double lower = std::sqrt(static_cast<double>(
          lower_squared[start + rank])) - uncertainty;
        if (lower <= upper) enqueue(rank, id);
        else ++pruned;
      }
      drain();
    }
  }
  if (invalid) return {0, 0, false};
  skipped += pruned;
  return {0, 0, true};
}

// The squared distances here lower-bound the distance from the original
// query to the compact reference in quantization units.
template<class RangeReader>
CompactReadStats compact_bounded_scores(const RangeReader& read, const float* queries,
    int count, int columns, int k, int shortlist,
    int threads, double scale,
    const std::vector<CompactNeighbor>& candidates, const std::vector<float>& lower_squared,
    const std::vector<std::uint16_t>& residuals, std::vector<std::uint8_t>& read_slot,
    std::vector<std::uint64_t>& io_order, std::vector<double>& scores,
    std::vector<float>& buffers, std::uint64_t& skipped,
    std::uint32_t reference_first = 0, CompactReadLayout layout = {},
    const float* cached_reference = nullptr) {
  if (cached_reference)
    return compact_cached_bounded_scores(cached_reference, queries, count,
      columns, k, shortlist, threads, scale, candidates, lower_squared,
      residuals, scores, skipped, reference_first);
  const auto score = [&] {
    return compact_ordered_scores(read, queries, count, columns, shortlist,
      threads, candidates, io_order, scores, buffers, &read_slot, layout);
  };
  const double infinity = std::numeric_limits<double>::infinity();
  std::fill_n(scores.begin(), count * shortlist, infinity);
  std::fill_n(read_slot.begin(), count * shortlist, 0);
  for (int row = 0; row < count; ++row) {
    std::fill_n(read_slot.begin() + row * shortlist, k, 1);
  }
  auto io = score();
  if (!io.complete) return io;
  std::fill_n(read_slot.begin(), count * shortlist, 0);
  std::uint64_t pruned = 0;
  int invalid = 0;
  // The exact float32 reranker accumulates in double. Inflate the cutoff
  // for accumulation and distance conversion on both sides of a comparison.
  const double rounding = 8.0 * (columns + 4) * std::numeric_limits<double>::epsilon();
  #pragma omp parallel num_threads(threads) reduction(+:pruned,invalid)
  {
    std::vector<std::uint32_t> seed_ids(k);
    #pragma omp for schedule(static)
    for (int row = 0; row < count; ++row) {
      const int slot = row * shortlist;
      double upper = 0;
      for (int rank = 0; rank < k; ++rank) {
        upper = std::max(upper, scores[slot + rank]);
        seed_ids[rank] = candidates[slot + rank].second;
      }
      std::sort(seed_ids.begin(), seed_ids.end());
      const bool unique = std::adjacent_find(seed_ids.begin(), seed_ids.end()) == seed_ids.end();
      upper = unique ? std::sqrt(upper) * scale * (1 + rounding) + compact_bound_padding :
        infinity;
      for (int rank = k; rank < shortlist; ++rank) {
        const auto id = candidates[slot + rank].second;
        if (id == missing_compact_id) break;
        if (id < reference_first || id - reference_first >= residuals.size()) {
          ++invalid;
          break;
        }
        const auto reference = residuals[id - reference_first];
        const double uncertainty = reference == compact_unbounded_residual ? infinity :
          reference / compact_residual_units + compact_bound_padding;
        const double lower =
          std::sqrt(static_cast<double>(lower_squared[slot + rank])) - uncertainty;
        if (lower <= upper) read_slot[slot + rank] = 1;
        else ++pruned;
      }
    }
  }
  if (invalid) return {io.calls, io.bytes, false};
  const auto tail = score();
  skipped += pruned;
  return {io.calls + tail.calls, io.bytes + tail.bytes, tail.complete};
}

} // namespace faissr

#endif
