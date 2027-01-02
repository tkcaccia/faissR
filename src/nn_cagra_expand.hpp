// SPDX-License-Identifier: MIT
#ifndef FAISSR_NN_CAGRA_EXPAND_HPP
#define FAISSR_NN_CAGRA_EXPAND_HPP

#include "nn_cagra_compact.hpp"
#include <cstring>

namespace faissr {
namespace compact_expand {
using Id = std::uint32_t;
constexpr int degree = compact_cagra_degree;
constexpr int links = degree * (1 + degree);

// Owner IDs grow geometrically. Each active CPU worker has a private
// merge pool. The GPU gather reuses the completed shortlist's buffers.
inline std::size_t workspace_bytes(int batch, int width, int threads) {
  const auto pool = std::size_t(links + width) *
    (sizeof(Id) + sizeof(std::pair<double, Id>));
  return 2 * std::size_t(batch) * sizeof(int) +
    std::size_t(threads) * (4096 + pool);
}

// All replicas share the reference cache and its optional exact-match index.
inline double cache_charge(const CompactCagraPlan& plan, int n, int columns,
                           int k, int team, int copies) {
  const int threads = 1 + (team - 1) / copies;
  const auto extra = compact_expand::workspace_bytes(
    plan.batch_rows, plan.shortlist, threads);
  // Residuals and the build upload tile are never duplicated for search.
  // compact_cached_buffers charges the complete team's seed sets once.
  const auto search = plan.host_input_and_batch_bytes - 4.0 * k * team -
    2.0 * n - 4.0 * columns * compact_input_tile_rows(n, columns);
  return 4.0 * n * columns + copies * extra +
    (copies - 1) * (search + compact_mib);
}

// A duplicate can be absent from every approximate shortlist. Index the
// cached original rows once per tile, in local ID order, before searching.
// One vector of bucket heads and one of entries, independent of k.
class ExactTies {
  struct Entry { Id key, next; };
  std::vector<Id> head;
  std::vector<Entry> data;
  // Canonicalize signed zero. A matching key alone never establishes equality.
  static Id key(const float* x, int d) {
    Id h = 2166136261u;
    for (int j = 0; j < d; ++j) {
      Id bits;
      std::memcpy(&bits, x + j, sizeof bits);
      h = (h ^ (x[j] == 0.f ? 0u : bits)) * 16777619u;
    }
    return h ^ (h >> 16);
  }
 public:
  static std::uint64_t bytes(Id n) {
    return std::uint64_t(n) * (sizeof(Entry) + sizeof(Id));
  }
  template<class Poll>
  void build(const float* cache, Id n, int d, int workers, Poll poll) {
    head.assign(n, n);
    data.resize(n);
    for (Id last = n; last;) {
      poll();
      const Id first = last - std::min(last, Id(262144));
      #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
      for (Id i = first; i < last; ++i)
        data[i].key = key(cache + std::size_t(i) * d, d);
      for (Id i = last; i-- > first;) {
        auto& start = head[data[i].key % n];
        data[i].next = start;
        start = i;
      }
      last = first;
    }
  }
  // Call in the output order of the reference view. Incoming exact ties
  // are valid even if there are more than k. Preserve those already present.
  int add(const float* cache, Id row, const float* x, int d, int k,
          Id* ids, float* scores) const {
    const Id n = static_cast<Id>(head.size());
    if (!n || scores[k - 1] == 0) return 0;
    const Id h = row < n ? data[row].key : key(x, d);
    int gained = 0;
    for (Id i = head[h % n]; i < n; i = data[i].next) {
      if (i == row || data[i].key != h ||
          !std::equal(x, x + d, cache + std::size_t(i) * d)) continue;
      int at = 0;
      while (at < k && !scores[at] && ids[at] < i + 1) ++at;
      if (at == k || ids[at] == i + 1) continue;
      std::move_backward(ids + at, ids + k - 1, ids + k);
      std::move_backward(scores + at, scores + k - 1, scores + k);
      ids[at] = i + 1;
      scores[at] = 0;
      ++gained;
      if (scores[k - 1] == 0) break;
    }
    return gained;
  }
};

// Only the owner's own shard can be expected to find the query itself.
// A zero-distance tie can legitimately displace the query from the list.
inline bool missed(Id query, Id rows, const Id* ids, const float* scores,
                   int count) {
  if (query >= rows || count <= 0 || !ids || !scores)
    throw std::invalid_argument("Invalid CAGRA owner query");
  for (int j = 0; j < count; ++j)
    if (ids[j] == query || ids[j] >= rows || !std::isfinite(scores[j]) ||
        scores[j] <= 0) return false;
  return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline Id link(const Id* graph, Id rows, Id row, unsigned slot) {
  if (row >= rows || slot >= links) return ~Id(0);
  const auto base = std::size_t(row) * degree;
  if (slot < degree) return graph[base + slot];
  const auto neighbor = graph[base + (slot - degree) / degree];
  if (neighbor >= rows) return ~Id(0);
  return graph[std::size_t(neighbor) * degree + (slot - degree) % degree];
}

// Shortlist IDs have moved to the CPU rerank arrays. Reuse their host
// storage for all recovery links before another search can reuse the GPU
// scratch. A larger batch must instead gather and consume one chunk at a time.
inline bool can_stage(std::size_t owners, std::size_t slots) {
  return owners <= slots / links;
}

template<class Shards, class Visit>
void owner_chunks(const std::vector<int>& owners, int first, int count, int refs,
                  const Shards& shards, std::size_t slots, bool staged, Visit visit) {
  const auto capacity = slots / links;
  if (!owners.empty() && (!capacity || (staged && owners.size() > capacity)))
    throw std::runtime_error("Insufficient CAGRA expansion workspace");
  std::size_t lane = 0;
  for (std::size_t pos = 0; pos < owners.size();) {
    const int row = owners[pos];
    while (lane + 1 < shards.size() && shards[lane + 1]->first <= row) ++lane;
    const auto& shard = *shards.at(lane);
    const int n = static_cast<int>(shard.index.size());
    if (n <= 0 || row < shard.first || row - shard.first >= n)
      throw std::runtime_error("Invalid CAGRA owner shard");
    int take = 0;
    while (pos + take < owners.size() && std::size_t(take) < capacity) {
      const int q = owners[pos + take];
      if (q < first || q - first >= count || q >= refs ||
          (pos + take && q <= owners[pos + take - 1]))
        throw std::runtime_error("Invalid compact CAGRA owner order");
      if (q - shard.first >= n) break;
      ++take;
    }
    visit(shard, n, pos, take, staged ? pos * links : 0);
    pos += take;
  }
}

// Merge against the entire initial shortlist (including pruned entries).
// No full group scan. The original float32 vectors must already be cached.
struct Pool {
  std::vector<Id> ids;
  std::vector<std::pair<double, Id>> ranked;
  bool merge(int first, int n, int refs, int query, const Id* adjacent,
      const CompactNeighbor* original, int width, const float* reference,
      const float* x, int d, int k, Id* out, float* distances) {
    if (first < 0 || n <= 0 || refs < n || first > refs - n ||
        query < first || query - first >= n || d <= 0 || d > 4096 ||
        k < 1 || k > 64 || width < k || width > 256 ||
        !adjacent || !original || !reference || !x || !out || !distances)
      throw std::invalid_argument("Invalid CAGRA expansion geometry");
    ids.clear();
    ids.reserve(links + width);
    const auto add = [&](Id id) {
      if (id >= Id(refs)) throw std::runtime_error("Bad CAGRA shortlist ID");
      if (id != Id(query)) ids.push_back(id);
    };
    for (int j = 0; j < width; ++j)
      if (original[j].second != missing_compact_id) add(original[j].second);
    for (int j = 0; j < links; ++j) {
      if (adjacent[j] >= Id(n)) throw std::runtime_error("Bad CAGRA graph ID");
      add(Id(first) + adjacent[j]);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.size() < std::size_t(k)) throw std::runtime_error("Short CAGRA union");
    ranked.clear();
    ranked.reserve(links + width);
    for (Id id : ids) {
      const double sq = compact_squared_distance(x,
        reference + std::size_t(id) * d, d);
      if (!std::isfinite(sq) || sq < 0)
        throw std::runtime_error("Nonfinite CAGRA expansion distance");
      ranked.emplace_back(sq, id);
    }
    std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end());
    bool changed = false;
    for (int rank = 0; rank < k; ++rank) {
      const float distance = static_cast<float>(std::sqrt(ranked[rank].first));
      if (!std::isfinite(distance) || !std::isfinite(distances[rank]) ||
          distance > distances[rank] || !out[rank] ||
          !std::binary_search(ids.begin(), ids.end(), out[rank] - 1))
        throw std::runtime_error("CAGRA expansion lost an original neighbor");
      changed |= ranked[rank].second + 1 != out[rank];
    }
    if (!changed) return false;
    for (int rank = 0; rank < k; ++rank) {
      out[rank] = ranked[rank].second + 1;
      distances[rank] = static_cast<float>(std::sqrt(ranked[rank].first));
    }
    return changed;
  }
};
}  // namespace compact_expand
}  // namespace faissr
#endif
