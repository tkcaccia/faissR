#ifndef FAISSR_NN_CAGRA_OWNER_HPP
#define FAISSR_NN_CAGRA_OWNER_HPP

#include "nn_cagra_distribution.hpp"
#include "nn_cagra_search_worker.hpp"
#include <array>
#include <chrono>
#include <memory>
#include <limits>

namespace faissr {

// In a two-way self search, GPU r owns query r and searches query 1-r.
// Both runs cover the same disjoint contiguous reference partitions.
inline double owner_extra_device(int rows, int batch) {
  return 4. * (32. * rows + 64. * batch);
}

inline bool owner_admit(CagraPlan& plan, const CagraWork& work,
                        bool array_api, bool automatic, double target_recall) {
  // Width and queue are shared by NN-descent presets with different targets.
  if (target_recall != 0.99 || !array_api || !automatic ||
      plan.selected != "sharded" ||
      plan.groups != 1 || plan.shards != 2 || work.k != 30 ||
      work.degree != 32 || work.intermediate != 64 || work.niter != 20 ||
      work.width != 4 || work.queue != 384 || work.n / 2 <= 96 ||
      work.p <= 0 || work.p > 128 || work.batch < 1 ||
      work.batch > cagra_max_batch_rows || work.assembly_workers < 2)
    return false;
  // cuVS can pad a misaligned dataset when importing the pruned graph.
  // Only enable the measured path when every float row is 16-byte aligned.
  if (work.p % 4) return false;
  // Keep the base placement on missing hardware data or fewer than two
  // full batches per shard. Local reranking also uploads 64 IDs per row.
  // Its transfer ceiling must fit the original sharded traffic allowance.
  const double transfers = double(work.n) * (4. * work.p + 4. * 64 +
                                            2. * 12 * (work.k + 1));
  if (!std::isfinite(plan.score) || plan.score <= 0 ||
      work.n / 2 / work.batch < 2 || transfers > plan.query_bytes)
    return false;
  // Retained unpruned IDs, a private copy for pruning, pruned IDs,
  // two feature tiles and two banks of four result tiles.
  const double host = plan.host + 4. * work.n * (64 + 64 + 32) +
    work.batch * (8. * work.p + 8. * 12 * (work.k + 1));
  const double device = plan.device +
    owner_extra_device(work.n / 2 + work.n % 2, work.batch);
  if (!std::isfinite(host) || !std::isfinite(device) ||
      !(host <= work.host_budget && device <= plan.device_available &&
        device <= work.device_budget)) return false;
  plan.host = host;
  plan.device = device;
  plan.query_bytes = transfers;
  return true;
}

struct OwnerStats {
  std::array<double, 2> reused{}, remote{}, owner_s{}, remote_s{};
  double read = 0, search = 0, merge = 0, overlap = 0;
  int workers = 1;
};

// Both shard workers finish one pair of opposite queries before publishing.
// No worker may call R. Abort and join before letting input or output escape.
template<class Read, class Search, class Write, class Poll>
OwnerStats owner_pairs(const std::vector<CagraShard>& shards, int batch,
    int workers, bool overlap, Read read, Search search, Write write, Poll poll) {
  using Clock = std::chrono::steady_clock;
  using Time = Clock::time_point;
  using Seconds = std::chrono::duration<double>;
  if (shards.size() != 2 || batch < 1 || batch > cagra_max_batch_rows ||
      workers < 1 || workers > 2 || shards[0].first ||
      shards[0].rows <= 96 || shards[1].first != shards[0].rows ||
      shards[1].rows <= 96 || shards[0].rows < shards[1].rows ||
      shards[0].rows - shards[1].rows > 1 ||
      shards[0].rows > std::numeric_limits<int>::max() - shards[1].rows)
    throw std::invalid_argument("Invalid paired CAGRA partition");
  const int n = shards[0].rows + shards[1].rows;
  OwnerStats stats;
  Time merge_begin, merge_end;
  CagraSearchWorker devices[2];
  std::vector<CagraBatch> bank(4);
  auto pipeline = overlap ? std::make_unique<CagraMergePipeline>(workers) :
                            nullptr;
  const auto drain = [&] {
    if (pipeline && pipeline->pending().valid()) pipeline->pending().get();
  };
  for (int first = 0; first < shards[0].rows;) {
    poll();
    std::array<int, 2> rows{};
    const auto start = Clock::now();
    for (int r = 0; r < 2; ++r) {
      rows[r] = std::min(batch, shards[r].rows - first);
      if (rows[r]) read(r, shards[r].first + first, rows[r]);
    }
    const auto begin = Clock::now();
    stats.read += Seconds(begin - start).count();
    std::future<CagraBatch> pending[2];
    try {
      for (int r = 0; r < 2; ++r) {
        pending[r] = devices[r].submit([&, r] {
          for (int q : {1 - r, r}) {
            if (!rows[q]) continue;
            const auto then = Clock::now();
            auto& result = bank[2 * q + r];
            search(r, q, first, rows[q], result);
            if (result.ids.size() != 31ULL * rows[q] ||
                result.distances.size() != result.ids.size())
              throw std::runtime_error("Incomplete CAGRA owner batch");
            (r == q ? stats.reused : stats.remote)[r] += rows[q];
            (r == q ? stats.owner_s : stats.remote_s)[r] +=
              Seconds(Clock::now() - then).count();
          }
          return CagraBatch{};
        });
      }
      for (auto& task : pending) task.get();
    } catch (...) {
      for (auto& task : pending) if (task.valid()) task.wait();
      throw;
    }
    const auto end = Clock::now();
    stats.search += Seconds(end - begin).count();
    const auto merge = [&, first, rows](auto& results, auto* worker) {
      merge_begin = Clock::now();
      std::vector<CagraBatch> pair(2);
      for (int q = 0; q < 2; ++q) {
        if (!rows[q]) continue;
        for (int r = 0; r < 2; ++r) std::swap(pair[r], results[2*q+r]);
        const int offset = shards[q].first + first;
        const int used = merge_cagra_rows(worker, pair, shards, offset,
          rows[q], 30, n, offset, write);
        stats.workers = std::max(stats.workers, used);
        for (int r = 0; r < 2; ++r) std::swap(pair[r], results[2*q+r]);
      }
      merge_end = Clock::now();
      stats.merge += Seconds(merge_end - merge_begin).count();
    };
    if (pipeline) {
      if (pipeline->pending().valid()) {
        drain();
        stats.overlap += std::max(0., Seconds(std::min(end, merge_end) -
          std::max(start, merge_begin)).count());
      }
      pipeline->submit(bank, merge);
      bank.resize(4);
    } else {
      merge(bank, workers == 2 ? &devices[0] : nullptr);
    }
    first += rows[0];
  }
  drain();
  for (int r = 0; r < 2; ++r)
    if (stats.reused[r] != shards[r].rows ||
        stats.remote[r] != shards[1-r].rows)
      throw std::runtime_error("CAGRA owner coverage failed");
  return stats;
}

} // namespace faissr
#endif
