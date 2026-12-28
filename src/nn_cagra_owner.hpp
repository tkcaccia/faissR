#ifndef FAISSR_NN_CAGRA_OWNER_HPP
#define FAISSR_NN_CAGRA_OWNER_HPP

#include "nn_cagra_distribution.hpp"
#include "nn_cagra_search_worker.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <limits>

namespace faissr {

// In a two-way self search, GPU r owns query r and searches query 1-r.
// Both runs cover the same disjoint contiguous reference partitions.
inline double owner_extra_device(int rows, int batch) {
  return 4. * (32. * rows + 64. * batch);
}

// Explicit search payload only. The local rerank uploads 64 uint32 IDs,
// the remote search uploads features. Both return 31 int64 + float pairs.
struct OwnerSearchBytes {
  double queries, ids, results;
  double total() const { return queries + ids + results; }
};

inline OwnerSearchBytes owner_search_bytes(int p, double local, double remote) {
  return {4. * p * remote, 256. * local, 12. * 31 * (local + remote)};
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

// Retain explicit cuVS settings and automatic scheduling for partial batches.
inline bool owner_remote_profile(int p, int k, int batch, int iterations,
    int major, int minor, bool single_cta, std::size_t width,
    std::size_t queue, std::size_t samples, std::size_t team,
    std::size_t threads, bool fused = false) {
  return p > 0 && p <= 128 && p % 4 == 0 && k == 30 && batch == 4096 &&
    iterations == (fused ? 8 : 20) && major == 12 && minor == 0 && single_cta &&
    width == 4 && queue == 384 && samples == 1 && !team && !threads;
}

// The local walk also has 64 unpruned candidates. Keep the remote queue
// at its admitted size on every rank. cuVS 26.06 on SM 120 can reject
// consecutive queue-256 searches across devices, even on separate threads.
constexpr std::size_t owner_local_queue = 128;
constexpr std::size_t owner_initial_queue = 384;

template<class Search>
class OwnerLocalQueue {
 public:
  explicit OwnerLocalQueue(Search& search, std::size_t queue = owner_local_queue)
    : search_(search), saved_(search.itopk_size) {
    if (saved_ != owner_initial_queue || (queue != owner_local_queue &&
        queue != owner_initial_queue))
      throw std::logic_error("Unexpected initial owner search queue");
    search_.itopk_size = queue;
  }
  ~OwnerLocalQueue() { search_.itopk_size = saved_; }
  OwnerLocalQueue(const OwnerLocalQueue&) = delete;
  OwnerLocalQueue& operator=(const OwnerLocalQueue&) = delete;
 private:
  Search& search_;
  std::size_t saved_;
};

// Each device has its own search object. Restore it before a local walk,
// including after a failed launch or readback. Count only completed rows.
template<class Search, class Run>
void paired_remote_call(Search& search, std::size_t queue, int rows,
                        double& completed, Run run) {
  if (search.itopk_size != owner_initial_queue || rows <= 0 ||
      queue != owner_initial_queue)
    throw std::logic_error("Unexpected remote CAGRA search profile");
  struct Restore {
    Search& search;
    const std::size_t saved;
    ~Restore() { search.itopk_size = saved; }
  } restore{search, search.itopk_size};
  run();
  if (search.itopk_size != queue)
    throw std::logic_error("Remote CAGRA search queue changed");
  completed += rows;
}

inline int owner_remote_threads(int rows) {
  return rows == 4096 ? 256 : 0;
}

// Preserve the qualified two-shard construction and split *each* shard's
// local and remote searches across pairs. Require room on the weakest card.
// The admission screen bounds payload, not elapsed time. Keep the original
// placement for small fits where building larger shards dominated search.
inline bool owner_mirrors(CagraPlan& plan, const CagraWork& w, bool api,
                          bool automatic, double target) {
  const int devices = plan.shards;
  if (plan.selected != "sharded" || plan.groups != 1 ||
      (devices != 4 && devices != 8) ||
      w.assembly_workers < devices / 2 ||
      w.n / devices / cagra_max_batch_rows < 128)
    return false;
  auto pair = plan;
  const int groups = devices / 2;
  const auto cost = cagra_capacity(w.n / 2 + w.n % 2, w.p, w.k, w.batch,
                                   w.degree, w.intermediate);
  pair.device = cost.device_bytes + 4. * w.batch * w.p;
  pair.shards = 2;
  pair.query_bytes = 2. * w.n * (4. * w.p + 12. * (w.k + 1.));
  if (!owner_admit(pair, w, api, automatic, target)) return false;
  // The base plan reserves the two builders. Mirrors share read-only raw
  // IDs on the host, but own all device objects, staging and result banks.
  pair.host += (groups - 1.) * w.batch * (8. * w.p + 96. * (w.k + 1));
  pair.copy_bytes = (groups - 1.) * w.n * 4. * (w.p + w.degree);
  // Even if every query on its home shard avoids an upload, each of
  // the remaining shards needs all features. Charge all clone payloads.
  const double lower = plan.query_bytes - 4. * w.n * w.p;
  if (pair.host > w.host_budget || pair.device > w.host_budget ||
      pair.query_bytes + pair.copy_bytes >= lower)
    return false;
  pair.groups = groups;
  pair.workers = std::min(w.merge_workers, w.assembly_workers / groups);
  pair.selected = "hybrid";
  // These scores describe the released planner's initial alternatives.
  // Its conventional hybrid score does not model paired search.
  pair.sharded_score = plan.sharded_score;
  pair.score = 0.;
  plan = pair;
  return true;
}

// Split at whole batches using the larger shard as the canonical frontier.
// This keeps the 2-card query batch sizes and boundaries even for odd n.
inline CagraShard owner_range(const std::vector<CagraShard>& shards,
    int batch, int groups, int group, int side) {
  const auto cut = cagra_query_range(shards.at(0).rows, batch, groups, group);
  return {cut.first, std::min(cut.rows, shards.at(side).rows - cut.first)};
}

// Build and replication finish before query tiles are allocated. Each extra
// pair already reserves two feature tiles, enough for independent uploaders.
// Four devices retain one lane. Eight use one per copy where workers permit.
template<class Send, class Join>
int owner_uploads(int devices, int workers, Send send, Join join) {
  if ((devices != 4 && devices != 8) || workers < 1)
    throw std::invalid_argument("Invalid CAGRA mirror pool");
  const int lanes = devices == 4 ? 1 : std::min(devices - 2, workers);
  std::vector<std::future<int>> tasks;
  tasks.reserve(lanes);
  for (int lane = 0; lane < lanes; ++lane) {
    tasks.emplace_back(std::async(std::launch::async, [&, lane] {
      for (int rank = 2 + lane; rank < devices; rank += lanes) send(rank);
      return lane;
    }));
  }
  for (auto& task : tasks) join(task);
  return lanes;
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
    int workers, bool overlap, Read read, Search search, Write write, Poll poll,
    int groups = 1, int group = 0) {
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
  const auto range = owner_range(shards, batch, groups, group, 0);
  const int end_row = range.first + range.rows;
  OwnerStats stats;
  Time merge_begin, merge_end;
  CagraSearchWorker devices[2];
  std::vector<CagraBatch> bank(4);
  auto pipeline = overlap ? std::make_unique<CagraMergePipeline>(workers) :
                            nullptr;
  const auto drain = [&] {
    if (pipeline && pipeline->pending().valid()) pipeline->pending().get();
  };
  for (int first = range.first; first < end_row;) {
    poll();
    std::array<int, 2> rows{};
    const auto start = Clock::now();
    for (int r = 0; r < 2; ++r) {
      rows[r] = std::min(batch, std::min(end_row, shards[r].rows) - first);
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
    if (stats.reused[r] != owner_range(shards, batch, groups, group, r).rows ||
        stats.remote[r] != owner_range(shards, batch, groups, group, 1-r).rows)
      throw std::runtime_error("CAGRA owner coverage failed");
  return stats;
}

// Only the calling thread polls R. A failed worker or interrupted caller
// cancels the others and waits for their pending writes before unwinding.
template<class Run, class Poll>
std::vector<OwnerStats> owner_teams(int groups, const Run& run, Poll poll) {
  if (groups != 1 && groups != 2 && groups != 4)
    throw std::invalid_argument("Invalid CAGRA pair count");
  if (groups == 1) return {run(0, poll)};
  std::atomic<bool> cancel{false};
  std::vector<OwnerStats> results(groups);
  std::vector<std::future<void>> tasks;
  tasks.reserve(groups);
  try {
    for (int g = 0; g < groups; ++g) {
      tasks.push_back(std::async(std::launch::async, [&, g] {
        try {
          results[g] = run(g, [&] {
            if (cancel.load()) throw std::runtime_error("CAGRA pair aborted");
          });
        } catch (...) {
          if (!cancel.exchange(true)) throw;
        }
      }));
    }
    for (auto& task : tasks) {
      while (task.wait_for(std::chrono::milliseconds(20)) !=
             std::future_status::ready) poll();
      task.get();
    }
  } catch (...) {
    cancel.store(true);
    for (auto& task : tasks) if (task.valid()) task.wait();
    throw;
  }
  return results;
}

} // namespace faissr
#endif
