#ifndef FAISSR_NN_CAGRA_DISTRIBUTION_HPP
#define FAISSR_NN_CAGRA_DISTRIBUTION_HPP

#include "nn_cagra_capacity.hpp"
#include "nn_cagra_merge.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace faissr {

// GPU dispatch remains independent. Only CPU result assembly takes a permit.
// BasicLockable lets std::lock_guard return permits even on malformed output.
class CagraAssemblySlots {
 public:
  explicit CagraAssemblySlots(int workers) : free_(workers) {
    if (workers < 1) throw std::invalid_argument("Invalid CAGRA CPU limit");
  }
  void lock() {
    std::unique_lock<std::mutex> lock(mutex_);
    available_.wait(lock, [&] { return free_ > 0; });
    --free_;
  }
  void unlock() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++free_;
    }
    available_.notify_one();
  }

 private:
  int free_;
  std::mutex mutex_;
  std::condition_variable available_;
};

// Only the resident self-search has a complete input on the host. Each group
// searches a disjoint query range against all reference shards in that group.
struct CagraWork {
  int n, p, k, batch, degree, intermediate, width, queue, niter;
  int merge_workers, assembly_workers;
  double host_budget, device_budget;  // host excludes input and result
};

struct CagraHardware {
  std::vector<double> free;
  double min_sm_ghz = 0.0;
  bool hybrid_peer = false, replica_peer = false;
};

struct CagraPlan {
  std::string selected;
  int groups = 0, shards = 0, workers = 0;
  double host = 0.0, device = 0.0, device_available = 0.0;
  double query_bytes = 0.0, copy_bytes = 0.0;
  double score = 0.0, sharded_score = 0.0, hybrid_score = 0.0,
         replicated_score = 0.0;
};

// Relative work only. The 1M qualification gave roughly 12 units per
// reference row for construction and 3 per query for NN-descent CAGRA
// (32/64 degrees, width 4, queue 384). Weight these by the actual workload
// and slowest device. Charge a shared host link for query and result traffic,
// plus the entire copy payload even when copies can overlap. The link rates
// are conservative scheduling assumptions, not measured bandwidth or ETAs.
inline double cagra_work_score(const CagraWork& w, const CagraHardware& hw,
                               const CagraPlan& plan) {
  const double compute = hw.min_sm_ghz > 0 ? 450.0 / hw.min_sm_ghz : 1.0;
  const double construction = 12.0 * std::ceil(double(w.n) / plan.shards) *
    (w.intermediate / 64.0) * (w.niter / 20.0);
  const double batches = std::ceil(double(w.n) / w.batch);
  const double queries = std::min<double>(w.n,
    std::ceil(batches / plan.groups) * w.batch);
  const double search = 3.0 * queries * (w.degree / 32.0) *
    (w.width / 4.0) * (w.queue / 384.0);
  const bool peer = plan.shards == 1 ? hw.replica_peer : hw.hybrid_peer;
  return compute * (w.p / 96.0) * (construction + search) +
    plan.query_bytes / 24000.0 + plan.copy_bytes / (peer ? 24000.0 : 8000.0);
}

inline CagraPlan cagra_distribution_plan(const std::string& policy, bool api,
    const CagraWork& w, const CagraHardware& hw) {
  const bool automatic = policy == "auto";
  if (!automatic && policy != "sharded" && policy != "hybrid" &&
      policy != "replicated")
    throw std::invalid_argument("Unknown CAGRA distribution");
  if (w.n < 1 || w.p < 1 || w.k < 1 || w.k >= w.n ||
      w.batch < 1 || w.batch > cagra_max_batch_rows || w.degree < 1 ||
      w.intermediate < w.degree || w.n <= w.intermediate ||
      w.width < 1 || w.queue <= w.k || w.niter < 0 ||
      w.merge_workers < 1 || w.merge_workers > 2 || w.assembly_workers < 1 ||
      hw.free.size() < 2 || hw.free.size() > static_cast<std::size_t>(w.n) ||
      !std::isfinite(w.host_budget) || !std::isfinite(w.device_budget) ||
      w.host_budget <= 0 || w.device_budget <= 0 ||
      !std::all_of(hw.free.begin(), hw.free.end(),
        [](double b) { return std::isfinite(b) && b > 0; }))
    throw std::invalid_argument("Invalid CAGRA dimensions, workers or memory budget");
  const int gpus = static_cast<int>(hw.free.size());
  const double device_available = std::min(w.device_budget,
    0.9 * *std::min_element(hw.free.begin(), hw.free.end()));
  const bool calibrated = w.niter > 0 && std::isfinite(hw.min_sm_ghz) &&
    hw.min_sm_ghz > 0;
  auto evaluate = [&](const std::string& name, int groups) {
    CagraPlan plan;
    if (groups > 1 && !api) return plan;
    const int shards = gpus / groups;
    if (name == "hybrid" && (gpus % 2 || shards < 2)) return plan;
    if (shards > 1 && w.n / shards <= std::max(w.intermediate, w.k + 1))
      return plan;
    const int rows = w.n / shards + (w.n % shards != 0);
    const auto cost = cagra_capacity(rows, w.p, w.k, w.batch, w.degree,
                                     w.intermediate);
    // The self-query route can read its own reference directly. A partitioned
    // group also needs one full external query batch per rank.
    plan.device = cost.device_bytes + (shards == 1 ? 0 : 4.0 * w.batch * w.p);
    plan.host = std::max(cagra_host_workspace(w.n, w.p, w.k),
                         gpus * cost.host_batch_bytes);
    if (plan.host > w.host_budget || plan.device > device_available ||
        plan.device > w.host_budget) return plan;
    plan.selected = name;
    plan.shards = shards;
    plan.groups = groups;
    plan.workers = std::min(w.merge_workers, std::max(1, w.assembly_workers / groups));
    plan.device_available = device_available;
    plan.query_bytes = double(w.n) * shards *
      ((shards == 1 ? 0.0 : 4.0 * w.p) + 12.0 * (w.k + 1.0));
    plan.copy_bytes = 4.0 * w.n * (double(w.p) + w.degree) * (groups - 1);
    if (calibrated) plan.score = cagra_work_score(w, hw, plan);
    return plan;
  };
  const auto sharded = evaluate("sharded", 1);
  const auto hybrid = evaluate("hybrid", 2);
  const auto replicated = evaluate("replicated", gpus);
  CagraPlan selected = sharded;
  if (automatic) {
    // Do not trade index construction for a tiny query range. Prefer the
    // established sharded path on a close call, missing telemetry or IVF-PQ.
    for (const auto* option : {&hybrid, &replicated}) {
      if (option->selected.empty()) continue;
      if (selected.selected.empty() ||
          (calibrated && w.n / w.batch / 2 >= option->groups &&
           option->score < selected.score &&
           (sharded.selected.empty() || 1.10 * option->score < sharded.score)))
        selected = *option;
    }
  } else if (policy == "hybrid") selected = hybrid;
  else if (policy == "replicated") selected = replicated;
  if (selected.selected.empty()) {
    if (!api && (policy == "replicated" || policy == "hybrid"))
      throw std::runtime_error("CAGRA replication requires cuVS graph export and import");
    if (policy == "hybrid" && (gpus < 4 || gpus % 2))
      throw std::invalid_argument("Hybrid CAGRA needs two equal GPU groups of at least two");
    throw std::runtime_error("No requested CAGRA distribution fits the shard dimensions and host/device budgets");
  }
  selected.sharded_score = sharded.score;
  selected.hybrid_score = hybrid.score;
  selected.replicated_score = replicated.score;
  return selected;
}

// Preserve the original query batch boundaries, including the final tail.
// Only a forced tiny fit can have fewer whole batches than devices.
inline CagraShard cagra_query_range(int n, int batch, int ranks, int rank) {
  if (ranks < 1 || n < ranks || batch < 1 || rank < 0 || rank >= ranks)
    throw std::invalid_argument("Invalid CAGRA query partition");
  const int batches = 1 + (n - 1) / batch;
  const int unit = batches < ranks ? 1 : batch;
  const int parts = batches < ranks ? n : batches;
  auto boundary = [&](int r) {
    const std::int64_t count = std::int64_t(r) * (parts / ranks) +
      std::min(r, parts % ranks);
    return static_cast<int>(std::min<std::int64_t>(n, count * unit));
  };
  const int first = boundary(rank);
  return {first, boundary(rank + 1) - first};
}

}  // namespace faissr

#endif
