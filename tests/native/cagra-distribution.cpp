#include "../../src/nn_cagra_owner.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <future>
#include <thread>
#include <climits>
#include <iostream>
#include <stdexcept>

int main() {
  using namespace faissr;
  for (const int workers : {1, 2, 4, 8}) {
    CagraAssemblySlots slots(workers);
    std::atomic<int> busy{0}, peak{0};
    std::vector<std::future<void>> jobs;
    std::promise<void> begin;
    auto ready = begin.get_future().share();
    try {
      std::lock_guard<CagraAssemblySlots> permit(slots);
      throw std::runtime_error("simulated assembly error");
    } catch (const std::runtime_error&) {}
    for (int rank = 0; rank < 8; ++rank) {
      jobs.push_back(std::async(std::launch::async, [&] {
        ready.wait();
        std::lock_guard<CagraAssemblySlots> permit(slots);
        const auto active = ++busy;
        auto seen = peak.load();
        while (seen < active && !peak.compare_exchange_weak(seen, active)) {}
        const auto end = std::chrono::steady_clock::now() +
          std::chrono::seconds(5);
        while (peak < workers && std::chrono::steady_clock::now() < end)
          std::this_thread::yield();
        --busy;
      }));
    }
    begin.set_value();
    for (auto& job : jobs) job.get();
    assert(peak == workers && busy == 0);
  }
  constexpr double gib = 1073741824.0;
  const std::vector<double> free(8, 94 * gib);
  CagraWork work{50000000, 96, 30, 4096, 32, 64, 4, 384, 20, 2, 8,
                 240 * gib, 90 * gib};
  CagraHardware hw{free, 450.0, true, true};
  const auto plan = [&](const std::string& policy = "auto", bool api = true) {
    return cagra_distribution_plan(policy, api, work, hw);
  };
  const auto reject = [&](const std::string& policy, bool api = true) {
    try {
      plan(policy, api);
      assert(false);
    } catch (const std::exception&) {}
  };
  assert(plan("sharded").shards == 8);
  assert(plan("replicated").groups == 8);
  assert(plan("hybrid").groups == 2);
  assert(plan("auto", false).selected == "sharded");
  reject("replicated", false);
  reject("hybrid", false);
  reject("unknown");
  // Reference construction dominated on the qualified two- and four-GPU fits.
  work.n = 1000000;
  for (int ranks : {2, 4}) {
    hw.free.resize(ranks, 94 * gib);
    assert(plan().selected == "sharded");
  }
  // Identical width and queue can correspond to several recall targets.
  hw.free.resize(2);
  auto control = plan();
  for (double target : {0.90, 0.95, 0.999, std::nextafter(0.99, 0.),
                        std::numeric_limits<double>::quiet_NaN()}) {
    auto checked = control;
    assert(!owner_admit(checked, work, true, true, target));
    assert(checked.host == control.host && checked.device == control.device &&
           checked.query_bytes == control.query_bytes);
  }
  auto enabled = control;
  assert(owner_admit(enabled, work, true, true, 0.99));
  assert(!owner_admit(control, work, true, false, 0.99));
  assert(!owner_admit(control, work, false, true, 0.99));
  // Reuse requires both budgets, actual device headroom and calibrated
  // hardware. Any rejection leaves the original sharded plan usable.
  const auto admits = [&](bool expected) {
    auto candidate = plan();
    const auto base = candidate;
    assert(owner_admit(candidate, work, true, true, 0.99) == expected);
    if (!expected) {
      assert(candidate.host == base.host && candidate.device == base.device &&
             candidate.query_bytes == base.query_bytes);
    }
  };
  const auto original = work;
  work.host_budget = enabled.host;
  work.device_budget = enabled.device;
  admits(true);
  work.host_budget -= 1;
  admits(false);
  work.host_budget += 1;
  work.device_budget -= 1;
  admits(false);
  work = original;
  hw.free.back() = (enabled.device - 1) / 0.9;
  admits(false);
  hw.free.back() = 94 * gib;
  hw.min_sm_ghz = 0;
  admits(false);
  hw.min_sm_ghz = 450;
  work.n = 4 * work.batch - 1;
  admits(false);
  ++work.n;
  admits(true);
  work.p = 60;
  admits(false);
  work.p = 64;
  admits(true);
  work.p = 97;
  admits(false);
  work.p = 128;
  admits(true);
  work.p = 132;
  admits(false);
  work = original;
  work.assembly_workers = 1;
  admits(false);
  work = original;
  work.n = 50000000;
  hw.free = free;
  // More graph exploration favors a pair of query groups, and then full
  // replication. These are synthetic selection tests, not measured speedups.
  work.queue = 768;
  const auto mixed = plan();
  assert(mixed.selected == "hybrid" && mixed.shards == 4);
  assert(mixed.copy_bytes == 4.0 * work.n * (work.p + work.degree));
  assert(mixed.query_bytes == plan("sharded").query_bytes / 2);
  hw.hybrid_peer = false;
  assert(plan("hybrid").score > mixed.score);
  hw.hybrid_peer = true;
  work.queue = 2304;
  work.width = 8;
  assert(plan().selected == "replicated");
  hw.min_sm_ghz = 0;
  assert(plan().selected == "sharded");
  hw.min_sm_ghz = 450;
  work.niter = 0;
  assert(plan().selected == "sharded");
  work.niter = 20;
  // The weakest rank controls admission, even if it would only receive a copy.
  hw.free.back() = 32 * gib;
  assert(plan().selected == "hybrid");
  reject("replicated");
  hw.free.back() = 12 * gib;
  assert(plan().selected == "sharded");
  reject("hybrid");
  hw.free = free;
  auto cap = plan("hybrid").device;
  work.device_budget = cap;
  assert(plan().selected == "hybrid");
  work.device_budget = cap - 1;
  assert(plan().selected == "sharded");
  reject("hybrid");
  work.device_budget = plan("sharded").device - 1;
  reject("auto");
  reject("sharded");
  work.device_budget = 90 * gib;
  work.host_budget = 40 * gib;
  reject("auto");
  work.n = 5000;
  assert(plan().selected == "sharded");
  assert(plan("replicated").selected == "replicated");
  work.n = 1000000000;
  work.host_budget = 3000 * gib;
  reject("auto");  // eight ranks cannot even hold the smallest shard
  hw.free.resize(16, 94 * gib);
  assert(plan().selected == "sharded" && plan().shards == 16);
  hw.free = free;
  work.n = 300;
  // Shards of 37 rows cannot build the requested 64-degree graph. Two
  // groups of four can, without changing any search parameters.
  assert(plan().selected == "hybrid");
  reject("sharded");
  work.n = 100;
  assert(plan().selected == "replicated");
  work.assembly_workers = 0;
  reject("auto");
  for (const int rows : {257, 65537, 50000000, INT_MAX}) {
    for (const int batch : {1, 17, 4096}) {
      for (const int ranks : {2, 3, 5, 8}) {
        int next = 0;
        for (int rank = 0; rank < ranks; ++rank) {
          auto range = cagra_query_range(rows, batch, ranks, rank);
          assert(range.first == next && range.rows > 0);
          if ((rows - 1) / batch + 1 >= ranks) assert(next % batch == 0);
          next += range.rows;
        }
        assert(next == rows);
      }
    }
  }
  // Simulate out-of-order worker completion. Every worker writes final
  // one-based IDs directly into its own rows of a column-major R matrix.
  constexpr int n = 101, k = 2;
  std::vector<int> result(n * k);
  for (int rank : {2, 1, 3, 0}) {
    const auto range = cagra_query_range(n, 7, 4, rank);
    std::vector<CagraBatch> local(1);
    for (int row = range.first; row < range.first + range.rows; ++row) {
      const int left = (row + n - 1) % n, right = (row + 1) % n;
      local.front().ids.insert(local.front().ids.end(), {right, row, left});
      local.front().distances.insert(local.front().distances.end(), {1, 0, 1});
    }
    merge_cagra_candidates(local, {{0, n}}, range.first, range.rows, k,
      n, range.first, [&](std::size_t slot, int id, float distance) {
        assert(result.at(slot) == 0 && distance == 1);
        result.at(slot) = id;
      });
  }
  for (int row = 0; row < n; ++row) {
    const int left = (row + n - 1) % n, right = (row + 1) % n;
    assert(result[row] == 1 + std::min(left, right));
    assert(result[n + row] == 1 + std::max(left, right));
  }
  std::cout << "CAGRA worker bounds, memory, query coverage and assembly passed\n";
}
