#include "../../src/nn_cagra_distribution.hpp"
#include "../../src/nn_cagra_search_worker.hpp"

#include <cassert>
#include <future>
#include <iostream>
#include <limits>

// Standalone CPU check of the production partition and candidate merger.
// Local 1D exact searches supply ties, self hits and cross-shard neighbors.
int main() {
  using namespace faissr;
  constexpr int n = 1003, k = 2, batch = 193;
  constexpr double gib = 1073741824.;
  auto plan = [](bool api, int rows, int workers, double limit,
                 std::vector<double> free) {
    return cagra_distribution_plan("hybrid", api,
      {rows, 96, k, batch, 32, 64, 4, 384, 20, 2, workers, limit, limit},
      {free, 450.0, true, true});
  };
  auto reject = [&](bool api, int rows, int workers, double limit,
                    std::vector<double> free) {
    try {
      plan(api, rows, workers, limit, free);
      assert(false);
    } catch (const std::exception&) {}
  };
  std::vector<double> memory(8, 32 * gib);
  const auto large = plan(true, 50000000, 8, 240 * gib, memory);
  assert(large.shards == 4 && large.workers == 2);
  reject(false, n, 1, gib, memory);
  reject(true, n, 0, gib, memory);
  reject(true, 256, 2, gib, memory);
  reject(true, n, 1, gib, {gib, gib});
  reject(true, n, 1, gib, std::vector<double>(5, gib));
  reject(true, 50000000, 1, 40 * gib, memory);
  memory.back() = 4 * gib;
  reject(true, 50000000, 1, 240 * gib, memory);
  memory.back() = std::numeric_limits<double>::quiet_NaN();
  reject(true, n, 1, gib, memory);

  for (int devices : {4, 6, 8}) {
    for (int workers : {1, 2, 3, 4, 8}) {
      const auto spec = plan(true, n, workers, gib,
                             std::vector<double>(devices, gib));
      assert(spec.shards * 2 == devices);
      assert(spec.workers == (workers >= 4 ? 2 : 1));
      CagraAssemblySlots slots(workers / spec.workers);
      std::vector<CagraShard> parts;
      for (int rank = 0; rank < spec.shards; ++rank)
        parts.push_back(cagra_query_range(n, 1, spec.shards, rank));
      std::vector<int> ids(n * k), visited(n);
      auto run = [&](int group) {
        auto range = cagra_query_range(n, batch, 2, group);
        CagraSearchWorker worker;
        for (int done = 0; done < range.rows;) {
          const int first = range.first + done;
          const int rows = std::min(batch, range.rows - done);
          std::vector<CagraBatch> candidates(spec.shards);
          for (int i = 0; i < rows; ++i) {
            const int row = first + i;
            for (int rank = 0; rank < spec.shards; ++rank) {
              const auto shard = parts[rank];
              auto& out = candidates[rank];
              const int start = std::clamp(row - shard.first - 1, 0,
                                           shard.rows - k - 1);
              for (int id = start + k; id >= start; --id) {
                int diff = row - (shard.first + id);
                out.ids.push_back(id);
                out.distances.push_back(diff * diff);
              }
              ++visited[row];
            }
          }
          std::lock_guard<CagraAssemblySlots> permit(slots);
          merge_cagra_rows(spec.workers == 2 ? &worker : nullptr,
            candidates, parts, first, rows, k, n, first,
            [&](std::size_t slot, int id, float d) {
              assert(ids.at(slot) == 0 && d > 0);
              ids.at(slot) = id;
            });
          done += rows;
        }
      };
      auto second = std::async(std::launch::async, run, 1);
      run(0);
      second.get();
      for (int row = 0; row < n; ++row) {
        assert(visited[row] == spec.shards);
        assert(ids[row] == (row == 0 ? 2 : row));
        assert(ids[n + row] == (row == 0 ? 3 : row == n - 1 ? n - 2 : row + 2));
      }
    }
  }
  std::cout << "Hybrid CAGRA admission, disjoint queries and merge passed\n";
}
