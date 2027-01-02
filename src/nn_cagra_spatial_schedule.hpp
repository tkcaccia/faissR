// SPDX-License-Identifier: MIT
#ifndef FAISSR_NN_CAGRA_SPATIAL_SCHEDULE_HPP
#define FAISSR_NN_CAGRA_SPATIAL_SCHEDULE_HPP

#include "nn_cagra_build.hpp"
#include "nn_cagra_expand.hpp"

#include <atomic>
#include <chrono>
#include <limits>
#include <mutex>
#include <numeric>

namespace faissr {

struct SpatialBudget {
  int rows, columns, k, batch, workers, lanes, capacity, groups;
  double host, device, free_device;
  CompactCagraProfile profile;
  int tile_capacity;
  int replicas = 1;
};

// Construction finishes before the replicas exist. Charge the shared
// FP32 cache once and reserve a full search workspace per replica.
inline double spatial_cache_charge(const CompactCagraPlan& plan, int n,
                                    const SpatialBudget& b) {
  const int team = 1 + (b.workers - 1) / b.lanes;
  const int threads = 1 + (team - 1) / b.replicas;
  const auto extra = compact_expand::workspace_bytes(
    plan.batch_rows, plan.shortlist, threads);
  // Residuals and the build upload tile are never duplicated for search.
  // compact_cached_buffers charges the complete team's seed sets once.
  const auto search = plan.host_input_and_batch_bytes - 4.0 * b.k * team -
    2.0 * n - 4.0 * b.columns * compact_input_tile_rows(n, b.columns);
  return 4.0 * n * b.columns + b.replicas * extra +
    (b.replicas - 1) * (search + compact_mib);
}

// A lane retains one contiguous tile of a coarse routing group at a time.
// The exact float cache and the NN-descent workspace have disjoint lifetimes.
inline int spatial_tile_capacity(const SpatialBudget& b) {
  const int team = 1 + (b.workers - 1) / b.lanes;
  const auto layout = compact_reference_layout(b.rows, b.columns, b.k, b.batch,
    b.rows, team, b.host, b.device, b.free_device, true, true, b.profile);
  const int minimum = 2 * compact_cagra_candidate_count(b.k, b.profile);
  int lo = minimum - 1, hi = std::min(b.capacity, layout.shard_sizes.front());
  while (lo < hi) {
    const int mid = lo + (hi - lo + 1) / 2;
    const auto p = compact_cagra_plan(mid, b.columns, b.k, b.batch, mid, b.host,
      b.device, b.free_device, 0, true, team, {true, 0}, true, b.profile);
    const auto cache = spatial_cache_charge(p, mid, b);
    if (compact_cache_fits(p, cache, b.host, true, b.k, team, b.replicas))
      lo = mid;
    else hi = mid - 1;
  }
  if (lo < minimum)
    throw std::runtime_error("Insufficient spatial CAGRA cache memory");
  return lo;
}

inline int spatial_routing_capacity(int rows, int columns, int k, int batch,
    int workers, double ram, double vram, double free_device,
    CompactCagraProfile profile) {
  // The native writer does not build the two full R membership vectors.
  // Select routing geometry here. Admit each team's actual view below.
  const auto host = ram - 84.0 * k * batch - 64 * compact_mib;
  return compact_reference_layout(rows, columns, k, batch, rows, workers, host,
    std::min(vram, free_device - 768 * compact_mib), free_device,
    true, true, profile).shard_sizes.front();
}

// Reserve private output buffers and thread metadata before routing.
inline SpatialBudget spatial_budget(int rows, int columns, int k, int batch,
    int workers, int lanes, double ram, double device, double free_device,
    CompactCagraProfile profile, int routing_capacity = 0) {
  const auto valid = [](double n) {
    return std::isfinite(n) && n > 0 && n < 0x1p53;
  };
  if (rows < 2 || columns < 64 || columns > 128 || k < 1 || k > 64 ||
      k >= rows || batch < 1 || batch > 4096 || lanes < 2 || lanes > 128 ||
      workers < lanes || !valid(ram) || !valid(device) || !valid(free_device) ||
      profile.search_width < 1 || profile.search_width > 64 ||
      profile.search_queue < k + 1 || profile.search_queue > 4096 ||
      profile.nn_descent_iterations < 1)
    throw std::invalid_argument("Invalid spatial CAGRA schedule");
  const double reserved = 64 * compact_mib + 36.0 * k * batch;
  const double host = std::floor((ram - reserved) / lanes) -
    4.0 * batch * (1 + 2 * k) - 8 * compact_mib;
  const auto budget = std::floor(std::min({device,
    free_device - 768 * compact_mib, .94 * free_device - 256 * compact_mib}));
  if (host <= 0 || budget <= 0)
    throw std::runtime_error("Insufficient spatial CAGRA memory");
  const int minimum = 2 * compact_cagra_candidate_count(k, profile);
  if (!routing_capacity)
    routing_capacity = spatial_routing_capacity(rows, columns, k, batch,
      workers, ram, device, free_device, profile);
  if (routing_capacity < minimum || routing_capacity > rows)
    throw std::runtime_error("Invalid spatial CAGRA routing capacity");
  const auto groups = std::max(5.0, std::ceil(1.5 * rows / routing_capacity));
  if (groups > 128 || groups * minimum > rows)
    throw std::runtime_error("Insufficient spatial CAGRA partition capacity");
  SpatialBudget b{rows, columns, k, batch, workers, lanes, routing_capacity,
    static_cast<int>(groups), host, budget, free_device, profile, 0};
  // This is an independent-builder estimate. A shared team may be the
  // only way to fit. Validate its workspace against actual memberships.
  try {
    b.tile_capacity = spatial_tile_capacity(b);
  } catch (const std::runtime_error&) {
    auto shared = b;
    shared.lanes = 1;
    shared.replicas = lanes;
    shared.host *= lanes;
    spatial_tile_capacity(shared);
  }
  return b;
}

struct SpatialGroup {
  int references, extras;
  CompactCagraPlan plan;
  int logical, offset, primary;
  int queries() const { return primary + extras; }
  std::uint64_t visits() const {
    return std::uint64_t(queries()) * plan.shards;
  }
};

struct SpatialSchedule {
  SpatialBudget budget;
  std::vector<SpatialGroup> groups;
  int partitions;
  std::uint64_t output_bytes;
};

// A few bytes of RSS jitter should not reshape every index. Find the
// smallest construction cap that preserves the admitted number of shards.
// The same progressive planner is replayed by the worker at that cap.
inline CompactCagraPlan spatial_build_plan(const SpatialBudget& b, int rows) {
  const auto make = [&](int cap) {
    return compact_cagra_plan(rows, b.columns, b.k, b.batch, cap, b.host,
      b.device, b.free_device, 0, true, 1 + (b.workers - 1) / b.lanes,
      {true, static_cast<std::uint64_t>(b.device)}, true, b.profile);
  };
  auto best = make(rows);
  int low = 1 + (rows - 1) / best.shards;
  int high = best.build_shard_rows_cap;
  while (low < high) {
    const int mid = low + (high - low) / 2;
    auto trial = make(mid);
    if (trial.shards <= best.shards) {
      best = std::move(trial);
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return best;
}

inline SpatialSchedule spatial_schedule(SpatialBudget b,
    const std::vector<int>& counts, std::uint64_t disk_free) {
  const int size = static_cast<int>(counts.size() / 2);
  if (size < b.groups || size > 128 || 2U * size != counts.size())
    throw std::invalid_argument("Invalid spatial CAGRA partition counts");
  const int minimum = 2 * compact_cagra_candidate_count(b.k, b.profile);
  std::uint64_t refs = 0, total = 0;
  int view = 0;
  for (int i = 0; i < size; ++i) {
    const int n = counts[i], extra = counts[i + size];
    if (n < minimum || n > b.capacity || extra < 0 || extra > b.rows - n)
      throw std::invalid_argument("Invalid spatial CAGRA membership counts");
    refs += n;
    total += n + extra;
    view = std::max(view, n + extra);
  }
  if (refs != std::uint64_t(b.rows) || total < 2 * refs || total > 4 * refs)
    throw std::invalid_argument("Incomplete spatial CAGRA memberships");
  // Prefer independent builders. If they would cause repeated queries,
  // group cards around a shared cache and copy only the final device index.
  // Equal teams keep worker limits and the admission calculation identical.
  const auto separate = b;
  b.tile_capacity = 0;
  const int largest = *std::max_element(counts.begin(), counts.begin() + size);
  for (int copies = 1; copies <= separate.lanes &&
       (largest > b.tile_capacity || b.lanes > size); ++copies) {
    if (separate.lanes % copies) continue;
    auto trial = separate;
    trial.lanes /= copies;
    trial.replicas = copies;
    // The native worker holds exactly one primary + extra ID vector per
    // team. A team can fit even when independent builders cannot.
    trial.host = separate.host * copies - 4.0 * view;
    // All teams need enough query batches to exercise their cards.
    if (trial.host <= 0 || (copies > 1 && trial.lanes > size) ||
        largest < copies) continue;
    // Very small host budgets can fit an independent builder but lack
    // the extra batch buffers for a team. Keep the valid smaller plan.
    try {
      trial.tile_capacity = spatial_tile_capacity(trial);
    } catch (const std::runtime_error&) {
      continue;
    }
    const auto cost = [&](const SpatialBudget& candidate) {
      std::uint64_t visits = 0;
      for (int i = 0; i < size; ++i) {
        const int parts = 1 + (counts[i] - 1) / candidate.tile_capacity;
        visits += std::uint64_t(counts[i] + counts[i + size]) * parts;
      }
      return visits;
    };
    if (!b.tile_capacity || b.lanes > size || cost(trial) < cost(b))
      b = trial;
  }
  if (!b.tile_capacity)
    throw std::runtime_error("Insufficient spatial CAGRA team memory");
  std::vector<int> tiles(size);
  int tasks = 0;
  for (int i = 0; i < size; ++i) {
    tiles[i] = 1 + (counts[i] - 1) / b.tile_capacity;
    if (tiles[i] > 128 - tasks || counts[i] / tiles[i] < minimum)
      throw std::runtime_error("Spatial CAGRA tile fan-in or size exceeded");
    tasks += tiles[i];
  }
  // If the cards outnumber coarse groups, split the busiest remaining
  // reference ranges. Do not train extra centers or discard query routes.
  while (tasks < b.lanes) {
    int pick = -1;
    double best = -1;
    for (int i = 0; i < size; ++i) {
      if (counts[i] / (tiles[i] + 1) < minimum) continue;
      const double work = (double(counts[i]) + counts[i + size]) *
        counts[i] / tiles[i];
      if (work > best) { best = work; pick = i; }
    }
    if (pick < 0) throw std::runtime_error("Too few spatial references for devices");
    ++tiles[pick];
    ++tasks;
  }
  SpatialSchedule result{b, {}, size, refs * 8 * b.k};
  for (int i = 0; i < size; ++i) {
    const int primary = counts[i], extra = counts[i + size];
    result.output_bytes += std::uint64_t(primary + extra) * tiles[i] * (4 + 8 * b.k);
    for (int part = 0; part < tiles[i]; ++part) {
      const int first = std::int64_t(part) * primary / tiles[i];
      const int n = std::int64_t(part + 1) * primary / tiles[i] - first;
      auto plan = spatial_build_plan(b, n);
      const double cache = spatial_cache_charge(plan, n, b);
      const int team = 1 + (b.workers - 1) / b.lanes;
      if (!compact_cache_fits(plan, cache, b.host, true, b.k, team, b.replicas))
        throw std::runtime_error("Spatial reference cache exceeds host limit");
      result.groups.push_back({n, extra, std::move(plan), i, first, primary});
    }
  }
  if (result.output_bytes + (2ULL << 30) > disk_free)
    throw std::runtime_error("Insufficient disk for spatial CAGRA candidates");
  return result;
}

// Largest estimated search loads first. All result files are indexed by
// group, never by device or completion order.
inline std::vector<std::vector<int>> spatial_assignment(
    const SpatialSchedule& s, const std::vector<int>& devices) {
  const int lanes = s.budget.lanes;
  auto copy = devices;
  std::sort(copy.begin(), copy.end());
  if (lanes < 1 || int(copy.size()) != lanes * s.budget.replicas ||
      copy.front() < 0 ||
      std::adjacent_find(copy.begin(), copy.end()) != copy.end())
    throw std::invalid_argument("Invalid devices for spatial CAGRA schedule");
  std::vector<int> order(s.groups.size());
  std::iota(order.begin(), order.end(), 0);
  // Every primary vector must also be uploaded, indexed and packed.
  // Count one build per reference in addition to actual index visits.
  const auto work = [&](int group) {
    return s.groups[group].visits() + s.groups[group].references;
  };
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return work(a) > work(b);
  });
  std::vector<std::uint64_t> load(lanes);
  std::vector<std::vector<int>> lanes_to_groups(lanes);
  for (int group : order) {
    const auto slot = std::min_element(load.begin(), load.end()) - load.begin();
    lanes_to_groups[slot].push_back(group);
    load[slot] += work(group);
  }
  return lanes_to_groups;
}

// No R callback may enter a worker. The caller alone checks interrupts.
// Destruction of async futures joins all workers before scratch is released.
template<class Work, class Poll>
void run_spatial_schedule(const SpatialSchedule& s,
    const std::vector<int>& devices, Work work, Poll poll) {
  const auto groups = spatial_assignment(s, devices);
  std::atomic<bool> cancel{false};
  std::exception_ptr failure;
  std::mutex lock;
  const auto check = [&] {
    if (cancel.load()) throw std::runtime_error("Spatial CAGRA cancelled");
  };
  build_cagra_shards(s.budget.lanes, s.budget.workers,
    [&](int rank, int threads) {
      try {
        for (int group : groups[rank]) {
          check();
          work(group, devices[rank * s.budget.replicas], threads, check);
        }
      } catch (...) {
        std::lock_guard<std::mutex> guard(lock);
        if (!failure) failure = std::current_exception();
        cancel.store(true);
      }
      return true;
    }, [&](int, auto& task, bool) {
      try {
        while (task.wait_for(std::chrono::milliseconds(25)) !=
               std::future_status::ready) poll();
        task.get();
        poll();
      } catch (...) {
        cancel.store(true);
        throw;
      }
    });
  if (failure) std::rethrow_exception(failure);
}

} // namespace faissr
#endif
