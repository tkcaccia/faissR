// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#include "../../src/faissr_metal_group_plan.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>

using namespace faissr_metal;

constexpr std::uint64_t gib = 1024ULL * 1024 * 1024;
constexpr std::uint64_t mib = 1024ULL * 1024;

MetalTiledCapacity old_tiled_capacity(std::uint32_t rows, std::uint32_t cols,
    std::uint32_t degree, double cap, double array_limit) {
  const auto points = 4.0 * rows * cols;
  const auto initial = 8.0 * rows * degree;
  const auto final = 4.0 * rows * degree;
  const auto membership = 8.0 * rows;
  const auto merge = 2.0 * degree;
  const auto proposal = 8.0 * (256 - merge);
  const auto row_bytes = 2.0 * cols + 16 + 8 * merge + 4 * 64 + proposal;
  const auto reserve = 128.0 * 1024 * 1024;
  const auto base = points + initial + membership + reserve;
  const auto other = points + reserve + std::max({2 * membership,
    initial + final, 2 * final + 4.0 * rows, final + reserve});
  if (cap < other || points > array_limit || initial > array_limit ||
      cap < base + 4096 * row_bytes) return {};
  const auto tile_rows = std::min({double(rows), 4000000.0,
    std::floor((cap - base) / row_bytes),
    std::floor(array_limit / std::max(proposal, 4 * merge))});
  if (tile_rows < 4096) return {};
  return {std::uint32_t(tile_rows),
    std::uint64_t(std::max(other, base + tile_rows * row_bytes))};
}

void verify_layout(const MetalCagraGroupRequest& req,
                   const MetalCagraGroupPlan& plan) {
  assert(plan.kind == MetalCagraPlanKind::grouped && plan.groups >= 2);
  assert(plan.peak_bytes <= req.available_bytes);
  assert(plan.peak_bytes == std::max(plan.build_bytes,
                                     plan.search_and_merge_bytes));
  std::uint64_t offset = 0;
  for (std::uint64_t i = 0; i < plan.groups; ++i) {
    const auto group = plan.group(i);
    assert(group.first == offset && group.rows > req.k);
    assert(group.rows >= kTiledMinRows && group.rows <= req.max_group_rows);
    assert(group.rows >= plan.group(0).rows - 1);
    const auto phase = metal_group_phase(req, group.rows);
    assert(phase.build && phase.build <= plan.build_bytes);
    assert(phase.search_and_merge <= plan.search_and_merge_bytes);
    offset += group.rows;
  }
  assert(offset == req.rows && plan.group(plan.groups).rows == 0);
  assert(plan.graph_bytes == 8 * req.rows * req.k);
}

std::uint64_t brute_group_count(const MetalCagraGroupRequest& req) {
  for (std::uint64_t groups = 2; groups <= req.rows / kTiledMinRows; ++groups) {
    const auto small = req.rows / groups;
    const auto large = 1 + (req.rows - 1) / groups;
    if (large <= req.max_group_rows && metal_group_phase(req, small).build &&
        metal_group_phase(req, large).build) return groups;
  }
  return 0;
}

void verify_tile_boundaries() {
  // Same input and working-set budget as the automatic Metal merge test.
  constexpr std::uint64_t rows = 65536;
  const auto plan = metal_tiled_capacity(rows, 17, 64, 296 * mib, gib);
  assert(plan.tile_rows >= kTiledMinRows && plan.tile_rows < rows);
  assert(plan.bytes <= 296 * mib);
  const auto full = metal_tiled_capacity(rows, 17, 64, gib, gib);
  assert(full.tile_rows == rows);
  assert(metal_tiled_capacity(rows, 17, 64, full.bytes, gib).tile_rows == rows);
  assert(metal_tiled_capacity(rows, 17, 64, full.bytes - 1, gib).tile_rows ==
         rows - 1);

  // The proposal buffer needs 1024 bytes per tile row at degree 64.
  assert(metal_tiled_capacity(6400, 17, 64, gib, 4 * mib).tile_rows == 4096);
  assert(!metal_tiled_capacity(6400, 17, 64, gib, 4 * mib - 1).tile_rows);
  assert(metal_tiled_capacity(5000000, 17, 64, 32 * gib, 8 * gib).tile_rows ==
         4000000);
}

int main() {
  verify_tile_boundaries();
  const MetalCagraGroupRequest big{50000000, 96, 30, 28 * gib, 16 * gib,
    64, 48, 5000000};
  const auto greedy = metal_cagra_group_plan(big);
  verify_layout(big, greedy);
  assert(greedy.groups == 2);
  assert(greedy.group(1).first == 25000000);

  auto calibrated = big;
  calibrated.max_group_rows = 12500000;
  const auto four = metal_cagra_group_plan(calibrated);
  verify_layout(calibrated, four);
  assert(four.groups == 4);
  assert(four.group(3).first == 37500000);
  assert(four.build_bytes == 19882217728ULL);
  assert(four.graph_bytes == 12000000000ULL);
  std::cout << "50M / 28 GiB: greedy " << greedy.groups << " groups, "
            << greedy.peak_bytes << " bytes; calibrated " << four.groups
            << " groups, " << four.peak_bytes << " bytes (build), "
            << four.search_and_merge_bytes << " bytes (search and merge)\n";

  auto capped_buffers = big;
  capped_buffers.max_buffer_bytes = 8 * gib;
  const auto three = metal_cagra_group_plan(capped_buffers);
  verify_layout(capped_buffers, three);
  assert(three.groups == 3 && three.group(2).rows == 16666666);

  auto tail = calibrated;
  tail.rows += 3;
  ++tail.max_group_rows;
  const auto four_tail = metal_cagra_group_plan(tail);
  verify_layout(tail, four_tail);
  assert(four_tail.groups == 4);
  assert(four_tail.group(0).rows == 12500001);
  assert(four_tail.group(3).rows == 12500000);
  assert(four_tail.group(3).first == 37500003);

  auto smaller = big;
  smaller.rows = 1000000;
  smaller.max_group_rows = 120000;
  const auto full = metal_cagra_group_plan(smaller);
  assert(full.kind == MetalCagraPlanKind::full_reference);
  assert(full.groups == 1 && full.group(0).rows == smaller.rows);

  auto tight = big;
  tight.rows = 2000003;
  tight.max_buffer_bytes = 64 * mib;
  verify_layout(tight, metal_cagra_group_plan(tight));
  --tight.max_buffer_bytes;  // The 1024-query Metal visit table will not fit.
  assert(metal_cagra_group_plan(tight).kind == MetalCagraPlanKind::unavailable);
  tight.max_buffer_bytes = 2 * gib;
  tight.available_bytes = 128 * mib;
  assert(metal_cagra_group_plan(tight).kind == MetalCagraPlanKind::unavailable);
  tight = big;
  tight.max_group_rows = tight.k;
  assert(metal_cagra_group_plan(tight).kind == MetalCagraPlanKind::unavailable);

  auto phase_limit = smaller;
  phase_limit.columns = 1;
  phase_limit.small_degree = 1;
  const auto phase = metal_group_phase(phase_limit, kTiledMinRows);
  assert(phase.search_and_merge == 202249160);
  phase_limit.available_bytes = phase.build;
  assert(metal_group_phase(phase_limit, kTiledMinRows).build > 0);
  --phase_limit.available_bytes;
  assert(!metal_group_phase(phase_limit, kTiledMinRows).build);

  auto oversized = big;
  oversized.rows = kMetalCagraRowLimit;
  oversized.max_group_rows = 12500000;
  const auto long_rows = metal_cagra_group_plan(oversized);
  verify_layout(oversized, long_rows);
  assert(long_rows.group(long_rows.groups - 1).first > 2000000000);
  assert(long_rows.graph_bytes > (1ULL << 32));
  ++oversized.rows;
  assert(metal_cagra_group_plan(oversized).kind ==
         MetalCagraPlanKind::unavailable);

  std::mt19937 random(42);
  unsigned brute_comparisons = 0;
  unsigned legacy_comparisons = 0;
  for (unsigned i = 0; i < 2000; ++i) {
    const auto rows = std::uint32_t(4096 + random() % 60000000);
    const auto cols = std::uint32_t(1 + random() % 128);
    const auto degree = std::uint32_t(1 + random() % 64);
    const auto budget = 1 + random() % 32 * gib + random();
    const auto buffer = 1 + random() % 16 * gib + random();
    const auto current = metal_tiled_capacity(rows, cols, degree, budget,
                                             buffer);
    const auto old = old_tiled_capacity(rows, cols, degree,
      static_cast<double>(budget), static_cast<double>(buffer));
    assert(current.tile_rows == old.tile_rows && current.bytes == old.bytes);
    ++legacy_comparisons;

    const MetalCagraGroupRequest sample{25000 + random() % 100000, cols, 30,
      185 * mib + random() % (105 * mib), 128 * mib, 64, 16,
      4096 + random() % 20000, 4096 + random() % 25000};
    const auto choice = metal_cagra_group_plan(sample);
    if (choice.kind == MetalCagraPlanKind::full_reference) continue;
    assert(brute_group_count(sample) == choice.groups);
    if (choice.groups) verify_layout(sample, choice);
    ++brute_comparisons;
  }
  assert(brute_comparisons > 200);
  std::cout << "PASS: " << legacy_comparisons << " legacy planner checks, "
            << brute_comparisons << " brute-force grouped-plan checks.\n";
}
