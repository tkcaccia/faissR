// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#ifndef FAISSR_METAL_GROUP_PLAN_H
#define FAISSR_METAL_GROUP_PLAN_H

#include "faissr_metal_tiled_plan.h"

namespace faissr_metal {

constexpr std::uint64_t kMetalCagraQueryRows = 1024;
constexpr std::uint64_t kMetalCagraVisitSlots = 16384;

enum class MetalCagraPlanKind { unavailable, full_reference, grouped };

struct MetalCagraGroup {
  std::uint64_t first = 0;  // Zero-based row offset in the original input.
  std::uint64_t rows = 0;
};

struct MetalCagraGroupRequest {
  std::uint64_t rows;
  std::uint32_t columns, k;
  // Working memory remaining after existing device allocations and headroom.
  std::uint64_t available_bytes, max_buffer_bytes;
  // Use the same shape-based degree policy as the builder.
  std::uint32_t small_degree, large_degree;
  std::uint64_t degree_change_rows, max_group_rows = kMetalCagraRowLimit;
  std::uint32_t tile_limit = kTiledMaxRows;
};

struct MetalCagraGroupPlan {
  MetalCagraPlanKind kind = MetalCagraPlanKind::unavailable;
  std::uint64_t rows = 0, groups = 0, graph_bytes = 0;
  std::uint64_t build_bytes = 0, search_and_merge_bytes = 0;
  std::uint64_t peak_bytes = 0;

  MetalCagraGroup group(std::uint64_t index) const {
    if (index >= groups) return {};
    const auto base = rows / groups, extra = rows % groups;
    return {index * base + std::min(index, extra),
      base + (index < extra)};
  }
};

inline std::uint32_t metal_group_degree(const MetalCagraGroupRequest& request,
    std::uint64_t rows) {
  return rows < request.degree_change_rows ?
    request.small_degree : request.large_degree;
}

struct MetalCagraGroupPhase {
  std::uint64_t build = 0, search_and_merge = 0;
};

inline std::uint64_t metal_group_host_batch(std::uint32_t columns,
    std::uint32_t k) {
  constexpr auto batch = kMetalCagraQueryRows;
  const auto merge_rows = std::min(batch, std::min(
    std::uint64_t{10000}, std::uint64_t{1000000} / k));
  // R output, file reads, merge I/O and per-row deduplication coexist.
  const auto merge_row = 8 * (2ULL * k + 1) + 16ULL * k;
  return 4 * batch * columns + 12 * batch * k + 20 * batch +
    8 * merge_rows * k + merge_row;
}

inline MetalCagraGroupPhase metal_group_phase(
    const MetalCagraGroupRequest& request, std::uint64_t rows) {
  const auto degree = metal_group_degree(request, rows);
  const auto build = metal_tiled_capacity(rows, request.columns, degree,
    request.available_bytes, request.max_buffer_bytes, request.tile_limit);
  if (!build.tile_rows) return {};

  constexpr auto batch = kMetalCagraQueryRows;
  const auto queries = 4 * batch * request.columns;
  const auto visits = 4 * batch * kMetalCagraVisitSlots;
  const auto metal_results = 8 * batch * request.k;
  const auto largest = std::max({queries, visits,
    4 * batch * (request.k + std::uint64_t{1})});
  // Retain one index, one device query buffer and one file read buffer.
  // The R return and the existing disk merge block coexist with the index.
  const auto search = 4 * rows * (request.columns + degree) + queries +
    visits + metal_results + metal_group_host_batch(request.columns, request.k) +
    kTiledReserve;
  if (largest > request.max_buffer_bytes || search > request.available_bytes) {
    return {};
  }
  return {build.bytes, search};
}

inline std::uint64_t metal_group_capacity(const MetalCagraGroupRequest& request,
    std::uint64_t first, std::uint64_t last) {
  if (first > last || !metal_group_phase(request, first).build) return 0;
  // Within one degree regime, admission is monotone in the group row count.
  while (first < last) {
    const auto middle = first + (last - first + 1) / 2;
    if (metal_group_phase(request, middle).build) first = middle;
    else last = middle - 1;
  }
  return first;
}

inline MetalCagraGroupPlan metal_balanced_group_plan(
    const MetalCagraGroupRequest& request, std::uint64_t capacity,
    std::uint64_t minimum) {
  if (capacity < minimum) return {};
  const auto groups = std::max(std::uint64_t{2},
    1 + (request.rows - 1) / capacity);
  const auto small = request.rows / groups;
  const auto large = 1 + (request.rows - 1) / groups;
  if (small < minimum || large > capacity) return {};
  const auto a = metal_group_phase(request, small);
  const auto b = metal_group_phase(request, large);
  if (!a.build || !b.build) return {};
  const auto build = std::max(a.build, b.build);
  const auto search = std::max(a.search_and_merge, b.search_and_merge);
  return {MetalCagraPlanKind::grouped, request.rows, groups,
    8 * request.rows * request.k, build, search, std::max(build, search)};
}

inline MetalCagraGroupPlan metal_cagra_group_plan(
    const MetalCagraGroupRequest& request) {
  if (request.rows > kMetalCagraRowLimit || request.k == 0 ||
      request.k > 128 || request.k >= request.rows ||
      request.columns == 0 || request.columns > 128 ||
      request.degree_change_rows == 0) return {};
  const auto full = metal_tiled_capacity(request.rows, request.columns,
    metal_group_degree(request, request.rows), request.available_bytes,
    request.max_buffer_bytes, request.tile_limit);
  if (full.tile_rows) {
    return {MetalCagraPlanKind::full_reference, request.rows, 1,
      8 * request.rows * request.k, full.bytes, 0, full.bytes};
  }

  const auto minimum = std::max(std::uint64_t{kTiledMinRows},
    std::uint64_t{request.k} + 1);
  const auto ceiling = std::min(request.rows - 1, request.max_group_rows);
  const auto small_capacity = metal_group_capacity(request, minimum,
    std::min(ceiling, request.degree_change_rows - 1));
  const auto large_capacity = metal_group_capacity(request,
    std::max(minimum, request.degree_change_rows), ceiling);
  const auto capacity = std::max(small_capacity, large_capacity);
  const auto plan = metal_balanced_group_plan(request, capacity, minimum);
  if (plan.kind == MetalCagraPlanKind::grouped || capacity == small_capacity) {
    return plan;
  }
  // A balance with more groups can avoid the degree step at the boundary.
  return metal_balanced_group_plan(request, small_capacity, minimum);
}

}  // namespace faissr_metal

#endif
