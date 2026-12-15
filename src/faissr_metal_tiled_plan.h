// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#ifndef FAISSR_METAL_TILED_PLAN_H
#define FAISSR_METAL_TILED_PLAN_H

#include <algorithm>
#include <cstdint>
#include <limits>

namespace faissr_metal {

constexpr std::uint32_t kTiledMinRows = 4096;
constexpr std::uint32_t kTiledMaxRows = 4000000;
constexpr std::uint32_t kTiledJoinWidth = 64;
constexpr std::uint32_t kTiledSortWidth = 256;
constexpr std::uint64_t kTiledReserve = 128ULL * 1024 * 1024;
constexpr std::uint64_t kMetalCagraRowLimit =
  std::numeric_limits<std::int32_t>::max();

struct MetalTiledCapacity {
  std::uint32_t tile_rows = 0;
  std::uint64_t bytes = 0;
};

inline MetalTiledCapacity metal_tiled_capacity(std::uint64_t rows,
    std::uint32_t columns, std::uint32_t degree, std::uint64_t budget,
    std::uint64_t max_buffer, std::uint32_t tile_limit = kTiledMaxRows) {
  if (rows < kTiledMinRows || rows > kMetalCagraRowLimit ||
      columns == 0 || columns > 128 || degree == 0 || degree > 64) return {};

  const auto points = 4 * rows * columns;
  const auto final_edges = 4 * rows * degree;
  const auto initial_edges = 2 * final_edges;
  const auto membership = 8 * rows;
  const auto merge_rows = 2ULL * degree;
  const auto proposal = 8 * (kTiledSortWidth - merge_rows);
  // Coordinates and the initial graph remain live while tiles are built.
  const auto tile_row_bytes = 2 * columns + 16 + 8 * merge_rows +
    4 * kTiledJoinWidth + proposal;
  const auto base = points + initial_edges + membership + kTiledReserve;
  const auto other = points + kTiledReserve + std::max({
    2 * membership, initial_edges + final_edges, 2 * final_edges + 4 * rows,
    final_edges + kTiledReserve});
  if (points > max_buffer || initial_edges > max_buffer || budget < other ||
      budget < base + kTiledMinRows * tile_row_bytes) return {};

  const auto largest_tile_buffer_row = std::max(proposal, 4 * merge_rows);
  const auto tile_rows = std::min({rows, std::uint64_t(tile_limit),
    std::uint64_t((budget - base) / tile_row_bytes),
    std::uint64_t(max_buffer / largest_tile_buffer_row)});
  if (tile_rows < kTiledMinRows) return {};
  return {static_cast<std::uint32_t>(tile_rows),
    std::max(other, std::uint64_t(base + tile_rows * tile_row_bytes))};
}

}  // namespace faissr_metal

#endif
