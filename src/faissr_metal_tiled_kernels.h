// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT

constexpr const char* kMetalTiledSource =
R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int NND_S = 16;
constant int NND_JOIN = 64;
constant uint NND_FRESH = 0x80000000u;
constant uint NND_INVALID = 0x7fffffffu;
constant uint NND_SORT_WIDTH = 256;

inline size_t tiled_offset(uint row, uint width) {
  return size_t(row) * width;
}

inline uint nnd_slot(uint id, uint salt, uint size) {
  const uint key = (id ^ salt) * 2654435761u;
  return ((key ^ (key >> 15)) >> 1) % size;
}

inline void nnd_propose(threadgroup const int* ids, threadgroup const float* norm,
    threadgroup const float* worst, device atomic_ulong* proposals,
    uint slots, uint salt, uint r, uint c, float dot) {
  const int x = ids[r], y = ids[c];
  if ((r >= c && c < 2 * NND_S) || x < 0 || y < 0 || x == y) return;
  const float score = 1.0f / (1.0f + max(0.0f, norm[r] + norm[c] - 2.0f * dot));
  const ulong key = ulong(as_type<uint>(score)) << 32;
  if (score > worst[r]) {
    atomic_max_explicit(proposals + tiled_offset(uint(x), slots) +
      nnd_slot(uint(y), salt, slots), key | ulong(~uint(y)), memory_order_relaxed);
  }
  if (score > worst[c]) {
    atomic_max_explicit(proposals + tiled_offset(uint(y), slots) +
      nnd_slot(uint(x), salt, slots), key | ulong(~uint(x)), memory_order_relaxed);
  }
}

// Each SIMD group routes a row to two distinct centroids.
kernel void tiled_route(
    device const float* data [[buffer(0)]],
    device const float* centroids [[buffer(1)]],
    device uint2* route [[buffer(2)]],
    constant uint4& spec [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint local = group * 4u + sg;
  if (local >= spec.w) return;
  const device float* point = data + tiled_offset(spec.z + local, spec.x);
  float values[4];
  for (uint d = lane, block = 0; d < spec.x; d += 32, ++block) values[block] = point[d];
  float first = INFINITY, second = INFINITY;
  uint best = 0u, alternate = 1u;
  for (uint c = 0; c < spec.y; ++c) {
    const device float* center = centroids + tiled_offset(c, spec.x);
    float sum = 0.0f;
    for (uint d = lane, block = 0; d < spec.x; d += 32, ++block) {
      const float delta = values[block] - center[d];
      sum = fma(delta, delta, sum);
    }
    const float distance = simd_sum(sum);
    if (c == 0 || distance < first) {
      if (c != 0) { second = first; alternate = best; }
      first = distance;
      best = c;
    } else if (c == 1 || distance < second) {
      second = distance;
      alternate = c;
    }
  }
  if (lane == 0) route[spec.z + local] = uint2(best, alternate);
}

// Find the range before conversion so half-precision norms stay finite.
kernel void tiled_range(
    device const float* data [[buffer(0)]],
    device const uint* tile [[buffer(1)]],
    device atomic_uint* ranges [[buffer(2)]],
    constant uint4& spec [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = spec.z + group * 4u + sg;
  if (row >= spec.y) return;
  const device float* point = data + tiled_offset(tile[row], spec.x);
  float peak = 0.0f;
  for (uint d = lane; d < spec.x; d += 32u) {
    const float value = point[d];
    peak = isfinite(value) ? max(peak, abs(value)) : INFINITY;
  }
  peak = simd_max(peak);
  if (lane == 0) atomic_fetch_max_explicit(ranges + (row & 1023u),
    as_type<uint>(peak), memory_order_relaxed);
}

kernel void tiled_gather_half(
    device const float* data [[buffer(0)]],
    device const uint* tile [[buffer(1)]],
    device half* rows [[buffer(2)]],
    device float* norms [[buffer(3)]],
    constant uint4& spec [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = spec.z + group * 4u + sg;
  if (row >= spec.y) return;
  const float scale = as_type<float>(spec.w);
  const device float* point = data + tiled_offset(tile[row], spec.x);
  device half* output = rows + tiled_offset(row, spec.x);
  float norm = 0.0f;
  for (uint d = lane; d < spec.x; d += 32u) {
    const half value = half(point[d] * scale);
    output[d] = value;
    norm = fma(float(value), float(value), norm);
  }
  norm = simd_sum(norm);
  if (lane == 0) norms[row] = norm;
}

kernel void tiled_nnd_sample(
    device uint* ids [[buffer(0)]],
    device atomic_uint* members [[buffer(1)]],
    constant uint4& spec [[buffer(2)]],
    uint thread_id [[thread_position_in_grid]]) {
  const uint row = spec.z + thread_id;
  if (row >= spec.x) return;
  uint used_new = 0, used_old = 0;
  const uint reverse = nnd_slot(row, spec.w, NND_S);
  for (uint j = 0; j < spec.y; ++j) {
    const size_t edge = tiled_offset(row, spec.y) + j;
    const uint id = ids[edge] & NND_INVALID;
    if (id >= spec.x) continue;
    if ((ids[edge] & NND_FRESH) != 0) {
      if (used_new == NND_S) continue;
      ids[edge] = id;
      atomic_store_explicit(members + tiled_offset(row, NND_JOIN) + used_new++,
        id, memory_order_relaxed);
      atomic_fetch_min_explicit(members + tiled_offset(id, NND_JOIN) +
        NND_S + reverse, row, memory_order_relaxed);
    } else if (used_old < NND_S) {
      atomic_store_explicit(members + tiled_offset(row, NND_JOIN) + 2 * NND_S + used_old++,
        id, memory_order_relaxed);
      atomic_fetch_min_explicit(members + tiled_offset(id, NND_JOIN) +
        3 * NND_S + reverse, row, memory_order_relaxed);
    }
  }
}

inline void tiled_bitonic(threadgroup float* score, threadgroup uint* ids,
    threadgroup uint* flags, uint lid, bool descending) {
  for (uint span = 2; span <= NND_SORT_WIDTH; span <<= 1) {
    for (uint step = span >> 1; step > 0; step >>= 1) {
      const uint peer = lid ^ step;
      if (peer > lid) {
        const float left = score[lid], right = score[peer];
        const uint a = ids[lid], b = ids[peer];
        const bool first = left == right ? a < b : (descending ? left > right : left < right);
        if (((lid & span) == 0) != first) {
          score[lid] = right;
          score[peer] = left;
          ids[lid] = b;
          ids[peer] = a;
          if (flags != nullptr) {
            const uint flag = flags[lid];
            flags[lid] = flags[peer];
            flags[peer] = flag;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Each row is read into threadgroup storage before that same row is replaced.
kernel void tiled_nnd_update(
    device uint* graph [[buffer(0)]],
    device float* scores [[buffer(1)]],
    device const ulong* proposals [[buffer(2)]],
    device atomic_uint* changes [[buffer(3)]],
    constant uint4& spec [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  const uint row = spec.z + group, degree = spec.y;
  const size_t base = tiled_offset(row, degree);
  threadgroup float score[NND_SORT_WIDTH];
  threadgroup uint ids[NND_SORT_WIDTH];
  threadgroup uint flags[NND_SORT_WIDTH];
  threadgroup atomic_uint any_new;
  if (lid == 0) atomic_store_explicit(&any_new, 0u, memory_order_relaxed);
  if (lid < degree) ids[lid] = graph[base + lid] & NND_INVALID;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float value = 0.0f;
  uint id = NND_INVALID, fresh = 0;
  if (lid < degree) {
    id = ids[lid];
    if (id < spec.x) {
      value = scores[base + lid];
      fresh = graph[base + lid] & NND_FRESH;
    }
  } else {
    const ulong proposal = proposals[tiled_offset(row, NND_SORT_WIDTH - degree) + lid - degree];
    if (proposal != 0) {
      const uint candidate = ~uint(proposal);
      bool known = false;
      for (uint j = 0; j < degree && !known; ++j) known = ids[j] == candidate;
      if (!known) {
        id = candidate;
        value = as_type<float>(uint(proposal >> 32));
        fresh = NND_FRESH | 1u;
        atomic_store_explicit(&any_new, 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(&any_new, memory_order_relaxed) == 0u) return;
  score[lid] = value;
  ids[lid] = id;
  flags[lid] = fresh;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tiled_bitonic(score, ids, flags, lid, true);
  if (lid < degree) {
    graph[base + lid] = ids[lid] | (flags[lid] & NND_FRESH);
    scores[base + lid] = score[lid];
  }
  const uint updated = simd_sum(lid < degree ? flags[lid] & 1u : 0u);
  if (lid % 32u == 0 && updated != 0u)
    atomic_fetch_add_explicit(changes + (row & 1023u), updated, memory_order_relaxed);
}

// Map local IDs back to the full reference, score in float32, and replace
// each global row in place. A tile contains each of its rows only once.
kernel void tiled_merge_global(
    device const float* data [[buffer(0)]],
    device const uint* tile [[buffer(1)]],
    device const uint* tile_graph [[buffer(2)]],
    device uint* full_graph [[buffer(3)]],
    constant uint4& spec [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  const uint tile_row = spec.w + group;
  const uint row = tile[tile_row], degree = spec.z;
  const size_t base = tiled_offset(row, degree);
  threadgroup float point[128];
  threadgroup float score[NND_SORT_WIDTH];
  threadgroup uint ids[NND_SORT_WIDTH];
  if (lid < spec.y) point[lid] = data[tiled_offset(row, spec.y) + lid];
  uint id = spec.x;
  if (lid < degree) {
    id = full_graph[base + lid];
  } else if (lid < 2 * degree) {
    const uint v = tile_graph[tiled_offset(tile_row, degree) + lid - degree] & NND_INVALID;
    if (v != NND_INVALID) id = tile[v];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float distance = INFINITY;
  if (id < spec.x && id != row) {
    const device float* candidate = data + tiled_offset(id, spec.y);
    distance = 0.0f;
    for (uint d = 0; d < spec.y; ++d) {
      const float delta = point[d] - candidate[d];
      distance = fma(delta, delta, distance);
    }
  } else {
    id = spec.x;
  }
  score[lid] = distance;
  ids[lid] = id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tiled_bitonic(score, ids, nullptr, lid, false);
  if (lid == 0) {
    uint count = 0;
    uint previous = spec.x;
    for (uint i = 0; i < NND_SORT_WIDTH && count < degree; ++i) {
      const uint candidate = ids[i];
      if (candidate == spec.x) break;
      if (candidate != previous) full_graph[base + count++] = candidate;
      previous = candidate;
    }
    while (count < degree) full_graph[base + count++] = spec.x;
  }
}
)METAL"
#include "faissr_metal_tiled_join.h"
;
