// SPDX-FileCopyrightText: 2026 mikepapadim
// SPDX-FileCopyrightText: DataStax, Inc.
// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: Apache-2.0
//
// SIMD-group join adapted from mlxvs src/nnd_kernels.h at 7683358d7132bcba6ef9a7cd9c4a656dce61134d,
// a port of JVector jvector-gpu. faissR binds native Metal buffers, batches dispatches
// and uses atomic score/ID proposals. See inst/THIRD-PARTY-NOTICES.

R"METAL(
kernel void tiled_nnd_join(
    device const half* rows [[buffer(0)]],
    device const float* norms [[buffer(1)]],
    device const float* graph_scores [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device atomic_ulong* proposals [[buffer(4)]],
    constant uint* params [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint g [[simdgroup_index_in_threadgroup]]) {

  const uint GROUP = 256;
  const uint TILE = 64;
  const uint LDS = TILE + 8;  // padded row stride of the FP16 staging, against bank conflicts
  uint node = params[4] + group;
  int dim = params[1];
  int k = params[2];
  int p = params[3];
  int salt = params[6];

  threadgroup int ids[NND_JOIN];
  threadgroup float norm[NND_JOIN];
  threadgroup float worst[NND_JOIN];
  threadgroup half a[NND_JOIN * LDS];
  // the join's 32 x 64 scores go out in two halves of 16 rows: Metal allows 32 KB of threadgroup memory
  threadgroup float out[NND_S * NND_JOIN];

  // each member, its squared norm and its list's worst score, read once
  if (lid < (uint)NND_JOIN) {
    int id = members[(size_t)node * NND_JOIN + lid];
    ids[lid] = id;
    norm[lid] = id >= 0 ? norms[id] : 0.0f;
    worst[lid] = id >= 0 ? graph_scores[(size_t)id * k + k - 1] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint row_block = g / 2;
  uint col_block = (g % 2) * 4;
  simdgroup_float8x8 m0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 m1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 m2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 m3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int k0 = 0; k0 < dim; k0 += (int)TILE) {
    // dimensions k0 .. k0 + TILE - 1 of the members (zero past dim or for an empty member), two per load when dim is
    // even
    if ((dim & 1) == 0) {
      for (uint e = lid; e < NND_JOIN * (TILE / 2); e += GROUP) {
        uint row = e / (TILE / 2);
        uint w = e - row * (TILE / 2);
        int id = ids[row];
        int d = k0 + 2 * (int)w;
        half2 v = half2(0.0h);
        if (id >= 0 && d < dim) {
          size_t at = (size_t)id * dim + d;
          v = half2(rows[at], rows[at + 1]);
        }
        a[row * LDS + 2 * w] = v.x;
        a[row * LDS + 2 * w + 1] = v.y;
      }
    } else {
      for (uint e = lid; e < NND_JOIN * TILE; e += GROUP) {
        uint row = e / TILE;
        uint kk = e - row * TILE;
        int id = ids[row];
        int d = k0 + (int)kk;
        a[row * LDS + kk] = id >= 0 && d < dim ? rows[(size_t)id * dim + d] : 0.0h;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < TILE; kk += 8) {
      simdgroup_half8x8 x;
      simdgroup_half8x8 bt;
      simdgroup_load(x, a + row_block * 8 * LDS + kk, LDS);
      simdgroup_load(bt, a + (col_block + 0) * 8 * LDS + kk, LDS, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(m0, x, bt, m0);
      simdgroup_load(bt, a + (col_block + 1) * 8 * LDS + kk, LDS, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(m1, x, bt, m1);
      simdgroup_load(bt, a + (col_block + 2) * 8 * LDS + kk, LDS, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(m2, x, bt, m2);
      simdgroup_load(bt, a + (col_block + 3) * 8 * LDS + kk, LDS, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(m3, x, bt, m3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // the 32 x 64 dot products, 16 rows at a time (row blocks 0-1, then 2-3), row-major, then one proposal test per pair
  for (uint half_rows = 0; half_rows < 2; ++half_rows) {
    if (row_block / 2 == half_rows) {
      uint at = (row_block % 2) * 8 * NND_JOIN + col_block * 8;
      simdgroup_store(m0, out + at + 0, NND_JOIN);
      simdgroup_store(m1, out + at + 8, NND_JOIN);
      simdgroup_store(m2, out + at + 16, NND_JOIN);
      simdgroup_store(m3, out + at + 24, NND_JOIN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lid; e < NND_S * NND_JOIN; e += GROUP) {
      uint r = e / NND_JOIN;
      nnd_propose(ids, norm, worst, proposals, p, salt, half_rows * NND_S + r, e - r * NND_JOIN, out[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)METAL"
