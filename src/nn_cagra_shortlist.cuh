// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace faissr {
namespace compact_merge {

// One block owns a query. Nonnegative float scores sort by bit pattern.
// Keep repeated keys and break ties by ID just like the host pair merge.
template<int Width>
__global__ void merge_rows(const std::uint32_t* ids, const float* scores,
    int candidates, int width, int first, int base, int size, bool initial,
    std::uint32_t* best, float* distances, unsigned char* missed) {
  using Key = unsigned long long;
  __shared__ Key exchange[Width];
  const int t = threadIdx.x;
  const int row = blockIdx.x;
  const int query = first + row;
  const int out = row * width;
  Key key = ~Key(0);
  bool found = false;
  if (t < candidates) {
    const int at = row * candidates + t;
    const auto id = ids[at];
    const auto score = scores[at];
    const bool valid = id < unsigned(size) && isfinite(score);
    const bool self = valid && id + base == unsigned(query);
    found = self || !valid || score <= 0;
    if (valid && !self && score >= 0) {
      // Normalize both signs of zero.
      const unsigned bits = score == 0 ? 0 : __float_as_uint(score);
      key = (Key(bits) << 32) | (id + base);
    }
  } else if (!initial && t - candidates < width) {
    const int at = out + t - candidates;
    if (best[at] != ~0u)
      key = (Key(__float_as_uint(distances[at])) << 32) | best[at];
  }
  const int seen = __syncthreads_or(found);
  if (!t) {
    if (query >= base && query - base < size) missed[row] = !seen;
    else if (initial) missed[row] = 0;
  }
  // Most exchanges stay in registers. The block barriers protect both
  // the shared staging area and the in-place previous shortlist.
  #pragma unroll
  for (int n = 2; n <= Width; n *= 2) {
    #pragma unroll
    for (int step = n / 2; step > 0; step /= 2) {
      Key other;
      if (step < 32) {
        other = __shfl_xor_sync(0xffffffff, key, step);
      } else {
        exchange[t] = key;
        __syncthreads();
        other = exchange[t ^ step];
        __syncthreads();
      }
      const bool take_min = ((t & n) == 0) == ((t & step) == 0);
      if ((key > other) == take_min) key = other;
    }
  }
  if (t < width) {
    best[out + t] = unsigned(key);
    distances[out + t] = __uint_as_float(unsigned(key >> 32));
  }
}
}  // namespace compact_merge
}  // namespace faissr
