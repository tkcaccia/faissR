#ifndef FAISSR_NN_CAGRA_UNION_HPP
#define FAISSR_NN_CAGRA_UNION_HPP

#include <cstdint>
#include <cstddef>
#include <limits>

#if defined(__CUDACC__)
#define FAISSR_UNION_FN __host__ __device__ __forceinline__
#else
#define FAISSR_UNION_FN inline
#endif

namespace faissr {

// Private measurement candidate. Admission follows the existing automatic
// two-owner plan, with no change to explicit construction requests.
inline bool owner_union_trial(bool reuse, int cards, int requested,
                              bool explicit_effort) {
  return reuse && (cards == 2 || cards == 4 || cards == 8) &&
    requested == 20 && !explicit_effort;
}

// The existing 31-slot device buffer holds the local traversal until the
// warp has reranked its union with 64 unpruned NN-descent IDs. All lanes
// execute this loop, keeping the same row, lane and reduction order.
namespace owner_union {
constexpr int raw = 64;
constexpr int walk = 31;
constexpr int width = 128;
constexpr std::uint32_t pad = UINT32_MAX;

FAISSR_UNION_FN std::uint32_t read_id(const std::uint32_t* input,
    const std::int64_t* local, int i, int n) {
  const std::int64_t id = i < raw ? std::int64_t(input[i]) : local[i - raw];
  return id >= 0 && id < n ? std::uint32_t(id) : pad;
}

// Each comparator pair belongs to a single lane. Lanes run two disjoint
// groups of 32 pairs per stage. Squared distances precede the ID tie-break.
FAISSR_UNION_FN void compare(float* d, std::uint32_t* ids,
                             int stage, int stride, int pair) {
  const int a = pair / stride * (2 * stride) + pair % stride;
  const int b = a + stride;
  const float da = d[a], db = d[b];
  const auto ia = ids[a], ib = ids[b];
  const bool greater = da > db || (da == db && ia > ib);
  if (greater != bool(a & stage)) {
    d[a] = db;
    d[b] = da;
    ids[a] = ib;
    ids[b] = ia;
  }
}

FAISSR_UNION_FN bool unique(const std::uint32_t* ids, int at) {
  return ids[at] != pad && (!at || ids[at] != ids[at - 1]);
}
}
}
#undef FAISSR_UNION_FN
#endif
