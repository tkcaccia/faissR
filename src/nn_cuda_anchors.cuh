#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include "nn_cuda_anchors.hpp"

namespace faissr {
namespace anchor {
inline void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Buffer {
  T* ptr = nullptr;
  explicit Buffer(std::size_t n) {
    if (!n) return;  // PCA already owns the input on this device.
    if (n > SIZE_MAX / sizeof(T))
      throw std::runtime_error("Bad allocation size");
    check(cudaMalloc(&ptr, n*sizeof(T)));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { if (ptr) cudaFree(ptr); }
};

constexpr int Group = 8;
// One reference per thread. Reuse it across independent anchor queries.
template<int Width>
__global__ void squared(const float* x, const float* q, float* scores,
    int rows, int pitch, int cols, unsigned* invalid, std::size_t stride) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int g = blockIdx.y * Width;
  if (row >= rows) return;
  float sums[Width]{};
  for (int j = 0; j < cols; ++j) {
    const float v = x[static_cast<std::size_t>(j)*stride+row];
    if (!g && !isfinite(v)) atomicExch(invalid, 1u);
#pragma unroll
    for (int a=0; a<Width; ++a) {
      // The last query tile has zero padding on the device.
      const float d = __fsub_rn(v, q[(g+a)*cols+j]);
      sums[a] = __fmaf_rn(d, d, sums[a]);
    }
  }
#pragma unroll
  for (int a=0; a<Width; ++a)
    scores[static_cast<std::size_t>(g+a)*pitch+row] = sums[a];
}

// Each warp proposes any upper bound supported by 'slots' distinct,
// finite positive distances. Equal vectors always give identical keys.
__global__ void propose(const float* scores, const unsigned* blocked,
    unsigned* bound, int rows, int pitch, int slots) {
  const auto q = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const float* values = scores + static_cast<std::size_t>(q)*pitch;
  unsigned dist[8];
  constexpr unsigned inf = 0x7f800000;
#pragma unroll
  for (int a=0; a<8; ++a) {
    const int r = (i / 32) * 256 + a * 32 + lane;
    const bool ok = r < rows && !(blocked[r/32] & (1u<<lane));
    const float s = ok ? values[r] : CUDART_INF_F;
    dist[a] = (s > 0.f && isfinite(s)) ? __float_as_uint(s) : inf;
  }
  unsigned lower = 0;
  for (int step=0; step<slots; ++step) {
    unsigned key = inf;
#pragma unroll
    for (int a=0; a<8; ++a) if (dist[a] > lower) key = min(key,dist[a]);
#if __CUDA_ARCH__ >= 800
    lower = __reduce_min_sync(0xffffffffu,key);
#else
    for (int off=16; off; off/=2)
      key = min(key,__shfl_xor_sync(0xffffffffu,key,off));
    lower = key;
#endif
  }
  if (!lane) atomicMin(bound+q,lower);
}

// The mask retains every tie and every uncertain key. The host revisits
// retained references in increasing ID order with the package comparator.
__global__ void survivors(const float* scores, const unsigned* blocked,
    const unsigned* bounds, unsigned* masks, int rows, int pitch, int cols,
    unsigned* used, unsigned pair_limit, unsigned* dense, unsigned words,
    unsigned first_word) {
  const int q = blockIdx.y;
  const int i = blockIdx.x*blockDim.x+threadIdx.x;
  const unsigned lane = threadIdx.x & 31;
  float limit = CUDART_INF_F;
  const float bound = __uint_as_float(bounds[q]);
  if (isfinite(bound) && cols <= 1048573) {
    // For m = d + 3, e = m * FLT_EPSILON <= 1/8, the float
    // sum lies in (1 +/- e) D +/- m * FLT_MIN for true D. Cover
    // both comparisons with the double key, then round upward.
    // The constants are exact for m <= 2^20. Overflow retains all.
    const float m = float(cols+3);
    limit = __fmaf_ru(bound, 1.f + m*0x1p-20f, m*0x1p-123f);
  }
  const float value = i<rows ?
      scores[static_cast<std::size_t>(q)*pitch+i] : 0.f;
  const bool keep = i < rows && (value <= limit || !isfinite(value));
  const auto word = __ballot_sync(0xffffffffu,keep);
  if (lane || i >= rows) return;
  const unsigned bits = word & ~blocked[i / 32];
  const unsigned index = mask_index(q, words, first_word, i);
  if (dense) dense[index] = bits;
  if (used && bits) {
    const unsigned j = atomicAdd(used, 1u);
    if (j < pair_limit) {
      masks[2 * j] = index;
      masks[2 * j + 1] = bits;
    }
  }
}

class OnDevice {
  int original_, current_;
 public:
  explicit OnDevice(int device) : current_(device) {
    check(cudaGetDevice(&original_));
    if (original_ != current_) check(cudaSetDevice(current_));
  }
  ~OnDevice() {
    if (original_ != current_) cudaSetDevice(original_);
  }
};

int choose_rows(int requested, int columns, int groups, int padded,
                std::uint64_t limit, bool borrowed, int& batch) {
  std::size_t free = 0, total = 0;
  check(cudaMemGetInfo(&free, &total));
  const auto used = total - free;
  std::size_t room = std::min<std::size_t>(free / 4, 512u << 20);
  if (limit) room = limit <= used ? 0 :
      std::min<std::uint64_t>(room, limit - used);
  for (int n = requested; n > 0; n /= 2) {
    const std::uint64_t payload = std::uint64_t(n) * padded
        + (borrowed ? 0 : std::uint64_t(n) * columns)
        + std::uint64_t(columns) * padded + groups + 2;
    // Preserve tile boundaries even if the combined masks do not fit.
    // Reserve space for runtime allocation granularity and bookkeeping.
    while (true) {
      const auto words = std::uint64_t((n+31)/32) * batch;
      const auto masks = words * (groups+1) + (batch > 1 ? 2 * max_pairs : 0);
      if ((payload + masks) * 4 + (2u << 20) <= room) return n;
      if (batch == 1) break;
      --batch;
    }
  }
  throw std::runtime_error("CUDA anchor workspace exceeds device budget");
}

}  // namespace anchor

struct AnchorScreen::State {
  const int device, cols, groups, padded;
  int batch;
  const int pitch;
  int ranks = 0;
  anchor::Buffer<float> values, queries, scores;
  anchor::Buffer<unsigned> bits, cutoffs, masks, pairs, error;
  State(int gpu, int cap, int d, int count, const float* vectors,
        std::uint64_t limit, bool borrowed = false, int transfers = 1) :
      device(gpu), cols(d), groups(count),
      padded((count+anchor::Group-1)/anchor::Group*anchor::Group),
      batch(transfers),
      pitch(anchor::choose_rows(cap,d,count,padded,limit,borrowed,batch)),
      values(borrowed ? 0 : std::size_t(pitch)*d),
      queries(std::size_t(d)*padded),
      scores(std::size_t(pitch)*padded), bits((pitch+31)/32*batch),
      cutoffs(count), masks(std::size_t((pitch+31)/32)*count*batch),
      pairs(batch > 1 ? 2 * anchor::max_pairs : 0), error(2) {
    using anchor::check;
    const auto count_bytes = std::size_t(groups)*d*sizeof(float);
    check(cudaMemcpy(queries.ptr,vectors,count_bytes,cudaMemcpyHostToDevice));
    if (groups < padded) check(cudaMemset(
        queries.ptr + std::size_t(groups)*d, 0,
        std::size_t(padded-groups)*d*sizeof(float)));
    // A previously certified upper bound is valid for every later tile.
    check(cudaMemset(cutoffs.ptr,0xff,sizeof(unsigned)*groups));
  }
};

void AnchorScreen::bind_worker(int device) {
  anchor::check(cudaSetDevice(device));
}

AnchorScreen::AnchorScreen(int device, int max_rows, int columns, int groups,
    const float* vectors, std::uint64_t limit) : state_(nullptr) {
  if (device<0 || max_rows<1 || max_rows>16777216 ||
      columns<1 || columns>1048573 || groups<1 || groups>4096 ||
      columns>INT_MAX/((groups+7)/8*8) || !vectors ||
      sizeof(std::size_t)<8)
    throw std::invalid_argument("Invalid CUDA anchor dimensions");
  for (int i=0; i<columns*groups; ++i)
    if (!std::isfinite(vectors[i]))
      throw std::invalid_argument("Nonfinite CUDA anchor query");
  anchor::OnDevice owner(device);
  state_ = new State(device, max_rows, columns, groups, vectors, limit);
}

// PCA hands off an unmodified device matrix before centering. Allocate
// only query and screening buffers. Never retain the external pointer.
AnchorScreen::AnchorScreen(int cap, int d, int count, const float* q,
    int batch) : state_(nullptr) {
  if (cap < 1 || cap > 262144 || d < 1 || d > 4096 ||
      count < 1 || count > 1024 || !q || batch < 1 ||
      batch > anchor::max_batch || (batch > 1 && cap % 32))
    throw std::invalid_argument("Invalid borrowed CUDA anchor dimensions");
  int device = -1;
  anchor::check(cudaGetDevice(&device));
  state_ = new State(device, cap, d, count, q, 0, true, batch);
}

int AnchorScreen::device() const { return state_->device; }

AnchorScreen::~AnchorScreen() {
  int previous = -1;
  cudaGetDevice(&previous);
  const int device = state_->device;
  if (previous != device) cudaSetDevice(device);
  delete state_;
  if (previous >= 0 && previous != device) cudaSetDevice(previous);
}

int AnchorScreen::capacity() const { return state_->pitch; }
int AnchorScreen::batch_capacity() const {
  return state_->pitch * state_->batch;
}

std::uint32_t AnchorScreen::scan(const float* x, std::size_t stride, int n,
    int slots, const std::uint32_t* blocked, std::uint32_t* out,
    std::uint32_t pair_limit, bool on_device) {
  using anchor::check;
  auto& s = *state_;
  if (on_device != (s.values.ptr == nullptr))
    throw std::invalid_argument("Incorrect CUDA anchor input location");
  if (!x || !blocked || !out || n<1 || n>batch_capacity() ||
      stride<std::size_t(n) || stride>SIZE_MAX/sizeof(float)/s.cols ||
      slots<1 || slots>3 || (s.ranks && slots!=s.ranks))
    throw std::invalid_argument("Invalid CUDA anchor tile");
  anchor::OnDevice owner(s.device);
  s.ranks = slots;
  const int words = (n+31)/32;
  const auto dense = std::size_t(words) * s.groups;
  if (pair_limit > dense / 2 ||
      (s.batch > 1 && pair_limit > anchor::max_pairs))
    throw std::invalid_argument("CUDA pair buffer exceeds dense mask");
  if (!on_device) {
    for (int j=0; j<s.cols; ++j)
      check(cudaMemcpyAsync(s.values.ptr+std::size_t(j)*s.pitch,
          x+stride*j,sizeof(float)*n,cudaMemcpyHostToDevice));
    x = s.values.ptr;
    stride = s.pitch;
  }
  check(cudaMemsetAsync(s.error.ptr,0,2 * sizeof(unsigned)));
  check(cudaMemcpyAsync(s.bits.ptr,blocked,words*sizeof(unsigned),
      cudaMemcpyHostToDevice));
  // Each tile sees the same preceding cutoffs as an independent scan.
  // Keep a dense copy only when later tiles will overwrite the scores.
  auto* sparse = s.batch > 1 ? s.pairs.ptr : s.masks.ptr;
  const auto emit = [&](int first, int count, unsigned* used, unsigned* full) {
    anchor::survivors<<<dim3((count+127)/128,s.groups),128>>>(
        s.scores.ptr,s.bits.ptr + first/32,s.cutoffs.ptr,sparse,count,
        s.pitch,s.cols,used,pair_limit,full,words,first/32);
    check(cudaGetLastError());
  };
  for (int first = 0; first < n; first += s.pitch) {
    const int count = std::min(s.pitch, n - first);
    // A wide resident batch can share each feature load across twice as
    // many queries without changing any query's sequence of float FMAs.
    constexpr int wide = 2 * anchor::Group;
    if (s.batch > 1 && s.padded % wide == 0) {
      anchor::squared<wide><<<dim3((count+127)/128,s.padded/wide),128>>>(
          x + first,s.queries.ptr,s.scores.ptr,count,s.pitch,s.cols,
          s.error.ptr,stride);
    } else {
      const dim3 grid((count+127)/128,s.padded/anchor::Group);
      anchor::squared<anchor::Group><<<grid,128>>>(
          x + first,s.queries.ptr,s.scores.ptr,count,s.pitch,s.cols,
          s.error.ptr,stride);
    }
    check(cudaGetLastError());
    anchor::propose<<<dim3((count+1023)/1024,s.groups),128>>>(
        s.scores.ptr,s.bits.ptr + first/32,s.cutoffs.ptr,count,s.pitch,slots);
    check(cudaGetLastError());
    emit(first, count, s.error.ptr + 1, s.batch > 1 ? s.masks.ptr : nullptr);
  }
  unsigned info[2];
  check(cudaMemcpy(info, s.error.ptr, sizeof(info), cudaMemcpyDeviceToHost));
  if (info[0]) throw std::invalid_argument("Nonfinite reference");
  if (info[1] > pair_limit) {
    if (s.batch == 1) emit(0, n, nullptr, s.masks.ptr);
    check(cudaMemcpy(out, s.masks.ptr, dense * 4, cudaMemcpyDeviceToHost));
    return UINT32_MAX;
  }
  if (info[1]) check(cudaMemcpy(out, sparse, info[1] * 8ULL,
      cudaMemcpyDeviceToHost));
  return info[1];
}

}  // namespace faissr
