// Compile as C++ for the host checks or as CUDA for device equivalence.
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>
#ifdef __CUDACC__
#include "../../src/nn_cuda_anchors.cuh"
#else
#include "../../src/nn_cuda_anchors.hpp"
#endif

using namespace faissr;

void test_capacity() {
  const int tile = 262144;
  // The dense result, exclusions and sparse sorting pairs share the budget.
  const auto bytes = [](int b) {
    return b * 8192 * 127 * 4 + 65536 * 8;
  };
  for (int b = 2; b <= 8; ++b) {
    assert(anchor::borrow_batch(9*tile, tile, 126, bytes(b)) == b);
    assert(anchor::borrow_batch(9*tile, tile, 126, bytes(b)-1) == b-1);
  }
  assert(anchor::borrow_batch(tile, tile, 126, bytes(8)) == 1);
  assert(anchor::borrow_batch(tile+1, tile, 126, bytes(8)) == 2);
  assert(anchor::borrow_batch(9*tile, tile-1, 126, bytes(8)) == 1);
  assert(anchor::borrow_batch(512, 64, 1, 192) == 8);
  assert(anchor::borrow_batch(512, 64, 1, 191) == 7);
}

void test_mask_layout() {
  for (int rows : {1, 31, 32, 33, 64, 65, 255, 481, 512}) {
    const unsigned words = (rows+31)/32;
    std::vector<int> hits(words*11);
    for (int start = 0; start < rows; start += 64) {
      for (int q = 0; q < 11; ++q) {
        for (int j = 0; j < std::min(64, rows-start); j += 32) {
          const auto i = anchor::mask_index(q, words, start/32, j);
          assert(i / words == unsigned(q));
          assert(i % words == unsigned(start+j)/32);
          ++hits.at(i);
        }
      }
    }
    for (int n : hits) assert(n == 1);
  }
}

#ifdef __CUDACC__
// Compare every bit of the emitted masks including the partial final tile,
// exclusions, sparse append order, dense overflow and the 16-query kernel.
void test_device(int groups) {
  constexpr int tile = 1024, rows = 10*tile+37, cols = 5;
  constexpr unsigned words = (rows + 31) / 32;
  std::vector<float> x(rows*cols), q(groups*cols);
  std::vector<unsigned> blocked(words);
  for (int i = 0; i < rows; ++i) {
    if (i % 97 == 0 || i % tile == tile-1)
      blocked[i/32] |= 1u << (i%32);
    for (int j = 0; j < cols; ++j)
      x[i + j*rows] = float((rows-i)/3 + (i*j)%5);
  }
  for (int g = 0; g < groups; ++g)
    std::fill_n(q.data()+g*cols, cols, float(17*g));
  anchor::Buffer<float> gpu(x.size());
  anchor::check(cudaMemcpy(gpu.ptr, x.data(), x.size()*sizeof(float),
                           cudaMemcpyHostToDevice));
  const auto collect = [&](int b, bool force_dense) {
    AnchorScreen screen(tile, cols, groups, q.data(), b);
    assert(screen.batch_capacity() == b*tile);
    std::vector<unsigned> result(words*groups);
    bool sparse = false;
    for (int start = 0; start < rows; start += b*tile) {
      const auto n = std::min(b*tile, rows-start);
      const unsigned width = (n+31)/32;
      std::vector<unsigned> raw(width*groups);
      const auto used = screen.scan(gpu.ptr+start, rows, n, 2,
          blocked.data()+start/32, raw.data(), force_dense ? 0 : raw.size()/2,
          true);
      if (used == UINT32_MAX) {
        for (unsigned i = 0; i < raw.size(); ++i)
          result.at((i/width)*words + start/32 + i%width) = raw[i];
      } else {
        if (used) sparse = true;
        for (unsigned k = 0; k < used; ++k) {
          const auto i = raw.at(2*k);
          result.at((i/width)*words + start/32 + i%width) = raw.at(2*k+1);
        }
      }
    }
    assert(force_dense || sparse);
    return result;
  };
  const auto ref = collect(1, true);
  for (int b : {1, 3, 8}) {
    assert(collect(b, false) == ref);
    assert(collect(b, true) == ref);
  }
}
#endif

int main() {
  test_capacity();
  test_mask_layout();
  std::cout << "PASS anchor batch budgets, exclusions layout and tails\n";
#ifdef __CUDACC__
  for (int groups : {7, 13}) test_device(groups);
  std::cout << "PASS sparse and dense masks against serial CUDA tiles\n";
#endif
}
