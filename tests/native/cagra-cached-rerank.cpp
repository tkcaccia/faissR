// SPDX-License-Identifier: MIT
// Compare bounded cached reranking with ordered file reads on the same shortlist.
#include "../../src/nn_cagra_rerank.hpp"
#include <iostream>
#include <stdexcept>

using namespace faissr;

void check(bool ok) {
  if (!ok) throw std::runtime_error("Cached compact CAGRA rerank mismatch");
}

void test(int d, int threads) {
  constexpr int n = 57, rows = 19, width = 32, k = 10, base = 103;
  std::vector<float> reference(n * d), queries(rows * d);
  for (int i = 0; i < n * d; ++i) reference[i] = (i % 71) * .007f;
  for (int i = 0; i < rows * d; ++i) queries[i] = (i % 37) * .014f;
  std::vector<CompactNeighbor> candidates(rows * width);
  std::vector<float> bounds(rows * width);
  for (int i = 0; i < rows * width; ++i) {
    const int rank = i % width;
    candidates[i].second = rank >= k + (i / width) % 23 ?
      missing_compact_id : static_cast<unsigned>(base + (i * 13) % n);
    bounds[i] = rank % 3 ? 0.f : 1.e5f;
  }
  // Exercise tied distances, a duplicate seed with a nonempty tail,
  // and an incomplete seed list in the final row.
  std::copy_n(reference.data(), d, reference.data() + d);
  candidates[8 * width + 1].second = candidates[8 * width].second;
  std::fill(candidates.end() - width + k - 1, candidates.end(),
            CompactNeighbor{0.f, missing_compact_id});
  std::vector<std::uint16_t> residuals(n, 10);
  residuals[1] = compact_unbounded_residual;
  std::vector<double> ordered(candidates.size()), cached(candidates.size());
  std::vector<std::uint8_t> mask(candidates.size()), no_mask;
  std::vector<std::uint64_t> order;
  std::vector<float> windows(threads * compact_read_window_bytes / sizeof(float));
  auto fit = [&](bool use_cache, std::uint64_t& pruned) {
    const auto reader = [&](int start, int count, float* out) {
      if (use_cache || start < base || start + count > base + n) return false;
      std::copy_n(reference.data() + (start - base) * d, count * d, out);
      return true;
    };
    return compact_bounded_scores(reader, queries.data(), rows, d, k, width,
      threads, 1.0, candidates, bounds, residuals, use_cache ? no_mask : mask, order,
      use_cache ? cached : ordered, windows, pruned, base, {},
      use_cache ? reference.data() : nullptr);
  };
  std::uint64_t a = 0, b = 0;
  check(fit(false, a).complete);
  const auto stats = fit(true, b);
  check(stats.complete && !stats.calls && !stats.bytes);
  check(ordered == cached && a == b && b > 0 && no_mask.empty());
  for (int i = 8 * width + k; i < 8 * width + k + 8; ++i)
    check(std::isfinite(cached[i]));
  check(std::isinf(cached[(rows - 1) * width + k - 1]));
  for (int i : {0, width + k}) {
    const auto original = candidates[i].second;
    for (unsigned invalid : {unsigned(base - 1), unsigned(base + n),
                             missing_compact_id - 1}) {
      candidates[i].second = invalid;
      check(!fit(true, b).complete && b == a);
    }
    candidates[i].second = original;
  }
}

int main() {
  for (int d : {1, 15, 16, 17, 64, 96, 128, 1001})
    for (int threads : {1, 2, 4}) test(d, threads);
  std::cout << "PASS cached reranking, bounds, sentinels and pruning\n";
}
