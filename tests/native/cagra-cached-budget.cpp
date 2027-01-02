// SPDX-License-Identifier: MIT
// Host-only. Cache admission must replace, not duplicate, streaming scratch.
#include "../../src/nn_cagra_spatial_schedule.hpp"
#include <climits>
#include <iostream>

using namespace faissr;
void check(bool ok) {
  if (!ok) throw std::runtime_error("Cached seed accounting regression");
}
template<class Fn> void rejects(Fn fn) {
  try { fn(); } catch (const std::invalid_argument&) { return; }
  check(false);
}

int main() {
  for (int k = 1; k <= 1023; ++k) {
    unsigned slots = 1;
    while (slots < 2u * unsigned(k)) slots *= 2;
    check((1u << compact_seed_bits(k)) == slots);
  }
  for (int k : {INT_MIN, -1, 0, 1024, INT_MAX})
    rejects([&] { compact_seed_bits(k); });
  check(compact_expand::ExactTies::bytes(INT_MAX) == 12ULL * INT_MAX);
  const double gib = 1024 * compact_mib;
  constexpr int k = 30, n = 8192, d = 96, threads = 8;
  const auto make = [=](bool ordered, bool bounded, int batch) {
    return compact_cagra_plan(n, d, k, batch, n, 8 * gib, 8 * gib,
      16 * gib, 0, ordered, threads, {}, bounded, {2, 192, 16, 64, 96});
  };
  const auto plain = make(false, false, 4096);
  const auto ordered = make(true, false, 4096);
  const auto p = make(true, true, 4096);
  const double seed = 4 * k * threads;
  const double sets = 8 * 64 * threads;
  check(plain.host_input_and_batch_bytes ==
    4.0 * n * d + 8.0 * 4096 * (64 + 96 + k));
  check(ordered.host_input_and_batch_bytes == plain.host_input_and_batch_bytes +
    16.0 * 4096 * 96 + 4.0 * 4096 * d + 65536.0 * threads);
  check(p.host_input_and_batch_bytes == ordered.host_input_and_batch_bytes +
    2.0*n + 9.0*4096*96 + 2.0*4096 + (n/128)*16 + seed);
  const auto buffers = compact_cached_buffers(p, k, threads);
  check(buffers == p.host_input_and_batch_bytes + 3136);
  const double cache = 4.0 * n * d;
  const double threshold = cache + buffers + 256 * compact_mib;
  for (bool routed : {false, true}) {
    check(compact_cache_fits(p, cache, threshold, routed, k, threads));
    check(!compact_cache_fits(p, cache, threshold-1, routed, k, threads));
  }
  for (int copies : {1, 2, 4, 8}) {
    SpatialBudget b{n, d, k, 4096, threads, 1, n, 5, 8*gib, 8*gib,
      16*gib, {2,192,16,64,96}, n, copies};
    const double per_copy = p.host_input_and_batch_bytes - seed - 2.0*n -
      4.0*n*d + compact_mib;
    const double expansion =
      compact_expand::workspace_bytes(p.batch_rows, p.shortlist, threads/copies);
    const auto actual = compact_cached_buffers(p,k,threads,copies) +
      spatial_cache_charge(p,n,b);
    check(actual == p.host_input_and_batch_bytes - seed + sets + cache +
      copies*expansion + (copies-1)*per_copy);
    const auto ties = compact_expand::ExactTies::bytes(n);
    const auto wanted = spatial_cache_charge(p, n, b) + ties;
    const auto total = actual + ties + 256 * compact_mib;
    check(compact_cache_fits(p, wanted, total, true, k, threads, copies));
    check(!compact_cache_fits(p, wanted, total - 1, true, k, threads, copies));
    const auto small = make(true,true,1);
    check(compact_cached_buffers(small,k,threads,copies) ==
      small.host_input_and_batch_bytes - seed + copies*512);
  }
  // Do not assume the largest shard is first. The cache must coexist
  // with every remaining build, even when an earlier shard is smaller.
  auto staged = p;
  staged.shard_sizes = {1024, 4096, 2048, 1024};
  staged.planned_peak_host_build_bytes = staged.host_input_and_batch_bytes +
    4096 * compact_nd_host_bytes_per_row;
  for (const int rows : {0, 1024, 2048, 4096}) {
    const double budget = staged.host_input_and_batch_bytes + cache +
      rows * compact_nd_host_bytes_per_row + 256 * compact_mib;
    double peak = staged.planned_peak_host_build_bytes;
    const int expected = rows == 4096 ? n : rows == 2048 ? 3072 : rows;
    check(compact_cache_upload_rows(staged, cache, budget, peak) == expected);
    check(peak <= budget);
    if (rows) {
      check(peak == std::max(staged.planned_peak_host_build_bytes,
                             budget - 256 * compact_mib));
      check(compact_cache_upload_rows(staged, cache, budget - 1, peak) < expected);
    }
  }
  double peak = p.planned_peak_host_build_bytes;
  check(compact_cache_upload_rows(p, cache, 8 * gib, peak) == n);
  check(peak == p.planned_peak_host_build_bytes + cache);
  // A batch count times a replica count can exceed a signed integer.
  auto large = p;
  large.host_input_and_batch_bytes = 4.0 * 1023 * INT_MAX + 7;
  check(compact_cached_buffers(large,1023,INT_MAX,INT_MAX) ==
    7.0 + 16384.0 * INT_MAX);
  rejects([&] { compact_cached_buffers(p,30,0); });
  rejects([&] { compact_cached_buffers(p,30,8,9); });
  rejects([&] { compact_cached_buffers(p,30,8,0); });
  std::cout << "PASS cached seed sizing, admission, replicas and overflow\n";
}
