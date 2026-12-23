// CPU mock of cuVS host-side OpenMP regions. No devices are accessed.
#include "../../src/nn_cagra_build.hpp"
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
#include <utility>

using faissr::CagraBuildTeam;
using faissr::build_cagra_shards;

void check(bool value) {
  if (!value) throw std::runtime_error("CAGRA build worker test failed");
}

template<typename F>
void reject(F callback) {
  try { callback(); } catch (const std::exception&) { return; }
  throw std::runtime_error("Invalid build did not fail closed");
}

#if defined(_OPENMP) && _OPENMP >= 200805
int size() {
  int actual = 0;
#pragma omp parallel
  {
#pragma omp single
    actual = omp_get_num_threads();
  }
  return actual;
}

void run(int total, int count, const std::vector<int>& expected) {
  std::atomic<int> active(0), arrived(0), peak(0), completed(0);
  std::atomic<bool> invalid(false);
  int next = 0, waves = 0, wave_budget = 0;
  const int ceiling = std::min(omp_get_max_threads(), omp_get_thread_limit());
  const int lanes = std::min(total, count);
  build_cagra_shards(count, total,
    [&](int rank, int limit) {
      check(limit == std::min(expected[rank], ceiling));
      check(omp_get_max_threads() == limit);
      {
        CagraBuildTeam nested(total + 8);
        check(nested.limit() == limit);
        CagraBuildTeam narrower(1);
        check(narrower.limit() == 1);
      }
      check(omp_get_max_threads() == limit);
      const int first = (rank / lanes) * lanes;
      const int wave_count = std::min(lanes, count - first);
      const auto fail = std::chrono::steady_clock::now() +
                        std::chrono::seconds(4);
#pragma omp parallel
      {
        if (omp_get_num_threads() != limit) invalid = true;
        const int live = ++active;
        auto best = peak.load();
        while (live > best && !peak.compare_exchange_weak(best, live)) {}
#pragma omp barrier
#pragma omp single
        ++arrived;
        while (arrived < first + wave_count) {
          if (std::chrono::steady_clock::now() >= fail) {
            invalid = true;
            break;
          }
          std::this_thread::yield();
        }
#pragma omp parallel
        {
          if (omp_get_num_threads() != 1) invalid = true;
        }
        --active;
      }
      ++completed;
      return std::make_pair(rank, limit);
    },
    [&](int rank, auto& future, bool last) {
      const auto x = future.get();
      check(rank == next++ && x.first == rank);
      wave_budget += x.second;
      if (last) {
        check(wave_budget <= total && active == 0 && completed == next);
        ++waves;
        wave_budget = 0;
      }
    });
  check(!invalid && peak <= total && next == count);
  check(waves == (count + lanes - 1) / lanes);
  std::cout << "budget=" << total << " shards=" << count
            << " waves=" << waves << " peak=" << peak << '\n';
}
#endif

int main() {
  auto fail = [](int, int) -> int {
    throw std::runtime_error("A rejected build was reached");
  };
  int calls = 0;
  const auto mock = [&](int, int) { return ++calls; };
  const auto take = [](int, auto& t, bool) { t.get(); };
  reject([&] { build_cagra_shards(1, 0, mock, take); });
  reject([&] { build_cagra_shards(0, 1, mock, take); });
  reject([&] { build_cagra_shards(2, -1, mock, take); });
  check(!calls);
#if defined(_OPENMP) && _OPENMP >= 200805
  const int threads = omp_get_max_threads();
  const int levels = omp_get_max_active_levels();
  check(!omp_get_dynamic() && levels >= 2);
  auto a = std::async(std::launch::async, size);
  auto b = std::async(std::launch::async, size);
  const int prior = a.get() + b.get();
  check(prior == 2 * std::min(threads, omp_get_thread_limit()) && prior > 2);
  std::cout << "old two-shard team sizes sum=" << prior << '\n';
  run(2, 2, {1, 1});
  run(5, 2, {3, 2});
  run(3, 5, {1, 1, 1, 2, 1});
  run(1, 3, {1, 1, 1});
  run(8, 2, {4, 4});
  run(17, 2, {9, 8});
  {
    CagraBuildTeam outer(1);
    int retired = 0;
    build_cagra_shards(2, 8, [](int, int limit) { return limit; },
      [&](int, auto& t, bool end) { check(t.get() == 1 && end); ++retired; });
    check(retired == 2);
    reject([&] { CagraBuildTeam bad(0); });
    check(omp_get_max_threads() == 1);
  }
  reject([&] { CagraBuildTeam guard(2); fail(0, 0); });
  check(omp_get_max_threads() == threads &&
        omp_get_max_active_levels() == levels);
  std::atomic<int> finished(0);
  reject([&] {
    build_cagra_shards(4, 2, [&](int rank, int limit) {
      if (!rank) return fail(rank, limit);
      ++finished;
      return limit;
    }, take);
  });
  check(finished == 1);
  check(omp_get_max_threads() == threads &&
        omp_get_max_active_levels() == levels);
#else
  (void)fail;
  reject([&] { build_cagra_shards(2, 2, mock, take); });
  check(!calls);
#endif
  std::cout << "PASS\n";
}
