// SPDX-License-Identifier: MIT
// Host-only coverage for concurrent scheduling, cancellation and wide totals.
#include "../../src/nn_cagra_spatial_schedule.hpp"
#include <array>
#include <iostream>
#include <thread>

using namespace faissr;

namespace {
void check(bool ok) {
  if (!ok) throw std::runtime_error("Spatial scheduling regression");
}

struct Interrupt {};
struct Failure {};
struct Active {
  std::atomic<int>& workers;
  explicit Active(std::atomic<int>& n) : workers(n) { ++workers; }
  ~Active() { --workers; }
};

// Exercise the worker futures without CUDA calls or large allocations.
void concurrent() {
  const double gib = 1024 * compact_mib;
  const auto b = spatial_budget(1000000, 96, 30, 4096, 8, 4,
    1.3125 * gib, 3.75 * gib, 90 * gib, {2, 192, 16, 64, 96});
  const auto s = spatial_schedule(b, std::vector<int>(10, 200000),
                                   std::numeric_limits<std::uint64_t>::max());
  check(s.budget.lanes == 2 && s.budget.replicas == 2);
  const auto caller = std::this_thread::get_id();
  using Clock = std::chrono::steady_clock;
  const auto deadline = Clock::now() + std::chrono::seconds(10);
  std::atomic<int> active{0}, started{0};
  std::array<std::atomic<int>, 5> seen{};
  const std::vector<int> devices{3, 1, 0, 2};
  const auto verify = [&] { check(std::this_thread::get_id() == caller); };
  run_spatial_schedule(s, devices,
    [&](int group, int device, int team, const auto& cancel) {
      check(team >= 1 && team <= b.workers / s.budget.lanes);
      check(device == 3 || device == 0);
      check(std::this_thread::get_id() != caller);
      ++seen.at(group);
      cancel();
    }, verify);
  for (auto& n : seen) check(n.load() == 1);

  const auto spin = [&](const auto& cancel) {
    while (Clock::now() < deadline) {
      cancel();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("Scheduler failed to cancel remaining work");
  };
  bool interrupted = false;
  try {
    run_spatial_schedule(s, devices,
      [&](int, int, int, const auto& cancel) {
        Active guard(active);
        ++started;
        spin(cancel);
      }, [&] { verify(); if (started.load() == 2) throw Interrupt{}; });
  } catch (const Interrupt&) { interrupted = true; }
  check(interrupted && !active.load() && started.load() == 2);

  started.store(0);
  bool failed = false;
  try {
    run_spatial_schedule(s, devices,
      [&](int, int device, int, const auto& cancel) {
        Active guard(active);
        ++started;
        if (device == 0) {
          while (started.load() < 2 && Clock::now() < deadline)
            std::this_thread::yield();
          throw Failure{};
        }
        spin(cancel);
      }, verify);
  } catch (const Failure&) { failed = true; }
  check(failed && !active.load() && started.load() == 2);
}

void wide_totals(int devices) {
  constexpr int rows = 1000000003;
  const double gib = 1024 * compact_mib;
  const auto b = spatial_budget(rows, 96, 30, 4096, 8, devices,
    10.0 * gib, 3.75 * gib, 90 * gib, {2, 192, 16, 64, 96});
  std::vector<int> counts(2 * b.groups);
  for (int i = 0; i < b.groups; ++i) {
    counts[i] = rows / b.groups + (i < rows % b.groups);
    counts[i + b.groups] = 2 * counts[i];
  }
  const auto s = spatial_schedule(b, counts,
                                  std::numeric_limits<std::uint64_t>::max());
  std::uint64_t queries = 0, references = 0;
  for (const auto& t : s.groups) {
    queries += t.queries();
    references += t.references;
  }
  check(queries >= 3ULL * rows && references == rows);
  check(s.output_bytes == 8ULL * b.k * rows + queries * (4 + 8 * b.k));
  const auto need = s.output_bytes + (2ULL << 30);
  check(spatial_schedule(b, counts, need).output_bytes == s.output_bytes);
  bool rejected = false;
  try { spatial_schedule(b, counts, need - 1); }
  catch (const std::runtime_error&) { rejected = true; }
  check(rejected);
}
} // namespace

int main() {
  concurrent();
  wide_totals(4);
  wide_totals(8);
  std::cout << "PASS group coverage, cancellation, failure, disk and wide totals\n";
}
