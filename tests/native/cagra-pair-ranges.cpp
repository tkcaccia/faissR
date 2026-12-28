#include "../../src/nn_cagra_owner.hpp"
#include "../../src/nn_cagra_union.hpp"
#include <cassert>
#include <climits>
#include <iostream>
#include <numeric>
#include <thread>

using namespace faissr;

constexpr double gib = 1073741824.;
static CagraWork profile(int n) {
  return {n, 96, 30, 4096, 32, 64, 4, 384, 20, 2, 8, 240*gib, 90*gib};
}

static void remote_profile() {
  const auto eligible = [](int p = 96, int k = 30, int batch = 4096,
      int iterations = 20, int major = 12, int minor = 0, bool single = true,
      int width = 4, int queue = 384, int samples = 1, int team = 0,
      int threads = 0) {
    return owner_remote_profile(p, k, batch, iterations, major, minor, single,
      width, queue, samples, team, threads);
  };
  assert(eligible() && eligible(64) && eligible(128));
  for (int p : {0, 95, 129, 132}) assert(!eligible(p));
  assert(!eligible(96, 29) && !eligible(96, 30, 4095));
  assert(!eligible(96, 30, 4096, 12));
  for (int rows : {0, 1, 2048, 4095, 4097}) assert(!owner_remote_threads(rows));
  assert(owner_remote_threads(4096) == 256);
  assert(!eligible(96, 30, 4096, 20, 9));
  assert(!eligible(96, 30, 4096, 20, 12, 1));
  assert(!eligible(96, 30, 4096, 20, 12, 0, false));
  assert(!eligible(96, 30, 4096, 20, 12, 0, true, 2));
  assert(!eligible(96, 30, 4096, 20, 12, 0, true, 4, 256));
  assert(!eligible(96, 30, 4096, 20, 12, 0, true, 4, 384, 2));
  assert(!eligible(96, 30, 4096, 20, 12, 0, true, 4, 384, 1, 8));
  assert(!eligible(96, 30, 4096, 20, 12, 0, true, 4, 384, 1, 0, 128));
}

static void planner() {
  for (const int devices : {2, 3, 4, 5, 6, 8, 16}) {
    CagraHardware hw{std::vector<double>(devices, 94*gib),
                     456.84, false, false};
    auto w = profile(50000000);
    const auto normal = cagra_distribution_plan("auto", true, w, hw);
    auto checked = normal;
    if (devices == 2 || devices == 4 || devices == 8) {
      auto wrong = w;
      wrong.queue = 256;
      auto refused = normal;
      assert(!owner_admit(refused, wrong, true, true, .99));
      assert(!owner_mirrors(refused, wrong, true, true, .99));
    }
    const bool ok = owner_mirrors(checked, w, true, true, .99);
    assert(ok == (devices == 4 || devices == 8));
    if (!ok) {
      assert(checked.selected == normal.selected &&
             checked.groups == normal.groups && checked.shards == normal.shards &&
             checked.workers == normal.workers && checked.host == normal.host &&
             checked.device == normal.device && checked.score == normal.score &&
             checked.copy_bytes == normal.copy_bytes &&
             checked.query_bytes == normal.query_bytes);
      if (devices == 2) {
        assert(owner_admit(checked, w, true, true, .99));
        assert(checked.score == normal.score && checked.groups == 1);
        assert(checked.shards == 2 && checked.query_bytes == 1384. * w.n);
      }
      continue;
    }
    assert(checked.shards == 2 && checked.groups == devices/2);
    assert(checked.workers * checked.groups <= w.assembly_workers);
    assert(checked.query_bytes == 69200000000.);
    assert(checked.copy_bytes == 25600000000. * (checked.groups-1));
    assert(checked.device <= .9 * hw.free.back());
    assert(checked.host <= w.host_budget);
    const auto reject = [&](CagraWork work, bool api, bool automatic,
                            double target) {
      auto kept = normal;
      assert(!owner_mirrors(kept, work, api, automatic, target));
      assert(kept.device == normal.device && kept.host == normal.host &&
             kept.score == normal.score && kept.groups == normal.groups);
    };
    reject(w, false, true, .99);
    reject(w, true, false, .99);
    for (const auto* mode : {"sharded", "hybrid", "replicated"}) {
      auto forced = cagra_distribution_plan(mode, true, w, hw);
      assert(!owner_mirrors(forced, w, true, false, .99));
      assert(forced.selected == mode);
    }
    reject(w, true, true, .95);
    reject(w, true, true, std::nextafter(.99, 1.));
    auto small = profile(1000000);
    auto old = cagra_distribution_plan("auto", true, small, hw);
    assert(!owner_mirrors(old, small, true, true, .99));
    w.host_budget = checked.host;
    w.device_budget = checked.device;
    auto exact = normal;
    assert(owner_mirrors(exact, w, true, true, .99));
    --w.host_budget;
    reject(w, true, true, .99);
    ++w.host_budget;
    --w.device_budget;
    reject(w, true, true, .99);
    w = profile(50000000);
    w.assembly_workers = devices/2 - 1;
    reject(w, true, true, .99);
    w.assembly_workers = 8;
    hw.free.back() = (checked.device-1.)/.9;
    auto tight = cagra_distribution_plan("auto", true, w, hw);
    assert(!owner_mirrors(tight, w, true, true, .99));
    assert(tight.shards == devices);
    std::cout << devices << " cards: shards=" << checked.shards
              << " groups=" << checked.groups << " host=" << checked.host
              << " per_GPU=" << checked.device
              << " copies=" << checked.copy_bytes
              << " search=" << checked.query_bytes << "\n";
  }
}

static void large_ids() {
  for (int n : {50000000, 50000001, 1000000000, INT_MAX}) {
    const int left = n/2+n%2;
    std::vector<CagraShard> pieces{{0, left}, {left, n-left}};
    for (int batch : {1, 193, 4096}) for (int groups : {1,2,4}) {
      std::array<int, 2> next{};
      for (int g=0; g<groups; ++g) for (int side=0; side<2; ++side) {
        const auto q = owner_range(pieces, batch, groups, g, side);
        assert(q.first == next[side] && q.first % batch == 0);
        assert(q.rows > 0 && q.first + q.rows <= pieces[side].rows);
        next[side] += q.rows;
      }
      assert(next[0] + next[1] == n);
    }
  }
}

static void query(int n, int groups, bool overlap, int workers, int batch) {
  const int left = n/2 + n%2;
  std::vector<CagraShard> parts{{0, left}, {left, n-left}};
  std::vector<int> replies(30*n);
  std::vector<float> delta(30*n);
  std::vector<std::atomic<int>> visited(2*n), written(30*n);
  for (auto& a : visited) a.store(0);
  for (auto& a : written) a.store(0);
  std::atomic<int> simultaneous{0};
  const auto run = [&](int g, const auto& poll) {
    std::array<int,2> begin{};
    std::array<bool,2> started{};
    const auto read = [&](int q, int first, int count) {
      begin[q] = first;
      assert(first >= parts[q].first && first + count <= n);
      assert((first - parts[q].first) % batch == 0);
      assert(count == std::min(batch, parts[q].first+parts[q].rows-first));
    };
    const auto search = [&](int r, int q, int first, int rows, CagraBatch& b) {
      if (!started[r]) {
        started[r] = true;
        ++simultaneous;
        const auto stop = std::chrono::steady_clock::now() +
                          std::chrono::seconds(5);
        while (simultaneous != 2*groups && std::chrono::steady_clock::now()<stop)
          std::this_thread::yield();
        assert(simultaneous == 2*groups);
      }
      assert(begin[q] == parts[q].first + first);
      b.ids.clear();
      b.distances.clear();
      for (int i=0; i<rows; ++i) {
        const int x = begin[q] + i;
        assert(visited[2*x+r].fetch_add(1) == 0);
        // Nearest 31 points on an integer line, returned in reverse ID order.
        const int start = std::clamp(x-parts[r].first-15,0,parts[r].rows-31);
        for (int id=start+30; id>=start; --id) {
          const int d = parts[r].first+id-x;
          b.ids.push_back(id);
          b.distances.push_back(float(d*d));
        }
      }
    };
    const auto write = [&](std::size_t slot, int id, float dist) {
      assert(slot < replies.size() && written[slot].fetch_add(1) == 0);
      replies[slot] = id;
      delta[slot] = dist;
    };
    return owner_pairs(parts,batch,workers,overlap,read,search,write,poll,
                       groups,g);
  };
  const auto result = owner_teams(groups, run, [] {});
  assert(simultaneous == 2*groups);
  double total = 0;
  for (int g=0; g<groups; ++g) for (int i=0; i<2; ++i) {
    const auto& r = result[g];
    assert(r.remote[i] == r.reused[1-i]);
    assert(r.workers <= workers);
    total += owner_search_bytes(96, r.reused[i], r.remote[i]).total();
  }
  assert(total == 1384.*n);
  for (auto& a : visited) assert(a == 1);
  for (auto& a : written) assert(a == 1);
  for (int row=0; row<n; ++row) {
    int rank=0;
    for (int gap=1; rank<30; ++gap) {
      for (int id : {row-gap,row+gap}) {
        if (id < 0 || id >= n || rank >= 30) continue;
        const int out = row + rank++*n;
        assert(replies[out] == id + 1 && delta[out] == gap*gap);
      }
    }
  }
}

static void upload_case(int devices, int workers) {
  const int expected = devices == 4 ? 1 : std::min(6, workers);
  std::atomic<int> joined{0}, active{0}, arrived{0};
  std::array<std::atomic<int>,8> sent{};
  for (auto& target : sent) target.store(0);
  const auto send = [&](int rank) {
    assert(rank >= 2 && rank < devices);
    assert(sent[rank].fetch_add(1) == 0);
    assert(++active <= expected);
    const int order = ++arrived;
    if (order <= expected) {
      const auto end = std::chrono::steady_clock::now() +
                       std::chrono::seconds(5);
      while (arrived < expected && std::chrono::steady_clock::now() < end)
        std::this_thread::yield();
      assert(arrived >= expected);
    }
    --active;
  };
  const int jobs = owner_uploads(devices, workers, send, [&](auto& task) {
    assert(task.get() == joined++);
  });
  assert(active == 0 && jobs == expected && joined == expected);
  for (int rank = 0; rank < 8; ++rank)
    assert(sent[rank] == (rank >= 2 && rank < devices ? 1 : 0));
}

static void check_uploads() {
  for (int workers : {1, 2, 4, 5, 6, 8, 40}) {
    upload_case(4, workers);
    upload_case(8, workers);
  }
  for (int devices : {2, 3, 6, 16}) {
    try {
      owner_uploads(devices, 8, [](int) { assert(false); },
                    [](auto&) { assert(false); });
      assert(false);
    } catch (const std::invalid_argument&) {}
  }
  std::atomic<int> live{0};
  const auto send = [&](int rank) {
    ++live;
    if (rank == 3) {
      --live;
      throw std::runtime_error("copy error");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    --live;
  };
  try {
    owner_uploads(8, 6, send, [](auto& task) { task.get(); });
    assert(false);
  } catch (const std::runtime_error& e) {
    assert(std::string(e.what()) == "copy error" && live == 0);
  }
}

int main() {
  remote_profile();
  {
    struct Params { std::size_t itopk_size; } a{384}, b{384};
    for (bool fail : {false, true}) {
      bool threw = false;
      try {
        OwnerLocalQueue narrow(a);
        assert(a.itopk_size == 128 && b.itopk_size == 384);
        if (fail) throw std::runtime_error("device failure");
      } catch (const std::runtime_error&) { threw = true; }
      assert(fail == threw && a.itopk_size == 384 && b.itopk_size == 384);
    }
    a.itopk_size = 192;
    bool rejected = false;
    try { OwnerLocalQueue disallowed(a); }
    catch (const std::logic_error&) { rejected = true; }
    assert(rejected && a.itopk_size == 192);
    for (int cards : {1, 2, 3, 4, 5, 6, 7, 8}) {
      assert(owner_union_trial(true, cards, 20, false) ==
        (cards == 2 || cards == 4 || cards == 8));
      assert(!owner_union_trial(true, cards, 20, true));
      assert(!owner_union_trial(false, cards, 20, false));
      assert(!owner_union_trial(true, cards, 8, false));
    }
    assert(owner_remote_profile(96, 30, 4096, 8, 12, 0, true, 4, 384, 1, 0, 0, true));
    assert(!owner_remote_profile(96, 30, 4096, 8, 9, 0, true, 4, 384, 1, 0, 0, true));
  }
  planner();
  check_uploads();
  large_ids();
  for (int groups : {1,2,4}) for (bool overlap : {false,true}) {
    for (int workers : {1,2}) {
      // Odd split with and without a single-row tail and an exact multiple.
      for (int n : {4096,4097,4157}) query(n,groups,overlap,workers,128);
    }
  }
  for (int unsupported : {0, 3, 5}) {
    try {
      owner_teams(unsupported, [](int, const auto&) {
        assert(false);
        return OwnerStats{};
      }, [] {});
      assert(false);
    } catch (const std::invalid_argument&) {}
  }
  std::atomic<int> live{0};
  for (int groups : {2, 4}) for (bool interrupt : {true, false}) {
    const auto task = [&](int g, const auto& poll) {
      struct Guard {
        std::atomic<int>& n;
        ~Guard() { --n; }
      } guard{live};
      ++live;
      if (!interrupt && g==1) throw std::runtime_error("injected worker");
      for (int i=0; i<1000; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        poll();
      }
      return OwnerStats{};
    };
    try {
      owner_teams(groups,task,[&] {
        if (interrupt) throw std::runtime_error("injected interrupt");
      });
      assert(false);
    } catch (const std::runtime_error& e) {
      assert(e.what()==std::string(interrupt?"injected interrupt":"injected worker"));
    }
    assert(live == 0);
  }
  std::cout << "PASS admission, coverage, barriers, ties, writes and unwind\n";
}
