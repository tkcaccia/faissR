#include "../../src/nn_cagra_mirror_pack.hpp"
#include "../../src/nn_cagra_mirror_queue.hpp"

#include <atomic>
#include <cassert>
#include <cstring>
#include <iostream>
#include <thread>

namespace {
struct Lifetime {
  std::atomic<int>& live;
  explicit Lifetime(std::atomic<int>& count) : live(count) { ++live; }
  ~Lifetime() { --live; }
};

template<typename T>
void exercise(int n, int p, int batch, int fail = -1) {
  std::vector<T> data(std::size_t(n) * p);
  for (std::size_t i = 0; i < data.size(); ++i)
    data[i] = static_cast<T>((int(i % 8191) - 2000) / 11.);
  data.back() = T(-0.);
  const std::array<int, 2> rows{n / 2 + n % 2, n / 2};
  std::array<int, 2> packed{};
  std::array<int, 8> copied{};
  std::array<std::array<const float*, 2>, 2> buffers{};
  std::atomic<int> live{0};
  bool aborted = false;
  try {
    faissr::initial_owner_upload(n, p, batch,
      [&](int global, int count, float* buffer) {
        Lifetime guard(live);
        const int side = global >= rows[0];
        const int first = global - (side ? rows[0] : 0);
        assert(packed[side] == first);
        if (fail == 16 + side && first >= batch)
          throw std::runtime_error("pack");
        auto& slot = buffers[side][(first / batch) % 2];
        if (!slot) slot = buffer;
        assert(slot == buffer);
        faissr::pack_mirror_rows(data.data(), buffer, n, p, global, count);
        packed[side] += count;
      }, [&](int rank, int first, int count, const float* tile) {
        Lifetime guard(live);
        const int side = rank % 2;
        const int base = side ? rows[0] : 0;
        if (rank == fail && !first) throw std::runtime_error("setup");
        if (rank + 8 == fail && first >= batch)
          throw std::runtime_error("upload");
        if ((rank == 0 || rank == 7) && first % 3 == 0)
          std::this_thread::sleep_for(std::chrono::microseconds(15));
        assert(copied[rank] == first && first + count <= rows[side]);
        assert(buffers[side][(first / batch) % 2] == tile);
        for (int row = 0; row < count; ++row) {
          for (int col = 0; col < p; ++col) {
            const auto at = std::size_t(n) * col + base + first + row;
            const float expected = float(data[at]);
            assert(!std::memcmp(tile + row * p + col, &expected, 4));
          }
        }
        copied[rank] += count;
      }, [&](std::future<int>& task) {
        if (fail == 18) throw std::runtime_error("interrupt");
        task.get();
      });
  } catch (const std::runtime_error& e) {
    const std::string reason = fail < 8 ? "setup" : fail < 16 ? "upload" :
                               fail < 18 ? "pack" : "interrupt";
    assert(fail >= 0 && e.what() == reason);
    aborted = true;
  }
  assert(!live && aborted == (fail >= 0));
  if (aborted) return;
  assert(packed == rows);
  for (int rank = 0; rank < 8; ++rank)
    assert(copied[rank] == rows[rank % 2]);
  if (rows[1] > batch)
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < i; ++j)
        assert(buffers[i / 2][i % 2] != buffers[j / 2][j % 2]);
}
}
int main() {
  for (int n : {2, 251, 4096, 8193, 37107})
    for (int p : {1, 60, 95, 96, 128}) {
      exercise<float>(n, p, 4096);
      exercise<double>(n, p, 121);
    }
  for (int i = 0; i <= 18; ++i) exercise<float>(16379, 96, 128, i);
  for (int i = 0; i < 6; ++i) {
    bool rejected = false;
    try {
      faissr::initial_owner_upload(i == 0 ? 1 : i == 1 ? -1 : 3,
          i == 2 ? 0 : i == 3 ? 129 : 96,
          i == 4 ? 0 : i == 5 ? 4097 : 4096,
          [](int,int,float*) { assert(false); },
          [](int,int,int,const float*) { assert(false); },
          [](std::future<int>&) { assert(false); });
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  std::cout << "PASS 50 initial tile cases, 19 faults, 6 bounds\n";
}
