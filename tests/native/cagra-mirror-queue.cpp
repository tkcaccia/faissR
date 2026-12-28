#include "../../src/nn_cagra_mirror_pack.hpp"
#include "../../src/nn_cagra_mirror_queue.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

using namespace faissr;

template <class T>
void exercise(int n, int p, int batch, int fail = -1) {
  const int left = n / 2 + n % 2;
  const std::array<int, 2> rows{left, n - left};
  std::array<int, 2> packed{};
  std::array<int, 8> copied{};
  std::vector<T> x(std::size_t(n) * p);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = T((int((i * 2246822519u) % 100000003) - 50000000) / 777.);
  x.back() = T(-0.0);
  CagraMirrorQueues queues(batch, p);
  const auto pack = [&](int side, int first, int count, float* dst) {
    if (side == fail && first >= batch) throw std::runtime_error("pack");
    assert(first == packed[side]);
    pack_mirror_rows(x.data(), dst, n, p, first + (side ? left : 0), count);
    packed[side] += count;
  };
  const auto send = [&](int rank, CagraMirrorQueues* q) {
    const int side = rank % 2;
    for (int first = 0; first < rows[side];) {
      const int count = std::min(batch, rows[side] - first);
      q->consume(rank, first, [&](const float* tile) {
        if (rank == fail && first >= batch) throw std::runtime_error("copy");
        if (rank == 4 && first % 3 == 0)
          std::this_thread::sleep_for(std::chrono::microseconds(7));
        assert(first == copied[rank]);
        for (int row = 0; row < count; ++row) {
          for (int col = 0; col < p; ++col) {
            const auto offset = std::size_t(n) * col + (side ? left : 0);
            const float want = static_cast<float>(x[offset + first + row]);
            assert(std::memcmp(tile + row * p + col, &want, sizeof(want)) == 0);
          }
        }
        copied[rank] += count;
      });
      first += count;
    }
  };
  bool aborted = false;
  try {
    queues.run(rows, pack, send, [&](std::future<int>& f) {
      if (fail == 8) throw std::runtime_error("poll");
      f.get();
    });
  } catch (const std::runtime_error& e) {
    const std::string reason = fail < 2 ? "pack" : fail < 8 ? "copy" : "poll";
    assert(fail >= 0 && e.what() == reason);
    aborted = true;
  }
  assert(aborted == (fail >= 0));
  if (aborted) return;
  assert(packed == rows);
  for (int rank = 2; rank < 8; ++rank) assert(copied[rank] == rows[rank % 2]);
}

int main() {
  for (int n : {251, 4096, 4097, 37107}) {
    for (int p : {1, 60, 95, 96, 128}) {
      exercise<float>(n, p, 121);
      exercise<double>(n, p, 259);
    }
  }
  for (int fail = 0; fail <= 8; ++fail)
    exercise<float>(16379, 96, 128, fail);
  std::cout << "PASS mirror coverage, tails, sign bits, abort and join\n";
}
