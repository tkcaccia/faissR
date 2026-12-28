#ifndef FAISSR_NN_CAGRA_MIRROR_QUEUE_HPP
#define FAISSR_NN_CAGRA_MIRROR_QUEUE_HPP

#include <algorithm>
#include <array>
#include <condition_variable>
#include <exception>
#include <future>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace faissr {

// One producer per source. Each immutable tile can be consumed by all
// three copies concurrently. A second slot overlaps packing the next tile.
class CagraMirrorQueues {
  struct Slot {
    std::vector<float> data;
    int first = -1;
    unsigned active = 0;
  };
  std::array<std::array<Slot, 2>, 2> slots_;
  std::mutex lock_;
  std::condition_variable ready_;
  std::exception_ptr failure_;
  int batch_;

  void stop(std::exception_ptr failure) {
    {
      std::lock_guard<std::mutex> guard(lock_);
      if (!failure_) failure_ = failure;
    }
    ready_.notify_all();
  }

  template<class Pack, class Owner>
  void produce(int side, int n, Pack& pack, Owner& owner) {
    for (int first = 0; first < n;) {
      auto& slot = slots_[side][(first / batch_) % 2];
      {
        std::unique_lock<std::mutex> guard(lock_);
        ready_.wait(guard, [&] { return !slot.active || failure_; });
        if (failure_) std::rethrow_exception(failure_);
      }
      const int count = std::min(batch_, n - first);
      pack(side, first, count, slot.data.data());
      {
        std::lock_guard<std::mutex> guard(lock_);
        slot.first = first;
        slot.active = 7u;
      }
      ready_.notify_all();
      // Only this producer can reuse the slot. It cannot do so until
      // both its own synchronous read and every consumer read complete.
      owner(side, first, count, static_cast<const float*>(slot.data.data()));
      first += count;
    }
  }

 public:
  CagraMirrorQueues(int batch, int columns) : batch_(batch) {
    if (batch <= 0 || columns <= 0)
      throw std::invalid_argument("Invalid CAGRA mirror tile");
    for (auto& side : slots_) for (auto& slot : side)
      slot.data.resize(std::size_t(batch) * columns);
  }

  // The callback must finish reading the tile before it returns.
  template<class Copy>
  void consume(int rank, int first, Copy copy) {
    if (rank < 2 || rank >= 8 || first < 0 || first % batch_)
      throw std::invalid_argument("Invalid CAGRA mirror read");
    auto& slot = slots_[rank % 2][(first / batch_) % 2];
    const unsigned lane = 1u << ((rank - 2) / 2);
    {
      std::unique_lock<std::mutex> guard(lock_);
      ready_.wait(guard, [&] { return slot.first == first || failure_; });
      if (failure_) std::rethrow_exception(failure_);
      if (!(slot.active & lane))
        throw std::logic_error("Duplicate CAGRA mirror read");
    }
    copy(static_cast<const float*>(slot.data.data()));
    {
      std::lock_guard<std::mutex> guard(lock_);
      slot.active &= ~lane;
      if (!slot.active) ready_.notify_all();
    }
  }

  template<class Pack, class Send, class Join>
  void run(std::array<int, 2> rows, Pack pack, Send send, Join join) {
    run(rows, pack, send, join, [](int, int, int, const float*) {});
  }

  template<class Pack, class Send, class Join, class Owner>
  void run(std::array<int, 2> rows, Pack pack, Send send, Join join,
           Owner owner) {
    // All eight tasks must run and be admitted before using this path.
    std::vector<std::future<int>> tasks;
    tasks.reserve(8);
    try {
      for (int rank = 0; rank < 8; ++rank) {
        tasks.emplace_back(std::async(std::launch::async, [&, rank] {
          try {
            if (rank < 2) produce(rank, rows[rank], pack, owner);
            else send(rank, this);
            return rank;
          } catch (...) {
            stop(std::current_exception());
            throw;
          }
        }));
      }
      for (auto& task : tasks) join(task);
    } catch (...) {
      stop(std::current_exception());
      for (auto& task : tasks) if (task.valid()) task.wait();
      throw;
    }
  }
};

// Two owner lanes pack, validate and upload their own rows. Six peers
// synchronously read the same tiles, never the user's matrix. Join before
// NN-descent so the transfer team cannot compete with the two build teams.
template<class Pack, class Upload, class Join>
void initial_owner_upload(int n, int p, int batch, Pack pack,
                          Upload upload, Join join) {
  if (n < 2 || p < 1 || p > 128 || batch < 1 || batch > 4096)
    throw std::invalid_argument("Invalid CAGRA initial upload geometry");
  const std::array<int, 2> rows{n / 2 + n % 2, n / 2};
  CagraMirrorQueues queue(batch, p);
  queue.run(rows, [&](int side, int first, int count, float* dst) {
    pack((side ? rows[0] : 0) + first, count, dst);
  }, [&](int rank, CagraMirrorQueues* q) {
    for (int first = 0; first < rows[rank % 2];) {
      const int count = std::min(batch, rows[rank % 2] - first);
      q->consume(rank, first, [&](const float* data) {
        upload(rank, first, count, data);
      });
      first += count;
    }
  }, join, upload);
}
}
#endif
