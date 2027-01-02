// SPDX-License-Identifier: MIT
// Linux host test for the compact cuVS writer, no GPU required.
#include "../../src/nn_cagra_spatial_worker.hpp"

#include <array>
#include <future>
#include <iostream>

namespace fs = std::filesystem;
using faissr::SpatialCandidateFile;

void check(bool ok) {
  if (!ok) throw std::runtime_error("Spatial CAGRA output regression");
}

template<class F> void rejects(F fn) {
  try { fn(); } catch (const std::runtime_error&) { return; }
  check(false);
}

int main() {
  const auto time = std::chrono::steady_clock::now().time_since_epoch();
  const auto dir = fs::temp_directory_path() /
    ("cagra-output-" + std::to_string(time.count()));
  check(fs::create_directory(dir));
  const auto path = (dir / "sparse.bin").string();
  constexpr std::int64_t offset = (1LL << 32) + 4;
  constexpr int ranks = 8, batches = 17, width = 61;
  using Record = std::array<std::uint32_t, width>;
  SpatialCandidateFile out;
  out.create(path);
  const std::uint32_t sentinel = 99;
  out.write(&sentinel, sizeof(sentinel), 4);
  rejects([&] { SpatialCandidateFile other; other.create(path); });
  std::vector<std::future<void>> tasks;
  for (int r = 0; r < ranks; ++r) {
    tasks.emplace_back(std::async(std::launch::async, [&, r] {
      for (int i = batches - 1; i >= 0; --i) {
        const int row = i * ranks + r;
        Record row_data;
        row_data.fill(row + 1);
        out.write(row_data.data(), sizeof(Record),
                  offset + row * sizeof(Record));
      }
    }));
  }
  for (auto& task : tasks) task.get();
  out.finish();
  rejects([&] { out.write(&sentinel, sizeof(sentinel), 4); });
  check(fs::file_size(path) == offset + ranks * batches * sizeof(Record));
  std::ifstream in(path, std::ios::binary);
  std::uint32_t value = 0;
  in.seekg(4);
  in.read(reinterpret_cast<char*>(&value), sizeof(value));
  check(in.good() && value == sentinel);
  in.seekg(offset);
  for (std::uint32_t i = 0; i < ranks * batches; ++i) {
    Record row_data{};
    in.read(reinterpret_cast<char*>(row_data.data()), sizeof(Record));
    check(in.good());
    for (auto v : row_data) check(v == i + 1);
  }
  in.close();
  check(fs::remove(path) && fs::remove(dir));
  std::cout << "PASS disjoint writes, offsets over 4 GiB and errors\n";
}
