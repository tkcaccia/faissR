// SPDX-License-Identifier: MIT
// Host-only. Exercise the real spatial worker up to its CUDA plan check.
#include "../../src/nn_cagra_spatial_worker.hpp"
#include <iostream>

namespace fs = std::filesystem;
using namespace faissr;

void check(bool ok) {
  if (!ok) throw std::runtime_error("Spatial CAGRA balance regression");
}

namespace faissr {
// Stop at admission. No data upload, search, or simulated result.
struct Replayed {};
CompactCagraStats compact_cagra_file_self(const std::string&, std::uint64_t,
    int, int d, int k, int batch, int cap, int threads, double host, double device,
    int, const CompactCagraSink&, const std::function<void()>&, int locked,
    const std::function<void(const CompactCagraPlan&)>& verify, bool ordered,
    CompactCagraLayout layout, bool bounded, CompactReferenceWave wave,
    CompactCagraProfile profile, const std::vector<CompactQueryWindow>&) {
  check(ordered && bounded && layout.progressive && layout.saved_budget_bytes);
  verify(compact_cagra_plan(wave.rows, d, k, batch, cap, host, device,
    1024 * compact_mib, locked, ordered, threads, layout, bounded, profile));
  throw Replayed{};
}
}  // namespace faissr

void replay(const SpatialBudget& b, const SpatialGroup& g) {
  const auto dir = fs::temp_directory_path() / ("cagra-balance-" +
    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  check(fs::create_directory(dir));
  const SpatialSource source{"", dir.string(), 0, 1.0f};
  std::ofstream ids(dir / "partition-0.u32", std::ios::binary);
  for (int i = 1; i <= g.references; ++i)
    ids.write(reinterpret_cast<const char*>(&i), sizeof(i));
  ids.close();
  check(ids.good());
  bool verified = false;
  try {
    spatial_group_fit({b, {g}, 1, 0}, source, 0, b.workers / b.lanes, [] {});
  } catch (const Replayed&) { verified = true; }
  fs::remove(spatial_stream(source, 0, false));
  fs::remove(dir / "partition-0.u32");
  fs::remove(dir);
  check(verified);
}

void exercise(int n, int d, int k, int cap, int device_mib) {
  SpatialBudget b{n, d, k, 128, 5, 2, n, 1, 64 * compact_mib,
    device_mib * compact_mib, 1024 * compact_mib, {2, 192, 16, 64, 96}, n};
  const auto greedy = [&] {
    return compact_cagra_plan(n, d, k, b.batch, n, b.host, b.device,
      b.free_device, 0, true, 3, {true, std::uint64_t(b.device)}, true, b.profile);
  };
  b.host = greedy().host_input_and_batch_bytes + compact_nd_host_bytes_per_row * cap;
  const auto old = greedy();
  const auto stable = spatial_build_plan(b, n);
  b.host += 4096;  // One additional free page should not shift shard boundaries.
  const auto shifted = greedy();
  const auto next = spatial_build_plan(b, n);
  check(old.shards == shifted.shards && old.shard_sizes != shifted.shard_sizes);
  check(stable.shard_sizes == next.shard_sizes && stable.shards == old.shards);
  check(stable.planned_peak_device_bytes <= b.device &&
        stable.planned_peak_host_build_bytes <= b.host - 4096);
  check(std::accumulate(stable.shard_sizes.begin(), stable.shard_sizes.end(), 0) == n);
  const SpatialGroup group{n, 0, stable, 0, 0, n};
  check(group.visits() == std::uint64_t(n) * old.shards);
  replay(b, group);
}

int main() {
  exercise(4093, 64, 15, 1547, 16);
  exercise(14017, 96, 30, 4859, 8);
  exercise(9001, 128, 40, 2500, 16);
  std::cout << "PASS spatial CAGRA shard stability and worker replay\n";
}
