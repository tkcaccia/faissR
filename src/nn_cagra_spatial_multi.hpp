// SPDX-License-Identifier: MIT
// Included in filebacked_knn.cpp with the compact CUDA backend enabled.
using namespace faissr;

double spatial_rss() {
  std::ifstream status("/proc/self/status");
  std::string key;
  while (status >> key) {
    if (key == "VmRSS:") {
      double kib = 0;
      if (status >> kib && kib > 0) return kib * 1024;
      break;
    }
    status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  Rcpp::stop("Cannot measure host RSS for concurrent spatial CAGRA.");
}

struct SpatialDevice {
  double free, used;
};

SpatialDevice spatial_bind(int gpu) {
  int actual = -1;
  std::size_t available = 0, total = 0;
  if (cudaSetDevice(gpu) != cudaSuccess || cudaGetDevice(&actual) != cudaSuccess ||
      actual != gpu || cudaMemGetInfo(&available, &total) != cudaSuccess ||
      available == 0 || available > total)
    throw std::runtime_error("Cannot verify spatial CAGRA device");
  return {double(available), double(total - available)};
}

Rcpp::List spatial_limits(std::vector<int> devices) {
  std::sort(devices.begin(), devices.end());
  if (devices.size() < 2 || devices.size() > 128 || devices.front() < 0 ||
      std::adjacent_find(devices.begin(), devices.end()) != devices.end())
    Rcpp::stop("Invalid multi-GPU spatial device list");
  int original = -1;
  if (cudaGetDevice(&original) != cudaSuccess)
    Rcpp::stop("Cannot determine selected CUDA device");
  double free = std::numeric_limits<double>::infinity(), used = 0;
  try {
    for (int device : devices) {
      const auto hw = spatial_bind(device);
      free = std::min(free, hw.free);
      used = std::max(used, hw.used);
    }
  } catch (...) {
    cudaSetDevice(original);
    throw;
  }
  if (cudaSetDevice(original) != cudaSuccess)
    Rcpp::stop("Cannot restore original CUDA device");
  return Rcpp::List::create(Rcpp::_["free"] = free, Rcpp::_["used"] = used,
    Rcpp::_["rss"] = spatial_rss());
}

Rcpp::List spatial_multi(Rcpp::List args, bool execute) {
  using namespace Rcpp;
  const auto spec = as<List>(args["spec"]);
  const auto devices = as<std::vector<int>>(spec["devices"]);
  const auto p = as<std::vector<int>>(spec["profile"]);
  const auto ram = as<double>(spec["ram"]);
  const auto vram = as<double>(spec["vram"]);
  const auto hw = as<List>(spec["hardware"]);
  const auto free = as<double>(hw["free"]), used = as<double>(hw["used"]);
  const auto rss = as<double>(hw["rss"]);
  if (p.size() != 5 || p[0] < 1 || p[0] > 8 || p[1] < 128 ||
      p[1] > 1024 || p[1] % 32 || p[2] < 1 || p[2] > 100 ||
      p[3] < 1 || p[4] < p[3] || !std::isfinite(used) || used < 0 ||
      !std::isfinite(rss) || rss <= 0 || !std::isfinite(vram) || vram <= 0)
    stop("Invalid spatial CAGRA profile or hardware snapshot");
  const double ram_slack = std::max(512 * compact_mib, .06 * ram);
  const double gpu_slack = std::max(256 * compact_mib, .05 * vram);
  // Allow for fresh CUDA contexts and temporary R allocations during routing.
  const double host = ram - ram_slack - rss - 192 * compact_mib;
  const double reserve = std::max(768 * compact_mib, gpu_slack +
    std::ceil(used / (64 * compact_mib) + 1) * 64 * compact_mib);
  const int rows = as<int>(spec["rows"]), cols = as<int>(spec["columns"]);
  const int k = as<int>(spec["k"]), batch = as<int>(spec["batch"]);
  const int workers = as<int>(spec["workers"]);
  if (!std::isfinite(host) || host <= 0 || reserve >= vram ||
      !std::isfinite(free) || free <= 768 * compact_mib)
    stop("Insufficient spatial CAGRA memory");
  // Routing and exact admission must use the same selected profile,
  // including before the R wrapper enters its per-fit option scope.
  const CompactCagraProfile profile{p[0], p[1], p[2], p[3], p[4]};
  const int capacity = spec.containsElementNamed("routing_capacity") ?
    as<int>(spec["routing_capacity"]) : spatial_routing_capacity(rows, cols,
      k, batch, workers, ram, vram, free, profile);
  const auto b = spatial_budget(rows, cols, k, batch, workers,
    static_cast<int>(devices.size()), host, vram - reserve, free,
    profile, capacity);
  if (!execute) {
    List result = List::create(_["capacity"] = b.capacity, _["groups"] = b.groups,
      _["tile_capacity"] = b.tile_capacity, _["host_per_device"] = b.host,
      _["device_workspace"] = b.device, _["vram_reserve"] = reserve);
    if (args.containsElementNamed("counts")) {
      const double available = as<double>(args["disk_free"]);
      if (!std::isfinite(available) || available < 0 || available >= 0x1p64)
        stop("Invalid spatial CAGRA disk limit");
      const auto plan = spatial_schedule(b, as<std::vector<int>>(args["counts"]),
        static_cast<std::uint64_t>(available));
      std::uint64_t queries = 0;
      for (const auto& tile : plan.groups) queries += tile.queries();
      result["host_per_team"] = plan.budget.host;
      result["teams"] = plan.budget.lanes;
      result["replicas"] = plan.budget.replicas;
      const double view = 4.0 *
        std::max_element(plan.groups.begin(), plan.groups.end(),
          [](const auto& a, const auto& z) {
            return a.queries() < z.queries();
          })->queries();
      result["membership_bytes_per_team"] = view;
      result["host_per_device"] = std::max(0.0, b.host - view);
      result["tile_capacity"] = plan.budget.tile_capacity;
      result["tiles"] = static_cast<int>(plan.groups.size());
      result["tile_query_rows"] = double(queries);
      result["candidate_and_output_bytes"] = double(plan.output_bytes);
    }
    return result;
  }
  posting_require_little_endian();
  const auto file = file_matrix(as<List>(args["source"]));
  if (file.rows != unsigned(b.rows) || file.columns != unsigned(b.columns) ||
      spatial_rss() + host + ram_slack > ram)
    stop("Spatial source or available host memory changed during routing");
  const SpatialSource source{file.path, as<std::string>(args["scratch"]),
    file.header + 4ULL * file.first * file.columns, as<float>(args["scale"])};
  const auto disk = std::filesystem::space(source.scratch).available;
  if (disk == std::uintmax_t(-1)) stop("Cannot measure spatial KNN scratch");
  const auto s = spatial_schedule(b, as<std::vector<int>>(args["counts"]), disk);
  const auto modified = std::filesystem::last_write_time(file.path);
  const auto bytes = std::filesystem::file_size(file.path);
  struct Span {
    int device, threads;
    double started, finished;
    char pci[32];
    SpatialWriteTimes output{};
    std::vector<int> devices;
    std::vector<std::string> buses;
  };
  std::vector<Span> spans(s.groups.size());
  std::vector<CompactCagraStats> fits(s.groups.size());
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
  };
  run_spatial_schedule(s, devices,
    [&](int group, int device, int team, const auto& cancel) {
      auto& v = spans.at(group);
      v.started = elapsed();
      const auto first = std::find(devices.begin(), devices.end(), device);
      v.devices.assign(first, first + s.budget.replicas);
      for (int id : v.devices) {
        const auto live = spatial_bind(id);
        if (live.used + b.device + gpu_slack > vram ||
            live.free - 768 * compact_mib < b.device ||
            .94 * live.free - 256 * compact_mib < b.device ||
            cudaDeviceGetPCIBusId(v.pci, sizeof(v.pci), id) != cudaSuccess)
          throw std::runtime_error("Spatial CAGRA device headroom changed");
        v.buses.emplace_back(v.pci);
      }
      spatial_bind(device);
      v.threads = team;
      fits[group] = spatial_group_fit(s, source, group, team, cancel, v.devices,
                                      &v.output);
      if (cudaGetDevice(&v.device) != cudaSuccess || v.device != device ||
          cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("Spatial CUDA device execution failed");
      v.finished = elapsed();
    }, [] { Rcpp::checkUserInterrupt(); });
  const double wall = elapsed();
  if (std::filesystem::last_write_time(file.path) != modified ||
      std::filesystem::file_size(file.path) != bytes)
    stop("Spatial CAGRA input changed during parallel execution");
  List groups(fits.size());
  for (std::size_t i = 0; i < fits.size(); ++i) {
    const auto& v = spans[i];
    const auto& g = fits[i];
    groups[i] = List::create(_["device"] = v.device, _["worker_limit"] = v.threads,
      _["started"] = v.started, _["finished"] = v.finished,
      _["pci"] = v.buses.front(), _["shards"] = g.plan.shards,
      _["query_devices"] = v.devices, _["query_pci"] = v.buses,
      _["query_rows_by_device"] = g.query_rows_by_device,
      _["replication_seconds"] = g.replication_seconds,
      _["group_build_shard_rows"] = g.plan.shard_sizes,
      _["partition"] = s.groups[i].logical + 1,
      _["reference_offset"] = s.groups[i].offset,
      _["primary_rows"] = s.groups[i].primary,
      _["reference_rows"] = s.groups[i].references,
      _["extra_rows"] = s.groups[i].extras,
      _["build_seconds"] = g.build_seconds, _["pack_seconds"] = g.pack_seconds,
      _["search_seconds"] = g.search_seconds,
      _["rerank_and_consume_seconds"] = g.rerank_seconds,
      _["cache_stage_seconds"] = g.cache_stage_seconds,
      _["reused_reference_rows"] = g.reused_reference_rows,
      _["candidate_order"] = g.candidate_order(),
      _["shortlist_merge"] = g.shortlist_merge(),
      _["gpu_merged_rows"] = double(g.merged_rows),
      _["overlapped_batches"] = double(g.overlapped_batches),
      _["shortlist_download_bytes"] = double(g.shortlist_download_bytes),
      _["writer_wait_seconds"] = v.output.wait_seconds,
      _["writer_pack_seconds"] = v.output.pack_seconds,
      _["writer_write_seconds"] = v.output.write_seconds,
      _["tie_index_bytes"] = double(g.tie_index_bytes),
      _["recovered_zero_links"] = double(g.recovered_zero_links),
      _["owners_checked"] = double(g.owners_checked),
      _["owners_expanded"] = double(g.owners_expanded),
      _["owners_changed"] = double(g.owners_changed),
      _["expansion_seconds"] = g.expansion_seconds,
      _["cached_reference_bytes"] = double(g.cached_reference_bytes),
      _["planned_peak_device_bytes"] = g.plan.planned_peak_device_bytes,
      _["planned_peak_host_build_bytes"] = g.plan.planned_peak_host_build_bytes);
  }
  return List::create(_["groups"] = groups, _["wall_seconds"] = wall,
    _["candidate_and_output_bytes"] = double(s.output_bytes));
}
