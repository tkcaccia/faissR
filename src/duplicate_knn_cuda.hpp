// SPDX-License-Identifier: MIT
// Included inside duplicate_knn_impl.hpp. Only the coordinator calls R.
// An owner retains its cutoff across tiles, never across query batches.
using AnchorExclusions =
    std::vector<std::pair<DuplicateRepairGraph::Id, std::size_t>>;

struct AnchorTraffic {
  std::uint64_t tiles = 0, survivors = 0, h2d = 0, d2h = 0;
};

AnchorQueries screen_anchor_range(const BatchSource& source,
    const AnchorQueries& queries, const AnchorExclusions& patches,
    const AnchorRequest& request, int rank, std::size_t group, int groups,
    int slots, int max_rows, AnchorTraffic& traffic,
    const std::atomic<bool>& cancel) {
  const auto cols = source.file.columns;
  const auto n = source.file.rows;
  const auto start = n * rank / request.devices.size();
  const auto stop = n * (rank + 1) / request.devices.size();
  AnchorQueries owner;
  owner.reserve(groups);
  std::vector<float> vectors(groups * cols);
  for (int g = 0; g < groups; ++g) {
    auto* q = vectors.data() + g * cols;
    std::copy_n(queries[group + g].vector, cols, q);
    owner.push_back({queries[group + g].vector,
                     std::vector<float>(slots * cols)});
  }
  faissr::AnchorScreen screen(request.devices[rank], max_rows, cols,
      groups, vectors.data(), request.limit);
  const int capacity = screen.capacity();
  if (capacity < 1 || capacity > max_rows)
    throw std::runtime_error("Invalid CUDA anchor screen capacity");
  traffic.h2d += vectors.size() * sizeof(float);
  std::vector<float> row(cols);
  std::vector<std::uint32_t> blocked((capacity + 31) / 32);
  std::vector<std::uint32_t> masks(groups * blocked.size());
  std::vector<std::pair<std::uint32_t, std::uint32_t>> active;
  active.reserve(std::min<std::size_t>(65536, masks.size() / 2));
  auto next = std::lower_bound(patches.begin(), patches.end(), start + 1,
      [](const auto& item, std::uint64_t id) { return item.first < id; });
  for (auto first = start; first < stop; first += capacity) {
    if (cancel.load()) break;
    const auto count = std::min<std::uint64_t>(capacity, stop - first);
    const auto words = (count + 31) / 32;
    std::fill_n(blocked.data(), words, 0u);
    while (next != patches.end() && next->first <= first + count) {
      const auto bit = next->first - (first + 1);
      blocked[bit / 32] |= 1u << (bit % 32);
      ++next;
    }
    const auto* data = source.float32_data + source.file.first + first;
    const auto dense = groups * words;
    const auto limit = std::min<std::uint64_t>(65536, dense / 2);
    const auto sent = screen.scan(reinterpret_cast<const float*>(data),
        source.memory_rows, count, slots, blocked.data(), masks.data(), limit);
    ++traffic.tiles;
    traffic.h2d += (cols * count + words) * 4;
    traffic.d2h += 8 + (sent == UINT32_MAX ? dense * 4 : sent * 8ULL);
    const auto visit = [&](std::size_t key, std::uint32_t bits) {
      if (key >= dense || (bits & blocked[key % words]))
        throw std::runtime_error("Invalid or excluded CUDA anchor");
      for (; bits; bits &= bits - 1) {
        const auto offset = (key % words) * 32 + std::countr_zero(bits);
        if (offset >= count)
          throw std::runtime_error("Invalid CUDA anchor offset");
        for (std::size_t j = 0; j < cols; ++j)
          std::memcpy(row.data() + j, data + j * source.memory_rows +
              offset, sizeof(float));
        consider_duplicate_repair_hit(owner[key / words], row.data(),
            first + offset + 1, cols, slots);
        ++traffic.survivors;
      }
    };
    if (sent == UINT32_MAX) {
      for (std::size_t w = 0; w < dense; ++w) {
        if (!(w % 256) && cancel.load()) return owner;
        if (masks[w]) visit(w, masks[w]);
      }
    } else {
      // Compact words arrive in arbitrary order. Restore global ID order
      // before selecting distinct winners, including exact distance ties.
      if (sent > limit) throw std::runtime_error("Invalid CUDA mask count");
      active.clear();
      for (std::uint32_t i = 0; i < sent; ++i)
        active.emplace_back(masks[2 * i], masks[2 * i + 1]);
      std::sort(active.begin(), active.end());
      for (std::size_t j = 0; j < active.size(); ++j) {
        if (!(j % 256) && cancel.load()) return owner;
        const auto [key, bits] = active[j];
        if (!bits || (j && key == active[j - 1].first))
          throw std::runtime_error("Malformed CUDA anchor mask");
        visit(key, bits);
      }
    }
  }
  return owner;
}

Rcpp::List screen_anchor_owners(const BatchSource& source,
    AnchorQueries& queries, const AnchorExclusions& patches, int slots,
    int workers, std::uint64_t available, const AnchorRequest& request) {
  const auto cols = source.file.columns;
  const auto n = source.file.rows;
  const int devices = static_cast<int>(request.devices.size());
  // Per lane: screen state, futures, one row, query vectors, distinct
  // winners and exclusion masks, dense masks and the sorted sparse pairs.
  const auto fixed = 4096 + cols * sizeof(float);
  const auto per_group = 512 + (slots + 1) * cols * sizeof(float);
  const auto lanes = static_cast<int>(std::min<std::uint64_t>(
      std::min(workers, devices), available / (fixed + per_group + 96)));
  if (!lanes)
    Rcpp::stop("Duplicate repair memory limit cannot hold one CUDA owner");
  const auto room = available / lanes - fixed;
  const auto batch = std::min<std::uint64_t>({queries.size(), 4096,
      (INT_MAX / cols / 8) * 8, (room - 32) / (per_group + 64)});
  const auto words = (room - batch * per_group) / (4 * (2 * batch + 1));
  const auto cap = static_cast<int>(std::min<std::uint64_t>(
      {262144, (n + devices - 1) / devices, words * 32}));
  std::vector<AnchorTraffic> counters(devices);
  int batches = 0;
  for (std::size_t first = 0; first < queries.size(); first += batch) {
    const int count = std::min<std::size_t>(batch, queries.size() - first);
    ++batches;
    for (int base = 0; base < devices; base += lanes) {
      Rcpp::checkUserInterrupt();
      std::atomic<bool> cancel{false};
      std::vector<std::future<AnchorQueries>> jobs;
      try {
        for (int r = base; r < std::min(base + lanes, devices); ++r) {
          jobs.push_back(std::async(std::launch::async, [&, r] {
            // A dedicated thread can retain its rank across all tiles.
            faissr::AnchorScreen::bind_worker(request.devices[r]);
            return screen_anchor_range(source, queries, patches, request,
                r, first, count, slots, cap, counters[r], cancel);
          }));
        }
        // Drain in ID order, irrespective of completion order. The vector
        // pointers read by the workers are immutable during this merge.
        for (auto& job : jobs) {
          while (job.wait_for(std::chrono::milliseconds(100)) !=
              std::future_status::ready) Rcpp::checkUserInterrupt();
          merge_anchor_hits(queries, job.get(), first, cols, slots);
        }
      } catch (...) {
        // Destruction joins all outstanding workers before inputs unwind.
        cancel.store(true);
        throw;
      }
    }
  }
  Rcpp::NumericVector rows(devices), tiles(devices), survivors(devices),
    h2d(devices), d2h(devices);
  for (int i = 0; i < devices; ++i) {
    rows[i] = n * (i + 1) / devices - n * i / devices;
    tiles[i] = counters[i].tiles;
    survivors[i] = counters[i].survivors;
    h2d[i] = counters[i].h2d;
    d2h[i] = counters[i].d2h;
  }
  return Rcpp::List::create(
      Rcpp::Named("devices") = request.devices, Rcpp::Named("workers") = lanes,
      Rcpp::Named("batches") = batches, Rcpp::Named("rows") = rows,
      Rcpp::Named("tiles") = tiles, Rcpp::Named("survivors") = survivors,
      Rcpp::Named("h2d_bytes") = h2d, Rcpp::Named("d2h_bytes") = d2h,
      Rcpp::Named("device_limit") = static_cast<double>(request.limit));
}
