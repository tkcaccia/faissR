// SPDX-License-Identifier: MIT
// Included in the private host namespace of duplicate_knn_impl.hpp.
// The R handle keeps the original float32 feature payload alive. This
// registry accepts only live one-use handles, never arbitrary addresses.
using AnchorRow = std::pair<DuplicateRepairGraph::Id, std::size_t>;

struct AnchorBorrowPlan {
  const int* input;
  int rows, cols, slots, tile, batch, device = -1;
  std::uint64_t zero_rows, tiles = 0, batches = 0, dense = 0, candidates = 0;
  std::size_t sent = 0, received = 0;
  double seconds = 0;
  bool started = false, complete = false;
  std::vector<float> vectors;
  std::vector<DuplicateRepairQuery<float>> queries;
  std::vector<AnchorRow> patches;

  void search(const float* gpu) {
    const auto start = std::chrono::steady_clock::now();
    const auto groups = static_cast<unsigned>(queries.size());
    faissr::AnchorScreen screen(tile, cols, groups, vectors.data(), batch);
    device = screen.device();
    tile = screen.capacity();
    sent = vectors.size() * sizeof(float);
    const int capacity = screen.batch_capacity();
    const unsigned max_words = (capacity + 31) / 32;
    // The sparse buffer and dense masks share the same bounded storage.
    // Only the returned prefix is read. Avoid touching unused dense pages.
    std::unique_ptr<unsigned[]> raw(new unsigned[max_words * groups]);
    std::vector<unsigned> blocked(max_words);
    std::vector<std::pair<unsigned, unsigned>> named;
    named.reserve(std::min(faissr::anchor::max_pairs, max_words * groups / 2));
    std::vector<float> row(cols);
    auto omit = patches.begin();
    for (int start_row = 0; start_row < rows;) {
      const int count = std::min(capacity, rows - start_row);
      const unsigned words = (count + 31) / 32;
      std::fill_n(blocked.begin(), words, 0u);
      while (omit != patches.end() &&
             omit->first <= static_cast<unsigned>(start_row + count)) {
        const auto rel = omit->first - start_row - 1;
        blocked[rel / 32] |= 1u << (rel % 32);
        ++omit;
      }
      const auto cap = std::min(faissr::anchor::max_pairs, words * groups / 2);
      const auto used = screen.scan(gpu + start_row, rows, count, slots,
          blocked.data(), raw.get(), cap, true);
      received += 8 + (used == UINT32_MAX ?
          std::size_t(words) * groups * 4 : std::size_t(used) * 8);
      const int launched = (count - 1) / tile + 1;
      tiles += launched;
      ++batches;
      sent += std::size_t(words) * sizeof(unsigned);
      const auto check = [&](unsigned w, unsigned mask) {
        if (w >= words * groups || !mask || (mask & blocked[w % words]))
          throw std::runtime_error("Invalid CUDA anchor mask");
        auto& query = queries[w / words];
        for (; mask; mask &= mask - 1) {
          const unsigned rel = 32 * (w % words) + __builtin_ctz(mask);
          if (rel >= static_cast<unsigned>(count))
            throw std::runtime_error("Invalid CUDA anchor row");
          const auto at = start_row + rel;
          for (int j = 0; j < cols; ++j)
            std::memcpy(row.data() + j, input + at + std::size_t(j) * rows,
                        sizeof(float));
          consider_duplicate_repair_hit(query, row.data(), at + 1, cols, slots);
          ++candidates;
        }
      };
      if (used == UINT_MAX) {
        dense += launched;
        for (unsigned i = 0; i < words * groups; ++i)
          if (raw[i]) check(i, raw[i]);
      } else {
        if (used > cap) throw std::runtime_error("Bad CUDA anchor count");
        named.clear();
        for (unsigned i = 0; i < used; ++i)
          named.emplace_back(raw[2 * i], raw[2 * i + 1]);
        // GPU append order varies. Resolve equal keys in original ID order.
        std::sort(named.begin(), named.end());
        for (unsigned i = 0; i < used; ++i) {
          if (i && named[i].first == named[i - 1].first)
            throw std::runtime_error("Repeated CUDA anchor mask");
          check(named[i].first, named[i].second);
        }
      }
      start_row += count;
    }
    seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
  }
};

std::mutex anchor_mutex;
std::map<void*, std::unique_ptr<AnchorBorrowPlan>> anchor_plans;

void release_anchor_plan(SEXP handle) {
  if (R_ExternalPtrAddr(handle) != handle) return;
  {
    std::lock_guard<std::mutex> lock(anchor_mutex);
    anchor_plans.erase(handle);
  }
  R_ClearExternalPtr(handle);
  R_SetExternalPtrProtected(handle, R_NilValue);
}

Rcpp::List make_anchor_plan(SEXP payload, const BatchSource& source,
    std::vector<DuplicateRepairQuery<float>>& queries,
    std::vector<AnchorRow>& patches, std::size_t slots,
    std::uint64_t zero_rows, std::uint64_t available) {
  const auto groups = queries.size();
  const auto d = source.file.columns;
  const auto extra = (groups + 1) * d * sizeof(float);
  // Bound mask space and the additional sparse sorting pairs independently
  // of the number of reference rows. The two are live simultaneously.
  auto tile = std::min<std::uint64_t>(source.file.rows, 262144);
  while (tile && extra + ((tile + 31) / 32) * (2 * groups + 1) * 4 > available)
    tile /= 2;
  if (!tile || groups > 1024) return Rcpp::List::create();
  auto plan = std::make_unique<AnchorBorrowPlan>();
  plan->input = source.float32_data;
  plan->rows = source.file.rows;
  plan->cols = d;
  plan->slots = slots;
  plan->tile = tile;
  plan->batch = faissr::anchor::borrow_batch(plan->rows, tile, groups,
      available - extra);
  plan->zero_rows = zero_rows;
  plan->patches = std::move(patches);
  plan->queries = std::move(queries);
  plan->vectors.resize(groups * d);
  for (std::size_t i = 0; i < groups; ++i) {
    auto& q = plan->queries[i];
    auto* owned = plan->vectors.data() + i * d;
    std::copy_n(q.vector, d, owned);
    q.vector = owned;
  }
  Rcpp::Shield<SEXP> handle(R_MakeExternalPtr(nullptr,
      Rf_install("faissR_cuda_anchor_plan_v1"), payload));
  SEXP key = handle;
  R_SetExternalPtrAddr(key, key);
  R_RegisterCFinalizerEx(key, release_anchor_plan, TRUE);
  {
    std::lock_guard<std::mutex> lock(anchor_mutex);
    if (!anchor_plans.emplace(key, std::move(plan)).second)
      throw std::runtime_error("CUDA repair handle collision");
  }
  return Rcpp::List::create(Rcpp::Named("handle") = key,
      Rcpp::Named("patch") = R_NilValue);
}

Rcpp::List finish_anchor_plan(SEXP handle) {
  if (TYPEOF(handle) != EXTPTRSXP || R_ExternalPtrAddr(handle) != handle ||
      R_ExternalPtrTag(handle) != Rf_install("faissR_cuda_anchor_plan_v1"))
    Rcpp::stop("Invalid CUDA repair handle");
  std::unique_ptr<AnchorBorrowPlan> p;
  {
    std::lock_guard<std::mutex> lock(anchor_mutex);
    auto it = anchor_plans.find(handle);
    if (it == anchor_plans.end() || !it->second->complete)
      throw std::runtime_error("CUDA anchor screening has not completed");
    p = std::move(it->second);
    anchor_plans.erase(it);
  }
  R_ClearExternalPtr(handle);
  R_SetExternalPtrProtected(handle, R_NilValue);
  auto out = duplicate_repair_result(p->queries, p->patches, p->slots,
      p->zero_rows, false, "cuda_screen_cpu_exact");
  out["cuda"] = Rcpp::List::create(
      Rcpp::Named("seconds") = p->seconds, Rcpp::Named("rows") = p->rows,
      Rcpp::Named("groups") = double(p->queries.size()),
      Rcpp::Named("device") = p->device, Rcpp::Named("tile_rows") = p->tile,
      Rcpp::Named("tiles") = double(p->tiles),
      Rcpp::Named("transfer_batches") = double(p->batches),
      Rcpp::Named("dense_tiles") = double(p->dense),
      Rcpp::Named("exact_candidates") = double(p->candidates),
      Rcpp::Named("h2d_bytes") = double(p->sent),
      Rcpp::Named("d2h_bytes") = double(p->received),
      Rcpp::Named("feature_upload_bytes") = 0.0);
  return out;
}
