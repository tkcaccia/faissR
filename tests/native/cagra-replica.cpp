// Standalone CUDA integration fixture. Compile as a test-only shared library
// with faissR's C++/cuVS flags, load Rcpp and call .Call("check_cagra_clone",
// 0L, 0L) on one visible GPU, or supply distinct IDs for a peer transfer.
// Production multi-GPU entry points always require distinct devices.
#include "../../src/nn_cuvs_impl.cpp"
#include <random>

extern "C" SEXP check_cagra_clone(SEXP from, SEXP to) {
  BEGIN_RCPP
  const int src = Rcpp::as<int>(from), dst = Rcpp::as<int>(to);
  CagraDeviceGuard guard;
  cuda_check(cudaSetDevice(src), "select source");
  // Include both padded input rows and a partial final batch.
  constexpr int n = 4099, p = 13, k = 8, degree = 32, batch = 256;
  std::mt19937 gen(77);
  std::normal_distribution<float> draw;
  std::vector<float> data(n * p);
  for (auto& value : data) value = draw(gen);
  auto original = build_file_cagra(n, p, k, batch, 1024 * 1024 * 1024.,
    4, 128, 20, degree, 64, [&](int first, int rows, float* dst_rows) {
      std::copy_n(data.data() + first * p, rows * p, dst_rows);
    }, false);
  using Edge = std::pair<int, float>;
  const auto read = [&](FileCagraIndex& index) {
    std::vector<Edge> out(n * k, {-1, -1.0f});
    std::atomic<bool> cancel{false};
    faissr::CagraAssemblySlots slots(1);
    const auto write = [&](std::size_t slot, int id, float squared) {
      if (slot >= out.size() || out[slot].first != -1 || id < 1 || id > n ||
          id - 1 == static_cast<int>(slot % n) || !std::isfinite(squared))
        throw std::runtime_error("Invalid replicated CAGRA result");
      out[slot] = {id, squared};
    };
    for (int rank = 0; rank < 3; ++rank) {
      const auto range = faissr::cagra_query_range(n, batch, 3, rank);
      const auto stats = search_cagra_range(index, range, cancel, slots, write);
      if (stats.rows != range.rows)
        throw std::runtime_error("Incomplete query range");
    }
    for (const auto& item : out)
      if (item.first < 1) throw std::runtime_error("Missing CAGRA row");
    return out;
  };
  const auto before = read(*original.index);
  auto replica = copy_cagra_index(*original.index, dst, degree);
  original.index.reset();  // No dangling view into the source may be needed.
  const auto after = read(*replica);
  if (after != before) Rcpp::stop("CAGRA clone result differs from original");
  return Rcpp::wrap(true);
  END_RCPP
}
