// SPDX-License-Identifier: MIT
// This implementation uses the row readers in filebacked_knn.cpp.
#ifdef FAISSR_HAS_CUDA
#include "nn_cuda_anchors.hpp"
#include <atomic>
#include <bit>
#include <future>
#endif

namespace {

constexpr std::uint64_t duplicate_repair_fixed_overhead = 65536;

struct DuplicateRepairGraph {
  using Id = std::uint32_t;
  std::uint64_t rows;
  std::size_t width;
  bool files;
  std::ifstream id_file;
  std::ifstream distance_file;
  const int* integer_ids = nullptr;
  const double* double_ids = nullptr;
  const int* float_distances = nullptr;
  const double* double_distances = nullptr;

  static void validate_shape(SEXP matrix, std::uint64_t rows,
                             std::size_t width) {
    const SEXP dims = Rf_getAttrib(matrix, R_DimSymbol);
    if (TYPEOF(dims) != INTSXP || XLENGTH(dims) != 2 ||
        INTEGER(dims)[0] < 1 || INTEGER(dims)[1] < 1 ||
        static_cast<std::uint64_t>(INTEGER(dims)[0]) != rows ||
        static_cast<std::size_t>(INTEGER(dims)[1]) != width ||
        static_cast<std::uint64_t>(XLENGTH(matrix)) != rows * width) {
      Rcpp::stop("Duplicate repair graph does not match data rows and k");
    }
  }

  void open(std::ifstream& stream, const std::string& path) const {
    const auto maximum = static_cast<std::uint64_t>(
        std::numeric_limits<std::streamoff>::max());
    const std::uint64_t row_bytes = std::uint64_t(width) * sizeof(Id);
    if (rows > maximum / row_bytes ||
        !std::filesystem::is_regular_file(path) ||
        std::filesystem::file_size(path) != rows * row_bytes) {
      Rcpp::stop("Duplicate repair graph file has the wrong extent");
    }
    stream.open(path, std::ios::binary);
    if (!stream) Rcpp::stop("Could not open duplicate repair graph file");
  }

  DuplicateRepairGraph(SEXP ids, SEXP distances, std::uint64_t n,
                       std::size_t k)
      : rows(n), width(k), files(TYPEOF(ids) == STRSXP) {
    if (files) {
      open(id_file, Rcpp::as<std::string>(ids));
      open(distance_file, Rcpp::as<std::string>(distances));
      return;
    }
    validate_shape(ids, rows, width);
    if (TYPEOF(ids) == INTSXP) integer_ids = INTEGER(ids);
    else if (TYPEOF(ids) == REALSXP) double_ids = REAL(ids);
    else Rcpp::stop("Duplicate repair requires numeric neighbor IDs");
    if (Rf_isS4(distances) && Rf_inherits(distances, "float32")) {
      const Rcpp::S4 matrix(distances);
      const SEXP payload = matrix.slot("Data");
      validate_shape(payload, rows, width);
      if (TYPEOF(payload) != INTSXP)
        Rcpp::stop("Invalid float32 neighbor distances");
      float_distances = INTEGER(payload);
    } else {
      validate_shape(distances, rows, width);
      if (TYPEOF(distances) != REALSXP)
        Rcpp::stop("Duplicate repair requires float32 or double distances");
      double_distances = REAL(distances);
    }
  }

  void distance_block(std::uint64_t count, float* buffer) {
    if (!files) return;
    distance_file.read(reinterpret_cast<char*>(buffer),
        static_cast<std::streamsize>(count * width * sizeof(float)));
    if (!distance_file) Rcpp::stop("Duplicate repair distance read failed");
  }

  bool zero_row(std::uint64_t row, std::size_t at, const float* block) const {
    if (files) {
      const float* distances = block + at * width;
      return std::all_of(distances, distances + width,
                         [](float value) { return value == 0.0f; });
    }
    for (std::size_t j = 0; j < width; ++j) {
      const auto address = row + j * rows;
      if (float_distances) {
        float value;
        std::memcpy(&value, float_distances + address, sizeof(value));
        if (value != 0.0f) return false;
      } else if (double_distances[address] != 0.0) {
        return false;
      }
    }
    return true;
  }

  void id_row(std::uint64_t row, std::vector<Id>& ids) {
    if (files) {
      id_file.seekg(static_cast<std::streamoff>(row * width * sizeof(Id)));
      id_file.read(reinterpret_cast<char*>(ids.data()),
                   static_cast<std::streamsize>(width * sizeof(Id)));
      if (!id_file) Rcpp::stop("Duplicate repair neighbor ID read failed");
    }
    for (std::size_t j = 0; j < width; ++j) {
      const auto address = row + j * rows;
      const double id = files ? static_cast<double>(ids[j]) :
        integer_ids ? static_cast<double>(integer_ids[address]) :
                      double_ids[address];
      if (!std::isfinite(id) || id < 1 || id > rows ||
          id != std::floor(id) || id == row + 1) {
        Rcpp::stop("Invalid self-KNN ID in duplicate repair candidate row");
      }
      ids[j] = static_cast<Id>(id);
    }
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end())
      Rcpp::stop("Repeated self-KNN ID in duplicate repair candidate row");
  }
};

template<class Value>
struct DuplicateRepairQuery {
  const Value* vector;
  std::vector<Value> selected_vectors;
  std::array<Candidate, 3> hits{};
  std::size_t found = 0;
};

struct VerifiedDuplicateRow {
  DuplicateRepairGraph::Id id = 0;
  std::size_t group = 0;
};

template<class Value>
void read_duplicate_repair_rows(std::ifstream& input, const BatchSource& source,
    std::uint64_t first, std::uint64_t count, Value* output) {
  if constexpr (std::is_same_v<Value, float>) {
    read_batch_rows_into(input, source, first, count, output);
  } else {
    for (std::uint64_t row = 0; row < count; ++row) {
      for (std::uint64_t col = 0; col < source.file.columns; ++col) {
        const double value = source.data(source.file.first + first + row, col);
        if (!std::isfinite(value))
          Rcpp::stop("Duplicate repair source contains nonfinite values");
        output[row * source.file.columns + col] = value;
      }
    }
  }
}

template<class Value>
bool same_duplicate_repair_bits(const Value* a, const Value* b,
                                std::size_t columns) {
  return std::memcmp(a, b, columns * sizeof(Value)) == 0;
}

template<class Value>
double duplicate_repair_distance_key(const Value* left, const Value* right,
    std::size_t columns, double cutoff) {
  if constexpr (std::is_same_v<Value, float>) {
    return bounded_l2(left, right, columns, cutoff);
  } else {
    const double squared_cutoff = cutoff * cutoff;
    const bool can_prune = std::isnormal(squared_cutoff);
    double sum = 0;
    for (std::size_t first = 0; first < columns; first += 16) {
      const auto end = std::min(first + 16, columns);
      for (std::size_t column = first; column < end; ++column) {
        const double delta = left[column] - right[column];
        sum += delta * delta;
      }
      if (can_prune && sum > squared_cutoff)
        return std::numeric_limits<double>::infinity();
    }
    // Ordinary resident values can use the squared-distance sum. Extreme
    // doubles need a scaled norm when squaring overflowed or underflowed.
    if (std::isfinite(sum) && sum >= std::numeric_limits<double>::min())
      return std::sqrt(sum);
    double norm = 0;
    for (std::size_t column = 0; column < columns; ++column) {
      norm = std::hypot(norm, left[column] - right[column]);
      if (norm > cutoff) break;
    }
    return norm;
  }
}

template<class Value>
void consider_duplicate_repair_hit(DuplicateRepairQuery<Value>& query,
    const Value* row, DuplicateRepairGraph::Id id, std::size_t columns,
    std::size_t slots) {
  const double cutoff = query.found < slots ?
    std::numeric_limits<double>::infinity() : query.hits[slots - 1].first;
  const double distance = duplicate_repair_distance_key(
      query.vector, row, columns, cutoff);
  if (!(distance > 0) || !std::isfinite(distance) || distance > cutoff) return;
  const Candidate candidate(distance, id);
  const auto end = query.hits.begin() + query.found;
  const auto place = std::lower_bound(query.hits.begin(), end, candidate);
  if (place == query.hits.begin() + slots) return;
  for (std::size_t j = 0; j < query.found; ++j) {
    if (query.hits[j].first == distance && std::equal(
          row, row + columns, query.selected_vectors.data() + j * columns))
      return;
  }
  const std::size_t position = place - query.hits.begin();
  query.found = std::min(query.found + 1, slots);
  for (std::size_t j = query.found - 1; j > position; --j) {
    query.hits[j] = query.hits[j - 1];
    const auto previous = query.selected_vectors.data() + (j - 1) * columns;
    std::copy_n(previous, columns, query.selected_vectors.data() + j * columns);
  }
  query.hits[position] = candidate;
  std::copy_n(row, columns, query.selected_vectors.data() + position * columns);
}

using AnchorQueries = std::vector<DuplicateRepairQuery<float>>;

// Merge contiguous owners in increasing ID order. Equal vectors in separate
// owners retain their smallest ID. No additional feature reads are needed.
[[maybe_unused]] void merge_anchor_hits(AnchorQueries& queries,
    const AnchorQueries& owner, std::size_t first, std::size_t cols,
    std::size_t slots) {
  for (std::size_t g = 0; g < owner.size(); ++g) {
    for (std::size_t j = 0; j < owner[g].found; ++j)
      consider_duplicate_repair_hit(queries[first + g],
          owner[g].selected_vectors.data() + j * cols,
          owner[g].hits[j].second, cols, slots);
  }
}

struct AnchorRequest {
  std::vector<int> devices;
  std::uint64_t limit = 0;
};

AnchorRequest anchor_request(const Rcpp::List& args) {
  AnchorRequest request;
  const auto numeric = [](SEXP x) {
    return (TYPEOF(x) == INTSXP || TYPEOF(x) == REALSXP) &&
      !Rf_isObject(x) && Rf_isNull(Rf_getAttrib(x, R_DimSymbol));
  };
  if (args.containsElementNamed("device_limit")) {
    const SEXP x = args["device_limit"];
    if (!numeric(x) || XLENGTH(x) != 1)
      Rcpp::stop("device_limit must be a single byte limit");
    const double value = Rcpp::as<double>(x);
    if (!std::isfinite(value) || value < 0 || value > 9007199254740991. ||
        value != std::floor(value))
      Rcpp::stop("device_limit must be nonnegative whole bytes");
    request.limit = static_cast<std::uint64_t>(value);
  }
  const SEXP ids = args.containsElementNamed("devices") ?
    static_cast<SEXP>(args["devices"]) : R_NilValue;
  if (Rf_isNull(ids)) {
    if (request.limit) Rcpp::stop("device_limit requires explicit devices");
    return request;
  }
  if (!numeric(ids) || XLENGTH(ids) < 1 || XLENGTH(ids) > 16)
    Rcpp::stop("Expected 1 to 16 CUDA device IDs for duplicate repair");
  for (R_xlen_t i = 0; i < XLENGTH(ids); ++i) {
    const double d = TYPEOF(ids) == INTSXP ? INTEGER(ids)[i] : REAL(ids)[i];
    auto& seen = request.devices;
    if (!std::isfinite(d) || d < 0 || d > INT_MAX || d != std::floor(d) ||
        std::find(seen.begin(), seen.end(), d) != seen.end())
      Rcpp::stop("CUDA device IDs must be distinct nonnegative integers");
    seen.push_back(static_cast<int>(d));
  }
#ifndef FAISSR_HAS_CUDA
  Rcpp::stop("CUDA duplicate repair is unavailable in this build");
#endif
  return request;
}

#ifdef FAISSR_HAS_CUDA
#include "duplicate_knn_cuda.hpp"
#endif

#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(__FAST_MATH__) && \
    (!defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__)
// The resident float32 matrix is column-major. Read each reference row
// once, evaluating 32 independent squared norms in feature order. Each
// owner retains only the best distinct vectors in its contiguous ID range.
bool duplicate_repair_owners(const BatchSource& source,
    std::vector<DuplicateRepairQuery<float>>& queries,
    const std::vector<std::pair<DuplicateRepairGraph::Id, std::size_t>>& patches,
    std::size_t slots, int workers, std::uint64_t available) {
  constexpr std::uint64_t lanes = 32, work_limit = 16 * 1024 * 1024;
  const auto n = source.file.rows, cols = source.file.columns;
  if (!source.memory || !source.float32_data || queries.empty() ||
      sizeof(std::size_t) < 8 || !std::numeric_limits<double>::is_iec559 ||
      !std::numeric_limits<float>::is_iec559 || n < lanes ||
      cols > work_limit / lanes / queries.size()) return false;
  // Only discard rows that cannot beat the exact double-precision key.
  // For d columns, the error in a float sum of squared differences is
  // bounded by gamma(d+3) times the sum, plus an underflow allowance.
  // Here d <= work_limit / lanes, so (d+3) * epsilon < 0.063. Padding
  // by 8*(d+3) covers subtraction, the square, serial accumulation,
  // rounding the cutoff and the double comparator's rounding error.
  using F = std::numeric_limits<float>;
  const double padding = 8.0 * (cols + 3);
  const double inflate = 1.0 + padding * F::epsilon();
  const double floor_error = padding * F::min();
  const auto tile = (lanes + 1) * cols;
  // Includes local query objects, their copied winners and allocator slack.
  const auto per_owner = 1024 + tile * sizeof(float) +
    queries.size() * (512 + slots * cols * sizeof(float));
  const int owners = static_cast<int>(std::min<std::uint64_t>({
    static_cast<std::uint64_t>(std::min({workers, omp_get_max_threads(),
        omp_get_thread_limit(), omp_get_num_procs()})), n / lanes,
    available / per_owner}));
  if (!owners) return false;
  std::vector<std::vector<DuplicateRepairQuery<float>>> local(owners, queries);
  std::vector<float> scratch(owners * tile);
  const auto span = std::min<std::uint64_t>(65536,
      work_limit / (lanes * cols * queries.size()) * lanes);
  const auto longest = (n - 1) / owners + 1;
  for (std::uint64_t offset = 0; offset < longest; offset += span) {
    Rcpp::checkUserInterrupt();
    int invalid = 0;
#pragma omp parallel for num_threads(owners) schedule(static) reduction(|:invalid) if(owners > 1)
    for (int rank = 0; rank < owners; ++rank) {
      const auto begin = n * rank / owners + offset;
      const auto end = std::min(n * (rank + 1) / owners, begin + span);
      if (begin >= end) continue;
      float* packed = scratch.data() + rank * tile;
      float* row = packed + lanes * cols;
      auto next = std::lower_bound(patches.begin(), patches.end(), begin + 1,
          [](const auto& item, std::uint64_t id) { return item.first < id; });
      for (auto first = begin; first < end; first += lanes) {
        const auto count = std::min(lanes, end - first);
        bool eligible[lanes]{};
        for (std::uint64_t a = 0; a < count; ++a) {
          if (next != patches.end() && next->first == first + a + 1) ++next;
          else eligible[a] = true;
        }
        for (std::uint64_t j = 0; j < cols; ++j) {
          float* p = packed + j * lanes;
          std::memcpy(p, source.float32_data + j * source.memory_rows +
              source.file.first + first, count * sizeof(float));
          for (std::uint64_t a = 0; a < count; ++a)
            if (!std::isfinite(p[a])) invalid = 1;
        }
        if (invalid) break;
        for (auto& q : local[rank]) {
          const double upper = q.found < slots ?
              std::numeric_limits<double>::infinity() :
              q.hits[slots - 1].first * inflate + floor_error;
          // An unrepresentable bound disables rejection. All remaining
          // candidates go through the same exact comparator as before.
          const float cutoff = upper >= F::max() ? F::infinity() :
              static_cast<float>(upper);
          alignas(64) float sums[lanes]{};
          bool pruned = false;
          for (std::uint64_t base = 0; base < cols; base += 16) {
            const auto last = std::min(base + 16, cols);
            for (auto j = base; j < last; ++j) {
              const float value = q.vector[j];
              const float* p = packed + j * lanes;
#pragma omp simd
              for (int a = 0; a < static_cast<int>(lanes); ++a) {
                const float delta = value - p[a];
                sums[a] += delta * delta;
              }
            }
            if (last == cols) break;
            int viable = 0;
#pragma omp simd reduction(|:viable)
            for (int a = 0; a < static_cast<int>(lanes); ++a)
              viable |= sums[a] <= cutoff;
            if (!viable) { pruned = true; break; }
          }
          if (pruned) continue;
          for (std::uint64_t a = 0; a < count; ++a) {
            if (!eligible[a] || sums[a] > cutoff) continue;
            for (std::uint64_t j = 0; j < cols; ++j) row[j] = packed[j * lanes + a];
            consider_duplicate_repair_hit(q, row, first + a + 1, cols, slots);
          }
        }
      }
    }
    if (invalid) Rcpp::stop("Resident KNN input contains nonfinite float32 values");
  }
  for (const auto& owner : local) {
    Rcpp::checkUserInterrupt();
    merge_anchor_hits(queries, owner, 0, cols, slots);
  }
  return true;
}
#endif

template<class Value>
Rcpp::List duplicate_repair_result(
    const std::vector<DuplicateRepairQuery<Value>>& queries,
    const std::vector<std::pair<DuplicateRepairGraph::Id, std::size_t>>& patches,
    std::size_t slots, std::uint64_t zero_rows, bool files,
    const char* backend = "cpu_exact", int passes = -1) {
  if (passes < 0) passes = !queries.empty();
  for (const auto& group : queries) {
    if (group.found != slots)
      return Rcpp::List::create(
          Rcpp::Named("insufficient_anchors") = true,
          Rcpp::Named("groups") = static_cast<double>(queries.size()),
          Rcpp::Named("scanned_zero_rows") = static_cast<double>(zero_rows),
          Rcpp::Named("search_backend") = backend,
          Rcpp::Named("search_passes") = passes);
  }
  Rcpp::NumericVector rows(patches.size());
  Rcpp::NumericMatrix new_ids(patches.size(), slots);
  Rcpp::NumericMatrix new_distances(patches.size(), slots);
  for (std::size_t i = 0; i < patches.size(); ++i) {
    rows[i] = patches[i].first;
    const auto& hits = queries[patches[i].second].hits;
    for (std::size_t j = 0; j < slots; ++j) {
      const double distance = std::is_same_v<Value, float> ?
        std::sqrt(hits[j].first) : hits[j].first;
      if (files && (distance > std::numeric_limits<float>::max() ||
                         static_cast<float>(distance) == 0.0f)) {
        Rcpp::stop("Duplicate repair distance is outside float32 graph range");
      }
      new_ids(i, j) = hits[j].second;
      new_distances(i, j) = distance;
    }
  }
  return Rcpp::List::create(
    Rcpp::Named("rows") = rows, Rcpp::Named("idx") = new_ids,
    Rcpp::Named("dist") = new_distances,
    Rcpp::Named("groups") = static_cast<double>(queries.size()),
    Rcpp::Named("scanned_zero_rows") = static_cast<double>(zero_rows),
    Rcpp::Named("search_passes") = passes,
    Rcpp::Named("search_backend") = backend);
}

#ifdef FAISSR_HAS_CUDA
#include "borrow_anchor_plan.hpp"
#endif

template<class Value>
Rcpp::List run_duplicate_graph_repairs(const BatchSource& source,
    DuplicateRepairGraph& graph, std::size_t slots, std::uint64_t max_bytes,
    int workers, const AnchorRequest& request, SEXP borrow = R_NilValue) {
  const auto columns = static_cast<std::size_t>(source.file.columns);
  const std::uint64_t feature_bytes = columns * sizeof(Value);
  const std::uint64_t distance_bytes = graph.width * sizeof(float);
  const std::uint64_t row_overhead = 96 + 32 * slots;
  const std::uint64_t group_overhead = 512 + (slots + 1) * feature_bytes;
  const std::uint64_t base_bytes = duplicate_repair_fixed_overhead +
    distance_bytes + 2 * feature_bytes;
  if (max_bytes < base_bytes + feature_bytes + distance_bytes)
    Rcpp::stop("Duplicate repair memory limit cannot hold one input block");
  const auto target_block_bytes = std::min<std::uint64_t>(4 * 1024 * 1024,
      (max_bytes - base_bytes) / 8);
  const auto data_block_rows = std::min<std::uint64_t>(graph.rows,
      std::max<std::uint64_t>(1, target_block_bytes / feature_bytes));
  const auto distance_block_rows = std::min<std::uint64_t>(graph.rows,
      std::max<std::uint64_t>(1, target_block_bytes / distance_bytes));
  const std::uint64_t blocks = base_bytes + data_block_rows * feature_bytes +
    distance_block_rows * distance_bytes;
  if (blocks > max_bytes) Rcpp::stop("Duplicate repair memory limit exceeded");
  const std::uint64_t memo_allowance = source.memory ? 0 :
    std::min<std::uint64_t>(1024 * 1024, (max_bytes - blocks) / 32);
  std::vector<VerifiedDuplicateRow> memo(
      memo_allowance / sizeof(VerifiedDuplicateRow));
  std::uint64_t used = blocks + memo.size() * sizeof(VerifiedDuplicateRow);
  const auto charge = [&](std::uint64_t bytes) {
    if (bytes > max_bytes - used)
      Rcpp::stop("Duplicate repair patch exceeds its memory limit");
    used += bytes;
  };

  std::ifstream input;
  if (!source.memory) {
    input.open(source.file.path, std::ios::binary);
    if (!input) Rcpp::stop("Could not open duplicate repair source");
  }
  const auto read = [&](std::uint64_t first, std::uint64_t count, Value* out) {
    read_duplicate_repair_rows(input, source, first, count, out);
  };
  const auto compare_bits = [columns](const std::vector<Value>& a,
                                      const std::vector<Value>& b) {
    return std::memcmp(a.data(), b.data(), columns * sizeof(Value)) < 0;
  };
  std::map<std::vector<Value>, std::size_t, decltype(compare_bits)>
    unique(compare_bits);
  std::vector<DuplicateRepairQuery<Value>> queries;
  using RowGroup = std::pair<DuplicateRepairGraph::Id, std::size_t>;
  std::vector<RowGroup> patches;
  std::vector<Value> query(columns), neighbor(columns);
  std::vector<float> distance_block(distance_block_rows * graph.width);
  std::vector<DuplicateRepairGraph::Id> ids(graph.width);
  // Repeated exact ties often reuse the same neighbor IDs. Remember only
  // identities already proved against the original file, in a bounded cache.
  const auto fetch = [&](DuplicateRepairGraph::Id id, Value* buffer) {
    if (!memo.empty()) {
      const auto& saved = memo[id % memo.size()];
      if (saved.id == id) return queries[saved.group].vector;
    }
    read(id - 1, 1, buffer);
    return static_cast<const Value*>(buffer);
  };
  std::uint64_t zero_rows = 0;
  for (std::uint64_t first = 0; first < graph.rows;) {
    Rcpp::checkUserInterrupt();
    const auto count = std::min(distance_block_rows, graph.rows - first);
    graph.distance_block(count, distance_block.data());
    for (std::uint64_t at = 0; at < count; ++at) {
      const auto row = first + at;
      if (!graph.zero_row(row, at, distance_block.data())) continue;
      ++zero_rows;
      graph.id_row(row, ids);
      const auto id = static_cast<DuplicateRepairGraph::Id>(row + 1);
      const auto* stored = fetch(id, query.data());
      if (stored != query.data()) std::copy_n(stored, columns, query.data());
      const auto copies = std::all_of(ids.begin(), ids.end(), [&](auto id) {
        return same_duplicate_repair_bits(query.data(), fetch(id, neighbor.data()),
                                          columns);
      });
      if (!copies) continue;
      auto found = unique.find(query);
      if (found == unique.end()) {
        charge(group_overhead);
        found = unique.emplace(query, queries.size()).first;
        queries.push_back({found->first.data(),
                           std::vector<Value>(columns * slots)});
      }
      if (patches.size() == INT_MAX)
        Rcpp::stop("Duplicate repair patch has too many rows");
      charge(row_overhead);
      patches.emplace_back(id, found->second);
      if (!memo.empty()) {
        for (auto linked : ids) memo[linked % memo.size()] = {linked, found->second};
        memo[id % memo.size()] = {id, found->second};
      }
    }
    first += count;
  }
#ifdef FAISSR_HAS_CUDA
  if constexpr (std::is_same_v<Value, float>) {
    if (borrow != R_NilValue) {
      if (queries.empty()) return Rcpp::List::create(
          Rcpp::Named("handle") = R_NilValue, Rcpp::Named("patch") =
          duplicate_repair_result(queries, patches, slots, zero_rows, false));
      return make_anchor_plan(borrow, source, queries, patches, slots,
          zero_rows, max_bytes - used);
    }
  }
#else
  (void)borrow;
#endif
  bool searched = false;
  int passes = !queries.empty();
  const char* backend = request.devices.empty() ? "cpu_exact" : "none";
  Rcpp::List cuda;
#ifdef FAISSR_HAS_CUDA
  if constexpr (std::is_same_v<Value, float>) {
    if (!request.devices.empty() && !queries.empty()) {
      cuda = screen_anchor_owners(source, queries, patches, slots, workers,
          max_bytes - used + data_block_rows * feature_bytes, request);
      backend = "cuda_screen_cpu_exact";
      passes = Rcpp::as<int>(cuda["batches"]);
      searched = true;
    }
  }
#endif
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(__FAST_MATH__) && \
    (!defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__)
  if constexpr (std::is_same_v<Value, float>) {
    // The ordinary data block is not allocated on the owner route.
    if (!searched) searched = duplicate_repair_owners(source, queries, patches, slots,
        workers, max_bytes - used + data_block_rows * feature_bytes);
  }
#endif
  if (!queries.empty() && !searched) {
    std::vector<Value> block(data_block_rows * columns);
    std::size_t patch_cursor = 0;
#ifdef _OPENMP
    const int search_workers = static_cast<int>(std::min<std::size_t>(
        {static_cast<std::size_t>(workers), queries.size(),
         static_cast<std::size_t>(omp_get_max_threads()),
         static_cast<std::size_t>(omp_get_thread_limit())}));
#endif
    for (std::uint64_t first = 0; first < graph.rows;) {
      Rcpp::checkUserInterrupt();
      const auto count = std::min(data_block_rows, graph.rows - first);
      read(first, count, block.data());
      // Skip duplicate-only islands as anchors. Advance over the sorted
      // patch rows once per block without an N-row eligibility mask.
      const auto patch_begin = patch_cursor;
      while (patch_cursor < patches.size() &&
             patches[patch_cursor].first <= first + count) ++patch_cursor;
      constexpr std::int64_t query_tile = 256;
      const auto n_queries = static_cast<std::int64_t>(queries.size());
      for (std::int64_t start = 0; start < n_queries;) {
        Rcpp::checkUserInterrupt();
        const auto end = std::min(start + query_tile, n_queries);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(search_workers) if(search_workers > 1)
#endif
        for (std::int64_t g = start; g < end; ++g) {
          auto ineligible = patch_begin;
          for (std::uint64_t at = 0; at < count; ++at) {
            const auto id = static_cast<DuplicateRepairGraph::Id>(first + at + 1);
            if (ineligible < patch_cursor && patches[ineligible].first == id) {
              ++ineligible;
              continue;
            }
            consider_duplicate_repair_hit(queries[g], block.data() + at * columns,
                id, columns, slots);
          }
        }
        start = end;
      }
      first += count;
    }
  }
  auto result = duplicate_repair_result(queries, patches, slots, zero_rows,
      graph.files, backend, passes);
  if (cuda.size()) result["cuda"] = cuda;
  return result;
}

Rcpp::List duplicate_graph_repairs(Rcpp::List args) {
  const auto request = anchor_request(args);
  const bool borrow = args.containsElementNamed("borrow") &&
      Rcpp::as<bool>(args["borrow"]);
  if ((borrow && (!request.devices.empty() ||
                 args.containsElementNamed("finish"))) ||
      (!request.devices.empty() && args.containsElementNamed("finish")))
    Rcpp::stop("Conflicting CUDA anchor ownership");
#ifdef FAISSR_HAS_CUDA
  if (args.containsElementNamed("finish"))
    return finish_anchor_plan(args["finish"]);
#else
  if (borrow) return Rcpp::List::create();
  if (args.containsElementNamed("finish"))
    Rcpp::stop("No CUDA anchor support");
#endif
  const Rcpp::List specification = args["source"];
  Rcpp::List parent = specification;
  auto format = Rcpp::as<std::string>(parent["format"]);
  while (format == "view") {
    parent = Rcpp::as<Rcpp::List>(parent["source"]);
    format = Rcpp::as<std::string>(parent["format"]);
  }
  const SEXP ids = args["ids"];
  const SEXP distances = args["distances"];
  const bool file_graph = TYPEOF(ids) == STRSXP;
  std::array<SEXP, 3> buffers{R_NilValue, R_NilValue, R_NilValue};
  if (format == "memory") {
    const SEXP data = parent["data"];
    const bool floats = Rf_isS4(data) && Rf_inherits(data, "float32");
    const SEXP values = floats ? R_do_slot(data, Rf_install("Data")) : data;
    if (TYPEOF(values) != (floats ? INTSXP : REALSXP))
      Rcpp::stop("Duplicate repair requires double or float32 data");
    buffers[0] = values;
  }
  if (format != "memory" || file_graph) {
    const std::uint16_t endian = 1u;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1u) {
      Rcpp::stop("File-backed duplicate repair requires little-endian input");
    }
  }
  if (!file_graph) {
    buffers[1] = ids;
    buffers[2] = Rf_isS4(distances) && Rf_inherits(distances, "float32") ?
      R_do_slot(distances, Rf_install("Data")) : distances;
  }
  const auto slots = positive_integer(args["slots"], "slots");
  const auto width = positive_integer(args["k"], "k");
  const auto workers = positive_integer(args["workers"], "workers");
  auto memory = positive_integer(args["max_bytes"], "memory_limit");
  // Even DATAPTR_OR_NULL can expand a wrapped ALTREP vector (R 4.6.2).
  // Budget each distinct ALTREP payload before requesting any pointer.
  // Plain matrices already have storage. Aliases share one reservation.
  for (auto buffer = buffers.begin(); buffer != buffers.end(); ++buffer) {
    const SEXP values = *buffer;
    const auto type = TYPEOF(values);
    if ((type != INTSXP && type != REALSXP) || !ALTREP(values) ||
        std::find(buffers.begin(), buffer, values) != buffer) continue;
    const auto element_bytes = type == INTSXP ? sizeof(int) : sizeof(double);
    const auto count = static_cast<std::uint64_t>(XLENGTH(values));
    if (count > memory / element_bytes)
      Rcpp::stop("Duplicate repair memory limit cannot materialize input buffers");
    memory -= count * element_bytes;
  }
  const auto columns = positive_integer(parent["ncol"], "ncol");
  const auto feature_width = TYPEOF(buffers[0]) == REALSXP ?
    sizeof(double) : sizeof(float);
  const auto minimum = duplicate_repair_fixed_overhead +
    2 * width * sizeof(float) + 3 * columns * feature_width;
  if (memory < minimum)
    Rcpp::stop("Duplicate repair memory limit cannot hold one input block");
  const auto source = batch_source(specification);
  if (source.file.rows > file_knn_row_limit)
    Rcpp::stop("Duplicate repair requires a source with uint32 row IDs");
  if (slots > 3 || slots >= width || width >= source.file.rows ||
      width > INT_MAX || workers > INT_MAX) {
    Rcpp::stop("Duplicate repair requires k < nrow and one to three slots below k");
  }
  if (!request.devices.empty()) {
    if (!source.memory || !source.float32_data || sizeof(std::size_t) < 8)
      Rcpp::stop("CUDA repair requires resident float32 data on a 64-bit host");
    if (columns > 1048573 || source.file.rows < request.devices.size())
      Rcpp::stop("CUDA repair input dimensions do not support this request");
  }
  if (borrow && (!source.memory || !source.float32_data || file_graph ||
      !Rf_inherits(distances, "float32") || TYPEOF(ids) != INTSXP ||
      source.file.first || source.file.rows != source.memory_rows ||
      source.file.rows > INT_MAX || columns > 4096 || sizeof(void*) < 8 ||
      slots != 2 || width != 30)) return Rcpp::List::create();
  DuplicateRepairGraph graph(ids, distances, source.file.rows, width);
  if (source.memory && !source.float32_data) {
    return run_duplicate_graph_repairs<double>(source, graph, slots,
        memory, static_cast<int>(workers), request);
  }
  return run_duplicate_graph_repairs<float>(source, graph, slots,
      memory, static_cast<int>(workers), request,
      borrow ? buffers[0] : R_NilValue);
}

}  // namespace

// Called synchronously on the PCA thread after the raw H2D transfer and
// before centering. The callback never enters R or takes ownership of PCA.
extern "C" int faissR_cuda_anchor_borrow_v1(void* state, const float* host,
    const float* gpu, int rows, int cols, char* error, std::size_t length) {
  const auto fail = [&](const char* msg) {
    if (error && length) {
      const auto count = std::min(length - 1, std::strlen(msg));
      std::memcpy(error, msg, count);
      error[count] = '\0';
    }
    return 1;
  };
#ifdef FAISSR_HAS_CUDA
  try {
    std::lock_guard<std::mutex> lock(anchor_mutex);
    auto it = anchor_plans.find(state);
    if (it == anchor_plans.end()) return fail("Invalid CUDA repair state");
    auto& plan = *it->second;
    if (plan.started) return fail("CUDA repair state already used");
    if (!gpu || plan.rows != rows || plan.cols != cols ||
        static_cast<const void*>(host) != plan.input)
      return fail("CUDA PCA input does not match original repair input");
    plan.started = true;
    plan.search(gpu);
    plan.complete = true;
    return 0;
  } catch (const std::exception& ex) {
    return fail(ex.what());
  } catch (...) {
    return fail("Unknown CUDA anchor error");
  }
#else
  (void)state; (void)host; (void)gpu; (void)rows; (void)cols;
  return fail("No CUDA anchor support");
#endif
}
