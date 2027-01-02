#include <Rcpp.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "faissr_size_utils.hpp"
#include "faissr_normalize.hpp"

using Rcpp::IntegerMatrix;
using Rcpp::List;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void hash_bytes(std::uint64_t& hash, const void* data, const std::size_t nbytes) {
  const unsigned char* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < nbytes; ++i) {
    hash ^= static_cast<std::uint64_t>(bytes[i]);
    hash *= kFnvPrime;
  }
}

template <typename T>
void hash_value(std::uint64_t& hash, const T& value) {
  hash_bytes(hash, &value, sizeof(T));
}

std::string hash_to_hex(const std::uint64_t hash) {
  std::ostringstream os;
  os << std::hex << std::setw(16) << std::setfill('0') << hash;
  return os.str();
}

Rcpp::IntegerVector matrix_dims_from_object(SEXP x, const char* name) {
  SEXP dim = Rf_getAttrib(x, R_DimSymbol);
  if (Rf_isNull(dim) && Rf_isS4(x)) {
    SEXP data_slot = R_do_slot(x, Rf_install("Data"));
    dim = Rf_getAttrib(data_slot, R_DimSymbol);
  }
  if (Rf_isNull(dim) || Rf_length(dim) != 2) {
    Rcpp::stop("%s must be a two-dimensional numeric or float32 matrix", name);
  }
  Rcpp::IntegerVector dims(dim);
  if (dims[0] < 1 || dims[1] < 1) {
    Rcpp::stop("%s must have at least one row and one column", name);
  }
  if (dims[0] > std::numeric_limits<int>::max() ||
      dims[1] > std::numeric_limits<int>::max()) {
    Rcpp::stop("%s dimensions exceed int limits", name);
  }
  return dims;
}

const float* float32_slot_ptr(SEXP slot,
                              const R_xlen_t expected_length,
                              const char* name) {
  if (TYPEOF(slot) == INTSXP) {
    if (Rf_xlength(slot) != expected_length) {
      Rcpp::stop("%s float32 payload length does not match its dimensions", name);
    }
    return reinterpret_cast<const float*>(INTEGER(slot));
  }
  if (TYPEOF(slot) == RAWSXP) {
    const R_xlen_t expected_bytes =
      faissr::float_payload_byte_count(expected_length, name);
    if (Rf_xlength(slot) != expected_bytes) {
      Rcpp::stop("%s float32 raw payload length does not match its dimensions", name);
    }
    return reinterpret_cast<const float*>(RAW(slot));
  }
  return nullptr;
}

struct NumericOrFloatMatrixView {
  int nrow = 0;
  int ncol = 0;
  bool is_float32 = false;
  const double* doubles = nullptr;
  const float* floats = nullptr;
};

NumericOrFloatMatrixView make_numeric_or_float_view(SEXP x, const char* name) {
  Rcpp::IntegerVector dims = matrix_dims_from_object(x, name);
  NumericOrFloatMatrixView view;
  view.nrow = dims[0];
  view.ncol = dims[1];
  const R_xlen_t expected_length =
    faissr::matrix_element_count(view.nrow, view.ncol);

  if (TYPEOF(x) == REALSXP) {
    if (Rf_xlength(x) != expected_length) {
      Rcpp::stop("%s payload length does not match its dimensions", name);
    }
    view.doubles = REAL(x);
    view.is_float32 = false;
    return view;
  }

  if (Rf_isS4(x)) {
    SEXP slot = R_do_slot(x, Rf_install("Data"));
    const float* floats = float32_slot_ptr(slot, expected_length, name);
    if (floats != nullptr) {
      view.floats = floats;
      view.is_float32 = true;
      return view;
    }
    if (TYPEOF(slot) == REALSXP) {
      if (Rf_xlength(slot) != expected_length) {
        Rcpp::stop("%s payload length does not match its dimensions", name);
      }
      view.doubles = REAL(slot);
      view.is_float32 = false;
      return view;
    }
  }

  Rcpp::stop("%s must be an ordinary R double matrix or float::fl()/float32 object", name);
}

double matrix_value(const NumericOrFloatMatrixView& view, const int row, const int col) {
  const std::size_t offset = static_cast<std::size_t>(row) +
    static_cast<std::size_t>(view.nrow) * static_cast<std::size_t>(col);
  return view.is_float32 ?
    static_cast<double>(view.floats[offset]) :
    view.doubles[offset];
}

std::uint64_t matrix_fingerprint_hash(const NumericOrFloatMatrixView& view) {
  std::uint64_t hash = kFnvOffset;
  hash_value(hash, view.nrow);
  hash_value(hash, view.ncol);
  const char type_tag = view.is_float32 ? 'f' : 'd';
  hash_value(hash, type_tag);
  const R_xlen_t expected_length =
    faissr::matrix_element_count(view.nrow, view.ncol);
  if (view.is_float32) {
    hash_bytes(hash, view.floats, static_cast<std::size_t>(expected_length) * sizeof(float));
  } else {
    hash_bytes(hash, view.doubles, static_cast<std::size_t>(expected_length) * sizeof(double));
  }
  return hash;
}

IntegerMatrix float_vector_as_integer_matrix_bits(const std::vector<float>& values,
                                                  const int nrow,
                                                  const int ncol) {
  IntegerMatrix out(nrow, ncol);
  static_assert(sizeof(float) == sizeof(int), "float payload requires 32-bit integers");
  if (!values.empty()) {
    std::memcpy(
      INTEGER(out),
      values.data(),
      values.size() * sizeof(float)
    );
  }
  return out;
}

} // namespace

// [[Rcpp::export]]
std::string matrix_fingerprint_cpp(SEXP x) {
  NumericOrFloatMatrixView view = make_numeric_or_float_view(x, "x");
  return hash_to_hex(matrix_fingerprint_hash(view));
}

// [[Rcpp::export]]
List normalized_float32_transform_cpp(SEXP x, std::string metric) {
  if (metric != "cosine" && metric != "correlation") {
    Rcpp::stop("normalized_float32_transform_cpp requires cosine or correlation");
  }
  NumericOrFloatMatrixView view = make_numeric_or_float_view(x, "x");
  const std::uint64_t fingerprint = matrix_fingerprint_hash(view);
  const int n = view.nrow;
  const int p = view.ncol;
  const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(p);
  std::vector<float> row_major(total, 0.0f);
  Rcpp::LogicalVector zero(n);

  std::vector<double> normalized;
  for (int row = 0; row < n; ++row) {
    const bool keep = faissr::normalized_row(
      p, metric == "correlation",
      [&](int col) { return matrix_value(view, row, col); }, normalized
    );
    zero[row] = !keep;
    for (int col = 0; col < p; ++col) {
      row_major[static_cast<std::size_t>(row) * p + col] =
        static_cast<float>(normalized[col]);
    }
  }

  Rcpp::S4 float_matrix("float32");
  float_matrix.slot("Data") = float_vector_as_integer_matrix_bits(row_major, n, p);
  float_matrix.attr("faissR_row_major_float32") = true;
  float_matrix.attr("faissR_metric_transform") = metric;
  float_matrix.attr("faissR_fingerprint") = hash_to_hex(fingerprint);

  return List::create(
    Rcpp::Named("data") = float_matrix,
    Rcpp::Named("zero") = zero,
    Rcpp::Named("fingerprint") = hash_to_hex(fingerprint),
    Rcpp::Named("row_major") = true,
    Rcpp::Named("storage") = "float32"
  );
}

// [[Rcpp::export]]
NumericMatrix row_normalize_cpp(SEXP x, bool center) {
  NumericOrFloatMatrixView view = make_numeric_or_float_view(x, "x");
  NumericMatrix out(view.nrow, view.ncol);
  std::vector<double> normalized;
  for (int row = 0; row < view.nrow; ++row) {
    faissr::normalized_row(
      view.ncol, center,
      [&](int col) { return matrix_value(view, row, col); }, normalized
    );
    for (int col = 0; col < view.ncol; ++col) out(row, col) = normalized[col];
  }
  return out;
}

// [[Rcpp::export]]
List mips_l2_float32_transform_cpp(SEXP data, SEXP points, bool self_query) {
  NumericOrFloatMatrixView data_view = make_numeric_or_float_view(data, "data");
  NumericOrFloatMatrixView points_view = make_numeric_or_float_view(points, "points");
  if (data_view.ncol != points_view.ncol) {
    Rcpp::stop("data and points must have the same number of columns");
  }

  const int n = data_view.nrow;
  const int nq = points_view.nrow;
  const int p = data_view.ncol;
  const int transformed_p = p + 1;
  std::vector<double> data_norm2(static_cast<std::size_t>(n), 0.0);
  NumericVector points_norm2(nq);
  double radius2 = 0.0;
  bool finite = true;

  for (int row = 0; row < n; ++row) {
    double norm2 = 0.0;
    for (int col = 0; col < p; ++col) {
      const double value = matrix_value(data_view, row, col);
      if (!std::isfinite(value)) {
        finite = false;
        continue;
      }
      norm2 += value * value;
    }
    data_norm2[static_cast<std::size_t>(row)] = norm2;
    if (norm2 > radius2) radius2 = norm2;
  }

  if (self_query && nq == n && data == points) {
    for (int row = 0; row < nq; ++row) {
      points_norm2[row] = data_norm2[static_cast<std::size_t>(row)];
    }
  } else {
    for (int row = 0; row < nq; ++row) {
      double norm2 = 0.0;
      for (int col = 0; col < p; ++col) {
        const double value = matrix_value(points_view, row, col);
        if (!std::isfinite(value)) {
          finite = false;
          continue;
        }
        norm2 += value * value;
      }
      points_norm2[row] = norm2;
    }
  }

  if (!finite || !std::isfinite(radius2)) {
    Rcpp::stop("maximum-inner-product transforms require finite values");
  }

  std::vector<float> transformed_data(
    static_cast<std::size_t>(n) * transformed_p, 0.0f
  );
  std::vector<float> transformed_points(
    static_cast<std::size_t>(nq) * transformed_p, 0.0f
  );
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < p; ++col) {
      transformed_data[static_cast<std::size_t>(row) * transformed_p + col] =
        static_cast<float>(matrix_value(data_view, row, col));
    }
    const double extra2 = std::max(
      0.0, radius2 - data_norm2[static_cast<std::size_t>(row)]
    );
    transformed_data[static_cast<std::size_t>(row) * transformed_p + p] =
      static_cast<float>(std::sqrt(extra2));
  }
  for (int row = 0; row < nq; ++row) {
    for (int col = 0; col < p; ++col) {
      transformed_points[static_cast<std::size_t>(row) * transformed_p + col] =
        static_cast<float>(matrix_value(points_view, row, col));
    }
  }

  Rcpp::S4 transformed_data_matrix("float32");
  transformed_data_matrix.slot("Data") =
    float_vector_as_integer_matrix_bits(transformed_data, n, transformed_p);
  transformed_data_matrix.attr("faissR_row_major_float32") = true;
  transformed_data_matrix.attr("faissR_metric_transform") = "inner_product";

  Rcpp::S4 transformed_points_matrix("float32");
  transformed_points_matrix.slot("Data") =
    float_vector_as_integer_matrix_bits(transformed_points, nq, transformed_p);
  transformed_points_matrix.attr("faissR_row_major_float32") = true;
  transformed_points_matrix.attr("faissR_metric_transform") = "inner_product";

  return List::create(
    Rcpp::Named("data") = transformed_data_matrix,
    Rcpp::Named("points") = transformed_points_matrix,
    Rcpp::Named("radius2") = radius2,
    Rcpp::Named("points_norm2") = points_norm2,
    Rcpp::Named("row_major") = true,
    Rcpp::Named("storage") = "float32"
  );
}

// [[Rcpp::export]]
List strip_self_neighbors_cpp(IntegerMatrix indices, NumericMatrix distances) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  if (distances.nrow() != n || distances.ncol() != k) {
    Rcpp::stop("KNN indices and distances must have the same dimensions");
  }
  if (k < 1) {
    return List::create(
      Rcpp::Named("indices") = indices,
      Rcpp::Named("distances") = distances,
      Rcpp::Named("has_self") = false,
      Rcpp::Named("col_start") = 0,
      Rcpp::Named("n_neighbors") = 0,
      Rcpp::Named("materialized") = false
    );
  }

  int min_idx = std::numeric_limits<int>::max();
  int max_idx = std::numeric_limits<int>::min();
  const double tolerance = std::max(std::sqrt(std::numeric_limits<double>::epsilon()), 1e-12);
  for (int col = 0; col < k; ++col) {
    for (int row = 0; row < n; ++row) {
      const int idx = indices(row, col);
      const double dist = distances(row, col);
      if (idx == NA_INTEGER) Rcpp::stop("KNN indices must not contain NA values");
      if (!std::isfinite(dist) || dist < 0.0) {
        Rcpp::stop("KNN distances must be finite and non-negative");
      }
      min_idx = std::min(min_idx, idx);
      max_idx = std::max(max_idx, idx);
    }
  }
  const bool one_based = min_idx >= 1 && max_idx <= n;
  const int offset = one_based ? 1 : 0;

  bool first_self = true;
  for (int row = 0; row < n; ++row) {
    const int expected = row + offset;
    if (indices(row, 0) != expected || distances(row, 0) > tolerance) {
      first_self = false;
      break;
    }
  }
  if (first_self) {
    return List::create(
      Rcpp::Named("indices") = indices,
      Rcpp::Named("distances") = distances,
      Rcpp::Named("has_self") = true,
      Rcpp::Named("col_start") = 1,
      Rcpp::Named("n_neighbors") = k - 1,
      Rcpp::Named("materialized") = false
    );
  }

  std::vector<int> self_pos(static_cast<std::size_t>(n), -1);
  bool all_rows_have_self = true;
  for (int row = 0; row < n; ++row) {
    const int expected = row + offset;
    for (int col = 0; col < k; ++col) {
      if (indices(row, col) == expected && distances(row, col) <= tolerance) {
        self_pos[static_cast<std::size_t>(row)] = col;
        break;
      }
    }
    if (self_pos[static_cast<std::size_t>(row)] < 0) {
      all_rows_have_self = false;
      break;
    }
  }

  if (!all_rows_have_self) {
    return List::create(
      Rcpp::Named("indices") = indices,
      Rcpp::Named("distances") = distances,
      Rcpp::Named("has_self") = false,
      Rcpp::Named("col_start") = 0,
      Rcpp::Named("n_neighbors") = k,
      Rcpp::Named("materialized") = false
    );
  }

  if (k == 1) {
    IntegerMatrix out_indices(n, 0);
    NumericMatrix out_distances(n, 0);
    return List::create(
      Rcpp::Named("indices") = out_indices,
      Rcpp::Named("distances") = out_distances,
      Rcpp::Named("has_self") = true,
      Rcpp::Named("col_start") = 0,
      Rcpp::Named("n_neighbors") = 0,
      Rcpp::Named("materialized") = true
    );
  }

  IntegerMatrix out_indices(n, k - 1);
  NumericMatrix out_distances(n, k - 1);
  for (int row = 0; row < n; ++row) {
    int out_col = 0;
    const int skip = self_pos[static_cast<std::size_t>(row)];
    for (int col = 0; col < k; ++col) {
      if (col == skip) continue;
      out_indices(row, out_col) = indices(row, col);
      out_distances(row, out_col) = distances(row, col);
      ++out_col;
    }
  }

  return List::create(
    Rcpp::Named("indices") = out_indices,
    Rcpp::Named("distances") = out_distances,
    Rcpp::Named("has_self") = true,
    Rcpp::Named("col_start") = 0,
    Rcpp::Named("n_neighbors") = k - 1,
    Rcpp::Named("materialized") = true
  );
}

// [[Rcpp::export]]
List prepend_self_neighbors_cpp(IntegerMatrix indices, NumericMatrix distances) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  if (distances.nrow() != n || distances.ncol() != k) {
    Rcpp::stop("KNN indices and distances must have the same dimensions");
  }

  IntegerMatrix out_indices(n, k + 1);
  NumericMatrix out_distances(n, k + 1);
  for (int row = 0; row < n; ++row) {
    out_indices(row, 0) = row + 1;
    out_distances(row, 0) = 0.0;
    for (int col = 0; col < k; ++col) {
      out_indices(row, col + 1) = indices(row, col);
      out_distances(row, col + 1) = distances(row, col);
    }
  }

  return List::create(
    Rcpp::Named("indices") = out_indices,
    Rcpp::Named("distances") = out_distances
  );
}

// [[Rcpp::export]]
List sort_knn_rows_cpp(IntegerMatrix indices, NumericMatrix distances) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  if (distances.nrow() != n || distances.ncol() != k) {
    Rcpp::stop("KNN indices and distances must have the same dimensions");
  }
  if (k < 2) {
    return List::create(
      Rcpp::Named("indices") = indices,
      Rcpp::Named("distances") = distances
    );
  }

  IntegerMatrix out_indices(n, k);
  NumericMatrix out_distances(n, k);
  std::vector<int> order(static_cast<std::size_t>(k));
  for (int row = 0; row < n; ++row) {
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](const int a, const int b) {
      const double da = distances(row, a);
      const double db = distances(row, b);
      const bool da_na = Rcpp::NumericVector::is_na(da);
      const bool db_na = Rcpp::NumericVector::is_na(db);
      if (da_na != db_na) return !da_na;
      if (!da_na && da != db) return da < db;
      const int ia = indices(row, a);
      const int ib = indices(row, b);
      if (ia == NA_INTEGER) return false;
      if (ib == NA_INTEGER) return true;
      return ia < ib;
    });
    for (int col = 0; col < k; ++col) {
      const int src = order[static_cast<std::size_t>(col)];
      out_indices(row, col) = indices(row, src);
      out_distances(row, col) = distances(row, src);
    }
  }

  return List::create(
    Rcpp::Named("indices") = out_indices,
    Rcpp::Named("distances") = out_distances
  );
}

// [[Rcpp::export]]
List restore_zero_normalized_ip_distances_cpp(IntegerMatrix indices,
                                             NumericMatrix distances,
                                             Rcpp::LogicalVector data_zero,
                                             Rcpp::LogicalVector points_zero,
                                             bool self_query,
                                             bool exclude_self) {
  const int n_points = indices.nrow();
  const int k = indices.ncol();
  const int n_data = data_zero.size();
  if (distances.nrow() != n_points || distances.ncol() != k) {
    Rcpp::stop("KNN indices and distances must have the same dimensions");
  }
  if (points_zero.size() != n_points) {
    Rcpp::stop("points_zero must have one value per query row");
  }

  IntegerMatrix out_indices = Rcpp::clone(indices);
  NumericMatrix out_distances = Rcpp::clone(distances);
  if (k < 1 || n_data < 1) {
    return List::create(
      Rcpp::Named("indices") = out_indices,
      Rcpp::Named("distances") = out_distances
    );
  }

  std::vector<int> zero_candidates;
  std::vector<int> nonzero_candidates;
  zero_candidates.reserve(static_cast<std::size_t>(n_data));
  nonzero_candidates.reserve(static_cast<std::size_t>(n_data));
  for (int idx = 0; idx < n_data; ++idx) {
    const int one_based = idx + 1;
    if (data_zero[idx] == TRUE) {
      zero_candidates.push_back(one_based);
    } else {
      nonzero_candidates.push_back(one_based);
    }
  }

  for (int row = 0; row < n_points; ++row) {
    if (points_zero[row] != TRUE) continue;
    int written = 0;
    for (const int idx : zero_candidates) {
      if (self_query && exclude_self && row < n_data && idx == row + 1) continue;
      if (written >= k) break;
      out_indices(row, written) = idx;
      out_distances(row, written) = 0.0;
      ++written;
    }
    for (const int idx : nonzero_candidates) {
      if (written >= k) break;
      out_indices(row, written) = idx;
      out_distances(row, written) = 1.0;
      ++written;
    }
    while (written < k) {
      out_indices(row, written) = NA_INTEGER;
      out_distances(row, written) = R_PosInf;
      ++written;
    }
  }

  return List::create(
    Rcpp::Named("indices") = out_indices,
    Rcpp::Named("distances") = out_distances
  );
}

// [[Rcpp::export]]
NumericMatrix normalized_euclidean_to_similarity_distance_cpp(
    IntegerMatrix indices,
    NumericMatrix distances,
    Rcpp::LogicalVector data_zero,
    Rcpp::LogicalVector points_zero) {
  const int n = indices.nrow();
  const int k = indices.ncol();
  if (distances.nrow() != n || distances.ncol() != k) {
    Rcpp::stop("KNN indices and distances must have the same dimensions");
  }
  if (points_zero.size() != n) {
    Rcpp::stop("points_zero must have one value per query row");
  }

  NumericMatrix out(n, k);
  for (int row = 0; row < n; ++row) {
    const bool query_zero = points_zero[row] == TRUE;
    for (int col = 0; col < k; ++col) {
      const int idx = indices(row, col);
      const double d = distances(row, col);
      if (idx == NA_INTEGER || idx < 1 || idx > data_zero.size()) {
        out(row, col) = R_PosInf;
        continue;
      }
      double value = d * d / 2.0;
      if (value < 0.0 && value > -1e-8) value = 0.0;
      if (value > 2.0 && value < 2.0 + 1e-8) value = 2.0;
      const bool neighbor_zero =
        idx != NA_INTEGER && idx >= 1 && idx <= data_zero.size() &&
        data_zero[idx - 1] == TRUE;
      if (query_zero && neighbor_zero) {
        value = 0.0;
      } else if (query_zero != neighbor_zero) {
        value = 1.0;
      }
      out(row, col) = value;
    }
  }
  return out;
}

// [[Rcpp::export]]
NumericMatrix mips_l2_to_shifted_inner_product_distance_cpp(
    NumericMatrix distances,
    NumericVector points_norm2,
    double radius2) {
  const int n = distances.nrow();
  const int k = distances.ncol();
  if (points_norm2.size() < 1) {
    Rcpp::stop("points_norm2 must contain at least one value");
  }

  NumericMatrix out(n, k);
  for (int row = 0; row < n; ++row) {
    const double q_norm2 = points_norm2[row % points_norm2.size()];
    double best = -std::numeric_limits<double>::infinity();
    std::vector<double> scores(static_cast<std::size_t>(k));
    for (int col = 0; col < k; ++col) {
      const double d = distances(row, col);
      const double score = (radius2 + q_norm2 - d * d) / 2.0;
      scores[static_cast<std::size_t>(col)] = score;
      if (std::isfinite(score) && score > best) best = score;
    }
    for (int col = 0; col < k; ++col) {
      const double score = scores[static_cast<std::size_t>(col)];
      double value = std::isfinite(best) && std::isfinite(score) ?
        best - score : R_PosInf;
      if (!std::isfinite(value)) value = R_PosInf;
      out(row, col) = value;
    }
  }
  return out;
}
