// SPDX-License-Identifier: MIT
#ifndef FAISSR_FILE_MATRIX_HPP
#define FAISSR_FILE_MATRIX_HPP

#include <Rcpp.h>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

namespace faissr_file {

struct FileMatrix {
  std::string path;
  std::uint64_t rows;
  std::uint64_t columns;
  std::uint64_t first;
  std::uint64_t header;
  std::string format;
};

inline std::uint64_t positive_integer(SEXP value, const char* name) {
  const double number = Rcpp::as<double>(value);
  if (!std::isfinite(number) || number < 1 ||
      number != std::floor(number) || number > 9007199254740991.0) {
    Rcpp::stop("%s must be an exact positive integer", name);
  }
  return static_cast<std::uint64_t>(number);
}

inline constexpr auto file_knn_row_limit =
    std::numeric_limits<std::uint32_t>::max();
inline constexpr auto file_view_parent_limit =
    std::numeric_limits<std::uint64_t>::max();

inline FileMatrix file_matrix(
    Rcpp::List spec, std::uint64_t row_limit = file_knn_row_limit) {
  const std::string format = Rcpp::as<std::string>(spec["format"]);
  if (format == "view") {
    FileMatrix source = file_matrix(Rcpp::as<Rcpp::List>(spec["source"]),
                                    file_view_parent_limit);
    const auto first = positive_integer(spec["first"], "view first");
    const auto rows = positive_integer(spec["nrow"], "view nrow");
    if (rows > row_limit)
      Rcpp::stop("File-backed KNN view size exceeds native row limits");
    if (first > source.rows || rows > source.rows - first + 1) {
      Rcpp::stop("File-backed view exceeds its source");
    }
    source.first += first - 1;
    source.rows = rows;
    source.format = "view_" + source.format;
    return source;
  }
  if (format != "f32" && format != "fbin") {
    Rcpp::stop("File-backed KNN requires f32 or fbin input");
  }
  FileMatrix result{
    Rcpp::as<std::string>(spec["path"]),
    positive_integer(spec["nrow"], "nrow"),
    positive_integer(spec["ncol"], "ncol"),
    0,
    format == "fbin" ? 8u : 0u,
    format
  };
  const auto extent_limit = static_cast<std::uint64_t>(
    std::numeric_limits<std::streamoff>::max());
  if (result.rows > row_limit ||
      (format == "fbin" && result.rows > file_knn_row_limit) ||
      result.columns > std::numeric_limits<int>::max() ||
      result.rows > (extent_limit - result.header) / (4 * result.columns)) {
    Rcpp::stop("File-backed dimensions exceed native limits");
  }
  const std::uint64_t expected = result.header +
    result.rows * result.columns * 4;
  if (!std::filesystem::is_regular_file(result.path) ||
      std::filesystem::file_size(result.path) != expected) {
    Rcpp::stop("File-backed source size differs from descriptor");
  }
  if (format == "fbin") {
    std::ifstream input(result.path, std::ios::binary);
    std::uint32_t shape[2] = {0, 0};
    input.read(reinterpret_cast<char*>(shape), sizeof(shape));
    if (!input || shape[0] != result.rows ||
        shape[1] != result.columns) {
      Rcpp::stop("fbin header differs from descriptor");
    }
  }
  return result;
}

}  // namespace faissr_file

#endif
