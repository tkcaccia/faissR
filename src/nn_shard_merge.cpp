/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */

#include <Rcpp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>
#include <vector>

namespace {

using Neighbor = std::pair<float, std::uint32_t>;

void check_file_size(const std::string& path, std::uint64_t expected,
                     bool allow_missing) {
  std::error_code error;
  if (allow_missing && !std::filesystem::exists(path, error)) {
    if (expected == 0) return;
  }
  const auto size = std::filesystem::file_size(path, error);
  if (error || size != expected) {
    Rcpp::stop("Sharded KNN partial file has an unexpected size.");
  }
}

int merge_row(std::uint32_t* ids, float* values,
                                const Rcpp::IntegerMatrix& indices,
                                const Rcpp::NumericMatrix& distances,
                                int row, std::uint64_t query,
                                std::uint64_t shard_first,
                                std::uint64_t shard_rows,
                                int n_vertices, int k,
                                bool exclude_self, int retained_k,
                                std::vector<Neighbor>& candidates,
                                std::vector<std::uint32_t>& seen) {
  candidates.clear();
  for (int rank = 0; rank < retained_k; ++rank) {
    const auto id = ids[rank];
    if (id == 0) continue;
    if (id > static_cast<std::uint32_t>(n_vertices) ||
        (exclude_self && id == query) ||
        !std::isfinite(values[rank]) || values[rank] < 0.0f) {
      Rcpp::stop("Sharded KNN partial row is invalid.");
    }
    candidates.emplace_back(values[rank], id);
  }
  for (int rank = 0; rank < indices.ncol(); ++rank) {
    const int local = indices(row, rank);
    const double distance = distances(row, rank);
    if (local < 1 || static_cast<std::uint64_t>(local) > shard_rows ||
        !std::isfinite(distance) || distance < 0.0) {
      Rcpp::stop("faissR shard search returned an invalid neighbor.");
    }
    const auto id = shard_first + static_cast<std::uint64_t>(local) - 1;
    if (id > static_cast<std::uint64_t>(n_vertices)) {
      Rcpp::stop("faissR shard neighbor exceeds the graph.");
    }
    if (!exclude_self || id != query) {
      candidates.emplace_back(static_cast<float>(distance),
                              static_cast<std::uint32_t>(id));
    }
  }
  std::sort(candidates.begin(), candidates.end());
  std::fill(seen.begin(), seen.end(), 0);
  const auto mask = seen.size() - 1;
  int selected = 0;
  for (const auto& [distance, id] : candidates) {
    // Only the selected IDs enter this table. It stays at most half full.
    auto cell = ((id * 11400714819323198485ULL) >> 32) & mask;
    while (seen[cell] && seen[cell] != id) cell = (cell + 1) & mask;
    if (seen[cell]) continue;
    seen[cell] = id;
    ids[selected] = id;
    values[selected] = distance;
    if (++selected == k) break;
  }
  std::fill(ids + selected, ids + k, 0);
  std::fill(values + selected, values + k,
            std::numeric_limits<float>::infinity());
  return selected;
}

}  // namespace

void faissR_merge_knn_shard_impl(std::string indices_path,
                                 std::string distances_path,
                                 Rcpp::IntegerMatrix indices,
                                 Rcpp::NumericMatrix distances,
                                 double query_first,
                                 double shard_first,
                                 double shard_rows,
                                 double n_vertices,
                                 int k, bool first_shard,
                                 double n_queries = -1.0,
                                 bool exclude_self = true) {
  if (n_queries < 0) n_queries = n_vertices;
  if (!std::isfinite(query_first) || !std::isfinite(shard_first) ||
      !std::isfinite(shard_rows) || !std::isfinite(n_vertices) ||
      !std::isfinite(n_queries) ||
      query_first < 1 || shard_first < 1 || shard_rows < 2 ||
      n_vertices < 2 || n_vertices > std::numeric_limits<int>::max() ||
      n_queries < 1 || n_queries > std::numeric_limits<int>::max() ||
      query_first != std::floor(query_first) ||
      shard_first != std::floor(shard_first) ||
      shard_rows != std::floor(shard_rows) ||
      n_vertices != std::floor(n_vertices) ||
      n_queries != std::floor(n_queries) || k < 1 ||
      k > n_vertices || (exclude_self && k >= n_vertices) ||
      indices.nrow() != distances.nrow() ||
      indices.ncol() != distances.ncol() || indices.nrow() < 1 ||
      indices.ncol() < 1 ||
      shard_first + shard_rows - 1 > n_vertices ||
      query_first + indices.nrow() - 1 > n_queries) {
    Rcpp::stop("Invalid sharded KNN merge dimensions.");
  }
  const auto start = static_cast<std::uint64_t>(query_first) - 1;
  const auto total_bytes = static_cast<std::uint64_t>(n_queries) * k * 4;
  const auto prior_bytes = start * k * 4;
  const auto expected = first_shard ? prior_bytes : total_bytes;
  check_file_size(indices_path, expected, first_shard);
  check_file_size(distances_path, expected, first_shard);
  const auto flags = std::ios::binary | std::ios::out |
    (first_shard ? std::ios::app : std::ios::in);
  std::fstream ids(indices_path, flags);
  std::fstream values(distances_path, flags);
  if (!ids || !values) Rcpp::stop("Cannot open sharded KNN partial files.");
  const int block_rows = std::min(indices.nrow(),
    std::max(1, std::min(10000, 1000000 / k)));
  std::vector<std::uint32_t> old_ids(
    static_cast<std::size_t>(block_rows) * k);
  std::vector<float> old_distances(old_ids.size());
  const int retained_k = first_shard ? 0 : k;
  std::vector<Neighbor> candidates;
  candidates.reserve(static_cast<std::size_t>(retained_k) + indices.ncol());
  std::uint64_t seen_size = 1;
  while (seen_size < 2ULL * k) seen_size *= 2;
  if (seen_size > std::numeric_limits<std::size_t>::max()) {
    Rcpp::stop("Sharded KNN deduplication exceeds the address space.");
  }
  std::vector<std::uint32_t> seen(static_cast<std::size_t>(seen_size));
  for (int block = 0; block < indices.nrow(); block += block_rows) {
    const int rows = std::min(block_rows, indices.nrow() - block);
    const auto bytes = static_cast<std::streamsize>(rows) * k * 4;
    const auto offset = static_cast<std::streamoff>(
      (start + static_cast<std::uint64_t>(block)) * k * 4);
    if (!first_shard) {
      ids.seekg(offset);
      values.seekg(offset);
      ids.read(reinterpret_cast<char*>(old_ids.data()), bytes);
      values.read(reinterpret_cast<char*>(old_distances.data()), bytes);
      if (!ids || !values) Rcpp::stop("Sharded KNN partial read failed.");
    }
    for (int local_row = 0; local_row < rows; ++local_row) {
      const int row = block + local_row;
      const auto position = static_cast<std::size_t>(local_row) * k;
      const auto selected = merge_row(old_ids.data() + position,
        old_distances.data() + position, indices, distances, row,
        start + row + 1, static_cast<std::uint64_t>(shard_first),
        static_cast<std::uint64_t>(shard_rows),
        static_cast<int>(n_vertices), k, exclude_self, retained_k,
        candidates, seen);
      if (exclude_self &&
          shard_first + shard_rows - 1 == n_vertices &&
          n_queries == n_vertices &&
          selected != k) {
        Rcpp::stop("Full KNN row has too few distinct non-self neighbors.");
      }
    }
    ids.seekp(offset);
    values.seekp(offset);
    ids.write(reinterpret_cast<const char*>(old_ids.data()), bytes);
    values.write(reinterpret_cast<const char*>(old_distances.data()), bytes);
    if (!ids || !values) Rcpp::stop("Sharded KNN partial write failed.");
  }
  ids.flush();
  values.flush();
  if (!ids || !values) Rcpp::stop("Sharded KNN partial flush failed.");
}

extern "C" SEXP faissR_merge_knn_shard_v1(SEXP arguments) {
  Rcpp::List args(arguments);
  faissR_merge_knn_shard_impl(
    Rcpp::as<std::string>(args["indices_path"]),
    Rcpp::as<std::string>(args["distances_path"]),
    Rcpp::as<Rcpp::IntegerMatrix>(args["indices"]),
    Rcpp::as<Rcpp::NumericMatrix>(args["distances"]),
    Rcpp::as<double>(args["query_first"]),
    Rcpp::as<double>(args["shard_first"]),
    Rcpp::as<double>(args["shard_rows"]),
    Rcpp::as<double>(args["n_vertices"]),
    Rcpp::as<int>(args["k"]),
    Rcpp::as<bool>(args["first_shard"]),
    Rcpp::as<double>(args["n_queries"]),
    Rcpp::as<bool>(args["exclude_self"]));
  return Rcpp::List::create(
    Rcpp::Named("provider") = "faissR",
    Rcpp::Named("method") = "shard_merge");
}
