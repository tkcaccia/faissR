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
#include <system_error>
#include <utility>
#include <vector>

namespace {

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

void check_distinct_output_names(const std::string& indices_path,
                                 const std::string& distances_path) {
  std::error_code error;
  const auto ids = std::filesystem::weakly_canonical(indices_path, error);
  if (error) Rcpp::stop("Cannot resolve the sharded KNN index path.");
  const auto values = std::filesystem::weakly_canonical(distances_path, error);
  if (error) Rcpp::stop("Cannot resolve the sharded KNN distance path.");
  if (ids == values) {
    Rcpp::stop("Sharded KNN index and distance files must not alias.");
  }
}

template <typename Id>
using Neighbor = std::pair<float, Id>;

template <typename Id>
int merge_row(Id* ids, float* values, const Rcpp::IntegerMatrix& indices,
    const Rcpp::NumericMatrix& distances, int row, std::uint64_t query,
    std::uint64_t shard_first, std::uint64_t shard_rows,
    std::uint64_t n_vertices, int k, bool exclude_self, int retained_k,
    std::vector<Neighbor<Id>>& candidates, std::vector<Id>& seen) {
  candidates.clear();
  for (int rank = 0; rank < retained_k; ++rank) {
    const auto id = ids[rank];
    if (id == 0) continue;
    if (id > n_vertices || (exclude_self && id == query) ||
        !std::isfinite(values[rank]) || values[rank] < 0.0f) {
      Rcpp::stop("Sharded KNN partial row is invalid.");
    }
    candidates.emplace_back(values[rank], id);
  }
  const auto retained = candidates.size();
  for (int rank = 0; rank < indices.ncol(); ++rank) {
    const int local = indices(row, rank);
    const double distance = distances(row, rank);
    if (local < 1 || static_cast<std::uint64_t>(local) > shard_rows ||
        !std::isfinite(distance) || distance < 0.0 ||
        distance > std::numeric_limits<float>::max()) {
      Rcpp::stop("faissR shard search returned an invalid neighbor.");
    }
    const auto id = shard_first + static_cast<std::uint64_t>(local) - 1;
    if (id > n_vertices) {
      Rcpp::stop("faissR shard neighbor exceeds the graph.");
    }
    if (!exclude_self || id != query) {
      candidates.emplace_back(static_cast<float>(distance),
                              static_cast<Id>(id));
    }
  }
  // Each shard normally supplies a ranked row and the previous pass wrote
  // a ranked top-k. Merge only the prefix needed for k distinct neighbors.
  // Keep a fallback for unordered shard output and float32 rounding ties.
  auto previous = candidates.begin();
  const auto split = previous + retained;
  auto incoming = split;
  const auto end = candidates.end();
  if (!std::is_sorted(previous, split)) std::sort(previous, split);
  if (!std::is_sorted(incoming, end)) std::sort(incoming, end);
  std::fill(seen.begin(), seen.end(), 0);
  const auto mask = seen.size() - 1;
  int selected = 0;
  while (previous != split || incoming != end) {
    const auto& [distance, id] = (incoming == end ||
      (previous != split && *previous <= *incoming)) ? *previous++ : *incoming++;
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

template <typename Id>
void merge_shard(const std::string& indices_path,
    const std::string& distances_path, const Rcpp::IntegerMatrix& indices,
    const Rcpp::NumericMatrix& distances, std::uint64_t query_first,
    std::uint64_t shard_first, std::uint64_t shard_rows,
    std::uint64_t n_vertices, int k, bool first_shard,
    std::uint64_t n_queries, bool exclude_self) {
  const auto id_row_bytes = static_cast<std::uint64_t>(k) * sizeof(Id);
  const auto distance_row_bytes = static_cast<std::uint64_t>(k) * sizeof(float);
  const auto max_extent = static_cast<std::uint64_t>(
    std::numeric_limits<std::streamoff>::max());
  if (n_queries > max_extent / id_row_bytes ||
      n_queries > max_extent / distance_row_bytes) {
    Rcpp::stop("Sharded KNN output exceeds the file offset limit.");
  }
  const auto start = query_first - 1;
  const auto expected_rows = first_shard ? start : n_queries;
  check_file_size(indices_path, expected_rows * id_row_bytes, first_shard);
  check_file_size(distances_path, expected_rows * distance_row_bytes,
                  first_shard);
  const auto flags = std::ios::binary | std::ios::out |
    (first_shard ? std::ios::app : std::ios::in);
  std::fstream ids(indices_path, flags);
  std::fstream values(distances_path, flags);
  if (!ids || !values) Rcpp::stop("Cannot open sharded KNN partial files.");
  // equivalent() requires existing paths on some platforms. Neither stream
  // truncates, so check file identity after creation and before any write.
  std::error_code error;
  if (std::filesystem::equivalent(indices_path, distances_path, error)) {
    Rcpp::stop("Sharded KNN index and distance files must not alias.");
  }
  if (error) Rcpp::stop("Cannot verify distinct sharded KNN output files.");
  const int block_rows = std::min(indices.nrow(),
    std::max(1, std::min(10000, 1000000 / k)));
  std::vector<Id> old_ids(
    static_cast<std::size_t>(block_rows) * k);
  std::vector<float> old_distances(old_ids.size());
  const int retained_k = first_shard ? 0 : k;
  std::vector<Neighbor<Id>> candidates;
  candidates.reserve(static_cast<std::size_t>(retained_k) + indices.ncol());
  std::uint64_t seen_size = 1;
  while (seen_size < 2ULL * k) seen_size *= 2;
  if (seen_size > std::numeric_limits<std::size_t>::max()) {
    Rcpp::stop("Sharded KNN deduplication exceeds the address space.");
  }
  std::vector<Id> seen(static_cast<std::size_t>(seen_size));
  for (int block = 0; block < indices.nrow();) {
    const int rows = std::min(block_rows, indices.nrow() - block);
    const auto id_bytes = static_cast<std::streamsize>(rows * id_row_bytes);
    const auto distance_bytes =
      static_cast<std::streamsize>(rows * distance_row_bytes);
    const auto first_row = start + static_cast<std::uint64_t>(block);
    const auto id_offset =
      static_cast<std::streamoff>(first_row * id_row_bytes);
    const auto distance_offset =
      static_cast<std::streamoff>(first_row * distance_row_bytes);
    if (!first_shard) {
      ids.seekg(id_offset);
      values.seekg(distance_offset);
      ids.read(reinterpret_cast<char*>(old_ids.data()), id_bytes);
      values.read(reinterpret_cast<char*>(old_distances.data()),
                  distance_bytes);
      if (!ids || !values) Rcpp::stop("Sharded KNN partial read failed.");
    }
    for (int local_row = 0; local_row < rows; ++local_row) {
      const int row = block + local_row;
      const auto position = static_cast<std::size_t>(local_row) * k;
      const auto selected = merge_row(old_ids.data() + position,
        old_distances.data() + position, indices, distances, row,
        query_first + row, shard_first, shard_rows, n_vertices, k,
        exclude_self, retained_k, candidates, seen);
      if (exclude_self &&
          shard_first + shard_rows - 1 == n_vertices &&
          n_queries == n_vertices &&
          selected != k) {
        Rcpp::stop("Full KNN row has too few distinct non-self neighbors.");
      }
    }
    ids.seekp(id_offset);
    values.seekp(distance_offset);
    ids.write(reinterpret_cast<const char*>(old_ids.data()), id_bytes);
    values.write(reinterpret_cast<const char*>(old_distances.data()),
                 distance_bytes);
    if (!ids || !values) Rcpp::stop("Sharded KNN partial write failed.");
    block += rows;
  }
  ids.flush();
  values.flush();
  if (!ids || !values) Rcpp::stop("Sharded KNN partial flush failed.");
}

std::uint64_t merge_count(double value) {
  if (!std::isfinite(value) || value < 1 || value != std::floor(value) ||
      value > 9007199254740991.0) {
    Rcpp::stop("Invalid sharded KNN merge dimensions.");
  }
  return static_cast<std::uint64_t>(value);
}

bool wide_index_path(const std::string& indices_path) {
  std::filesystem::path path(indices_path);
  if (path.extension() == ".part") path.replace_extension();
  return path.extension() == ".u64";
}

}  // namespace

extern "C" SEXP faissR_merge_knn_shard_v1(SEXP arguments) {
  // Let errors unwind through the C++ caller to its R entry-point boundary.
  Rcpp::List args(arguments);
  const std::string indices_path = args["indices_path"];
  const std::string distances_path = args["distances_path"];
  const Rcpp::IntegerMatrix indices = args["indices"];
  const Rcpp::NumericMatrix distances = args["distances"];
  const auto query_first = merge_count(args["query_first"]);
  const auto shard_first = merge_count(args["shard_first"]);
  const auto shard_rows = merge_count(args["shard_rows"]);
  const auto n_vertices = merge_count(args["n_vertices"]);
  const double queries = args["n_queries"];
  const auto n_queries = queries < 0 ? n_vertices : merge_count(queries);
  const auto query_rows = static_cast<std::uint64_t>(indices.nrow());
  const int k = args["k"];
  const bool first_shard = args["first_shard"];
  const bool exclude_self = args["exclude_self"];
  if (n_vertices < 2 || k < 1 || static_cast<std::uint64_t>(k) > n_vertices ||
      (exclude_self && static_cast<std::uint64_t>(k) == n_vertices) ||
      shard_rows < 2 || shard_rows > std::numeric_limits<int>::max() ||
      indices.nrow() != distances.nrow() ||
      indices.ncol() != distances.ncol() || indices.nrow() < 1 ||
      indices.ncol() < 1 || shard_first > n_vertices ||
      shard_rows > n_vertices - shard_first + 1 || query_first > n_queries ||
      query_rows > n_queries - query_first + 1) {
    Rcpp::stop("Invalid sharded KNN merge dimensions.");
  }
  check_distinct_output_names(indices_path, distances_path);
  if (wide_index_path(indices_path)) {
    merge_shard<std::uint64_t>(indices_path, distances_path, indices, distances,
      query_first, shard_first, shard_rows, n_vertices, k, first_shard,
      n_queries, exclude_self);
  } else {
    if (n_vertices > std::numeric_limits<std::uint32_t>::max()) {
      Rcpp::stop("Sharded KNN above UINT32_MAX needs a .u64 index file.");
    }
    merge_shard<std::uint32_t>(indices_path, distances_path, indices, distances,
      query_first, shard_first, shard_rows, n_vertices, k, first_shard,
      n_queries, exclude_self);
  }
  return Rcpp::List::create(
    Rcpp::Named("provider") = "faissR",
    Rcpp::Named("method") = "shard_merge");
}
