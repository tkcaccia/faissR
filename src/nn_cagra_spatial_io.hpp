// SPDX-License-Identifier: MIT
// Included inside the native file-backed KNN implementation.
using RoutedNeighbor = std::pair<float, std::uint32_t>;

List cagra_spatial_pack(List spec, NumericMatrix centers_r,
    const std::string& prefix, int batch, int workers, int capacity,
    int minimum, int maximum, double margin, bool store_vectors) {
  posting_require_little_endian();
  const auto file = file_matrix(spec);
  const int lists = centers_r.nrow();
  if (lists < 2 || lists > 128 || file.rows > INT_MAX ||
      file.columns != static_cast<std::uint64_t>(centers_r.ncol()) ||
      batch < 1 || batch > 32768 || workers < 1 || capacity < 1 ||
      minimum < 1 || maximum < minimum || maximum > lists ||
      !std::isfinite(margin) || margin < 0) {
    Rcpp::stop("Invalid spatial CAGRA partition request.");
  }
  const auto cols = file.columns;
  const auto centers = posting_centers(centers_r);
  std::ifstream input(file.path, std::ios::binary);
  if (!input) Rcpp::stop("Cannot open spatial CAGRA input.");
  std::vector<float> values(posting_checked_product(batch, cols));
  std::vector<float> packed(store_vectors ? posting_checked_product(
    posting_checked_product(batch, maximum), cols) : 0);
  std::vector<int> membership(static_cast<std::size_t>(batch) * maximum, -1);
  std::vector<std::uint32_t> ids(membership.size());
  const int streams = 2 * lists;
  std::vector<std::size_t> counts(streams), next(streams), starts(streams + 1);
  std::vector<int> total(streams);
  Rcpp::CharacterVector files(streams), id_paths(streams);
  for (int list = 0; list < streams; ++list) {
    const auto name = prefix + "-" + std::to_string(list);
    if (std::filesystem::exists(name + ".f32") ||
        std::filesystem::exists(name + ".u32")) {
      Rcpp::stop("Spatial CAGRA partition already exists.");
    }
    files[list] = name + ".f32";
    id_paths[list] = name + ".u32";
  }
  for (std::uint64_t first = 0; first < file.rows; first += batch) {
    const int rows = static_cast<int>(std::min<std::uint64_t>(
      file.rows - first, batch));
    read_file_rows(input, file, first, rows, values.data());
#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
#endif
    {
      std::vector<std::pair<double, int>> scores(lists);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int row = 0; row < rows; ++row) {
        const auto* point = values.data() + row * cols;
        for (int list = 0; list < lists; ++list) {
          const auto* center = centers.data() + list * cols;
          double distance = 0;
          for (std::uint64_t col = 0; col < cols; ++col) {
            const double delta = static_cast<double>(point[col]) - center[col];
            distance += delta * delta;
          }
          scores[list] = {std::isfinite(distance) ? distance :
            std::numeric_limits<double>::infinity(), list};
        }
        std::partial_sort(scores.begin(), scores.begin() + maximum,
                          scores.end());
        const double limit = scores.front().first * (1 + margin);
        auto* destinations = membership.data() +
          static_cast<std::size_t>(row) * maximum;
        for (int rank = 0; rank < maximum; ++rank) {
          const auto item = scores[rank];
          destinations[rank] = std::isfinite(item.first) &&
            (rank < minimum || item.first <= limit) ?
              item.second + (rank ? lists : 0) : -1;
        }
      }
    }
    std::fill(counts.begin(), counts.end(), 0);
    for (int row = 0; row < rows; ++row) {
      const auto at = static_cast<std::size_t>(row) * maximum;
      if (membership[at] < 0) Rcpp::stop("Nonfinite spatial CAGRA input.");
      for (int rank = 0; rank < maximum && membership[at + rank] >= 0;
           ++rank) ++counts[membership[at + rank]];
    }
    for (int list = 0; list < streams; ++list) {
      const std::size_t limit = list < lists ? capacity : file.rows;
      if (counts[list] > limit - total[list]) {
        return List::create(Rcpp::_["capacity_exceeded"] = true);
      }
      starts[list + 1] = starts[list] + counts[list];
      next[list] = starts[list];
      total[list] += static_cast<int>(counts[list]);
    }
    for (int row = 0; row < rows; ++row) {
      const auto at = static_cast<std::size_t>(row) * maximum;
      for (int rank = 0; rank < maximum && membership[at + rank] >= 0;
           ++rank) {
        const auto write = next[membership[at + rank]]++;
        ids[write] = static_cast<std::uint32_t>(first + row + 1);
        if (store_vectors) std::copy_n(values.data() + row * cols, cols,
                                       packed.data() + write * cols);
      }
    }
    for (int list = 0; list < streams; ++list) {
      if (!counts[list]) continue;
      const auto start = starts[list];
      const auto count = counts[list];
      if (store_vectors) {
        std::ofstream points(Rcpp::as<std::string>(files[list]),
                             std::ios::binary | std::ios::app);
        points.write(reinterpret_cast<const char*>(packed.data() + start * cols),
                     count * cols * sizeof(float));
        points.close();
        if (!points) Rcpp::stop("Cannot write spatial partition vectors.");
      }
      std::ofstream indices(Rcpp::as<std::string>(id_paths[list]),
                            std::ios::binary | std::ios::app);
      indices.write(reinterpret_cast<const char*>(ids.data() + start),
                    count * sizeof(ids[0]));
      indices.close();
      if (!indices) Rcpp::stop("Cannot write spatial partition IDs.");
    }
    Rcpp::checkUserInterrupt();
  }
  return List::create(Rcpp::_["vectors"] = files, Rcpp::_["ids"] = id_paths,
                      Rcpp::_["counts"] = total);
}

void cagra_spatial_gather(List spec, const std::string& path,
    const Rcpp::IntegerVector& members, bool append) {
  const auto file = file_matrix(spec);
  const auto cols = file.columns;
  const auto tile = std::max<std::uint64_t>(1, (8u * 1024 * 1024) / (4 * cols));
  if (members.size() < 1 || members[0] < 1 ||
      static_cast<std::uint64_t>(members[members.size() - 1]) > file.rows ||
      std::filesystem::exists(path) != append)
    Rcpp::stop("Invalid spatial gather.");
  std::ifstream input(file.path, std::ios::binary);
  std::ofstream output(path, std::ios::binary |
    (append ? std::ios::app : std::ios::out));
  if (!input || !output) Rcpp::stop("Cannot open spatial gather files.");
  std::vector<float> values(tile * cols);
  for (R_xlen_t i = 0; i < members.size();) {
    const auto first = static_cast<std::uint64_t>(members[i]);
    R_xlen_t end = i + 1;
    for (; end < members.size() &&
           static_cast<std::uint64_t>(members[end]) - first < tile; ++end) {}
    const auto span = static_cast<std::uint64_t>(members[end - 1]) - first + 1;
    read_file_rows(input, file, first - 1, span, values.data());
    for (; i < end; ++i) {
      const auto row = static_cast<std::uint64_t>(members[i]) - first;
      output.write(reinterpret_cast<const char*>(values.data() + row * cols),
                   cols * sizeof(float));
    }
    Rcpp::checkUserInterrupt();
  }
  output.close();
  if (!output) Rcpp::stop("Cannot write staged spatial vectors.");
}

NumericMatrix cagra_spatial_sample(List spec, int samples) {
  const auto file = file_matrix(spec);
  if (samples < 2 || samples > 65536 || file.rows > INT_MAX ||
      file.rows < static_cast<std::uint64_t>(samples)) {
    Rcpp::stop("Invalid spatial CAGRA training sample.");
  }
  std::ifstream input(file.path, std::ios::binary);
  if (!input) Rcpp::stop("Cannot read spatial CAGRA training input.");
  NumericMatrix result(samples, file.columns);
  std::vector<float> point(file.columns);
  for (int i = 0; i < samples; ++i) {
    const auto row = (2 * std::uint64_t(i) + 1) * file.rows /
      (2 * static_cast<std::uint64_t>(samples));
    read_file_rows(input, file, row, 1, point.data());
    for (std::uint64_t col = 0; col < file.columns; ++col)
      result(i, col) = point[col];
    if ((i & 255) == 0) Rcpp::checkUserInterrupt();
  }
  return result;
}

void cagra_spatial_emit(const std::string& path, Rcpp::IntegerVector members,
    Rcpp::IntegerVector queries, int first, Rcpp::IntegerMatrix ids,
    NumericMatrix distances) {
  if (first < 1 || ids.nrow() < 1 ||
      first - 1 + std::int64_t(ids.nrow()) > queries.size() ||
      ids.nrow() != distances.nrow() || ids.ncol() != distances.ncol())
    Rcpp::stop("Invalid spatial CAGRA result batch.");
  const auto width = ids.ncol();
  std::vector<std::uint32_t> records(
    static_cast<std::size_t>(ids.nrow()) * (2 * width + 1));
  for (int i = 0; i < ids.nrow(); ++i) {
    auto* record = records.data() + std::size_t(i) * (2 * width + 1);
    record[0] = queries[first - 1 + i];
    for (int k = 0; k < width; ++k) {
      const int id = ids(i, k);
      const float distance = static_cast<float>(distances(i, k));
      if (id < 1 || id > members.size() || !std::isfinite(distance) ||
          distance < 0 || record[0] == static_cast<unsigned>(members[id - 1]))
        Rcpp::stop("Invalid spatial CAGRA neighbor.");
      record[2 * k + 1] = members[id - 1];
      std::memcpy(record + 2 * k + 2, &distance, sizeof(distance));
    }
  }
  std::ofstream file(path, std::ios::binary | std::ios::app);
  file.write(reinterpret_cast<const char*>(records.data()),
             records.size() * sizeof(records[0]));
  file.close();
  if (!file) Rcpp::stop("Cannot save spatial CAGRA result batch.");
}

class SpatialResult {
 public:
  SpatialResult(const std::string& path, int k)
      : input_(path, std::ios::binary), record_(2 * k + 1) {
    if (!input_) Rcpp::stop("Cannot open spatial CAGRA results.");
  }

  std::uint32_t advance() {
    input_.read(reinterpret_cast<char*>(record_.data()),
                record_.size() * sizeof(record_[0]));
    if (!input_) {
      if (input_.eof() && input_.gcount() == 0) return 0;
      Rcpp::stop("Truncated spatial CAGRA result.");
    }
    if (record_[0] <= last_) Rcpp::stop("Spatial CAGRA results are unordered.");
    return last_ = record_[0];
  }

  void gather(std::vector<RoutedNeighbor>& candidates, std::uint32_t n) {
    for (std::size_t at = 1; at < record_.size(); at += 2) {
      const auto id = record_[at];
      if (!id || id > n || id == last_)
        Rcpp::stop("Invalid routed KNN result.");
      float distance;
      std::memcpy(&distance, record_.data() + at + 1, sizeof(distance));
      if (!std::isfinite(distance) || distance < 0)
        Rcpp::stop("Invalid routed KNN distance.");
      candidates.emplace_back(distance, id);
    }
  }

 private:
  std::ifstream input_;
  std::vector<std::uint32_t> record_;
  std::uint32_t last_ = 0;
};

void cagra_spatial_merge(Rcpp::CharacterVector paths,
    const std::string& indices, const std::string& distances, int n, int k,
    int workers) {
  if (n < 2 || k < 1 || k > 1023 || k >= n || paths.size() < 1 || workers < 1 ||
      paths.size() > 256 || indices == distances ||
      std::filesystem::exists(indices) || std::filesystem::exists(distances)) {
    Rcpp::stop("Invalid spatial CAGRA output.");
  }
  std::ofstream ids(indices, std::ios::binary), values(distances, std::ios::binary);
  if (!ids || !values) Rcpp::stop("Cannot open routed KNN graph output.");
  using Item = std::pair<std::uint32_t, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heads;
  std::vector<SpatialResult> streams;
  for (R_xlen_t slot = 0; slot < paths.size(); ++slot) {
    streams.emplace_back(Rcpp::as<std::string>(paths[slot]), k);
    const auto row = streams.back().advance();
    if (row) heads.emplace(row, slot);
  }
  // As in resident assembly, workers own disjoint output rows. Keep I/O
  // ordered and use at most 8 MiB of candidates and 4 MiB of results
  // from the routing reserve, independent of rows and replica count.
  const auto width = std::size_t(k) * streams.size();
  const auto slots = (8u << 20) / sizeof(RoutedNeighbor);
  const int block = std::min({n, 4096, (4 << 20) / (8 * k)});
  std::vector<RoutedNeighbor> candidates;
  candidates.reserve(std::min(slots, width * block));
  std::vector<std::size_t> offsets(block + 1);
  std::vector<std::uint32_t> kept(block * k);
  std::vector<float> scores(block * k);
  for (std::uint32_t row = 1; row <= static_cast<unsigned>(n);) {
    candidates.clear();
    int rows = 0;
    while (rows < block && row <= static_cast<unsigned>(n) &&
           candidates.size() + width <= slots) {
      while (!heads.empty() && heads.top().first == row) {
        const auto slot = heads.top().second;
        heads.pop();
        auto& stream = streams[slot];
        stream.gather(candidates, n);
        const auto next = stream.advance();
        if (next) heads.emplace(next, slot);
      }
      offsets[++rows] = candidates.size();
      ++row;
    }
    int missing = 0;
#ifdef _OPENMP
    const int team = std::min(workers, std::max(1, rows / 128));
#pragma omp parallel for num_threads(team) if(team > 1) reduction(|:missing)
#endif
    for (int i = 0; i < rows; ++i) {
      auto first = candidates.begin() + offsets[i];
      auto last = candidates.begin() + offsets[i + 1];
      if (last - first < k) { missing = 1; continue; }
      // Order the tail only if duplicate IDs consume winning slots.
      auto split = first + k;
      if (split != last) std::nth_element(first, split, last);
      std::sort(first, split);
      auto start = kept.begin() + i * k;
      auto end = start;
      for (auto at = first; at != last; ++at) {
        if (at == split) std::sort(split, last);
        if (std::find(start, end, at->second) != end) continue;
        scores[end - kept.begin()] = at->first;
        *end++ = at->second;
        if (end == start + k) break;
      }
      if (end != start + k) missing = 1;
    }
    if (missing) Rcpp::stop("Incomplete routed KNN graph.");
    const auto bytes = std::size_t(rows) * k * sizeof(float);
    ids.write(reinterpret_cast<const char*>(kept.data()), bytes);
    values.write(reinterpret_cast<const char*>(scores.data()), bytes);
    if (!ids || !values) Rcpp::stop("Cannot write routed KNN graph.");
    Rcpp::checkUserInterrupt();
  }
  ids.close();
  values.close();
  if (!ids || !values || !heads.empty())
    Rcpp::stop("Cannot finish routed KNN graph.");
}
