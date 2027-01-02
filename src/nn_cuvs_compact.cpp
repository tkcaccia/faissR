#include "nn_cagra_compact.hpp"
#include "nn_cagra_rerank.hpp"
#include "nn_cagra_expand.hpp"
#include "nn_cagra_shortlist.cuh"
#include "nn_cagra_build.hpp"
#include "nn_cagra_distribution.hpp"

#include <atomic>
#include <type_traits>
#include <exception>

#include <cuda_runtime.h>
#include <cuvs/neighbors/cagra.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <chrono>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace faissr {
namespace {

namespace cagra = cuvs::neighbors::cagra;
using Clock = std::chrono::steady_clock;
using Id = std::uint32_t;
using Neighbor = CompactNeighbor;
const Neighbor missing{std::numeric_limits<float>::infinity(), missing_compact_id};

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

double free_device() {
  std::size_t available = 0, total = 0;
  check(cudaMemGetInfo(&available, &total), "Query compact CAGRA device memory");
  return static_cast<double>(available);
}

template<class T> struct FreeDevice {
  void operator()(T* address) const noexcept { cudaFree(address); }
};
template<class T> using Device = std::unique_ptr<T, FreeDevice<T>>;

template<class T> Device<T> allocate(std::size_t count) {
  T* address = nullptr;
  check(cudaMalloc(&address, count * sizeof(T)), "Allocate compact CAGRA device buffer");
  return Device<T>(address);
}

class FloatRows {
 public:
  FloatRows(const std::string& path, std::uint64_t offset, int rows, int columns,
            bool map_input, const int* row_ids = nullptr)
      : columns_(columns), offset_(offset), row_ids_(row_ids) {
    const auto page = ::sysconf(_SC_PAGE_SIZE);
    const std::uint64_t bytes = 4ULL * rows * columns;
    if (offset % 4 != 0 || page <= 0 || offset >
        static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - bytes) {
      throw std::runtime_error("Invalid compact CAGRA file offset");
    }
    const auto page_bytes = static_cast<std::uint64_t>(page);
    if ((page_bytes & (page_bytes - 1)) == 0) page_bytes_ = page_bytes;
    const auto start = offset / page * page;
    length_ = offset - start + bytes;
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("Cannot open compact CAGRA source");
    struct stat info{};
    if (::fstat(fd_, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0 ||
        static_cast<std::uint64_t>(info.st_size) < offset + bytes) {
      ::close(fd_);
      throw std::runtime_error("Compact CAGRA source is shorter than its input view");
    }
    if (!map_input) return;
    data_ = ::mmap(nullptr, length_, PROT_READ, MAP_PRIVATE, fd_,
                   static_cast<off_t>(start));
    if (data_ == MAP_FAILED) {
      ::close(fd_);
      throw std::runtime_error("Cannot map compact CAGRA source");
    }
    first_ = reinterpret_cast<const float*>(
      static_cast<const char*>(data_) + (offset - start));
  }

  FloatRows(const FloatRows&) = delete;
  FloatRows& operator=(const FloatRows&) = delete;
  ~FloatRows() {
    if (data_ != MAP_FAILED) ::munmap(data_, length_);
    ::close(fd_);
  }
  const float* row(int i) const { return first_ + std::size_t(i) * columns_; }
  CompactReadLayout read_layout() const { return {offset_, page_bytes_}; }
  void advise(int hint) const {
    if (data_ != MAP_FAILED) ::madvise(data_, length_, hint);
  }
  void avoid_readahead() const { ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM); }
  bool read_rows(int first, int count, float* buffer) const {
    if (!row_ids_)
      return compact_read_file_rows(fd_, offset_, columns_, first, count, buffer);
    constexpr int max_window_bytes = 256 * 1024;
    const int window_rows = std::max(1, max_window_bytes / (4 * columns_));
    thread_local std::vector<float> window;
    for (int done = 0; done < count;) {
      const int begin = row_ids_[first + done];
      int end = done + 1;
      while (end < count && row_ids_[first + end] > row_ids_[first + end - 1] &&
          row_ids_[first + end] - begin < window_rows) ++end;
      const int span = row_ids_[first + end - 1] - begin + 1;
      if (span == end - done) {
        if (!compact_read_file_rows(fd_, offset_, columns_, begin - 1, span,
            buffer + std::size_t(done) * columns_)) return false;
      } else {
        window.resize(std::size_t(span) * columns_);
        if (!compact_read_file_rows(fd_, offset_, columns_, begin - 1, span,
            window.data())) return false;
        for (int dst = done; dst < end; ++dst) {
          const int src = row_ids_[first + dst] - begin;
          std::copy_n(window.data() + std::size_t(src) * columns_, columns_,
                      buffer + std::size_t(dst) * columns_);
        }
      }
      done = end;
    }
    return true;
  }

 private:
  const int columns_;
  const std::uint64_t offset_;
  const int* row_ids_;
  std::uint64_t page_bytes_ = 0;
  int fd_ = -1;
  void* data_ = MAP_FAILED;
  const float* first_ = nullptr;
  std::size_t length_ = 0;
};

float scan_scale(const FloatRows& source, int rows, int columns, int tile_rows,
                 std::vector<float>& buffer, const std::function<void()>& interrupt) {
  source.advise(MADV_SEQUENTIAL);
  float magnitude = 0;
  for (int first = 0; first < rows;) {
    interrupt();
    const int count = std::min(tile_rows, rows - first);
    const float* values;
    if (!buffer.empty()) {
      if (!source.read_rows(first, count, buffer.data())) {
        throw std::runtime_error("Cannot scan the compact CAGRA input");
      }
      values = buffer.data();
    } else values = source.row(first);
    for (std::size_t i = 0; i < std::size_t(count) * columns; ++i) {
      if (!std::isfinite(values[i])) throw std::runtime_error("Nonfinite compact CAGRA input");
      magnitude = std::max(magnitude, std::abs(values[i]));
    }
    first += count;
  }
  const float scale = magnitude == 0 ? 1 : 127.0f / magnitude;
  if (!std::isfinite(scale)) throw std::runtime_error("Compact CAGRA quantization scale overflow");
  source.advise(MADV_DONTNEED);
  return scale;
}

void upload(float* device, const float* source, int rows, int columns, int stride) {
  if (stride == columns) {
    check(cudaMemcpy(device, source, sizeof(float) * std::size_t(rows) * stride,
      cudaMemcpyHostToDevice), "Upload compact CAGRA float32 rows");
  } else {
    check(cudaMemset(device, 0, sizeof(float) * std::size_t(rows) * stride),
      "Zero compact CAGRA padding");
    check(cudaMemcpy2D(device, sizeof(float) * stride, source, sizeof(float) * columns,
      sizeof(float) * columns, rows, cudaMemcpyHostToDevice),
      "Upload and pad compact CAGRA float32 rows");
  }
}

__global__ void quantize_rows(const float* original, std::int8_t* packed,
    std::int64_t count, float scale) {
  for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::int64_t(gridDim.x) * blockDim.x) {
    const int value = __float2int_rn(original[i] * scale);
    packed[i] = static_cast<std::int8_t>(max(-127, min(127, value)));
  }
}

void quantize(const float* original, std::int8_t* packed,
    std::int64_t count, float scale) {
  const int blocks = static_cast<int>(std::min<std::int64_t>(65535, (count + 255) / 256));
  quantize_rows<<<blocks, 256>>>(original, packed, count, scale);
  check(cudaGetLastError(), "Quantize compact CAGRA rows");
  check(cudaDeviceSynchronize(), "Complete compact CAGRA quantization");
}

struct Shard {
  int first;
  cagra::index<float, Id> graph;
  Device<Id> replica_graph;
  Device<std::int8_t> values;
  cagra::index<std::int8_t, Id> index;

  Shard(int offset, cagra::index<float, Id>&& topology, Device<std::int8_t> packed,
      const raft::resources& resources, int stride)
      : first(offset), graph(std::move(topology)), values(std::move(packed)),
        index(resources, cuvs::distance::DistanceType::L2Expanded) {
    bind(resources, stride);
  }

  // Only the finished int8 vectors and final graph cross devices. The
  // NN-descent workspace is already gone. The owner stays alive until
  // every reader has synchronized and joined.
  Shard(const Shard& owner, int src, int dst, const raft::resources& resources,
        int stride)
      : first(owner.first),
        graph(resources, cuvs::distance::DistanceType::L2Expanded),
        index(resources, cuvs::distance::DistanceType::L2Expanded) {
    const auto view = owner.graph.graph();
    const std::size_t n = view.extent(0);
    if (!n || view.extent(1) != compact_cagra_degree ||
        n != std::size_t(owner.index.size()))
      throw std::runtime_error("Invalid compact CAGRA replica source");
    values = allocate<std::int8_t>(n * stride);
    replica_graph = allocate<Id>(n * compact_cagra_degree);
    const auto stream = raft::resource::get_cuda_stream(resources).value();
    check(cudaMemcpyPeerAsync(values.get(), dst, owner.values.get(), src,
      n * stride, stream), "Copy compact CAGRA vectors");
    check(cudaMemcpyPeerAsync(replica_graph.get(), dst, view.data_handle(),
      src, n * compact_cagra_degree * sizeof(Id), stream),
      "Copy compact CAGRA graph");
    check(cudaStreamSynchronize(stream), "Finish compact CAGRA replica");
    graph.update_graph(resources, raft::make_device_matrix_view<const Id>(
      replica_graph.get(), std::int64_t(n), std::int64_t(compact_cagra_degree)));
    if (graph.graph().data_handle() != replica_graph.get())
      throw std::runtime_error("cuVS duplicated the replica graph");
    bind(resources, stride);
  }

  void bind(const raft::resources& resources, int stride) {
    index.update_graph(resources, graph.graph());
    index.update_dataset(resources,
      raft::make_device_matrix_view<const std::int8_t>(values.get(),
        std::int64_t(graph.graph().extent(0)), std::int64_t(stride)));
    if (index.dataset().data_handle() != values.get() ||
        index.graph().data_handle() != graph.graph().data_handle()) {
      throw std::runtime_error("cuVS duplicated compact CAGRA data or topology");
    }
  }
};

struct CompactShardView {
  const std::int8_t* values;
  int first;
};
static_assert(sizeof(CompactShardView) == compact_shard_view_bytes, "Unexpected shard view size");

__global__ void residual_rows(const float* original, const std::int8_t* packed,
    std::uint16_t* bounds, int rows, int columns, int stride, double scale) {
  for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
       row += gridDim.x * blockDim.x) {
    const auto start = std::size_t(row) * stride;
    double error2 = 0;
    for (int col = 0; col < columns; ++col) {
      const double error = static_cast<double>(original[start + col]) * scale - packed[start + col];
      error2 += error * error;
    }
    const auto units = ceil((sqrt(error2) + compact_bound_padding) * compact_residual_units);
    bounds[row] = units < compact_unbounded_residual ?
      static_cast<std::uint16_t>(units) : compact_unbounded_residual;
  }
}

__global__ void shortlist_bounds(const float* queries, const Id* neighbors,
    const CompactShardView* shards, int n_shards, float* lower_squared,
    int slots, int shortlist, int columns, int stride, float scale) {
  for (int slot = blockIdx.x * blockDim.x + threadIdx.x; slot < slots;
       slot += gridDim.x * blockDim.x) {
    const Id id = neighbors[slot];
    if (id == missing_compact_id) {
      lower_squared[slot] = 0;
      continue;
    }
    int low = 0, high = n_shards;
    while (high - low > 1) {
      const int mid = (low + high) / 2;
      if (id < static_cast<Id>(shards[mid].first)) high = mid;
      else low = mid;
    }
    const auto& owner = shards[low];
    const auto* candidate = owner.values + std::size_t(id - owner.first) * stride;
    const auto* query = queries + std::size_t(slot / shortlist) * stride;
    float norm = 0;
    for (int col = 0; col < columns; ++col) {
      // Round the signed difference toward zero, then accumulate its
      // square downwards. Both steps preserve a lower bound.
      const float diff = __fmaf_ieee_rz(query[col], scale, -float(candidate[col]));
      norm = __fmaf_ieee_rd(diff, diff, norm);
    }
    lower_squared[slot] = norm;
  }
}

// Reuse the completed bound buffers. Never allocate a device copy of the graph.
__global__ void expand_owners(const Id* graph, Id rows,
                               const Id* owners, Id* out) {
  const auto row = owners[blockIdx.x];
  out += std::size_t(blockIdx.x) * compact_expand::links;
  for (unsigned i = threadIdx.x; i < compact_expand::links; i += blockDim.x)
    out[i] = compact_expand::link(graph, rows, row, i);
}

class CompactSearch {
 public:
  CompactSearch(const CompactCagraPlan& plan, int columns, int k, int threads,
                bool ordered_rerank, bool bounded_rerank,
                CompactCagraProfile profile, bool device_merge)
      : plan_(plan), columns_(columns), k_(k), threads_(threads),
        ordered_rerank_(ordered_rerank), bounded_rerank_(bounded_rerank),
        profile_(profile), device_merge_(device_merge),
        raw_(allocate<float>(plan.batch_rows * plan.stride)),
        queries_(allocate<std::int8_t>(plan.batch_rows * plan.stride)),
        ids_(allocate<Id>(plan.batch_rows * plan.candidates)),
        scores_(allocate<float>(plan.batch_rows * plan.candidates)),
        // The merged route only sends recovery queries from the host.
        host_ids_(device_merge ? plan.batch_rows * plan.shortlist /
          compact_expand::links : plan.batch_rows * plan.candidates),
        host_scores_(device_merge ? 0 : host_ids_.size()),
        best_(plan.batch_rows * plan.shortlist),
        out_ids_(plan.batch_rows * k), out_scores_(out_ids_.size()) {
    if (ordered_rerank_) {
      ordered_scores_.resize(best_.size());
      // Cached references never use the sorted file-read request array.
      // Reuse that budget for one extra query batch when it fits.
      if (!device_merge_) io_order_.reserve(best_.size());
      else {
        if (columns <= 2 * plan.shortlist)
          next_query_.resize(std::size_t(plan.batch_rows) * columns);
        device_missed_ = allocate<unsigned char>(plan.batch_rows);
        missed_.resize(plan.batch_rows);
      }
      query_stage_.resize(std::size_t(plan.batch_rows) * columns);
      if (!device_merge_) input_windows_.resize(std::size_t(threads) *
        (compact_read_window_bytes / sizeof(float)));
    }
    if (bounded_rerank_) {
      bound_ids_.resize(best_.size());
      lower_squared_.resize(best_.size());
      // The merged route always has a validated, resident reference cache.
      if (!device_merge_) read_slot_.resize(best_.size());
      device_bound_ids_ = allocate<Id>(best_.size());
      device_lower_squared_ = allocate<float>(best_.size());
    }
  }

  void bind_shards(const std::vector<std::unique_ptr<Shard>>& shards) {
    if (!bounded_rerank_) return;
    std::vector<CompactShardView> views;
    views.reserve(shards.size());
    for (const auto& shard : shards) views.push_back({shard->values.get(), shard->first});
    shard_views_ = allocate<CompactShardView>(views.size());
    check(cudaMemcpy(shard_views_.get(), views.data(), views.size() * sizeof(views[0]),
                     cudaMemcpyHostToDevice), "Send compact CAGRA shard views");
  }

  void bound_shortlist(int count, float scale) {
    const int slots = count * plan_.shortlist;
    for (int slot = 0; slot < slots; ++slot) bound_ids_[slot] = best_[slot].second;
    check(cudaMemcpy(device_bound_ids_.get(), bound_ids_.data(), slots * sizeof(Id),
                     cudaMemcpyHostToDevice), "Send compact CAGRA shortlist IDs");
    shortlist_bounds<<<(slots + 255) / 256, 256>>>(raw_.get(),
      device_bound_ids_.get(), shard_views_.get(), plan_.shards, device_lower_squared_.get(),
      slots, plan_.shortlist, columns_, plan_.stride, scale);
    check(cudaGetLastError(), "Bound compact CAGRA shortlist distances");
    check(cudaMemcpy(lower_squared_.data(), device_lower_squared_.get(), slots * sizeof(float),
                     cudaMemcpyDeviceToHost), "Receive compact CAGRA shortlist bounds");
  }

  void begin(const FloatRows& source, int first, int count, float scale,
             const float* cached_query) {
    const float* input;
    if (ordered_rerank_) {
      auto& stage = next_query_.empty() ? query_stage_ : next_query_;
      if (cached_query) {
        std::copy_n(cached_query, std::size_t(count) * columns_,
                    stage.data());
      } else if (!source.read_rows(first, count, stage.data())) {
        throw std::runtime_error("Cannot read compact CAGRA query rows");
      }
      input = stage.data();
    } else input = source.row(first);
    upload(raw_.get(), input, count, columns_, plan_.stride);
    quantize(raw_.get(), queries_.get(), count * plan_.stride, scale);
    if (!device_merge_)
      std::fill_n(best_.begin(), count * plan_.shortlist, missing);
  }

  void search(const raft::resources& resources, const Shard& shard, int first, int count,
              CompactCagraStats* owner) {
    const int candidates = plan_.candidates;
    const int shortlist = plan_.shortlist;
    cagra::search_params params;
    params.itopk_size = std::max(profile_.search_queue, shortlist);
    params.search_width = profile_.search_width;
    params.algo = cagra::search_algo::SINGLE_CTA;
    cagra::search(resources, params, shard.index,
      raft::make_device_matrix_view<const std::int8_t>(queries_.get(),
        std::int64_t(count), std::int64_t(plan_.stride)),
      raft::make_device_matrix_view(ids_.get(), std::int64_t(count), std::int64_t(candidates)),
      raft::make_device_matrix_view(scores_.get(), std::int64_t(count), std::int64_t(candidates)));
    if (device_merge_) {
      const auto stream = raft::resource::get_cuda_stream(resources).value();
      const auto merge = [&](auto block) {
        constexpr int width = decltype(block)::value;
        compact_merge::merge_rows<width><<<count, width, 0, stream>>>(
          ids_.get(), scores_.get(), candidates, shortlist, first,
          shard.first, int(shard.index.size()), shard.first == 0,
          device_bound_ids_.get(), device_lower_squared_.get(),
          device_missed_.get());
      };
      if (candidates + shortlist <= 128)
        merge(std::integral_constant<int, 128>{});
      else if (candidates + shortlist <= 256)
        merge(std::integral_constant<int, 256>{});
      else
        merge(std::integral_constant<int, 512>{});
      check(cudaGetLastError(), "Merge compact CAGRA shard");
      return;
    }
    raft::resource::sync_stream(resources);
    check(cudaMemcpy(host_ids_.data(), ids_.get(), sizeof(Id) * count * candidates,
      cudaMemcpyDeviceToHost), "Receive compact CAGRA candidate IDs");
    check(cudaMemcpy(host_scores_.data(), scores_.get(), sizeof(float) * count * candidates,
      cudaMemcpyDeviceToHost), "Receive compact CAGRA candidate scores");

    if (owner) {
      const int size = static_cast<int>(shard.index.size());
      const int end = std::min(first + count, shard.first + size);
      for (int row = std::max(first, shard.first); row < end; ++row) {
        const auto at = std::size_t(row - first) * candidates;
        ++owner->owners_checked;
        if (compact_expand::missed(row - shard.first, size, host_ids_.data() + at,
                                   host_scores_.data() + at, candidates))
          missing_owners_.push_back(row);
      }
    }

    #pragma omp parallel num_threads(threads_)
    {
      std::vector<Neighbor> incoming;
      incoming.reserve(candidates);
      #pragma omp for schedule(static)
      for (int row = 0; row < count; ++row) {
        incoming.clear();
        for (int j = 0; j < candidates; ++j) {
          const auto local = host_ids_[row * candidates + j];
          const float score = host_scores_[row * candidates + j];
          if (local < shard.index.size() && shard.first + local != Id(first + row) &&
              std::isfinite(score) && score >= 0) {
            incoming.emplace_back(score, shard.first + local);
          }
        }
        if (!std::is_sorted(incoming.begin(), incoming.end()))
          std::sort(incoming.begin(), incoming.end());
        compact_merge_shortlist(best_.data() + std::size_t(row) * shortlist,
          shortlist, incoming);
      }
    }
  }

  // Once the last shard is merged, the score array can hold bounds.
  // No query or candidate buffer is shared with the CPU reranker.
  void finish_search(const raft::resources& resources, int count, float scale) {
    if (!device_merge_) return;
    const auto stream = raft::resource::get_cuda_stream(resources).value();
    const int slots = count * plan_.shortlist;
    shortlist_bounds<<<(slots + 255) / 256, 256, 0, stream>>>(raw_.get(),
      device_bound_ids_.get(), shard_views_.get(), plan_.shards,
      device_lower_squared_.get(), slots, plan_.shortlist, columns_,
      plan_.stride, scale);
    check(cudaGetLastError(), "Bound merged compact CAGRA candidates");
  }

  bool receive(const raft::resources& resources, int first, int count,
               int references, CompactCagraStats& result) {
    if (!device_merge_) return false;
    raft::resource::sync_stream(resources);
    const int slots = count * plan_.shortlist;
    check(cudaMemcpy(bound_ids_.data(), device_bound_ids_.get(),
      slots * sizeof(Id), cudaMemcpyDeviceToHost), "Receive merged IDs");
    check(cudaMemcpy(lower_squared_.data(), device_lower_squared_.get(),
      slots * sizeof(float), cudaMemcpyDeviceToHost), "Receive bounds");
    const int owners = std::max(0, std::min(count, references - first));
    if (owners) {
      check(cudaMemcpy(missed_.data(), device_missed_.get(), owners,
        cudaMemcpyDeviceToHost), "Receive compact CAGRA owner flags");
      for (int i = 0; i < owners; ++i)
        if (missed_[i]) missing_owners_.push_back(first + i);
    }
    result.owners_checked += owners;
    result.merged_rows += count;
    result.shortlist_download_bytes += 8ULL * slots + owners;
    if (!next_query_.empty()) query_stage_.swap(next_query_);
    for (int i = 0; i < slots; ++i) best_[i].second = bound_ids_[i];
    return !next_query_.empty() &&
      compact_expand::can_stage(missing_owners_.size(), bound_ids_.size());
  }

  double stage_owners(int first, int count, int refs,
                      const std::vector<std::unique_ptr<Shard>>& shards) {
    if (missing_owners_.empty()) return 0;
    const auto start = Clock::now();
    compact_expand::owner_chunks(missing_owners_, first, count, refs, shards,
      bound_ids_.size(), true, [&](const Shard& shard, int n, std::size_t pos,
                                  int take, std::size_t offset) {
        gather(shard, n, pos, take, bound_ids_.data() + offset);
      });
    return elapsed(start);
  }

  CompactReadStats rerank(const FloatRows& source, int first, int count,
                          const CompactCagraSink& sink, float scale,
                          const std::vector<std::uint16_t>& residuals, std::uint64_t& skipped,
                          std::uint32_t reference_first,
                          const float* cached_reference,
                          const std::vector<std::unique_ptr<Shard>>& shards,
                          CompactCagraStats& stats, bool staged,
                          const compact_expand::ExactTies& ties, int primary) {
    int invalid = 0;
    const int shortlist = plan_.shortlist;
    CompactReadStats io{0, 0, true};
    if (ordered_rerank_) {
      const auto read = [&](int start, int length, float* buffer) {
        return source.read_rows(start, length, buffer);
      };
      if (bounded_rerank_) {
        if (!device_merge_) bound_shortlist(count, scale);
        io = compact_bounded_scores(read, query_stage_.data(), count, columns_, k_,
          shortlist, threads_, scale, best_, lower_squared_, residuals, read_slot_, io_order_,
          ordered_scores_, input_windows_, skipped, reference_first,
          source.read_layout(), cached_reference);
      } else {
        io = compact_ordered_scores(read, query_stage_.data(), count, columns_, shortlist,
          threads_, best_, io_order_, ordered_scores_, input_windows_, nullptr,
          source.read_layout());
      }
      if (!io.complete) throw std::runtime_error("Cannot read compact CAGRA rerank window");
    }
    #pragma omp parallel num_threads(threads_) reduction(+:invalid)
    {
      std::vector<std::pair<double, Id>> exact;
      exact.reserve(shortlist);
      #pragma omp for schedule(static)
      for (int row = 0; row < count; ++row) {
        exact.clear();
        const float* query = ordered_rerank_ ? nullptr : source.row(first + row);
        for (int j = 0; j < shortlist; ++j) {
          const int slot = row * shortlist + j;
          const auto id = best_[slot].second;
          if (id == missing.second) break;
          const double sum = ordered_rerank_ ? ordered_scores_[slot] :
            compact_squared_distance(query, source.row(static_cast<int>(id)), columns_);
          if (bounded_rerank_ && !std::isfinite(sum)) continue;
          exact.emplace_back(sum, id);
        }
        if (static_cast<int>(exact.size()) < k_) {
          ++invalid;
          continue;
        }
        std::partial_sort(exact.begin(), exact.begin() + k_, exact.end());
        if (std::adjacent_find(exact.begin(), exact.begin() + k_) != exact.begin() + k_) {
          std::sort(exact.begin(), exact.end());
          exact.erase(std::unique(exact.begin(), exact.end()), exact.end());
          if (static_cast<int>(exact.size()) < k_) {
            ++invalid;
            continue;
          }
        }
        for (int rank = 0; rank < k_; ++rank) {
          const double distance = std::sqrt(exact[rank].first);
          if (!std::isfinite(distance) || distance > std::numeric_limits<float>::max()) {
            ++invalid;
            break;
          }
          out_ids_[row * k_ + rank] = exact[rank].second + 1;
          out_scores_[row * k_ + rank] = static_cast<float>(distance);
        }
      }
    }
    if (invalid) throw std::runtime_error("Invalid float32 rerank output from compact CAGRA");
    if (!missing_owners_.empty()) {
      const auto start = Clock::now();
      const int refs = static_cast<int>(residuals.size());
      constexpr auto links = compact_expand::links;
      compact_expand::owner_chunks(missing_owners_, first, count, refs, shards,
        bound_ids_.size(), staged, [&](const Shard& shard, int n, std::size_t pos,
                                      int take, std::size_t offset) {
        auto* adjacent = bound_ids_.data() + offset;
        // Once queued, the next search owns both device buffers.
        if (!staged) gather(shard, n, pos, take, adjacent);
        std::exception_ptr failure;
        int changed = 0;
        const int workers = std::min(threads_, take);
        #pragma omp parallel num_threads(workers) if(workers > 1) \
          reduction(+:changed)
        {
          compact_expand::Pool pool;
          #pragma omp for schedule(static)
          for (int j = 0; j < take; ++j) {
            const int q = missing_owners_[pos + j];
            const auto at = std::size_t(q - first);
            try {
              changed += pool.merge(shard.first, n, refs, q,
                adjacent + std::size_t(j) * links,
                best_.data() + at * shortlist, shortlist, cached_reference,
                query_stage_.data() + at * columns_, columns_, k_,
                out_ids_.data() + at * k_, out_scores_.data() + at * k_);
            } catch (...) {
              #pragma omp critical(faissr_owner_error)
              { if (!failure) failure = std::current_exception(); }
            }
          }
        }
        if (failure) std::rethrow_exception(failure);
        stats.owners_changed += changed;
        stats.owners_expanded += take;
      });
      missing_owners_.clear();
      stats.expansion_seconds += elapsed(start);
    }
    // Equal vectors route to the same primary region. Include its rows from
    // every tile, but never repeat the lookup on another region's queries.
    if (first < primary) {
      const int limit = std::min(count, primary - first);
      std::uint64_t added = 0;
      #pragma omp parallel for num_threads(threads_) reduction(+:added)
      for (int i = 0; i < limit; ++i)
        added += ties.add(cached_reference, first + i,
          query_stage_.data() + std::size_t(i) * columns_, columns_, k_,
          out_ids_.data() + i * k_, out_scores_.data() + i * k_);
      stats.recovered_zero_links += added;
    }
    sink(first, count, out_ids_.data(), out_scores_.data());
    return io;
  }

 private:
  void gather(const Shard& shard, int n, std::size_t pos, int take, Id* out) {
    const auto graph = shard.graph.graph();
    if (!graph.data_handle() || graph.extent(0) != n ||
        graph.extent(1) != compact_expand::degree)
      throw std::runtime_error("Invalid CAGRA owner graph");
    for (int j = 0; j < take; ++j)
      host_ids_[j] = missing_owners_[pos + j] - shard.first;
    check(cudaMemcpy(ids_.get(), host_ids_.data(), take * sizeof(Id),
      cudaMemcpyHostToDevice), "Send CAGRA owner IDs");
    expand_owners<<<take, 128>>>(graph.data_handle(), n, ids_.get(),
                                 device_bound_ids_.get());
    check(cudaGetLastError(), "Gather CAGRA owner links");
    check(cudaMemcpy(out, device_bound_ids_.get(),
      std::size_t(take) * compact_expand::links * sizeof(Id), cudaMemcpyDeviceToHost),
      "Receive CAGRA owner links");
  }

  CompactCagraPlan plan_;
  int columns_, k_, threads_;
  bool ordered_rerank_, bounded_rerank_;
  CompactCagraProfile profile_;
  bool device_merge_;
  std::vector<float> next_query_;
  std::vector<unsigned char> missed_;
  Device<unsigned char> device_missed_;
  Device<float> raw_;
  Device<std::int8_t> queries_;
  Device<Id> ids_;
  Device<float> scores_;
  std::vector<Id> host_ids_;
  std::vector<float> host_scores_;
  std::vector<Neighbor> best_;
  std::vector<Id> out_ids_;
  std::vector<float> out_scores_;
  std::vector<std::uint64_t> io_order_;
  std::vector<double> ordered_scores_;
  std::vector<float> query_stage_, input_windows_;
  std::vector<Id> bound_ids_;
  std::vector<int> missing_owners_;
  std::vector<float> lower_squared_;
  std::vector<std::uint8_t> read_slot_;
  Device<Id> device_bound_ids_;
  Device<float> device_lower_squared_;
  Device<CompactShardView> shard_views_;
};
} // namespace

float compact_cagra_file_scale(const std::string& path, std::uint64_t offset,
    int rows, int columns, const std::function<void()>& interrupt) {
  if (rows < 1 || columns < 1 || columns > 4096 || !interrupt) {
    throw std::runtime_error("Invalid source for compact CAGRA quantization");
  }
  const FloatRows source(path, offset, rows, columns, false);
  const int tile = compact_input_tile_rows(rows, columns);
  std::vector<float> buffer(std::size_t(tile) * columns);
  return scan_scale(source, rows, columns, tile, buffer, interrupt);
}

CompactCagraStats compact_cagra_file_self(const std::string& path, std::uint64_t offset,
    int rows, int columns, int k, int batch_rows, int shard_rows_cap, int threads,
    double host_limit, double device_limit, int first_query, const CompactCagraSink& sink,
    const std::function<void()>& interrupt, int locked_shards,
    const std::function<void(const CompactCagraPlan&)>& plan_ready, bool ordered_rerank,
    CompactCagraLayout layout, bool bounded_rerank, CompactReferenceWave wave,
    CompactCagraProfile profile,
    const std::vector<CompactQueryWindow>& query_windows) {
  if (threads < 1 || first_query < 0 || first_query >= rows || !sink || !interrupt) {
    throw std::runtime_error("Invalid compact CAGRA workers, start row or callbacks");
  }
  validate_compact_query_windows(query_windows, first_query, rows);
  const bool single_reference = wave.rows != 0;
  if (single_reference && (!ordered_rerank ||
      (layout.progressive && !layout.saved_budget_bytes) ||
      locked_shards || wave.first < 0 || wave.rows < 1 || wave.rows > rows - wave.first ||
      !std::isfinite(wave.scale) || wave.scale <= 0)) {
    throw std::runtime_error("Invalid compact CAGRA reference wave");
  }
  const int reference_rows = single_reference ? wave.rows : rows;
  const auto plan = compact_cagra_plan(reference_rows, columns, k, batch_rows,
    shard_rows_cap, host_limit, device_limit, free_device(), locked_shards,
    ordered_rerank, threads, layout, bounded_rerank, profile);
  if (single_reference && !layout.progressive && plan.shards != 1) {
    throw std::runtime_error("The requested compact reference wave exceeds device capacity");
  }
  CompactCagraStats stats{plan, 0, 0, 0, 0, 0, 0, 0, 0};
  if (wave.devices && (wave.devices->empty() ||
      wave.devices->size() > std::size_t(threads)))
    throw std::runtime_error("Invalid CAGRA replica team");
  const int copies = wave.devices ? int(wave.devices->size()) : 1;
  std::vector<float> reference_cache;
  const auto cache_items = std::size_t(reference_rows) * columns;
  const auto cache_bytes = cache_items * sizeof(float);
  const bool cache = bounded_rerank && wave.cache_reference &&
      compact_cache_fits(plan, cache_bytes, host_limit, wave.reserved_view,
                         k, threads, copies);
  if (cache)
    stats.reused_reference_rows = compact_cache_upload_rows(plan, cache_bytes,
      host_limit, stats.plan.planned_peak_host_build_bytes);
  const int prefix = reference_rows - stats.reused_reference_rows;
  if (plan_ready) plan_ready(stats.plan);
  const auto scan = Clock::now();
  const int physical = wave.source_row_ids ? wave.physical_rows : rows;
  FloatRows source(path, offset, physical, columns, !ordered_rerank,
    wave.source_row_ids);
  const int tile_rows = ordered_rerank ?
    compact_input_tile_rows(reference_rows, columns) : 65536;
  float scale = wave.scale;
  if (!single_reference) {
    std::vector<float> input_tile(
      ordered_rerank ? std::size_t(tile_rows) * columns : 0);
    scale = scan_scale(source, rows, columns, tile_rows, input_tile, interrupt);
    stats.scan_seconds = elapsed(scan);
  }

  raft::resources resources;
  std::vector<std::uint16_t> residuals;
  std::vector<std::unique_ptr<Shard>> shards;
  shards.reserve(plan.shards);
  const int reference_first = single_reference ? wave.first : 0;
  int shard_start = reference_first;
  for (const int count : plan.shard_sizes) {
    interrupt();
    if (count * plan.build_bytes_per_row + 128 * compact_mib > free_device()) {
      throw std::runtime_error("A compact CAGRA shard exceeds current device headroom");
    }
    const auto build = Clock::now();
    const std::int64_t elements = std::int64_t(count) * plan.stride;
    auto original = allocate<float>(elements);
    if (ordered_rerank) {
      const int first_row = shard_start - reference_first;
      if (first_row == prefix) reference_cache.resize(cache_items);
      const bool reuse = !reference_cache.empty();
      std::vector<float> input_tile(reuse ? 0 : std::size_t(tile_rows) * columns);
      for (int done = 0; done < count;) {
        interrupt();
        const int part = std::min(tile_rows, count - done);
        float* input = reuse ?
          reference_cache.data() + std::size_t(first_row + done) * columns :
          input_tile.data();
        if (!source.read_rows(shard_start + done, part, input)) {
          throw std::runtime_error("Cannot stage compact CAGRA reference rows");
        }
        upload(original.get() + std::size_t(done) * plan.stride,
          input, part, columns, plan.stride);
        done += part;
      }
    } else upload(original.get(), source.row(shard_start), count, columns, plan.stride);
    cagra::index_params config;
    config.graph_degree = compact_cagra_degree;
    config.intermediate_graph_degree = 2 * compact_cagra_degree;
    config.attach_dataset_on_build = false;
    cagra::graph_build_params::nn_descent_params nn_descent(2 * compact_cagra_degree);
    nn_descent.max_iterations = profile.nn_descent_iterations;
    config.graph_build_params = nn_descent;
    auto topology = cagra::build(resources, config,
      raft::make_device_matrix_view<const float>(original.get(),
        std::int64_t(count), std::int64_t(plan.stride)));
    raft::resource::sync_stream(resources);
    stats.build_seconds += elapsed(build);
    const auto pack = Clock::now();
    auto packed = allocate<std::int8_t>(elements);
    quantize(original.get(), packed.get(), elements, scale);
    if (bounded_rerank) {
      if (residuals.empty()) residuals.resize(reference_rows);
      const auto residual_tile =
        allocate<std::uint16_t>(std::min(reference_rows, compact_residual_tile_rows));
      for (int first = 0; first < count;) {
        const int part = std::min(count - first, compact_residual_tile_rows);
        const auto offset = std::size_t(first) * plan.stride;
        residual_rows<<<(part + 255) / 256, 256>>>(original.get() + offset,
          packed.get() + offset, residual_tile.get(), part, columns, plan.stride, scale);
        check(cudaGetLastError(), "Bound compact CAGRA float32 residuals");
        check(cudaMemcpy(residuals.data() + (shard_start - reference_first) + first,
          residual_tile.get(),
          part * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "Receive compact residual bounds");
        first += part;
      }
    }
    original.reset();
    shards.push_back(std::make_unique<Shard>(shard_start, std::move(topology),
      std::move(packed), resources, plan.stride));
    shard_start += count;
    stats.pack_seconds += elapsed(pack);
  }
  if (cache) {
    stats.plan.host_input_and_batch_bytes =
      compact_cached_buffers(plan, k, threads, copies);
    const auto started = Clock::now();
    if (reference_cache.empty()) reference_cache.resize(cache_items);
    for (int done = 0; done < prefix;) {
      interrupt();
      const int count = std::min(tile_rows, prefix - done);
      if (!source.read_rows(reference_first + done, count,
          reference_cache.data() + std::size_t(done) * columns)) {
        throw std::runtime_error("Cannot load compact CAGRA reference cache");
      }
      done += count;
    }
    stats.cached_reference_bytes = cache_bytes;
    stats.cache_stage_seconds = elapsed(started);
  }
  // This requires a complete, originally ordered reference view and a
  // bounded resident cache. Other searches keep their existing behavior.
  if (copies > 1 && (!wave.reserved_view || reference_cache.empty() ||
      query_windows.empty()))
    throw std::runtime_error("Invalid CAGRA replica team or cache");
  const bool expand = wave.source_row_ids && wave.first == 0 &&
    single_reference && bounded_rerank && !reference_cache.empty() &&
    k <= 64 && columns <= 4096 && plan.shortlist <= 256 &&
    std::size_t(plan.batch_rows) * plan.shortlist >= compact_expand::links &&
    compact_cache_fits(plan, cache_bytes + compact_expand::workspace_bytes(
      plan.batch_rows, plan.shortlist, 1 + (threads - 1) / copies),
      host_limit, wave.reserved_view, k, threads, copies);
  compact_expand::ExactTies ties;
  int primary = 0;
  if (expand) {
    const auto bytes = ties.bytes(reference_rows);
    const double required = compact_expand::cache_charge(plan, reference_rows,
      columns, k, threads, copies) + bytes;
    // Do not evict a reference tile or grow the number of search passes.
    if (compact_cache_fits(plan, required, host_limit, wave.reserved_view,
                           k, threads, copies)) {
      primary = wave.primary_rows ? wave.primary_rows : reference_rows;
      if (primary < reference_rows || primary > rows)
        throw std::runtime_error("Invalid spatial CAGRA primary extent");
      const auto start = Clock::now();
      ties.build(reference_cache.data(), reference_rows, columns, threads,
                 interrupt);
      stats.tie_index_bytes = bytes;
      stats.cache_stage_seconds += elapsed(start);
    }
  }
  source.advise(ordered_rerank ? MADV_DONTNEED : MADV_RANDOM);
  if (ordered_rerank && !wave.source_row_ids) source.avoid_readahead();
  stats.query_rows_by_device.resize(copies);
  std::atomic<bool> cancelled{false};
  const auto run = [&](int rank, int team, const raft::resources& handle,
                       const auto& indexes, CompactCagraStats& result) {
    CompactSearch worker(plan, columns, k, team, ordered_rerank,
                         bounded_rerank, profile, expand);
    worker.bind_shards(indexes);
    const auto search_window = [&](int begin, int end) {
      if (copies > 1) {
        const int parts = std::min(copies, end - begin);
        if (rank >= parts) return;
        const auto range = cagra_query_range(end - begin, plan.batch_rows,
                                             parts, rank);
        begin += range.first;
        end = begin + range.rows;
      }
      const auto submit = [&](int first, int count) {
        const int local = first - reference_first;
        const float* cached = !reference_cache.empty() && local >= 0 &&
          local <= reference_rows - count ?
          reference_cache.data() + std::size_t(local) * columns : nullptr;
        worker.begin(source, first, count, scale, cached);
        for (const auto& shard : indexes)
          worker.search(handle, *shard, first, count, expand ? &result : nullptr);
        worker.finish_search(handle, count, scale);
      };
      bool queued = false;
      for (int first = begin; first < end;) {
        interrupt();
        if (cancelled.load()) return;
        const int count = std::min(plan.batch_rows, end - first);
        const auto search = Clock::now();
        if (!queued) submit(first, count);
        const int next = first + count;
        queued = worker.receive(handle, first, count, reference_rows, result)
          && next < end;
        double recovery = 0;
        if (queued) {
          recovery = worker.stage_owners(first, count, reference_rows, indexes);
          submit(next, std::min(plan.batch_rows, end - next));
          ++result.overlapped_batches;
        }
        // Charge the earlier gather to recovery and reranking as before.
        result.search_seconds += elapsed(search) - recovery;
        result.expansion_seconds += recovery;
        const auto rerank = Clock::now();
        const auto io = worker.rerank(source, first, count, sink, scale, residuals,
          result.rerank_skipped_candidates, reference_first,
          reference_cache.empty() ? nullptr : reference_cache.data(), indexes,
          result, queued, ties, primary);
        result.rerank_read_calls += io.calls;
        result.rerank_requested_bytes += io.bytes;
        result.rerank_seconds += elapsed(rerank) + recovery;
        stats.query_rows_by_device[rank] += count;
        first += count;
      }
    };
    if (query_windows.empty()) {
      search_window(first_query, rows);
    } else {
      for (const auto& window : query_windows)
        search_window(window.first, window.first + window.rows);
    }
  };
  if (copies == 1) {
    run(0, threads, resources, shards, stats);
    return stats;
  }
  const auto& devices = *wave.devices;
  int owner = -1;
  check(cudaGetDevice(&owner), "Identify CAGRA builder");
  if (owner != devices.front())
    throw std::runtime_error("Unexpected CAGRA builder");
  build_cagra_shards(copies, threads, [&](int rank, int team) {
    CompactCagraStats part{};
    try {
      const int device = devices.at(rank);
      check(cudaSetDevice(device), "Bind compact CAGRA search device");
      raft::resources handle;
      if (rank == 0) {
        run(rank, team, handle, shards, part);
      } else {
        const auto start = Clock::now();
        std::vector<std::unique_ptr<Shard>> local;
        local.reserve(shards.size());
        for (const auto& shard : shards) {
          interrupt();
          if (cancelled.load()) return part;
          local.push_back(std::make_unique<Shard>(*shard, owner, device,
                                                  handle, plan.stride));
        }
        part.replication_seconds = elapsed(start);
        run(rank, team, handle, local, part);
      }
      check(cudaDeviceSynchronize(), "Finish CAGRA query partition");
    } catch (...) {
      cancelled.store(true);
      throw;
    }
    return part;
  }, [&](int, auto& task, bool) {
    const auto part = task.get();
    stats.replication_seconds += part.replication_seconds;
    stats.search_seconds += part.search_seconds;
    stats.rerank_seconds += part.rerank_seconds;
    stats.rerank_read_calls += part.rerank_read_calls;
    stats.rerank_requested_bytes += part.rerank_requested_bytes;
    stats.rerank_skipped_candidates += part.rerank_skipped_candidates;
    stats.merged_rows += part.merged_rows;
    stats.overlapped_batches += part.overlapped_batches;
    stats.shortlist_download_bytes += part.shortlist_download_bytes;
    stats.recovered_zero_links += part.recovered_zero_links;
    stats.owners_checked += part.owners_checked;
    stats.owners_expanded += part.owners_expanded;
    stats.owners_changed += part.owners_changed;
    stats.expansion_seconds += part.expansion_seconds;
  });
  return stats;
}

} // namespace faissr

#include "nn_cagra_owner_cuda.hpp"
#include "nn_cagra_union.hpp"
#include <math_constants.h>
#if defined(FAISSR_CAGRA_OWNER_2606)
#include "nn_cagra_owner_check.cuh"
#include "nn_cagra_merged.cuh"
namespace faissr {
void build_owner_graph(const float* data, int rows, int features,
                       std::vector<std::uint32_t>& raw,
                       std::vector<std::uint32_t>& pruned,
                       OwnerBuildTiming& timing, int rounds) {
  namespace nd = cuvs::neighbors::nn_descent;
  constexpr auto metric = cuvs::distance::DistanceType::L2Expanded;
  if (!data || rows <= 96 || features < 1 || features > 128)
    throw std::invalid_argument("Unsupported CAGRA owner shape");
  const auto started = Clock::now();
  raw.resize(std::size_t(rows) * 64);
  raft::resources res;
  nd::index_params params(64, metric);
  if (params.intermediate_graph_degree != 96)
    throw std::runtime_error("Unexpected NN-descent construction degree");
  if (rounds != 20 && rounds != 8)
    throw std::invalid_argument("Invalid CAGRA owner iteration limit");
  params.return_distances = false;
  auto input = raft::make_device_matrix_view<const float, int64_t>(
    data, rows, features);
  auto graph = raft::make_host_matrix_view<uint32_t, int64_t>(
    raw.data(), rows, 64);
  auto construct = [&](int limit) {
    params.max_iterations = limit;
    auto index = nd::build(res, params, input, graph);
    raft::resource::sync_stream(res);
    if (index.size() != unsigned(rows) || index.graph_degree() != 64 ||
        index.metric() != metric || index.graph().data_handle() != raw.data() ||
        index.distances()) throw std::runtime_error("Invalid NN-descent graph");
  };
  construct(rounds);
  timing.descent = elapsed(started);
  if (rounds == 8) {
    // Only the automatic short-build route can reach this branch. Reuse
    // the same host graph, device data and worker team on a single retry.
    auto probe = [&]() {
      const auto start = Clock::now();
      double value = owner_check::score(data, raw.data(), rows, features);
      timing.probe += elapsed(start);
      return value;
    };
    timing.initial = timing.final = probe();
    if (timing.initial < 0.90) {
      const auto retry = Clock::now();
      construct(20);
      timing.retry = elapsed(retry);
      timing.descent += timing.retry;
      timing.final = probe();
    }
  }
  const auto preparing = Clock::now();
  for (auto id : raw) if (id >= unsigned(rows))
    throw std::runtime_error("Invalid NN-descent owner ID");
  // optimize accepts a mutable graph view, so protect the original neighbor IDs.
  auto copy = raw;
  pruned.resize(std::size_t(rows) * 32);
  auto source = raft::make_host_matrix_view<uint32_t, int64_t>(
    copy.data(), rows, 64);
  auto out = raft::make_host_matrix_view<uint32_t, int64_t>(
    pruned.data(), rows, 32);
  timing.prepare = elapsed(preparing);
  // The helper takes host matrices and may submit GPU work. Include its
  // stream wait in pruning, separate from host validation and allocation.
  const auto pruning = Clock::now();
  cuvs::neighbors::cagra::helpers::optimize(res, source, out);
  raft::resource::sync_stream(res);
  timing.prune = elapsed(pruning);
  for (auto id : pruned) if (id >= unsigned(rows))
    throw std::runtime_error("Invalid pruned CAGRA owner ID");
}

namespace {
__global__ void rank_own_rows(const float* x, const uint32_t* graph, int first,
    int count, int p, int64_t* result, float* distance) {
  constexpr unsigned mask = 0xffffffffu;
  const int row = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
  if (row >= count) return;
  __shared__ float distances[8][64];
  __shared__ uint32_t ids[8][64];
  auto d = distances[threadIdx.y];
  auto j = ids[threadIdx.y];
  const auto q = x + std::size_t(first + row) * p;
  float v[4]{};
  #pragma unroll
  for (int t = 0; t < 4; ++t)
    if (lane + 32*t < p) v[t] = q[lane + 32*t];
  for (int k = 0; k < 64; ++k) {
    const auto id = graph[row*64 + k];
    const auto ref = x + std::size_t(id) * p;
    float sum = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) if (lane + 32*t < p) {
      const float diff = ref[lane + 32*t] - v[t];
      sum += diff * diff;
    }
    for (int w = 16; w; w >>= 1) sum += __shfl_down_sync(mask, sum, w);
    if (!lane) { d[k] = sum; j[k] = id; }
  }
  __syncwarp();
  for (int m = 2; m <= 64; m <<= 1) for (int w = m/2; w; w >>= 1) {
    const int a = (lane / w) * (2*w) + lane%w, b = a + w;
    const float da = d[a], db = d[b];
    const auto ja = j[a], jb = j[b];
    const bool greater = da > db || (da == db && ja > jb);
    if (greater != bool(a&m)) {
      d[a] = db; d[b] = da; j[a] = jb; j[b] = ja;
    }
    __syncwarp();
  }
  // A repeated candidate must not consume one of the 31 output slots.
  int valid = 0;
  for (int pass = 0; pass < 2; ++pass) {
    const int index = 32*pass + lane;
    const bool keep = !index || j[index] != j[index-1];
    const auto bits = __ballot_sync(mask, keep);
    const int at = valid + __popc(bits & ((1u << lane)-1));
    if (keep && at < 31) {
      result[row*31+at] = j[index];
      distance[row*31+at] = d[index];
    }
    valid += __popc(bits);
  }
  if (lane >= valid && lane < 31) {
    result[row*31+lane] = -1;
    distance[row*31+lane] = 0;
  }
}
}

namespace {
// The cuVS walk and NN-descent share the same reference. Recompute every
// candidate distance with the same reduction, including duplicates. Never
// compare a cuVS L2Expanded result to a recomputed local distance.
__global__ void fuse_own_rows(const float* x, const uint32_t* graph,
    int first, int count, int n, int p, int64_t* result, float* distance) {
  namespace u = owner_union;
  constexpr unsigned mask = 0xffffffffu;
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int lane = threadIdx.x;
  if (row >= count) return;
  __shared__ float distances[8][u::width];
  __shared__ uint32_t keys[8][u::width];
  auto* d = distances[threadIdx.y];
  auto* ids = keys[threadIdx.y];
  auto* local = result + std::size_t(row) * u::walk;
  auto* out = distance + std::size_t(row) * u::walk;
  const auto* raw = graph + std::size_t(row) * u::raw;
  const auto* query = x + std::size_t(first + row) * p;
  float v[4]{};
  #pragma unroll
  for (int t = 0; t < 4; ++t)
    if (lane + 32*t < p) v[t] = query[lane + 32*t];
  bool invalid = false;
  for (int i = 0; i < u::raw + u::walk; ++i) {
    const auto id = u::read_id(raw, local, i, n);
    invalid |= id == u::pad;
    const auto* ref = x + std::size_t(id == u::pad ? 0 : id) * p;
    float sum = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) if (lane + 32*t < p) {
      const float diff = ref[lane + 32*t] - v[t];
      sum += diff * diff;
    }
    for (int w = 16; w; w >>= 1) sum += __shfl_down_sync(mask, sum, w);
    if (!lane) {
      invalid |= !isfinite(sum);
      d[i] = sum;
      ids[i] = id;
    }
  }
  // A rejected row is visible to the existing host count check.
  if (__any_sync(mask, invalid)) {
    if (lane < u::walk) { local[lane] = -1; out[lane] = 0; }
    return;
  }
  for (int i = u::raw + u::walk + lane; i < u::width; i += 32) {
    d[i] = CUDART_INF_F;
    ids[i] = u::pad;
  }
  __syncwarp();
  for (int stage = 2; stage <= u::width; stage <<= 1) {
    for (int stride = stage / 2; stride; stride >>= 1) {
      u::compare(d, ids, stage, stride, lane);
      u::compare(d, ids, stage, stride, lane + 32);
      __syncwarp();
    }
  }
  int valid = 0;
  for (int pass = 0; pass < u::width / 32; ++pass) {
    const int at = 32*pass + lane;
    const bool keep = u::unique(ids, at);
    const auto bits = __ballot_sync(mask, keep);
    const int target = valid + __popc(bits & ((1u << lane) - 1));
    if (keep && target < u::walk) {
      local[target] = ids[at];
      out[target] = d[at];
    }
    valid += __popc(bits);
    if (valid >= u::walk) break;
  }
  if (lane >= valid && lane < u::walk) { local[lane] = -1; out[lane] = 0; }
}
}

cudaError_t rank_owner_graph(const float* x, const uint32_t* graph, int first,
    int count, int n, int p, int64_t* ids, float* d, bool fuse) {
  if (!x || !graph || !ids || !d || first < 0 || count < 1 || count > 4096 ||
      p < 1 || p > 128 || first > n - count) return cudaErrorInvalidValue;
  if (fuse)
    fuse_own_rows<<<(count+7)/8, dim3(32,8)>>>(x, graph, first, count, n, p,
                                               ids, d);
  else
    rank_own_rows<<<(count+7)/8, dim3(32,8)>>>(x, graph, first, count, p, ids, d);
  return cudaGetLastError();
}
} // namespace faissr
#endif
