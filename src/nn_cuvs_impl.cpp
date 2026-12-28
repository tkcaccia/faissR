#include <Rcpp.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "faissr_size_utils.hpp"
#include "nn_cagra_build.hpp"
#include "nn_cagra_capacity.hpp"
#include "nn_cagra_distribution.hpp"
#include "nn_cagra_union.hpp"
#include "nn_cagra_merge.hpp"
#include "nn_cagra_search_worker.hpp"

#include <cuda_runtime.h>
#ifdef FAISSR_HAS_CUVS_COMPACT
#include "nn_cagra_owner_cuda.hpp"
#ifdef FAISSR_CAGRA_OWNER_2606
#include "nn_cagra_owner.hpp"
#include "nn_cagra_merged.hpp"
#include "nn_cagra_pilot.hpp"
#include "nn_cagra_mirror_queue.hpp"
#include "nn_cagra_mirror_pack.hpp"
#endif
#endif
#include <cuvs/core/c_api.h>
#if defined(__has_include)
#  if __has_include(<cuvs/cluster/kmeans.h>)
#    include <cuvs/cluster/kmeans.h>
#    define FAISSR_HAS_CUVS_KMEANS 1
#  endif
#endif
#include <cuvs/distance/distance.h>
#include <cuvs/neighbors/brute_force.h>
#include <cuvs/neighbors/cagra.h>
#include <cuvs/neighbors/nn_descent.h>
#if defined(__has_include)
#  if __has_include(<cuvs/neighbors/ivf_flat.h>)
#    include <cuvs/neighbors/ivf_flat.h>
#    define FAISSR_HAS_CUVS_IVF_FLAT 1
#  endif
#  if __has_include(<cuvs/neighbors/ivf_pq.h>)
#    include <cuvs/neighbors/ivf_pq.h>
#    define FAISSR_HAS_CUVS_IVF_PQ 1
#  endif
#  if __has_include(<cuvs/neighbors/hnsw.h>)
#    include <cuvs/neighbors/hnsw.h>
#    define FAISSR_HAS_CUVS_HNSW 1
#  endif
#endif
#include <dlpack/dlpack.h>

using Rcpp::IntegerMatrix;
using Rcpp::List;
using Rcpp::NumericMatrix;

namespace {

void cuvs_check(const cuvsError_t status, const char* context) {
  if (status == CUVS_SUCCESS) return;
  const char* detail = cuvsGetLastErrorText();
  std::string message(context);
  message += " failed";
  if (detail != nullptr && detail[0] != '\0') {
    message += ": ";
    message += detail;
  } else {
    message += ".";
  }
  std::string lower = message;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  if (std::string(context) == "cuvsNNDescentBuild" &&
      lower.find("invalid") != std::string::npos &&
      (lower.find("cudaerrorinvalidvalue") != std::string::npos ||
       lower.find("invalid argument") != std::string::npos)) {
    message +=
      "\n\nfaissR note: this matches a known RAPIDS cuVS NN-descent "
      "launch failure seen on high-dimensional FP32 L2 inputs. The cuVS "
      "L2-norm kernel can require more than CUDA's default dynamic shared "
      "memory per block and must opt in with "
      "cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize). "
      "Update cuVS to a patched release or rebuild cuVS with that fix. "
      "faissR does not silently fall back to CPU or another algorithm for "
      "an explicit CUDA/cuVS NN-descent request.";
  }
  throw std::runtime_error(message);
}

void cuda_check(const cudaError_t status, const char* context) {
  if (status == cudaSuccess) return;
  throw std::runtime_error(std::string(context) + " failed: " +
    cudaGetErrorString(status));
}

void cuda_sync(const char* context) {
  cuda_check(cudaDeviceSynchronize(), context);
}

int gcd_int(int a, int b) {
  a = std::abs(a);
  b = std::abs(b);
  while (b != 0) {
    const int r = a % b;
    a = b;
    b = r;
  }
  return a == 0 ? 1 : a;
}

struct CuvsIvfPqAlignment {
  int pq_dim;
  int pq_bits;
  bool adjusted;
  const char* rule;
};

bool cuvs_ivfpq_byte_aligned(int pq_dim, int pq_bits, int p) {
  const int effective_dim = pq_dim > 0 ? pq_dim : p;
  return effective_dim > 0 && ((pq_bits * effective_dim) % 8 == 0);
}

CuvsIvfPqAlignment repair_cuvs_ivfpq_alignment(int p,
                                               int pq_dim,
                                               int pq_bits) {
  if (p < 1) p = 1;
  const int original_dim = pq_dim;
  const int original_bits = pq_bits;
  pq_dim = std::max(0, pq_dim);
  pq_bits = std::max(4, std::min(8, pq_bits));
  if (pq_dim > p) pq_dim = p;

  if (cuvs_ivfpq_byte_aligned(pq_dim, pq_bits, p)) {
    return {pq_dim, pq_bits, original_dim != pq_dim || original_bits != pq_bits,
            "byte_aligned"};
  }

  const int step = 8 / gcd_int(pq_bits, 8);
  int effective_dim = pq_dim > 0 ? pq_dim : p;
  effective_dim = std::min(std::max(1, effective_dim), p);
  effective_dim -= effective_dim % step;

  if (effective_dim >= 1) {
    pq_dim = effective_dim;
  } else {
    pq_bits = 8;
    pq_dim = std::min(std::max(1, pq_dim > 0 ? pq_dim : p), p);
  }

  return {pq_dim, pq_bits, true,
          original_bits != pq_bits ? "pq_bits_promoted_for_byte_alignment" :
                                     "pq_dim_reduced_for_byte_alignment"};
}

void validate_inputs(const NumericMatrix& data,
                     const NumericMatrix& points,
                     const int k,
                     const bool exclude_self) {
  if (data.nrow() < 1 || points.nrow() < 1) {
    Rcpp::stop("data and points must have at least one row");
  }
  if (data.ncol() != points.ncol()) {
    Rcpp::stop("data and points must have the same number of columns");
  }
  if (data.ncol() < 1) {
    Rcpp::stop("data and points must have at least one column");
  }
  if (k < 1 || k > data.nrow()) {
    Rcpp::stop("k must be in [1, nrow(data)]");
  }
  if (exclude_self && data.nrow() != points.nrow()) {
    Rcpp::stop("self-neighbor exclusion requires points to be data");
  }
  if (data.nrow() > std::numeric_limits<int>::max() ||
      points.nrow() > std::numeric_limits<int>::max() ||
      data.ncol() > std::numeric_limits<int>::max()) {
    Rcpp::stop("cuVS backend currently supports dimensions that fit in int");
  }
}

void copy_row_major_float(const NumericMatrix& src, std::vector<float>& dest) {
  const int nrow = src.nrow();
  const int ncol = src.ncol();
  const bool finite = faissr::copy_column_major_to_row_major_float(
    src.begin(), dest, nrow, ncol
  );
  if (!finite) {
    Rcpp::stop("cuVS backend requires finite numeric input");
  }
}

struct MatrixViewF32 {
  const float* data = nullptr;
  int nrow = 0;
  int ncol = 0;
  bool row_major = true;
  bool owns_data = false;
  bool compatibility_conversion = false;
  std::string layout = "unknown";
  std::vector<float> buffer;
};

std::size_t nndescent_l2_norm_shared_bytes(const int n_features,
                                           const std::size_t element_size) {
  if (n_features <= 0) return 0;
  const std::size_t rounded =
    ((static_cast<std::size_t>(n_features) + 31u) / 32u) * 32u;
  return rounded * element_size;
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
    Rcpp::stop("%s dimensions exceed cuVS int limits", name);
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

bool finite_float32_payload(const float* ptr, const R_xlen_t length) {
  bool finite = true;
  for (R_xlen_t i = 0; i < length; ++i) {
    if (!std::isfinite(ptr[i])) finite = false;
  }
  return finite;
}

MatrixViewF32 make_float32_matrix_view(SEXP x, const char* name) {
  Rcpp::IntegerVector dims = matrix_dims_from_object(x, name);
  MatrixViewF32 view;
  view.nrow = dims[0];
  view.ncol = dims[1];
  const R_xlen_t expected_length =
    faissr::matrix_element_count(view.nrow, view.ncol);

  bool finite = true;
  if (TYPEOF(x) == REALSXP) {
    view.owns_data = true;
    view.compatibility_conversion = true;
    view.row_major = true;
    view.layout = "r_double_column_major_to_row_major_float32";
    if (Rf_xlength(x) != expected_length) {
      Rcpp::stop("%s payload length does not match its dimensions", name);
    }
    finite = faissr::copy_column_major_to_row_major_float(
      REAL(x), view.buffer, view.nrow, view.ncol
    );
  } else if (Rf_isS4(x)) {
    SEXP slot = R_do_slot(x, Rf_install("Data"));
    const float* col_major = float32_slot_ptr(slot, expected_length, name);
    if (col_major != nullptr) {
      finite = finite_float32_payload(col_major, expected_length);
      const bool row_major_payload =
        Rf_asLogical(Rf_getAttrib(x, Rf_install("faissR_row_major_float32"))) == TRUE;
      if (row_major_payload) {
        view.data = col_major;
        view.owns_data = false;
        view.row_major = true;
        view.layout = "float32_payload_direct_row_major";
      } else if (view.nrow == 1 || view.ncol == 1) {
        view.data = col_major;
        view.owns_data = false;
        view.row_major = true;
        view.layout = "float32_payload_direct_row_compatible";
      } else {
        view.owns_data = true;
        view.row_major = true;
        view.layout = "float32_column_major_payload_to_row_major";
        faissr::copy_column_major_to_row_major_float(
          col_major, view.buffer, view.nrow, view.ncol, false
        );
      }
    } else if (TYPEOF(slot) == REALSXP) {
      view.owns_data = true;
      view.compatibility_conversion = true;
      view.row_major = true;
      view.layout = "s4_double_column_major_to_row_major_float32";
      const double* col_major_double = REAL(slot);
      if (Rf_xlength(slot) != expected_length) {
        Rcpp::stop("%s payload length does not match its dimensions", name);
      }
      finite = faissr::copy_column_major_to_row_major_float(
        col_major_double, view.buffer, view.nrow, view.ncol
      );
    } else {
      Rcpp::stop(
        "%s must be a float::fl()/float32 object with an integer or raw @Data payload",
        name
      );
    }
  } else {
    Rcpp::stop(
      "%s must be an ordinary R double matrix or a float::fl()/float32 object",
      name
    );
  }
  if (!finite) {
    Rcpp::stop("cuVS float32 input requires finite values");
  }
  if (view.data == nullptr) {
    view.data = view.buffer.data();
  }
  return view;
}

bool same_float32_object(SEXP data, SEXP points) {
  return data == points;
}

void refresh_float32_matrix_view_pointer(MatrixViewF32& view) {
  if (view.owns_data && !view.buffer.empty()) {
    view.data = view.buffer.data();
  }
}

bool wants_float_distance_storage(const std::string& distance_storage) {
  if (distance_storage == "float" || distance_storage == "float32") return true;
  if (distance_storage == "double") return false;
  Rcpp::stop("`distance_storage` must be \"double\" or \"float\"");
  return false;
}

SEXP make_float32_distance_matrix(IntegerMatrix& float_dists) {
  Rcpp::S4 float_matrix("float32");
  float_matrix.slot("Data") = float_dists;
  return float_matrix;
}

void set_distance_value(double* dists_ptr,
                        int* float_dists_ptr,
                        const std::size_t output_offset,
                        const float raw,
                        const bool already_sqrt,
                        const bool float_distances) {
  const double value = already_sqrt ? static_cast<double>(raw) :
    std::sqrt(std::max(static_cast<double>(raw), 0.0));
  if (float_distances) {
    const float value_f = static_cast<float>(value);
    std::memcpy(float_dists_ptr + output_offset, &value_f, sizeof(float));
  } else {
    dists_ptr[output_offset] = value;
  }
}

void tag_float_distance_output(List& out, const bool float_distances) {
  if (float_distances) {
    out["distance_type"] = "float32";
    out.attr("distance_type") = "float32";
  }
}

void annotate_float32_input(List& out,
                            const MatrixViewF32& xb,
                            const MatrixViewF32& xq,
                            const bool same_storage) {
  out["input_type"] = "float32";
  out["input_layout"] = same_storage ?
    xb.layout :
    ("data=" + xb.layout + ";points=" + xq.layout);
  out["input_owns_data"] = same_storage ?
    xb.owns_data :
    (xb.owns_data || xq.owns_data);
  out["float32_compatibility_conversion"] = same_storage ?
    xb.compatibility_conversion :
    (xb.compatibility_conversion || xq.compatibility_conversion);
}

double float32_bytes(const int rows, const int cols) {
  return static_cast<double>(rows) * static_cast<double>(cols) *
    static_cast<double>(sizeof(float));
}

void annotate_cuvs_gpu_residency(List& out,
                                 const std::string& index_residency,
                                 const bool same_storage,
                                 const int n_data,
                                 const int n_points,
                                 const int n_features,
                                 const int search_k,
                                 const bool query_on_device,
                                 const bool result_on_device,
                                 const int data_h2d_copies = 1,
                                 const bool gpu_index_resident = true) {
  const int query_h2d_copies = query_on_device && !same_storage ? 1 : 0;
  const double data_bytes = data_h2d_copies > 0 ?
    float32_bytes(n_data, n_features) : 0.0;
  const double query_bytes = query_h2d_copies > 0 ?
    float32_bytes(n_points, n_features) : 0.0;
  const double result_bytes = result_on_device ?
    static_cast<double>(n_points) * static_cast<double>(search_k) *
      static_cast<double>(sizeof(int64_t) + sizeof(float)) :
    0.0;
  out["accelerator"] = "cuda";
  out["gpu_provider"] = "cuvs";
  out["device_residency"] = "cuda";
  out["index_residency"] = index_residency;
  out["gpu_index_resident"] = gpu_index_resident;
  out["gpu_index_persistent"] = false;
  out["host_to_device_transfer_strategy"] = "explicit_cuvs_device_buffers";
  out["host_to_device_copies_known"] = true;
  out["host_to_device_data_copies"] = data_h2d_copies;
  out["host_to_device_query_copies"] = query_h2d_copies;
  out["host_to_device_copies"] = data_h2d_copies + query_h2d_copies;
  out["host_to_device_data_bytes"] = data_bytes;
  out["host_to_device_query_bytes"] = query_bytes;
  out["host_to_device_bytes"] = data_bytes + query_bytes;
  out["query_reuses_device_data"] = query_on_device && same_storage;
  out["query_residency"] = query_on_device ?
    (same_storage ? "dataset_device_buffer" : "query_device_buffer") :
    (same_storage ? "input_host_buffer" : "query_host_buffer");
  out["result_residency"] = result_on_device ?
    "device_result_buffer_then_R" : "host_result_tensor";
  out["device_to_host_result_copies_known"] = true;
  out["device_to_host_result_copies"] = result_on_device ? 2 : 0;
  out["device_to_host_result_bytes"] = result_bytes;
  out["cpu_fallback"] = false;
  out["cpu_side_result_repair"] = false;
}

bool same_matrix_storage(const NumericMatrix& data,
                         const NumericMatrix& points) {
  return data.nrow() == points.nrow() &&
    data.ncol() == points.ncol() &&
    data.begin() == points.begin();
}

int env_int(const char* name, const int default_value, const int min_value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return default_value;
  char* end = nullptr;
  long value = std::strtol(raw, &end, 10);
  if (end == raw || value < min_value || value > std::numeric_limits<int>::max()) {
    return default_value;
  }
  return static_cast<int>(value);
}

int cagra_nn_descent_iterations() {
  return env_int("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER", 20, 1);
}

struct CuvsIvfBatchSize {
  int requested = 0;
  int actual = 1;
  bool adjusted = false;
  std::string policy = "batched_cuvs_ivf";
};

CuvsIvfBatchSize cuvs_ivf_batch_size(const int n_points) {
  constexpr int default_batch = 32768;
  CuvsIvfBatchSize info;
  info.requested = env_int("FAISSR_CUVS_IVF_BATCH_SIZE", default_batch, 1);
  if (n_points <= 1) {
    info.actual = 1;
    info.adjusted = info.requested != 1;
    info.policy = "single_query";
    return info;
  }
  info.actual = std::min(n_points, info.requested);
  if (info.actual < 2) {
    info.actual = std::min(n_points, 2);
  }
  info.adjusted = info.actual != info.requested;
  info.policy = "batched_cuvs_ivf_no_row_by_row";
  return info;
}

void annotate_cuvs_ivf_batch_metadata(List& out,
                                      const CuvsIvfBatchSize& batch_info,
                                      const int n_points) {
  out["search_batch_size"] = batch_info.actual;
  out["requested_search_batch_size"] = batch_info.requested;
  out["search_batch_env"] = "FAISSR_CUVS_IVF_BATCH_SIZE";
  out["search_batch_default"] = 32768;
  out["search_batch_adjusted"] = batch_info.adjusted;
  out["search_batch_policy"] = batch_info.policy;
  out["query_call_count"] = static_cast<int>(
    (n_points + batch_info.actual - 1) / batch_info.actual
  );
  out["batch_query"] = n_points > 1;
}

bool env_flag(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return false;
  return std::string(raw) != "0" && std::string(raw) != "false";
}

void cuvs_debug(const char* message) {
  if (env_flag("FAISSR_CUVS_DEBUG")) {
    Rcpp::Rcerr << "[faissR cuVS] " << message << "\n";
  }
}

DLManagedTensor make_tensor(void* data,
                            int64_t* shape,
                            const int ndim,
                            const DLDeviceType device_type,
                            const uint8_t code,
                            const uint8_t bits) {
  DLManagedTensor tensor{};
  tensor.dl_tensor.data = data;
  tensor.dl_tensor.device.device_type = device_type;
  tensor.dl_tensor.device.device_id = 0;
  tensor.dl_tensor.ndim = ndim;
  tensor.dl_tensor.dtype.code = code;
  tensor.dl_tensor.dtype.bits = bits;
  tensor.dl_tensor.dtype.lanes = 1;
  tensor.dl_tensor.shape = shape;
  tensor.dl_tensor.strides = nullptr;
  tensor.dl_tensor.byte_offset = 0;
  tensor.manager_ctx = nullptr;
  tensor.deleter = nullptr;
  return tensor;
}

class CuvsResources {
 public:
  CuvsResources() {
    cuvs_check(cuvsResourcesCreate(&res_), "cuvsResourcesCreate");
  }

  ~CuvsResources() {
    if (res_ != 0) {
      cuvsResourcesDestroy(res_);
    }
  }

  cuvsResources_t get() const { return res_; }

  CuvsResources(const CuvsResources&) = delete;
  CuvsResources& operator=(const CuvsResources&) = delete;

 private:
  cuvsResources_t res_ = 0;
};

class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  DeviceBuffer(cuvsResources_t res, const std::size_t bytes) {
    reset(res, bytes);
  }

  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cuvsRMMFree(res_, ptr_, bytes_);
    }
  }

  void reset(cuvsResources_t res, const std::size_t bytes) {
    if (ptr_ != nullptr) {
      cuvsRMMFree(res_, ptr_, bytes_);
      ptr_ = nullptr;
    }
    res_ = res;
    bytes_ = bytes;
    if (bytes_ > 0) {
      cuvs_check(cuvsRMMAlloc(res_, &ptr_, bytes_), "cuvsRMMAlloc");
    }
  }

  void* get() const { return ptr_; }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

 private:
  cuvsResources_t res_ = 0;
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

class BruteForceIndex {
 public:
  BruteForceIndex() {
    cuvs_check(cuvsBruteForceIndexCreate(&index_), "cuvsBruteForceIndexCreate");
  }
  ~BruteForceIndex() {
    if (index_ != nullptr) {
      cuvsBruteForceIndexDestroy(index_);
    }
  }
  cuvsBruteForceIndex_t get() const { return index_; }
  BruteForceIndex(const BruteForceIndex&) = delete;
  BruteForceIndex& operator=(const BruteForceIndex&) = delete;

 private:
  cuvsBruteForceIndex_t index_ = nullptr;
};

class CagraIndexParams {
 public:
  CagraIndexParams() {
    cuvs_check(cuvsCagraIndexParamsCreate(&params_), "cuvsCagraIndexParamsCreate");
  }
  ~CagraIndexParams() {
    if (params_ != nullptr) {
      cuvsCagraIndexParamsDestroy(params_);
    }
  }
  cuvsCagraIndexParams_t get() const { return params_; }
  CagraIndexParams(const CagraIndexParams&) = delete;
  CagraIndexParams& operator=(const CagraIndexParams&) = delete;

 private:
  cuvsCagraIndexParams_t params_ = nullptr;
};

class CagraSearchParams {
 public:
  CagraSearchParams() {
    cuvs_check(cuvsCagraSearchParamsCreate(&params_), "cuvsCagraSearchParamsCreate");
  }
  ~CagraSearchParams() {
    if (params_ != nullptr) {
      cuvsCagraSearchParamsDestroy(params_);
    }
  }
  cuvsCagraSearchParams_t get() const { return params_; }
  CagraSearchParams(const CagraSearchParams&) = delete;
  CagraSearchParams& operator=(const CagraSearchParams&) = delete;

 private:
  cuvsCagraSearchParams_t params_ = nullptr;
};

class CagraIndex {
 public:
  CagraIndex() {
    cuvs_check(cuvsCagraIndexCreate(&index_), "cuvsCagraIndexCreate");
  }
  ~CagraIndex() {
    reset();
  }
  void reset() {
    if (index_ != nullptr) {
      cuvsCagraIndexDestroy(index_);
      index_ = nullptr;
    }
  }
  cuvsCagraIndex_t get() const { return index_; }
  CagraIndex(const CagraIndex&) = delete;
  CagraIndex& operator=(const CagraIndex&) = delete;

 private:
  cuvsCagraIndex_t index_ = nullptr;
};

class NNDescentParams {
 public:
  NNDescentParams() {
    cuvs_check(
      cuvsNNDescentIndexParamsCreate(&params_),
      "cuvsNNDescentIndexParamsCreate"
    );
  }
  ~NNDescentParams() {
    if (params_ != nullptr) {
      cuvsNNDescentIndexParamsDestroy(params_);
    }
  }
  cuvsNNDescentIndexParams_t get() const { return params_; }
  NNDescentParams(const NNDescentParams&) = delete;
  NNDescentParams& operator=(const NNDescentParams&) = delete;

 private:
  cuvsNNDescentIndexParams_t params_ = nullptr;
};

class NNDescentIndex {
 public:
  NNDescentIndex() {
    cuvs_check(cuvsNNDescentIndexCreate(&index_), "cuvsNNDescentIndexCreate");
  }
  ~NNDescentIndex() {
    if (index_ != nullptr) {
      cuvsNNDescentIndexDestroy(index_);
    }
  }
  cuvsNNDescentIndex_t get() const { return index_; }
  NNDescentIndex(const NNDescentIndex&) = delete;
  NNDescentIndex& operator=(const NNDescentIndex&) = delete;

 private:
  cuvsNNDescentIndex_t index_ = nullptr;
};

#ifdef FAISSR_HAS_CUVS_KMEANS
class KMeansParams {
 public:
  KMeansParams() {
    cuvs_check(cuvsKMeansParamsCreate(&params_), "cuvsKMeansParamsCreate");
  }
  ~KMeansParams() {
    if (params_ != nullptr) {
      cuvsKMeansParamsDestroy(params_);
    }
  }
  cuvsKMeansParams_t get() const { return params_; }
  KMeansParams(const KMeansParams&) = delete;
  KMeansParams& operator=(const KMeansParams&) = delete;

 private:
  cuvsKMeansParams_t params_ = nullptr;
};
#endif

#ifdef FAISSR_HAS_CUVS_IVF_FLAT
class IvfFlatIndexParams {
 public:
  IvfFlatIndexParams() {
    cuvs_check(cuvsIvfFlatIndexParamsCreate(&params_), "cuvsIvfFlatIndexParamsCreate");
  }
  ~IvfFlatIndexParams() {
    if (params_ != nullptr) {
      cuvsIvfFlatIndexParamsDestroy(params_);
    }
  }
  cuvsIvfFlatIndexParams_t get() const { return params_; }
  IvfFlatIndexParams(const IvfFlatIndexParams&) = delete;
  IvfFlatIndexParams& operator=(const IvfFlatIndexParams&) = delete;

 private:
  cuvsIvfFlatIndexParams_t params_ = nullptr;
};

class IvfFlatSearchParams {
 public:
  IvfFlatSearchParams() {
    cuvs_check(cuvsIvfFlatSearchParamsCreate(&params_), "cuvsIvfFlatSearchParamsCreate");
  }
  ~IvfFlatSearchParams() {
    if (params_ != nullptr) {
      cuvsIvfFlatSearchParamsDestroy(params_);
    }
  }
  cuvsIvfFlatSearchParams_t get() const { return params_; }
  IvfFlatSearchParams(const IvfFlatSearchParams&) = delete;
  IvfFlatSearchParams& operator=(const IvfFlatSearchParams&) = delete;

 private:
  cuvsIvfFlatSearchParams_t params_ = nullptr;
};

class IvfFlatIndex {
 public:
  IvfFlatIndex() {
    cuvs_check(cuvsIvfFlatIndexCreate(&index_), "cuvsIvfFlatIndexCreate");
  }
  ~IvfFlatIndex() {
    if (index_ != nullptr) {
      cuvsIvfFlatIndexDestroy(index_);
    }
  }
  cuvsIvfFlatIndex_t get() const { return index_; }
  IvfFlatIndex(const IvfFlatIndex&) = delete;
  IvfFlatIndex& operator=(const IvfFlatIndex&) = delete;

 private:
  cuvsIvfFlatIndex_t index_ = nullptr;
};
#endif

#ifdef FAISSR_HAS_CUVS_IVF_PQ
class IvfPqIndexParams {
 public:
  IvfPqIndexParams() {
    cuvs_check(cuvsIvfPqIndexParamsCreate(&params_), "cuvsIvfPqIndexParamsCreate");
  }
  ~IvfPqIndexParams() {
    if (params_ != nullptr) {
      cuvsIvfPqIndexParamsDestroy(params_);
    }
  }
  cuvsIvfPqIndexParams_t get() const { return params_; }
  IvfPqIndexParams(const IvfPqIndexParams&) = delete;
  IvfPqIndexParams& operator=(const IvfPqIndexParams&) = delete;

 private:
  cuvsIvfPqIndexParams_t params_ = nullptr;
};

class IvfPqSearchParams {
 public:
  IvfPqSearchParams() {
    cuvs_check(cuvsIvfPqSearchParamsCreate(&params_), "cuvsIvfPqSearchParamsCreate");
  }
  ~IvfPqSearchParams() {
    if (params_ != nullptr) {
      cuvsIvfPqSearchParamsDestroy(params_);
    }
  }
  cuvsIvfPqSearchParams_t get() const { return params_; }
  IvfPqSearchParams(const IvfPqSearchParams&) = delete;
  IvfPqSearchParams& operator=(const IvfPqSearchParams&) = delete;

 private:
  cuvsIvfPqSearchParams_t params_ = nullptr;
};

class IvfPqIndex {
 public:
  IvfPqIndex() {
    cuvs_check(cuvsIvfPqIndexCreate(&index_), "cuvsIvfPqIndexCreate");
  }
  ~IvfPqIndex() {
    if (index_ != nullptr) {
      cuvsIvfPqIndexDestroy(index_);
    }
  }
  cuvsIvfPqIndex_t get() const { return index_; }
  IvfPqIndex(const IvfPqIndex&) = delete;
  IvfPqIndex& operator=(const IvfPqIndex&) = delete;

 private:
  cuvsIvfPqIndex_t index_ = nullptr;
};

struct CuvsIvfPqIndexHandle {
  std::unique_ptr<CuvsResources> res;
  std::unique_ptr<DeviceBuffer> dataset;
  std::unique_ptr<DeviceBuffer> query;
  std::unique_ptr<IvfPqIndex> index;
  int n = 0;
  int p = 0;
  int n_lists = 0;
  int n_probes = 0;
  int requested_n_lists = 0;
  int requested_n_probes = 0;
  int pq_dim = 0;
  int pq_bits = 0;
  int requested_pq_dim = 0;
  int requested_pq_bits = 0;
  bool pq_parameters_adjusted = false;
  bool pq_alignment_adjusted = false;
  std::string pq_alignment_rule = "none";
  std::string input_layout = "unknown";
  bool input_owns_data = false;
  bool compatibility_conversion = false;
  std::string query_cache_key;
  std::string query_input_layout = "unknown";
  bool query_input_owns_data = false;
  bool query_compatibility_conversion = false;
  int query_n = 0;
  int query_p = 0;
  std::size_t query_bytes = 0;
  int query_upload_count = 0;
  int query_cache_hit_count = 0;
};
#endif

#ifdef FAISSR_HAS_CUVS_HNSW
class HnswIndexParams {
 public:
  HnswIndexParams() {
    cuvs_check(cuvsHnswIndexParamsCreate(&params_), "cuvsHnswIndexParamsCreate");
  }
  ~HnswIndexParams() {
    if (params_ != nullptr) {
      cuvsHnswIndexParamsDestroy(params_);
    }
  }
  cuvsHnswIndexParams_t get() const { return params_; }
  HnswIndexParams(const HnswIndexParams&) = delete;
  HnswIndexParams& operator=(const HnswIndexParams&) = delete;

 private:
  cuvsHnswIndexParams_t params_ = nullptr;
};

class HnswSearchParams {
 public:
  HnswSearchParams() {
    cuvs_check(cuvsHnswSearchParamsCreate(&params_), "cuvsHnswSearchParamsCreate");
  }
  ~HnswSearchParams() {
    if (params_ != nullptr) {
      cuvsHnswSearchParamsDestroy(params_);
    }
  }
  cuvsHnswSearchParams_t get() const { return params_; }
  HnswSearchParams(const HnswSearchParams&) = delete;
  HnswSearchParams& operator=(const HnswSearchParams&) = delete;

 private:
  cuvsHnswSearchParams_t params_ = nullptr;
};

class HnswIndex {
 public:
  HnswIndex() {
    cuvs_check(cuvsHnswIndexCreate(&index_), "cuvsHnswIndexCreate");
  }
  ~HnswIndex() {
    if (index_ != nullptr) {
      cuvsHnswIndexDestroy(index_);
    }
  }
  cuvsHnswIndex_t get() const { return index_; }
  HnswIndex(const HnswIndex&) = delete;
  HnswIndex& operator=(const HnswIndex&) = delete;

 private:
  cuvsHnswIndex_t index_ = nullptr;
};
#endif

cuvsFilter no_filter() {
  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = static_cast<uintptr_t>(0);
  return filter;
}

List format_uint32_result(const std::vector<uint32_t>& labels,
                          const std::vector<float>& distances,
                          const int n_points,
                          const int search_k,
                          const int out_k,
                          const bool self_query,
                          const bool exclude_self,
                          const std::string& index_type,
                          const bool exact,
                          const bool already_sqrt = false,
                          const bool float_distances = false) {
  IntegerMatrix indices(n_points, out_k);
  NumericMatrix dists;
  IntegerMatrix float_dists;
  if (float_distances) {
    float_dists = IntegerMatrix(n_points, out_k);
  } else {
    dists = NumericMatrix(n_points, out_k);
  }
  int* indices_ptr = indices.begin();
  double* dists_ptr = float_distances ? nullptr : dists.begin();
  int* float_dists_ptr = float_distances ? float_dists.begin() : nullptr;
  const bool skip_self = exclude_self && self_query;

  for (int i = 0; i < n_points; ++i) {
    const std::size_t row_offset = static_cast<std::size_t>(i) * search_k;
    int written = 0;
    for (int j = 0; j < search_k && written < out_k; ++j) {
      const std::size_t result_offset = row_offset + j;
      const uint32_t label = labels[result_offset];
      if (skip_self && label == static_cast<uint32_t>(i)) {
        continue;
      }
      const std::size_t output_offset = static_cast<std::size_t>(written) * n_points + i;
      indices_ptr[output_offset] = static_cast<int>(label) + 1;
      const float raw = distances[result_offset];
      set_distance_value(
        dists_ptr,
        float_dists_ptr,
        output_offset,
        raw,
        already_sqrt,
        float_distances
      );
      ++written;
    }
    if (written < out_k) {
      Rcpp::stop("cuVS returned fewer neighbors than requested");
    }
  }

  SEXP distance_sexp = float_distances ?
    make_float32_distance_matrix(float_dists) :
    static_cast<SEXP>(dists);
  List out = List::create(
    Rcpp::Named("indices") = indices,
    Rcpp::Named("distances") = distance_sexp,
    Rcpp::Named("index_type") = index_type,
    Rcpp::Named("exact") = exact
  );
  tag_float_distance_output(out, float_distances);
  return out;
}

List format_int64_result(const std::vector<int64_t>& labels,
                         const std::vector<float>& distances,
                         const int n_points,
                         const int search_k,
                         const int out_k,
                         const bool self_query,
                         const bool exclude_self,
                         const std::string& index_type,
                         const bool exact,
                         const bool already_sqrt = false,
                         const bool float_distances = false) {
  IntegerMatrix indices(n_points, out_k);
  NumericMatrix dists;
  IntegerMatrix float_dists;
  if (float_distances) {
    float_dists = IntegerMatrix(n_points, out_k);
  } else {
    dists = NumericMatrix(n_points, out_k);
  }
  int* indices_ptr = indices.begin();
  double* dists_ptr = float_distances ? nullptr : dists.begin();
  int* float_dists_ptr = float_distances ? float_dists.begin() : nullptr;
  const bool skip_self = exclude_self && self_query;

  for (int i = 0; i < n_points; ++i) {
    const std::size_t row_offset = static_cast<std::size_t>(i) * search_k;
    int written = 0;
    for (int j = 0; j < search_k && written < out_k; ++j) {
      const std::size_t result_offset = row_offset + j;
      const int64_t label = labels[result_offset];
      if (label < 0) continue;
      if (skip_self && label == static_cast<int64_t>(i)) {
        continue;
      }
      if (label > std::numeric_limits<int>::max()) {
        Rcpp::stop("cuVS returned a neighbor index that does not fit in R integer");
      }
      const std::size_t output_offset = static_cast<std::size_t>(written) * n_points + i;
      indices_ptr[output_offset] = static_cast<int>(label) + 1;
      const float raw = distances[result_offset];
      set_distance_value(
        dists_ptr,
        float_dists_ptr,
        output_offset,
        raw,
        already_sqrt,
        float_distances
      );
      ++written;
    }
    if (written < out_k) {
      Rcpp::stop("cuVS returned fewer neighbors than requested");
    }
  }

  SEXP distance_sexp = float_distances ?
    make_float32_distance_matrix(float_dists) :
    static_cast<SEXP>(dists);
  List out = List::create(
    Rcpp::Named("indices") = indices,
    Rcpp::Named("distances") = distance_sexp,
    Rcpp::Named("index_type") = index_type,
    Rcpp::Named("exact") = exact
  );
  tag_float_distance_output(out, float_distances);
  return out;
}

List format_uint64_result(const std::vector<uint64_t>& labels,
                          const std::vector<float>& distances,
                          const int n_points,
                          const int search_k,
                          const int out_k,
                          const bool self_query,
                          const bool exclude_self,
                          const std::string& index_type,
                          const bool exact,
                          const bool already_sqrt = false,
                          const bool float_distances = false) {
  IntegerMatrix indices(n_points, out_k);
  NumericMatrix dists;
  IntegerMatrix float_dists;
  if (float_distances) {
    float_dists = IntegerMatrix(n_points, out_k);
  } else {
    dists = NumericMatrix(n_points, out_k);
  }
  int* indices_ptr = indices.begin();
  double* dists_ptr = float_distances ? nullptr : dists.begin();
  int* float_dists_ptr = float_distances ? float_dists.begin() : nullptr;
  const bool skip_self = exclude_self && self_query;

  for (int i = 0; i < n_points; ++i) {
    const std::size_t row_offset = static_cast<std::size_t>(i) * search_k;
    int written = 0;
    for (int j = 0; j < search_k && written < out_k; ++j) {
      const std::size_t result_offset = row_offset + j;
      const uint64_t label = labels[result_offset];
      if (skip_self && label == static_cast<uint64_t>(i)) {
        continue;
      }
      if (label > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        Rcpp::stop("cuVS returned a neighbor index that does not fit in R integer");
      }
      const std::size_t output_offset = static_cast<std::size_t>(written) * n_points + i;
      indices_ptr[output_offset] = static_cast<int>(label) + 1;
      const float raw = distances[result_offset];
      set_distance_value(
        dists_ptr,
        float_dists_ptr,
        output_offset,
        raw,
        already_sqrt,
        float_distances
      );
      ++written;
    }
    if (written < out_k) {
      Rcpp::stop("cuVS returned fewer neighbors than requested");
    }
  }

  SEXP distance_sexp = float_distances ?
    make_float32_distance_matrix(float_dists) :
    static_cast<SEXP>(dists);
  List out = List::create(
    Rcpp::Named("indices") = indices,
    Rcpp::Named("distances") = distance_sexp,
    Rcpp::Named("index_type") = index_type,
    Rcpp::Named("exact") = exact
  );
  tag_float_distance_output(out, float_distances);
  return out;
}

std::string json_escape(const std::string& text) {
  std::ostringstream out;
  for (char ch : text) {
    switch (ch) {
      case '\\': out << "\\\\"; break;
      case '"': out << "\\\""; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default: out << ch; break;
    }
  }
  return out.str();
}

} // namespace

namespace {

struct FileCagraIndex {
  CuvsResources resources;
  DeviceBuffer dataset;
  // cuvsCagraIndexFromArgs borrows device arrays until index destruction.
  DeviceBuffer replica_graph;
#ifdef FAISSR_CAGRA_OWNER_2606
  std::vector<uint32_t> owner_ids, owner_pruned;
  faissr::OwnerBuildTiming owner_timing;
  DeviceBuffer owner_tile;
#endif
  CagraIndex index;
  CagraSearchParams search;
  DeviceBuffer labels;
  DeviceBuffer distances;
  std::unique_ptr<DeviceBuffer> external_queries;
  std::vector<float> external_staging;
  double memory_limit = 0.0;
  double device_bytes_estimate = 0.0;
  int n;
  int p;
  int k;
  int capacity;
  int device;

  FileCagraIndex(int rows, int features, int neighbors, int batch, int gpu)
    : dataset(resources.get(),
        static_cast<std::size_t>(rows) * features * sizeof(float)),
      labels(resources.get(),
        static_cast<std::size_t>(batch) * (neighbors + 1) * sizeof(int64_t)),
      distances(resources.get(),
        static_cast<std::size_t>(batch) * (neighbors + 1) * sizeof(float)),
      n(rows), p(features), k(neighbors), capacity(batch), device(gpu) {}
};

SEXP file_cagra_tag() {
  return Rf_install("faissR_file_cagra_index_v1");
}

FileCagraIndex* file_cagra_pointer(SEXP pointer) {
  if (TYPEOF(pointer) != EXTPTRSXP || R_ExternalPtrTag(pointer) != file_cagra_tag()
      || !R_ExternalPtrAddr(pointer)) {
    Rcpp::stop("Invalid file-backed CUDA CAGRA index");
  }
  return static_cast<FileCagraIndex*>(R_ExternalPtrAddr(pointer));
}

struct FileCagraDeleter {
  void operator()(FileCagraIndex* index) const noexcept {
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(index->device);
    delete index;
    if (previous >= 0) cudaSetDevice(previous);
  }
};

using FileCagraOwner = std::unique_ptr<FileCagraIndex, FileCagraDeleter>;

struct FileCagraBuild {
  FileCagraOwner index;
  faissr::CagraCapacity capacity;
  double available;
  double upload_seconds;
  double build_seconds;
};

#ifdef FAISSR_CAGRA_OWNER_2606
void install_owner_graph(FileCagraIndex& index, int rounds);
#endif

FileCagraBuild build_file_cagra(int n, int p, int k, int batch,
    faissr::CagraLimits limit, int width, int queue, int nn_descent_niter,
    int graph_degree, int intermediate_degree,
    const std::function<void(int, int, float*)>& read, bool check_interrupt,
    bool external = false, bool reuse = false, bool mirror = false,
    FileCagraOwner prepared = {}) {
  using Clock = std::chrono::steady_clock;
  if (graph_degree < 1 || graph_degree > intermediate_degree ||
      n <= intermediate_degree || p < 1 || k < 1 || k >= n ||
      batch < 1 || batch > faissr::cagra_max_batch_rows ||
      width < 1 || queue <= k) {
    throw std::runtime_error("Invalid file-backed CAGRA index or search dimensions");
  }
  auto capacity = faissr::cagra_capacity(n, p, k, batch,
    graph_degree, intermediate_degree);
#ifdef FAISSR_CAGRA_OWNER_2606
  if (reuse) capacity.device_bytes += faissr::owner_extra_device(n, batch);
#else
  if (reuse || mirror) throw std::logic_error("Unsupported cuVS owner graph");
#endif
  const double device_bytes = capacity.device_bytes +
    (external ? 4.0 * batch * p : 0);
  if (!std::isfinite(limit.device) || limit.device < device_bytes ||
      !std::isfinite(limit.host) || limit.host < capacity.host_batch_bytes) {
    throw std::runtime_error("File-backed CUDA CAGRA index estimate exceeds memory_limit");
  }
  int device = -1;
  cuda_check(cudaGetDevice(&device), "cudaGetDevice");
  std::size_t available = 0, total = 0;
  cuda_check(cudaMemGetInfo(&available, &total), "cudaMemGetInfo");
  const bool staged = bool(prepared);
  if (staged && (!reuse || !mirror || prepared->device != device ||
      prepared->n != n || prepared->p != p || prepared->k != k ||
      prepared->capacity != batch))
    throw std::logic_error("Invalid CAGRA initial upload");
  // Only credit the data array already owned by this exact device.
  if (device_bytes > available + (staged ? 4. * n * p : 0.)) {
    throw std::runtime_error("File-backed CUDA CAGRA index estimate exceeds free device memory");
  }

  FileCagraOwner handle = std::move(prepared);
  if (!staged) handle.reset(new FileCagraIndex(n, p, k, batch, device));
  handle->memory_limit = limit.device;
  handle->device_bytes_estimate = capacity.device_bytes;
  const auto load_start = Clock::now();
  if (!staged) {
    std::vector<float> staging(static_cast<std::size_t>(batch) * p);
    auto* device_data = static_cast<float*>(handle->dataset.get());
    for (int first = 0; first < n;) {
      if (check_interrupt) Rcpp::checkUserInterrupt();
      const int count = std::min(batch, n - first);
      read(first, count, staging.data());
      cuda_check(cudaMemcpy(device_data + static_cast<std::size_t>(first) * p,
        staging.data(), static_cast<std::size_t>(count) * p * sizeof(float),
        cudaMemcpyHostToDevice), "cudaMemcpy(file-backed CAGRA rows)");
      first += count;
    }
  }
  const auto build_start = Clock::now();
#ifdef FAISSR_CAGRA_OWNER_2606
  if (reuse) {
    install_owner_graph(*handle, nn_descent_niter);
    if (!mirror) std::vector<uint32_t>().swap(handle->owner_pruned);
  } else
#endif
  {
    int64_t shape[] = {n, p};
    auto tensor = make_tensor(handle->dataset.get(), shape, 2, kDLCUDA, kDLFloat, 32);
    tensor.dl_tensor.device.device_id = device;
    CagraIndexParams config;
    config.get()->metric = L2Expanded;
    config.get()->graph_degree = graph_degree;
    config.get()->intermediate_graph_degree = intermediate_degree;
    config.get()->build_algo = nn_descent_niter > 0 ? NN_DESCENT : IVF_PQ;
    if (nn_descent_niter > 0) {
      config.get()->nn_descent_niter = static_cast<std::size_t>(nn_descent_niter);
    }
    cuvs_check(cuvsCagraBuild(handle->resources.get(), config.get(), &tensor,
      handle->index.get()), "cuvsCagraBuild(file-backed)");
    cuda_sync("cuvsCagraBuild(file-backed) synchronize");
  }
  const auto end = Clock::now();
  handle->search.get()->search_width = static_cast<size_t>(width);
  handle->search.get()->itopk_size = static_cast<size_t>(queue);
  return {std::move(handle), capacity, static_cast<double>(available),
    std::chrono::duration<double>(build_start - load_start).count(),
    std::chrono::duration<double>(end - build_start).count()};
}

} // namespace

List cuvs_file_cagra_build_impl(int n, int p, int k, int batch,
    faissr::CagraLimits limit, int width, int queue, bool nn_descent,
    int graph_degree, int intermediate_degree,
    const std::function<void(int, int, float*)>& read) {
  const int nn_descent_niter = nn_descent ? cagra_nn_descent_iterations() : 0;
  auto built = build_file_cagra(n, p, k, batch, limit, width, queue,
    nn_descent_niter, graph_degree, intermediate_degree, read, true);
  const int device = built.index->device;
  Rcpp::XPtr<FileCagraIndex> pointer(built.index.release(), true,
    file_cagra_tag());
  return List::create(Rcpp::Named("pointer") = pointer,
    Rcpp::Named("backend_used") = "cuda_cuvs_cagra_file",
    Rcpp::Named("graph_degree") = graph_degree,
    Rcpp::Named("intermediate_graph_degree") = intermediate_degree,
    Rcpp::Named("nn_descent_niter") =
      nn_descent ? nn_descent_niter : NA_INTEGER,
    Rcpp::Named("reference_bytes") = built.capacity.reference_bytes,
    Rcpp::Named("device_bytes_estimate") = built.capacity.device_bytes,
    Rcpp::Named("host_batch_bytes_estimate") = built.capacity.host_batch_bytes,
    Rcpp::Named("device_free_bytes_at_build") = built.available,
    Rcpp::Named("query_batch_rows") = batch,
    Rcpp::Named("device_ids") = Rcpp::IntegerVector::create(device),
    Rcpp::Named("source_read_and_upload_seconds") = built.upload_seconds,
    Rcpp::Named("build_seconds") = built.build_seconds);
}

namespace {

void validate_cagra_device(const FileCagraIndex& index) {
  int device = -1;
  cuda_check(cudaGetDevice(&device), "cudaGetDevice");
  if (device != index.device) {
    Rcpp::stop("CUDA device changed during batched CAGRA search");
  }
}

void validate_cagra_batch(const FileCagraIndex& index, int first, int count) {
  if (first < 1 || count < 1 || count > index.capacity ||
      first > index.n || count > index.n - first + 1) {
    Rcpp::stop("File-backed CAGRA query batch exceeds the index or capacity");
  }
  validate_cagra_device(index);
}

void search_device_cagra_index(FileCagraIndex& index,
    float* query_data, int count) {
  int64_t query_shape[] = {count, index.p};
  const int search_k = index.k + 1;
  int64_t output_shape[] = {count, search_k};
  auto queries = make_tensor(query_data, query_shape, 2, kDLCUDA, kDLFloat, 32);
  auto labels = make_tensor(index.labels.get(), output_shape,
    2, kDLCUDA, kDLInt, 64);
  auto distances = make_tensor(index.distances.get(), output_shape,
    2, kDLCUDA, kDLFloat, 32);
  queries.dl_tensor.device.device_id = index.device;
  labels.dl_tensor.device.device_id = index.device;
  distances.dl_tensor.device.device_id = index.device;
  cuvs_check(cuvsCagraSearch(index.resources.get(), index.search.get(),
    index.index.get(), &queries, &labels, &distances, no_filter()),
    "cuvsCagraSearch(batched)");
  cuda_sync("cuvsCagraSearch(batched) synchronize");
}

faissr::CagraBatch search_file_cagra_index(FileCagraIndex& index,
    float* query_data, int count, faissr::CagraBatch batch = {}) {
  search_device_cagra_index(index, query_data, count);
  const int search_k = index.k + 1;
  const std::size_t elements = static_cast<std::size_t>(count) * search_k;
  batch.ids.resize(elements);
  batch.distances.resize(elements);
  cuda_check(cudaMemcpy(batch.ids.data(), index.labels.get(),
    elements * sizeof(int64_t), cudaMemcpyDeviceToHost), "cudaMemcpy(CAGRA IDs)");
  cuda_check(cudaMemcpy(batch.distances.data(), index.distances.get(),
    elements * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy(CAGRA distances)");
  return batch;
}

faissr::CagraBatch search_external_cagra(FileCagraIndex& index,
    const float* host, int count, faissr::CagraBatch batch = {}) {
  if (!index.external_queries) {
    const auto elements = static_cast<std::size_t>(index.capacity) * index.p;
    const auto bytes = elements * sizeof(float);
    std::size_t available = 0, total = 0;
    cuda_check(cudaMemGetInfo(&available, &total), "cudaMemGetInfo");
    if (bytes > available || bytes + index.device_bytes_estimate > index.memory_limit) {
      throw std::runtime_error("External CUDA CAGRA query buffer exceeds the memory budget");
    }
    index.external_queries = std::make_unique<DeviceBuffer>(index.resources.get(), bytes);
  }
  auto* device = static_cast<float*>(index.external_queries->get());
  cuda_check(cudaMemcpy(device, host,
    static_cast<std::size_t>(count) * index.p * sizeof(float), cudaMemcpyHostToDevice),
    "cudaMemcpy(file-backed CAGRA queries)");
  return search_file_cagra_index(index, device, count, std::move(batch));
}

void cuvs_cagra_search_batch(FileCagraIndex& index, int first, int count,
    int* output_ids, double* output_distances, int* output_float32,
    std::size_t stride, double& assembly_seconds) {
  using Clock = std::chrono::steady_clock;
  auto* queries = static_cast<float*>(index.dataset.get()) +
    static_cast<std::size_t>(first - 1) * index.p;
  const auto batch = search_file_cagra_index(index, queries, count);
  const int search_k = index.k + 1;
  const auto assembly_start = Clock::now();
  for (int row = 0; row < count; ++row) {
    int written = 0;
    for (int j = 0; j < search_k && written < index.k; ++j) {
      const auto offset = static_cast<std::size_t>(row) * search_k + j;
      const auto id = batch.ids[offset];
      if (id < 0 || id == first + row - 1) continue;
      if (id >= index.n || !std::isfinite(batch.distances[offset])) {
        Rcpp::stop("Batched CAGRA returned an invalid neighbor");
      }
      const auto dest = static_cast<std::size_t>(written) * stride + row;
      output_ids[dest] = static_cast<int>(id) + 1;
      const float distance = std::sqrt(std::max(0.0f, batch.distances[offset]));
      set_distance_value(output_distances, output_float32, dest, distance,
        true, output_float32 != nullptr);
      ++written;
    }
    if (written != index.k) {
      Rcpp::stop("Batched CAGRA returned too few non-self neighbors");
    }
  }
  assembly_seconds +=
    std::chrono::duration<double>(Clock::now() - assembly_start).count();
}

} // namespace

List cuvs_file_cagra_search_impl(SEXP pointer, int first, int count) {
  auto* index = file_cagra_pointer(pointer);
  validate_cagra_batch(*index, first, count);
  IntegerMatrix indices(Rcpp::no_init(count, index->k));
  NumericMatrix output(Rcpp::no_init(count, index->k));
  double assembly_seconds = 0;
  cuvs_cagra_search_batch(*index, first, count, indices.begin(),
    output.begin(), nullptr, count, assembly_seconds);
  return List::create(Rcpp::Named("indices") = indices,
    Rcpp::Named("distances") = output, Rcpp::Named("exact") = false,
    Rcpp::Named("backend_used") = "cuda_cuvs_cagra_file");
}

List cuvs_file_cagra_query_impl(SEXP pointer, int features, int count,
    const std::function<void(float*)>& read) {
  auto& index = *file_cagra_pointer(pointer);
  if (features != index.p || count < 1 || count > index.capacity) {
    Rcpp::stop("External CUDA CAGRA queries differ from index dimensions or capacity");
  }
  validate_cagra_device(index);
  index.external_staging.resize(static_cast<std::size_t>(count) * features);
  read(index.external_staging.data());
  const auto found = search_external_cagra(index, index.external_staging.data(),
    count);
  const int k = index.k + 1;
  IntegerMatrix indices(Rcpp::no_init(count, k));
  NumericMatrix distances(Rcpp::no_init(count, k));
  for (int row = 0; row < count; ++row) {
    for (int rank = 0; rank < k; ++rank) {
      const auto slot = static_cast<std::size_t>(row) * k + rank;
      if (found.ids[slot] < 0 || found.ids[slot] >= index.n ||
          !std::isfinite(found.distances[slot])) {
        Rcpp::stop("External CUDA CAGRA search returned an invalid neighbor");
      }
      indices(row, rank) = static_cast<int>(found.ids[slot]) + 1;
      distances(row, rank) = std::sqrt(std::max(0.0f, found.distances[slot]));
    }
  }
  return List::create(Rcpp::Named("indices") = indices,
    Rcpp::Named("distances") = distances, Rcpp::Named("exact") = false,
    Rcpp::Named("index_reused") = true,
    Rcpp::Named("search_width") = static_cast<double>(index.search.get()->search_width),
    Rcpp::Named("search_queue") = static_cast<double>(index.search.get()->itopk_size),
    Rcpp::Named("backend_used") = "cuda_cuvs_cagra_file_query");
}

void cuvs_file_cagra_release_impl(SEXP pointer) {
  auto* handle = file_cagra_pointer(pointer);
  R_ClearExternalPtr(pointer);
  delete handle;
}

namespace {

struct FileCagraMultiIndex {
  int rows;
  int features;
  int k;
  int batch;
  int merge_workers;
  double merge_headroom;
  std::vector<faissr::CagraShard> shards;
  std::vector<FileCagraBuild> builds;
  std::vector<float> query_staging;
  std::vector<faissr::CagraBatch> search_batches;
  // Stop threads before releasing their CUDA indexes and staging buffer.
  std::vector<std::unique_ptr<faissr::CagraSearchWorker>> search_workers;
  std::unique_ptr<faissr::CagraMergePipeline> pipeline;

  bool can_overlap() const {
    // Admit a second candidate bank and both batches of returned ID/distance
    // pairs. Host limits already reserve the resident result when applicable.
    const double candidates = 12.0 * batch * (k + 1.0) * shards.size();
    const double returned = 24.0 * batch * k;
    return rows > batch && merge_headroom >= candidates + returned;
  }

  faissr::CagraSearchWorker* merge_worker() const {
    return merge_workers == 2 ? search_workers.front().get() : nullptr;
  }
};

SEXP file_cagra_multi_tag() {
  return Rf_install("faissR_file_cagra_multi_index_v1");
}

FileCagraMultiIndex& file_cagra_multi_pointer(SEXP pointer) {
  if (TYPEOF(pointer) != EXTPTRSXP ||
      R_ExternalPtrTag(pointer) != file_cagra_multi_tag() ||
      !R_ExternalPtrAddr(pointer)) {
    Rcpp::stop("Invalid multi-device file-backed CUDA CAGRA index");
  }
  return *static_cast<FileCagraMultiIndex*>(R_ExternalPtrAddr(pointer));
}

template<typename Result>
Result take_cagra_result(std::future<Result>& task, bool on_main = true) {
  if (!on_main) return task.get();
  while (task.wait_for(std::chrono::milliseconds(20)) !=
      std::future_status::ready) {
    Rcpp::checkUserInterrupt();
  }
  return task.get();
}

} // namespace

List cuvs_file_cagra_set_search_impl(SEXP pointer, int width, int queue) {
  const auto set = [&](FileCagraIndex& index) {
    if (width < 1 || width > 64 || queue <= index.k || queue > 4096) {
      Rcpp::stop("Invalid CUDA CAGRA file search width or queue");
    }
    index.search.get()->search_width = static_cast<std::size_t>(width);
    index.search.get()->itopk_size = static_cast<std::size_t>(queue);
  };
  if (TYPEOF(pointer) == EXTPTRSXP &&
      R_ExternalPtrTag(pointer) == file_cagra_multi_tag()) {
    auto& multi = file_cagra_multi_pointer(pointer);
    for (auto& shard : multi.builds) set(*shard.index);
  } else {
    auto& index = *file_cagra_pointer(pointer);
    validate_cagra_device(index);
    set(index);
  }
  return List::create(Rcpp::Named("width") = width,
    Rcpp::Named("queue") = queue);
}

static List build_cagra_group(int n, int p, int k, int batch,
    faissr::CagraLimits limit, int width, int queue, bool nn_descent,
    int graph_degree, int intermediate_degree,
    const std::vector<int>& devices, int merge_workers, int build_workers,
    const std::function<void(std::size_t, int, int, float*)>& read,
    bool reuse, bool mirror = false,
    std::vector<FileCagraOwner>* prepared = nullptr, bool fuse = false) {
  using Clock = std::chrono::steady_clock;
  int visible = 0;
  cuda_check(cudaGetDeviceCount(&visible), "cudaGetDeviceCount");
  const auto sorted = [&] {
    auto copy = devices;
    std::sort(copy.begin(), copy.end());
    return copy;
  }();
  if (sorted.size() < 2 || sorted.back() >= visible || sorted.front() < 0 ||
      std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
    Rcpp::stop("Sharded CAGRA requires distinct visible CUDA devices");
  }
  if (p < 1 || k < 1 || k >= n ||
      batch < 1 || batch > faissr::cagra_max_batch_rows) {
    Rcpp::stop("Invalid multi-device CUDA CAGRA dimensions");
  }
  if (merge_workers != 1 && merge_workers != 2) {
    Rcpp::stop("CAGRA merge_workers must be one or two");
  }
  const int count = static_cast<int>(devices.size());
  if (n / count <= std::max(intermediate_degree, k + 1)) {
    Rcpp::stop("Each reference shard needs more rows than the graph degree");
  }
  const auto capacity = faissr::cagra_capacity(n / count + (n % count != 0),
    p, k, batch, graph_degree, intermediate_degree);
  const double host_workspace = std::max(faissr::cagra_host_workspace(n, p, k),
    count * capacity.host_batch_bytes);
  if (!std::isfinite(limit.host) || limit.host < host_workspace) {
    Rcpp::stop("Parallel CAGRA build exceeds the host workspace budget");
  }
  auto index = std::make_unique<FileCagraMultiIndex>();
  index->rows = n;
  index->features = p;
  index->k = k;
  index->batch = batch;
  index->merge_workers = merge_workers;
  index->merge_headroom = limit.host - host_workspace;
  for (int rank = 0, first = 0; rank < count; ++rank) {
    const int rows = n / count + (rank < n % count);
    index->shards.push_back({first, rows});
    first += rows;
  }

  std::vector<int> team_limit(count);
  Rcpp::NumericVector build(count), upload(count), device_bytes(count),
      free_bytes(count);
  Rcpp::IntegerVector shard_rows(count);
  double build_time = 0, upload_time = 0, wave_build = 0, wave_upload = 0;
  int waves = 0;
  if (fuse && (!reuse || !nn_descent || k != 30 || count != 2))
    throw std::logic_error("Invalid fused CAGRA build");
  const int nn_descent_niter = fuse ? 8 :
    nn_descent ? cagra_nn_descent_iterations() : 0;
  if (prepared && (!reuse || !mirror || count != 2 ||
      prepared->size() != 8 || !(*prepared)[0] || !(*prepared)[1]))
    throw std::logic_error("Missing preloaded CAGRA builders");
  const auto started = Clock::now();
  faissr::build_cagra_shards(count, build_workers,
    [&](int rank, int team) {
      team_limit[rank] = team;
      cuda_check(cudaSetDevice(devices[rank]), "cudaSetDevice");
      const auto shard = index->shards[rank];
      return build_file_cagra(shard.rows, p, k, batch, limit, width, queue,
        nn_descent_niter, graph_degree, intermediate_degree,
        [&](int first, int rows, float* out) {
          read(rank, shard.first + first, rows, out);
        }, false, true, reuse, mirror,
        prepared ? std::move(prepared->at(rank)) : FileCagraOwner{});
    },
    [&](int rank, std::future<FileCagraBuild>& future, bool last) {
      auto task = take_cagra_result(future);
      shard_rows[rank] = task.index->n;
      build[rank] = task.build_seconds;
      upload[rank] = task.upload_seconds;
      wave_build = std::max(wave_build, task.build_seconds);
      wave_upload = std::max(wave_upload, task.upload_seconds);
      if (last) {
        build_time += wave_build;
        upload_time += wave_upload;
        wave_build = wave_upload = 0;
        ++waves;
      }
      device_bytes[rank] = task.capacity.device_bytes +
        static_cast<double>(batch) * p * sizeof(float);
      free_bytes[rank] = task.available;
      index->builds.push_back(std::move(task));
    });
  const int overlap_rows = index->can_overlap() ? 2 * batch : batch;
  Rcpp::XPtr<FileCagraMultiIndex> pointer(index.release(), true,
    file_cagra_multi_tag());
  return List::create(Rcpp::Named("pointer") = pointer,
    Rcpp::Named("backend_used") = "cuda_cuvs_cagra_file_multi_sharded",
    Rcpp::Named("nn_descent_niter") =
      nn_descent ? nn_descent_niter : NA_INTEGER,
    Rcpp::Named("device_ids") = devices,
    Rcpp::Named("reference_bytes") = 4.0 * n * p,
    Rcpp::Named("shard_rows") = shard_rows,
    Rcpp::Named("device_bytes_estimate") = device_bytes,
    Rcpp::Named("device_free_bytes_at_build") = free_bytes,
    Rcpp::Named("host_workspace_required_bytes") = host_workspace,
    Rcpp::Named("query_batch_rows") = batch,
    Rcpp::Named("overlap_batch_rows") = overlap_rows,
    Rcpp::Named("build_seconds") = build_time,
    Rcpp::Named("source_read_and_upload_seconds") = upload_time,
    Rcpp::Named("build_and_upload_seconds") =
      std::chrono::duration<double>(Clock::now() - started).count(),
    Rcpp::Named("build_timing") = List::create(
      Rcpp::Named("cpu_worker_limit") = build_workers,
      Rcpp::Named("device_cpu_team_limit") = team_limit,
      Rcpp::Named("build_waves") = waves,
      Rcpp::Named("device_build_seconds") = build,
      Rcpp::Named("device_upload_seconds") = upload));
}

List cuvs_file_cagra_multi_build_impl(int n, int p, int k, int batch,
    faissr::CagraLimits limit, int width, int queue, bool nn_descent,
    int graph_degree, int intermediate_degree,
    const std::vector<int>& devices, int merge_workers, int build_workers,
    const std::function<void(std::size_t, int, int, float*)>& read) {
  return build_cagra_group(n, p, k, batch, limit, width, queue, nn_descent,
    graph_degree, intermediate_degree, devices, merge_workers, build_workers,
    read, false);
}

namespace {

using CagraClock = std::chrono::steady_clock;

double cagra_elapsed(CagraClock::time_point started) {
  return std::chrono::duration<double>(CagraClock::now() - started).count();
}

struct CagraSearchTiming {
  double read = 0.0;
  double search = 0.0;
  double merge = 0.0;
  double overlap = 0.0;
  int merge_workers = 1;
  std::vector<double> device_seconds, query_bytes, candidate_bytes;
  double rows = 0.0;

  explicit CagraSearchTiming(std::size_t devices)
    : device_seconds(devices), query_bytes(devices), candidate_bytes(devices) {}

  List receipt() const {
    return List::create(Rcpp::Named("query_read_seconds") = read,
      Rcpp::Named("search_seconds") = search,
      Rcpp::Named("merge_seconds") = merge,
      Rcpp::Named("query_and_merge_overlap_seconds") = overlap,
      Rcpp::Named("merge_cpu_workers") = merge_workers,
      Rcpp::Named("device_query_rows") =
        Rcpp::NumericVector(device_seconds.size(), rows),
      Rcpp::Named("device_query_seconds") = device_seconds,
      Rcpp::Named("device_query_upload_bytes") = query_bytes,
      Rcpp::Named("device_candidate_download_bytes") = candidate_bytes);
  }
};

const std::vector<faissr::CagraBatch>& search_cagra_shards(
    FileCagraMultiIndex& index, int query, int count,
    const std::function<void(float*)>& read, CagraSearchTiming& timing,
    const float* resident_queries = nullptr, bool on_main = true) {
  const auto shard_count = index.shards.size();
  while (index.search_workers.size() < shard_count) {
    index.search_workers.push_back(
      std::make_unique<faissr::CagraSearchWorker>());
  }
  auto started = CagraClock::now();
  if (!resident_queries) {
    index.query_staging.resize(static_cast<std::size_t>(count) * index.features);
    read(index.query_staging.data());
    resident_queries = index.query_staging.data();
  }
  timing.read += cagra_elapsed(started);

  std::vector<std::future<faissr::CagraBatch>> tasks;
  tasks.reserve(shard_count);
  auto& batches = index.search_batches;
  batches.resize(shard_count);
  started = CagraClock::now();
  try {
    for (std::size_t rank = 0; rank < shard_count; ++rank) {
      tasks.push_back(index.search_workers[rank]->submit([&, rank] {
        const auto tick = CagraClock::now();
        auto& shard = *index.builds[rank].index;
        const int local = query - index.shards[rank].first;
        cuda_check(cudaSetDevice(shard.device), "cudaSetDevice");
        auto* data = static_cast<float*>(shard.dataset.get());
        auto scratch = std::move(batches[rank]);
        const bool own_rows = local >= 0 && local <= shard.n - count;
        if (!own_rows) timing.query_bytes[rank] += 4.0 * count * index.features;
        timing.candidate_bytes[rank] += 12.0 * count * (index.k + 1.0);
        auto batch = own_rows ?
          search_file_cagra_index(shard,
            data + static_cast<std::size_t>(local) * index.features, count,
            std::move(scratch)) :
          search_external_cagra(shard, resident_queries, count,
            std::move(scratch));
        timing.device_seconds[rank] += cagra_elapsed(tick);
        return batch;
      }));
    }
    for (std::size_t rank = 0; rank < shard_count; ++rank) {
      batches[rank] = take_cagra_result(tasks[rank], on_main);
    }
  } catch (...) {
    // Packaged-task futures do not join automatically on interruption.
    for (auto& task : tasks) if (task.valid()) task.wait();
    throw;
  }
  timing.search += cagra_elapsed(started);
  timing.rows += count;
  return batches;
}

// Only the R thread calls checkUserInterrupt. A failure or interrupt stops
// both query groups at the next batch boundary, after pending writes drain.
struct CagraHybridDispatch {
  std::atomic<bool> cancel{false};
  faissr::CagraAssemblySlots slots;

  explicit CagraHybridDispatch(int permits) : slots(permits) {}
};

// The same ranked merge serves resident matrices and bounded disk tiles.
template<class Read, class Direct, class Write>
CagraSearchTiming run_cagra_merge(FileCagraMultiIndex& index, int first,
    int count, int stride, int output_first, bool overlap,
    const Read& read, const Direct& direct, const Write& write,
    CagraHybridDispatch* dispatch = nullptr) {
  CagraSearchTiming timing(index.shards.size());
  CagraClock::time_point merge_started, merge_done;
  if (overlap && !index.pipeline) {
    index.pipeline = std::make_unique<faissr::CagraMergePipeline>(
      index.merge_workers);
  }
  auto* pipeline = overlap ? index.pipeline.get() : nullptr;
  try {
    for (int done = 0; done < count;) {
      if (!dispatch) Rcpp::checkUserInterrupt();
      else if (dispatch->cancel.load()) break;
      const int query = first + done;
      const int rows = std::min(index.batch, count - done);
      const int offset = output_first + done;
      const auto query_started = CagraClock::now();
      const auto& batches = search_cagra_shards(index, query, rows,
        [&](float* staging) { read(query, rows, staging); },
        timing, direct(query), !dispatch);
      const auto query_done = CagraClock::now();
      const auto merge = [&, query, rows, offset](const auto& shards,
                                                  auto* worker) {
        std::unique_lock<faissr::CagraAssemblySlots> permit;
        if (dispatch) permit = std::unique_lock(dispatch->slots);
        merge_started = CagraClock::now();
        const int workers = faissr::merge_cagra_rows(worker, shards,
          index.shards, query, rows, index.k, stride, offset, write);
        merge_done = CagraClock::now();
        timing.merge_workers = std::max(timing.merge_workers, workers);
        timing.merge += cagra_elapsed(merge_started);
      };
      if (pipeline) {
        if (pipeline->pending().valid()) {
          take_cagra_result(pipeline->pending(), !dispatch);
          const auto shared = std::min(query_done, merge_done) -
            std::max(query_started, merge_started);
          timing.overlap += std::max(0.0,
            std::chrono::duration<double>(shared).count());
        }
        pipeline->submit(index.search_batches, merge);
      } else {
        merge(batches, index.merge_worker());
      }
      done += rows;
    }
    if (pipeline && pipeline->pending().valid())
      take_cagra_result(pipeline->pending(), !dispatch);
  } catch (...) {
    // A pending merge can reference the caller's output matrices.
    if (pipeline && pipeline->pending().valid()) {
      pipeline->pending().wait();
      pipeline->pending() = {};
    }
    throw;
  }
  return timing;
}

}  // namespace

List cuvs_file_cagra_multi_search_impl(SEXP pointer, int features, int first,
    int count, const std::function<void(int, int, float*)>& read) {
  auto& index = file_cagra_multi_pointer(pointer);
  const bool overlap = count > index.batch && index.can_overlap();
  if (features != index.features || first < 1 || first > index.rows ||
      count < 1 || count > index.batch * (overlap ? 2 : 1) ||
      count > index.rows - first + 1) {
    Rcpp::stop("Multi-device CAGRA query batch is outside the source");
  }
  IntegerMatrix indices(Rcpp::no_init(count, index.k));
  NumericMatrix distances(Rcpp::no_init(count, index.k));
  int* ids = indices.begin();
  double* values = distances.begin();
  const auto timing = run_cagra_merge(index, first - 1, count, count, 0,
    overlap, read, [](int) -> const float* { return nullptr; },
    [&](std::size_t slot, int id, float squared) {
      ids[slot] = id;
      values[slot] = std::sqrt(squared);
    });
  return List::create(Rcpp::Named("indices") = indices,
    Rcpp::Named("distances") = distances, Rcpp::Named("exact") = false,
    Rcpp::Named("backend_used") = "cuda_cuvs_cagra_file_multi_sharded",
    Rcpp::Named("search_timing") = timing.receipt());
}

void cuvs_file_cagra_multi_release_impl(SEXP pointer) {
  auto* index = &file_cagra_multi_pointer(pointer);
  R_ClearExternalPtr(pointer);
  delete index;
}

namespace {

struct ResidentCagraSource {
  int n;
  int p;
  const float* float_data;
  const double* double_data;
  bool row_major;

  void pack(int first, int count, float* staging) const {
    if (row_major) {
      std::copy_n(float_data + static_cast<std::size_t>(first) * p,
        static_cast<std::size_t>(count) * p, staging);
    } else if (double_data) {
      faissr::copy_column_rows_to_row_major_float(double_data, staging,
        n, p, first, count);
    } else {
      faissr::copy_column_rows_to_row_major_float(float_data, staging,
        n, p, first, count);
    }
  }

  void read(int first, int count, float* staging) const {
    pack(first, count, staging);
    if (!finite_float32_payload(staging, static_cast<std::size_t>(count) * p)) {
      throw std::runtime_error("Resident CUDA CAGRA requires finite input");
    }
  }

  double bytes() const {
    return (float_data ? 4.0 : 8.0) * n * p;
  }
};

ResidentCagraSource resident_cagra_source(SEXP data) {
  const auto dims = matrix_dims_from_object(data, "data");
  const int n = dims[0];
  const int p = dims[1];
  const auto cells = faissr::matrix_element_count(n, p);
  SEXP payload = Rf_isS4(data) ? R_do_slot(data, Rf_install("Data")) : data;
  const double* double_data = nullptr;
  const float* float_data = nullptr;
  if (TYPEOF(payload) == REALSXP) {
    if (Rf_xlength(payload) != cells) {
      Rcpp::stop("Resident CUDA CAGRA payload dimensions differ");
    }
    double_data = REAL(payload);
  } else if (Rf_isS4(data)) {
    float_data = float32_slot_ptr(payload, cells, "data");
  }
  if (float_data == nullptr && double_data == nullptr) {
    Rcpp::stop("Resident CUDA CAGRA requires a numeric or float32 matrix");
  }
  const bool row_major = float_data != nullptr &&
    Rf_asLogical(Rf_getAttrib(data,
      Rf_install("faissR_row_major_float32"))) == TRUE;

  return {n, p, float_data, double_data, row_major};
}

}  // namespace

List cuvs_cagra_batched_self_impl(SEXP data, int k, int batch,
    double memory_limit, int width, int queue, bool nn_descent,
    int graph_degree, int intermediate_degree, std::string output) {
  using Clock = std::chrono::steady_clock;
  const auto source = resident_cagra_source(data);
  const int n = source.n, p = source.p;
  if (k < 1 || k >= n || batch < 1 ||
      batch > faissr::cagra_max_batch_rows || graph_degree <= k) {
    Rcpp::stop("Invalid resident CUDA CAGRA dimensions or graph degree");
  }
  faissr::matrix_element_count(n, k);
  const bool float_output = wants_float_distance_storage(output);
  const double input_bytes = source.bytes();
  const double result_bytes = (float_output ? 8.0 : 12.0) * n * k;
  if (!std::isfinite(memory_limit) || input_bytes + result_bytes >
      memory_limit) {
    Rcpp::stop("Resident CUDA CAGRA input and output exceed memory_limit");
  }

  auto read = [&](int first, int count, float* staging) {
    source.read(first, count, staging);
  };
  List built = cuvs_file_cagra_build_impl(n, p, k, batch, memory_limit,
    width, queue, nn_descent, graph_degree, intermediate_degree, read);
  SEXP pointer = built["pointer"];
  std::unique_ptr<FileCagraIndex> index(file_cagra_pointer(pointer));
  R_ClearExternalPtr(pointer);
  IntegerMatrix ids(Rcpp::no_init(n, k));
  IntegerMatrix packed;
  NumericMatrix distances;
  if (float_output) packed = IntegerMatrix(Rcpp::no_init(n, k));
  else distances = NumericMatrix(Rcpp::no_init(n, k));
  double assembly_seconds = 0;
  const auto search_started = Clock::now();
  for (int first = 0; first < n;) {
    Rcpp::checkUserInterrupt();
    const int count = std::min(batch, n - first);
    validate_cagra_batch(*index, first + 1, count);
    cuvs_cagra_search_batch(*index, first + 1, count, ids.begin() + first,
      float_output ? nullptr : distances.begin() + first,
      float_output ? packed.begin() + first : nullptr, n, assembly_seconds);
    first += count;
  }
  const auto search_stopped = Clock::now();
  index.reset();
  Rcpp::RObject distance_output(float_output ?
    make_float32_distance_matrix(packed) : static_cast<SEXP>(distances));
  built.erase(0);
  built["indices"] = ids;
  built["distances"] = distance_output;
  built["backend_used"] = "cuda_cuvs_cagra";
  built["index_type"] = "cuvs_cagra";
  built["exact"] = false;
  built["input_bytes"] = input_bytes;
  built["output_bytes"] = result_bytes;
  built["input_layout"] = source.row_major ? "row_major" : "column_major";
  built["input_type"] = source.float_data ? "float32" : "double";
  built["full_host_input_copy"] = false;
  built["graph_assembly_seconds"] = assembly_seconds;
  built["search_seconds"] = std::max(0.0,
    std::chrono::duration<double>(search_stopped - search_started).count() -
    assembly_seconds);
  tag_float_distance_output(built, float_output);
  built.attr("resolved_backend") = "cuda_cuvs_cagra";
  return built;
}

namespace {

// Older cuVS releases lack the two array interop operations. Keep the
// sharded implementation available when compiling against those headers.
template <typename Index>
struct CagraInterop {
  static constexpr bool available = requires(Index index, DLManagedTensor* t,
                                             cuvsResources_t resource) {
    cuvsCagraIndexGetGraph(index, t);
    cuvsCagraIndexFromArgs(resource, L2Expanded, t, t, index);
  };

  static void view(Index index, DLManagedTensor* graph) {
    if constexpr (available) {
      cuvs_check(cuvsCagraIndexGetGraph(index, graph), "cuvsCagraIndexGetGraph");
    } else {
      throw std::logic_error("cuVS graph export unavailable");
    }
  }

  static void restore(cuvsResources_t resource, DLManagedTensor* graph,
                      DLManagedTensor* data, Index index) {
    if constexpr (available) {
      cuvs_check(cuvsCagraIndexFromArgs(resource, L2Expanded, graph, data,
        index), "cuvsCagraIndexFromArgs");
    } else {
      throw std::logic_error("cuVS graph import unavailable");
    }
  }
};

using CagraArrays = CagraInterop<cuvsCagraIndex_t>;

#ifdef FAISSR_CAGRA_OWNER_2606
void upload_owner_graph(FileCagraIndex& h,
                        const std::vector<uint32_t>& pruned) {
  if (pruned.size() != 32ULL * h.n)
    throw std::runtime_error("Invalid pruned owner graph length");
  auto resource = h.resources.get();
  h.replica_graph.reset(resource, pruned.size() * sizeof(uint32_t));
  h.owner_tile.reset(resource, 64ULL * h.capacity * sizeof(uint32_t));
  cuda_check(cudaMemcpy(h.replica_graph.get(), pruned.data(),
    pruned.size()*sizeof(uint32_t), cudaMemcpyHostToDevice),
    "Upload pruned CAGRA owner graph");
  int64_t shape[] = {h.n, 32}, dims[] = {h.n, h.p};
  auto graph = make_tensor(h.replica_graph.get(), shape, 2, kDLCUDA, kDLUInt, 32);
  auto data = make_tensor(h.dataset.get(), dims, 2, kDLCUDA, kDLFloat, 32);
  graph.dl_tensor.device.device_id = data.dl_tensor.device.device_id = h.device;
  CagraArrays::restore(resource, &graph, &data, h.index.get());
  cuda_sync("Import CAGRA owner graph");
}

void install_owner_graph(FileCagraIndex& h, int rounds) {
  faissr::build_owner_graph(static_cast<float*>(h.dataset.get()),
    h.n, h.p, h.owner_ids, h.owner_pruned, h.owner_timing, rounds);
  const auto start = CagraClock::now();
  upload_owner_graph(h, h.owner_pruned);
  h.owner_timing.upload = cagra_elapsed(start);
}

void rank_local(FileCagraIndex& h, const std::vector<uint32_t>& ids_host,
    int first, int rows, faissr::CagraBatch& b, bool fuse,
    std::size_t queue = faissr::owner_local_queue) {
  if (rows < 1 || rows > h.capacity || first < 0 || first > h.n - rows ||
      ids_host.size() != 64ULL*h.n)
    throw std::runtime_error("Invalid CAGRA owner tile");
  if (fuse) {
    auto* query = static_cast<float*>(h.dataset.get()) + std::size_t(first) * h.p;
    faissr::OwnerLocalQueue local_queue(*h.search.get(),queue);
    search_device_cagra_index(h, query, rows);
  }
  auto ids = static_cast<uint32_t*>(h.owner_tile.get());
  cuda_check(cudaMemcpy(ids, ids_host.data() + 64ULL*first, 256ULL*rows,
    cudaMemcpyHostToDevice), "Transfer NN-descent owner candidates");
  cuda_check(faissr::rank_owner_graph(static_cast<float*>(h.dataset.get()),
    ids, first, rows, h.n, h.p, static_cast<int64_t*>(h.labels.get()),
    static_cast<float*>(h.distances.get()), fuse),
    "Rank NN-descent owner candidates");
  cuda_sync("Rank NN-descent owner candidates");
  b.ids.resize(31ULL*rows);
  b.distances.resize(b.ids.size());
  cuda_check(cudaMemcpy(b.ids.data(), h.labels.get(),
    b.ids.size()*sizeof(int64_t), cudaMemcpyDeviceToHost), "Owner IDs");
  cuda_check(cudaMemcpy(b.distances.data(), h.distances.get(),
    b.distances.size()*sizeof(float), cudaMemcpyDeviceToHost), "Owner distances");
  for (int i = 0; i < rows; ++i) {
    int valid = 0;
    for (int j = 0; j < 31; ++j) {
      const int pos = 31*i+j;
      if (b.ids[pos] < 0) continue;
      if (b.ids[pos] != first + i) ++valid;
    }
    if (valid < 30) throw std::runtime_error("Insufficient owner candidates");
  }
}

// Reuse the exact pruned graph from each builder. Host input and graph
// are already available, so a system without peer access needs no device
// readback or extra full-sized host copy. Read row-major data directly
// when streaming six replicas. Other layouts use bounded host tiles.
struct CagraInitialOwners {
  std::vector<FileCagraOwner> devices;
  std::array<double, 8> first{}, last{}, bytes{};
  double elapsed = 0.;
};

void stage_owner_features(CagraInitialOwners& staged,
    const ResidentCagraSource& source, const std::vector<int>& devices,
    const faissr::CagraWork& work, const faissr::CagraPlan& plan) {
  const auto started = CagraClock::now();
  if (devices.size() != 8 || plan.groups != 4 || plan.shards != 2 ||
      source.row_major || source.n != work.n || source.p != work.p ||
      (!source.float_data && !source.double_data) || work.assembly_workers < 8 ||
      !(plan.device <= work.device_budget && plan.host <= work.host_budget))
    throw std::logic_error("Invalid CAGRA initial upload plan");
  staged.devices.resize(8);
  const int p = work.p;
  faissr::initial_owner_upload(work.n, p, work.batch,
    [&](int first, int count, float* dst) {
      if (source.double_data)
        faissr::pack_mirror_rows(source.double_data, dst, work.n, p, first, count);
      else
        faissr::pack_mirror_rows(source.float_data, dst, work.n, p, first, count);
      if (!finite_float32_payload(dst, std::size_t(count) * p))
        throw std::runtime_error("Resident CUDA CAGRA requires finite input");
    }, [&](int rank, int first, int count, const float* tile) {
      auto& h = staged.devices[rank];
      if (!first) {
        staged.first[rank] = cagra_elapsed(started);
        const int gpu = devices[rank];
        cuda_check(cudaSetDevice(gpu), "Select CAGRA initial upload device");
        std::size_t available = 0, total = 0;
        cuda_check(cudaMemGetInfo(&available, &total), "CAGRA staging memory");
        if (!(plan.device <= available))
          throw std::runtime_error("CAGRA initial upload exceeds available VRAM");
        const int rows = work.n / 2 + (rank % 2 ? 0 : work.n % 2);
        h.reset(new FileCagraIndex(rows, p, work.k, work.batch, gpu));
      }
      const auto bytes = std::size_t(count) * p * sizeof(float);
      auto* out = static_cast<float*>(h->dataset.get());
      cuda_check(cudaMemcpy(out + std::size_t(first) * p, tile, bytes,
        cudaMemcpyHostToDevice), "Upload shared CAGRA features");
      staged.bytes[rank] += bytes;
      if (first + count == h->n) {
        cuda_sync("Finish shared CAGRA feature upload");
        staged.last[rank] = cagra_elapsed(started);
      }
    }, [](std::future<int>& job) { take_cagra_result(job); });
  staged.elapsed = cagra_elapsed(started);
  for (int rank = 0; rank < 8; ++rank) {
    const auto& h = staged.devices[rank];
    if (!h || staged.bytes[rank] != 4. * h->n * p)
      throw std::logic_error("Partial CAGRA initial upload");
  }
}

FileCagraOwner mirror_owner(const FileCagraIndex& origin, int device,
    const ResidentCagraSource& source, int base, bool direct,
    FileCagraOwner dst = {}) {
  cuda_check(cudaSetDevice(device), "Select CAGRA mirror GPU");
  std::size_t available = 0, total = 0;
  cuda_check(cudaMemGetInfo(&available, &total), "CAGRA mirror memory");
  const double need = origin.device_bytes_estimate +
    4. * origin.capacity * origin.p;
  const bool staged = bool(dst);
  if (staged && (dst->device != device || dst->n != origin.n ||
      dst->p != origin.p || dst->k != origin.k ||
      dst->capacity != origin.capacity))
    throw std::logic_error("Invalid preloaded CAGRA mirror");
  if (need > available + (staged ? 4. * origin.n * origin.p : 0.) ||
      need > origin.memory_limit)
    throw std::runtime_error("CAGRA mirror exceeds available VRAM");
  if (!staged) dst.reset(new FileCagraIndex(origin.n, origin.p, origin.k,
    origin.capacity, device));
  std::vector<float> tile(staged || direct ? 0 :
                          std::size_t(origin.capacity) * origin.p);
  for (int first = 0; !staged && first < origin.n;) {
    const int count = std::min(origin.capacity, origin.n - first);
    const auto upload = [&](const float* src) {
      auto* data = static_cast<float*>(dst->dataset.get());
      cuda_check(cudaMemcpy(data + std::size_t(first) * origin.p, src,
        std::size_t(count) * origin.p * sizeof(float), cudaMemcpyHostToDevice),
        "Upload CAGRA mirror features");
    };
    if (direct) {
      upload(source.float_data + std::size_t(base + first) * origin.p);
    } else {
      source.pack(base + first, count, tile.data());
      upload(tile.data());
    }
    first += count;
  }
  upload_owner_graph(*dst, origin.owner_pruned);
  dst->search.get()->search_width = origin.search.get()->search_width;
  dst->search.get()->itopk_size = origin.search.get()->itopk_size;
  dst->memory_limit = origin.memory_limit;
  dst->device_bytes_estimate = origin.device_bytes_estimate;
  return dst;
}

// The two builders keep the only unpruned IDs. No replica shares mutable
// CUDA buffers, handles or launch state. Shared host tiles are read-only.
void replicate_owner_pairs(FileCagraMultiIndex& index,
    const ResidentCagraSource& source, const std::vector<int>& devices,
    const std::vector<double>& free, const faissr::CagraPlan& plan,
    int workers, List& out, CagraInitialOwners* staged = nullptr) {
  const auto started = CagraClock::now();
  const int count = static_cast<int>(devices.size());
  if ((count != 4 && count != 8) || count != 2 * plan.groups ||
      index.builds.size() != 2 || index.shards.size() != 2 ||
      workers < 1 || (source.row_major && !source.float_data))
    throw std::logic_error("Inconsistent CAGRA mirror count");
  std::vector<FileCagraOwner> copies(count);
  std::vector<double> payload(count), duration(count), memory(count);
  std::vector<int> rows(count);
  std::vector<double> offsets(count);
  const bool direct = count == 8 && source.row_major;
  const auto send = [&](int rank) {
    const int side = rank % 2;
    const auto& parent = *index.builds[side].index;
    if (staged && !staged->devices.at(rank))
      throw std::logic_error("Missing preloaded CAGRA mirror");
    const auto then = CagraClock::now();
    offsets[rank] = std::chrono::duration<double>(then - started).count();
    copies[rank] = mirror_owner(parent, devices[rank], source,
      index.shards[side].first, direct,
      staged ? std::move(staged->devices.at(rank)) : FileCagraOwner{});
    duration[rank] = cagra_elapsed(then);
    payload[rank] = 4. * parent.n * (parent.p + 32.);
  };
  const auto join = [](std::future<int>& job) { take_cagra_result(job); };
  const int lanes = faissr::owner_uploads(count, workers, send, join);
  double bytes = 0.;
  for (int rank = 0; rank < count; ++rank) {
    if (rank >= 2) {
      const auto capacity = index.builds[rank % 2].capacity;
      index.builds.push_back({std::move(copies[rank]), capacity, free[rank],
        0., 0.});
    }
    const auto& h = *index.builds[rank].index;
    rows[rank] = h.n;
    memory[rank] = h.device_bytes_estimate + 4. * h.capacity * h.p;
    bytes += payload[rank];
  }
  if (bytes != plan.copy_bytes)
    throw std::logic_error("CAGRA mirror payload differs from plan");
  const double seconds = cagra_elapsed(started);
  out["device_ids"] = devices;
  out["replica_groups"] = plan.groups;
  out["shard_rows"] = rows;
  out["device_reference_rows"] = rows;
  out["device_free_bytes_at_build"] = free;
  out["device_bytes_estimate"] = memory;
  out["index_replication_seconds"] = seconds;
  out["replication_bytes"] = bytes;
  out["build_and_upload_seconds"] =
    Rcpp::as<double>(out["build_and_upload_seconds"]) + seconds;
  List build = out["build_timing"];
  build["device_replication_seconds"] = duration;
  build["device_replication_bytes"] = payload;
  if (count == 8) {
    build["replication_pack_layout"] = staged ? "initial_shared" :
      direct ? "direct" : "private";
    const int tiles = staged || direct ? 0 : lanes;
    if (staged) {
      const auto& x = *staged;
      build["initial_staging_bytes"] = 16. * index.batch * source.p;
      build["initial_upload_workers"] = 8;
      build["initial_upload_seconds"] = x.elapsed;
      build["device_upload_seconds"] = Rcpp::NumericVector::create(
        x.last[0] - x.first[0], x.last[1] - x.first[1]);
      build["initial_upload_bytes"] = x.bytes;
      build["initial_upload_first_seconds"] = x.first;
      build["initial_upload_last_seconds"] = x.last;
      build["replication_seconds_scope"] = "pruned_graph_only";
      build["replication_bytes_scope"] = "mirror_features_and_pruned_graph";
      build["post_build_graph_bytes"] = 3. * source.n * 32 * sizeof(uint32_t);
      for (const auto* name : {"build_and_upload_seconds",
                                "source_read_and_upload_seconds"})
        out[name] = Rcpp::as<double>(out[name]) + x.elapsed;
    }
    build["replication_staging_bytes"] = 4. * index.batch * source.p * tiles;
    build["replication_cpu_workers"] = lanes;
    build["replication_pack_workers"] = 0;
    build["replication_total_workers"] = lanes;
    build["device_replication_start_seconds"] = offsets;
  }
  // Record both builders on four and eight cards under the same boundaries.
  {
    const auto pair = [&](double faissr::OwnerBuildTiming::*field) {
      return Rcpp::NumericVector::create(
        index.builds[0].index->owner_timing.*field,
        index.builds[1].index->owner_timing.*field);
    };
    using T = faissr::OwnerBuildTiming;
    build["device_nn_descent_seconds"] = pair(&T::descent);
    build["device_prune_prepare_seconds"] = pair(&T::prepare);
    build["device_cagra_prune_seconds"] = pair(&T::prune);
    build["device_pruned_upload_seconds"] = pair(&T::upload);
  }
  build["builder_devices"] = Rcpp::IntegerVector::create(devices[0], devices[1]);
  out["build_timing"] = build;
}

// Decide once on the calling thread, after constructing every replica.
// Decide construction effort before starting any index. A mixed group,
// non-float input or changed cuVS defaults must retain the original build.
bool owner_short_walk_available(const ResidentCagraSource& source,
    const std::vector<int>& devices, const faissr::CagraWork& work) {
  if (!source.float_data || work.batch != 4096) return false;
  CagraSearchParams defaults;
  const auto* params = defaults.get();
  for (int device : devices) {
    int major = 0, minor = 0;
    cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
      device), "CAGRA compute capability major");
    cuda_check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
      device), "CAGRA compute capability minor");
    if (!faissr::owner_remote_profile(work.p, work.k, work.batch, work.niter,
          major, minor, params->algo == SINGLE_CTA, work.width, work.queue,
          params->num_random_samplings, params->team_size, params->thread_block_size))
      return false;
  }
  return true;
}

// Mixing launch profiles across query ranges could make search results
// depend on the number of pairs, even on a single fixed index.
bool owner_remote_blocks(const FileCagraMultiIndex& index,
                         const ResidentCagraSource& source, int iterations, bool fuse) {
  const char* effort = std::getenv("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER");
  if (!source.float_data || index.batch != 4096 || (effort && *effort))
    return false;
  for (const char* option : {"faissR.cuvs_cagra_resident_search",
       "faissR.cuvs_cagra_profile", "faissR.cuvs_search_width",
       "faissR.cuvs_itopk_size"}) {
    if (Rf_GetOption1(Rf_install(option)) != R_NilValue) return false;
  }
  for (const auto& part : index.builds) {
    const auto& h = *part.index;
    const auto* s = h.search.get();
    int major = 0, minor = 0;
    cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
      h.device), "CAGRA compute capability major");
    cuda_check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
      h.device), "CAGRA compute capability minor");
    if (!faissr::owner_remote_profile(h.p, h.k, h.capacity,
        iterations, major, minor, s->algo == SINGLE_CTA,
        s->search_width, s->itopk_size, s->num_random_samplings,
        s->team_size, s->thread_block_size, fuse)) return false;
  }
  return true;
}

// A pilot and a full pass must use the identical kernels and restored
// cuVS parameters. Each worker exclusively owns its search object.
static void owner_walk(FileCagraMultiIndex& index,FileCagraIndex& h,
    int side,int q,int first,int rows,const float* input,faissr::CagraBatch& b,
    faissr::owner_pilot::Width width,double& done) {
  cuda_check(cudaSetDevice(h.device),"Select CAGRA owner device");
  auto* params=h.search.get();
  if(params->thread_block_size!=0)
    throw std::logic_error("Unexpected CAGRA owner thread policy");
  struct Reset {
    decltype(params) ptr;
    ~Reset(){ptr->thread_block_size=0;}
  } reset{params};
  params->thread_block_size=faissr::owner_remote_threads(rows);
  if(side==q) {
    rank_local(h,index.builds[side].index->owner_ids,first,rows,b,true,width.local);
  } else {
    faissr::paired_remote_call(*params,width.remote,rows,done,[&] {
      b=search_external_cagra(h,input,rows,std::move(b));
    });
  }
}

template<class Write>
CagraSearchTiming paired_search(FileCagraMultiIndex& index,
    const ResidentCagraSource& source, bool overlap, Write write, List& proof,
    double planned_bytes, int iterations, bool fuse = false,
    faissr::owner_pilot::Width width = {}) {
  const int ranks = static_cast<int>(index.builds.size());
  const int groups = ranks / 2;
  const bool use_blocks = owner_remote_blocks(index, source, iterations, fuse);
  if (fuse && !use_blocks)
    throw std::logic_error("CAGRA search parameters changed after owner build");
  const auto remote_queue = width.remote;
  std::vector<double> completed(ranks, 0.);
  std::vector<double> block_rows(ranks, 0.), local_tuned(ranks, 0.);
  const auto run = [&](int g, const auto& poll) {
    std::array<std::vector<float>, 2> staging;
    std::array<const float*, 2> input{};
    return faissr::owner_pairs(index.shards, index.batch, index.merge_workers,
      overlap, [&](int q, int first, int count) {
        if (source.row_major) {
          input[q] = source.float_data + std::size_t(first)*source.p;
        } else {
          staging[q].resize(std::size_t(count)*source.p);
          source.pack(first, count, staging[q].data());
          input[q] = staging[q].data();
        }
      }, [&](int side, int q, int first, int count, faissr::CagraBatch& b) {
        auto& shard = *index.builds[2*g + side].index;
        if (fuse) {
          owner_walk(index,shard,side,q,first,count,input[q],b,width,completed[2*g+side]);
          if (faissr::owner_remote_threads(count))
            (side==q ? local_tuned : block_rows)[2*g+side]+=count;
        } else {
          cuda_check(cudaSetDevice(shard.device),"Select CAGRA owner device");
          if (side==q) {
            rank_local(shard,index.builds[side].index->owner_ids,first,count,b,false);
          } else {
            if (use_blocks) {
              const int threads=faissr::owner_remote_threads(count);
              shard.search.get()->thread_block_size=threads;
              if (threads) block_rows[2*g+side]+=count;
            }
            b=search_external_cagra(shard,input[q],count,std::move(b));
          }
        }
      }, write, poll, groups, g);
  };
  const auto result = faissr::owner_teams(groups, run,
    [] { Rcpp::checkUserInterrupt(); });
  // A final full batch may have selected 256 threads. Reset the original
  // launch policy before a possible second search of the same index.
  if(use_blocks)
    for (auto& part : index.builds)
      part.index->search.get()->thread_block_size=0;
  CagraSearchTiming timing(ranks);
  timing.rows = source.n;
  timing.merge_workers = 0;
  std::vector<double> id_bytes(ranks), local(ranks), remote(ranks),
    local_s(ranks), remote_s(ranks), rows(ranks), group_s(groups);
  std::vector<int> owner_first(ranks), remote_first(ranks);
  double payload = 0., longest = -1.;
  for (int g = 0; g < groups; ++g) {
    const auto& t = result[g];
    group_s[g] = t.read + t.search + t.merge - t.overlap;
    if (group_s[g] > longest) {
      longest = group_s[g];
      timing.read = t.read;
      timing.search = t.search;
      timing.merge = t.merge;
      timing.overlap = t.overlap;
    }
    timing.merge_workers += t.workers;
    for (int side = 0; side < 2; ++side) {
      const int i = 2 * g + side;
      const auto cut = faissr::owner_range(index.shards, index.batch, groups,
        g, side);
      owner_first[i] = index.shards[side].first + cut.first + 1;
      remote_first[i] = index.shards[1-side].first + cut.first + 1;
      local[i] = t.reused[side];
      remote[i] = t.remote[side];
      rows[i] = local[i] + remote[i];
      local_s[i] = t.owner_s[side];
      remote_s[i] = t.remote_s[side];
      const auto bytes = faissr::owner_search_bytes(source.p, local[i], remote[i]);
      timing.device_seconds[i] = remote_s[i] + local_s[i];
      timing.query_bytes[i] = bytes.queries;
      timing.candidate_bytes[i] = bytes.results;
      id_bytes[i] = bytes.ids;
      payload += bytes.total();
    }
  }
  if (payload != planned_bytes)
    throw std::runtime_error("CAGRA owner search payload mismatches its plan");
  proof = timing.receipt();
  proof["device_query_rows"] = rows;
  proof["device_cagra_search_rows"] = remote;
  if (fuse) {
    proof["device_cagra_search_rows_scope"] = "remote_only";
    proof["device_local_cagra_rows"] = local;
    proof["owner_local_search_queue"] = width.local;
    for (int i = 0; i < ranks; ++i) {
      if (completed[i] != remote[i] ||
          index.builds[i].index->search.get()->itopk_size != faissr::owner_initial_queue)
        throw std::logic_error("CAGRA owner remote queue or row coverage mismatch");
    }
    proof["owner_initial_search_queue"] = static_cast<int>(faissr::owner_initial_queue);
    proof["owner_remote_search_queue"] = static_cast<int>(remote_queue);
    proof["owner_remote_queue_policy"] = "merged_block_pilot_v2";
    proof["device_owner_remote_queue_rows"] = completed;
    proof["owner_search_queue_restored"] = true;
    proof["device_all_cagra_rows"] = rows;
    proof["device_local_tuned_rows"] = local_tuned;
    proof["owner_selection"] = "nn64_union_local_cagra31";
    proof["owner_seconds_scope"] = "local_walk_and_joint_rerank";
  }
  proof["device_owner_rerank_rows"] = local;
  proof["owner_remote_full_batch_threads"] = use_blocks ?
    faissr::owner_remote_threads(index.batch) : 0;
  proof["device_owner_remote_tuned_rows"] = block_rows;
  proof["device_cagra_search_seconds"] = remote_s;
  proof["device_owner_rerank_seconds"] = local_s;
  proof["device_owner_id_upload_bytes"] = id_bytes;
  if (groups > 1) {
    proof["device_owner_first"] = owner_first;
    proof["device_remote_first"] = remote_first;
    proof["group_elapsed_seconds"] = group_s;
  }
  return timing;
}
#endif

struct CagraGraphView {
  DLManagedTensor graph{};
  CagraGraphView() = default;
  CagraGraphView(const CagraGraphView&) = delete;
  CagraGraphView& operator=(const CagraGraphView&) = delete;
  ~CagraGraphView() {
    if (graph.deleter) graph.deleter(&graph);
  }
};

// The original FP32 input has no row padding. Copy that input and the final
// pruned graph, never the builder's intermediate NN-descent workspace.
FileCagraOwner copy_cagra_index(const FileCagraIndex& source,
    int device, int degree) {
  cuda_check(cudaSetDevice(source.device), "cudaSetDevice(CAGRA source)");
  CagraGraphView view;
  CagraArrays::view(source.index.get(), &view.graph);
  const auto& g = view.graph.dl_tensor;
  if (!g.data || g.ndim != 2 || !g.shape || g.shape[0] != source.n ||
      g.shape[1] != degree || g.device.device_type != kDLCUDA ||
      g.dtype.code != kDLUInt || g.dtype.bits != 32 || g.dtype.lanes != 1 ||
      (g.strides && (g.strides[0] != degree || g.strides[1] != 1))) {
    throw std::runtime_error("Invalid cuVS graph view for CAGRA replication");
  }
  cuda_check(cudaSetDevice(device), "cudaSetDevice(CAGRA destination)");
  FileCagraOwner replica(new FileCagraIndex(source.n, source.p, source.k,
    source.capacity, device));
  const auto bytes = static_cast<std::size_t>(source.n) * degree * sizeof(uint32_t);
  const auto res = replica->resources.get();
  replica->replica_graph.reset(res, bytes);
  cudaStream_t stream = nullptr;
  cuvs_check(cuvsStreamGet(res, &stream), "cuvsStreamGet(CAGRA replica)");
  const auto copy = [&](void* dest, const void* src, std::size_t size) {
    if (source.device == device) {
      cuda_check(cudaMemcpyAsync(dest, src, size, cudaMemcpyDeviceToDevice, stream),
        "cudaMemcpyAsync(CAGRA local clone)");
    } else {
      cuda_check(cudaMemcpyPeerAsync(dest, device, src, source.device, size,
        stream), "cudaMemcpyPeerAsync(CAGRA replica)");
    }
  };
  copy(replica->dataset.get(), source.dataset.get(),
       static_cast<std::size_t>(source.n) * source.p * sizeof(float));
  copy(replica->replica_graph.get(),
       static_cast<const char*>(g.data) + g.byte_offset, bytes);
  cuda_check(cudaStreamSynchronize(stream), "CAGRA replica copy");
  int64_t data_shape[] = {source.n, source.p};
  int64_t graph_shape[] = {source.n, degree};
  auto data = make_tensor(replica->dataset.get(), data_shape, 2,
    kDLCUDA, kDLFloat, 32);
  auto graph = make_tensor(replica->replica_graph.get(), graph_shape, 2,
    kDLCUDA, kDLUInt, 32);
  data.dl_tensor.device.device_id = graph.dl_tensor.device.device_id = device;
  CagraArrays::restore(res, &graph, &data, replica->index.get());
  cuda_check(cudaStreamSynchronize(stream), "CAGRA replica import");
  replica->search.get()->search_width = source.search.get()->search_width;
  replica->search.get()->itopk_size = source.search.get()->itopk_size;
  replica->memory_limit = source.memory_limit;
  replica->device_bytes_estimate = source.device_bytes_estimate;
  return replica;
}

struct CagraDeviceGuard {
  int previous = -1;
  CagraDeviceGuard() { cuda_check(cudaGetDevice(&previous), "cudaGetDevice"); }
  ~CagraDeviceGuard() { cudaSetDevice(previous); }
};

#ifdef FAISSR_CAGRA_OWNER_2606
// Scan only the two original owners, even if the tile was searched against
// replicas. Their disjoint rank counts cover every reference exactly once.
static void scan_owner_keys(const FileCagraMultiIndex& group,
    const ResidentCagraSource& src, const faissr::merged_check::Audit& a,
    int k, faissr::merged_check::Hist (&hist)[2]) {
  namespace guard = faissr::merged_check;
  int first=0;
  for(int side=0;side<2;++side) {
    const auto& h=*group.builds.at(side).index;
    if(h.p!=src.p || h.n<=0 || h.n>src.n-first ||
       group.shards.at(side).first!=first || group.shards[side].rows!=h.n ||
       h.capacity!=4096 || !h.dataset.get() || !h.owner_tile.get())
      throw std::logic_error("Incomplete reference in merged CAGRA check");
    // The synchronous tile has finished, or all search teams have joined.
    // Reuse the 64*4096-ID upload buffer for the smaller exact rank scan.
    static_assert(sizeof(guard::Audit)+sizeof(guard::Hist) <= 64*4096*4);
    cuda_check(cudaSetDevice(h.device),"Select CAGRA reference owner");
    guard::scan(static_cast<const float*>(h.dataset.get()),first,h.n,h.p,
                k,a,hist[side],h.owner_tile.get());
    if(hist[side].bad) throw std::runtime_error("Invalid CAGRA exact scan");
    first+=h.n;
  }
  if(first!=src.n) throw std::logic_error("Partial CAGRA reference");
}

static std::mt19937_64 owner_draws() {
  Rcpp::RNGScope rng;
  const auto fresh=[] { return static_cast<unsigned>(R_unif_index(1073741824.)); };
  std::seed_seq seed{fresh(),fresh(),fresh(),fresh()};
  return std::mt19937_64(seed);
}

struct OwnerPlan {
  faissr::owner_pilot::Width chosen;
  List arms;
  std::vector<int> first, rows, sampled, group;
  double bytes=0., seconds=0.;
  List receipt() const {
    return List::create(Rcpp::Named("block_first")=first,
      Rcpp::Named("block_rows")=rows, Rcpp::Named("block_groups")=group,
      Rcpp::Named("sampled_rows")=sampled, Rcpp::Named("arms")=arms,
      Rcpp::Named("seconds")=seconds,Rcpp::Named("explicit_transfer_bytes")=bytes,
      Rcpp::Named("scope")="clustered_selection_only",
      Rcpp::Named("receipt_version")=1);
  }
};

// Run real query tiles with the same local reranking, remote search, batch
// geometry and replica assignment as the subsequent full search. Overwrite
// only their ID slots here. The full fit replaces all output slots.
static OwnerPlan plan_owner_search(FileCagraMultiIndex& index,
    const ResidentCagraSource& src, int* ids, int workers, double target,
    bool strongest_only=false) {
  namespace pilot=faissr::owner_pilot;
  namespace guard=faissr::merged_check;
  CagraDeviceGuard restore;
  const auto started=CagraClock::now();
  const int ranks=int(index.builds.size()), cut=src.n-src.n/2;
  if((ranks!=2 && ranks!=4 && ranks!=8) || index.shards.size()!=2 ||
     index.shards[0].first!=0 || index.shards[0].rows!=cut ||
     index.shards[1].first!=cut || index.shards[1].rows!=src.n-cut ||
     index.k!=guard::K || !ids || !owner_remote_blocks(index,src,8,true))
    throw std::logic_error("Invalid CAGRA owner pilot profile");
  auto gen=owner_draws();
  const auto tiles=pilot::blocks(src.n,ranks/2,index.batch,gen);
  OwnerPlan result;
  // A small problem gets one conservative search and the same final check.
  if(tiles.empty()) {
    result.seconds=cagra_elapsed(started);
    return result;
  }
  const int threads=std::min(guard::B,faissr::CagraBuildTeam::available(workers));
  auto width=pilot::Width::initial(strongest_only);
  std::vector<float> staging;
  std::vector<faissr::CagraBatch> pair(2);
  std::vector<faissr::CagraSearchWorker> lanes(ranks);
  int queries=0;
  for(const auto& t:tiles) {
    result.first.push_back(t.first+1);
    result.group.push_back(t.group+1);
    result.rows.push_back(t.rows);
    for(int q:t.draw) result.sampled.push_back(q+1);
    queries+=t.rows;
  }
  const double bytes=faissr::owner_search_bytes(src.p,queries,queries).total() +
    2.*tiles.size()*(sizeof(guard::Audit)+sizeof(guard::Hist));
  for(;;) {
    const auto then=CagraClock::now();
    pilot::Summary stats;
    // Retain bounded per-row evidence for independent replay of the log
    // margin and owner selection. Fold totals alone lose this information.
    std::vector<int> hits, miss_lo, miss_hi;
    hits.reserve(tiles.size()*guard::B);
    miss_lo.reserve(tiles.size()*guard::B);
    miss_hi.reserve(tiles.size()*guard::B);
    for(const auto& t:tiles) {
      Rcpp::checkUserInterrupt();
      const float* input;
      if(src.row_major) input=src.float_data+std::size_t(t.first)*src.p;
      else {
        staging.resize(std::size_t(t.rows)*src.p);
        src.pack(t.first,t.rows,staging.data());
        input=staging.data();
      }
      pilot::search_pair(lanes,t.group,[&](int side,int rank) {
        auto& h=*index.builds.at(rank).index;
        double done=0.;
        try {
          owner_walk(index,h,side,t.side,t.first-index.shards[t.side].first,
                     t.rows,input,pair[side],width,done);
        } catch(const std::exception& ex) {
          throw std::runtime_error("CAGRA pilot device " + std::to_string(h.device) +
            (side==t.side ? " local" : " remote") +
            ", rows " + std::to_string(t.rows) +
            ", queue " + std::to_string(side==t.side ? width.local : width.remote) +
            ", block " + std::to_string(faissr::owner_remote_threads(t.rows)) +
            ": " + ex.what());
        }
        if(done!=(side==t.side ? 0 : t.rows) ||
           pair[side].ids.size()!=31ULL*t.rows ||
           pair[side].distances.size()!=pair[side].ids.size())
          throw std::logic_error("Incomplete CAGRA pilot tile");
      });
      faissr::merge_cagra_rows(nullptr,pair,index.shards,t.first,t.rows,
        guard::K,src.n,t.first,[&](std::size_t slot,int id,float){ids[slot]=id;});
      guard::Audit a{};
      int z=0;
      auto draw=[&]{return t.draw.at(z++);};
      guard::prepare(a,src,ids,guard::K,threads,draw);
      guard::Hist h[2]{};
      scan_owner_keys(index,src,a,guard::K,h);
      for(int r=0;r<guard::B;r++) {
        const auto v=pilot::split(a,h[0],h[1],r,src.n,cut);
        stats.add(v);
        hits.push_back(v.hits);
        miss_lo.push_back(v.local_miss_min);
        miss_hi.push_back(v.local_miss_max);
      }
    }
    const bool ready=stats.ready(target);
    const double mean=double(stats.hits[0]+stats.hits[1])/(stats.rows*guard::K);
    result.bytes+=bytes;
    result.arms.push_back(List::create(
      Rcpp::Named("local_queue")=width.local,Rcpp::Named("remote_queue")=width.remote,
      Rcpp::Named("queries_per_owner_role")=queries,
      Rcpp::Named("rows")=stats.rows,Rcpp::Named("mean_recall")=mean,
      Rcpp::Named("row_hits")=hits,
      Rcpp::Named("row_local_min")=miss_lo,Rcpp::Named("row_local_max")=miss_hi,
      Rcpp::Named("fold_hits")=Rcpp::IntegerVector::create(stats.hits[0],stats.hits[1]),
      Rcpp::Named("local_misses")=Rcpp::IntegerVector::create(stats.local_min,stats.local_max),
      Rcpp::Named("remote_misses")=Rcpp::IntegerVector::create(stats.remote_min,stats.remote_max),
      Rcpp::Named("zero_hits")=stats.zero,Rcpp::Named("ready")=ready,
      Rcpp::Named("explicit_transfer_bytes")=bytes,Rcpp::Named("seconds")=cagra_elapsed(then)));
    if(ready) break;
    if(width.strongest())
      Rcpp::stop("CAGRA merged pilot failed at maximum effort (mean %.6f, target %.6f, %d rows, %d settings). Review index construction before full search.",
                 mean,target,stats.rows,int(result.arms.size()));
    width=pilot::Width{};
  }
  result.chosen=width;
  result.seconds=cagra_elapsed(started);
  return result;
}

// Check the frozen, merged result on both original reference owners. A
// replica would count the same references twice. This is deliberately
// outside the construction checks, which never observe the opposite side.
static faissr::merged_check::Report check_merged_owner_rows(
    const FileCagraMultiIndex& group,const ResidentCagraSource& src,
    const int* ids,int k,int workers,double target) {
  namespace guard=faissr::merged_check;
  if(group.shards.size()!=2 || group.builds.size()<2)
    throw std::logic_error("Missing CAGRA owners for merged check");
  CagraDeviceGuard restore;
  // Take a fixed number of draws from R on the calling thread after the
  // graph is frozen. With set.seed(), a given fit can replay the check.
  // Retain the actual one-based rows as well (stdlib distributions vary).
  auto gen=owner_draws();
  std::uniform_int_distribution<int> pick(0,src.n-1);
  auto draw=[&]{return pick(gen);};
  const int threads=std::min(guard::B,faissr::CagraBuildTeam::available(workers));
  guard::Report decision;
  for(;;) {
    Rcpp::checkUserInterrupt();
    guard::Audit a{};
    guard::prepare(a,src,ids,k,threads,draw);
    decision.record(a);
    guard::Hist hist[2]{}, bins{};
    scan_owner_keys(group,src,a,k,hist);
    for(int r=0;r<guard::B;++r) for(int j=0;j<k;++j)
      bins.bins[r][j]=hist[0].bins[r][j]+hist[1].bins[r][j];
    if(decision.consume(bins,src.n,k,target,faissr::owner_pilot::graph_risk))
      return decision;
  }
}

// Both full attempts, if needed, must pay for a fresh independent merged
// check on the frozen result. Reject an unverified graph, even on retry.
template<class Write>
static CagraSearchTiming checked_owner_search(FileCagraMultiIndex& index,
    const ResidentCagraSource& source, int* ids, int workers, double target,
    bool overlap, Write write, List& receipt, List& admission, double per_search) {
  namespace guard=faissr::merged_check;
  namespace pilot=faissr::owner_pilot;
  const OwnerPlan plan=plan_owner_search(index,source,ids,workers,target);
  OwnerPlan retry_plan;
  auto width=plan.chosen;
  CagraSearchTiming timing(index.builds.size());
  timing.search=plan.seconds;
  List attempts;
  double check_bytes=0.;
  for(int attempt=1;attempt<=2;attempt++) {
    List one;
    const auto full=paired_search(index,source,overlap,write,one,per_search,8,true,width);
    timing.read+=full.read;
    timing.search+=full.search;
    timing.merge+=full.merge;
    timing.overlap+=full.overlap;
    const auto begin=CagraClock::now();
    const auto sample=check_merged_owner_rows(index,source,ids,guard::K,workers,target);
    const double elapsed=cagra_elapsed(begin);
    timing.search+=elapsed;
    const auto batches=sample.rows/guard::B;
    const double up=2.*batches*sizeof(guard::Audit), down=2.*batches*sizeof(guard::Hist);
    check_bytes+=up+down;
    const double mean=double(sample.hits)/(sample.rows*guard::K);
    List report=List::create(
      Rcpp::Named("rows")=sample.rows, Rcpp::Named("mean_recall")=mean,
      Rcpp::Named("target")=target, Rcpp::Named("risk")=pilot::graph_risk,
      Rcpp::Named("accepted")=sample.pass, Rcpp::Named("seconds")=elapsed,
      Rcpp::Named("query_upload_bytes")=up, Rcpp::Named("rank_download_bytes")=down,
      Rcpp::Named("stop_reason")=sample.reason(),
      Rcpp::Named("row_ids")=sample.queries,
      Rcpp::Named("row_hits")=Rcpp::IntegerVector(
        sample.row_hits.begin(),sample.row_hits.begin()+sample.rows));
    one["frozen_graph_check"]=report;
    attempts.push_back(one);
    if(sample.pass) {
      const double pilot_bytes=plan.bytes+retry_plan.bytes;
      const double bytes=attempt*per_search+check_bytes+pilot_bytes;
      admission["query_and_result_bytes_per_attempt"]=per_search;
      admission["query_and_result_bytes_upper_bound"]=bytes;
      // Do not insert attempts back into the same R object as its last item.
      receipt=Rcpp::clone(one);
      receipt["owner_pilot"]=plan.receipt();
      if(attempt>1) receipt["retry_pilot"]=retry_plan.receipt();
      receipt["owner_attempts"]=attempts;
      receipt["returned_graph_check"]="independent_merged_passed";
      receipt["attempt_scope"]="final_search_only";
      receipt["all_attempts"]=List::create(
        Rcpp::Named("searches")=attempt,
        Rcpp::Named("query_read_seconds")=timing.read,
        Rcpp::Named("search_seconds_including_check")=timing.search,
        Rcpp::Named("merge_seconds")=timing.merge,
        Rcpp::Named("query_and_merge_overlap_seconds")=timing.overlap,
        Rcpp::Named("search_bytes_including_owner_ids")=attempt*per_search,
        Rcpp::Named("check_bytes")=check_bytes,
        Rcpp::Named("pilot_bytes")=pilot_bytes,
        Rcpp::Named("explicit_transfer_bytes")=bytes);
      return timing;
    }
    if(width.strongest())
      Rcpp::stop("CAGRA final merged check failed at maximum effort (mean %.6f, target %.6f, %d rows, %d searches). Review index construction.",
                 mean,target,sample.rows,attempt);
    Rcpp::checkUserInterrupt();
    // A failed frozen check is evidence against the chosen search. Before
    // committing to another complete graph, test the maximum effort too.
    retry_plan=plan_owner_search(index,source,ids,workers,target,true);
    timing.search+=retry_plan.seconds;
    width=retry_plan.chosen;
  }
  throw std::logic_error("Unexpected CAGRA retry limit");
}
#endif

faissr::CagraHardware resident_cagra_hardware(const std::vector<int>& devices) {
  CagraDeviceGuard guard;
  int visible = 0;
  cuda_check(cudaGetDeviceCount(&visible), "cudaGetDeviceCount");
  if (devices.size() < 2 || devices.front() < 0 || devices.back() >= visible ||
      std::adjacent_find(devices.begin(), devices.end()) != devices.end()) {
    Rcpp::stop("Resident CAGRA requires distinct visible CUDA devices");
  }
  faissr::CagraHardware hw;
  hw.min_sm_ghz = std::numeric_limits<double>::max();
  for (int device : devices) {
    cuda_check(cudaSetDevice(device), "cudaSetDevice(CAGRA admission)");
    std::size_t available = 0, total = 0;
    cuda_check(cudaMemGetInfo(&available, &total), "cudaMemGetInfo");
    hw.free.push_back(static_cast<double>(available));
    int sm = 0, khz = 0;
    cuda_check(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount,
      device), "cudaDeviceGetAttribute(CAGRA multiprocessors)");
    cuda_check(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device),
      "cudaDeviceGetAttribute(CAGRA clock)");
    hw.min_sm_ghz = std::min(hw.min_sm_ghz, double(sm) * khz / 1.e6);
  }
  if (CagraArrays::available) {
    // Inspect only the links actually used by the copy tree and paired groups.
    const auto peer = [&](std::size_t src, std::size_t dst) {
      int supported = 0;
      cuda_check(cudaDeviceCanAccessPeer(&supported, devices[dst], devices[src]),
        "cudaDeviceCanAccessPeer(CAGRA)");
      return supported != 0;
    };
    hw.replica_peer = true;
    for (std::size_t ready = 1; ready < devices.size(); ready *= 2) {
      for (auto i = ready; i < std::min(2 * ready, devices.size()); ++i)
        hw.replica_peer &= peer(i - ready, i);
    }
    if (devices.size() >= 4 && devices.size() % 2 == 0) {
      hw.hybrid_peer = true;
      const auto half = devices.size() / 2;
      for (std::size_t i = 0; i < half; ++i)
        hw.hybrid_peer &= peer(i, half + i);
    }
  }
  return hw;
}

List cagra_distribution_receipt(const std::string& policy,
    const faissr::CagraPlan& plan, const faissr::CagraHardware& hw) {
  const auto available = [](double v) { return v > 0 ? v : NA_REAL; };
  return List::create(
    Rcpp::Named("requested") = policy,
    Rcpp::Named("selected") = plan.selected,
    Rcpp::Named("reference_shards") = plan.shards,
    Rcpp::Named("query_groups") = plan.groups,
    Rcpp::Named("host_workspace_bytes") = plan.host,
    Rcpp::Named("max_device_bytes_estimate") = plan.device,
    Rcpp::Named("min_device_budget_bytes") = plan.device_available,
    Rcpp::Named("min_sm_ghz") = available(hw.min_sm_ghz),
    Rcpp::Named("hybrid_peer_access") = hw.hybrid_peer,
    Rcpp::Named("replica_peer_access") = hw.replica_peer,
    Rcpp::Named("query_and_result_bytes_upper_bound") = plan.query_bytes,
    Rcpp::Named("index_copy_bytes_estimate") = plan.copy_bytes,
    Rcpp::Named("relative_work") = Rcpp::NumericVector::create(
      Rcpp::Named("sharded") = available(plan.sharded_score),
      Rcpp::Named("hybrid") = available(plan.hybrid_score),
      Rcpp::Named("replicated") = available(plan.replicated_score)));
}

// Double the number of sources at each step, so the first GPU need not send
// all the replicas over its own link. Join each round before reusing its data.
void broadcast_cagra_index(std::vector<FileCagraOwner>& indexes,
    const std::vector<int>& devices, int degree) {
  for (std::size_t ready = 1; ready < devices.size(); ready *= 2) {
    std::vector<std::future<FileCagraOwner>> copies;
    for (auto i = ready; i < std::min(2 * ready, devices.size()); ++i) {
      copies.push_back(std::async(std::launch::async, [&, i, ready] {
        return copy_cagra_index(*indexes[i - ready], devices[i], degree);
      }));
    }
    for (std::size_t i = 0; i < copies.size(); ++i) {
      indexes[ready + i] = take_cagra_result(copies[i]);
    }
  }
}

struct CagraQueryTiming {
  double search = 0;
  double assembly = 0;
  int rows = 0;
};

template <typename Write>
CagraQueryTiming search_cagra_range(FileCagraIndex& index,
    faissr::CagraShard range, const std::atomic<bool>& cancel,
    faissr::CagraAssemblySlots& slots, Write write) {
  cuda_check(cudaSetDevice(index.device), "cudaSetDevice(CAGRA search)");
  CagraQueryTiming timing;
  std::vector<faissr::CagraBatch> batch(1);
  const std::vector<faissr::CagraShard> reference{{0, index.n}};
  auto* data = static_cast<float*>(index.dataset.get());
  while (timing.rows < range.rows && !cancel.load(std::memory_order_relaxed)) {
    const int first = range.first + timing.rows;
    const int rows = std::min(index.capacity, range.rows - timing.rows);
    auto started = CagraClock::now();
    batch.front() = search_file_cagra_index(index,
      data + static_cast<std::size_t>(first) * index.p, rows,
      std::move(batch.front()));
    timing.search += cagra_elapsed(started);
    started = CagraClock::now();
    std::lock_guard<faissr::CagraAssemblySlots> permit(slots);
    if (cancel.load(std::memory_order_relaxed)) break;
    // Keep self exclusion, duplicate suppression and (distance, ID) ties
    // identical to the sharded writer, with just one global-ID list per row.
    faissr::merge_cagra_candidates(batch, reference, first, rows, index.k,
      index.n, first, write);
    timing.assembly += cagra_elapsed(started);
    timing.rows += rows;
  }
  return timing;
}

List cuvs_replicated_cagra_self(const ResidentCagraSource& source,
    const std::vector<int>& devices, const std::vector<double>& free,
    int k, int width, int queue, bool nn_descent, int degree, int intermediate,
    int batch, double workspace, bool float_output, double result_bytes,
    int assembly_workers) {
  CagraDeviceGuard guard;
  const int n = source.n, p = source.p, ranks = static_cast<int>(devices.size());
  assembly_workers = std::min(assembly_workers, ranks);
  faissr::CagraAssemblySlots slots(assembly_workers);
  const int niter = nn_descent ? cagra_nn_descent_iterations() : 0;
  cuda_check(cudaSetDevice(devices.front()), "cudaSetDevice(CAGRA build)");
  const auto started = CagraClock::now();
  auto build = build_file_cagra(n, p, k, batch, workspace, width, queue, niter,
    degree, intermediate, [&](int first, int count, float* staging) {
      source.read(first, count, staging);
    }, true);
  std::vector<FileCagraOwner> indexes(ranks);
  indexes.front() = std::move(build.index);
  const auto copying = CagraClock::now();
  broadcast_cagra_index(indexes, devices, degree);
  const auto replication = cagra_elapsed(copying);
  const auto build_time = cagra_elapsed(started);

  IntegerMatrix ids(Rcpp::no_init(n, k)), packed;
  NumericMatrix distances;
  if (float_output) packed = IntegerMatrix(Rcpp::no_init(n, k));
  else distances = NumericMatrix(Rcpp::no_init(n, k));
  int* neighbor_data = ids.begin();
  int* float_data = float_output ? packed.begin() : nullptr;
  double* numeric_data = float_output ? nullptr : distances.begin();
  const auto write = [=](std::size_t slot, int id, float squared) {
    neighbor_data[slot] = id;
    set_distance_value(numeric_data, float_data, slot, squared, false,
      float_output);
  };

  std::vector<int> rows(ranks);
  std::vector<double> search(ranks), assembly(ranks);
  std::atomic<bool> cancel{false};
  std::vector<std::future<CagraQueryTiming>> tasks;
  const auto searching = CagraClock::now();
  int critical = 0;
  try {
    for (int rank = 0; rank < ranks; ++rank) {
      tasks.push_back(std::async(std::launch::async, [&, rank] {
        try {
          return search_cagra_range(*indexes[rank],
            faissr::cagra_query_range(n, batch, ranks, rank), cancel, slots,
            write);
        } catch (...) {
          cancel.store(true);
          throw;
        }
      }));
    }
    for (int rank = 0; rank < ranks; ++rank) {
      const auto timing = take_cagra_result(tasks[rank]);
      rows[rank] = timing.rows;
      search[rank] = timing.search;
      assembly[rank] = timing.assembly;
      if (search[rank] + assembly[rank] > search[critical] + assembly[critical])
        critical = rank;
    }
  } catch (...) {
    cancel.store(true);
    // std::async futures join before the R-owned output storage is released.
    throw;
  }
  const auto total = cagra_elapsed(searching);
  indexes.clear();
  Rcpp::RObject distance_output(float_output ?
    make_float32_distance_matrix(packed) : static_cast<SEXP>(distances));
  List out = List::create(Rcpp::Named("indices") = ids,
    Rcpp::Named("distances") = distance_output,
    Rcpp::Named("backend_used") = "cuda_cuvs_multi_cagra",
    Rcpp::Named("devices") = devices,
    Rcpp::Named("device_ids") = devices,
    Rcpp::Named("distribution") = "replicated",
    Rcpp::Named("merge") = "none",
    Rcpp::Named("exact") = false);
  out["index_build_count"] = 1;
  out["nn_descent_niter"] = nn_descent ? niter : NA_INTEGER;
  out["graph_degree"] = degree;
  out["intermediate_graph_degree"] = intermediate;
  out["reference_bytes"] = build.capacity.reference_bytes;
  out["host_workspace_required_bytes"] = faissr::cagra_host_workspace(n, p, k);
  out["device_reference_rows"] = Rcpp::IntegerVector(ranks, n);
  out["device_bytes_estimate"] = Rcpp::NumericVector(ranks, build.capacity.device_bytes);
  out["device_free_bytes_at_build"] = free;
  out["query_batch_rows"] = batch;
  out["search_batch_size"] = batch;
  out["build_seconds"] = build.build_seconds;
  out["source_read_and_upload_seconds"] = build.upload_seconds;
  out["index_replication_seconds"] = replication;
  out["replication_bytes"] = 4.0 * n * (double(p) + degree) * (ranks - 1);
  out["build_and_upload_seconds"] = build_time;
  out["index_build_seconds"] = build_time;
  out["query_merge_overlap_enabled"] = false;
  out["query_search_and_merge_seconds"] = total;
  out["graph_assembly_seconds"] = assembly[critical];
  out["search_seconds"] = search[critical];
  out["search_timing"] = List::create(
    Rcpp::Named("query_read_seconds") = 0.0,
    Rcpp::Named("search_seconds") = search[critical],
    Rcpp::Named("merge_seconds") = 0.0,
    Rcpp::Named("merge_cpu_workers") = 0,
    Rcpp::Named("assembly_cpu_worker_limit") = assembly_workers,
    Rcpp::Named("device_query_rows") = rows,
    Rcpp::Named("device_query_seconds") = search,
    Rcpp::Named("device_assembly_seconds") = assembly);
  List transfers = out["search_timing"];
  std::vector<double> downloaded(ranks);
  for (int rank = 0; rank < ranks; ++rank)
    downloaded[rank] = 12.0 * rows[rank] * (k + 1.0);
  transfers["device_query_upload_bytes"] = Rcpp::NumericVector(ranks, 0.0);
  transfers["device_candidate_download_bytes"] = downloaded;
  out["search_timing"] = transfers;
  out["input_bytes"] = source.bytes();
  out["output_bytes"] = result_bytes;
  out["full_host_input_copy"] = false;
  tag_float_distance_output(out, float_output);
  return out;
}

// Clone only the finished indexes. A device in the second group is paired
// with the device owning the same global reference interval in the first.
std::unique_ptr<FileCagraMultiIndex> copy_cagra_group(
    FileCagraMultiIndex& primary, const std::vector<int>& devices,
    const std::vector<double>& free, int degree, double headroom, List& out) {
  const int count = static_cast<int>(primary.shards.size());
  auto second = std::make_unique<FileCagraMultiIndex>();
  second->rows = primary.rows;
  second->features = primary.features;
  second->k = primary.k;
  second->batch = primary.batch;
  second->merge_workers = primary.merge_workers;
  second->merge_headroom = primary.merge_headroom = headroom / 2;
  second->shards = primary.shards;
  const auto started = CagraClock::now();
  std::vector<std::future<FileCagraOwner>> copies;
  for (int i = 0; i < count; ++i) {
    copies.push_back(std::async(std::launch::async, [&, i] {
      return copy_cagra_index(*primary.builds[i].index, devices[count + i],
                              degree);
    }));
  }
  for (int i = 0; i < count; ++i) {
    second->builds.push_back({take_cagra_result(copies[i]),
      primary.builds[i].capacity, free[count + i], 0.0, 0.0});
  }
  const double copy_seconds = cagra_elapsed(started);
  std::vector<double> memory, build, upload;
  std::vector<int> rows;
  for (auto* group : {&primary, second.get()}) {
    for (const auto& item : group->builds) {
      memory.push_back(item.capacity.device_bytes +
                       4.0 * primary.batch * primary.features);
      build.push_back(item.build_seconds);
      upload.push_back(item.upload_seconds);
      rows.push_back(item.index->n);
    }
  }
  out["device_ids"] = devices;
  out["replica_groups"] = 2;
  out["shard_rows"] = rows;
  out["device_reference_rows"] = rows;
  out["device_bytes_estimate"] = memory;
  out["device_free_bytes_at_build"] = free;
  out["build_timing"] = List::create(
    Rcpp::Named("device_build_seconds") = build,
    Rcpp::Named("device_upload_seconds") = upload);
  out["index_replication_seconds"] = copy_seconds;
  out["replication_bytes"] = 4.0 * primary.rows * (double(primary.features) + degree);
  out["build_and_upload_seconds"] =
    Rcpp::as<double>(out["build_and_upload_seconds"]) + copy_seconds;
  return second;
}

template<class Search>
CagraSearchTiming search_hybrid_cagra(FileCagraMultiIndex& primary,
    FileCagraMultiIndex& second, int workers, const Search& search,
    List& receipt) {
  const int n = primary.rows, batch = primary.batch;
  CagraHybridDispatch dispatch(workers / primary.merge_workers);
  const auto run = [&](FileCagraMultiIndex& group, int rank) {
    try {
      return search(group, faissr::cagra_query_range(n, batch, 2, rank),
                    &dispatch);
    } catch (...) {
      dispatch.cancel.store(true);
      throw;
    }
  };
  std::future<CagraSearchTiming> first, last;
  CagraSearchTiming a(0), b(0);
  try {
    first = std::async(std::launch::async, run, std::ref(primary), 0);
    last = std::async(std::launch::async, run, std::ref(second), 1);
    a = take_cagra_result(first);
    b = take_cagra_result(last);
  } catch (...) {
    dispatch.cancel.store(true);
    // Destroying async futures waits before either output or index is freed.
    throw;
  }
  if (a.rows != faissr::cagra_query_range(n, batch, 2, 0).rows ||
      a.rows + b.rows != n)
    throw std::runtime_error("Incomplete hybrid CAGRA query ranges");
  const auto elapsed = [](const CagraSearchTiming& t) {
    return t.read + t.search + t.merge - t.overlap;
  };
  const auto& critical = elapsed(a) >= elapsed(b) ? a : b;
  receipt = critical.receipt();
  const int count = static_cast<int>(primary.shards.size());
  std::vector<int> rows(count, static_cast<int>(a.rows)), begin(count, 1);
  rows.resize(2 * count, static_cast<int>(b.rows));
  begin.resize(2 * count, 1 + static_cast<int>(a.rows));
  a.device_seconds.insert(a.device_seconds.end(),
    b.device_seconds.begin(), b.device_seconds.end());
  receipt["device_query_rows"] = rows;
  receipt["device_query_first"] = begin;
  receipt["device_query_seconds"] = a.device_seconds;
  a.query_bytes.insert(a.query_bytes.end(), b.query_bytes.begin(), b.query_bytes.end());
  a.candidate_bytes.insert(a.candidate_bytes.end(),
    b.candidate_bytes.begin(), b.candidate_bytes.end());
  receipt["device_query_upload_bytes"] = a.query_bytes;
  receipt["device_candidate_download_bytes"] = a.candidate_bytes;
  receipt["assembly_cpu_worker_limit"] = workers;
  receipt["group_merge_seconds"] =
    Rcpp::NumericVector::create(a.merge, b.merge);
  receipt["group_search_seconds"] =
    Rcpp::NumericVector::create(a.search, b.search);
  receipt["merge_cpu_workers"] = std::min(workers, a.merge_workers + b.merge_workers);
  return critical;
}

List cuvs_multi_cagra_self_impl(SEXP data, const std::vector<int>& devices,
    int k, int width, int queue, bool nn_descent, int degree,
    int intermediate, int batch, int merge_workers, bool overlap_merge,
    double memory_limit, const std::string& output,
    const std::string& distribution, int assembly_workers, double device_limit,
    double target_recall, bool paired_ranges) {
  using Clock = std::chrono::steady_clock;
  const auto source = resident_cagra_source(data);
  const int n = source.n, p = source.p;
  if (k < 1 || k >= n || batch < 1 ||
      batch > faissr::cagra_max_batch_rows) {
    Rcpp::stop("Invalid resident multi-device CUDA CAGRA dimensions");
  }
  faissr::matrix_element_count(n, k);
  const bool float_output = wants_float_distance_storage(output);
  const double result_bytes = (float_output ? 8.0 : 12.0) * n * k;
  const double reserved = source.bytes() + result_bytes;
  if (!std::isfinite(memory_limit) || memory_limit <= reserved) {
    Rcpp::stop("Resident multi-device CUDA CAGRA input and output exceed memory_limit");
  }

  const auto hardware = resident_cagra_hardware(devices);
  const auto& free = hardware.free;
  const faissr::CagraWork work{n, p, k, batch, degree, intermediate, width, queue,
    nn_descent ? cagra_nn_descent_iterations() : 0, merge_workers,
    assembly_workers, memory_limit - reserved, device_limit};
  auto plan = faissr::cagra_distribution_plan(distribution,
    CagraArrays::available, work, hardware);
  const double placement_score = plan.score;
  const double placement_bytes = plan.query_bytes;
#ifdef FAISSR_CAGRA_OWNER_2606
  const bool mirrored = paired_ranges && faissr::owner_mirrors(plan, work,
    CagraArrays::available, distribution == "auto", target_recall);
  const bool reuse = mirrored || faissr::owner_admit(plan, work,
    CagraArrays::available,
    distribution == "auto", target_recall);
#else
  constexpr bool mirrored = false, reuse = false;
#endif
  auto admission = cagra_distribution_receipt(distribution, plan, hardware);
  if (mirrored) {
    admission["placement_before_owner_reuse"] = List::create(
      Rcpp::Named("sharded_relative_work") = placement_score,
      Rcpp::Named("query_and_result_bytes_upper_bound") = placement_bytes);
    admission["owner_query_layout"] = "paired_ranges_v1";
    admission["mirror_source"] = "resident_features_and_pruned_host_graph";
    admission["relative_work_scope"] = "placement_before_owner_mirrors";
  }
  if (std::isfinite(target_recall)) {
    admission["target_recall"] = target_recall;
    admission["owner_reuse"] = reuse;
  }
  if (plan.selected == "replicated") {
    List out = cuvs_replicated_cagra_self(source, devices, free, k, width, queue,
      nn_descent, degree, intermediate, batch, memory_limit - reserved,
      float_output, result_bytes, assembly_workers);
    out["host_workspace_required_bytes"] = plan.host;
    out["distribution_plan"] = admission;
    return out;
  }
  bool fuse = false;
#ifdef FAISSR_CAGRA_OWNER_2606
  const char* effort = std::getenv("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER");
  bool forced = effort && *effort;
  for (const auto* key : {"faissR.cuvs_cagra_resident_search",
       "faissR.cuvs_cagra_profile", "faissR.cuvs_search_width",
       "faissR.cuvs_itopk_size"})
    if (Rf_GetOption1(Rf_install(key)) != R_NilValue) forced = true;
  fuse = faissr::owner_union_trial(reuse, int(devices.size()),
    work.niter, forced) && owner_short_walk_available(source, devices, work);
#endif
  if (fuse) {
    admission["owner_base_niter"] = work.niter;
    admission["owner_effective_niter"] = 8;
    admission["owner_selection"] = "nn64_union_local_cagra31";
  }
  const bool hybrid = plan.selected == "hybrid";
  const std::vector<int> builders(devices.begin(), devices.begin() + plan.shards);
  merge_workers = plan.workers;
  std::vector<FileCagraOwner>* prepared = nullptr;
#ifdef FAISSR_CAGRA_OWNER_2606
  CagraInitialOwners staged;
  if (mirrored && devices.size() == 8 && !source.row_major &&
      faissr::CagraBuildTeam::available(assembly_workers) >= 8) {
    stage_owner_features(staged, source, devices, work, plan);
    prepared = &staged.devices;
  }
#endif
  List built = build_cagra_group(n, p, k, batch,
    {work.host_budget, reuse ? device_limit : work.host_budget}, width, queue,
    nn_descent, degree, intermediate,
    builders, merge_workers, assembly_workers,
    [&](std::size_t, int first, int count, float* staging) {
      source.read(first, count, staging);
    }, reuse, mirrored, prepared, fuse);
  SEXP pointer = built["pointer"];
  std::unique_ptr<FileCagraMultiIndex> index(&file_cagra_multi_pointer(pointer));
  R_ClearExternalPtr(pointer);
  index->merge_headroom = work.host_budget - plan.host;
#ifdef FAISSR_CAGRA_OWNER_2606
  if (fuse) {
    auto builders = [&](double faissr::OwnerBuildTiming::*field) {
      return Rcpp::NumericVector::create(
        index->builds[0].index->owner_timing.*field,
        index->builds[1].index->owner_timing.*field);
    };
    using Timing = faissr::OwnerBuildTiming;
    List detail = built["build_timing"];
    detail["builder_probe_seconds"] = builders(&Timing::probe);
    detail["builder_initial_raw_recall_at_30"] = builders(&Timing::initial);
    detail["builder_final_raw_recall_at_30"] = builders(&Timing::final);
    detail["builder_retry_seconds"] = builders(&Timing::retry);
    detail["builder_probe_rows"] = 64;
    Rcpp::IntegerVector limits(2);
    for (int i = 0; i < 2; ++i)
      limits[i] = index->builds[i].index->owner_timing.retry > 0 ? 20 : 8;
    detail["builder_final_iteration_limits"] = limits;
    const int limit = std::max(limits[0], limits[1]);
    built["nn_descent_niter"] = limit;
    admission["owner_effective_niter"] = limit;
    built["build_timing"] = detail;
  }
#endif
  built["distribution_plan"] = admission;
  built["host_workspace_required_bytes"] = plan.host;
  // The owner plan already charged both pairs of result banks and staging.
  built["overlap_batch_rows"] = reuse ? (overlap_merge ? 4 : 2) * batch :
    (index->can_overlap() ? 2 * batch : batch);
  std::unique_ptr<FileCagraMultiIndex> second;
#ifdef FAISSR_CAGRA_OWNER_2606
  if (mirrored) {
    replicate_owner_pairs(*index, source, devices, free, plan,
      faissr::CagraBuildTeam::available(assembly_workers), built,
      prepared ? &staged : nullptr);
    for (auto& item : index->builds)
      std::vector<uint32_t>().swap(item.index->owner_pruned);
  }
#endif
  if (hybrid && !mirrored) {
    second = copy_cagra_group(*index, devices, free, degree,
      index->merge_headroom, built);
    built["graph_degree"] = degree;
    built["intermediate_graph_degree"] = intermediate;
    built["overlap_batch_rows"] = index->can_overlap() ? 2 * batch : batch;
  }
  IntegerMatrix ids(Rcpp::no_init(n, k)), packed;
  NumericMatrix distances;
  if (float_output) packed = IntegerMatrix(Rcpp::no_init(n, k));
  else distances = NumericMatrix(Rcpp::no_init(n, k));
  int* neighbor_data = ids.begin();
  int* float_data = float_output ? packed.begin() : nullptr;
  double* numeric_data = float_output ? nullptr : distances.begin();
  const auto write = [&](std::size_t slot, int id, float squared) {
    neighbor_data[slot] = id;
    set_distance_value(numeric_data, float_data, slot, squared, false,
      float_output);
  };
  overlap_merge = overlap_merge && (reuse || index->can_overlap());
  const auto search_group = [&](FileCagraMultiIndex& group,
      faissr::CagraShard range, CagraHybridDispatch* dispatch) {
    return run_cagra_merge(group, range.first, range.rows, n, range.first,
      overlap_merge, [&](int first, int rows, float* staging) {
      // The completed builds already checked every input row for finiteness.
      source.pack(first, rows, staging);
    },
    [&](int first) -> const float* {
      return source.row_major ?
        source.float_data + static_cast<std::size_t>(first) * p : nullptr;
    }, write, dispatch);
  };
  List receipt;
  const auto started = Clock::now();
  auto timing =
#ifdef FAISSR_CAGRA_OWNER_2606
    reuse && fuse ? checked_owner_search(*index,source,neighbor_data,assembly_workers,
      target_recall,overlap_merge,write,receipt,admission,plan.query_bytes) :
    reuse ? paired_search(*index,source,overlap_merge,write,receipt,plan.query_bytes,work.niter) :
#endif
    hybrid ?
    search_hybrid_cagra(*index, *second, assembly_workers, search_group,
                        receipt) :
    search_group(*index, {0, n}, nullptr);
#ifdef FAISSR_CAGRA_OWNER_2606
  if (reuse && fuse) built["distribution_plan"]=admission;
#endif
  const double total = cagra_elapsed(started);
  second.reset();
  index.reset();
  Rcpp::RObject distance_output(float_output ?
    make_float32_distance_matrix(packed) : static_cast<SEXP>(distances));
  built.erase(0);
  built["indices"] = ids;
  built["distances"] = distance_output;
  built["backend_used"] = "cuda_cuvs_multi_cagra";
  built["devices"] = devices;
  built["distribution"] = hybrid ? "hybrid" : "sharded";
  built["index_build_count"] = static_cast<int>(builders.size());
  if (!hybrid) {
    built["index_replication_seconds"] = 0.0;
    built["replication_bytes"] = 0.0;
  }
  built["merge"] = "native_host";
  built["index_build_seconds"] = Rcpp::as<double>(
    built["build_and_upload_seconds"]);
  built["search_batch_size"] = batch;
  built["search_seconds"] = overlap_merge ? timing.read + timing.search :
    total - timing.merge;
  built["query_merge_overlap_enabled"] = overlap_merge;
  built["query_search_and_merge_seconds"] = total;
  built["graph_assembly_seconds"] = timing.merge;
  built["search_timing"] = (reuse || hybrid) ? receipt : timing.receipt();
  built["input_bytes"] = source.bytes();
  built["output_bytes"] = result_bytes;
  built["full_host_input_copy"] = false;
  built["exact"] = false;
  tag_float_distance_output(built, float_output);
  return built;
}

}  // namespace

extern "C" SEXP faissR_cuvs_multi_cagra_v1(SEXP arguments) {
  BEGIN_RCPP
  List request(arguments);
  auto devices = Rcpp::as<std::vector<int>>(request["devices"]);
  std::sort(devices.begin(), devices.end());
  const int degree = request.containsElementNamed("graph_degree") ?
    Rcpp::as<int>(request["graph_degree"]) : 64;
  const int intermediate = request.containsElementNamed("intermediate_degree") ?
    Rcpp::as<int>(request["intermediate_degree"]) : 128;
  const int batch = request.containsElementNamed("batch_rows") ?
    Rcpp::as<int>(request["batch_rows"]) : faissr::cagra_max_batch_rows;
  const double memory_limit = request.containsElementNamed("memory_limit_bytes") ?
    Rcpp::as<double>(request["memory_limit_bytes"]) :
    std::numeric_limits<double>::max();
  const int merge_workers = request.containsElementNamed("merge_workers") ?
    Rcpp::as<int>(request["merge_workers"]) : 1;
  const bool overlap_merge = !request.containsElementNamed("overlap_merge") ||
    Rcpp::as<bool>(request["overlap_merge"]);
  // Earlier v1 clients did not send this field. Keep their original search.
  double target_recall = NA_REAL;
  if (request.containsElementNamed("target_recall")) {
    SEXP value = request["target_recall"];
    if (TYPEOF(value) != REALSXP || Rf_xlength(value) != 1)
      Rcpp::stop("Expected a single numeric CAGRA recall target");
    target_recall = REAL(value)[0];
    if (!(target_recall > 0 && target_recall <= 1))
      Rcpp::stop("Invalid CAGRA recall target");
  }
  // A v1 client must understand the two independent query starts per rank.
  // Old clients keep their existing contiguous hybrid receipt.
  bool paired_ranges = false;
  if (request.containsElementNamed("paired_layout_v")) {
    SEXP value = request["paired_layout_v"];
    if (TYPEOF(value) != INTSXP || Rf_xlength(value) != 1 ||
        INTEGER(value)[0] != 1)
      Rcpp::stop("Invalid CAGRA paired query layout version");
    paired_ranges = true;
  }
  return cuvs_multi_cagra_self_impl(
    request["data"], devices, Rcpp::as<int>(request["k"]),
    Rcpp::as<int>(request["width"]),
    Rcpp::as<int>(request["queue"]), Rcpp::as<bool>(request["nn_descent"]),
    degree, intermediate, batch, merge_workers, overlap_merge, memory_limit,
    Rcpp::as<std::string>(request["output"]),
    request.containsElementNamed("distribution") ?
      Rcpp::as<std::string>(request["distribution"]) : "auto",
    request.containsElementNamed("assembly_workers") ?
      Rcpp::as<int>(request["assembly_workers"]) : merge_workers,
    request.containsElementNamed("device_limit_bytes") ?
      Rcpp::as<double>(request["device_limit_bytes"]) :
      std::numeric_limits<double>::max(), target_recall, paired_ranges);
  END_RCPP
}

bool cuvs_is_available_impl() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::string cuvs_info_json_impl() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    return std::string("{\"available\":false,\"library\":\"cuvs\",\"reason\":\"") +
      json_escape(cudaGetErrorString(status)) + "\"}";
  }
  if (count < 1) {
    return "{\"available\":false,\"library\":\"cuvs\",\"reason\":\"no_cuda_device\"}";
  }

  std::ostringstream out;
  out << "{\"available\":true,\"library\":\"cuvs\",\"interface\":\"c_api\","
      << "\"device_count\":" << count
      << "}";
  return out.str();
}

List cuvs_bruteforce_knn_impl(NumericMatrix data,
                              NumericMatrix points,
                              int k,
                              bool exclude_self) {
  validate_inputs(data, points, k, exclude_self);
  const bool same_storage = same_matrix_storage(data, points);
  const bool self_query = exclude_self || same_storage;
  const int n_data = data.nrow();
  const int n_points = points.nrow();
  const int n_features = data.ncol();
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;

  std::vector<float> xb;
  std::vector<float> xq;
  copy_row_major_float(data, xb);
  if (!same_storage) {
    copy_row_major_float(points, xq);
  }

  CuvsResources res;
  const std::size_t data_bytes = xb.size() * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data(), data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes = xq.size() * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data(), query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  std::vector<float>().swap(xb);
  if (!same_storage) {
    std::vector<float>().swap(xq);
  }

  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(n_points) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(n_points) * search_k * sizeof(float)
  );

  int64_t dataset_shape[2] = {n_data, n_features};
  int64_t query_shape[2] = {n_points, n_features};
  int64_t output_shape[2] = {n_points, search_k};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );
  DLManagedTensor query_tensor = make_tensor(
    query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
  );
  DLManagedTensor neighbors_tensor = make_tensor(
    neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
  );
  DLManagedTensor distances_tensor = make_tensor(
    distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
  );

  BruteForceIndex index;
  cuvs_check(
    cuvsBruteForceBuild(res.get(), &dataset_tensor, L2Expanded, 0.0f, index.get()),
    "cuvsBruteForceBuild"
  );
  cuvs_check(
    cuvsBruteForceSearch(
      res.get(),
      index.get(),
      &query_tensor,
      &neighbors_tensor,
      &distances_tensor,
      no_filter()
    ),
    "cuvsBruteForceSearch"
  );
  cuda_sync("cudaDeviceSynchronize");

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);
  cuda_check(
    cudaMemcpy(labels.data(), neighbors_d.get(), labels.size() * sizeof(int64_t), cudaMemcpyDeviceToHost),
    "cudaMemcpy(neighbors)"
  );
  cuda_check(
    cudaMemcpy(distances.data(), distances_d.get(), distances.size() * sizeof(float), cudaMemcpyDeviceToHost),
    "cudaMemcpy(distances)"
  );

  return format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_BruteForce",
    true
  );
}

List cuvs_bruteforce_float32_knn_impl(SEXP data,
                                      SEXP points,
                                      int k,
                                      bool exclude_self,
                                      std::string distance_storage) {
  MatrixViewF32 xb = make_float32_matrix_view(data, "data");
  const bool same_storage = same_float32_object(data, points);
  MatrixViewF32 xq = same_storage ? MatrixViewF32() :
    make_float32_matrix_view(points, "points");
  if (!same_storage && xq.ncol != xb.ncol) {
    Rcpp::stop("data and points must have the same number of columns");
  }
  if (k < 1 || k > xb.nrow) {
    Rcpp::stop("k must be in [1, nrow(data)]");
  }
  if (exclude_self && !same_storage && xq.nrow != xb.nrow) {
    Rcpp::stop("self-neighbor exclusion requires data and points to have the same number of rows");
  }
  const bool self_query = exclude_self || same_storage;
  const int n_data = xb.nrow;
  const int n_points = same_storage ? xb.nrow : xq.nrow;
  const int n_features = xb.ncol;
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  const bool float_distances = wants_float_distance_storage(distance_storage);

  CuvsResources res;
  const std::size_t data_bytes =
    static_cast<std::size_t>(n_data) * n_features * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data, data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes =
      static_cast<std::size_t>(n_points) * n_features * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data, query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(n_points) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(n_points) * search_k * sizeof(float)
  );

  int64_t dataset_shape[2] = {n_data, n_features};
  int64_t query_shape[2] = {n_points, n_features};
  int64_t output_shape[2] = {n_points, search_k};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );
  DLManagedTensor query_tensor = make_tensor(
    query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
  );
  DLManagedTensor neighbors_tensor = make_tensor(
    neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
  );
  DLManagedTensor distances_tensor = make_tensor(
    distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
  );

  BruteForceIndex index;
  cuvs_check(
    cuvsBruteForceBuild(res.get(), &dataset_tensor, L2Expanded, 0.0f, index.get()),
    "cuvsBruteForceBuild"
  );
  cuvs_check(
    cuvsBruteForceSearch(
      res.get(),
      index.get(),
      &query_tensor,
      &neighbors_tensor,
      &distances_tensor,
      no_filter()
    ),
    "cuvsBruteForceSearch"
  );
  cuda_sync("cudaDeviceSynchronize");

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);
  cuda_check(
    cudaMemcpy(labels.data(), neighbors_d.get(), labels.size() * sizeof(int64_t), cudaMemcpyDeviceToHost),
    "cudaMemcpy(neighbors)"
  );
  cuda_check(
    cudaMemcpy(distances.data(), distances_d.get(), distances.size() * sizeof(float), cudaMemcpyDeviceToHost),
    "cudaMemcpy(distances)"
  );

  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_BruteForce",
    true,
    false,
    float_distances
  );
  annotate_float32_input(out, xb, xq, same_storage);
  annotate_cuvs_gpu_residency(
    out, "gpu_transient", same_storage, n_data, n_points, n_features,
    search_k, true, true
  );
  return out;
}

List cuvs_cagra_knn_impl(NumericMatrix data,
                         NumericMatrix points,
                         int k,
                         bool exclude_self,
                         int graph_degree,
                         int intermediate_graph_degree,
                         int search_width,
                         int itopk_size,
                         std::string build_algo) {
  using Clock = std::chrono::steady_clock;
  const auto input_started = Clock::now();
  validate_inputs(data, points, k, exclude_self);
  const bool same_storage = same_matrix_storage(data, points);
  const bool self_query = exclude_self || same_storage;
  const int n_data = data.nrow();
  const int n_points = points.nrow();
  const int n_features = data.ncol();
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  const int requested_graph_degree = graph_degree;
  const int requested_intermediate_graph_degree = intermediate_graph_degree;
  const int requested_search_width = search_width;
  const int requested_itopk_size = itopk_size;

  graph_degree = std::max(search_k, graph_degree);
  graph_degree = std::min(graph_degree, std::max(1, n_data - 1));
  intermediate_graph_degree = std::max(
    intermediate_graph_degree,
    std::max(graph_degree, graph_degree * 2)
  );
  intermediate_graph_degree = std::min(
    intermediate_graph_degree,
    std::max(1, n_data - 1)
  );

  std::vector<float> xb;
  std::vector<float> xq;
  copy_row_major_float(data, xb);
  if (!same_storage) {
    copy_row_major_float(points, xq);
  }

  CuvsResources res;
  const std::size_t data_bytes = xb.size() * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data(), data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes = xq.size() * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data(), query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  std::vector<float>().swap(xb);
  if (!same_storage) {
    std::vector<float>().swap(xq);
  }

  const auto uploaded = Clock::now();
  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  CagraIndexParams index_params;
  index_params.get()->metric = L2Expanded;
  index_params.get()->graph_degree = static_cast<std::size_t>(graph_degree);
  index_params.get()->intermediate_graph_degree =
    static_cast<std::size_t>(intermediate_graph_degree);
  std::string selected_build_algo = build_algo;
  std::transform(selected_build_algo.begin(), selected_build_algo.end(), selected_build_algo.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (selected_build_algo == "auto" || selected_build_algo == "auto_select") {
    index_params.get()->build_algo = AUTO_SELECT;
    selected_build_algo = "auto";
  } else if (selected_build_algo == "ivf_pq" || selected_build_algo == "ivfpq") {
    index_params.get()->build_algo = IVF_PQ;
    selected_build_algo = "ivf_pq";
  } else if (selected_build_algo == "nn_descent" || selected_build_algo == "nndescent") {
    index_params.get()->build_algo = NN_DESCENT;
    index_params.get()->nn_descent_niter = cagra_nn_descent_iterations();
    selected_build_algo = "nn_descent";
  } else if (selected_build_algo == "iterative" || selected_build_algo == "iterative_cagra_search") {
    index_params.get()->build_algo = ITERATIVE_CAGRA_SEARCH;
    selected_build_algo = "iterative_cagra_search";
  } else {
    Rcpp::stop("Unsupported cuVS CAGRA build algorithm: %s", build_algo);
  }

  CagraIndex index;
  const auto build_started = Clock::now();
  cuvs_check(
    cuvsCagraBuild(res.get(), index_params.get(), &dataset_tensor, index.get()),
    "cuvsCagraBuild"
  );
  cuda_sync("cuvsCagraBuild synchronize");
  const auto built = Clock::now();

  CagraSearchParams search_params;
  if (itopk_size > 0) {
    search_params.get()->itopk_size = static_cast<std::size_t>(itopk_size);
  }
  if (search_width > 0) {
    search_params.get()->search_width = static_cast<std::size_t>(search_width);
  }

  const int batch_size = std::min(
    n_points,
    env_int("FAISSR_CUVS_CAGRA_BATCH_SIZE", 8192, 1)
  );
  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(float)
  );

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);

  const auto search_started = Clock::now();
  for (int offset = 0; offset < n_points; offset += batch_size) {
    const int current_batch = std::min(batch_size, n_points - offset);
    int64_t query_shape[2] = {current_batch, n_features};
    int64_t output_shape[2] = {current_batch, search_k};
    char* batch_query_ptr = static_cast<char*>(query_ptr) +
      static_cast<std::size_t>(offset) * n_features * sizeof(float);
    DLManagedTensor query_tensor = make_tensor(
      batch_query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
    );
    DLManagedTensor neighbors_tensor = make_tensor(
      neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
    );
    DLManagedTensor distances_tensor = make_tensor(
      distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
    );

    cuvs_check(
      cuvsCagraSearch(
        res.get(),
        search_params.get(),
        index.get(),
        &query_tensor,
        &neighbors_tensor,
        &distances_tensor,
        no_filter()
      ),
      "cuvsCagraSearch"
    );
    cuda_sync("cudaDeviceSynchronize");

    const std::size_t batch_values =
      static_cast<std::size_t>(current_batch) * search_k;
    const std::size_t out_offset =
      static_cast<std::size_t>(offset) * search_k;
    cuda_check(
      cudaMemcpy(
        labels.data() + out_offset,
        neighbors_d.get(),
        batch_values * sizeof(int64_t),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(neighbors)"
    );
    cuda_check(
      cudaMemcpy(
        distances.data() + out_offset,
        distances_d.get(),
        batch_values * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(distances)"
    );
    cuda_sync("cuvsCagraSearch copy synchronize");
  }

  const auto searched = Clock::now();
  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_CAGRA",
    false
  );
  const auto assembled = Clock::now();
  out["source_read_and_upload_seconds"] =
    std::chrono::duration<double>(uploaded - input_started).count();
  out["index_build_seconds"] =
    std::chrono::duration<double>(built - build_started).count();
  out["index_build_seconds_scope"] = "cuvs_cagra_build";
  out["search_seconds"] =
    std::chrono::duration<double>(searched - search_started).count();
  out["search_seconds_scope"] = "cuvs_cagra_search_and_copy_to_host";
  out["graph_assembly_seconds"] =
    std::chrono::duration<double>(assembled - searched).count();
  out["graph_degree"] = graph_degree;
  out["intermediate_graph_degree"] = intermediate_graph_degree;
  out["search_width"] = search_width;
  out["itopk_size"] = itopk_size;
  out["build_algo"] = selected_build_algo;
  out["nn_descent_niter"] = selected_build_algo == "nn_descent" ?
    static_cast<int>(index_params.get()->nn_descent_niter) : NA_INTEGER;
  out["requested_graph_degree"] = requested_graph_degree;
  out["requested_intermediate_graph_degree"] = requested_intermediate_graph_degree;
  out["requested_search_width"] = requested_search_width;
  out["requested_itopk_size"] = requested_itopk_size;
  out["cagra_parameters_adjusted"] = requested_graph_degree != graph_degree ||
    requested_intermediate_graph_degree != intermediate_graph_degree ||
    requested_search_width != search_width || requested_itopk_size != itopk_size;
  out["search_batch_size"] = batch_size;
  index.reset();
  cuda_sync("cuvsCagraIndexDestroy synchronize");
  neighbors_d.reset(res.get(), 0);
  distances_d.reset(res.get(), 0);
  query_d.reset(res.get(), 0);
  dataset_d.reset(res.get(), 0);
  cuda_sync("cuVS CAGRA device buffers release synchronize");
  return out;
}

List cuvs_cagra_float32_knn_impl(SEXP data,
                                 SEXP points,
                                 int k,
                                 bool exclude_self,
                                 int graph_degree,
                                 int intermediate_graph_degree,
                                 int search_width,
                                 int itopk_size,
                                 std::string build_algo,
                                 std::string distance_storage) {
  using Clock = std::chrono::steady_clock;
  const auto input_started = Clock::now();
  MatrixViewF32 xb = make_float32_matrix_view(data, "data");
  const bool same_storage = same_float32_object(data, points);
  MatrixViewF32 xq = same_storage ? MatrixViewF32() :
    make_float32_matrix_view(points, "points");
  if (!same_storage && xq.ncol != xb.ncol) {
    Rcpp::stop("data and points must have the same number of columns");
  }
  if (k < 1 || k > xb.nrow) {
    Rcpp::stop("k must be in [1, nrow(data)]");
  }
  if (exclude_self && !same_storage && xq.nrow != xb.nrow) {
    Rcpp::stop("self-neighbor exclusion requires data and points to have the same number of rows");
  }
  const bool self_query = exclude_self || same_storage;
  const int n_data = xb.nrow;
  const int n_points = same_storage ? xb.nrow : xq.nrow;
  const int n_features = xb.ncol;
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  const int requested_graph_degree = graph_degree;
  const int requested_intermediate_graph_degree = intermediate_graph_degree;
  const int requested_search_width = search_width;
  const int requested_itopk_size = itopk_size;
  const bool float_distances = wants_float_distance_storage(distance_storage);

  graph_degree = std::max(search_k, graph_degree);
  graph_degree = std::min(graph_degree, std::max(1, n_data - 1));
  intermediate_graph_degree = std::max(
    intermediate_graph_degree,
    std::max(graph_degree, graph_degree * 2)
  );
  intermediate_graph_degree = std::min(
    intermediate_graph_degree,
    std::max(1, n_data - 1)
  );

  CuvsResources res;
  const std::size_t data_bytes =
    static_cast<std::size_t>(n_data) * n_features * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data, data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes =
      static_cast<std::size_t>(n_points) * n_features * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data, query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  const auto uploaded = Clock::now();
  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  CagraIndexParams index_params;
  index_params.get()->metric = L2Expanded;
  index_params.get()->graph_degree = static_cast<std::size_t>(graph_degree);
  index_params.get()->intermediate_graph_degree =
    static_cast<std::size_t>(intermediate_graph_degree);
  std::string selected_build_algo = build_algo;
  std::transform(selected_build_algo.begin(), selected_build_algo.end(), selected_build_algo.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (selected_build_algo == "auto" || selected_build_algo == "auto_select") {
    index_params.get()->build_algo = AUTO_SELECT;
    selected_build_algo = "auto";
  } else if (selected_build_algo == "ivf_pq" || selected_build_algo == "ivfpq") {
    index_params.get()->build_algo = IVF_PQ;
    selected_build_algo = "ivf_pq";
  } else if (selected_build_algo == "nn_descent" || selected_build_algo == "nndescent") {
    index_params.get()->build_algo = NN_DESCENT;
    index_params.get()->nn_descent_niter = cagra_nn_descent_iterations();
    selected_build_algo = "nn_descent";
  } else if (selected_build_algo == "iterative" || selected_build_algo == "iterative_cagra_search") {
    index_params.get()->build_algo = ITERATIVE_CAGRA_SEARCH;
    selected_build_algo = "iterative_cagra_search";
  } else {
    Rcpp::stop("Unsupported cuVS CAGRA build algorithm: %s", build_algo);
  }

  CagraIndex index;
  const auto build_started = Clock::now();
  cuvs_check(
    cuvsCagraBuild(res.get(), index_params.get(), &dataset_tensor, index.get()),
    "cuvsCagraBuild"
  );
  cuda_sync("cuvsCagraBuild synchronize");
  const auto built = Clock::now();

  CagraSearchParams search_params;
  if (itopk_size > 0) {
    search_params.get()->itopk_size = static_cast<std::size_t>(itopk_size);
  }
  if (search_width > 0) {
    search_params.get()->search_width = static_cast<std::size_t>(search_width);
  }

  const int batch_size = std::min(
    n_points,
    env_int("FAISSR_CUVS_CAGRA_BATCH_SIZE", 8192, 1)
  );
  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(float)
  );

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);

  const auto search_started = Clock::now();
  for (int offset = 0; offset < n_points; offset += batch_size) {
    const int current_batch = std::min(batch_size, n_points - offset);
    int64_t query_shape[2] = {current_batch, n_features};
    int64_t output_shape[2] = {current_batch, search_k};
    char* batch_query_ptr = static_cast<char*>(query_ptr) +
      static_cast<std::size_t>(offset) * n_features * sizeof(float);
    DLManagedTensor query_tensor = make_tensor(
      batch_query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
    );
    DLManagedTensor neighbors_tensor = make_tensor(
      neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
    );
    DLManagedTensor distances_tensor = make_tensor(
      distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
    );

    cuvs_check(
      cuvsCagraSearch(
        res.get(),
        search_params.get(),
        index.get(),
        &query_tensor,
        &neighbors_tensor,
        &distances_tensor,
        no_filter()
      ),
      "cuvsCagraSearch"
    );
    cuda_sync("cudaDeviceSynchronize");

    const std::size_t batch_values =
      static_cast<std::size_t>(current_batch) * search_k;
    const std::size_t out_offset =
      static_cast<std::size_t>(offset) * search_k;
    cuda_check(
      cudaMemcpy(
        labels.data() + out_offset,
        neighbors_d.get(),
        batch_values * sizeof(int64_t),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(neighbors)"
    );
    cuda_check(
      cudaMemcpy(
        distances.data() + out_offset,
        distances_d.get(),
        batch_values * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(distances)"
    );
    cuda_sync("cuvsCagraSearch copy synchronize");
  }

  const auto searched = Clock::now();
  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_CAGRA",
    false,
    false,
    float_distances
  );
  const auto assembled = Clock::now();
  out["source_read_and_upload_seconds"] =
    std::chrono::duration<double>(uploaded - input_started).count();
  out["index_build_seconds"] =
    std::chrono::duration<double>(built - build_started).count();
  out["index_build_seconds_scope"] = "cuvs_cagra_build";
  out["search_seconds"] =
    std::chrono::duration<double>(searched - search_started).count();
  out["search_seconds_scope"] = "cuvs_cagra_search_and_copy_to_host";
  out["graph_assembly_seconds"] =
    std::chrono::duration<double>(assembled - searched).count();
  out["graph_degree"] = graph_degree;
  out["intermediate_graph_degree"] = intermediate_graph_degree;
  out["search_width"] = search_width;
  out["itopk_size"] = itopk_size;
  out["build_algo"] = selected_build_algo;
  out["nn_descent_niter"] = selected_build_algo == "nn_descent" ?
    static_cast<int>(index_params.get()->nn_descent_niter) : NA_INTEGER;
  out["requested_graph_degree"] = requested_graph_degree;
  out["requested_intermediate_graph_degree"] = requested_intermediate_graph_degree;
  out["requested_search_width"] = requested_search_width;
  out["requested_itopk_size"] = requested_itopk_size;
  out["cagra_parameters_adjusted"] = requested_graph_degree != graph_degree ||
    requested_intermediate_graph_degree != intermediate_graph_degree ||
    requested_search_width != search_width || requested_itopk_size != itopk_size;
  out["search_batch_size"] = batch_size;
  annotate_float32_input(out, xb, xq, same_storage);
  annotate_cuvs_gpu_residency(
    out, "gpu_transient", same_storage, n_data, n_points, n_features,
    search_k, true, true
  );
  index.reset();
  cuda_sync("cuvsCagraIndexDestroy synchronize");
  neighbors_d.reset(res.get(), 0);
  distances_d.reset(res.get(), 0);
  query_d.reset(res.get(), 0);
  dataset_d.reset(res.get(), 0);
  cuda_sync("cuVS CAGRA device buffers release synchronize");
  return out;
}

List cuvs_hnsw_knn_from_row_major(const float* xb,
                                  const float* xq,
                                  const bool same_storage,
                                  const int n_data,
                                  const int n_points,
                                  const int n_features,
                                  const int k,
                                  const bool exclude_self,
                                  int graph_degree,
                                  int intermediate_graph_degree,
                                  int ef,
                                  int n_threads,
                                  std::string cagra_build_algo,
                                  const bool float_distances = false) {
#ifndef FAISSR_HAS_CUVS_HNSW
  (void)float_distances;
  Rcpp::stop(
    "Direct cuVS HNSW is not available in this cuVS installation. "
    "Reinstall cuVS with cuvs/neighbors/hnsw.h."
  );
#else
  const bool self_query = exclude_self || same_storage;
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  const int requested_graph_degree = graph_degree;
  const int requested_intermediate_graph_degree = intermediate_graph_degree;
  const int requested_ef = ef;
  const int requested_n_threads = n_threads;

  graph_degree = std::max(2, graph_degree);
  graph_degree = std::min(graph_degree, std::max(1, n_data - 1));
  intermediate_graph_degree = std::max(
    intermediate_graph_degree,
    graph_degree
  );
  intermediate_graph_degree = std::min(
    intermediate_graph_degree,
    std::max(1, n_data - 1)
  );
  ef = std::max(search_k, ef);
  n_threads = std::max(1, n_threads);

  if (xb == nullptr || (!same_storage && xq == nullptr)) {
    Rcpp::stop("cuVS HNSW received a null float32 input pointer");
  }

  CuvsResources res;
  const std::size_t data_bytes =
    static_cast<std::size_t>(n_data) * n_features * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb, data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  CagraIndexParams cagra_params;
  cagra_params.get()->metric = L2Expanded;
  cagra_params.get()->graph_degree = static_cast<std::size_t>(graph_degree);
  cagra_params.get()->intermediate_graph_degree =
    static_cast<std::size_t>(intermediate_graph_degree);
  std::string selected_build_algo = cagra_build_algo;
  std::transform(selected_build_algo.begin(), selected_build_algo.end(), selected_build_algo.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (selected_build_algo == "auto" || selected_build_algo == "auto_select") {
    cagra_params.get()->build_algo = AUTO_SELECT;
    selected_build_algo = "auto";
  } else if (selected_build_algo == "ivf_pq" || selected_build_algo == "ivfpq") {
    cagra_params.get()->build_algo = IVF_PQ;
    selected_build_algo = "ivf_pq";
  } else if (selected_build_algo == "nn_descent" || selected_build_algo == "nndescent") {
    cagra_params.get()->build_algo = NN_DESCENT;
    cagra_params.get()->nn_descent_niter = cagra_nn_descent_iterations();
    selected_build_algo = "nn_descent";
  } else if (selected_build_algo == "iterative" || selected_build_algo == "iterative_cagra_search") {
    cagra_params.get()->build_algo = ITERATIVE_CAGRA_SEARCH;
    selected_build_algo = "iterative_cagra_search";
  } else {
    Rcpp::stop("Unsupported cuVS HNSW CAGRA build algorithm: %s", cagra_build_algo);
  }

  CagraIndex cagra_index;
  cuvs_check(
    cuvsCagraBuild(res.get(), cagra_params.get(), &dataset_tensor, cagra_index.get()),
    "cuvsCagraBuild"
  );

  int64_t host_dataset_shape[2] = {n_data, n_features};
  DLManagedTensor host_dataset_tensor = make_tensor(
    const_cast<float*>(xb), host_dataset_shape, 2, kDLCPU, kDLFloat, 32
  );

  HnswIndexParams hnsw_params;
  hnsw_params.get()->hierarchy = CPU;
  hnsw_params.get()->ef_construction = std::max(ef, intermediate_graph_degree);
  hnsw_params.get()->num_threads = n_threads;
  hnsw_params.get()->M =
    static_cast<std::size_t>(std::max(2, graph_degree / 2));
  hnsw_params.get()->metric = L2Expanded;
  HnswIndex hnsw_index;
  cuvs_check(
    cuvsHnswFromCagraWithDataset(
      res.get(),
      hnsw_params.get(),
      cagra_index.get(),
      hnsw_index.get(),
      &host_dataset_tensor
    ),
    "cuvsHnswFromCagraWithDataset"
  );

  const float* query_ptr = same_storage ? xb : xq;
  int64_t query_shape[2] = {n_points, n_features};
  int64_t output_shape[2] = {n_points, search_k};
  std::vector<uint64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);
  DLManagedTensor query_tensor = make_tensor(
    const_cast<float*>(query_ptr), query_shape, 2, kDLCPU, kDLFloat, 32
  );
  DLManagedTensor neighbors_tensor = make_tensor(
    labels.data(), output_shape, 2, kDLCPU, kDLUInt, 64
  );
  DLManagedTensor distances_tensor = make_tensor(
    distances.data(), output_shape, 2, kDLCPU, kDLFloat, 32
  );

  HnswSearchParams search_params;
  search_params.get()->ef = ef;
  search_params.get()->num_threads = n_threads;
  cuvs_check(
    cuvsHnswSearch(
      res.get(),
      search_params.get(),
      hnsw_index.get(),
      &query_tensor,
      &neighbors_tensor,
      &distances_tensor
    ),
    "cuvsHnswSearch"
  );

  List out = format_uint64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_HNSW",
    false,
    false,
    float_distances
  );
  out["graph_degree"] = graph_degree;
  out["intermediate_graph_degree"] = intermediate_graph_degree;
  out["ef"] = ef;
  out["num_threads"] = n_threads;
  out["requested_graph_degree"] = requested_graph_degree;
  out["requested_intermediate_graph_degree"] = requested_intermediate_graph_degree;
  out["requested_ef"] = requested_ef;
  out["requested_num_threads"] = requested_n_threads;
  out["cagra_build_algo"] = selected_build_algo;
  out["hnsw_build_algo"] = "from_cagra_with_dataset";
  out["hnsw_hierarchy"] = "cpu";
  out["hnsw_m"] = static_cast<int>(hnsw_params.get()->M);
  out["hnsw_ef_construction"] = hnsw_params.get()->ef_construction;
  out["hnsw_parameters_adjusted"] = requested_graph_degree != graph_degree ||
    requested_intermediate_graph_degree != intermediate_graph_degree ||
    requested_ef != ef ||
    requested_n_threads != n_threads;
  annotate_cuvs_gpu_residency(
    out, "hybrid_gpu_cagra_build_host_hnsw_search", same_storage, n_data,
    n_points, n_features, search_k, false, false, 1, false
  );
  out["cuda_hnsw_design"] = "cuvs_hnsw_from_cagra_cpu_hierarchy";
  out["cuda_hnsw_pure_gpu"] = false;
  return out;
#endif
}

List cuvs_hnsw_knn_impl(NumericMatrix data,
                        NumericMatrix points,
                        int k,
                        bool exclude_self,
                        int graph_degree,
                        int intermediate_graph_degree,
                        int ef,
                        int n_threads,
                        std::string cagra_build_algo) {
  validate_inputs(data, points, k, exclude_self);
  const bool same_storage = same_matrix_storage(data, points);
  const int n_data = data.nrow();
  const int n_points = points.nrow();
  const int n_features = data.ncol();

  std::vector<float> xb;
  std::vector<float> xq;
  copy_row_major_float(data, xb);
  if (!same_storage) {
    copy_row_major_float(points, xq);
  }

  return cuvs_hnsw_knn_from_row_major(
    xb.data(),
    same_storage ? nullptr : xq.data(),
    same_storage,
    n_data,
    n_points,
    n_features,
    k,
    exclude_self,
    graph_degree,
    intermediate_graph_degree,
    ef,
    n_threads,
    cagra_build_algo
  );
}

List cuvs_hnsw_float32_knn_impl(SEXP data,
                                SEXP points,
                                int k,
                                bool exclude_self,
                                int graph_degree,
                                int intermediate_graph_degree,
                                int ef,
                                int n_threads,
                                std::string cagra_build_algo,
                                std::string distance_storage) {
#ifndef FAISSR_HAS_CUVS_HNSW
  (void)distance_storage;
  Rcpp::stop(
    "Direct cuVS HNSW is not available in this cuVS installation. "
    "Reinstall cuVS with cuvs/neighbors/hnsw.h."
  );
#else
  MatrixViewF32 xb = make_float32_matrix_view(data, "data");
  const bool same_storage = same_float32_object(data, points);
  MatrixViewF32 xq = same_storage ? MatrixViewF32() :
    make_float32_matrix_view(points, "points");
  if (!same_storage && xq.ncol != xb.ncol) {
    Rcpp::stop("data and points must have the same number of columns");
  }
  if (k < 1 || k > xb.nrow) {
    Rcpp::stop("k must be in [1, nrow(data)]");
  }
  if (exclude_self && !same_storage && xq.nrow != xb.nrow) {
    Rcpp::stop("self-neighbor exclusion requires data and points to have the same number of rows");
  }
  const bool float_distances = wants_float_distance_storage(distance_storage);

  List out = cuvs_hnsw_knn_from_row_major(
    xb.data,
    same_storage ? nullptr : xq.data,
    same_storage,
    xb.nrow,
    same_storage ? xb.nrow : xq.nrow,
    xb.ncol,
    k,
    exclude_self,
    graph_degree,
    intermediate_graph_degree,
    ef,
    n_threads,
    cagra_build_algo,
    float_distances
  );
  out["input_type"] = "float32";
  out["input_layout"] = same_storage ?
    xb.layout :
    ("data=" + xb.layout + ";points=" + xq.layout);
  out["input_owns_data"] = same_storage ?
    xb.owns_data :
    (xb.owns_data || xq.owns_data);
  out["float32_compatibility_conversion"] = false;
  return out;
#endif
}

List cuvs_ivf_flat_knn_impl(NumericMatrix data,
                            NumericMatrix points,
                            int k,
                            int n_lists,
                            int n_probes,
                            bool exclude_self) {
#ifndef FAISSR_HAS_CUVS_IVF_FLAT
  Rcpp::stop(
    "Direct cuVS IVF-Flat is not available in this cuVS installation. "
    "Use `backend = \"faiss_gpu_ivf_flat\"` or reinstall cuVS with "
    "cuvs/neighbors/ivf_flat.h."
  );
#else
  validate_inputs(data, points, k, exclude_self);
  const bool same_storage = same_matrix_storage(data, points);
  const bool self_query = exclude_self || same_storage;
  const int n_data = data.nrow();
  const int n_points = points.nrow();
  const int n_features = data.ncol();
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  n_lists = std::max(1, std::min(n_lists, n_data));
  n_probes = std::max(1, std::min(n_probes, n_lists));

  std::vector<float> xb;
  std::vector<float> xq;
  cuvs_debug("ivf_flat: copy input to row-major host buffers");
  copy_row_major_float(data, xb);
  if (!same_storage) {
    copy_row_major_float(points, xq);
  }

  CuvsResources res;
  const std::size_t data_bytes = xb.size() * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuvs_debug("ivf_flat: copy dataset to device");
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data(), data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes = xq.size() * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuvs_debug("ivf_flat: copy queries to separate device buffer");
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data(), query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  std::vector<float>().swap(xb);
  if (!same_storage) {
    std::vector<float>().swap(xq);
  }

  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  IvfFlatIndexParams index_params;
  index_params.get()->metric = L2Expanded;
  index_params.get()->add_data_on_build = true;
  index_params.get()->n_lists = static_cast<uint32_t>(n_lists);
  const bool small_high_dim = n_data <= 5000 && n_features >= 4096;
  const int default_kmeans_iters = small_high_dim ? 1 : 20;
  const int kmeans_iters = env_int(
    "FAISSR_CUVS_IVF_FLAT_KMEANS_N_ITERS",
    default_kmeans_iters,
    1
  );
  const int train_percent = env_int(
    "FAISSR_CUVS_IVF_FLAT_TRAIN_PERCENT",
    100,
    1
  );
  index_params.get()->kmeans_n_iters = static_cast<uint32_t>(kmeans_iters);
  index_params.get()->kmeans_trainset_fraction = std::min(100, train_percent) / 100.0;
  index_params.get()->adaptive_centers = false;
  index_params.get()->conservative_memory_allocation = true;

  IvfFlatIndex index;
  cuvs_debug("ivf_flat: build index begin");
  cuvs_check(
    cuvsIvfFlatBuild(res.get(), index_params.get(), &dataset_tensor, index.get()),
    "cuvsIvfFlatBuild"
  );
  cuvs_debug("ivf_flat: build index done");
  IvfFlatSearchParams search_params;
  search_params.get()->n_probes = static_cast<uint32_t>(n_probes);

  const CuvsIvfBatchSize batch_info = cuvs_ivf_batch_size(n_points);
  const int batch_size = batch_info.actual;
  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(float)
  );

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);

  for (int offset = 0; offset < n_points; offset += batch_size) {
    const int current_batch = std::min(batch_size, n_points - offset);
    int64_t query_shape[2] = {current_batch, n_features};
    int64_t output_shape[2] = {current_batch, search_k};
    char* batch_query_ptr = static_cast<char*>(query_ptr) +
      static_cast<std::size_t>(offset) * n_features * sizeof(float);
    DLManagedTensor query_tensor = make_tensor(
      batch_query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
    );
    DLManagedTensor neighbors_tensor = make_tensor(
      neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
    );
    DLManagedTensor distances_tensor = make_tensor(
      distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
    );

    if (offset == 0) cuvs_debug("ivf_flat: first search batch begin");
    cuvs_check(
      cuvsIvfFlatSearch(
        res.get(),
        search_params.get(),
        index.get(),
        &query_tensor,
        &neighbors_tensor,
        &distances_tensor,
        no_filter()
      ),
      "cuvsIvfFlatSearch"
    );
    cuda_sync("cudaDeviceSynchronize");
    if (offset == 0) cuvs_debug("ivf_flat: first search batch done");

    const std::size_t batch_values =
      static_cast<std::size_t>(current_batch) * search_k;
    const std::size_t out_offset =
      static_cast<std::size_t>(offset) * search_k;
    cuda_check(
      cudaMemcpy(
        labels.data() + out_offset,
        neighbors_d.get(),
        batch_values * sizeof(int64_t),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(neighbors)"
    );
    cuda_check(
      cudaMemcpy(
        distances.data() + out_offset,
        distances_d.get(),
        batch_values * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(distances)"
    );
  }

  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_IVF_Flat",
    false
  );
  out["n_lists"] = n_lists;
  out["n_probes"] = n_probes;
  annotate_cuvs_ivf_batch_metadata(out, batch_info, n_points);
  out["kmeans_n_iters"] = kmeans_iters;
  out["kmeans_trainset_fraction"] = std::min(100, train_percent) / 100.0;
  out["conservative_memory_allocation"] = true;
  annotate_cuvs_gpu_residency(
    out, "gpu_transient", same_storage, n_data, n_points, n_features,
    search_k, true, true
  );
  return out;
#endif
}

List cuvs_ivf_flat_float32_knn_impl(SEXP data,
                                    SEXP points,
                                    int k,
                                    int n_lists,
                                    int n_probes,
                                    bool exclude_self,
                                    std::string distance_storage) {
#ifndef FAISSR_HAS_CUVS_IVF_FLAT
  (void)distance_storage;
  Rcpp::stop(
    "Direct cuVS IVF-Flat is not available in this cuVS installation. "
    "Use `backend = \"faiss_gpu_ivf_flat\"` or reinstall cuVS with "
    "cuvs/neighbors/ivf_flat.h."
  );
#else
  MatrixViewF32 xb = make_float32_matrix_view(data, "data");
  const bool same_storage = same_float32_object(data, points);
  MatrixViewF32 xq = same_storage ? MatrixViewF32() :
    make_float32_matrix_view(points, "points");
  if (!same_storage && xq.ncol != xb.ncol) {
    Rcpp::stop("data and points must have the same number of columns");
  }
  if (k < 1 || k > xb.nrow) {
    Rcpp::stop("k must be in [1, nrow(data)]");
  }
  if (exclude_self && !same_storage && xq.nrow != xb.nrow) {
    Rcpp::stop("self-neighbor exclusion requires data and points to have the same number of rows");
  }
  const bool self_query = exclude_self || same_storage;
  const int n_data = xb.nrow;
  const int n_points = same_storage ? xb.nrow : xq.nrow;
  const int n_features = xb.ncol;
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  const bool float_distances = wants_float_distance_storage(distance_storage);
  n_lists = std::max(1, std::min(n_lists, n_data));
  n_probes = std::max(1, std::min(n_probes, n_lists));

  CuvsResources res;
  const std::size_t data_bytes =
    static_cast<std::size_t>(n_data) * n_features * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuvs_debug("ivf_flat_float32: copy dataset to device");
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data, data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes =
      static_cast<std::size_t>(n_points) * n_features * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data, query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  IvfFlatIndexParams index_params;
  index_params.get()->metric = L2Expanded;
  index_params.get()->add_data_on_build = true;
  index_params.get()->n_lists = static_cast<uint32_t>(n_lists);
  const bool small_high_dim = n_data <= 5000 && n_features >= 4096;
  const int default_kmeans_iters = small_high_dim ? 1 : 20;
  const int kmeans_iters = env_int(
    "FAISSR_CUVS_IVF_FLAT_KMEANS_N_ITERS",
    default_kmeans_iters,
    1
  );
  const int train_percent = env_int(
    "FAISSR_CUVS_IVF_FLAT_TRAIN_PERCENT",
    100,
    1
  );
  index_params.get()->kmeans_n_iters = static_cast<uint32_t>(kmeans_iters);
  index_params.get()->kmeans_trainset_fraction = std::min(100, train_percent) / 100.0;
  index_params.get()->adaptive_centers = false;
  index_params.get()->conservative_memory_allocation = true;

  IvfFlatIndex index;
  cuvs_debug("ivf_flat_float32: build index begin");
  cuvs_check(
    cuvsIvfFlatBuild(res.get(), index_params.get(), &dataset_tensor, index.get()),
    "cuvsIvfFlatBuild"
  );
  cuvs_debug("ivf_flat_float32: build index done");
  IvfFlatSearchParams search_params;
  search_params.get()->n_probes = static_cast<uint32_t>(n_probes);

  const CuvsIvfBatchSize batch_info = cuvs_ivf_batch_size(n_points);
  const int batch_size = batch_info.actual;
  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(float)
  );

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);

  for (int offset = 0; offset < n_points; offset += batch_size) {
    const int current_batch = std::min(batch_size, n_points - offset);
    int64_t query_shape[2] = {current_batch, n_features};
    int64_t output_shape[2] = {current_batch, search_k};
    char* batch_query_ptr = static_cast<char*>(query_ptr) +
      static_cast<std::size_t>(offset) * n_features * sizeof(float);
    DLManagedTensor query_tensor = make_tensor(
      batch_query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
    );
    DLManagedTensor neighbors_tensor = make_tensor(
      neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
    );
    DLManagedTensor distances_tensor = make_tensor(
      distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
    );

    cuvs_check(
      cuvsIvfFlatSearch(
        res.get(),
        search_params.get(),
        index.get(),
        &query_tensor,
        &neighbors_tensor,
        &distances_tensor,
        no_filter()
      ),
      "cuvsIvfFlatSearch"
    );
    cuda_sync("cudaDeviceSynchronize");

    const std::size_t batch_values =
      static_cast<std::size_t>(current_batch) * search_k;
    const std::size_t out_offset =
      static_cast<std::size_t>(offset) * search_k;
    cuda_check(
      cudaMemcpy(
        labels.data() + out_offset,
        neighbors_d.get(),
        batch_values * sizeof(int64_t),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(neighbors)"
    );
    cuda_check(
      cudaMemcpy(
        distances.data() + out_offset,
        distances_d.get(),
        batch_values * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(distances)"
    );
  }

  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_IVF_Flat",
    false,
    false,
    float_distances
  );
  out["n_lists"] = n_lists;
  out["n_probes"] = n_probes;
  annotate_cuvs_ivf_batch_metadata(out, batch_info, n_points);
  out["kmeans_n_iters"] = kmeans_iters;
  out["kmeans_trainset_fraction"] = std::min(100, train_percent) / 100.0;
  out["conservative_memory_allocation"] = true;
  annotate_float32_input(out, xb, xq, same_storage);
  annotate_cuvs_gpu_residency(
    out, "gpu_transient", same_storage, n_data, n_points, n_features,
    search_k, true, true
  );
  return out;
#endif
}

List cuvs_ivf_pq_knn_impl(NumericMatrix data,
                          NumericMatrix points,
                          int k,
                          int n_lists,
                          int n_probes,
                          int pq_dim,
                          int pq_bits,
                          bool exclude_self) {
#ifndef FAISSR_HAS_CUVS_IVF_PQ
  Rcpp::stop(
    "Direct cuVS IVF-PQ is not available in this cuVS installation. "
    "Use `backend = \"faiss_gpu_ivfpq\"` or reinstall cuVS with "
    "cuvs/neighbors/ivf_pq.h."
  );
#else
  validate_inputs(data, points, k, exclude_self);
  const bool same_storage = same_matrix_storage(data, points);
  const bool self_query = exclude_self || same_storage;
  const int n_data = data.nrow();
  const int n_points = points.nrow();
  const int n_features = data.ncol();
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  const int requested_pq_dim = pq_dim;
  const int requested_pq_bits = pq_bits;
  n_lists = std::max(1, std::min(n_lists, n_data));
  n_probes = std::max(1, std::min(n_probes, n_lists));
  pq_dim = std::max(0, pq_dim);
  pq_bits = std::max(4, std::min(8, pq_bits));
  CuvsIvfPqAlignment pq_alignment =
    repair_cuvs_ivfpq_alignment(n_features, pq_dim, pq_bits);
  pq_dim = pq_alignment.pq_dim;
  pq_bits = pq_alignment.pq_bits;

  std::vector<float> xb;
  std::vector<float> xq;
  copy_row_major_float(data, xb);
  if (!same_storage) {
    copy_row_major_float(points, xq);
  }

  CuvsResources res;
  const std::size_t data_bytes = xb.size() * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data(), data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes = xq.size() * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data(), query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  std::vector<float>().swap(xb);
  if (!same_storage) {
    std::vector<float>().swap(xq);
  }

  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  IvfPqIndexParams index_params;
  index_params.get()->metric = L2Expanded;
  index_params.get()->add_data_on_build = true;
  index_params.get()->n_lists = static_cast<uint32_t>(n_lists);
  index_params.get()->pq_bits = static_cast<uint32_t>(pq_bits);
  index_params.get()->pq_dim = static_cast<uint32_t>(pq_dim);
  index_params.get()->conservative_memory_allocation = true;

  IvfPqIndex index;
  cuvs_check(
    cuvsIvfPqBuild(res.get(), index_params.get(), &dataset_tensor, index.get()),
    "cuvsIvfPqBuild"
  );

  IvfPqSearchParams search_params;
  search_params.get()->n_probes = static_cast<uint32_t>(n_probes);

  const CuvsIvfBatchSize batch_info = cuvs_ivf_batch_size(n_points);
  const int batch_size = batch_info.actual;
  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(float)
  );

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);

  for (int offset = 0; offset < n_points; offset += batch_size) {
    const int current_batch = std::min(batch_size, n_points - offset);
    int64_t query_shape[2] = {current_batch, n_features};
    int64_t output_shape[2] = {current_batch, search_k};
    char* batch_query_ptr = static_cast<char*>(query_ptr) +
      static_cast<std::size_t>(offset) * n_features * sizeof(float);
    DLManagedTensor query_tensor = make_tensor(
      batch_query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
    );
    DLManagedTensor neighbors_tensor = make_tensor(
      neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
    );
    DLManagedTensor distances_tensor = make_tensor(
      distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
    );

    cuvs_check(
      cuvsIvfPqSearch(
        res.get(),
        search_params.get(),
        index.get(),
        &query_tensor,
        &neighbors_tensor,
        &distances_tensor
      ),
      "cuvsIvfPqSearch"
    );
    cuda_sync("cudaDeviceSynchronize");

    const std::size_t batch_values =
      static_cast<std::size_t>(current_batch) * search_k;
    const std::size_t out_offset =
      static_cast<std::size_t>(offset) * search_k;
    cuda_check(
      cudaMemcpy(
        labels.data() + out_offset,
        neighbors_d.get(),
        batch_values * sizeof(int64_t),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(neighbors)"
    );
    cuda_check(
      cudaMemcpy(
        distances.data() + out_offset,
        distances_d.get(),
        batch_values * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(distances)"
    );
  }

  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_IVF_PQ",
    false
  );
  int64_t actual_pq_dim = pq_dim;
  int64_t actual_pq_bits = pq_bits;
  cuvsIvfPqIndexGetPqDim(index.get(), &actual_pq_dim);
  cuvsIvfPqIndexGetPqBits(index.get(), &actual_pq_bits);
  out["n_lists"] = n_lists;
  out["n_probes"] = n_probes;
  out["pq_dim"] = static_cast<int>(actual_pq_dim);
  out["pq_bits"] = static_cast<int>(actual_pq_bits);
  out["requested_pq_dim"] = requested_pq_dim;
  out["requested_pq_bits"] = requested_pq_bits;
  out["pq_parameters_adjusted"] = requested_pq_dim != static_cast<int>(actual_pq_dim) ||
    requested_pq_bits != static_cast<int>(actual_pq_bits);
  out["pq_alignment_adjusted"] = pq_alignment.adjusted;
  out["pq_alignment_rule"] = std::string(pq_alignment.rule);
  annotate_cuvs_ivf_batch_metadata(out, batch_info, n_points);
  annotate_cuvs_gpu_residency(
    out, "gpu_transient", same_storage, n_data, n_points, n_features,
    search_k, true, true
  );
  return out;
#endif
}

List cuvs_ivf_pq_float32_knn_impl(SEXP data,
                                  SEXP points,
                                  int k,
                                  int n_lists,
                                  int n_probes,
                                  int pq_dim,
                                  int pq_bits,
                                  bool exclude_self,
                                  std::string distance_storage) {
#ifndef FAISSR_HAS_CUVS_IVF_PQ
  (void)distance_storage;
  Rcpp::stop(
    "Direct cuVS IVF-PQ is not available in this cuVS installation. "
    "Use `backend = \"faiss_gpu_ivfpq\"` or reinstall cuVS with "
    "cuvs/neighbors/ivf_pq.h."
  );
#else
  MatrixViewF32 xb = make_float32_matrix_view(data, "data");
  const bool same_storage = same_float32_object(data, points);
  MatrixViewF32 xq = same_storage ? MatrixViewF32() :
    make_float32_matrix_view(points, "points");
  if (!same_storage && xq.ncol != xb.ncol) {
    Rcpp::stop("data and points must have the same number of columns");
  }
  if (k < 1 || k > xb.nrow) {
    Rcpp::stop("k must be in [1, nrow(data)]");
  }
  if (exclude_self && !same_storage && xq.nrow != xb.nrow) {
    Rcpp::stop("self-neighbor exclusion requires data and points to have the same number of rows");
  }
  const bool self_query = exclude_self || same_storage;
  const int n_data = xb.nrow;
  const int n_points = same_storage ? xb.nrow : xq.nrow;
  const int n_features = xb.ncol;
  const int search_k = exclude_self ? std::min(n_data, k + 1) : k;
  const int requested_pq_dim = pq_dim;
  const int requested_pq_bits = pq_bits;
  const bool float_distances = wants_float_distance_storage(distance_storage);
  n_lists = std::max(1, std::min(n_lists, n_data));
  n_probes = std::max(1, std::min(n_probes, n_lists));
  pq_dim = std::max(0, pq_dim);
  pq_bits = std::max(4, std::min(8, pq_bits));
  CuvsIvfPqAlignment pq_alignment =
    repair_cuvs_ivfpq_alignment(n_features, pq_dim, pq_bits);
  pq_dim = pq_alignment.pq_dim;
  pq_bits = pq_alignment.pq_bits;

  CuvsResources res;
  const std::size_t data_bytes =
    static_cast<std::size_t>(n_data) * n_features * sizeof(float);
  DeviceBuffer dataset_d(res.get(), data_bytes);
  cuda_check(
    cudaMemcpy(dataset_d.get(), xb.data, data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  DeviceBuffer query_d;
  void* query_ptr = dataset_d.get();
  if (!same_storage) {
    const std::size_t query_bytes =
      static_cast<std::size_t>(n_points) * n_features * sizeof(float);
    query_d.reset(res.get(), query_bytes);
    cuda_check(
      cudaMemcpy(query_d.get(), xq.data, query_bytes, cudaMemcpyHostToDevice),
      "cudaMemcpy(queries)"
    );
    query_ptr = query_d.get();
  }

  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    dataset_d.get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  IvfPqIndexParams index_params;
  index_params.get()->metric = L2Expanded;
  index_params.get()->add_data_on_build = true;
  index_params.get()->n_lists = static_cast<uint32_t>(n_lists);
  index_params.get()->pq_bits = static_cast<uint32_t>(pq_bits);
  index_params.get()->pq_dim = static_cast<uint32_t>(pq_dim);
  index_params.get()->conservative_memory_allocation = true;

  IvfPqIndex index;
  cuvs_check(
    cuvsIvfPqBuild(res.get(), index_params.get(), &dataset_tensor, index.get()),
    "cuvsIvfPqBuild"
  );

  IvfPqSearchParams search_params;
  search_params.get()->n_probes = static_cast<uint32_t>(n_probes);

  const CuvsIvfBatchSize batch_info = cuvs_ivf_batch_size(n_points);
  const int batch_size = batch_info.actual;
  DeviceBuffer neighbors_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    res.get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(float)
  );

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);

  for (int offset = 0; offset < n_points; offset += batch_size) {
    const int current_batch = std::min(batch_size, n_points - offset);
    int64_t query_shape[2] = {current_batch, n_features};
    int64_t output_shape[2] = {current_batch, search_k};
    char* batch_query_ptr = static_cast<char*>(query_ptr) +
      static_cast<std::size_t>(offset) * n_features * sizeof(float);
    DLManagedTensor query_tensor = make_tensor(
      batch_query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
    );
    DLManagedTensor neighbors_tensor = make_tensor(
      neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
    );
    DLManagedTensor distances_tensor = make_tensor(
      distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
    );

    cuvs_check(
      cuvsIvfPqSearch(
        res.get(),
        search_params.get(),
        index.get(),
        &query_tensor,
        &neighbors_tensor,
        &distances_tensor
      ),
      "cuvsIvfPqSearch"
    );
    cuda_sync("cudaDeviceSynchronize");

    const std::size_t batch_values =
      static_cast<std::size_t>(current_batch) * search_k;
    const std::size_t out_offset =
      static_cast<std::size_t>(offset) * search_k;
    cuda_check(
      cudaMemcpy(
        labels.data() + out_offset,
        neighbors_d.get(),
        batch_values * sizeof(int64_t),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(neighbors)"
    );
    cuda_check(
      cudaMemcpy(
        distances.data() + out_offset,
        distances_d.get(),
        batch_values * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(distances)"
    );
  }

  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_IVF_PQ",
    false,
    false,
    float_distances
  );
  int64_t actual_pq_dim = pq_dim;
  int64_t actual_pq_bits = pq_bits;
  cuvsIvfPqIndexGetPqDim(index.get(), &actual_pq_dim);
  cuvsIvfPqIndexGetPqBits(index.get(), &actual_pq_bits);
  out["n_lists"] = n_lists;
  out["n_probes"] = n_probes;
  out["pq_dim"] = static_cast<int>(actual_pq_dim);
  out["pq_bits"] = static_cast<int>(actual_pq_bits);
  out["requested_pq_dim"] = requested_pq_dim;
  out["requested_pq_bits"] = requested_pq_bits;
  out["pq_parameters_adjusted"] = requested_pq_dim != static_cast<int>(actual_pq_dim) ||
    requested_pq_bits != static_cast<int>(actual_pq_bits);
  out["pq_alignment_adjusted"] = pq_alignment.adjusted;
  out["pq_alignment_rule"] = std::string(pq_alignment.rule);
  annotate_cuvs_ivf_batch_metadata(out, batch_info, n_points);
  annotate_float32_input(out, xb, xq, same_storage);
  annotate_cuvs_gpu_residency(
    out, "gpu_transient", same_storage, n_data, n_points, n_features,
    search_k, true, true
  );
  return out;
#endif
}

SEXP cuvs_ivf_pq_index_build_float32_impl(SEXP data,
                                          int n_lists,
                                          int n_probes,
                                          int pq_dim,
                                          int pq_bits) {
#ifndef FAISSR_HAS_CUVS_IVF_PQ
  (void)data;
  (void)n_lists;
  (void)n_probes;
  (void)pq_dim;
  (void)pq_bits;
  Rcpp::stop(
    "Direct cuVS float32 IVF-PQ fitted indexes are not available. Reinstall "
    "faissR with RAPIDS cuVS visible to configure, for example "
    "FAISSR_USE_CUVS=1 and CUVS_HOME=/path/to/cuvs."
  );
#else
  MatrixViewF32 xb = make_float32_matrix_view(data, "data");
  const int n_data = xb.nrow;
  const int n_features = xb.ncol;
  const int requested_n_lists = n_lists;
  const int requested_n_probes = n_probes;
  const int requested_pq_dim = pq_dim;
  const int requested_pq_bits = pq_bits;

  n_lists = std::max(1, std::min(n_lists, n_data));
  n_probes = std::max(1, std::min(n_probes, n_lists));
  pq_dim = std::max(0, pq_dim);
  pq_bits = std::max(4, std::min(8, pq_bits));
  CuvsIvfPqAlignment pq_alignment =
    repair_cuvs_ivfpq_alignment(n_features, pq_dim, pq_bits);
  pq_dim = pq_alignment.pq_dim;
  pq_bits = pq_alignment.pq_bits;

  std::unique_ptr<CuvsIvfPqIndexHandle> handle(new CuvsIvfPqIndexHandle());
  handle->res.reset(new CuvsResources());
  const std::size_t data_bytes =
    static_cast<std::size_t>(n_data) *
    static_cast<std::size_t>(n_features) *
    sizeof(float);
  handle->dataset.reset(new DeviceBuffer(handle->res->get(), data_bytes));
  cuda_check(
    cudaMemcpy(handle->dataset->get(), xb.data, data_bytes, cudaMemcpyHostToDevice),
    "cudaMemcpy(dataset)"
  );

  int64_t dataset_shape[2] = {n_data, n_features};
  DLManagedTensor dataset_tensor = make_tensor(
    handle->dataset->get(), dataset_shape, 2, kDLCUDA, kDLFloat, 32
  );

  IvfPqIndexParams index_params;
  index_params.get()->metric = L2Expanded;
  index_params.get()->add_data_on_build = true;
  index_params.get()->n_lists = static_cast<uint32_t>(n_lists);
  index_params.get()->pq_bits = static_cast<uint32_t>(pq_bits);
  index_params.get()->pq_dim = static_cast<uint32_t>(pq_dim);
  index_params.get()->conservative_memory_allocation = true;

  handle->index.reset(new IvfPqIndex());
  cuvs_check(
    cuvsIvfPqBuild(
      handle->res->get(),
      index_params.get(),
      &dataset_tensor,
      handle->index->get()
    ),
    "cuvsIvfPqBuild"
  );

  int64_t actual_pq_dim = pq_dim;
  int64_t actual_pq_bits = pq_bits;
  cuvsIvfPqIndexGetPqDim(handle->index->get(), &actual_pq_dim);
  cuvsIvfPqIndexGetPqBits(handle->index->get(), &actual_pq_bits);

  handle->n = n_data;
  handle->p = n_features;
  handle->n_lists = n_lists;
  handle->n_probes = n_probes;
  handle->requested_n_lists = requested_n_lists;
  handle->requested_n_probes = requested_n_probes;
  handle->pq_dim = static_cast<int>(actual_pq_dim);
  handle->pq_bits = static_cast<int>(actual_pq_bits);
  handle->requested_pq_dim = requested_pq_dim;
  handle->requested_pq_bits = requested_pq_bits;
  handle->pq_parameters_adjusted =
    requested_pq_dim != handle->pq_dim ||
    requested_pq_bits != handle->pq_bits;
  handle->pq_alignment_adjusted = pq_alignment.adjusted;
  handle->pq_alignment_rule = std::string(pq_alignment.rule);
  handle->input_layout = xb.layout;
  handle->input_owns_data = xb.owns_data;
  handle->compatibility_conversion = xb.compatibility_conversion;

  Rcpp::XPtr<CuvsIvfPqIndexHandle> ptr(handle.release(), true);
  ptr.attr("class") = Rcpp::CharacterVector::create(
    "faissR_cuvs_ivfpq_index",
    "faissR_cuvs_index"
  );
  ptr.attr("kind") = "ivfpq_fastscan";
  ptr.attr("index_type") = "cuVS_IVF_PQExternalPtr";
  ptr.attr("n") = n_data;
  ptr.attr("p") = n_features;
  ptr.attr("n_lists") = n_lists;
  ptr.attr("nlist") = n_lists;
  ptr.attr("n_probes") = n_probes;
  ptr.attr("nprobe") = n_probes;
  ptr.attr("pq_dim") = static_cast<int>(actual_pq_dim);
  ptr.attr("pq_bits") = static_cast<int>(actual_pq_bits);
  ptr.attr("requested_n_lists") = requested_n_lists;
  ptr.attr("requested_n_probes") = requested_n_probes;
  ptr.attr("requested_pq_dim") = requested_pq_dim;
  ptr.attr("requested_pq_bits") = requested_pq_bits;
  ptr.attr("pq_parameters_adjusted") =
    requested_pq_dim != static_cast<int>(actual_pq_dim) ||
    requested_pq_bits != static_cast<int>(actual_pq_bits);
  ptr.attr("pq_alignment_adjusted") = pq_alignment.adjusted;
  ptr.attr("pq_alignment_rule") = std::string(pq_alignment.rule);
  ptr.attr("input_type") = "float32";
  ptr.attr("input_layout") = xb.layout;
  ptr.attr("input_owns_data") = xb.owns_data;
  ptr.attr("float32_compatibility_conversion") = xb.compatibility_conversion;
  ptr.attr("index_residency") = "gpu_persistent";
  ptr.attr("gpu_index_persistent") = true;
  ptr.attr("gpu_resources_persistent") = true;
  ptr.attr("dataset_residency") = "gpu_device_buffer";
  return ptr;
#endif
}

List cuvs_ivf_pq_index_search_float32_impl(SEXP index_ptr,
                                           SEXP points,
                                           int k,
                                           bool exclude_self,
                                           int n_probes,
                                           bool query_is_index_data,
                                           bool cache_query_device_buffer,
                                           std::string query_cache_key,
                                           std::string distance_storage) {
#ifndef FAISSR_HAS_CUVS_IVF_PQ
  (void)index_ptr;
  (void)points;
  (void)k;
  (void)exclude_self;
  (void)n_probes;
  (void)query_is_index_data;
  (void)cache_query_device_buffer;
  (void)query_cache_key;
  (void)distance_storage;
  Rcpp::stop(
    "Direct cuVS float32 IVF-PQ fitted-index search is not available. "
    "Reinstall faissR with RAPIDS cuVS visible to configure, for example "
    "FAISSR_USE_CUVS=1 and CUVS_HOME=/path/to/cuvs."
  );
#else
  if (k < 1) {
    Rcpp::stop("k must be positive");
  }
  Rcpp::XPtr<CuvsIvfPqIndexHandle> handle(index_ptr);
  if (handle.get() == nullptr || handle->index.get() == nullptr ||
      handle->dataset.get() == nullptr || handle->res.get() == nullptr) {
    Rcpp::stop("cuVS IVF-PQ index pointer is not valid");
  }
  if (k > handle->n) {
    Rcpp::stop("k must not exceed the fitted cuVS IVF-PQ index size");
  }
  if (exclude_self && !query_is_index_data) {
    Rcpp::stop("self-neighbor exclusion requires points to be the fitted data");
  }

  MatrixViewF32 xq;
  void* query_ptr = handle->dataset->get();
  DeviceBuffer query_d;
  int n_points = handle->n;
  bool query_uses_index_dataset_buffer = query_is_index_data;
  bool query_device_buffer_cached = false;
  bool query_device_buffer_reused = query_is_index_data;
  bool query_host_to_device_copy = false;
  std::string query_device_cache_status = query_is_index_data ? "index_dataset" : "disabled";
  std::string query_residency = query_is_index_data ?
    "fitted_dataset_device_buffer" :
    "transient_gpu_device_buffer";
  std::string query_input_layout = query_is_index_data ?
    (handle->input_layout + ";fitted_index_query:dataset_device_buffer") :
    "unknown";
  bool query_input_owns_data = false;
  bool query_compatibility_conversion = query_is_index_data ?
    handle->compatibility_conversion :
    false;
  const bool float_distances = wants_float_distance_storage(distance_storage);
  if (!query_is_index_data) {
    Rcpp::IntegerVector query_dims = matrix_dims_from_object(points, "points");
    n_points = query_dims[0];
    if (query_dims[1] != handle->p) {
      Rcpp::stop("points must have the same number of columns as the fitted cuVS IVF-PQ index");
    }
    const std::size_t query_bytes =
      static_cast<std::size_t>(n_points) *
      static_cast<std::size_t>(handle->p) *
      sizeof(float);
    const bool can_reuse_query =
      cache_query_device_buffer &&
      !query_cache_key.empty() &&
      handle->query.get() != nullptr &&
      handle->query_cache_key == query_cache_key &&
      handle->query_n == n_points &&
      handle->query_p == handle->p &&
      handle->query_bytes == query_bytes;
    if (can_reuse_query) {
      query_ptr = handle->query->get();
      query_device_buffer_cached = true;
      query_device_buffer_reused = true;
      query_device_cache_status = "hit";
      query_residency = "cached_gpu_device_buffer";
      query_input_layout = handle->input_layout +
        ";fitted_index_query:" + handle->query_input_layout +
        ";cached_device_buffer";
      query_input_owns_data = false;
      query_compatibility_conversion =
        handle->compatibility_conversion || handle->query_compatibility_conversion;
      handle->query_cache_hit_count += 1;
    } else {
      xq = make_float32_matrix_view(points, "points");
      refresh_float32_matrix_view_pointer(xq);
      query_input_layout = handle->input_layout +
        ";fitted_index_query:" + xq.layout;
      query_input_owns_data = xq.owns_data;
      query_compatibility_conversion =
        handle->compatibility_conversion || xq.compatibility_conversion;
      DeviceBuffer* target_query = &query_d;
      bool store_query_in_handle = false;
      if (cache_query_device_buffer && !query_cache_key.empty()) {
        handle->query.reset(new DeviceBuffer());
        target_query = handle->query.get();
        store_query_in_handle = true;
        query_device_buffer_cached = true;
        query_device_cache_status = "stored";
        query_residency = "cached_gpu_device_buffer";
      }
      target_query->reset(handle->res->get(), query_bytes);
      cuda_check(
        cudaMemcpy(target_query->get(), xq.data, query_bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(queries)"
      );
      query_host_to_device_copy = true;
      handle->query_upload_count += 1;
      if (store_query_in_handle) {
        handle->query_cache_key = query_cache_key;
        handle->query_input_layout = xq.layout;
        handle->query_input_owns_data = xq.owns_data;
        handle->query_compatibility_conversion = xq.compatibility_conversion;
        handle->query_n = n_points;
        handle->query_p = handle->p;
        handle->query_bytes = query_bytes;
      }
      query_ptr = target_query->get();
      if (!query_device_buffer_cached) {
        query_device_cache_status = "disabled";
        query_residency = "transient_gpu_device_buffer";
      }
    }
  }

  const bool self_query = query_is_index_data;
  const int search_k = exclude_self ? std::min(handle->n, k + 1) : k;
  const int requested_n_probes = n_probes;
  n_probes = std::max(1, std::min(n_probes, handle->n_lists));

  IvfPqSearchParams search_params;
  search_params.get()->n_probes = static_cast<uint32_t>(n_probes);

  const CuvsIvfBatchSize batch_info = cuvs_ivf_batch_size(n_points);
  const int batch_size = batch_info.actual;
  DeviceBuffer neighbors_d(
    handle->res->get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(int64_t)
  );
  DeviceBuffer distances_d(
    handle->res->get(),
    static_cast<std::size_t>(batch_size) * search_k * sizeof(float)
  );

  std::vector<int64_t> labels(static_cast<std::size_t>(n_points) * search_k);
  std::vector<float> distances(static_cast<std::size_t>(n_points) * search_k);

  for (int offset = 0; offset < n_points; offset += batch_size) {
    const int current_batch = std::min(batch_size, n_points - offset);
    int64_t query_shape[2] = {current_batch, handle->p};
    int64_t output_shape[2] = {current_batch, search_k};
    char* batch_query_ptr = static_cast<char*>(query_ptr) +
      static_cast<std::size_t>(offset) * handle->p * sizeof(float);
    DLManagedTensor query_tensor = make_tensor(
      batch_query_ptr, query_shape, 2, kDLCUDA, kDLFloat, 32
    );
    DLManagedTensor neighbors_tensor = make_tensor(
      neighbors_d.get(), output_shape, 2, kDLCUDA, kDLInt, 64
    );
    DLManagedTensor distances_tensor = make_tensor(
      distances_d.get(), output_shape, 2, kDLCUDA, kDLFloat, 32
    );

    cuvs_check(
      cuvsIvfPqSearch(
        handle->res->get(),
        search_params.get(),
        handle->index->get(),
        &query_tensor,
        &neighbors_tensor,
        &distances_tensor
      ),
      "cuvsIvfPqSearch"
    );
    cuda_sync("cudaDeviceSynchronize");

    const std::size_t batch_values =
      static_cast<std::size_t>(current_batch) * search_k;
    const std::size_t out_offset =
      static_cast<std::size_t>(offset) * search_k;
    cuda_check(
      cudaMemcpy(
        labels.data() + out_offset,
        neighbors_d.get(),
        batch_values * sizeof(int64_t),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(neighbors)"
    );
    cuda_check(
      cudaMemcpy(
        distances.data() + out_offset,
        distances_d.get(),
        batch_values * sizeof(float),
        cudaMemcpyDeviceToHost
      ),
      "cudaMemcpy(distances)"
    );
  }

  List out = format_int64_result(
    labels,
    distances,
    n_points,
    search_k,
    k,
    self_query,
    exclude_self,
    "cuVS_IVF_PQExternalPtr",
    false,
    false,
    float_distances
  );
  out["index_type"] = "cuVS_IVF_PQExternalPtr";
  out["index_reused"] = true;
  out["index_n"] = handle->n;
  out["index_p"] = handle->p;
  out["index_trained"] = true;
  out["index_training_reused"] = true;
  out["centroids_reused"] = true;
  out["inverted_lists_reused"] = true;
  out["vectors_reused"] = true;
  out["pq_codebooks_reused"] = true;
  out["pq_codes_reused"] = true;
  out["pq_training_reused"] = true;
  out["build_train_call_count"] = 1;
  out["search_train_call_count"] = 0;
  out["build_pq_train_call_count"] = 1;
  out["search_pq_train_call_count"] = 0;
  out["query_n"] = n_points;
  out["batch_query"] = true;
  out["query_call_count"] = static_cast<int>(
    (n_points + batch_size - 1) / batch_size
  );
  out["n_lists"] = handle->n_lists;
  out["nlist"] = handle->n_lists;
  out["n_probes"] = n_probes;
  out["nprobe"] = n_probes;
  out["build_nprobe"] = handle->n_probes;
  out["search_nprobe"] = n_probes;
  out["requested_n_lists"] = handle->requested_n_lists;
  out["requested_nlist"] = handle->requested_n_lists;
  out["requested_n_probes"] = requested_n_probes;
  out["requested_nprobe"] = requested_n_probes;
  out["pq_dim"] = handle->pq_dim;
  out["pq_bits"] = handle->pq_bits;
  out["requested_pq_dim"] = handle->requested_pq_dim;
  out["requested_pq_bits"] = handle->requested_pq_bits;
  out["pq_parameters_adjusted"] = handle->pq_parameters_adjusted;
  out["pq_alignment_adjusted"] = handle->pq_alignment_adjusted;
  out["pq_alignment_rule"] = handle->pq_alignment_rule;
  annotate_cuvs_ivf_batch_metadata(out, batch_info, n_points);
  out["input_type"] = "float32";
  out["input_layout"] = query_input_layout;
  out["input_owns_data"] = query_input_owns_data;
  out["index_input_owns_data"] = handle->input_owns_data;
  out["float32_compatibility_conversion"] = query_compatibility_conversion;
  annotate_cuvs_gpu_residency(
    out, "gpu_persistent", query_is_index_data, handle->n, n_points, handle->p,
    search_k, true, true, 0, true
  );
  out["gpu_index_persistent"] = true;
  out["gpu_resources_reused"] = true;
  out["gpu_resource_scope"] = "externalptr_cuvs_resources";
  out["dataset_residency"] = "gpu_device_buffer";
  out["query_residency"] = query_residency;
  out["query_uses_index_dataset_buffer"] = query_uses_index_dataset_buffer;
  out["query_device_buffer_cached"] = query_device_buffer_cached;
  out["query_device_buffer_reused"] = query_device_buffer_reused;
  out["query_device_cache_status"] = query_device_cache_status;
  out["query_host_to_device_copies"] = query_host_to_device_copy ? 1 : 0;
  out["index_build_host_to_device_copies"] = 1;
  out["query_upload_count"] = handle->query_upload_count;
  out["query_cache_hit_count"] = handle->query_cache_hit_count;
  out["host_device_traffic_policy"] =
    "persistent_index_dataset_gpu_buffer;cache_repeated_query_gpu_buffer";
  return out;
#endif
}

List cuvs_kmeans_impl(NumericMatrix data,
                      int centers,
                      int max_iter,
                      int n_init,
                      double tol,
                      int64_t streaming_batch_size,
                      bool kmeans_plus_plus) {
#ifndef FAISSR_HAS_CUVS_KMEANS
  Rcpp::stop(
    "cuVS k-means is not available in this cuVS installation. Reinstall cuVS "
    "with cuvs/cluster/kmeans.h."
  );
#else
  if (data.nrow() < 1 || data.ncol() < 1) {
    Rcpp::stop("data must have at least one row and one column");
  }
  const int n = data.nrow();
  const int p = data.ncol();
  if (centers < 1 || centers > n) {
    Rcpp::stop("centers must be in [1, nrow(data)]");
  }
  max_iter = std::max(1, max_iter);
  n_init = std::max(1, n_init);
  if (!std::isfinite(tol) || tol < 0.0) tol = 1e-4;
  if (streaming_batch_size < 0) streaming_batch_size = 0;

  std::vector<float> xb;
  copy_row_major_float(data, xb);

  CuvsResources res;
  KMeansParams params;
  params.get()->metric = L2Expanded;
  params.get()->n_clusters = centers;
  params.get()->init = kmeans_plus_plus ? KMeansPlusPlus : Random;
  params.get()->max_iter = max_iter;
  params.get()->tol = tol;
  params.get()->n_init = n_init;
  params.get()->streaming_batch_size = streaming_batch_size;

  int64_t x_shape[2] = {n, p};
  DeviceBuffer x_d(
    res.get(),
    xb.size() * sizeof(float)
  );
  cuda_check(
    cudaMemcpy(
      x_d.get(),
      xb.data(),
      xb.size() * sizeof(float),
      cudaMemcpyHostToDevice
    ),
    "cudaMemcpy(kmeans data)"
  );
  DLManagedTensor x_device_tensor = make_tensor(
    x_d.get(), x_shape, 2, kDLCUDA, kDLFloat, 32
  );

  DeviceBuffer centroids_d(
    res.get(),
    static_cast<std::size_t>(centers) * p * sizeof(float)
  );
  cuda_check(
    cudaMemset(centroids_d.get(), 0, static_cast<std::size_t>(centers) * p * sizeof(float)),
    "cudaMemset(centroids)"
  );
  int64_t centroids_shape[2] = {centers, p};
  DLManagedTensor centroids_tensor = make_tensor(
    centroids_d.get(), centroids_shape, 2, kDLCUDA, kDLFloat, 32
  );

  double inertia = 0.0;
  int n_iter = 0;
  cuvs_check(
    cuvsKMeansFit(
      res.get(),
      params.get(),
      &x_device_tensor,
      nullptr,
      &centroids_tensor,
      &inertia,
      &n_iter
    ),
    "cuvsKMeansFit"
  );
  cuda_sync("cuvsKMeansFit");

  std::vector<float> centroids(
    static_cast<std::size_t>(centers) * p,
    0.0f
  );
  cuda_check(
    cudaMemcpy(
      centroids.data(),
      centroids_d.get(),
      centroids.size() * sizeof(float),
      cudaMemcpyDeviceToHost
    ),
    "cudaMemcpy(centroids)"
  );

  DeviceBuffer labels_d(res.get(), static_cast<std::size_t>(n) * sizeof(int));
  int64_t labels_shape[1] = {n};
  DLManagedTensor labels_tensor = make_tensor(
    labels_d.get(), labels_shape, 1, kDLCUDA, kDLInt, 32
  );
  double predict_inertia = 0.0;
  cuvs_check(
    cuvsKMeansPredict(
      res.get(),
      params.get(),
      &x_device_tensor,
      nullptr,
      &centroids_tensor,
      &labels_tensor,
      false,
      &predict_inertia
    ),
    "cuvsKMeansPredict"
  );
  cuda_sync("cuvsKMeansPredict");

  std::vector<int> labels(static_cast<std::size_t>(n), 0);
  cuda_check(
    cudaMemcpy(
      labels.data(),
      labels_d.get(),
      labels.size() * sizeof(int),
      cudaMemcpyDeviceToHost
    ),
    "cudaMemcpy(labels)"
  );

  NumericMatrix center_matrix(centers, p);
  for (int c = 0; c < p; ++c) {
    for (int r = 0; r < centers; ++r) {
      center_matrix(r, c) = centroids[static_cast<std::size_t>(r) * p + c];
    }
  }

  Rcpp::IntegerVector cluster(n);
  Rcpp::IntegerVector size(centers);
  Rcpp::NumericVector withinss(centers);
  double total = 0.0;
  for (int i = 0; i < n; ++i) {
    const int label = labels[static_cast<std::size_t>(i)];
    if (label < 0 || label >= centers) {
      Rcpp::stop("cuVS k-means returned an invalid cluster label");
    }
    cluster[i] = label + 1;
    size[label] += 1;
    double dist = 0.0;
    const std::size_t row_offset = static_cast<std::size_t>(i) * p;
    const std::size_t center_offset = static_cast<std::size_t>(label) * p;
    for (int j = 0; j < p; ++j) {
      const double diff = static_cast<double>(xb[row_offset + j]) -
        static_cast<double>(centroids[center_offset + j]);
      dist += diff * diff;
    }
    withinss[label] += dist;
    total += dist;
  }

  return List::create(
    Rcpp::Named("cluster") = cluster,
    Rcpp::Named("centers") = center_matrix,
    Rcpp::Named("withinss") = withinss,
    Rcpp::Named("tot.withinss") = std::isfinite(predict_inertia) ? predict_inertia : total,
    Rcpp::Named("size") = size,
    Rcpp::Named("iter") = n_iter,
    Rcpp::Named("backend_library") = "cuvs",
    Rcpp::Named("parameters") = List::create(
      Rcpp::Named("centers") = centers,
      Rcpp::Named("max_iter") = max_iter,
      Rcpp::Named("n_init") = n_init,
      Rcpp::Named("tol") = tol,
      Rcpp::Named("streaming_batch_size") = static_cast<double>(streaming_batch_size)
    )
  );
#endif
}

List cuvs_nndescent_self_knn_impl(NumericMatrix data,
                                  int k,
                                  int graph_degree,
                                  int intermediate_graph_degree,
                                  int max_iterations) {
  if (data.nrow() < 2) Rcpp::stop("data must have at least two rows");
  if (data.ncol() < 1) Rcpp::stop("data must have at least one column");
  if (k < 1 || k >= data.nrow()) {
    Rcpp::stop("k must be in [1, nrow(data) - 1]");
  }

  const int n_data = data.nrow();
  const int n_features = data.ncol();
  graph_degree = std::max(k, graph_degree);
  graph_degree = std::min(graph_degree, n_data - 1);
  intermediate_graph_degree = std::max(intermediate_graph_degree, graph_degree);
  intermediate_graph_degree = std::min(intermediate_graph_degree, n_data - 1);
  max_iterations = std::max(1, max_iterations);

  std::vector<float> xb;
  copy_row_major_float(data, xb);
  std::vector<uint32_t> graph(
    static_cast<std::size_t>(n_data) * graph_degree,
    0
  );
  std::vector<float> distances(
    static_cast<std::size_t>(n_data) * graph_degree,
    0.0f
  );

  CuvsResources res;
  int64_t dataset_shape[2] = {n_data, n_features};
  int64_t graph_shape[2] = {n_data, graph_degree};
  DLManagedTensor dataset_tensor = make_tensor(
    xb.data(), dataset_shape, 2, kDLCPU, kDLFloat, 32
  );
  DLManagedTensor graph_tensor = make_tensor(
    graph.data(), graph_shape, 2, kDLCPU, kDLUInt, 32
  );
  DLManagedTensor distances_tensor = make_tensor(
    distances.data(), graph_shape, 2, kDLCPU, kDLFloat, 32
  );

  NNDescentParams params;
  params.get()->metric = L2Expanded;
  params.get()->graph_degree = static_cast<std::size_t>(graph_degree);
  params.get()->intermediate_graph_degree =
    static_cast<std::size_t>(intermediate_graph_degree);
  params.get()->max_iterations = static_cast<std::size_t>(max_iterations);
  params.get()->return_distances = true;

  NNDescentIndex index;
  cuvs_check(
    cuvsNNDescentBuild(
      res.get(),
      params.get(),
      &dataset_tensor,
      nullptr,
      index.get()
    ),
    "cuvsNNDescentBuild"
  );
  cuvs_check(
    cuvsNNDescentIndexGetGraph(res.get(), index.get(), &graph_tensor),
    "cuvsNNDescentIndexGetGraph"
  );
  cuvs_check(
    cuvsNNDescentIndexGetDistances(res.get(), index.get(), &distances_tensor),
    "cuvsNNDescentIndexGetDistances"
  );
  cuda_sync("cudaDeviceSynchronize");

  List out = format_uint32_result(
    graph,
    distances,
    n_data,
    graph_degree,
    k,
    true,
    true,
    "cuVS_NNDescent",
    false
  );
  out["graph_degree"] = graph_degree;
  out["intermediate_graph_degree"] = intermediate_graph_degree;
  out["max_iterations"] = max_iterations;
  out["cuvs_nndescent_input_dtype"] = "float32";
  out["cuvs_nndescent_shared_memory_workaround"] = false;
  out["cuvs_nndescent_l2_norm_shared_bytes_fp32"] =
    static_cast<double>(nndescent_l2_norm_shared_bytes(n_features, sizeof(float)));
  out["cuvs_nndescent_l2_norm_shared_bytes_used"] =
    static_cast<double>(nndescent_l2_norm_shared_bytes(n_features, sizeof(float)));
  return out;
}

List cuvs_nndescent_self_float32_knn_impl(SEXP data,
                                          int k,
                                          int graph_degree,
                                          int intermediate_graph_degree,
                                          int max_iterations,
                                          std::string distance_storage) {
  MatrixViewF32 xb = make_float32_matrix_view(data, "data");
  if (xb.nrow < 2) Rcpp::stop("data must have at least two rows");
  if (xb.ncol < 1) Rcpp::stop("data must have at least one column");
  if (k < 1 || k >= xb.nrow) {
    Rcpp::stop("k must be in [1, nrow(data) - 1]");
  }

  const int n_data = xb.nrow;
  const int n_features = xb.ncol;
  graph_degree = std::max(k, graph_degree);
  graph_degree = std::min(graph_degree, n_data - 1);
  intermediate_graph_degree = std::max(intermediate_graph_degree, graph_degree);
  intermediate_graph_degree = std::min(intermediate_graph_degree, n_data - 1);
  max_iterations = std::max(1, max_iterations);
  const bool float_distances = wants_float_distance_storage(distance_storage);

  std::vector<uint32_t> graph(
    static_cast<std::size_t>(n_data) * graph_degree,
    0
  );
  std::vector<float> distances(
    static_cast<std::size_t>(n_data) * graph_degree,
    0.0f
  );

  CuvsResources res;
  int64_t dataset_shape[2] = {n_data, n_features};
  int64_t graph_shape[2] = {n_data, graph_degree};
  DLManagedTensor dataset_tensor = make_tensor(
    const_cast<float*>(xb.data), dataset_shape, 2, kDLCPU, kDLFloat, 32
  );
  DLManagedTensor graph_tensor = make_tensor(
    graph.data(), graph_shape, 2, kDLCPU, kDLUInt, 32
  );
  DLManagedTensor distances_tensor = make_tensor(
    distances.data(), graph_shape, 2, kDLCPU, kDLFloat, 32
  );

  NNDescentParams params;
  params.get()->metric = L2Expanded;
  params.get()->graph_degree = static_cast<std::size_t>(graph_degree);
  params.get()->intermediate_graph_degree =
    static_cast<std::size_t>(intermediate_graph_degree);
  params.get()->max_iterations = static_cast<std::size_t>(max_iterations);
  params.get()->return_distances = true;

  NNDescentIndex index;
  cuvs_check(
    cuvsNNDescentBuild(
      res.get(),
      params.get(),
      &dataset_tensor,
      nullptr,
      index.get()
    ),
    "cuvsNNDescentBuild"
  );
  cuvs_check(
    cuvsNNDescentIndexGetGraph(res.get(), index.get(), &graph_tensor),
    "cuvsNNDescentIndexGetGraph"
  );
  cuvs_check(
    cuvsNNDescentIndexGetDistances(res.get(), index.get(), &distances_tensor),
    "cuvsNNDescentIndexGetDistances"
  );
  cuda_sync("cudaDeviceSynchronize");

  List out = format_uint32_result(
    graph,
    distances,
    n_data,
    graph_degree,
    k,
    true,
    true,
    "cuVS_NNDescent",
    false,
    false,
    float_distances
  );
  out["graph_degree"] = graph_degree;
  out["intermediate_graph_degree"] = intermediate_graph_degree;
  out["max_iterations"] = max_iterations;
  out["cuvs_nndescent_input_dtype"] = "float32";
  out["cuvs_nndescent_shared_memory_workaround"] = false;
  out["cuvs_nndescent_l2_norm_shared_bytes_fp32"] =
    static_cast<double>(nndescent_l2_norm_shared_bytes(n_features, sizeof(float)));
  out["cuvs_nndescent_l2_norm_shared_bytes_used"] =
    static_cast<double>(nndescent_l2_norm_shared_bytes(n_features, sizeof(float)));
  MatrixViewF32 empty_points;
  annotate_float32_input(out, xb, empty_points, true);
  annotate_cuvs_gpu_residency(
    out, "host_tensor_nndescent", true, n_data, n_data, n_features,
    graph_degree, false, false, 0, false
  );
  return out;
}
