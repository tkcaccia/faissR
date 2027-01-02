#include <Rcpp.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using Rcpp::List;
using Rcpp::NumericMatrix;

extern "C" SEXP faissR_layout_radii_v1(SEXP layout, SEXP neighbors);

bool faiss_is_available_impl();
std::string faiss_info_json_impl();
List faiss_flat_knn_impl(NumericMatrix data,
                         NumericMatrix points,
                         int k,
                         bool exclude_self,
                         int n_threads);
List faiss_flat_float32_knn_impl(SEXP data,
                                 SEXP points,
                                 int k,
                                 bool exclude_self,
                                 int n_threads,
                                 std::string metric,
                                 std::string distance_storage);
List faiss_flat_pretransformed_float32_knn_impl(SEXP data,
                                                SEXP points,
                                                int k,
                                                bool exclude_self,
                                                int n_threads,
                                                std::string distance_storage);
List faiss_ivf_knn_impl(NumericMatrix data,
                        NumericMatrix points,
                        int k,
                        int nlist,
                        int nprobe,
                        std::string metric,
                        std::string distance_output,
                        bool exclude_self,
                        int n_threads);
List faiss_ivf_float32_knn_impl(SEXP data,
                                SEXP points,
                                int k,
                                int nlist,
                                int nprobe,
                                std::string metric,
                                std::string distance_output,
                                bool exclude_self,
                                int n_threads,
                                std::string distance_storage);
List faiss_flat_ip_knn_impl(NumericMatrix data,
                            NumericMatrix points,
                            int k,
                            bool exclude_self,
                            int n_threads);
List faiss_flat_normalized_ip_distance_knn_impl(NumericMatrix data,
                                                NumericMatrix points,
                                                int k,
                                                bool exclude_self,
                                                int n_threads);
List faiss_gpu_flat_knn_impl(NumericMatrix data,
                             NumericMatrix points,
                             int k,
                             bool exclude_self);
List faiss_gpu_flat_float32_knn_impl(SEXP data,
                                     SEXP points,
                                     int k,
                                     bool exclude_self,
                                     std::string metric,
                                     std::string distance_output,
                                     std::string distance_storage);
List faiss_gpu_bfknn_float32_gpu_impl(SEXP data,
                                      SEXP points,
                                      int k,
                                      bool exclude_self,
                                      std::string metric,
                                      std::string backend_used,
                                      std::string method);
List faiss_gpu_flat_ip_knn_impl(NumericMatrix data,
                                NumericMatrix points,
                                int k,
                                bool exclude_self);
List faiss_gpu_flat_normalized_ip_distance_knn_impl(NumericMatrix data,
                                                    NumericMatrix points,
                                                    int k,
                                                    bool exclude_self);
List faiss_ivfpq_knn_impl(NumericMatrix data,
                          NumericMatrix points,
                          int k,
                          int nlist,
                          int nprobe,
                          int pq_m,
                          int pq_nbits,
                          std::string metric,
                          std::string distance_output,
                          bool exclude_self,
                          int n_threads);
List faiss_ivfpq_float32_knn_impl(SEXP data,
                                  SEXP points,
                                  int k,
                                  int nlist,
                                  int nprobe,
                                  int pq_m,
                                  int pq_nbits,
                                  std::string metric,
                                  std::string distance_output,
                                  bool exclude_self,
                                  int n_threads,
                                  std::string distance_storage);
List faiss_ivfpq_fastscan_float32_knn_impl(SEXP data,
                                  SEXP points,
                                  int k,
                                  int nlist,
                                  int nprobe,
                                  int pq_m,
                                  std::string metric,
                                  std::string distance_output,
                                  int refine_factor,
                                  int bbs,
                                  bool exclude_self,
                                  int n_threads,
                                  std::string distance_storage);
List faiss_hnsw_knn_impl(NumericMatrix data,
                         NumericMatrix points,
                         int k,
                         int m,
                         int ef_construction,
                         int ef_search,
                         std::string metric,
                         std::string distance_output,
                         bool exclude_self,
                         int n_threads);
List faiss_hnsw_float32_knn_impl(SEXP data,
                                 SEXP points,
                                 int k,
                                 int m,
                                 int ef_construction,
                                 int ef_search,
                                 std::string metric,
                                 std::string distance_output,
                                 bool exclude_self,
                                 int n_threads,
                                 std::string distance_storage);
List faiss_hnsw_adaptive_knn_impl(SEXP data, SEXP query, int k,
                                  int m, int ef_construction,
                                  int initial_ef_search,
                                  double target_recall, int n_threads,
                                  std::string distance_storage,
                                  bool exclude_self);
SEXP faiss_hnsw_index_build_float32_impl(SEXP data,
                                         int m,
                                         int ef_construction,
                                         int ef_search,
                                         std::string metric,
                                         std::string distance_output,
                                         int n_threads);
SEXP faiss_hnsw_file_index_build_impl(SEXP file_spec, int m,
                                      int ef_construction,
                                      int n_threads, int chunk_rows);
void faiss_hnsw_index_save_impl(SEXP index_ptr, const std::string& path);
SEXP faiss_hnsw_index_load_impl(const std::string& path, int n_threads);
List faiss_hnsw_index_search_float32_impl(SEXP index_ptr,
                                          SEXP points,
                                          int k,
                                          bool exclude_self,
                                          int ef_search,
                                          int n_threads,
                                          std::string distance_storage);
List faiss_hnsw_index_calibrate_impl(SEXP index_ptr, SEXP points,
                                     Rcpp::IntegerVector self_ids, int k,
                                     double target_recall, int initial_ef,
                                     int n_threads, int max_ef,
                                     bool precise_reference);
SEXP faiss_index_build_float32_impl(SEXP data,
                                    std::string kind,
                                    int nlist,
                                    int nprobe,
                                    int pq_m,
                                    int pq_nbits,
                                    int graph_degree,
                                    int search_width,
                                    int build_type,
                                    int n_iter,
                                    std::string metric,
                                    std::string distance_output,
                                    int n_threads);
List faiss_index_search_float32_impl(SEXP index_ptr,
                                     SEXP points,
                                     int k,
                                     bool exclude_self,
                                     int search_width,
                                     int n_threads,
                                     std::string distance_storage);
List faiss_nsg_knn_impl(NumericMatrix data,
                        NumericMatrix points,
                        int k,
                        int r,
                        int search_l,
                        int build_type,
                        std::string metric,
                        std::string distance_output,
                        bool exclude_self,
                        int n_threads);
List faiss_nsg_float32_knn_impl(SEXP data,
                                SEXP points,
                                int k,
                                int r,
                                int search_l,
                                int build_type,
                                std::string metric,
                                std::string distance_output,
                                bool exclude_self,
                                int n_threads,
                                std::string distance_storage);
List faiss_nndescent_knn_impl(NumericMatrix data,
                              NumericMatrix points,
                              int k,
                              int graph_k,
                              int n_iter,
                              int search_l,
                              std::string metric,
                              std::string distance_output,
                              bool exclude_self,
                              int n_threads);
List faiss_nndescent_float32_knn_impl(SEXP data,
                                      SEXP points,
                                      int k,
                                      int graph_k,
                                      int n_iter,
                                      int search_l,
                                      std::string metric,
                                      std::string distance_output,
                                      bool exclude_self,
                                      int n_threads,
                                      std::string distance_storage);
List faiss_gpu_ivf_flat_knn_impl(NumericMatrix data,
                                 NumericMatrix points,
                                 int k,
                                 int nlist,
                                 int nprobe,
                                 std::string metric,
                                 std::string distance_output,
                                 bool exclude_self);
List faiss_gpu_ivf_flat_float32_knn_impl(SEXP data,
                                         SEXP points,
                                         int k,
                                         int nlist,
                                         int nprobe,
                                         std::string metric,
                                         std::string distance_output,
                                         bool exclude_self,
                                         std::string distance_storage);
List faiss_gpu_multi_knn_impl(SEXP data,
                              int k,
                              const std::string& method,
                              const std::vector<int>& devices,
                              int nlist,
                              int nprobe,
                              bool shard,
                              const std::string& distance_storage);
List faiss_gpu_metric_ivf_knn_impl(SEXP data,
                                   int k,
                                   const std::string& metric,
                                   const std::vector<int>& devices,
                                   int nlist,
                                   int nprobe);
List faiss_gpu_knn_retain_data_impl(SEXP result, SEXP data);
List faiss_gpu_multi_query_knn_impl(SEXP data,
                                    SEXP points,
                                    int k,
                                    bool exclude_self,
                                    const std::string& method,
                                    const std::vector<int>& devices,
                                    int nlist,
                                    int nprobe,
                                    bool shard,
                                    const std::string& distance_storage);
SEXP faiss_gpu_index_build_impl(SEXP data,
                                int k,
                                const std::string& method,
                                const std::vector<int>& devices,
                                int nlist,
                                int nprobe,
                                bool shard,
                                const std::string& metric);
SEXP faiss_gpu_index_set_nprobe_impl(SEXP index, int nprobe);
List faiss_gpu_index_search_impl(SEXP index,
                                 SEXP points,
                                 int k,
                                 const std::string& distance_storage);
List faiss_gpu_ivfpq_knn_impl(NumericMatrix data,
                              NumericMatrix points,
                              int k,
                              int nlist,
                              int nprobe,
                              int pq_m,
                              int pq_nbits,
                              std::string metric,
                              std::string distance_output,
                              bool exclude_self);
List faiss_gpu_ivfpq_float32_knn_impl(SEXP data,
                                      SEXP points,
                                      int k,
                                      int nlist,
                                      int nprobe,
                                      int pq_m,
                                      int pq_nbits,
                                      std::string metric,
                                      std::string distance_output,
                                      bool exclude_self,
                                      std::string distance_storage);
List faiss_gpu_cagra_knn_impl(NumericMatrix data,
                              NumericMatrix points,
                              int k,
                              int graph_degree,
                              int intermediate_graph_degree,
                              int search_width,
                              int itopk_size,
                              bool exclude_self);
List faiss_gpu_cagra_float32_knn_impl(SEXP data,
                                      SEXP points,
                                      int k,
                                      int graph_degree,
                                      int intermediate_graph_degree,
                                      int search_width,
                                      int itopk_size,
                                      bool exclude_self,
                                      std::string distance_storage);
List faiss_kmeans_impl(NumericMatrix data,
                       int centers,
                       int max_iter,
                       int nredo,
                       double tol,
                       int seed,
                       int n_threads,
                       bool kmeans_plus_plus);
List faiss_gpu_kmeans_impl(NumericMatrix data,
                           int centers,
                           int max_iter,
                           int nredo,
                           double tol,
                           int seed,
                           bool kmeans_plus_plus);

// [[Rcpp::export]]
bool faiss_available_cpp() {
  return faiss_is_available_impl();
}

// [[Rcpp::export]]
std::string faiss_info_json_cpp() {
  return faiss_info_json_impl();
}

// [[Rcpp::export]]
List nn_faiss_flat_cpp(NumericMatrix data,
                       NumericMatrix points,
                       int k,
                       bool exclude_self,
                       int n_threads) {
  return faiss_flat_knn_impl(data, points, k, exclude_self, n_threads);
}

// [[Rcpp::export]]
List nn_faiss_flat_float32_cpp(SEXP data,
                               SEXP points,
                               int k,
                               bool exclude_self,
                               int n_threads,
                               std::string metric,
                               std::string distance_storage) {
  return faiss_flat_float32_knn_impl(
    data, points, k, exclude_self, n_threads, metric, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_flat_pretransformed_float32_cpp(SEXP data,
                                              SEXP points,
                                              int k,
                                              bool exclude_self,
                                              int n_threads,
                                              std::string distance_storage) {
  return faiss_flat_pretransformed_float32_knn_impl(
    data, points, k, exclude_self, n_threads, distance_storage
  );
}

namespace {

std::string float32_backend_used(const std::string& metric) {
  if (metric == "cosine") return "faiss_flat_cosine";
  if (metric == "correlation") return "faiss_flat_correlation";
  return "faiss_flat_l2";
}

void maybe_convert_float32_distances(List& out, const std::string& distances) {
  std::string value = distances;
  if (value == "float32") value = "float";
  if (value != "double" && value != "float") {
    Rcpp::stop("`distances` must be either \"double\" or \"float\"");
  }
  if (value == "float") {
    Rcpp::Environment float_ns = Rcpp::Environment::namespace_env("float");
    Rcpp::Function fl = float_ns["fl"];
    if (!Rf_inherits(out["distances"], "float32")) {
      out["distances"] = fl(out["distances"]);
    }
    out["distance_type"] = "float32";
    out.attr("distance_type") = "float32";
  } else {
    out["distance_type"] = "double";
    out.attr("distance_type") = "double";
  }
}

List faissR_nn_float32_call_impl(SEXP x,
                                 SEXP k,
                                 SEXP backend,
                                 SEXP metric,
                                 SEXP include_self,
                                 SEXP n_threads,
                                 SEXP distances) {
  const int kk = Rcpp::as<int>(k);
  const std::string backend_value = Rcpp::as<std::string>(backend);
  const std::string metric_value = Rcpp::as<std::string>(metric);
  const bool include_self_value = Rcpp::as<bool>(include_self);
  const int n_threads_value = Rcpp::as<int>(n_threads);
  const std::string distances_value = Rcpp::as<std::string>(distances);
  if (metric_value != "euclidean" &&
      metric_value != "cosine" &&
      metric_value != "correlation") {
    Rcpp::stop(
      "`metric` must be one of \"euclidean\", \"cosine\", or \"correlation\""
    );
  }
  if (backend_value != "cpu" &&
      backend_value != "faiss" &&
      backend_value != "cpu_faiss" &&
      backend_value != "cpu_faiss_flat" &&
      backend_value != "flat" &&
      backend_value != "faiss_flat" &&
      backend_value != "faiss_flat_l2") {
    Rcpp::stop(
      "faissR_nn_float32_call currently exposes the CPU FAISS Flat float32 route"
    );
  }
  Rcpp::List out = faiss_flat_float32_knn_impl(
    x,
    x,
    kk,
    !include_self_value,
    n_threads_value,
    metric_value,
    distances_value
  );
  const std::string backend_used = float32_backend_used(metric_value);
  maybe_convert_float32_distances(out, distances_value);
  out["index_base"] = 1;
  out["metric"] = metric_value;
  out["backend_used"] = backend_used;
  out["distance_order"] = "smaller_is_better";
  out["similarity_materialized"] = false;
  if (metric_value == "euclidean") {
    out["distance_is_metric"] = true;
    out["distance_semantics"] = "euclidean_distance";
    out["distance_comparable_across_queries"] = true;
  } else if (metric_value == "cosine") {
    out["distance_is_metric"] = false;
    out["distance_semantics"] = "one_minus_cosine_similarity";
    out["distance_comparable_across_queries"] = true;
  } else if (metric_value == "correlation") {
    out["distance_is_metric"] = false;
    out["distance_semantics"] = "one_minus_row_centered_cosine_similarity";
    out["distance_comparable_across_queries"] = true;
  }
  // Adding list elements may reallocate the R vector, so attach metadata only
  // after the payload is complete.
  out.attr("index_base") = 1;
  out.attr("metric") = metric_value;
  out.attr("backend_used") = backend_used;
  out.attr("resolved_backend") = backend_used;
  out.attr("distance_type") = Rcpp::as<std::string>(out["distance_type"]);
  out.attr("distance_is_metric") = out["distance_is_metric"];
  out.attr("distance_semantics") = out["distance_semantics"];
  out.attr("distance_comparable_across_queries") =
    out["distance_comparable_across_queries"];
  out.attr("distance_order") = "smaller_is_better";
  out.attr("class") = Rcpp::CharacterVector::create("faissR_nn", "list");
  return out;
}

} // namespace

extern "C" SEXP faissR_nn_float32_call(SEXP x,
                                       SEXP k,
                                       SEXP backend,
                                       SEXP metric,
                                       SEXP include_self,
                                       SEXP n_threads) {
  BEGIN_RCPP
  return faissR_nn_float32_call_impl(
    x, k, backend, metric, include_self, n_threads, Rcpp::wrap("double")
  );
  END_RCPP
}

extern "C" SEXP faissR_nn_float32_call_output(SEXP x,
                                              SEXP k,
                                              SEXP backend,
                                              SEXP metric,
                                              SEXP include_self,
                                              SEXP n_threads,
                                              SEXP distances) {
  BEGIN_RCPP
  return faissR_nn_float32_call_impl(
    x, k, backend, metric, include_self, n_threads, distances
  );
  END_RCPP
}

extern "C" SEXP faissR_nn_cuda_tuned_gpu_call(SEXP x,
                                              SEXP k,
                                              SEXP method,
                                              SEXP metric,
                                              SEXP include_self,
                                              SEXP target_recall);

extern "C" SEXP faissR_gpu_multi_knn_v1(SEXP data,
                                        SEXP k,
                                        SEXP method,
                                        SEXP devices,
                                        SEXP nlist,
                                        SEXP nprobe,
                                        SEXP shard,
                                        SEXP distance_storage) {
  BEGIN_RCPP
  return faiss_gpu_multi_knn_impl(
    data, Rcpp::as<int>(k), Rcpp::as<std::string>(method),
    Rcpp::as<std::vector<int>>(devices), Rcpp::as<int>(nlist),
    Rcpp::as<int>(nprobe), Rcpp::as<bool>(shard),
    Rcpp::as<std::string>(distance_storage)
  );
  END_RCPP
}

extern "C" SEXP faissR_gpu_metric_ivf_knn_v1(SEXP data,
                                               SEXP k,
                                               SEXP metric,
                                               SEXP devices,
                                               SEXP nlist,
                                               SEXP nprobe) {
  BEGIN_RCPP
  return faiss_gpu_metric_ivf_knn_impl(
    data, Rcpp::as<int>(k), Rcpp::as<std::string>(metric),
    Rcpp::as<std::vector<int>>(devices), Rcpp::as<int>(nlist),
    Rcpp::as<int>(nprobe)
  );
  END_RCPP
}

extern "C" SEXP faissR_gpu_knn_retain_data_v1(SEXP result, SEXP data) {
  BEGIN_RCPP
  return faiss_gpu_knn_retain_data_impl(result, data);
  END_RCPP
}

extern "C" SEXP faissR_gpu_multi_query_knn_v1(SEXP data,
                                              SEXP points,
                                              SEXP k,
                                              SEXP method,
                                              SEXP devices,
                                              SEXP nlist,
                                              SEXP nprobe,
                                              SEXP shard,
                                              SEXP distance_storage) {
  BEGIN_RCPP
  return faiss_gpu_multi_query_knn_impl(
    data, points, Rcpp::as<int>(k), false,
    Rcpp::as<std::string>(method),
    Rcpp::as<std::vector<int>>(devices), Rcpp::as<int>(nlist),
    Rcpp::as<int>(nprobe), Rcpp::as<bool>(shard),
    Rcpp::as<std::string>(distance_storage)
  );
  END_RCPP
}

extern "C" SEXP faissR_gpu_index_build_v1(SEXP data,
                                           SEXP k,
                                           SEXP method,
                                           SEXP devices,
                                           SEXP nlist,
                                           SEXP nprobe,
                                           SEXP shard) {
  BEGIN_RCPP
  return faiss_gpu_index_build_impl(
    data, Rcpp::as<int>(k), Rcpp::as<std::string>(method),
    Rcpp::as<std::vector<int>>(devices), Rcpp::as<int>(nlist),
    Rcpp::as<int>(nprobe), Rcpp::as<bool>(shard), "euclidean"
  );
  END_RCPP
}

extern "C" SEXP faissR_gpu_index_search_v1(SEXP index,
                                            SEXP points,
                                            SEXP k,
                                            SEXP distance_storage) {
  BEGIN_RCPP
  return faiss_gpu_index_search_impl(
    index, points, Rcpp::as<int>(k),
    Rcpp::as<std::string>(distance_storage)
  );
  END_RCPP
}

extern "C" SEXP faissR_gpu_index_set_nprobe_v1(SEXP index,
                                                SEXP nprobe) {
  BEGIN_RCPP
  return faiss_gpu_index_set_nprobe_impl(
    index, Rcpp::as<int>(nprobe)
  );
  END_RCPP
}

extern "C" SEXP faissR_metal_knn_v1(SEXP data,
                                    SEXP k,
                                    SEXP method,
                                    SEXP metric,
                                    SEXP target_recall);
extern "C" SEXP faissR_metal_query_knn_v1(SEXP data,
                                          SEXP query,
                                          SEXP k,
                                          SEXP method,
                                          SEXP metric,
                                          SEXP target_recall);

// [[Rcpp::export]]
List nn_faiss_gpu_multi_cpp(SEXP data,
                            int k,
                            std::string method,
                            Rcpp::IntegerVector devices,
                            int nlist,
                            int nprobe,
                            bool shard = false,
                            std::string distance_storage = "float") {
  return faiss_gpu_multi_knn_impl(
    data, k, method, Rcpp::as<std::vector<int>>(devices),
    nlist, nprobe, shard, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_multi_query_cpp(SEXP data,
                                  SEXP points,
                                  int k,
                                  std::string method,
                                  Rcpp::IntegerVector devices,
                                  int nlist,
                                  int nprobe,
                                  bool shard = false,
                                  std::string distance_storage = "float") {
  return faiss_gpu_multi_query_knn_impl(
    data, points, k, false, method,
    Rcpp::as<std::vector<int>>(devices), nlist, nprobe,
    shard, distance_storage
  );
}

extern "C" SEXP faissR_hnsw_search_v1(SEXP data,
                                      SEXP query,
                                      SEXP n,
                                      SEXP p,
                                      SEXP k,
                                      SEXP target_recall,
                                      SEXP n_threads,
                                      SEXP distance_storage);
extern "C" SEXP faissR_hnsw_search_v2(SEXP data, SEXP query,
    SEXP n, SEXP p, SEXP k, SEXP target_recall,
    SEXP n_threads, SEXP distance_storage);
extern "C" SEXP faissR_hnsw_tune_v1(SEXP n, SEXP p, SEXP k,
    SEXP metric, SEXP target_recall);

extern "C" SEXP faissR_hnsw_index_build_v1(SEXP data, SEXP m,
    SEXP ef_construction, SEXP n_threads);
extern "C" SEXP faissR_hnsw_file_index_build_v1(SEXP file_spec, SEXP m,
    SEXP ef_construction, SEXP n_threads, SEXP chunk_rows);
extern "C" SEXP faissR_hnsw_index_search_v1(SEXP index, SEXP query,
    SEXP k, SEXP ef_search, SEXP n_threads);
extern "C" SEXP faissR_hnsw_index_save_v1(SEXP index, SEXP path);
extern "C" SEXP faissR_hnsw_index_load_v1(SEXP path, SEXP n_threads);
extern "C" SEXP faissR_hnsw_index_calibrate_v1(SEXP index, SEXP query,
    SEXP self_ids, SEXP k, SEXP target_recall, SEXP initial_ef,
    SEXP n_threads);
extern "C" SEXP faissR_hnsw_index_calibrate_v2(SEXP index, SEXP query,
    SEXP self_ids, SEXP k, SEXP target_recall, SEXP initial_ef,
    SEXP max_ef, SEXP n_threads);
extern "C" SEXP faissR_hnsw_index_calibrate_v3(SEXP index, SEXP query,
    SEXP self_ids, SEXP k, SEXP target_recall, SEXP initial_ef,
    SEXP max_ef, SEXP n_threads);
extern "C" SEXP faissR_flat_index_build_v1(SEXP data, SEXP n_threads);
extern "C" SEXP faissR_flat_index_search_v1(SEXP index, SEXP query,
    SEXP k, SEXP n_threads);
extern "C" SEXP faissR_matrix_knn_batch_v1(SEXP query, SEXP reference,
    SEXP row_ids, SEXP k, SEXP backend, SEXP method,
    SEXP reference_chunk, SEXP memory_limit, SEXP n_threads,
    SEXP exclude_self);
extern "C" SEXP faissR_matrix_knn_batch_v2(SEXP query, SEXP reference,
    SEXP row_ids, SEXP k, SEXP backend, SEXP method,
    SEXP reference_chunk, SEXP memory_limit, SEXP n_threads,
    SEXP exclude_self, SEXP devices);
extern "C" SEXP faissR_metal_file_flat_build_v1(SEXP source_spec,
    SEXP query_capacity, SEXP k, SEXP memory_limit);
extern "C" SEXP faissR_metal_file_flat_search_v1(SEXP pointer,
    SEXP query_spec, SEXP k);
extern "C" SEXP faissR_metal_file_ivf_v1(SEXP source_spec,
    SEXP k, SEXP target_recall, SEXP memory_limit);
extern "C" SEXP faissR_metal_file_ivf_plan_v1(SEXP source_spec,
    SEXP k, SEXP memory_limit);
extern "C" SEXP faissR_posting_search_v1(SEXP query, SEXP feature_path,
    SEXP ids_path, SEXP offsets_path, SEXP centers, SEXP first_row,
    SEXP count, SEXP k, SEXP nprobe, SEXP reference_chunk,
    SEXP n_threads, SEXP exclude_self, SEXP posting_rows, SEXP verbose);
extern "C" SEXP faissR_posting_distant_rows_v1(SEXP arguments);
extern "C" SEXP faissR_posting_build_v1(SEXP arguments);
extern "C" SEXP faissR_knn_rows_read_v1(SEXP arguments);
extern "C" SEXP faissR_reorder_posting_graph_v1(SEXP arguments);
extern "C" SEXP faissR_merge_knn_shard_v1(SEXP arguments);
extern "C" SEXP faissR_gpu_knn_sample_v1(SEXP result, SEXP rows);

extern "C" int faissR_cuda_anchor_borrow_v1(void*, const float*,
    const float*, int, int, char*, std::size_t);
extern "C" SEXP faissR_knn_select_v1(SEXP specification);
extern "C" SEXP faissR_cuvs_multi_cagra_v1(SEXP arguments);

extern "C" int faissR_c_api_version_impl() {
  return 1;
}

// [[Rcpp::init]]
void register_faissR_ccallables(DllInfo *dll) {
  R_forceSymbols(dll, TRUE);
  R_RegisterCCallable("faissR", "faissR_cuda_anchor_borrow_v1",
    (DL_FUNC) &faissR_cuda_anchor_borrow_v1);
  R_RegisterCCallable(
    "faissR", "faissR_knn_select_v1", (DL_FUNC) &faissR_knn_select_v1
  );
  R_RegisterCCallable("faissR", "faissR_cuvs_multi_cagra_v1",
    (DL_FUNC) &faissR_cuvs_multi_cagra_v1);
  R_RegisterCCallable(
    "faissR",
    "faissR_layout_radii_v1",
    (DL_FUNC) &faissR_layout_radii_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_c_api_version",
    (DL_FUNC) &faissR_c_api_version_impl
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_nn_float32_call",
    (DL_FUNC) &faissR_nn_float32_call
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_nn_float32_call_output",
    (DL_FUNC) &faissR_nn_float32_call_output
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_nn_cuda_tuned_gpu_call",
    (DL_FUNC) &faissR_nn_cuda_tuned_gpu_call
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_multi_knn_v1",
    (DL_FUNC) &faissR_gpu_multi_knn_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_metric_ivf_knn_v1",
    (DL_FUNC) &faissR_gpu_metric_ivf_knn_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_knn_retain_data_v1",
    (DL_FUNC) &faissR_gpu_knn_retain_data_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_multi_query_knn_v1",
    (DL_FUNC) &faissR_gpu_multi_query_knn_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_index_build_v1",
    (DL_FUNC) &faissR_gpu_index_build_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_index_search_v1",
    (DL_FUNC) &faissR_gpu_index_search_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_index_set_nprobe_v1",
    (DL_FUNC) &faissR_gpu_index_set_nprobe_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_gpu_knn_sample_v1",
    (DL_FUNC) &faissR_gpu_knn_sample_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_metal_knn_v1",
    (DL_FUNC) &faissR_metal_knn_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_metal_query_knn_v1",
    (DL_FUNC) &faissR_metal_query_knn_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_search_v1",
    (DL_FUNC) &faissR_hnsw_search_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_search_v2",
    (DL_FUNC) &faissR_hnsw_search_v2
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_tune_v1",
    (DL_FUNC) &faissR_hnsw_tune_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_index_build_v1",
    (DL_FUNC) &faissR_hnsw_index_build_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_file_index_build_v1",
    (DL_FUNC) &faissR_hnsw_file_index_build_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_index_search_v1",
    (DL_FUNC) &faissR_hnsw_index_search_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_index_save_v1",
    (DL_FUNC) &faissR_hnsw_index_save_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_index_load_v1",
    (DL_FUNC) &faissR_hnsw_index_load_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_index_calibrate_v1",
    (DL_FUNC) &faissR_hnsw_index_calibrate_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_index_calibrate_v2",
    (DL_FUNC) &faissR_hnsw_index_calibrate_v2
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_hnsw_index_calibrate_v3",
    (DL_FUNC) &faissR_hnsw_index_calibrate_v3
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_flat_index_build_v1",
    (DL_FUNC) &faissR_flat_index_build_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_flat_index_search_v1",
    (DL_FUNC) &faissR_flat_index_search_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_matrix_knn_batch_v1",
    (DL_FUNC) &faissR_matrix_knn_batch_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_matrix_knn_batch_v2",
    (DL_FUNC) &faissR_matrix_knn_batch_v2
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_metal_file_flat_build_v1",
    (DL_FUNC) &faissR_metal_file_flat_build_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_metal_file_flat_search_v1",
    (DL_FUNC) &faissR_metal_file_flat_search_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_metal_file_ivf_v1",
    (DL_FUNC) &faissR_metal_file_ivf_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_metal_file_ivf_plan_v1",
    (DL_FUNC) &faissR_metal_file_ivf_plan_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_posting_search_v1",
    (DL_FUNC) &faissR_posting_search_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_posting_distant_rows_v1",
    (DL_FUNC) &faissR_posting_distant_rows_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_posting_build_v1",
    (DL_FUNC) &faissR_posting_build_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_knn_rows_read_v1",
    (DL_FUNC) &faissR_knn_rows_read_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_reorder_posting_graph_v1",
    (DL_FUNC) &faissR_reorder_posting_graph_v1
  );
  R_RegisterCCallable(
    "faissR",
    "faissR_merge_knn_shard_v1",
    (DL_FUNC) &faissR_merge_knn_shard_v1
  );
}

// [[Rcpp::export]]
List nn_faiss_ivf_cpp(NumericMatrix data,
                      NumericMatrix points,
                      int k,
                      int nlist,
                      int nprobe,
                      std::string metric,
                      std::string distance_output,
                      bool exclude_self,
                      int n_threads) {
  return faiss_ivf_knn_impl(
    data, points, k, nlist, nprobe, metric, distance_output, exclude_self,
    n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_ivf_float32_cpp(SEXP data,
                              SEXP points,
                              int k,
                              int nlist,
                              int nprobe,
                              std::string metric,
                              std::string distance_output,
                              bool exclude_self,
                              int n_threads,
                              std::string distance_storage) {
  return faiss_ivf_float32_knn_impl(
    data, points, k, nlist, nprobe, metric, distance_output, exclude_self,
    n_threads, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_flat_ip_cpp(NumericMatrix data,
                          NumericMatrix points,
                          int k,
                          bool exclude_self,
                          int n_threads) {
  return faiss_flat_ip_knn_impl(data, points, k, exclude_self, n_threads);
}

// [[Rcpp::export]]
List nn_faiss_flat_normalized_ip_distance_cpp(NumericMatrix data,
                                              NumericMatrix points,
                                              int k,
                                              bool exclude_self,
                                              int n_threads) {
  return faiss_flat_normalized_ip_distance_knn_impl(
    data, points, k, exclude_self, n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_flat_cpp(NumericMatrix data,
                           NumericMatrix points,
                           int k,
                           bool exclude_self) {
  return faiss_gpu_flat_knn_impl(data, points, k, exclude_self);
}

// [[Rcpp::export]]
List nn_faiss_gpu_flat_float32_cpp(SEXP data,
                                   SEXP points,
                                   int k,
                                   bool exclude_self,
                                   std::string metric,
                                   std::string distance_output,
                                   std::string distance_storage) {
  return faiss_gpu_flat_float32_knn_impl(
    data, points, k, exclude_self, metric, distance_output, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_bfknn_float32_gpu_cpp(SEXP data,
                                        SEXP points,
                                        int k,
                                        bool exclude_self,
                                        std::string metric,
                                        std::string backend_used,
                                        std::string method) {
  return faiss_gpu_bfknn_float32_gpu_impl(
    data, points, k, exclude_self, metric, backend_used, method
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_flat_ip_cpp(NumericMatrix data,
                              NumericMatrix points,
                              int k,
                              bool exclude_self) {
  return faiss_gpu_flat_ip_knn_impl(data, points, k, exclude_self);
}

// [[Rcpp::export]]
List nn_faiss_gpu_flat_normalized_ip_distance_cpp(NumericMatrix data,
                                                  NumericMatrix points,
                                                  int k,
                                                  bool exclude_self) {
  return faiss_gpu_flat_normalized_ip_distance_knn_impl(
    data, points, k, exclude_self
  );
}

// [[Rcpp::export]]
List nn_faiss_ivfpq_cpp(NumericMatrix data,
                        NumericMatrix points,
                        int k,
                        int nlist,
                        int nprobe,
                        int pq_m,
                        int pq_nbits,
                        std::string metric,
                        std::string distance_output,
                        bool exclude_self,
                        int n_threads) {
  return faiss_ivfpq_knn_impl(
    data, points, k, nlist, nprobe, pq_m, pq_nbits, metric, distance_output,
    exclude_self, n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_ivfpq_float32_cpp(SEXP data,
                                SEXP points,
                                int k,
                                int nlist,
                                int nprobe,
                                int pq_m,
                                int pq_nbits,
                                std::string metric,
                                std::string distance_output,
                                bool exclude_self,
                                int n_threads,
                                std::string distance_storage) {
  return faiss_ivfpq_float32_knn_impl(
    data, points, k, nlist, nprobe, pq_m, pq_nbits, metric, distance_output,
    exclude_self, n_threads, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_ivfpq_fastscan_float32_cpp(SEXP data,
                                SEXP points,
                                int k,
                                int nlist,
                                int nprobe,
                                int pq_m,
                                std::string metric,
                                std::string distance_output,
                                int refine_factor,
                                int bbs,
                                bool exclude_self,
                                int n_threads,
                                std::string distance_storage) {
  return faiss_ivfpq_fastscan_float32_knn_impl(
    data, points, k, nlist, nprobe, pq_m, metric, distance_output,
    refine_factor, bbs, exclude_self, n_threads, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_hnsw_cpp(NumericMatrix data,
                       NumericMatrix points,
                       int k,
                       int m,
                       int ef_construction,
                       int ef_search,
                       std::string metric,
                       std::string distance_output,
                       bool exclude_self,
                       int n_threads) {
  return faiss_hnsw_knn_impl(
    data, points, k, m, ef_construction, ef_search, metric, distance_output,
    exclude_self, n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_hnsw_float32_cpp(SEXP data,
                               SEXP points,
                               int k,
                               int m,
                               int ef_construction,
                               int ef_search,
                               std::string metric,
                               std::string distance_output,
                               bool exclude_self,
                               int n_threads,
                               std::string distance_storage) {
  return faiss_hnsw_float32_knn_impl(
    data, points, k, m, ef_construction, ef_search, metric, distance_output,
    exclude_self, n_threads, distance_storage
  );
}

List nn_tune_faiss_hnsw_cpp(int n, int p, int k, std::string metric,
                            double target_recall, int m_option,
                            int ef_construction_option,
                            int ef_search_option, bool manual);

extern "C" SEXP faissR_hnsw_tune_v1(SEXP n, SEXP p, SEXP k,
    SEXP metric, SEXP target_recall) {
  BEGIN_RCPP
  return nn_tune_faiss_hnsw_cpp(
    Rcpp::as<int>(n), Rcpp::as<int>(p), Rcpp::as<int>(k),
    Rcpp::as<std::string>(metric), Rcpp::as<double>(target_recall),
    NA_INTEGER, NA_INTEGER, NA_INTEGER, false
  );
  END_RCPP
}

extern "C" SEXP faissR_hnsw_search_v1(SEXP data,
                                      SEXP query,
                                      SEXP n,
                                      SEXP p,
                                      SEXP k,
                                      SEXP target_recall,
                                      SEXP n_threads,
                                      SEXP distance_storage) {
  BEGIN_RCPP
  const bool self = Rf_isNull(query);
  if (self) query = data;
  const int neighbors = Rcpp::as<int>(k);
  const int threads = Rcpp::as<int>(n_threads);
  List params = nn_tune_faiss_hnsw_cpp(
    Rcpp::as<int>(n), Rcpp::as<int>(p), neighbors, "euclidean",
    Rcpp::as<double>(target_recall), NA_INTEGER, NA_INTEGER, NA_INTEGER,
    false
  );
  const int m = Rcpp::as<int>(params["m"]);
  const int ef_construction = Rcpp::as<int>(params["ef_construction"]);
  const int ef_search = Rcpp::as<int>(params["ef_search"]);
  List out;
  if (Rf_inherits(data, "float32") && Rf_inherits(query, "float32")) {
    out = nn_faiss_hnsw_float32_cpp(
      data, query, neighbors, m, ef_construction, ef_search,
      "euclidean", "euclidean", self, threads,
      Rcpp::as<std::string>(distance_storage)
    );
  } else {
    if (TYPEOF(data) != REALSXP || TYPEOF(query) != REALSXP) {
      Rcpp::stop("HNSW inputs must have matching double or float32 storage");
    }
    out = nn_faiss_hnsw_cpp(
      NumericMatrix(data), NumericMatrix(query), neighbors, m,
      ef_construction, ef_search, "euclidean", "euclidean", self,
      threads
    );
  }
  out["tuning_rule"] = params["rule"];
  return out;
  END_RCPP
}

extern "C" SEXP faissR_hnsw_search_v2(SEXP data, SEXP query,
    SEXP n, SEXP p, SEXP k, SEXP target_recall,
    SEXP n_threads, SEXP distance_storage) {
  BEGIN_RCPP
  const int neighbors = Rcpp::as<int>(k);
  const double target = Rcpp::as<double>(target_recall);
  List params = nn_tune_faiss_hnsw_cpp(
    Rcpp::as<int>(n), Rcpp::as<int>(p), neighbors, "euclidean",
    target, NA_INTEGER, NA_INTEGER, NA_INTEGER, false
  );
  List out = faiss_hnsw_adaptive_knn_impl(
    data, query, neighbors, Rcpp::as<int>(params["m"]),
    Rcpp::as<int>(params["ef_construction"]),
    Rcpp::as<int>(params["ef_search"]), target,
    Rcpp::as<int>(n_threads),
    Rcpp::as<std::string>(distance_storage), Rf_isNull(query)
  );
  out["tuning_rule"] = params["rule"];
  return out;
  END_RCPP
}

extern "C" SEXP faissR_hnsw_index_build_v1(SEXP data, SEXP m,
    SEXP ef_construction, SEXP n_threads) {
  BEGIN_RCPP
  if (!Rf_inherits(data, "float32")) {
    Rcpp::stop(
      "faissR_hnsw_index_build_v1 requires a float::fl()/float32 matrix"
    );
  }
  return faiss_hnsw_index_build_float32_impl(
    data, Rcpp::as<int>(m), Rcpp::as<int>(ef_construction),
    1, "euclidean", "euclidean", Rcpp::as<int>(n_threads)
  );
  END_RCPP
}

extern "C" SEXP faissR_hnsw_file_index_build_v1(SEXP file_spec, SEXP m,
    SEXP ef_construction, SEXP n_threads, SEXP chunk_rows) {
  BEGIN_RCPP
  return faiss_hnsw_file_index_build_impl(
    file_spec, Rcpp::as<int>(m), Rcpp::as<int>(ef_construction),
    Rcpp::as<int>(n_threads), Rcpp::as<int>(chunk_rows));
  END_RCPP
}

extern "C" SEXP faissR_hnsw_index_search_v1(SEXP index, SEXP query,
    SEXP k, SEXP ef_search, SEXP n_threads) {
  BEGIN_RCPP
  if (!Rf_inherits(query, "float32")) {
    Rcpp::stop(
      "faissR_hnsw_index_search_v1 requires a float::fl()/float32 query"
    );
  }
  return faiss_hnsw_index_search_float32_impl(
    index, query, Rcpp::as<int>(k), false,
    Rcpp::as<int>(ef_search), Rcpp::as<int>(n_threads), "double"
  );
  END_RCPP
}

extern "C" SEXP faissR_hnsw_index_save_v1(SEXP index, SEXP path) {
  BEGIN_RCPP
  faiss_hnsw_index_save_impl(index, Rcpp::as<std::string>(path));
  return R_NilValue;
  END_RCPP
}

extern "C" SEXP faissR_hnsw_index_load_v1(SEXP path, SEXP n_threads) {
  BEGIN_RCPP
  return faiss_hnsw_index_load_impl(
    Rcpp::as<std::string>(path), Rcpp::as<int>(n_threads));
  END_RCPP
}

extern "C" SEXP faissR_hnsw_index_calibrate_v1(SEXP index, SEXP query,
    SEXP self_ids, SEXP k, SEXP target_recall, SEXP initial_ef,
    SEXP n_threads) {
  BEGIN_RCPP
  if (!Rf_inherits(query, "float32")) {
    Rcpp::stop("HNSW calibration requires a float::fl()/float32 query");
  }
  return faiss_hnsw_index_calibrate_impl(
    index, query, Rcpp::as<Rcpp::IntegerVector>(self_ids),
    Rcpp::as<int>(k), Rcpp::as<double>(target_recall),
    Rcpp::as<int>(initial_ef), Rcpp::as<int>(n_threads), 1024, false
  );
  END_RCPP
}

extern "C" SEXP faissR_hnsw_index_calibrate_v2(SEXP index, SEXP query,
    SEXP self_ids, SEXP k, SEXP target_recall, SEXP initial_ef,
    SEXP max_ef, SEXP n_threads) {
  BEGIN_RCPP
  if (!Rf_inherits(query, "float32")) {
    Rcpp::stop("HNSW calibration requires a float::fl()/float32 query");
  }
  const int initial = Rcpp::as<int>(initial_ef);
  const int maximum = Rcpp::as<int>(max_ef);
  if (maximum < initial || maximum < Rcpp::as<int>(k)) {
    Rcpp::stop("HNSW max_ef must be at least initial_ef and k");
  }
  return faiss_hnsw_index_calibrate_impl(
    index, query, Rcpp::as<Rcpp::IntegerVector>(self_ids),
    Rcpp::as<int>(k), Rcpp::as<double>(target_recall),
    initial, Rcpp::as<int>(n_threads), maximum, false
  );
  END_RCPP
}

extern "C" SEXP faissR_hnsw_index_calibrate_v3(SEXP index, SEXP query,
    SEXP self_ids, SEXP k, SEXP target_recall, SEXP initial_ef,
    SEXP max_ef, SEXP n_threads) {
  BEGIN_RCPP
  if (!Rf_inherits(query, "float32")) {
    Rcpp::stop("HNSW calibration requires a float::fl()/float32 query");
  }
  const int initial = Rcpp::as<int>(initial_ef);
  const int maximum = Rcpp::as<int>(max_ef);
  if (maximum < initial || maximum < Rcpp::as<int>(k)) {
    Rcpp::stop("HNSW max_ef must be at least initial_ef and k");
  }
  return faiss_hnsw_index_calibrate_impl(
    index, query, Rcpp::as<Rcpp::IntegerVector>(self_ids),
    Rcpp::as<int>(k), Rcpp::as<double>(target_recall),
    initial, Rcpp::as<int>(n_threads), maximum, true
  );
  END_RCPP
}

extern "C" SEXP faissR_flat_index_build_v1(SEXP data, SEXP n_threads) {
  BEGIN_RCPP
  if (!Rf_inherits(data, "float32")) {
    Rcpp::stop(
      "faissR_flat_index_build_v1 requires a float::fl()/float32 matrix"
    );
  }
  return faiss_index_build_float32_impl(
    data, "flat", 1, 1, 1, 8, 0, 0, 0, 0,
    "euclidean", "euclidean", Rcpp::as<int>(n_threads)
  );
  END_RCPP
}

extern "C" SEXP faissR_flat_index_search_v1(SEXP index, SEXP query,
    SEXP k, SEXP n_threads) {
  BEGIN_RCPP
  if (!Rf_inherits(query, "float32")) {
    Rcpp::stop(
      "faissR_flat_index_search_v1 requires a float::fl()/float32 query"
    );
  }
  return faiss_index_search_float32_impl(
    index, query, Rcpp::as<int>(k), false, 0,
    Rcpp::as<int>(n_threads), "double"
  );
  END_RCPP
}

// [[Rcpp::export]]
SEXP nn_faiss_hnsw_index_build_float32_cpp(SEXP data,
                                           int m,
                                           int ef_construction,
                                           int ef_search,
                                           std::string metric,
                                           std::string distance_output,
                                           int n_threads) {
  return faiss_hnsw_index_build_float32_impl(
    data, m, ef_construction, ef_search, metric, distance_output, n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_hnsw_index_search_float32_cpp(SEXP index_ptr,
                                            SEXP points,
                                            int k,
                                            bool exclude_self,
                                            int ef_search,
                                            int n_threads,
                                            std::string distance_storage) {
  return faiss_hnsw_index_search_float32_impl(
    index_ptr, points, k, exclude_self, ef_search, n_threads, distance_storage
  );
}

// [[Rcpp::export]]
SEXP nn_faiss_index_build_float32_cpp(SEXP data,
                                      std::string kind,
                                      int nlist,
                                      int nprobe,
                                      int pq_m,
                                      int pq_nbits,
                                      int graph_degree,
                                      int search_width,
                                      int build_type,
                                      int n_iter,
                                      std::string metric,
                                      std::string distance_output,
                                      int n_threads) {
  return faiss_index_build_float32_impl(
    data,
    kind,
    nlist,
    nprobe,
    pq_m,
    pq_nbits,
    graph_degree,
    search_width,
    build_type,
    n_iter,
    metric,
    distance_output,
    n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_index_search_float32_cpp(SEXP index_ptr,
                                       SEXP points,
                                       int k,
                                       bool exclude_self,
                                       int search_width,
                                       int n_threads,
                                       std::string distance_storage) {
  return faiss_index_search_float32_impl(
    index_ptr,
    points,
    k,
    exclude_self,
    search_width,
    n_threads,
    distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_nsg_cpp(NumericMatrix data,
                      NumericMatrix points,
                      int k,
                      int r,
                      int search_l,
                      int build_type,
                      std::string metric,
                      std::string distance_output,
                      bool exclude_self,
                      int n_threads) {
  return faiss_nsg_knn_impl(
    data, points, k, r, search_l, build_type, metric, distance_output,
    exclude_self, n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_nsg_float32_cpp(SEXP data,
                              SEXP points,
                              int k,
                              int r,
                              int search_l,
                              int build_type,
                              std::string metric,
                              std::string distance_output,
                              bool exclude_self,
                              int n_threads,
                              std::string distance_storage) {
  return faiss_nsg_float32_knn_impl(
    data, points, k, r, search_l, build_type, metric, distance_output,
    exclude_self, n_threads, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_nndescent_cpp(NumericMatrix data,
                            NumericMatrix points,
                            int k,
                            int graph_k,
                            int n_iter,
                            int search_l,
                            std::string metric,
                            std::string distance_output,
                            bool exclude_self,
                            int n_threads) {
  return faiss_nndescent_knn_impl(
    data, points, k, graph_k, n_iter, search_l, metric, distance_output,
    exclude_self, n_threads
  );
}

// [[Rcpp::export]]
List nn_faiss_nndescent_float32_cpp(SEXP data,
                                    SEXP points,
                                    int k,
                                    int graph_k,
                                    int n_iter,
                                    int search_l,
                                    std::string metric,
                                    std::string distance_output,
                                    bool exclude_self,
                                    int n_threads,
                                    std::string distance_storage) {
  return faiss_nndescent_float32_knn_impl(
    data, points, k, graph_k, n_iter, search_l, metric, distance_output,
    exclude_self, n_threads, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_ivf_flat_cpp(NumericMatrix data,
                               NumericMatrix points,
                               int k,
                               int nlist,
                               int nprobe,
                               std::string metric,
                               std::string distance_output,
                               bool exclude_self) {
  return faiss_gpu_ivf_flat_knn_impl(
    data, points, k, nlist, nprobe, metric, distance_output, exclude_self
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_ivf_query_pilot_cpp(NumericMatrix data,
                                      NumericMatrix points,
                                      int k, int nlist, int nprobe,
                                      double target_recall,
                                      std::string distance_storage) {
  if (points.nrow() < 1 || points.ncol() != data.ncol() ||
      k < 1 || k >= data.nrow() || nlist < 1 || nlist > data.nrow() ||
      nprobe < 1 || nprobe > nlist ||
      !(target_recall == 0.90 || target_recall == 0.95 ||
        target_recall == 0.99) ||
      (distance_storage != "double" && distance_storage != "float")) {
    Rcpp::stop("Invalid CUDA IVF query pilot dimensions or controls.");
  }
  const int sample = std::min(points.nrow(), 128);
  NumericMatrix pilot_points(sample, points.ncol());
  Rcpp::IntegerVector pilot_rows(sample);
  for (int i = 0; i < sample; ++i) {
    const int row = sample == 1 ? 0 : static_cast<int>(std::round(
      static_cast<double>(i) * (points.nrow() - 1) / (sample - 1)));
    pilot_rows[i] = row + 1;
    for (int j = 0; j < points.ncol(); ++j) {
      pilot_points(i, j) = points(row, j);
    }
  }
  List exact = faiss_gpu_flat_knn_impl(data, pilot_points, k + 1, false);
  Rcpp::IntegerMatrix exact_ids(exact["indices"]);
  NumericMatrix exact_distances(exact["distances"]);
  for (int i = 0; i < sample; ++i) {
    if (std::abs(exact_distances(i, k - 1) -
                 exact_distances(i, k)) <= 1e-6) {
      Rcpp::stop("CUDA IVF query pilot has kth-boundary distance ties.");
    }
  }
  List built(faiss_gpu_index_build_impl(
    data, k, "ivf", std::vector<int>{0}, nlist, nprobe, false,
    "euclidean"));
  SEXP index = built["pointer"];
  std::vector<int> probes;
  std::vector<double> recalls;
  int probe = nprobe;
  double measured = NA_REAL;
  for (;;) {
    faiss_gpu_index_set_nprobe_impl(index, probe);
    List pilot = faiss_gpu_index_search_impl(
      index, pilot_points, k, "double");
    Rcpp::IntegerMatrix ids(pilot["indices"]);
    double matched = 0;
    for (int i = 0; i < sample; ++i) {
      for (int j = 0; j < k; ++j) {
        const int found = ids(i, j);
        for (int h = 0; h < k; ++h) {
          if (found == exact_ids(i, h)) {
            matched += 1;
            break;
          }
        }
      }
    }
    measured = matched / (static_cast<double>(sample) * k);
    probes.push_back(probe);
    recalls.push_back(measured);
    if (measured >= target_recall) break;
    if (probe == nlist) {
      Rcpp::stop("CUDA IVF query pilot missed recall at full probe width.");
    }
    probe = std::min(nlist, std::max(probe + 1, 2 * probe));
  }
  List out = faiss_gpu_index_search_impl(index, points, k,
                                         distance_storage);
  out["backend_used"] = "faiss_gpu_ivf_flat";
  out["target_recall"] = target_recall;
  out["pilot_recall"] = measured;
  out["pilot_rows"] = pilot_rows;
  out["pilot_reference_backend"] = "faiss_gpu_flat_exact";
  out["pilot_probe_trace"] = List::create(
    Rcpp::Named("nprobe") = Rcpp::wrap(probes),
    Rcpp::Named("recall") = Rcpp::wrap(recalls));
  out["target_met"] = true;
  return out;
}

// [[Rcpp::export]]
List nn_faiss_gpu_ivf_flat_float32_cpp(SEXP data,
                                       SEXP points,
                                       int k,
                                       int nlist,
                                       int nprobe,
                                       std::string metric,
                                       std::string distance_output,
                                       bool exclude_self,
                                       std::string distance_storage) {
  return faiss_gpu_ivf_flat_float32_knn_impl(
    data, points, k, nlist, nprobe, metric, distance_output, exclude_self,
    distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_ivfpq_cpp(NumericMatrix data,
                            NumericMatrix points,
                            int k,
                            int nlist,
                            int nprobe,
                            int pq_m,
                            int pq_nbits,
                            std::string metric,
                            std::string distance_output,
                            bool exclude_self) {
  return faiss_gpu_ivfpq_knn_impl(
    data, points, k, nlist, nprobe, pq_m, pq_nbits, metric, distance_output,
    exclude_self
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_ivfpq_float32_cpp(SEXP data,
                                    SEXP points,
                                    int k,
                                    int nlist,
                                    int nprobe,
                                    int pq_m,
                                    int pq_nbits,
                                    std::string metric,
                                    std::string distance_output,
                                    bool exclude_self,
                                    std::string distance_storage) {
  return faiss_gpu_ivfpq_float32_knn_impl(
    data, points, k, nlist, nprobe, pq_m, pq_nbits, metric, distance_output,
    exclude_self, distance_storage
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_cagra_cpp(NumericMatrix data,
                            NumericMatrix points,
                            int k,
                            int graph_degree,
                            int intermediate_graph_degree,
                            int search_width,
                            int itopk_size,
                            bool exclude_self) {
  return faiss_gpu_cagra_knn_impl(
    data,
    points,
    k,
    graph_degree,
    intermediate_graph_degree,
    search_width,
    itopk_size,
    exclude_self
  );
}

// [[Rcpp::export]]
List nn_faiss_gpu_cagra_float32_cpp(SEXP data,
                                    SEXP points,
                                    int k,
                                    int graph_degree,
                                    int intermediate_graph_degree,
                                    int search_width,
                                    int itopk_size,
                                    bool exclude_self,
                                    std::string distance_storage) {
  return faiss_gpu_cagra_float32_knn_impl(
    data, points, k, graph_degree, intermediate_graph_degree, search_width,
    itopk_size, exclude_self, distance_storage
  );
}

// [[Rcpp::export]]
List kmeans_faiss_cpp(NumericMatrix data,
                      int centers,
                      int max_iter,
                      int nredo,
                      double tol,
                      int seed,
                      int n_threads,
                      bool kmeans_plus_plus) {
  return faiss_kmeans_impl(
    data,
    centers,
    max_iter,
    nredo,
    tol,
    seed,
    n_threads,
    kmeans_plus_plus
  );
}

// [[Rcpp::export]]
List kmeans_faiss_gpu_cpp(NumericMatrix data,
                          int centers,
                          int max_iter,
                          int nredo,
                          double tol,
                          int seed,
                          bool kmeans_plus_plus) {
  return faiss_gpu_kmeans_impl(
    data,
    centers,
    max_iter,
    nredo,
    tol,
    seed,
    kmeans_plus_plus
  );
}
