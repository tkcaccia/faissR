internal_nn <- function(data,
                        points = data,
                        k,
                        backend,
                        exclude_self = FALSE,
                        n_threads = 1L,
                        metric = "euclidean",
                        tuning = "auto") {
  faissR:::nn_compute(
    data = data,
    points = points,
    k = k,
    backend = backend,
    points_missing = missing(points),
    exclude_self = exclude_self,
    n_threads = n_threads,
    metric = metric,
    tuning = tuning
    )
}
internal_nn_exclude_self <- function(data,
                                     k,
                                     backend,
                                     n_threads = 1L,
                                     metric = "euclidean",
                                     tuning = "auto") {
  faissR:::nn_compute(
    data = data,
    points = data,
    k = k,
    backend = backend,
    points_missing = TRUE,
    exclude_self = TRUE,
    n_threads = n_threads,
    metric = metric,
    tuning = tuning
    )
}



test_that("GPU-resident NN implementation enforces its public class contract", {
  nn_body <- paste(deparse(body(nn_gpu)), collapse = "\n")
  contract_body <- paste(
    deparse(body(faissR:::validate_nn_gpu_result)),
    collapse = "\n"
  )
  expect_match(nn_body, "finish_nn_gpu_result", fixed = TRUE)
  expect_match(contract_body, "faissR_gpu_knn", fixed = TRUE)
  expect_match(contract_body, "externalptr", fixed = TRUE)
  expect_match(contract_body, "indices_ptr", fixed = TRUE)
  expect_match(contract_body, "distances_ptr", fixed = TRUE)
})

test_that("FAISS resident result accounts for owned GPU buffers", {
  skip_if_not(faiss_gpu_available())
  set.seed(711L)
  x <- matrix(rnorm(128L), 32L, 4L)
  out <- nn_gpu(x, k = 3L, method = "exact", tuning = "off",
    exclude_self = TRUE)
  expect_identical(out$backend_used, "faiss_gpu_bfknn_l2")
  expect_identical(out$data_residency, "unavailable")
  expect_identical(out$result_residency, "cuda")
  expect_equal(out$resident_result_bytes, 32 * 3 * 8)
})



test_that("public high-level APIs use session-resolved backends and auto tuning", {
  nn_tuning_choices <- c("auto", "cache", "pilot", "fixed", "off", "none")
  kmeans_tuning_choices <- c("auto", "fixed", "off", "none")
  wrappers <- list(
    nn = formals(nn),
    knn = formals(knn),
    fast_kmeans = formals(fast_kmeans)
  )

  for (name in names(wrappers)) {
    f <- wrappers[[name]]
    expect_null(eval(f$backend), info = name)
    expect_equal(eval(f$tuning), if (identical(name, "fast_kmeans")) kmeans_tuning_choices else nn_tuning_choices, info = name)
  }

  predict_formals <- formals(getS3method("predict", "faissR_knn_model"))
  expect_null(eval(predict_formals$backend))
  expect_equal(eval(predict_formals$tuning), nn_tuning_choices)
})


test_that("nn returns exact euclidean neighbors", {
  x <- matrix(c(
    0, 0,
    1, 0,
    0, 2,
    3, 0
  ), ncol = 2, byrow = TRUE)

  out <- nn(x, x, k = 3, n_threads = 1L)
  expect_equal(dim(out$indices), c(4L, 3L))
  expect_equal(dim(out$distances), c(4L, 3L))
  expect_equal(out$indices[, 1], seq_len(nrow(x)))
  expect_equal(out$distances[, 1], rep(0, nrow(x)))

  d <- as.matrix(stats::dist(x))
  expected_idx <- t(apply(d, 1, order))[, 1:3]
  expected_dst <- matrix(0, nrow(x), 3)
  for (i in seq_len(nrow(x))) {
    expected_dst[i, ] <- d[i, expected_idx[i, ]]
  }
  expect_equal(unname(out$indices), unname(expected_idx))
  expect_equal(unname(out$distances), unname(expected_dst))
})

test_that("nn output distance storage can be requested explicitly", {
  x <- matrix(c(
    0, 0,
    1, 0,
    0, 1,
    2, 2
  ), ncol = 2, byrow = TRUE)

  out <- nn(x, x, k = 2L, backend = "cpu", method = "exact", output = "double", n_threads = 1L)
  expect_true(is.matrix(out$distances))
  expect_equal(out$index_base, 1L)
  expect_equal(out$distance_type, "double")
  expect_equal(out$metric, "euclidean")
  expect_equal(out$backend_used, attr(out, "resolved_backend"))
  expect_equal(attr(out, "distance_type"), "double")

  fout <- nn(x, x, k = 2L, backend = "cpu", method = "exact", output = "float", n_threads = 1L)
  expect_true(inherits(fout$distances, "float32"))
  expect_equal(fout$distance_type, "float32")
  expect_equal(fout$index_base, 1L)
  expect_equal(attr(fout, "distance_type"), "float32")

  if (faiss_available()) {
    dout <- nn(exclude_self = TRUE,
      x,
      k = 2L,
      backend = "cpu",
      method = "flat",
      distances = "float",
        n_threads = 1L
    )
    expect_true(inherits(dout$distances, "float32"))
    expect_equal(dout$input_type, "float32")
    expect_match(dout$input_layout, "r_double_column_major_to_row_major_float32", fixed = TRUE)
    expect_true(dout$input_owns_data)
    expect_equal(dout$backend_used, "faiss_flat_l2")
    expect_equal(dout$distance_type, "float32")
    expect_equal(attr(dout, "distance_type"), "float32")
  }

  expect_error(
    nn(x, x, k = 2L, backend = "cpu", method = "exact", output = "single", n_threads = 1L),
    "`output`"
  )
  expect_error(
    nn(x, x, k = 2L, backend = "cpu", method = "exact", output = "float", distances = "double", n_threads = 1L),
    "`output` and `distances`"
  )
})



test_that("ordinary double FAISS routes can stay float32 through output", {
  skip_if_not(faiss_available(), "FAISS is required for direct float32 FAISS output")

  old_cache <- getOption("faissR.cache_fitted_nn_indexes", NULL)
  on.exit(options(faissR.cache_fitted_nn_indexes = old_cache), add = TRUE)
  options(faissR.cache_fitted_nn_indexes = FALSE)

  set.seed(20260625)
  x <- matrix(rnorm(900 * 12), nrow = 900)
  methods <- c("flat", "ivf", "ivfpq")
  if (isTRUE(faissR:::faiss_fastscan_available())) {
    methods <- c(methods, "ivfpq_fastscan")
  }

  for (method in methods) {
    out <- nn(exclude_self = TRUE,
      x,
      k = 5L,
      backend = "cpu",
      method = method,
      metric = "euclidean",
      output = "float",
      n_threads = 2L
    )
    expect_true(inherits(out$distances, "float32"), info = method)
    expect_equal(out$distance_type, "float32", info = method)
    expect_equal(out$input_type, "float32", info = method)
    expect_equal(out$input_layout, "r_double_column_major_to_row_major_float32", info = method)
    expect_true(out$input_owns_data, info = method)
    expect_false(any(out$indices == row(out$indices), na.rm = TRUE), info = method)

    query <- nn(
      x,
      x[1:25, , drop = FALSE],
      k = 5L,
      backend = "cpu",
      method = method,
      metric = "euclidean",
      output = "float",
      n_threads = 2L
    )
    expect_true(inherits(query$distances, "float32"), info = paste("query", method))
    expect_equal(query$distance_type, "float32", info = paste("query", method))
    expect_equal(query$input_type, "float32", info = paste("query", method))
  }
})

test_that("CPU IVFPQ FastScan uses the float32 adapter for double and float32 inputs", {
  skip_if_not(faiss_available(), "FAISS is required for direct FastScan tests")
  skip_if_not(faissR:::faiss_fastscan_available(), "FAISS FastScan support is required")

  old_cache <- getOption("faissR.cache_fitted_nn_indexes", NULL)
  on.exit(options(faissR.cache_fitted_nn_indexes = old_cache), add = TRUE)
  options(faissR.cache_fitted_nn_indexes = FALSE)

  set.seed(20260626)
  x <- matrix(rnorm(900 * 12), nrow = 900L)

  out_double <- nn(exclude_self = TRUE,
    x,
    k = 5L,
    backend = "cpu",
    method = "ivfpq_fastscan",
    metric = "euclidean",
    output = "double",
    n_threads = 2L
  )
  expect_false(inherits(out_double$distances, "float32"))
  expect_equal(out_double$input_type, "float32")
  expect_equal(out_double$input_layout, "r_double_column_major_to_row_major_float32")
  expect_true(out_double$input_owns_data)
  expect_true(out_double$float32_compatibility_conversion)
  expect_false(any(out_double$indices == row(out_double$indices), na.rm = TRUE))

  out_float_input <- nn(exclude_self = TRUE,
    float::fl(x),
    k = 5L,
    backend = "cpu",
    method = "ivfpq_fastscan",
    metric = "euclidean",
    output = "float",
    n_threads = 2L
  )
  expect_true(inherits(out_float_input$distances, "float32"))
  expect_equal(out_float_input$distance_type, "float32")
  expect_equal(out_float_input$input_type, "float32")
  expect_false(out_float_input$float32_compatibility_conversion)
  expect_false(any(out_float_input$indices == row(out_float_input$indices), na.rm = TRUE))
})

test_that("float32 input routes through FAISS Flat when float is installed", {
  skip_if_not(faiss_available(), "FAISS is required for float32 input")

  x <- matrix(c(
    0, 0,
    1, 0,
    0, 1,
    2, 2,
    3, 3
  ), ncol = 2, byrow = TRUE)
  xf <- float::fl(x)

  ref <- nn(exclude_self = TRUE, x, k = 2L, backend = "cpu", method = "flat", n_threads = 2L)
  out <- nn(exclude_self = TRUE, xf, k = 2L, backend = "cpu", method = "flat", n_threads = 2L)
  auto <- nn(exclude_self = TRUE, xf, k = 2L, backend = "cpu", method = "auto", n_threads = 2L)
  exact <- nn(exclude_self = TRUE, xf, k = 2L, backend = "cpu", method = "exact", n_threads = 2L)
  fout <- nn(exclude_self = TRUE,
    xf,
    k = 2L,
    backend = "cpu",
    method = "auto",
    output = "float",
    n_threads = 2L
  )

  expect_equal(out$indices, ref$indices)
  expect_equal(out$distances, ref$distances, tolerance = 1e-6)
  expect_equal(out$input_type, "float32")
  expect_equal(out$index_base, 1L)
  expect_equal(out$distance_type, "double")
  expect_equal(out$metric, "euclidean")
  expect_equal(out$backend_used, "faiss_flat_l2")
  expect_match(out$input_layout, "float32_column_major_payload_to_row_major", fixed = TRUE)
  expect_true(out$input_owns_data)
  expect_equal(attr(out, "distance_type"), "double")
  expect_equal(attr(out, "resolved_backend"), "faiss_flat_l2")
  expect_equal(auto$indices, ref$indices)
  expect_equal(auto$distances, ref$distances, tolerance = 1e-6)
  expect_equal(auto$backend_used, "faiss_flat_l2")
  expect_equal(attr(auto, "resolved_backend"), "faiss_flat_l2")
  expect_equal(exact$indices, ref$indices)
  expect_equal(exact$distances, ref$distances, tolerance = 1e-6)
  expect_equal(exact$backend_used, "faiss_flat_l2")
  expect_true(inherits(fout$distances, "float32"))
  expect_equal(fout$distance_type, "float32")
  expect_equal(attr(fout, "distance_type"), "float32")

  raw_float <- faissR:::nn_faiss_flat_float32_cpp(
    xf, xf, 2L, TRUE, 2L, "euclidean", "float"
  )
  expect_true(inherits(raw_float$distances, "float32"))
  expect_equal(raw_float$distance_type, "float32")
})

test_that("float32 FAISS Flat input accepts mixed double and float32 query matrices", {
  skip_if_not(faiss_available(), "FAISS is required for float32 input")

  x <- matrix(c(
    0.0, 0.0,
    1.0, 0.0,
    0.0, 1.0,
    2.0, 2.0,
    3.0, 3.0
  ), ncol = 2, byrow = TRUE)
  q <- matrix(c(
    0.1, 0.0,
    2.2, 2.0
  ), ncol = 2, byrow = TRUE)
  xf <- float::fl(x)
  qf <- float::fl(q)

  ref <- nn(x, q, k = 2L, backend = "cpu", method = "flat", n_threads = 2L)
  float_data <- nn(xf, q, k = 2L, backend = "cpu", method = "flat", n_threads = 2L)
  float_query <- nn(x, qf, k = 2L, backend = "cpu", method = "flat", n_threads = 2L)

  expect_equal(float_data$indices, ref$indices)
  expect_equal(float_data$distances, ref$distances, tolerance = 1e-6)
  expect_equal(float_data$input_type, "float32")
  expect_match(float_data$input_layout, "float32_column_major_payload_to_row_major", fixed = TRUE)
  expect_match(float_data$input_layout, "r_double_column_major_to_row_major_float32", fixed = TRUE)
  expect_equal(float_data$backend_used, "faiss_flat_l2")

  expect_equal(float_query$indices, ref$indices)
  expect_equal(float_query$distances, ref$distances, tolerance = 1e-6)
  expect_equal(float_query$input_type, "float32")
  expect_match(float_query$input_layout, "r_double_column_major_to_row_major_float32", fixed = TRUE)
  expect_match(float_query$input_layout, "float32_column_major_payload_to_row_major", fixed = TRUE)
  expect_equal(float_query$backend_used, "faiss_flat_l2")
})

test_that("float32 input can run non-Flat methods through direct adapters", {
  skip_if_not(faiss_available(), "FAISS is required for this float32 compatibility test")

  x <- matrix(c(
    0, 0,
    1, 0,
    0, 1,
    2, 2,
    3, 3,
    4, 4
  ), ncol = 2, byrow = TRUE)
  xf <- float::fl(x)

  ref <- nn(exclude_self = TRUE, x, k = 2L, backend = "cpu", method = "hnsw", n_threads = 2L)
  out <- nn(exclude_self = TRUE, xf, k = 2L, backend = "cpu", method = "hnsw", n_threads = 2L)

  expect_equal(out$indices, ref$indices)
  expect_equal(out$distances, ref$distances, tolerance = 1e-6)
  expect_equal(out$input_type, "float32")
  expect_match(out$input_layout, "float32_column_major_payload_to_row_major", fixed = TRUE)
  expect_true(out$input_owns_data)
  expect_false(out$float32_compatibility_conversion)
  expect_false(attr(out, "float32_compatibility_conversion"))
  expect_equal(out$backend_used, "faiss_hnsw")

  mixed_query <- nn(
    xf,
    x[1:3, , drop = FALSE],
    k = 2L,
    backend = "cpu",
    method = "hnsw",
    n_threads = 2L
  )
  expect_equal(mixed_query$backend_used, "faiss_hnsw")
  expect_equal(mixed_query$input_type, "float32")
  expect_true(mixed_query$float32_compatibility_conversion)
  expect_true(attr(mixed_query, "float32_compatibility_conversion"))
})

test_that("raw nn exclude_self reuses fitted CPU FAISS indexes", {
  skip_if_not(faiss_available(), "FAISS is required for fitted-index reuse")

  cache_env <- faissR:::.faissR_fitted_nn_index_cache
  old_keys <- cache_env$.keys
  old_names <- setdiff(ls(cache_env, all.names = TRUE), ".keys")
  old_entries <- if (length(old_names)) {
    mget(old_names, envir = cache_env, inherits = FALSE)
  } else {
    list()
  }
  old_cache <- getOption("faissR.cache_fitted_nn_indexes")
  old_limit <- getOption("faissR.cache_fitted_nn_indexes_max_entries")
  on.exit({
    options(
      faissR.cache_fitted_nn_indexes = old_cache,
      faissR.cache_fitted_nn_indexes_max_entries = old_limit
    )
    rm(list = setdiff(ls(cache_env, all.names = TRUE), ".keys"), envir = cache_env)
    for (name in names(old_entries)) {
      assign(name, old_entries[[name]], envir = cache_env)
    }
    cache_env$.keys <- old_keys
  }, add = TRUE)

  rm(list = setdiff(ls(cache_env, all.names = TRUE), ".keys"), envir = cache_env)
  cache_env$.keys <- character()
  options(
    faissR.cache_fitted_nn_indexes = TRUE,
    faissR.cache_fitted_nn_indexes_max_entries = 8L
  )

  set.seed(981)
  x <- matrix(rnorm(800L * 8L), nrow = 800L)
  methods <- c("flat", "hnsw", "ivf", "ivfpq")
  if (isTRUE(faissR:::faiss_fastscan_available())) {
    methods <- c(methods, "ivfpq_fastscan")
  }
  for (method in methods) {
    first <- nn(exclude_self = TRUE, x, k = 10L, backend = "cpu", method = method, n_threads = 2L)
    second <- nn(exclude_self = TRUE, x, k = 10L, backend = "cpu", method = method, n_threads = 2L)
    first_meta <- attr(first, "faiss", exact = TRUE)
    second_meta <- attr(second, "faiss", exact = TRUE)

    expect_true(isTRUE(first_meta$persistent_index_cache), info = method)
    expect_false(isTRUE(first_meta$index_cache_hit), info = method)
    expect_true(isTRUE(second_meta$index_cache_hit), info = method)
    expect_equal(first$indices, second$indices, info = method)
    expect_false(any(row(second$indices) == second$indices), info = method)
    if (identical(method, "ivfpq_fastscan")) {
      approx <- attr(second, "approximation", exact = TRUE)
      expect_true(isTRUE(approx$ivfpq_fastscan))
      expect_true(isTRUE(approx$fitted_index))
      expect_match(second_meta$index_type, "IndexIVFPQFastScan")
    }
  }
})

test_that("row-compatible float32 inputs can use the direct payload route", {
  skip_if_not(faiss_available(), "FAISS is required for float32 input")

  x <- float::fl(matrix(c(0, 1, 3, 7, 8), ncol = 1))
  out <- nn(exclude_self = TRUE, x, k = 2L, backend = "cpu", method = "flat", n_threads = 2L)

  expect_equal(out$input_type, "float32")
  expect_match(out$input_layout, "float32_payload_direct_row_compatible", fixed = TRUE)
  expect_false(out$input_owns_data)
  expect_equal(out$backend_used, "faiss_flat_l2")
})

test_that("float32 FAISS Flat input supports normalized metrics", {
  skip_if_not(faiss_available(), "FAISS is required for float32 input")

  x <- matrix(c(
    0.20,  1.10, -0.40,
    1.30, -0.20,  0.70,
   -0.80,  0.40,  1.50,
    2.10,  1.70, -1.20,
   -1.40,  2.20,  0.30,
    0.60, -1.30, -0.90
  ), ncol = 3, byrow = TRUE)
  xf <- float::fl(x)

  for (metric in c("cosine", "correlation")) {
    out <- nn(exclude_self = TRUE,
      xf,
      k = 2L,
      backend = "cpu",
      method = "flat",
      metric = metric,
      n_threads = 2L
    )
    exact <- nn(exclude_self = TRUE,
      x,
      k = 2L,
      backend = "cpu",
      method = "exact",
      metric = metric,
      n_threads = 2L
    )

    expect_equal(out$indices, exact$indices, info = metric)
    expect_equal(out$distances, exact$distances, tolerance = 1e-5, info = metric)
    expect_equal(out$input_type, "float32", info = metric)
    expect_equal(attr(out, "resolved_backend"), paste0("faiss_flat_", metric), info = metric)
  }
})


test_that("normalized FAISS Flat routes reuse cached float32 transforms", {
  skip_if_not(faiss_available(), "FAISS is required for cached transformed input")

  old_cache <- getOption("faissR.cache_transformed_float32")
  old_limit <- getOption("faissR.cache_transformed_float32_max_entries")
  cache_env <- faissR:::.faissR_transformed_float32_cache
  old_keys <- cache_env$.keys
  old_entries <- mget(
    setdiff(ls(cache_env, all.names = TRUE), ".keys"),
    envir = cache_env,
    ifnotfound = list(NULL)
  )
  on.exit({
    options(
      faissR.cache_transformed_float32 = old_cache,
      faissR.cache_transformed_float32_max_entries = old_limit
    )
    rm(list = setdiff(ls(cache_env, all.names = TRUE), ".keys"), envir = cache_env)
    for (name in names(old_entries)) {
      assign(name, old_entries[[name]], envir = cache_env)
    }
    cache_env$.keys <- old_keys
  }, add = TRUE)
  rm(list = setdiff(ls(cache_env, all.names = TRUE), ".keys"), envir = cache_env)
  cache_env$.keys <- character()
  options(
    faissR.cache_transformed_float32 = TRUE,
    faissR.cache_transformed_float32_max_entries = 4L
  )

  x <- matrix(c(
    0.20,  1.10, -0.40,
    1.30, -0.20,  0.70,
   -0.80,  0.40,  1.50,
    2.10,  1.70, -1.20,
   -1.40,  2.20,  0.30,
    0.60, -1.30, -0.90
  ), ncol = 3, byrow = TRUE)

  first <- nn(exclude_self = TRUE,
    x,
    k = 2L,
    backend = "cpu",
    method = "flat",
    metric = "cosine",
    n_threads = 2L
  )
  second <- nn(exclude_self = TRUE,
    x,
    k = 2L,
    backend = "cpu",
    method = "flat",
    metric = "cosine",
    n_threads = 2L
  )
  exact <- nn(exclude_self = TRUE,
    x,
    k = 2L,
    backend = "cpu",
    method = "exact",
    metric = "cosine",
    n_threads = 2L
  )

  expect_equal(first$indices, exact$indices)
  expect_equal(first$distances, exact$distances, tolerance = 1e-5)
  expect_equal(second$indices, exact$indices)
  expect_equal(second$distances, exact$distances, tolerance = 1e-5)
  expect_equal(first$input_layout, "float32_payload_direct_row_major")
  expect_equal(second$input_layout, "float32_payload_direct_row_major")
  expect_false(first$input_owns_data)
  expect_false(second$input_owns_data)

  first_cache <- attr(first, "faiss")$transform_cache
  second_cache <- attr(second, "faiss")$transform_cache
  expect_true(isTRUE(first_cache$enabled))
  expect_false(isTRUE(first_cache$data_hit))
  expect_true(isTRUE(second_cache$data_hit))
  expect_true(isTRUE(second_cache$points_hit))
  expect_true(isTRUE(second_cache$row_major))

  xf <- float::fl(x)
  third <- nn(exclude_self = TRUE,
    xf,
    k = 2L,
    backend = "cpu",
    method = "flat",
    metric = "cosine",
    n_threads = 2L
  )
  fourth <- nn(exclude_self = TRUE,
    xf,
    k = 2L,
    backend = "cpu",
    method = "flat",
    metric = "cosine",
    n_threads = 2L
  )

  expect_equal(third$indices, exact$indices)
  expect_equal(third$distances, exact$distances, tolerance = 1e-5)
  expect_equal(fourth$indices, exact$indices)
  expect_equal(fourth$distances, exact$distances, tolerance = 1e-5)
  expect_equal(fourth$input_layout, "float32_payload_direct_row_major")
  expect_false(fourth$input_owns_data)

  third_cache <- attr(third, "faiss")$transform_cache
  fourth_cache <- attr(fourth, "faiss")$transform_cache
  expect_false(isTRUE(third_cache$data_hit))
  expect_true(isTRUE(fourth_cache$data_hit))
  expect_true(isTRUE(fourth_cache$points_hit))
  expect_true(isTRUE(fourth_cache$row_major))
})

test_that("cuVS float32 wrappers expose direct distance storage", {
  wrappers <- c(
    "nn_cuvs_bruteforce_float32_cpp",
    "nn_cuvs_cagra_float32_cpp",
    "nn_cuvs_nndescent_self_float32_cpp",
    "nn_cuvs_hnsw_float32_cpp",
    "nn_cuvs_ivf_flat_float32_cpp",
    "nn_cuvs_ivf_pq_float32_cpp"
  )
  ns <- asNamespace("faissR")
  for (wrapper in wrappers) {
    expect_true(
      "distance_storage" %in% names(formals(get(wrapper, envir = ns))),
      info = wrapper
    )
  }
})

test_that("float32 cuVS input can return float distances directly", {
  skip_if_not(cuvs_available(), "cuVS is required for direct CUDA float32 input")

  x <- float::fl(matrix(c(
    0, 0,
    1, 0,
    0, 1,
    2, 2,
    3, 3
  ), ncol = 2, byrow = TRUE))

  out <- faissR:::nn_compute(
    data = x,
    points = x,
    k = 2L,
    backend = "cuda_cuvs_bruteforce",
    points_missing = TRUE,
    exclude_self = TRUE,
    metric = "euclidean",
    output = "float",
    n_threads = 1L
  )

  expect_true(inherits(out$distances, "float32"))
  expect_equal(out$distance_type, "float32")
  expect_equal(out$input_type, "float32")
  expect_equal(out$backend_used, "cuda_cuvs_bruteforce")
  expect_false(out$float32_compatibility_conversion)
})

test_that("installed C API header exposes versioned callable entry points", {
    skip_if_not_installed("Rcpp")
    header <- system.file("include", "faissR_api.h", package = "faissR")
    versioned_header <- system.file(
        "include", "faissR_api_v1.h", package = "faissR"
    )
    expect_true(nzchar(header))
    expect_true(file.exists(header))
    expect_true(nzchar(versioned_header))
    expect_true(file.exists(versioned_header))
    Rcpp::cppFunction(
        code = '
    bool faissR_test_float32_callable_registered() {
      return faissR_c_api_version() == 1 &&
        faissR_get_nn_float32() != NULL &&
        faissR_get_nn_float32_output() != NULL &&
        faissR_get_nn_cuda_tuned_gpu() != NULL &&
        faissR_get_hnsw_tune_v1() != NULL &&
        faissR_get_hnsw_index_build_v1() != NULL &&
        faissR_get_hnsw_index_search_v1() != NULL;
    }
  ',
        includes = paste0('#include "', header, '"')
    )
    expect_true(faissR_test_float32_callable_registered())
})

test_that("HNSW C callable exposes the package shape policy", {
    skip_if_not_installed("Rcpp")
    header <- system.file("include", "faissR_api_v1.h", package = "faissR")
    Rcpp::cppFunction(
        code = '
    SEXP faissR_test_hnsw_tune(
        int n, int p, int k, std::string metric, double target) {
      faissR_hnsw_tune_v1_fun fn = faissR_get_hnsw_tune_v1();
      Rcpp::Shield<SEXP> n_arg(Rcpp::wrap(n));
      Rcpp::Shield<SEXP> p_arg(Rcpp::wrap(p));
      Rcpp::Shield<SEXP> k_arg(Rcpp::wrap(k));
      Rcpp::Shield<SEXP> metric_arg(Rcpp::wrap(metric));
      Rcpp::Shield<SEXP> target_arg(Rcpp::wrap(target));
      return fn(n_arg, p_arg, k_arg, metric_arg, target_arg);
    }
  ',
        includes = paste0('#include "', header, '"')
    )

    observed <- faissR_test_hnsw_tune(50000L, 64L, 30L, "euclidean", 0.99)
    expected <- faissR:::faiss_hnsw_auto_policy(
        n = 50000L, p = 64L, k = 30L,
        metric = "euclidean", target_recall = 0.99
    )
    expect_equal(observed$m, expected$m)
    expect_equal(observed$ef_construction, expected$ef_construction)
    expect_equal(observed$ef_search, expected$ef_search)
    expect_equal(observed$rule, expected$rule)
})

test_that("persistent HNSW C callables own and reuse a versioned index", {
    skip_if_not_installed("Rcpp")
    skip_if_not(faiss_available(), "FAISS is required for persistent HNSW")
    header <- system.file("include", "faissR_api_v1.h", package = "faissR")

    Rcpp::cppFunction(
        code = '
    SEXP faissR_test_hnsw_index_build(SEXP data) {
      faissR_hnsw_index_build_v1_fun fn =
        faissR_get_hnsw_index_build_v1();
      Rcpp::Shield<SEXP> m(Rcpp::wrap(8));
      Rcpp::Shield<SEXP> ef_construction(Rcpp::wrap(40));
      Rcpp::Shield<SEXP> n_threads(Rcpp::wrap(2));
      return fn(data, m, ef_construction, n_threads);
    }
  ',
        includes = paste0('#include "', header, '"')
    )
    Rcpp::cppFunction(
        code = '
    SEXP faissR_test_hnsw_index_search(
        SEXP index, SEXP query, int k, int ef_search, int n_threads) {
      faissR_hnsw_index_search_v1_fun fn =
        faissR_get_hnsw_index_search_v1();
      Rcpp::Shield<SEXP> k_arg(Rcpp::wrap(k));
      Rcpp::Shield<SEXP> ef_arg(Rcpp::wrap(ef_search));
      Rcpp::Shield<SEXP> threads_arg(Rcpp::wrap(n_threads));
      return fn(index, query, k_arg, ef_arg, threads_arg);
    }
  ',
        includes = paste0('#include "', header, '"')
    )
    Rcpp::cppFunction(
        code = '
    SEXP faissR_test_null_externalptr() {
      return R_MakeExternalPtr(NULL, R_NilValue, R_NilValue);
    }
  '
    )

    set.seed(20261007L)
    data <- matrix(stats::rnorm(96L * 6L), nrow = 96L, ncol = 6L)
    query_one <- float::fl(data[1:7, , drop = FALSE])
    query_two <- float::fl(data[8:12, , drop = FALSE])
    index <- faissR_test_hnsw_index_build(float::fl(data))

    expect_type(index, "externalptr")
    expect_s3_class(index, "faissR_faiss_hnsw_index")
    expect_equal(attr(index, "api_version"), 1L)
    expect_equal(attr(index, "m"), 8L)
    expect_equal(attr(index, "ef_construction"), 40L)
    expect_equal(attr(index, "n_threads"), 2L)
    expect_false(attr(index, "serialization_supported"))
    expect_false(attr(index, "concurrent_search_supported"))

    rm(data)
    gc()
    first <- faissR_test_hnsw_index_search(index, query_one, 5L, 3L, 2L)
    second <- faissR_test_hnsw_index_search(index, query_two, 4L, 24L, 3L)

    expect_equal(dim(first$indices), c(7L, 5L))
    expect_true(all(first$indices >= 1L & first$indices <= 96L))
    expect_true(all(is.finite(first$distances)))
    expect_equal(first$indices[, 1L], seq_len(7L))
    expect_equal(first$distances[, 1L], rep(0, 7L), tolerance = 1e-6)
    expect_equal(first$m, 8L)
    expect_equal(first$api_version, 1L)
    expect_equal(first$ef_construction, 40L)
    expect_equal(first$requested_ef_search, 3L)
    expect_equal(first$ef_search, 5L)
    expect_equal(first$n_threads, 2L)
    expect_equal(first$build_n_threads, 2L)
    expect_equal(first$query_call_count, 1)
    expect_true(first$index_reused)
    expect_false(first$serialization_supported)
    expect_false(first$concurrent_search_supported)

    expect_error(
        faissR_test_hnsw_index_build(matrix(1, nrow = 4L, ncol = 2L)),
        "requires a float::fl()/float32 matrix",
        fixed = TRUE
    )
    expect_error(
        faissR_test_hnsw_index_search(
            index, matrix(1, nrow = 1L, ncol = 6L), 2L, 8L, 1L
        ),
        "requires a float::fl()/float32 query",
        fixed = TRUE
    )

    expect_equal(dim(second$indices), c(5L, 4L))
    expect_equal(second$indices[, 1L], 8:12)
    expect_equal(second$ef_search, 24L)
    expect_equal(second$n_threads, 3L)
    expect_equal(second$query_call_count, 2)

    bad_pointer <- faissR_test_null_externalptr()
    expect_error(
        faissR_test_hnsw_index_search(
            bad_pointer, query_one, 2L, 8L, 1L
        ),
        "version-1 handle",
        fixed = TRUE
    )
    rm(index)
    gc()
})

test_that("float32 C-callable returns stable KNN metadata", {
  skip_if_not_installed("Rcpp")
  skip_if_not(faiss_available(), "FAISS is required for float32 input")
  Rcpp::cppFunction(
    code = '
      SEXP faissR_test_float32_callable_run(SEXP x) {
      typedef SEXP (*faissR_nn_float32_fun)(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
      faissR_nn_float32_fun fn = (faissR_nn_float32_fun)
        R_GetCCallable("faissR", "faissR_nn_float32_call");
      if (fn == NULL) Rcpp::stop("faissR_nn_float32_call is not registered");
      SEXP out = fn(
        x,
        Rcpp::wrap(2),
        Rcpp::wrap(std::string("faiss_flat_l2")),
        Rcpp::wrap(std::string("euclidean")),
        Rcpp::wrap(false),
        Rcpp::wrap(2)
      );
      return out;
    }',
    includes = "#include <R_ext/Rdynload.h>"
  )

  x <- float::fl(matrix(c(
    0, 0,
    1, 0,
    0, 2,
    3, 3
  ), ncol = 2, byrow = TRUE))
  out <- faissR_test_float32_callable_run(x)

  expect_s3_class(out, "faissR_nn")
  expect_equal(dim(out$indices), c(4L, 2L))
  expect_equal(out$index_base, 1L)
  expect_equal(out$distance_type, "double")
  expect_equal(out$metric, "euclidean")
  expect_equal(out$backend_used, "faiss_flat_l2")
  expect_equal(attr(out, "distance_type"), "double")
  expect_equal(attr(out, "metric"), "euclidean")
  expect_equal(attr(out, "backend_used"), "faiss_flat_l2")
  expect_equal(attr(out, "resolved_backend"), "faiss_flat_l2")
  expect_true(out$distance_is_metric)
  expect_identical(out$distance_semantics, "euclidean_distance")
  expect_true(out$distance_comparable_across_queries)
  expect_identical(out$distance_order, "smaller_is_better")
  expect_identical(attr(out, "distance_semantics"), "euclidean_distance")

  xd <- matrix(c(
    0, 0,
    1, 0,
    0, 2,
    3, 3
  ), ncol = 2, byrow = TRUE)
  out_double <- faissR_test_float32_callable_run(xd)
  expect_equal(out_double$indices, out$indices)
  expect_equal(out_double$distances, out$distances, tolerance = 1e-6)
  expect_equal(out_double$input_type, "float32")
  expect_equal(out_double$input_layout, "r_double_column_major_to_row_major_float32")
})

test_that("float32 C-callable can return float distances", {
  skip_if_not_installed("Rcpp")
  skip_if_not(faiss_available(), "FAISS is required for float32 input")
  Rcpp::cppFunction(
    code = '
      SEXP faissR_test_float32_callable_run_output(SEXP x) {
      typedef SEXP (*faissR_nn_float32_fun)(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
      faissR_nn_float32_fun fn = (faissR_nn_float32_fun)
        R_GetCCallable("faissR", "faissR_nn_float32_call_output");
      if (fn == NULL) Rcpp::stop("faissR_nn_float32_call_output is not registered");
      SEXP out = fn(
        x,
        Rcpp::wrap(2),
        Rcpp::wrap(std::string("cpu")),
        Rcpp::wrap(std::string("euclidean")),
        Rcpp::wrap(false),
        Rcpp::wrap(2),
        Rcpp::wrap(std::string("float"))
      );
      return out;
    }',
    includes = "#include <R_ext/Rdynload.h>"
  )

  x <- float::fl(matrix(c(
    0, 0,
    1, 0,
    0, 2,
    3, 3
  ), ncol = 2, byrow = TRUE))
  out <- faissR_test_float32_callable_run_output(x)

  expect_s3_class(out, "faissR_nn")
  expect_equal(dim(out$indices), c(4L, 2L))
  expect_true(inherits(out$distances, "float32"))
  expect_equal(out$index_base, 1L)
  expect_equal(out$distance_type, "float32")
  expect_equal(out$metric, "euclidean")
  expect_equal(out$backend_used, "faiss_flat_l2")
  expect_equal(attr(out, "distance_type"), "float32")
  expect_equal(attr(out, "metric"), "euclidean")
  expect_equal(attr(out, "backend_used"), "faiss_flat_l2")
  expect_equal(attr(out, "resolved_backend"), "faiss_flat_l2")
})

test_that("native exact KNN only accepts the documented metrics", {
  x <- matrix(c(
    0, 0,
    1, 0,
    0, 1
  ), ncol = 2, byrow = TRUE)

  expect_error(
    faissR:::nn_cpp(x, x, 2L, "invalid_metric", FALSE, TRUE, 2, FALSE, 1L, FALSE),
    "unsupported metric"
  )
  expect_error(
    faissR:::nn_cpp(x, x, 2L, "minkowski", FALSE, TRUE, 2, FALSE, 1L, FALSE),
    "unsupported metric"
  )
})


test_that("public NN results preserve requested and resolved routing metadata", {
  set.seed(1042)
  x <- matrix(rnorm(80), ncol = 4)

  out <- nn(
    x,
    k = 3L,
    backend = "cpu",
    method = "exact",
    metric = "euclidean",
    tuning = "off",
    n_threads = 2L
  )
  without_self <- nn(exclude_self = TRUE,
    x,
    k = 3L,
    backend = "cpu",
    method = "exact",
    metric = "cosine",
    tuning = "off",
    n_threads = 2L
  )

  expect_equal(attr(out, "requested_backend"), "cpu")
  expect_equal(attr(out, "requested_method"), "exact")
  expect_equal(attr(out, "resolved_backend"), attr(out, "backend"))
  expect_equal(attr(out, "metric"), "euclidean")
  expect_equal(attr(out, "tuning"), "off")
  expect_equal(attr(without_self, "requested_backend"), "cpu")
  expect_equal(attr(without_self, "requested_method"), "exact")
  expect_equal(attr(without_self, "resolved_backend"), attr(without_self, "backend"))
  expect_equal(attr(without_self, "metric"), "cosine")
  expect_equal(attr(without_self, "tuning"), "off")
  expect_null(attr(out, "auto_selection"))
})

test_that("method auto records a decision within an explicit backend", {
  skip_if_not(faiss_available())
  old <- options(
    faissR.cpu_auto_exact_work = 1,
    faissR.cpu_auto_faiss_flat_work = 1,
    faissR.cuda_auto_exact_work = 1e99
  )
  on.exit(options(old), add = TRUE)

  set.seed(1043)
  x <- matrix(rnorm(80), ncol = 4)
  q <- x[1:3, , drop = FALSE]

  cpu_auto <- nn(x, q, k = 3L, backend = "cpu", method = "auto", metric = "cosine", n_threads = 1L)
  expect_equal(attr(cpu_auto, "backend"), "faiss_flat_cosine")
  expect_equal(attr(cpu_auto, "metric"), "cosine")
  expect_equal(attr(cpu_auto, "requested_backend"), "cpu")
  expect_equal(attr(cpu_auto, "requested_method"), "auto")
  auto_meta <- attr(cpu_auto, "auto_selection")
  expect_equal(auto_meta$policy, "cpp_static_shape_k_metric_selector")
  expect_true(auto_meta$explicit_backend)
  expect_false(auto_meta$explicit_method)
  expect_equal(auto_meta$backend_decision, "explicit_cpu")
  expect_equal(auto_meta$method_decision, auto_meta$reason)
  expect_equal(auto_meta$predicted_backend, attr(cpu_auto, "backend"))
  expect_equal(
    auto_meta$predicted_method,
    faissR:::nn_resolved_backend_public_method(attr(cpu_auto, "backend"))
  )
  expect_equal(
    auto_meta$predicted_device,
    faissR:::nn_resolved_backend_device(attr(cpu_auto, "backend"))
  )
  expect_equal(auto_meta$metric, "cosine")
  expect_false(auto_meta$self_query)
  expect_false(auto_meta$slow_tuning)
})

test_that("automatic device selection is rejected", {
  x <- matrix(rnorm(24), ncol = 3)
  expect_error(nn(x, k = 2L, backend = "auto", n_threads = 1L), "backend")
})

test_that("auto metadata labels hardware extrapolation without changing selection", {
  route <- list(
    predicted_device = "cuda",
    predicted_backend = "faiss_gpu_flat_l2",
    selected_backend = "faiss_gpu_flat_l2",
    calibration_hardware_profile_id = "uct_hpc_cpu12_nvidia_l40s_2026",
    calibration_gpu_model = "NVIDIA L40S",
    calibration_cpu_model = NA_character_
  )
  old <- options(faissR.runtime_gpu_model = "NVIDIA L40S")
  on.exit(options(old), add = TRUE)

  matched <- faissR:::nn_auto_hardware_metadata(route)
  expect_equal(matched$selected_backend, "faiss_gpu_flat_l2")
  expect_equal(matched$hardware_match_status, "matched")
  expect_equal(matched$hardware_evidence, "calibration_hardware_matched")
  expect_false(matched$hardware_conservative_fallback)

  options(faissR.runtime_gpu_model = "NVIDIA A100-SXM4-80GB")
  extrapolated <- faissR:::nn_auto_hardware_metadata(route)
  expect_equal(extrapolated$selected_backend, "faiss_gpu_flat_l2")
  expect_equal(extrapolated$hardware_match_status, "mismatch")
  expect_equal(extrapolated$hardware_evidence, "hardware_extrapolated_unvalidated")
  expect_equal(
    extrapolated$hardware_policy_action,
    "static_policy_retained_no_hardware_fallback"
  )
})

test_that("auto metadata distinguishes unidentified hardware", {
  route <- list(
    predicted_device = "cpu",
    predicted_backend = "faiss_flat_l2",
    selected_backend = "faiss_flat_l2",
    calibration_cpu_model = NA_character_
  )
  old <- options(faissR.runtime_cpu_model = NA_character_)
  on.exit(options(old), add = TRUE)

  unidentified <- faissR:::nn_auto_hardware_metadata(route)
  expect_equal(unidentified$hardware_match_status, "unknown")
  expect_equal(unidentified$hardware_evidence, "hardware_unidentified")
  expect_match(
    unidentified$hardware_evidence_note,
    "identity could not be confirmed",
    fixed = TRUE
  )
  expect_no_warning(
    faissR:::nn_maybe_warn_auto_hardware(unidentified, "auto")
  )
})

test_that("CUDA auto hardware extrapolation warns once and can be silenced", {
  selection <- list(
    predicted_device = "cuda",
    runtime_hardware_model = "NVIDIA A100-SXM4-80GB",
    hardware_evidence = "hardware_extrapolated_unvalidated"
  )
  key <- "hardware_warning:nvidiaa100sxm480gb"
  if (exists(key, envir = faissR:::.faissR_auto_hardware_cache)) {
    rm(list = key, envir = faissR:::.faissR_auto_hardware_cache)
  }
  on.exit({
    if (exists(key, envir = faissR:::.faissR_auto_hardware_cache)) {
      rm(list = key, envir = faissR:::.faissR_auto_hardware_cache)
    }
  }, add = TRUE)

  expect_warning(
    faissR:::nn_maybe_warn_auto_hardware(selection, "auto"),
    "L40S-informed"
  )
  expect_no_warning(faissR:::nn_maybe_warn_auto_hardware(selection, "auto"))
  expect_no_warning(faissR:::nn_maybe_warn_auto_hardware(selection, "flat"))

  old <- options(faissR.warn_hardware_extrapolation = FALSE)
  on.exit(options(old), add = TRUE)
  selection$runtime_hardware_model <- "NVIDIA H100"
  expect_no_warning(faissR:::nn_maybe_warn_auto_hardware(selection, "auto"))
})

test_that("explicit NN routes do not attach auto selection metadata", {
  set.seed(1044)
  x <- matrix(rnorm(80), ncol = 4)
  out <- nn(x, k = 3L, backend = "cpu", method = "exact", tuning = "off", n_threads = 1L)

  expect_null(attr(out, "auto_selection"))
})

test_that("NN auto-selection metadata distinguishes explicit backend and method requests", {
  skip_if_not(faiss_available())
  set.seed(1045)
  x <- matrix(rnorm(80), ncol = 4)

  cpu_auto_method <- nn(x, k = 3L, backend = "cpu", method = "auto", tuning = "off", n_threads = 1L)
  auto_meta <- attr(cpu_auto_method, "auto_selection")

  expect_true(auto_meta$explicit_backend)
  expect_false(auto_meta$explicit_method)
  expect_equal(auto_meta$backend_decision, "explicit_cpu")
  expect_equal(auto_meta$method_decision, "cpu_auto_shape_selector")
  expect_equal(auto_meta$requested_backend, "cpu")
  expect_equal(auto_meta$requested_method, "auto")
  expect_equal(auto_meta$predicted_backend, attr(cpu_auto_method, "backend"))
})

test_that("nn_compute consumes the C++ auto route decision for execution", {
  set.seed(1046)
  x <- matrix(rnorm(80), ncol = 4)
  forced_route <- list(
    error = NA_character_,
    selected_backend = "cpu",
    predicted_backend = "cpu"
  )

  out <- faissR:::nn_compute(
    data = x,
    points = x,
    k = 3L,
    backend = "cpu_auto",
    points_missing = TRUE,
    n_threads = 2L,
    auto_selection = forced_route
  )

  expect_equal(attr(out, "backend"), "cpu")
  expect_equal(attr(out, "resolved_backend"), "cpu")
  expect_error(
    faissR:::nn_compute(
      data = x,
      points = x,
      k = 3L,
      backend = "cuda_auto",
      points_missing = TRUE,
      auto_selection = list(
        error = "compiled route unavailable",
        selected_backend = "cuda_auto"
      ),
      n_threads = 1L
    ),
    "compiled route unavailable"
  )
})

test_that("resolved backend labels map to stable auto-selection method and device metadata", {
  expect_equal(faissR:::nn_resolved_backend_public_method("faiss_hnsw"), "hnsw")
  expect_equal(faissR:::nn_resolved_backend_public_method("faiss_flat_cosine"), "flat")
  expect_equal(faissR:::nn_resolved_backend_public_method("cuda_cuvs_nndescent"), "nndescent")
  expect_equal(faissR:::nn_resolved_backend_public_method("cuda_cuvs_hnsw"), "hnsw")
  expect_equal(faissR:::nn_resolved_backend_public_method("faiss_gpu_cagra"), "cagra")
  expect_equal(faissR:::nn_resolved_backend_public_method("faiss_ivfpq_fastscan"), "ivfpq_fastscan")
  expect_equal(faissR:::nn_resolved_backend_public_method("cuda_cuvs_ivfpq_fastscan"), "ivfpq_fastscan")
  expect_equal(faissR:::nn_resolved_backend_public_method("cuda_cuvs_bruteforce"), "bruteforce")
  expect_equal(faissR:::nn_resolved_backend_public_method("unknown_backend"), NA_character_)

  expect_equal(faissR:::nn_resolved_backend_device("faiss_hnsw"), "cpu")
  expect_equal(faissR:::nn_resolved_backend_device("faiss_gpu_ivf_flat"), "cuda")
  expect_equal(faissR:::nn_resolved_backend_device("cuda_cuvs_bruteforce"), "cuda")
  expect_equal(faissR:::nn_resolved_backend_device("cuda_cuvs_hnsw"), "cuda")
  expect_equal(faissR:::nn_resolved_backend_device("cuvs_ivfpq"), "cuda")
  expect_equal(faissR:::nn_resolved_backend_device("cpu_auto"), "cpu")
})

test_that("NN worker limits use the call argument before the session option", {
  old <- options(n.cores = NULL)
  on.exit(options(old))
  expect_identical(faissR:::normalize_nn_threads(NULL), 1L)
  options(n.cores = 2L)
  expect_identical(faissR:::normalize_nn_threads(NULL), 2L)
  expect_identical(faissR:::normalize_nn_threads(1L), 1L)
})

test_that("public NN APIs require scalar backend method metric and tuning choices", {
  x <- matrix(rnorm(40), ncol = 4)
  y <- factor(rep(c("a", "b"), each = 5L))

  expect_no_error(nn(x, k = 2L, n_threads = 1L))
  expect_no_error(nn(exclude_self = TRUE, x, k = 2L, n_threads = 1L))
  expect_error(nn(x, k = c(2L, 3L), backend = "cpu", n_threads = 1L), "`k` must be NULL or a positive integer")
  expect_error(nn(x, k = 2.5, backend = "cpu", n_threads = 1L), "`k` must be NULL or a positive integer")
  expect_error(nn(exclude_self = TRUE, x, k = 1.5, backend = "cpu", n_threads = 1L), "`k` must be NULL or a positive integer")
  expect_error(nn(x, k = 2L, backend = "cpu", n_threads = c(1L, 2L)), "`n_threads` must be NULL or a single positive integer")
  expect_error(nn(x, k = 2L, backend = "cpu", n_threads = 1.5), "`n_threads` must be NULL or a single positive integer")
  expect_error(nn(exclude_self = TRUE, x, k = 2L, backend = "cpu", n_threads = 0L), "`n_threads` must be NULL or a single positive integer")
  expect_equal(faissR:::normalize_nn_threads(128L), 64L)
  expect_error(nn(x, k = 2L, backend = c("cpu", "cuda"), n_threads = 1L), "`backend` must be a single value")
  expect_error(nn(x, k = 2L, method = c("exact", "hnsw"), n_threads = 1L), "`method` must be a single value")
  expect_error(nn(x, k = 2L, metric = c("cosine", "correlation"), n_threads = 1L), "`metric` must be a single value")
  expect_error(nn(x, k = 2L, tuning = c("auto", "off"), n_threads = 1L), "`tuning` must be a single value")
  internal_routes <- c("faiss_hnsw", "faiss_ivf", "faiss_gpu_cagra", "cuda_cuvs_nndescent", "cuda_cuvs_hnsw")
  for (route in internal_routes) {
    expect_error(nn(x, k = 2L, method = route, n_threads = 1L), "canonical lowercase", info = route)
    expect_error(nn(exclude_self = TRUE, x, k = 2L, method = route, n_threads = 1L), "canonical lowercase", info = route)
    expect_error(knn(x, y, method = route, n_threads = 1L), "canonical lowercase", info = route)
  }
  expect_error(
    faissR:::resolve_public_nn_backend(c("cpu", "cuda"), "exact", "euclidean"),
    "`backend` must be a single value"
  )
})

test_that("public NN APIs validate tuning at the exported boundary", {
  x <- matrix(rnorm(40), ncol = 4)

  expect_no_error(nn(x, k = 2L, backend = "cpu", method = "exact", tuning = "none", n_threads = 1L))
  expect_no_error(nn(exclude_self = TRUE, x, k = 2L, backend = "cpu", method = "exact", tuning = "none", n_threads = 1L))
  expect_error(nn(x, k = 2L, backend = "cpu", tuning = "aggressive", n_threads = 1L), "tuning")
  expect_error(nn(exclude_self = TRUE, x, k = 2L, backend = "cpu", tuning = "aggressive", n_threads = 1L), "tuning")
})


test_that("nn_capabilities agrees with public CPU/CUDA resolver support", {
  caps <- nn_capabilities()
  checked <- subset(caps, backend %in% c("cpu", "cuda") & method != "auto")

  for (i in seq_len(nrow(checked))) {
    row <- checked[i, , drop = FALSE]
    label <- paste(row$backend, row$method, row$metric)
    expr <- quote(faissR:::resolve_public_nn_backend(
      row$backend[[1L]],
      row$method[[1L]],
      row$metric[[1L]]
    ))
    if (isTRUE(row$supported[[1L]])) {
      expect_error(eval(expr), NA, info = label)
    } else {
      expect_error(eval(expr), info = label)
    }
  }
})

test_that("nn_capabilities can report current runtime availability", {
  caps <- nn_capabilities()
  runtime_caps <- nn_capabilities(runtime = TRUE)

  expect_identical(
    names(caps),
    c(
      "method", "backend", "metric", "supported", "exact",
      "implementation", "implementation_status", "notes"
    )
  )
  expect_equal(nrow(runtime_caps), nrow(caps))
  expect_true(all(c(
    "resolved_backend", "runtime_available", "runtime_reason", "runtime_notes"
  ) %in% names(runtime_caps)))
  expect_type(runtime_caps$runtime_available, "logical")
  expect_true(all(!is.na(runtime_caps$runtime_reason)))
  expect_true(all(!is.na(runtime_caps$runtime_notes)))
  expect_false(any(runtime_caps$runtime_reason == "resolver_error"))

  cpu_exact <- runtime_caps[
    runtime_caps$backend == "cpu" &
      runtime_caps$method == "exact" &
      runtime_caps$metric == "euclidean",
    ,
    drop = FALSE
  ]
  expect_equal(cpu_exact$resolved_backend, if (faiss_available()) "faiss_flat_l2" else "cpu")
  expect_true(cpu_exact$runtime_available)
  expect_equal(cpu_exact$runtime_reason, "available")

  cpu_flat <- runtime_caps[
    runtime_caps$backend == "cpu" &
      runtime_caps$method == "flat" &
      runtime_caps$metric == "euclidean",
    ,
    drop = FALSE
  ]
  expect_equal(cpu_flat$resolved_backend, "faiss_flat_l2")
  expect_equal(cpu_flat$runtime_available, faiss_available())
  expect_equal(cpu_flat$runtime_reason, if (faiss_available()) "available" else "missing_faiss")

  cuda_flat <- runtime_caps[
    runtime_caps$backend == "cuda" &
      runtime_caps$method == "flat" &
      runtime_caps$metric == "euclidean",
    ,
    drop = FALSE
  ]
  expect_equal(cuda_flat$resolved_backend, "faiss_gpu_flat_l2")
  expect_equal(cuda_flat$runtime_available, faiss_gpu_available())
  expect_equal(cuda_flat$runtime_reason, if (faiss_gpu_available()) "available" else "missing_faiss_gpu")

  unsupported <- runtime_caps[
    runtime_caps$backend == "cpu" &
      runtime_caps$method == "cagra" &
      runtime_caps$metric == "euclidean",
    ,
    drop = FALSE
  ]
  expect_false(unsupported$supported)
  expect_false(unsupported$runtime_available)
  expect_equal(unsupported$runtime_reason, "unsupported_combination")
  expect_true(is.na(unsupported$resolved_backend))
})

test_that("runtime-available CPU capability rows execute across public metrics", {
  skip_if_not_installed("Matrix")

  old_options <- options(
    faissR.faiss_pq_m = 1L,
    faissR.faiss_pq_nbits = 4L
  )
  on.exit(options(old_options), add = TRUE)

  set.seed(20260622)
  dense <- matrix(rnorm(180L * 8L), nrow = 180L)
  low_dim <- matrix(rnorm(120L * 2L), nrow = 120L)
  ivfpq_dense <- matrix(rnorm(700L * 4L), nrow = 700L)
  smoke_methods <- c(
    "exact", "flat", "bruteforce", "grid",
    "hnsw", "ivf", "ivfpq", "nndescent"
  )
  runtime_caps <- nn_capabilities(runtime = TRUE)
  rows <- runtime_caps[
    runtime_caps$backend == "cpu" &
      runtime_caps$method %in% smoke_methods &
      runtime_caps$supported &
      runtime_caps$runtime_available,
    ,
    drop = FALSE
  ]
  expect_gt(nrow(rows), 0L)
  expect_false("nsg" %in% rows$method)

  for (i in seq_len(nrow(rows))) {
    row <- rows[i, , drop = FALSE]
    x <- switch(
      row$method,
      grid = low_dim,
      ivfpq = ivfpq_dense,
      dense
    )
    label <- paste(row$method, row$metric, row$resolved_backend, sep = "/")
    out <- nn(exclude_self = TRUE,
      x,
      k = 5L,
      backend = "cpu",
      method = row$method,
      metric = row$metric,
      tuning = "fixed",
      n_threads = 2L
    )

    expect_true(inherits(out, "faissR_nn"), info = label)
    expect_equal(dim(out$indices), c(nrow(x), 5L), info = label)
    expect_equal(dim(as.matrix(out$distances)), c(nrow(x), 5L), info = label)
    expect_equal(attr(out, "metric"), row$metric, info = label)
    expect_equal(attr(out, "requested_method"), row$method, info = label)
    expect_equal(attr(out, "requested_backend"), "cpu", info = label)
    expect_true(all(out$indices >= 1L & out$indices <= nrow(x)), info = label)
    expect_true(all(is.finite(as.matrix(out$distances))), info = label)
  }
})

test_that("runtime-available CPU core methods execute across benchmark k grid", {
  old_options <- options(
    faissR.faiss_nlist = 16L,
    faissR.faiss_nprobe = 16L
  )
  on.exit(options(old_options), add = TRUE)

  set.seed(20260623)
  x <- matrix(rnorm(240L * 8L), nrow = 240L)
  k_values <- c(5L, 10L, 15L, 50L, 100L)
  core_methods <- c("exact", "flat", "hnsw", "ivf", "nndescent")
  runtime_caps <- nn_capabilities(runtime = TRUE)
  rows <- runtime_caps[
    runtime_caps$backend == "cpu" &
      runtime_caps$method %in% core_methods &
      runtime_caps$supported &
      runtime_caps$runtime_available,
    ,
    drop = FALSE
  ]
  expect_gt(nrow(rows), 0L)

  for (i in seq_len(nrow(rows))) {
    row <- rows[i, , drop = FALSE]
    for (k in k_values) {
      label <- paste(row$method, row$metric, row$resolved_backend, paste0("k=", k), sep = "/")
      out <- nn(exclude_self = TRUE,
        x,
        k = k,
        backend = "cpu",
        method = row$method,
        metric = row$metric,
        tuning = "fixed",
        n_threads = 2L
      )

      expect_true(inherits(out, "faissR_nn"), info = label)
      expect_equal(dim(out$indices), c(nrow(x), k), info = label)
      expect_equal(dim(as.matrix(out$distances)), c(nrow(x), k), info = label)
      expect_equal(attr(out, "metric"), row$metric, info = label)
      expect_equal(attr(out, "requested_method"), row$method, info = label)
      expect_equal(attr(out, "requested_backend"), "cpu", info = label)
      expect_equal(attr(out, "tuning"), "fixed", info = label)
      expect_true(all(out$indices >= 1L & out$indices <= nrow(x)), info = label)
      expect_true(all(is.finite(as.matrix(out$distances))), info = label)
    }
  }
})



test_that("nn_capabilities agrees with public backend resolver", {
  caps <- nn_capabilities()
  expect_equal(sort(unique(caps$backend)), c("cpu", "cuda"))
  for (i in seq_len(nrow(caps))) {
    row <- caps[i, , drop = FALSE]
    resolved <- tryCatch(
      faissR:::resolve_public_nn_backend(row$backend, row$method, row$metric),
      error = identity
    )
    if (isTRUE(row$supported)) {
      expect_false(
        inherits(resolved, "error"),
        info = sprintf(
          "%s/%s/%s should resolve because nn_capabilities() marks it supported",
          row$backend, row$method, row$metric
        )
      )
    } else {
      expect_true(
        inherits(resolved, "error"),
        info = sprintf(
          "%s/%s/%s should error because nn_capabilities() marks it unsupported",
          row$backend, row$method, row$metric
        )
      )
    }
  }
})

test_that("nn_capabilities does not expose automatic device selection", {
  caps <- nn_capabilities()
  expect_false("auto" %in% caps$backend)
})

test_that("faissR options use the faissR namespace only", {
  old <- options(
    faissR.cpu_auto_exact_work = 3e9,
    faissR.faiss_nlist = NULL
  )
  on.exit(options(old), add = TRUE)

  default_route <- faissR:::select_cpu_auto_backend(
    self_query = TRUE,
    n = 10000L,
    p = 20L,
    n_points = 10000L,
    k = 50L,
    work_size = 100,
    metric = "euclidean"
  )
  expect_equal(default_route, "cpu")

  options(faissR.cpu_auto_exact_work = 1)
  current <- faissR:::select_cpu_auto_backend(
    self_query = TRUE,
    n = 10000L,
    p = 20L,
    n_points = 10000L,
    k = 50L,
    work_size = 100,
    metric = "euclidean"
  )
  expect_true(current %in% c("faiss_hnsw", "hnsw", "cpu", "cpu_nndescent"))

  expect_false(identical(faissR:::faiss_ivf_params(1000L, 10L)$requested_nlist, 32L))
  options(faissR.faiss_nlist = 32L)
  expect_equal(faissR:::faiss_ivf_params(1000L, 10L)$requested_nlist, 32L)
})


test_that("nn returns exact cosine neighbors on CPU", {
  x <- matrix(c(
    1, 0,
    0, 1,
    -1, 0,
    1, 1
  ), ncol = 2, byrow = TRUE)

  out <- nn(x, k = 3L, backend = "cpu", metric = "cosine", n_threads = 1L)

  expect_equal(attr(out, "backend"), "cpu")
  expect_equal(attr(out, "metric"), "cosine")
  expect_true(isTRUE(attr(out, "exact")))
  expect_equal(out$indices[1, ], c(1L, 4L, 2L))
  expect_equal(out$distances[1, ], c(0, 1 - 1 / sqrt(2), 1), tolerance = 1e-12)
})

test_that("nn returns exact correlation neighbors on CPU", {
  x <- matrix(c(
    1, 2, 3,
    1, 3, 5,
    3, 2, 1,
    5, 5, 5
  ), ncol = 3, byrow = TRUE)

  corr_dist <- function(a, b) {
    a <- a - mean(a)
    b <- b - mean(b)
    an <- sqrt(sum(a * a))
    bn <- sqrt(sum(b * b))
    if (an <= 0 && bn <= 0) return(0)
    if (an <= 0 || bn <= 0) return(1)
    1 - sum(a * b) / (an * bn)
  }
  expected <- outer(seq_len(nrow(x)), seq_len(nrow(x)), Vectorize(function(i, j) {
    corr_dist(x[i, ], x[j, ])
  }))

  out <- nn(x, k = 4L, backend = "cpu", metric = "correlation", n_threads = 1L)

  expect_equal(attr(out, "backend"), "cpu")
  expect_equal(attr(out, "metric"), "correlation")
  expect_true(isTRUE(attr(out, "exact")))
  expect_equal(unname(out$indices), unname(t(apply(expected, 1, order))))
  for (i in seq_len(nrow(x))) {
    expect_equal(out$distances[i, ], expected[i, out$indices[i, ]], tolerance = 1e-12)
  }
})



test_that("FAISS Flat cosine and correlation preserve zero-row exact distances", {
  skip_if_not(isTRUE(faiss_available()), "FAISS is not available")
  x <- matrix(c(
    0, 0, 0,
    0, 0, 0,
    1, 0, 0,
    1, 2, 3,
    2, 4, 6
  ), ncol = 3, byrow = TRUE)

  for (metric in c("cosine", "correlation")) {
    flat <- nn(x, k = 5L, backend = "cpu", method = "flat", metric = metric, n_threads = 2L)
    exact <- nn(x, k = 5L, backend = "cpu", method = "exact", metric = metric, n_threads = 2L)
    expect_equal(unname(flat$indices), unname(exact$indices))
    expect_equal(unname(flat$distances), unname(exact$distances), tolerance = 1e-5)
  }
})

test_that("normalized IP routes rank zero-normalized rows before arbitrary IP ties", {
  out <- list(
    indices = matrix(c(
      3L, 4L,
      1L, 4L,
      1L, 2L,
      1L, 2L
    ), nrow = 4L, byrow = TRUE),
    distances = matrix(1, nrow = 4L, ncol = 2L)
  )
  attr(out, "self_query") <- TRUE
  fixed <- faissR:::restore_zero_normalized_ip_distances(
    out,
    data_zero = c(TRUE, TRUE, FALSE, FALSE),
    points_zero = c(TRUE, TRUE, FALSE, FALSE),
    exclude_self = FALSE
  )
  expect_equal(fixed$indices[1L, ], c(1L, 2L))
  expect_equal(fixed$distances[1L, ], c(0, 0))
  expect_equal(fixed$indices[2L, ], c(1L, 2L))
  expect_equal(fixed$distances[2L, ], c(0, 0))

  fixed_without_self <- faissR:::restore_zero_normalized_ip_distances(
    out,
    data_zero = c(TRUE, TRUE, FALSE, FALSE),
    points_zero = c(TRUE, TRUE, FALSE, FALSE),
    exclude_self = TRUE
  )
  expect_equal(fixed_without_self$indices[1L, ], c(2L, 3L))
  expect_equal(fixed_without_self$distances[1L, ], c(0, 1))
  expect_equal(fixed_without_self$indices[2L, ], c(1L, 3L))
  expect_equal(fixed_without_self$distances[2L, ], c(0, 1))
})

test_that("FAISS Flat zero-row normalized metrics match exact CPU at small k", {
  skip_if_not(isTRUE(faiss_available()), "FAISS is not available")
  x <- matrix(c(
    0, 0, 0,
    0, 0, 0,
    1, 0, 0,
    1, 2, 3,
    2, 4, 6
  ), ncol = 3, byrow = TRUE)

  for (metric in c("cosine", "correlation")) {
    flat <- nn(x, k = 2L, backend = "cpu", method = "flat", metric = metric, n_threads = 2L)
    exact <- nn(x, k = 2L, backend = "cpu", method = "exact", metric = metric, n_threads = 2L)
    expect_equal(unname(flat$indices), unname(exact$indices))
    expect_equal(unname(flat$distances), unname(exact$distances), tolerance = 1e-5)

    flat_without_self <- nn(exclude_self = TRUE,
      x,
      k = 1L,
      backend = "cpu",
      method = "flat",
      metric = metric,
      n_threads = 2L
    )
    exact_without_self <- nn(exclude_self = TRUE,
      x,
      k = 1L,
      backend = "cpu",
      method = "exact",
      metric = metric,
      n_threads = 2L
    )
    expect_equal(unname(flat_without_self$indices), unname(exact_without_self$indices))
    expect_equal(unname(flat_without_self$distances), unname(exact_without_self$distances), tolerance = 1e-5)
  }
})

test_that("nn chooses a practical default k and prints clearly", {
  set.seed(101)
  x <- matrix(rnorm(60), nrow = 20L)

  out <- nn(x, backend = "cpu", n_threads = 1L)

  expect_s3_class(out, "faissR_nn")
  expect_equal(dim(out$indices), c(nrow(x), faissR:::auto_k(x, include_self = TRUE)))
  expect_equal(attr(out, "backend"), "cpu")
  expect_true(isTRUE(attr(out, "exact")))
  expect_true(isTRUE(attr(out, "self_query")))
  expect_output(print(out), "faissR KNN")
})

test_that("automatic nn is deterministic", {
  set.seed(12)
  data <- matrix(rnorm(200), ncol = 5)
  points <- matrix(rnorm(75), ncol = 5)

  first <- nn(data, points, k = 4, n_threads = 1L)
  second <- nn(data, points, k = 4, n_threads = 1L)

  expect_equal(second$indices, first$indices)
  expect_equal(second$distances, first$distances)
})

test_that("CPU nn handles non-small Euclidean work", {
  set.seed(121)
  data <- matrix(rnorm(200L * 30L), nrow = 200L)
  points <- matrix(rnorm(200L * 30L), nrow = 200L)

  out <- nn(data, points, k = 12L, backend = "cpu", n_threads = 1L)

  expect_equal(dim(out$indices), c(nrow(points), 12L))
  expect_true(all(is.finite(out$distances)))
  expect_equal(attr(out, "backend"), "cpu")
  expect_true(isTRUE(attr(out, "exact")))
})

test_that("CPU nn row-major distance layout matches column-major fallback", {
  old_row_major <- Sys.getenv("FAISSR_NN_ROW_MAJOR", unset = NA_character_)
  old_fortran <- Sys.getenv("FAISSR_USE_FORTRAN_NN", unset = NA_character_)
  on.exit({
    if (is.na(old_row_major)) {
      Sys.unsetenv("FAISSR_NN_ROW_MAJOR")
    } else {
      Sys.setenv(FAISSR_NN_ROW_MAJOR = old_row_major)
    }
    if (is.na(old_fortran)) {
      Sys.unsetenv("FAISSR_USE_FORTRAN_NN")
    } else {
      Sys.setenv(FAISSR_USE_FORTRAN_NN = old_fortran)
    }
  }, add = TRUE)

  set.seed(1211)
  data <- matrix(rnorm(140L * 11L), nrow = 140L)
  points <- matrix(rnorm(65L * 11L), nrow = 65L)

  Sys.setenv(
    FAISSR_USE_FORTRAN_NN = "0",
    FAISSR_NN_ROW_MAJOR = "1"
  )
  row_major <- nn(data, points, k = 9L, backend = "cpu", n_threads = 2L)

  Sys.setenv(FAISSR_NN_ROW_MAJOR = "0")
  column_major <- nn(data, points, k = 9L, backend = "cpu", n_threads = 2L)

  expect_equal(attr(row_major, "memory_layout"), "row_major_contiguous")
  expect_equal(attr(column_major, "memory_layout"), "r_column_major")
  expect_true(isTRUE(attr(row_major, "row_major_copy")))
  expect_false(isTRUE(attr(column_major, "row_major_copy")))
  expect_equal(row_major$indices, column_major$indices)
  expect_equal(row_major$distances, column_major$distances, tolerance = 1e-12)
})

test_that("2D grid self KNN matches exact CPU neighbors", {
  set.seed(1212)
  x <- matrix(runif(6000L), ncol = 2L)
  k <- 16L

  exact <- nn(x, k = k, backend = "cpu", n_threads = 2L)
  grid <- internal_nn(x, k = k, backend = "cpu_grid2d", n_threads = 2L)

  expect_equal(attr(grid, "backend"), "cpu_grid2d")
  expect_true(isTRUE(attr(grid, "exact")))
  expect_equal(attr(grid, "spatial_index")$strategy, "native_exact_uniform_grid_2d")
  expect_true(isTRUE(attr(grid, "spatial_index")$self_column_included))
  expect_false(isTRUE(attr(grid, "spatial_index")$r_side_reshaping))
  expect_equal(attr(grid, "spatial_index")$output_layout, "knn_matrix_final")
  expect_equal(grid$indices[, 1L], seq_len(nrow(x)))
  expect_equal(grid$distances[, 1L], rep(0, nrow(x)))
  expect_equal(grid$indices, exact$indices)
  expect_equal(grid$distances, exact$distances, tolerance = 1e-12)

  self_only <- internal_nn(x[seq_len(20L), , drop = FALSE], k = 1L, backend = "cpu_grid2d", n_threads = 2L)
  expect_equal(self_only$indices[, 1L], seq_len(20L))
  expect_equal(self_only$distances[, 1L], rep(0, 20L))
  expect_true(isTRUE(attr(self_only, "spatial_index")$self_column_included))
})

test_that("3D grid self KNN matches exact CPU neighbors", {
  set.seed(1213)
  x <- matrix(runif(7200L), ncol = 3L)
  k <- 14L

  exact <- nn(x, k = k, backend = "cpu", n_threads = 2L)
  grid <- internal_nn(x, k = k, backend = "cpu_grid", n_threads = 2L)

  expect_equal(attr(grid, "backend"), "cpu_grid3d")
  expect_true(isTRUE(attr(grid, "exact")))
  expect_equal(attr(grid, "spatial_index")$strategy, "native_exact_uniform_grid_3d")
  expect_equal(grid$indices, exact$indices)
  expect_equal(grid$distances, exact$distances, tolerance = 1e-12)
})

test_that("grid self KNN supports normalized cosine and correlation metrics", {
  set.seed(1214)
  x <- matrix(rnorm(9000L), ncol = 3L)
  k <- 10L

  for (metric in c("cosine", "correlation")) {
    exact <- nn(x, k = k, backend = "cpu", method = "exact", metric = metric, n_threads = 2L)
    grid <- internal_nn(x, k = k, backend = "cpu_grid", metric = metric, n_threads = 2L)

    expect_equal(attr(grid, "backend"), "cpu_grid3d", info = metric)
    expect_true(isTRUE(attr(grid, "exact")), info = metric)
    expect_equal(attr(grid, "metric"), metric)
    expect_match(grid$metric_transform, "normalize_then_euclidean", info = metric)
    expect_equal(attr(grid, "metric_transform"), grid$metric_transform, info = metric)
    expect_equal(
      attr(grid, "distance_transform"),
      "normalized_euclidean_squared_over_2_to_1_minus_similarity",
      info = metric
    )
    expect_match(attr(grid, "spatial_index")$metric_transform, "normalize_then_euclidean", info = metric)
    row_recall <- vapply(
      seq_len(nrow(grid$indices)),
      function(i) length(intersect(grid$indices[i, ], exact$indices[i, ])) / k,
      numeric(1)
    )
    expect_true(mean(row_recall) > 0.99, info = metric)
    expect_true(all(is.finite(grid$distances)), info = metric)
    expect_true(all(grid$distances >= -1e-6 & grid$distances <= 2 + 1e-6), info = metric)
  }
})

test_that("grid self KNN accepts direct float32 input", {
  set.seed(12141)

  for (p in c(2L, 3L)) {
    x <- matrix(rnorm(900L * p), ncol = p)
    xf <- float::fl(x)
    for (metric in c("euclidean", "cosine", "correlation")) {
      grid <- nn(
        xf,
        k = 12L,
        exclude_self = TRUE,
        backend = "cpu",
        method = "grid",
        metric = metric,
        n_threads = 2L
      )
      expect_identical(
        attr(grid, "backend"), paste0("cpu_grid", p, "d"),
        info = paste(p, metric)
      )
      expect_identical(grid$input_type, "float32", info = paste(p, metric))
      expect_false(grid$float32_compatibility_conversion, info = paste(p, metric))
      expect_identical(dim(grid$indices), c(nrow(x), 12L), info = paste(p, metric))
      expect_true(all(is.finite(grid$distances)), info = paste(p, metric))
      expect_true(
        all(apply(grid$distances, 1L, function(row) all(diff(row) >= -1e-6))),
        info = paste(p, metric)
      )
    }
  }
})

test_that("public grid method rejects higher-dimensional data explicitly", {
  set.seed(12130)
  x <- matrix(runif(600L), nrow = 120L)

  expect_error(
    nn(x, k = 5L, backend = "cpu", method = "grid", n_threads = 2L),
    "two- or three-column"
  )
  expect_error(
    nn(exclude_self = TRUE, x, k = 5L, backend = "cpu", method = "grid", n_threads = 2L),
    "two- or three-column"
  )
})

test_that("generic CPU spatial KNN keeps duplicate-heavy data on grid", {
  set.seed(1215)
  base <- matrix(runif(20L), ncol = 2L)
  x <- base[sample.int(nrow(base), 3000L, replace = TRUE), , drop = FALSE]
  k <- 12L

  exact <- nn(exclude_self = TRUE, x, k = k, backend = "cpu", n_threads = 2L)
  spatial <- internal_nn(exclude_self = TRUE, x, k = k, backend = "cpu_grid", n_threads = 2L)

  expect_equal(attr(spatial, "backend"), "cpu_grid2d")
  expect_equal(attr(spatial, "spatial_index")$strategy, "native_exact_uniform_grid_2d")
  expect_match(attr(spatial, "spatial_index")$reason, "duplicate_heavy_sample")
  spatial_dist <- t(apply(spatial$distances, 1L, sort))
  exact_dist <- t(apply(exact$distances, 1L, sort))
  expect_equal(spatial_dist, exact_dist, tolerance = 1e-12)
})

test_that("clustered self KNN reports approximation and preserves useful neighbors", {
  set.seed(122)
  n_per <- 80L
  labels <- rep(seq_len(3L), each = n_per)
  centers <- c(-4, 0, 4)
  x <- matrix(rnorm(length(labels) * 6L, sd = 0.45), ncol = 6L)
  x <- x + matrix(rep(centers[labels], 6L), ncol = 6L)
  k <- 12L

  exact <- faissR:::nn(exclude_self = TRUE, x, k = k, backend = "cpu", n_threads = 1L)
  clustered <- faissR:::clustered_self_knn(x, k = k, exclude_self = TRUE, seed = 122L, n_threads = 1L)
  clustered <- faissR:::finish_nn_result(
    clustered,
    "cpu_clustered",
    k,
    TRUE,
    exact = FALSE
  )

  overlap <- mean(vapply(
    seq_len(nrow(x)),
    function(i) length(intersect(exact$indices[i, ], clustered$indices[i, ])) / k,
    numeric(1)
  ))

  expect_equal(dim(clustered$indices), c(nrow(x), k))
  expect_equal(dim(clustered$distances), c(nrow(x), k))
  expect_equal(attr(clustered, "backend"), "cpu_clustered")
  expect_false(isTRUE(attr(clustered, "exact")))
  expect_gt(overlap, 0.45)
  expect_output(print(clustered), "exact: false")
})

test_that("approximate landmark projection KNN matches exact when window covers all landmarks", {
  set.seed(124)
  landmarks <- matrix(rnorm(50L * 6L), nrow = 50L)
  queries <- matrix(rnorm(35L * 6L), nrow = 35L)
  k <- 7L

  exact <- nn(landmarks, queries, k = k, backend = "cpu", n_threads = 1L)
  approx <- faissR:::landmark_projection_knn_approx_cpp(
    landmarks,
    queries,
    as.integer(k),
    4L,
    nrow(landmarks),
    124L,
    FALSE,
    1L
  )

  expect_equal(approx$indices, exact$indices)
  expect_equal(approx$distances, exact$distances, tolerance = 1e-6)
  expect_equal(approx$n_projections, 4L)
  expect_equal(approx$window, nrow(landmarks))
  expect_equal(approx$n_threads, 1L)
  expect_equal(approx$score_threads, 1L)
  expect_gt(approx$visited_stamp_mb_per_thread, 0)
})

test_that("subset landmark candidate KNN matches full candidate rows", {
  set.seed(125)
  x <- matrix(rnorm(48L * 5L), nrow = 48L, ncol = 5L)
  landmark_rows <- seq(1L, 48L, length.out = 12L)
  projection <- nn(x[landmark_rows, , drop = FALSE], x, k = 5L, backend = "cpu", n_threads = 1L)
  rows <- c(3L, 11L, 24L, 39L)
  k <- 6L

  full <- faissR:::landmark_candidate_knn_cpp(
    x,
    projection$indices,
    as.integer(k),
    3L,
    4L,
    FALSE,
    1L
  )
  subset <- faissR:::landmark_candidate_knn_subset_cpp(
    x,
    projection$indices,
    as.integer(rows),
    as.integer(k),
    3L,
    4L,
    FALSE,
    1L
  )

  expect_equal(subset$row_ids, rows)
  expect_equal(subset$indices, full$indices[rows, , drop = FALSE])
  expect_equal(subset$distances, full$distances[rows, , drop = FALSE], tolerance = 1e-8)
})

test_that("clustered self KNN is not selected automatically", {
  expect_false(faissR:::should_use_clustered_self_knn(
    backend = "cpu",
    self_query = TRUE,
    n = 6000L,
    p = 20L,
    k = 30L,
    work_size = 7.2e8
  ))
  expect_false(faissR:::should_use_clustered_self_knn(
    backend = "cpu",
    self_query = TRUE,
    n = 6000L,
    p = 20L,
    k = 30L,
    work_size = 7.2e8
  ))
  expect_false(faissR:::should_use_clustered_self_knn(
    backend = "cpu",
    self_query = FALSE,
    n = 6000L,
    p = 20L,
    k = 30L,
    work_size = 7.2e8
  ))
})

test_that("removed CPU approximation backends are not public nn choices", {
  x <- matrix(rnorm(120L), nrow = 30L)
  expect_error(nn(x, k = 5L, backend = "cpu_clustered", n_threads = 1L), "must be one of")
  expect_error(nn(x, k = 5L, backend = "cpu_nndescent", n_threads = 1L), "must be one of")
  expect_error(nn(x, k = 5L, backend = "cpu_ivf", n_threads = 1L), "must be one of")
  expect_error(nn(x, k = 5L, backend = "hnsw", n_threads = 1L), "must be one of")
})

test_that("CPU approximate selector chooses FAISS HNSW or native CPU", {
  selected <- faissR:::select_cpu_approx_backend(12000L, 30L, 30L)
  expect_true(selected %in% c("faiss_hnsw", "cpu"))
  if (faiss_available()) {
    expect_equal(selected, "faiss_hnsw")
  }
  expect_true(
    faissR:::select_cpu_auto_backend(
      self_query = TRUE,
      n = 12000L,
      p = 30L,
      n_points = 12000L,
      k = 30L,
      work_size = 12000 * 12000 * 30
    ) %in% c("faiss_hnsw", "cpu_nsg", "cpu_nndescent", "cpu")
  )
})

cpp_cuda_auto_route <- function(metric,
                                requested_backend = "cuda",
                                self_query = FALSE,
                                n = 200000L,
                                p = 64L,
                                n_points = 1000L,
                                k = 50L,
                                work_size = as.double(n) * as.double(n_points) * as.double(p),
                                cuda_available_value = TRUE,
                                cuvs_available_value = FALSE,
                                faiss_gpu_available_value = TRUE) {
  faissR:::nn_auto_select_shape_cpp(
    resolved_backend = "cuda_auto",
    requested_backend = requested_backend,
    requested_method = "auto",
    shape = list(
      n = as.integer(n),
      p = as.integer(p),
      n_points = as.integer(n_points),
      k = as.integer(k),
      metric = metric,
      self_query = isTRUE(self_query),
      exclude_self = FALSE,
      work_size = as.double(work_size)
    ),
    cuda_available_value = cuda_available_value,
    cuvs_available_value = cuvs_available_value,
    faiss_available_value = TRUE,
    faiss_gpu_available_value = faiss_gpu_available_value
  )
}


test_that("explicit FAISS GPU NN backends require FAISS GPU availability", {
  if (faiss_gpu_available()) {
    skip("FAISS GPU is available; unavailable-runtime guard is not exercised here.")
  }

  x <- matrix(rnorm(80L), nrow = 20L)
  gpu_backends <- c(
    "faiss_gpu_flat_l2",
    "faiss_gpu_flat_ip",
    "faiss_gpu_flat_cosine",
    "faiss_gpu_flat_correlation",
    "faiss_gpu_ivf_flat",
    "faiss_gpu_ivfpq",
    "faiss_gpu_cagra"
  )

  for (backend in gpu_backends) {
    expect_error(
      internal_nn(x, k = 4L, backend = backend, n_threads = 2L),
      "FAISS.*GPU|GPU.*FAISS",
      info = backend
    )
  }
})

test_that("GPU residency metadata is preserved on NN results", {
  out <- list(
    indices = matrix(1L, nrow = 2L, ncol = 1L),
    distances = matrix(0, nrow = 2L, ncol = 1L),
    accelerator = "cuda",
    gpu_provider = "cuvs",
    device_residency = "cuda",
    index_residency = "gpu_transient",
    host_to_device_copies_known = TRUE,
    host_to_device_copies = 1L,
    host_to_device_data_copies = 1L,
    host_to_device_query_copies = 0L,
    query_reuses_device_data = TRUE,
    device_to_host_result_copies = 2L,
    cpu_fallback = FALSE,
    cpu_side_result_repair = FALSE
  )

  result <- faissR:::finish_nn_result(
    out,
    "cuda_cuvs_bruteforce",
    k = 1L,
    self_query = TRUE,
    exact = TRUE
  )
  meta <- attr(result, "gpu_residency")
  expect_equal(meta$gpu_provider, "cuvs")
  expect_equal(meta$index_residency, "gpu_transient")
  expect_true(meta$query_reuses_device_data)
  expect_false(meta$cpu_fallback)

  attr(result, "cuvs") <- list(library = "cuvs")
  result <- faissR:::attach_gpu_residency_metadata(result, out)
  expect_equal(attr(result, "cuvs")$host_to_device_copies, 1L)
  expect_true(attr(result, "cuvs")$query_reuses_device_data)
})

test_that("explicit CUDA normalized FAISS routes do not use CPU zero-row repair", {
  x_zero <- matrix(c(0, 0, 1, 0), nrow = 2L, byrow = TRUE)
  expect_error(
    faissR:::faiss_flat_normalized_metric_result(
      x_zero,
      x_zero,
      k = 1L,
      self_query = TRUE,
      exclude_self = FALSE,
      metric = "cosine",
      backend = "faiss_gpu_flat_cosine",
      accelerator = "cuda"
    ),
    "does not repair zero-normalized CUDA results on CPU"
  )

  x_constant <- matrix(c(1, 1, 2, 3), nrow = 2L, byrow = TRUE)
  expect_error(
    faissR:::faiss_flat_normalized_metric_result(
      x_constant,
      x_constant,
      k = 1L,
      self_query = TRUE,
      exclude_self = FALSE,
      metric = "correlation",
      backend = "faiss_gpu_flat_correlation",
      accelerator = "cuda"
    ),
    "does not repair zero-normalized CUDA results on CPU"
  )
})

test_that("CUDA resolver uses FAISS GPU availability for routes with alternatives", {
  expected_exact <- if (faiss_gpu_available()) {
    "faiss_gpu_flat_l2"
  } else if (cuvs_available()) {
    "cuda_cuvs_bruteforce"
  } else {
    "cuda"
  }
  expected_bruteforce <- if (cuvs_available()) {
    "cuda_cuvs_bruteforce"
  } else if (faiss_gpu_available()) {
    "faiss_gpu_flat_l2"
  } else {
    "cuda"
  }
  expected_cagra <- if (faiss_gpu_available()) "faiss_gpu_cagra" else "cuda_cuvs_cagra"

  expect_equal(
    faissR:::resolve_public_nn_backend("cuda", "exact", "euclidean"),
    expected_exact
  )
  expect_equal(
    faissR:::resolve_public_nn_backend("cuda", "bruteforce", "euclidean"),
    expected_bruteforce
  )
  expect_equal(
    faissR:::resolve_public_nn_backend("cuda", "cagra", "euclidean"),
    expected_cagra
  )
})


test_that("CUDA CAGRA implementation can be selected per call", {
  old <- getOption("faissR.cagra_implementation")
  on.exit(options(faissR.cagra_implementation = old), add = TRUE)

  options(faissR.cagra_implementation = "cuvs")
  local({
    faissR:::set_call_cagra_implementation("faiss_gpu")
    expect_equal(getOption("faissR.cagra_implementation"), "faiss_gpu")
    expect_equal(
      faissR:::resolve_public_nn_backend("cuda", "cagra", "euclidean"),
      "faiss_gpu_cagra"
    )
  })
  expect_equal(getOption("faissR.cagra_implementation"), "cuvs")

  expect_equal(faissR:::normalize_cagra_implementation_arg("direct-cuvs"), "cuvs")
  expect_equal(faissR:::normalize_cagra_implementation_arg("faiss"), "faiss_gpu")
  expect_error(
    nn(exclude_self = TRUE,
      matrix(rnorm(20), ncol = 4),
      k = 2L,
      backend = "cpu",
      cagra_implementation = "invalid_provider", n_threads = 1L
    ),
    "cagra_implementation"
  )
})



test_that("nn_capabilities supported public rows resolve through the public router", {
  caps <- nn_capabilities()
  supported <- caps[caps$supported, c("backend", "method", "metric"), drop = FALSE]
  expect_gt(nrow(supported), 0L)

  for (i in seq_len(nrow(supported))) {
    row <- supported[i, , drop = FALSE]
    label <- paste(row$backend, row$method, row$metric, sep = "/")
    err <- tryCatch(
      {
        faissR:::resolve_public_nn_backend(row$backend, row$method, row$metric)
        NULL
      },
      error = identity
    )
    expect_null(err, label = label)
  }
})

test_that("CPU-supported public method/metric rows execute on smoke data", {
  set.seed(9091)
  dense <- matrix(rnorm(20L * 6L), nrow = 20L)
  spatial <- matrix(runif(40L * 2L), ncol = 2L)
  nsg_dense <- matrix(rnorm(200L * 8L), nrow = 200L)
  pq_dense <- matrix(rnorm(720L * 8L), nrow = 720L)
  runtime_caps <- nn_capabilities(runtime = TRUE)
  checked <- runtime_caps[
    runtime_caps$supported &
      runtime_caps$runtime_available &
      runtime_caps$backend == "cpu" &
      runtime_caps$method != "auto",
    c("method", "metric"),
    drop = FALSE
  ]

  for (i in seq_len(nrow(checked))) {
    method <- checked$method[[i]]
    metric <- checked$metric[[i]]
    if (identical(method, "ivfpq")) {
      next
    }
    data <- switch(
      method,
      grid = spatial,
      ivfpq_fastscan = pq_dense,
      nsg = nsg_dense,
      dense
    )
    label <- paste(method, metric)
    out <- nn(exclude_self = TRUE,
      data,
      k = 3L,
      backend = "cpu",
      method = method,
      metric = metric,
      n_threads = 2L
    )
    expect_true(inherits(out, "faissR_nn"), info = label)
    expect_equal(dim(out$indices), c(nrow(data), 3L), info = label)
    expect_equal(dim(as.matrix(out$distances)), c(nrow(data), 3L), info = label)
    expect_equal(attr(out, "metric"), metric, info = label)
  }
})

test_that("native Vamana returns metric-aware CPU self-KNN results", {
  set.seed(240124)
  x <- matrix(rnorm(90L * 5L), nrow = 90L)

  for (metric in c("euclidean", "cosine", "correlation")) {
    out <- internal_nn(exclude_self = TRUE,
      x,
      k = 6L,
      backend = "cpu_vamana",
      metric = metric,
      n_threads = 2L
    )
    approx <- attr(out, "approximation")
    expect_equal(dim(out$indices), c(nrow(x), 6L), info = metric)
    expect_equal(attr(out, "backend"), "cpu_vamana", info = metric)
    expect_equal(attr(out, "metric"), metric, info = metric)
    expect_equal(approx$backend, "cpu_vamana", info = metric)
    expect_equal(approx$strategy, "native_vamana_candidate_graph", info = metric)
    expect_equal(approx$protected_seed_neighbors, 6L, info = metric)
    expect_equal(approx$candidate_layout, "compiled_column_major_compact", info = metric)
    expect_equal(approx$pruning_rule, "vamana_robust_prune", info = metric)
    expect_true(all(is.finite(out$distances)), info = metric)
  }
})

test_that("native CPU NSG returns metric-aware self-KNN results", {
  set.seed(240125)
  x <- matrix(rnorm(90L * 5L), nrow = 90L)

  for (metric in c("euclidean", "cosine", "correlation")) {
    out <- internal_nn(exclude_self = TRUE,
      x,
      k = 6L,
      backend = "cpu_nsg",
      metric = metric,
      n_threads = 2L
    )
    approx <- attr(out, "approximation")
    expect_equal(dim(out$indices), c(nrow(x), 6L), info = metric)
    expect_equal(dim(out$distances), c(nrow(x), 6L), info = metric)
    expect_equal(attr(out, "backend"), "cpu_nsg", info = metric)
    expect_equal(attr(out, "metric"), metric, info = metric)
    expect_equal(approx$backend, "cpu_nsg", info = metric)
    expect_equal(approx$strategy, "native_cpu_nsg_candidate_graph", info = metric)
    expect_equal(approx$accelerator, "cpu", info = metric)
    expect_equal(approx$graph_k_cap, 512L, info = metric)
    expect_equal(approx$protected_seed_neighbors, 6L, info = metric)
    expect_equal(approx$candidate_layout, "compiled_column_major_compact", info = metric)
    expect_equal(approx$pruning_rule, "nsg_mrng_prune", info = metric)
    expect_match(approx$tuning_rule, "cpu_nsg", info = metric)
    expect_true(all(is.finite(out$distances)), info = metric)
    expect_true(all(out$indices >= 1L & out$indices <= nrow(x)), info = metric)
  }
})

test_that("native Vamana and NSG preserve include-self semantics", {
  set.seed(2401251)
  x <- matrix(rnorm(80L * 6L), nrow = 80L)

  for (backend in c("cpu_vamana", "cpu_nsg")) {
    out <- internal_nn(
      x,
      points = x,
      k = 5L,
      backend = backend,
      metric = "euclidean",
      n_threads = 2L
    )
    no_self <- internal_nn(exclude_self = TRUE,
      x,
      k = 4L,
      backend = backend,
      metric = "euclidean",
      n_threads = 2L
    )

    expect_equal(out$indices[, 1L], seq_len(nrow(x)), info = backend)
    expect_equal(out$distances[, 1L], rep(0, nrow(x)), tolerance = 1e-12, info = backend)
    expect_equal(out$indices[, -1L, drop = FALSE], no_self$indices, info = backend)
  }
})

test_that("public CPU NSG uses native route for euclidean instead of unsafe FAISS NSG", {
  set.seed(240126)
  x <- matrix(rnorm(120L * 8L), nrow = 120L)

  out <- nn(exclude_self = TRUE,
    x,
    k = 5L,
    backend = "cpu",
    method = "nsg",
    metric = "euclidean",
    n_threads = 2L
  )

  expect_equal(attr(out, "backend"), "cpu_nsg")
  expect_equal(out$backend_used, "cpu_nsg")
  expect_equal(dim(out$indices), c(nrow(x), 5L))
  expect_equal(dim(out$distances), c(nrow(x), 5L))
  expect_equal(attr(out, "approximation")$strategy, "native_cpu_nsg_candidate_graph")
  expect_true(all(is.finite(out$distances)))
})


test_that("nearest-neighbour results expose resolved backend metadata", {
  x <- matrix(rnorm(200), ncol = 4)
  out <- nn(exclude_self = TRUE, x, k = 5L, backend = "cpu", method = "exact", n_threads = 2L)
  expected_backend <- if (faiss_available()) "faiss_flat_l2" else "cpu"
  expect_equal(attr(out, "backend"), expected_backend)
  expect_equal(attr(out, "resolved_backend"), expected_backend)
  expect_equal(out$backend_used, expected_backend)
})

test_that("public tuning policy normalizes and can override defaults", {
  expect_equal(faissR:::normalize_nn_tuning("auto"), "auto")
  expect_equal(faissR:::normalize_nn_tuning("none"), "off")
  expect_equal(faissR:::normalize_nn_tuning("pilot"), "pilot")
  expect_error(faissR:::normalize_nn_tuning("aggressive"), "tuning")

  old_ivf <- getOption("faissR.faiss_gpu_ivf_tune_policy")
  old_cagra <- getOption("faissR.cuvs_cagra_tune_policy")
  on.exit(options(
    faissR.faiss_gpu_ivf_tune_policy = old_ivf,
    faissR.cuvs_cagra_tune_policy = old_cagra
  ), add = TRUE)
  options(
    faissR.faiss_gpu_ivf_tune_policy = NULL,
    faissR.cuvs_cagra_tune_policy = NULL
  )
  expect_equal(faissR:::faiss_gpu_ivf_tune_policy("auto"), "fixed")
  expect_equal(faissR:::cuvs_cagra_tune_policy("auto"), "fixed")
  options(
    faissR.faiss_gpu_ivf_tune_policy = "not-a-policy",
    faissR.cuvs_cagra_tune_policy = "not-a-policy"
  )
  expect_equal(faissR:::faiss_gpu_ivf_tune_policy("auto"), "fixed")
  expect_equal(faissR:::cuvs_cagra_tune_policy("auto"), "fixed")
  options(
    faissR.faiss_gpu_ivf_tune_policy = "fixed",
    faissR.cuvs_cagra_tune_policy = "fixed"
  )

  expect_equal(faissR:::faiss_gpu_ivf_tune_policy("auto"), "fixed")
  expect_equal(faissR:::faiss_gpu_ivf_tune_policy("pilot"), "pilot")
  expect_false(faissR:::faiss_gpu_ivf_should_tune(
    matrix(0, nrow = 30000L, ncol = 2L),
    k = 50L,
    self_query = TRUE,
    tuning = "auto"
  ))
  expect_false(faissR:::faiss_gpu_ivf_should_tune(
    matrix(0, nrow = 30000L, ncol = 2L),
    k = 50L,
    self_query = TRUE,
    tuning = "off"
  ))
  expect_equal(faissR:::cuvs_cagra_tune_policy("auto"), "fixed")
  expect_equal(faissR:::cuvs_cagra_tune_policy("cache"), "cache")
  expect_false(faissR:::cuvs_cagra_should_tune(
    matrix(0, nrow = 30000L, ncol = 2L),
    k = 50L,
    self_query = TRUE,
    tuning = "auto"
  ))
})





test_that("CUDA cuVS HNSW defaults use HPC shape, k, and recall tiers", {
  old_options <- options(
    faissR.cuvs_cagra_graph_degree = NULL,
    faissR.cuvs_cagra_intermediate_graph_degree = NULL,
    faissR.cuvs_cagra_search_width = NULL,
    faissR.cuvs_cagra_itopk_size = NULL,
    faissR.cuvs_hnsw_ef = NULL
  )
  on.exit(options(old_options), add = TRUE)

  tiny <- faissR:::cuvs_hnsw_params(
    n = 1440L,
    p = 16384L,
    k = 10L,
    n_threads = 2L,
    target_recall = 0.99
  )
  expect_equal(tiny$tuning_rule, "hpc_cuda_hnsw_small_n_k15_recall99")
  expect_equal(tiny$graph_degree, 128L)
  expect_equal(tiny$intermediate_graph_degree, 512L)
  expect_equal(tiny$ef, 768L)
  expect_equal(tiny$tuning_shape_group, "small_n")
  expect_equal(tiny$tuning_benchmark_basis, "best_available_all_shape_datasets")
  expect_equal(tiny$tuning_benchmark_source, "hpc_hnsw_cuda_euclidean_20260701_083355")

  large_low <- faissR:::cuvs_hnsw_params(
    n = 1000021L,
    p = 11L,
    k = 50L,
    n_threads = 2L,
    target_recall = 0.99
  )
  expect_equal(large_low$tuning_rule, "hpc_cuda_hnsw_large_low_dim_k50_recall99")
  expect_equal(large_low$graph_degree, 32L)
  expect_equal(large_low$intermediate_graph_degree, 64L)
  expect_equal(large_low$ef, 96L)
  expect_equal(large_low$tuning_benchmark_basis, "fastest_meeting_target_all_shape_datasets")

  medium_high <- faissR:::cuvs_hnsw_params(
    n = 70000L,
    p = 784L,
    k = 50L,
    n_threads = 2L,
    target_recall = 0.99
  )
  expect_equal(medium_high$tuning_rule, "hpc_cuda_hnsw_large_high_dim_k50_recall99")
  expect_equal(medium_high$graph_degree, 96L)
  expect_equal(medium_high$intermediate_graph_degree, 320L)
  expect_equal(medium_high$ef, 480L)
  expect_equal(medium_high$tuning_benchmark_basis, "best_available_all_shape_datasets")

  imagenet95 <- faissR:::cuvs_hnsw_params(
    n = 1281167L,
    p = 1024L,
    k = 15L,
    n_threads = 2L,
    target_recall = 0.95
  )
  expect_equal(imagenet95$tuning_rule, "hpc_cuda_hnsw_large_high_dim_k15_recall95")
  expect_equal(imagenet95$graph_degree, 96L)
  expect_equal(imagenet95$intermediate_graph_degree, 320L)
  expect_equal(imagenet95$ef, 480L)
  expect_equal(imagenet95$tuning_benchmark_basis, "best_available_all_shape_datasets")

  imagenet99 <- faissR:::cuvs_hnsw_params(
    n = 1281167L,
    p = 1024L,
    k = 15L,
    n_threads = 2L,
    target_recall = 0.99
  )
  expect_equal(imagenet99$tuning_rule, "hpc_cuda_hnsw_large_high_dim_k15_recall99")
  expect_equal(imagenet99$graph_degree, 96L)
  expect_equal(imagenet99$intermediate_graph_degree, 320L)
  expect_equal(imagenet99$ef, 480L)
  expect_equal(imagenet99$tuning_benchmark_basis, "best_available_all_shape_datasets")
})





test_that("CPU auto selector native fallback is decided by C++ route policy", {
  route <- function(self_query, k) {
    faissR:::nn_auto_select_shape_cpp(
      resolved_backend = "cpu_auto",
      requested_backend = "cpu",
      requested_method = "auto",
      shape = list(
        n = 70000L,
        p = 784L,
        n_points = 70000L,
        k = as.integer(k),
        metric = "euclidean",
        self_query = isTRUE(self_query),
        exclude_self = FALSE,
        work_size = as.double(70000L) * as.double(70000L) * as.double(784L)
      ),
      faiss_available_value = FALSE
    )
  }
  expect_equal(route(TRUE, 50L)$selected_backend, "cpu_nndescent")
  expect_equal(route(FALSE, 50L)$selected_backend, "cpu")
  expect_equal(route(TRUE, 5L)$selected_backend, "cpu")
})

test_that("CPU auto selector rejects legacy metric aliases", {
  work_size <- as.double(70000L) * as.double(70000L) * as.double(784L)
  canonical <- faissR:::select_cpu_auto_backend(
    self_query = TRUE,
    n = 70000L,
    p = 784L,
    n_points = 70000L,
    k = 5L,
    work_size = work_size,
    metric = "correlation"
  )
  expect_type(canonical, "character")
  expect_error(
    faissR:::select_cpu_auto_backend(
      self_query = TRUE,
      n = 70000L,
      p = 784L,
      n_points = 70000L,
      k = 5L,
      work_size = work_size,
      metric = "pearson"
    ),
    "`metric` must be one of"
  )
  expect_error(
    faissR:::select_cpu_auto_backend(
      self_query = TRUE,
      n = 70000L,
      p = 784L,
      n_points = 70000L,
      k = 5L,
      work_size = work_size,
      metric = "dot-product"
    ),
    "`metric` must be one of"
  )
  expect_error(
    faissR:::select_cpu_auto_backend(
      self_query = TRUE,
      n = 70000L,
      p = 784L,
      n_points = 70000L,
      k = 5L,
      work_size = work_size,
      metric = "manhattan"
    ),
    "`metric` must be one of"
  )
})

test_that("CUDA auto selector follows the calibrated shape policy", {
  skip_if_not(cuda_available() || cuvs_available())

  medium <- faissR:::select_cuda_auto_backend(
    self_query = TRUE,
    n = 50000L,
    p = 784L,
    n_points = 50000L,
    k = 50L,
    work_size = 50000 * 50000 * 784
  )
  expect_true(medium %in% c("faiss_gpu_flat_l2", "cuda_cuvs_bruteforce", "cuda"))

  low_dim <- faissR:::select_cuda_auto_backend(
    self_query = TRUE,
    n = 20000L,
    p = 3L,
    n_points = 20000L,
    k = 50L,
    work_size = 20000 * 20000 * 3
  )
  if (cuda_available()) expect_equal(low_dim, "cuda_grid")

  large <- faissR:::select_cuda_auto_backend(
    self_query = TRUE,
    n = 500000L,
    p = 512L,
    n_points = 500000L,
    k = 50L,
    work_size = 500000 * 500000 * 512
  )
  expect_true(large %in% c("faiss_gpu_flat_l2", "cuda_cuvs_bruteforce", "cuda"))
  if (faiss_gpu_available()) expect_equal(large, "faiss_gpu_flat_l2")
})

test_that("CUDA auto selects cuVS NN-descent for large Euclidean self-KNN", {
  choose <- function(n, p, k = 30L, self = TRUE, cuvs = TRUE,
                     recall = 0.99) {
    faissR:::nn_auto_select_shape_cpp(
      "cuda_auto", "cuda", shape = list(n = n, p = p, k = k,
        n_points = if (self) n else 128L, self_query = self,
        metric = "euclidean", exclude_self = self),
      cuda_available_value = TRUE, cuvs_available_value = cuvs,
      faiss_available_value = TRUE, faiss_gpu_available_value = TRUE,
      target_recall = recall)
  }
  old <- options(faissR.cuvs_cagra_build_algo = NULL,
                 faissR.cagra_implementation = NULL)
  on.exit(options(old))
  for (shape in list(c(1281167L, 1024L), c(50000000L, 96L))) {
    for (recall in c(.9, .95, .99)) {
      selected <- choose(shape[1L], shape[2L], recall = recall)
      expect_identical(selected$selected_backend, "cuda_cuvs_cagra")
      expect_identical(selected$predicted_method, "cagra")
      expect_identical(faissR:::cuvs_cagra_build_algo_for(
        NULL, 30L, TRUE, list(cagra_build_algo = "ivf_pq"), selected),
        "nn_descent")
    }
  }
  for (other in list(choose(50000000L, 32L),
                     choose(50000000L, 96L, k = 8L),
                     choose(50000000L, 96L, self = FALSE),
                     choose(50000000L, 96L, cuvs = FALSE))) {
    expect_false(identical(other$selected_backend, "cuda_cuvs_cagra"))
  }
})

test_that("CUDA method auto uses Flat for compact very-wide self-KNN", {
  route <- faissR:::nn_auto_select_shape_cpp(
    resolved_backend = "cuda_auto",
    requested_backend = "cuda",
    requested_method = "auto",
    shape = list(
      n = 1440L,
      p = 16384L,
      n_points = 1440L,
      k = 50L,
      metric = "euclidean",
      self_query = TRUE,
      exclude_self = TRUE
    ),
    cuda_available_value = TRUE,
    cuvs_available_value = TRUE,
    faiss_available_value = TRUE,
    faiss_gpu_available_value = TRUE
  )
  expect_equal(route$selected_backend, "faiss_gpu_flat_l2")
  expect_equal(route$predicted_method, "flat")
  expect_equal(route$reason, "cuda_auto_exact_measured_shape_fastest")
})

test_that("CUDA method auto uses Flat for compact exact self-KNN", {
  route <- faissR:::nn_auto_select_shape_cpp(
    resolved_backend = "cuda_auto",
    requested_backend = "cuda",
    requested_method = "auto",
    shape = list(
      n = 7291L,
      p = 256L,
      n_points = 7291L,
      k = 50L,
      metric = "euclidean",
      self_query = TRUE,
      exclude_self = TRUE
    ),
    cuda_available_value = TRUE,
    cuvs_available_value = TRUE,
    faiss_available_value = TRUE,
    faiss_gpu_available_value = TRUE
  )
  expect_equal(route$selected_backend, "faiss_gpu_flat_l2")
  expect_equal(route$predicted_method, "flat")
  expect_equal(route$reason, "cuda_auto_exact_measured_shape_fastest")
})

test_that("CUDA method auto keeps FAISS GPU Flat for larger exact self-KNN", {
  route <- faissR:::nn_auto_select_shape_cpp(
    resolved_backend = "cuda_auto",
    requested_backend = "cuda",
    requested_method = "auto",
    shape = list(
      n = 60000L,
      p = 784L,
      n_points = 60000L,
      k = 50L,
      metric = "euclidean",
      self_query = TRUE,
      exclude_self = TRUE
    ),
    cuda_available_value = TRUE,
    cuvs_available_value = TRUE,
    faiss_available_value = TRUE,
    faiss_gpu_available_value = TRUE
  )
  expect_equal(route$selected_backend, "faiss_gpu_flat_l2")
  expect_equal(route$predicted_method, "flat")
  expect_equal(route$reason, "cuda_auto_exact_measured_shape_fastest")
})





test_that("real FAISS C++ backend is either exact or clearly unavailable", {
  set.seed(137)
  x <- matrix(rnorm(120L * 6L), nrow = 120L)
  k <- 7L

  if (faiss_available()) {
    exact <- nn(exclude_self = TRUE, x, k = k, backend = "cpu", n_threads = 2L)
    out <- internal_nn(exclude_self = TRUE, x, k = k, backend = "faiss", n_threads = 2L)
    recall <- faissR:::.knn_recall_summary(out, exact, k = k)

    expect_equal(dim(out$indices), c(nrow(x), k))
    expect_equal(attr(out, "backend"), "faiss")
    expect_true(isTRUE(attr(out, "exact")))
    expect_equal(attr(out, "faiss")$index_type, "IndexFlatL2")
    expect_equal(recall$recall_at_k, 1)
  } else {
    expect_error(internal_nn(x, k = k + 1L, backend = "faiss"), "FAISS")
  }
})


test_that("CPU IVFPQ rejects too-small training sets before FAISS warnings", {
  skip_if_not(faiss_available())
  set.seed(260215)
  x <- matrix(rnorm(120L * 8L), nrow = 120L)

  expect_error(
    nn(exclude_self = TRUE, x, k = 5L, backend = "cpu", method = "ivfpq", n_threads = 2L),
    "at least 624 training rows"
  )
})

test_that("FAISS graph backends reject too-small training sets clearly", {
  set.seed(13815)
  x <- matrix(rnorm(80L * 8L), nrow = 80L)

  if (faiss_available()) {
    expect_error(
      internal_nn(exclude_self = TRUE, x, k = 10L, backend = "faiss_nsg", n_threads = 2L),
      "more than 100 training rows"
    )
  } else {
    expect_error(internal_nn(x, k = 10L, backend = "faiss_nsg"), "FAISS")
  }
})


test_that("FAISS HNSW reports actual and requested parameters", {
  set.seed(1381)
  x <- matrix(rnorm(30L * 6L), nrow = 30L)

  if (faiss_available()) {
    old_options <- options(
      faissR.faiss_hnsw_m = 128L,
      faissR.faiss_hnsw_ef_construction = 2L,
      faissR.faiss_hnsw_ef_search = 2L
    )
    on.exit(options(old_options), add = TRUE)

    out <- internal_nn(exclude_self = TRUE, x, k = 10L, backend = "faiss_hnsw", n_threads = 2L)
    approx <- attr(out, "approximation")
    expect_equal(dim(out$indices), c(nrow(x), 10L))
    expect_equal(approx$m, nrow(x))
    expect_equal(approx$requested_m, 128L)
    expect_equal(approx$ef_search, 10L)
    expect_equal(approx$requested_ef_search, 10L)
    expect_true(approx$hnsw_parameters_adjusted)
    expect_equal(approx$tuning_policy, "manual_options")
    expect_equal(approx$tuning_rule, "hpc_cpu_hnsw_small_n_k15_recall99")
    expect_equal(approx$tuning_shape_group, "small_n")
    expect_equal(approx$tuning_k_bucket, 15L)
    expect_equal(approx$tuning_target_recall_code, 99L)
    expect_false(isTRUE(approx$tuning_high_dim))
    expect_false(isTRUE(approx$tuning_large_n))
    expect_false(isTRUE(approx$tuning_non_euclidean))
  } else {
    expect_error(internal_nn(x, k = 10L, backend = "faiss_hnsw"), "FAISS")
  }
})

test_that("FAISS GPU backends are explicit and do not fall back to CPU", {
  set.seed(139)
  x <- matrix(rnorm(96L * 6L), nrow = 96L)

  for (backend in c(
    "faiss_gpu_flat_l2",
    "faiss_gpu_ivf_flat",
    "faiss_gpu_ivfpq"
  )) {
    out <- tryCatch(
      internal_nn(x, k = 8L, backend = backend),
      error = identity
    )
    if (inherits(out, "error")) {
      expect_match(conditionMessage(out), "FAISS.*GPU|GPU.*FAISS")
    } else {
      expect_equal(dim(out$indices), c(nrow(x), 8L))
      expect_equal(attr(out, "backend"), backend)
      if (grepl("flat", backend, fixed = TRUE) && !grepl("ivf", backend, fixed = TRUE)) {
        expect_true(isTRUE(attr(out, "exact")))
        expect_equal(attr(out, "faiss")$library, "faiss")
        expect_equal(attr(out, "faiss")$accelerator, "cuda")
      } else {
        expect_false(isTRUE(attr(out, "exact")))
        expect_equal(attr(out, "approximation")$library, "faiss")
        expect_equal(attr(out, "approximation")$accelerator, "cuda")
        if (identical(backend, "faiss_gpu_ivfpq")) {
          expect_equal(attr(out, "approximation")$role, "explicit_memory_pressure_backend")
          expect_false(isTRUE(attr(out, "approximation")$default_candidate))
        }
      }
    }
  }
})

test_that("approximate KNN recall metadata is attached against exact subset", {
  set.seed(131)
  x <- matrix(rnorm(80L * 5L), nrow = 80L)
  exact <- faissR:::nn(exclude_self = TRUE, x, k = 6L, backend = "cpu", n_threads = 1L)
  approx <- faissR:::finish_nn_result(exact, "test_approx", 6L, TRUE, exact = FALSE)
  approx <- faissR:::attach_knn_recall_subset(
    approx,
    data = x,
    k = 6L,
    exclude_self = TRUE,
    seed = 131L
  )
  recall <- attr(approx, "recall")
  expect_s3_class(approx, "faissR_nn")
  expect_true(is.data.frame(recall))
  expect_equal(recall$k, 6L)
  expect_equal(recall$recall_at_k, 1)
  expect_gt(recall$sample_size, 0L)
  expect_output(print(approx), "recall@6")
})

test_that("KNN recall summary ignores missing neighbour padding", {
  approx <- list(indices = matrix(
    c(1L, NA_integer_, 2L, NA_integer_),
    nrow = 2L,
    byrow = TRUE
  ))
  exact <- list(indices = matrix(
    c(1L, NA_integer_, 3L, NA_integer_),
    nrow = 2L,
    byrow = TRUE
  ))

  recall <- faissR:::.knn_recall_summary(approx, exact, k = 2L)

  expect_equal(recall$recall_at_k, 0.5)
  expect_equal(recall$median_recall_at_k, 0.5)
  expect_equal(recall$min_recall_at_k, 0)
  expect_error(
    faissR:::.knn_recall_summary(
      matrix(integer(), nrow = 2L, ncol = 0L),
      matrix(integer(), nrow = 2L, ncol = 0L)
    ),
    "at least one neighbour column"
  )
  expect_error(
    faissR:::.knn_recall_summary(approx, exact, k = 1.5),
    "`k` must be a positive integer"
  )
})

test_that("nn matches brute-force euclidean neighbors for query points", {
  set.seed(13)
  data <- matrix(rnorm(120), ncol = 6)
  points <- matrix(rnorm(60), ncol = 6)

  ours <- nn(data, points, k = 5, n_threads = 1L)
  d <- matrix(0, nrow(points), nrow(data))
  for (i in seq_len(nrow(points))) {
    d[i, ] <- rowSums((data - matrix(points[i, ], nrow(data), ncol(data), byrow = TRUE))^2)
  }
  expected_idx <- t(apply(d, 1L, order))[, 1:5, drop = FALSE]
  expected_dst <- matrix(0, nrow(points), 5L)
  for (i in seq_len(nrow(points))) {
    expected_dst[i, ] <- sqrt(d[i, expected_idx[i, ]])
  }

  expect_equal(ours$indices, expected_idx)
  expect_equal(ours$distances, expected_dst, tolerance = 1e-12)
})

test_that("Fortran CPU nn path matches C++ fallback", {
  old <- Sys.getenv("FAISSR_USE_FORTRAN_NN", unset = NA_character_)
  on.exit({
    if (is.na(old)) {
      Sys.unsetenv("FAISSR_USE_FORTRAN_NN")
    } else {
      Sys.setenv(FAISSR_USE_FORTRAN_NN = old)
    }
  })

  set.seed(130)
  data <- matrix(rnorm(240), nrow = 40L)
  points <- matrix(rnorm(90), nrow = 15L)

  Sys.setenv(FAISSR_USE_FORTRAN_NN = "1")
  fortran <- nn(data, points, k = 7L, backend = "cpu", n_threads = 1L)
  Sys.setenv(FAISSR_USE_FORTRAN_NN = "0")
  cpp <- nn(data, points, k = 7L, backend = "cpu", n_threads = 1L)

  expect_equal(fortran$indices, cpp$indices)
  expect_equal(fortran$distances, cpp$distances, tolerance = 1e-12)

  Sys.setenv(FAISSR_USE_FORTRAN_NN = "1")
  fortran_self <- faissR:::nn(exclude_self = TRUE, data, k = 6L, backend = "cpu", n_threads = 1L)
  Sys.setenv(FAISSR_USE_FORTRAN_NN = "0")
  cpp_self <- faissR:::nn(exclude_self = TRUE, data, k = 6L, backend = "cpu", n_threads = 1L)

  expect_equal(fortran_self$indices, cpp_self$indices)
  expect_equal(fortran_self$distances, cpp_self$distances, tolerance = 1e-12)
})

test_that("removed nn compatibility options are not accepted", {
  data <- matrix(c(0, 0, 2, 0, 0, 3), ncol = 2, byrow = TRUE)
  point <- matrix(c(0, 0), nrow = 1)

  expect_error(nn(data, point, k = 3, square = TRUE, n_threads = 1L), "unused")
  expect_error(nn(data, point, k = 3, method = "not_a_method", n_threads = 1L), "must be one of")
})

test_that("cuda availability helper returns a logical scalar", {
  expect_type(cuda_available(), "logical")
  expect_length(cuda_available(), 1L)
})

test_that("faiss availability helper returns a logical scalar", {
  expect_type(faiss_available(), "logical")
  expect_length(faiss_available(), 1L)
})

test_that("faiss GPU availability helper returns a logical scalar", {
  expect_type(faiss_gpu_available(), "logical")
  expect_length(faiss_gpu_available(), 1L)
})

test_that("cuvs availability helper returns a logical scalar", {
  expect_type(cuvs_available(), "logical")
  expect_length(cuvs_available(), 1L)
})


test_that("gpuinfo hardware summaries replace local GPU probing", {
  info <- list(
    cpu = list(model = "Example CPU", logical_cores = 16L),
    gpu = data.frame(
      id = 0L,
      vendor = "NVIDIA",
      model = "Example CUDA accelerator",
      memory_mb = 12345,
      backend = "cuda",
      compute_capability = "12.0",
      stringsAsFactors = FALSE
    ),
    cuda = list(
      driver_version = "999.1",
      compute_capability = "12.0"
    )
  )

  expect_equal(faissR:::gpuinfo_cpu_model(info), "Example CPU")
  expect_equal(
    faissR:::gpuinfo_cuda_device(info),
    "Example CUDA accelerator"
  )
  summary <- faissR:::gpuinfo_cuda_summary(info)
  expect_equal(summary$device, "Example CUDA accelerator")
  expect_match(summary$runtime, "NVIDIA driver 999.1")
  expect_match(summary$runtime, "compute capability 12.0")
  expect_match(summary$runtime, "GiB total")
})

test_that("CUDA grid auto does not silently fall back to CPU", {
  skip_if(cuda_available())

  x <- matrix(runif(40L), ncol = 2L)
  expect_error(
    internal_nn(x, k = 4L, backend = "cuda_grid_auto"),
    "No CUDA GPU backend is available"
  )
  expect_error(
    internal_nn(x, k = 4L, backend = "cuda_nsg"),
    "No CUDA GPU backend is available"
  )
  expect_error(
    internal_nn(x, k = 4L, backend = "cuda_vamana"),
    "No CUDA GPU backend is available"
  )
})

test_that("CUDA nn backend matches CPU euclidean results", {
  skip_if_not(cuda_available())

  set.seed(15)
  data <- matrix(rnorm(500), ncol = 10)
  points <- matrix(rnorm(230), ncol = 10)

  cpu <- nn(data, points, k = 6, backend = "cpu", method = "exact", n_threads = 1L)
  gpu <- nn(data, points, k = 6, backend = "cuda", method = "exact", n_threads = 1L)

  expected_backend <- if (faiss_gpu_available()) {
    "faiss_gpu_flat_l2"
  } else if (cuvs_available()) {
    "cuda_cuvs_bruteforce"
  } else {
    "cuda"
  }
  expect_identical(attr(gpu, "backend"), expected_backend)
  expect_equal(gpu$indices, cpu$indices)
  expect_equal(gpu$distances, cpu$distances, tolerance = 1e-5)
})

test_that("CPU fitted Flat keeps direct low-dimensional distances", {
  set.seed(20261713L)
  x <- matrix(rnorm(1024L), ncol = 2L)
  x <- x / sqrt(rowSums(x * x))
  result <- nn(x, k = 15L, exclude_self = TRUE, backend = "cpu",
               method = "flat", metric = "euclidean", n_threads = 2L)
  x32 <- float::dbl(float::fl(x))
  reference <- vapply(seq_len(nrow(x32)), function(row) {
    delta <- sweep(x32, 2L, x32[row, ], "-")
    distance <- rowSums(delta * delta)
    distance[row] <- Inf
    order(distance, seq_along(distance))[seq_len(15L)]
  }, integer(15L))
  expect_equal(result$indices, t(reference))
  expect_true(all(result$distances[272L, 1:2] > 0))
})

test_that("GPU-resident 2D exact search is cancellation resistant", {
  skip_if_not(cuda_available())

  set.seed(20261713L)
  x <- matrix(rnorm(1024L), ncol = 2L)
  x <- x / sqrt(rowSums(x * x))
  cpu <- nn(
    x,
    k = 15L,
    exclude_self = TRUE,
    backend = "cpu",
    method = "flat",
    metric = "euclidean",
    n_threads = 2L
  )
  selected <- json_get_number(cuda_device_info_json_cpp(), "device")
  resident <- nn_gpu(
    x,
    k = 15L,
    exclude_self = TRUE,
    method = "exact",
    metric = "euclidean"
  )
  expect_equal(resident$device, selected)
  gpu <- gpu_knn_to_host(resident)

  expect_equal(json_get_number(cuda_device_info_json_cpp(), "device"), selected)
  expect_equal(resident$backend_used, "cuda_native_exact_gpu")
  expect_equal(resident$result_residency, "cuda")
  expect_equal(resident$device_to_host_result_copies, 0L)
  expect_equal(resident$memory_owner, "handle_externalptr")
  expect_match(resident$buffer_ownership, "non_owning")
  expect_equal(
    resident$producer_synchronization,
    "cuda_device_synchronized_before_return"
  )
  expect_false(resident$serialization_supported)
  expect_false(resident$interprocess_sharing_supported)
  expect_equal(gpu$indices, cpu$indices)
  # Check cancellation resistance against direct differences, not FAISS BLAS
  # distances, which can lose precision when subtracting nearly equal norms.
  x32 <- float::dbl(float::fl(x))
  expected <- vapply(seq_len(nrow(x32)), function(i) {
    delta <- sweep(x32, 2L, x32[i, ], "-")
    sqrt(rowSums(delta * delta))[gpu$indices[i, ]]
  }, numeric(15L))
  expect_equal(gpu$distances, t(expected), tolerance = 1e-6)
})

test_that("resident FAISS L2 remains L2 after inner-product search", {
  skip_if_not(faiss_gpu_available())
  set.seed(2217)
  x <- matrix(rnorm(43L * 5L), ncol = 5L)
  distance <- as.matrix(stats::dist(x))
  diag(distance) <- Inf
  l2 <- t(vapply(seq_len(nrow(x)), function(i) {
    order(distance[i, ])[seq_len(5L)]
  }, integer(5L)))
  scores <- tcrossprod(x)
  diag(scores) <- -Inf
  ip <- t(vapply(seq_len(nrow(x)), function(i) {
    order(scores[i, ], decreasing = TRUE)[seq_len(5L)]
  }, integer(5L)))
  for (trial in seq_len(3L)) {
    prior <- nn_faiss_gpu_bfknn_float32_gpu_cpp(
      x, x, 5L, TRUE, "inner_product", "faiss_gpu_flat_ip", "exact"
    )
    expect_identical(prior$backend_used, "faiss_gpu_flat_ip")
    expect_equal(gpu_knn_to_host_cpp(prior)$indices, ip)
    current <- nn_gpu(x, k = 5L, method = "exact",
                      metric = "euclidean", exclude_self = TRUE)
    expect_identical(current$backend_used, "faiss_gpu_bfknn_l2")
    expect_identical(current$metric, "euclidean")
    expect_equal(gpu_knn_to_host(current)$indices, l2)
  }
})

test_that("CUDA grid auto matches exact CPU grid results", {
  skip_if_not(cuda_available())

  set.seed(151)
  x <- matrix(runif(3000L), ncol = 3L)
  cpu <- internal_nn(x, k = 8L, backend = "cpu_grid", n_threads = 2L)
  gpu <- internal_nn(x, k = 8L, backend = "cuda_grid_auto")

  expect_equal(attr(gpu, "backend"), "cuda_grid3d")
  expect_true(isTRUE(attr(gpu, "exact")))
  expect_equal(gpu$indices, cpu$indices)
  expect_equal(gpu$distances, cpu$distances, tolerance = 1e-5)
})





test_that("cuVS CAGRA reports actual and requested graph parameters", {
  skip_if_not(cuvs_available())

  set.seed(839)
  x <- matrix(rnorm(160L * 8L), nrow = 160L)
  old_options <- options(
    faissR.cuvs_graph_degree = 32L,
    faissR.cuvs_intermediate_graph_degree = 64L,
    faissR.cuvs_search_width = 0L,
    faissR.cuvs_itopk_size = 10L,
    faissR.cuvs_cagra_build_algo = "ivf_pq"
  )
  on.exit(options(old_options), add = TRUE)

  out <- internal_nn(exclude_self = TRUE, x, k = 10L, backend = "cuda_cuvs_cagra")
  approx <- attr(out, "approximation")
  expect_equal(dim(out$indices), c(nrow(x), 10L))
  stages <- c("source_read_and_upload_seconds", "index_build_seconds",
              "search_seconds", "graph_assembly_seconds")
  for (name in stages) {
    expect_length(out[[name]], 1L)
    expect_true(is.finite(out[[name]]) && out[[name]] >= 0)
  }
  expect_equal(approx$graph_degree, 32L)
  expect_equal(approx$requested_graph_degree, 32L)
  expect_equal(approx$intermediate_graph_degree, 64L)
  expect_equal(approx$requested_intermediate_graph_degree, 64L)
  expect_equal(approx$itopk_size, 10L)
  expect_equal(approx$requested_itopk_size, 10L)
  expect_false(approx$cagra_parameters_adjusted)
  expect_equal(approx$library, "cuvs")
  expect_equal(approx$accelerator, "cuda")
  expect_equal(approx$cagra_provider, "cuvs")
  expect_equal(approx$cagra_provider_option, "auto")
})


test_that("direct cuVS CAGRA auto build rule uses iterative construction for compact high-dimensional self-KNN", {
  old_options <- options(faissR.cuvs_cagra_build_algo = "auto")
  on.exit(options(old_options), add = TRUE)

  coil20_like <- matrix(0, nrow = 1440L, ncol = 1024L)
  params <- faissR:::cuvs_cagra_params(nrow(coil20_like), 50L, p = ncol(coil20_like))

  expect_equal(params$tuning_source, "cpp")
  expect_equal(
    faissR:::cuvs_cagra_build_algo_for(coil20_like, 50L, self_query = TRUE, params = params),
    "iterative_cagra_search"
  )
  expect_equal(
    faissR:::cuvs_cagra_build_algo_for(coil20_like, 50L, self_query = FALSE, params = params),
    "ivf_pq"
  )
})


test_that("CUDA backend reports unavailable runtime clearly", {
  skip_if(cuda_available())

  x <- matrix(rnorm(30), ncol = 3)
  expect_error(
    nn(x, x, k = 2, backend = "cuda", method = "exact", n_threads = 1L),
    "No CUDA GPU backend"
  )
  expect_error(nn(x, x, k = 2, backend = "gpu", n_threads = 1L), "must be one of")
  expect_error(nn(x, x, k = 2, backend = "cuda_ivf", n_threads = 1L), "must be one of")
  expect_error(nn(x, x, k = 2, backend = "cuda_faiss", n_threads = 1L), "must be one of")
})

test_that("CAGRA tuning cache can round-trip without CUDA", {
  cache_file <- tempfile(fileext = ".rds")
  old_file <- getOption("faissR.cuvs_cagra_tune_cache_file")
  on.exit(options(faissR.cuvs_cagra_tune_cache_file = old_file), add = TRUE)
  options(faissR.cuvs_cagra_tune_cache_file = cache_file)

  key <- "unit-test-cagra-cache"
  value <- list(
    params = list(
      graph_degree = 64L,
      intermediate_graph_degree = 128L,
      search_width = 0L,
      itopk_size = 64L
    ),
    tuning = list(status = "target_met")
  )
  faissR:::cuvs_cagra_set_cached_tuning(key, value)
  rm(list = key, envir = faissR:::.cuvs_cagra_tune_cache)

  cached <- faissR:::cuvs_cagra_get_cached_tuning(key)
  expect_equal(cached$params$graph_degree, 64L)
  expect_equal(cached$tuning$cache, "disk")
})

test_that("FAISS GPU IVF tuning cache can round-trip without CUDA", {
  cache_file <- tempfile(fileext = ".rds")
  old_file <- getOption("faissR.faiss_gpu_ivf_tune_cache_file")
  on.exit(options(faissR.faiss_gpu_ivf_tune_cache_file = old_file), add = TRUE)
  options(faissR.faiss_gpu_ivf_tune_cache_file = cache_file)

  key <- "unit-test-faiss-gpu-ivf-cache"
  value <- list(
    params = list(nlist = 128L, nprobe = 16L),
    tuning = list(status = "target_met")
  )
  faissR:::faiss_gpu_ivf_set_cached_tuning(key, value)
  rm(list = key, envir = faissR:::.faiss_gpu_ivf_tune_cache)

  cached <- faissR:::faiss_gpu_ivf_get_cached_tuning(key)
  expect_equal(cached$params$nlist, 128L)
  expect_equal(cached$params$nprobe, 16L)
  expect_equal(cached$tuning$cache, "disk")
})

test_that("FAISS GPU IVF tuner calls the current metric-aware C++ signature", {
  source_file <- test_path("../../R/nn.R")
  if (!file.exists(source_file)) {
    skip("Package source file is not available in this installed-package test context.")
  }
  source <- paste(readLines(source_file, warn = FALSE), collapse = "\n")

  expect_true(grepl(
    paste(
      "compare_k,",
      "[[:space:]]+as.integer\\(cand\\$nlist\\),",
      "[[:space:]]+as.integer\\(cand\\$nprobe\\),",
      "[[:space:]]+\"euclidean\",",
      "[[:space:]]+\"euclidean\",",
      "[[:space:]]+FALSE",
      sep = "\n"
    ),
    source
  ))
  expect_false(grepl(
    paste0(
      "compare_k,\\n[[:space:]]+as.integer\\(cand\\$nlist\\),",
      "\\n[[:space:]]+as.integer\\(cand\\$nprobe\\),",
      "\\n[[:space:]]+FALSE"
    ),
    source
  ))
})
test_that("removed metrics are rejected by the public API", {
  x <- matrix(seq_len(24), nrow = 6)
  expect_error(
    nn(x, k = 2L, metric = "inner_product", n_threads = 1L),
    "euclidean.*cosine.*correlation"
  )
  expect_error(
    nn_gpu(x, k = 2L, metric = "inner_product"),
    "euclidean.*cosine.*correlation"
  )
})

test_that("CPU auto reports its calibration-informed evidence scope", {
  x <- matrix(seq_len(48), nrow = 12)
  out <- nn(
    x,
    k = 2L,
    backend = "cpu",
    method = "auto",
    exclude_self = TRUE,
      n_threads = 1L
  )
  selection <- attr(out, "auto_selection")
  expect_equal(
    selection$auto_policy_status,
    "calibration_informed_not_independently_validated"
  )
  expect_equal(
    attr(out, "auto_policy_evidence_scope"),
    "cpu_static_policy_experimental"
  )
  expect_true(any(grepl(
    "auto policy: calibration_informed",
    capture.output(print(out)),
    fixed = TRUE
  )))
})

test_that("CUDA auto metadata reports its narrow experimental scope", {
  testthat::local_mocked_bindings(
    nn_auto_selection_metadata = function(...) {
      list(predicted_device = "cuda")
    },
    .package = "faissR"
  )
  request <- list(
    data = matrix(0, 1L, 1L), points = matrix(0, 1L, 1L),
    points_missing = TRUE, k = 1L, backend = "cuda", method = "auto",
    resolved_backend = "cuda", metric = "euclidean", tuning = "auto",
    exclude_self = FALSE, target_recall = 0.99
  )
  selection <- faissR:::public_nn_auto_selection(request)
  expect_equal(
    selection$auto_policy_status,
    "experimental_l40s_calibrated_cold_full_self_search"
  )
  expect_equal(
    selection$auto_policy_evidence_scope,
    "cuda_l40s_cold_full_self_search_experimental"
  )
})

test_that("requested recall tiers are discrete and not interpolated", {
  x <- matrix(seq_len(24), nrow = 6)
  expect_error(
    nn(x, k = 2L, target_recall = 0.97, n_threads = 1L),
    "one of 0.9, 0.95, or 0.99"
  )
})
