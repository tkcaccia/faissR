test_that("Metal CAGRA merges overlapping tiles before a full-reference search", {
    skip_if_not(faissR:::nn_metal_available_cpp(), "Metal is required")
    previous <- options(faissR.metal_cagra_tiled = TRUE,
        faissR.metal_cagra_tile_rows = 4096L,
        faissR.metal_cagra_search_profile = NULL)
    on.exit(options(previous), add = TRUE)

    set.seed(83L)
    n <- 8192L
    k <- 30L
    p <- 17L
    x <- matrix(rnorm(n * p), n, p)
    x[, 1L] <- x[, 1L] + (seq_len(n) %% 4L) * 2
    path <- tempfile(fileext = ".f32")
    on.exit(unlink(path), add = TRUE)
    writeBin(as.numeric(t(x)), path, size = 4L, endian = "little")
    x <- matrix(readBin(path, "numeric", n * p, size = 4L,
        endian = "little"), nrow = n, byrow = TRUE)
    source <- list(format = "f32", path = path, nrow = n, ncol = p)
    cap <- 512 * 1024^2

    build <- function(limit) faissR:::file_metal_cagra_build_cpp(source, k, limit, .99)
    expect_error_independent <- tryCatch(build(1), error = identity)
    if (inherits(expect_error_independent, "error") &&
        grepl("requires an Apple8|requires macOS", conditionMessage(expect_error_independent))) {
        skip(conditionMessage(expect_error_independent))
    }
    expect_s3_class(expect_error_independent, "error")
    expect_match(conditionMessage(expect_error_independent), "memory budget")
    options(faissR.metal_cagra_tiled = NULL)
    index <- build(cap)
    on.exit(faissR:::file_metal_cagra_release_cpp(index$pointer), add = TRUE)
    expect_identical(index$params$builder, "metal_nn_descent_overlapping_tiles")
    expect_identical(index$params$global_graph_merge, "in_place_exact_float32")
    expect_gt(index$params$tile_count, 1)
    expect_gte(index$params$tile_memberships, 2 * n)
    expect_lte(index$params$tile_max_rows, 4096)
    expect_lte(index$device_bytes_estimate, cap)
    expect_lte(index$observed_metal_owned_buffer_peak_bytes, index$device_bytes_estimate)

    rows <- seq(1L, n, by = 103L)
    overlap <- vapply(rows, function(i) {
        result <- faissR:::file_metal_cagra_search_cpp(index$pointer, i, 1L)
        ids <- as.integer(result$indices)
        expect_identical(result$backend_used, "faissr_native_metal_cagra_file")
        expect_true(length(unique(ids)) == k && all(ids >= 1L & ids <= n) && !(i %in% ids))
        d <- rowSums(sweep(x, 2L, x[i, ])^2)
        d[i] <- Inf
        expect_equal(as.numeric(result$distances), sqrt(d[ids]), tolerance = 2e-6)
        mean(ids %in% order(d)[seq_len(k)])
    }, numeric(1L))
    expect_gt(mean(overlap), .99)
})
