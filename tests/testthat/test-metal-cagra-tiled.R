test_that("Metal CAGRA merges overlapping tiles before a full-reference search", {
    skip_if_not(faissR:::nn_metal_available_cpp(), "Metal is required")
    previous <- options(faissR.metal_cagra_nn_descent = NULL,
        faissR.metal_cagra_search_profile = NULL)
    on.exit(options(previous), add = TRUE)

    set.seed(83L)
    n <- 65536L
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
    cap <- 296 * 1024^2

    build <- function(limit) faissR:::file_metal_cagra_build_cpp(source, k, limit, .99)
    expect_error(build(1), "memory budget")
    # Probe a small view with ample space first. An eligible device must
    # then split the full input into tiles under the tighter memory cap.
    view <- list(format = "view", source = source, first = 1L, nrow = 8192L)
    probe <- faissR:::file_metal_cagra_build_cpp(view, k, 512 * 1024^2, .99)
    faissR:::file_metal_cagra_release_cpp(probe$pointer)
    skip_if(identical(probe$params$builder, "metal_ivf"),
        "This device did not admit tiled Metal CAGRA")
    index <- build(cap)
    on.exit(faissR:::file_metal_cagra_release_cpp(index$pointer), add = TRUE)
    expect_identical(index$params$builder, "metal_nn_descent_overlapping_tiles")
    expect_identical(index$params$global_graph_merge, "in_place_exact_float32")
    expect_gt(index$params$tile_count, 1)
    expect_gte(index$params$tile_memberships, 2 * n)
    expect_lt(index$params$tile_rows_limit, n)
    expect_lte(index$params$tile_max_rows, index$params$tile_rows_limit)
    expect_lte(index$device_bytes_estimate, cap)
    expect_lte(index$observed_metal_owned_buffer_peak_bytes, index$device_bytes_estimate)

    rows <- as.integer(seq(1L, n, length.out = 80L))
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
