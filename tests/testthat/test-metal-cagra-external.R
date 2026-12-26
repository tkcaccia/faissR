test_that("the external Metal CAGRA entry point has a CPU-build stub", {
    skip_if(Sys.info()[["sysname"]] == "Darwin", "Linux CPU stub only")
    expect_error(faissR:::file_metal_cagra_query_cpp(
        NULL, NULL, 1L, 1L, 1L), "requires Apple Metal support")
})

test_that("external Metal CAGRA keeps shard-local IDs and excludes self", {
    skip_if_not(faissR:::nn_metal_available_cpp(), "Metal is required")
    # Require tiles so unsupported devices report the capability error.
    old <- options(faissR.metal_cagra_tiled = TRUE,
        faissR.metal_cagra_tile_rows = 4096L,
        faissR.metal_cagra_nn_descent = NULL,
        faissR.metal_cagra_search_profile = NULL)
    on.exit(options(old), add = TRUE)
    set.seed(83L)
    reference_first <- 33L
    n <- 8192L
    k <- 30L
    p <- 17L
    totals <- n + 64L
    x <- matrix(rnorm(totals * p), totals, p)
    external_rows <- c(16L, 8226L)
    seeded_ids <- c(1L, 513L)
    x[external_rows, ] <- x[reference_first - 1L + seeded_ids, ]
    path <- tempfile(fileext = ".f32")
    on.exit(unlink(path), add = TRUE)
    writeBin(as.numeric(t(x)), path, size = 4L, endian = "little")
    x <- matrix(readBin(path, "numeric", totals * p, size = 4L,
        endian = "little"), nrow = totals, byrow = TRUE)
    source <- list(format = "f32", path = path, nrow = totals, ncol = p)
    reference <- list(format = "view", source = source,
        first = reference_first, nrow = n)
    cap <- 512 * 1024^2
    builder <- faissR:::file_metal_cagra_build_cpp
    expected <- "metal_nn_descent_overlapping_tiles"
    index <- tryCatch(builder(reference, k, cap, .99), error = identity)
    if (inherits(index, "error")) {
        unsupported <- c("Tiled Metal CAGRA requires an Apple8 or newer GPU",
            "Tiled Metal CAGRA requires macOS 13 or newer")
        if (!conditionMessage(index) %in% unsupported) stop(index)
        # Keep the external query checks on older devices in automatic mode.
        options(faissR.metal_cagra_tiled = NULL)
        expected <- "metal_ivf"
        index <- builder(reference, k, cap, .99)
    }
    on.exit(faissR:::file_metal_cagra_release_cpp(index$pointer), add = TRUE)
    expect_identical(index$params$builder, expected)
    native_query <- faissR:::file_metal_cagra_query_cpp
    search <- function(row, count = 1L)
        native_query(index$pointer, source, row, count, reference_first)
    alias <- search(reference_first + 5L, 3L)
    self <- faissR:::file_metal_cagra_search_cpp(index$pointer, 6L, 3L)
    expect_identical(alias$indices, self$indices)
    expect_equal(alias$distances, self$distances, tolerance = 2e-6)
    expect_false(any(vapply(seq_len(3L), function(i)
        (i + 5L) %in% alias$indices[i, ], logical(1L))))
    for (i in seq_along(external_rows)) {
        query <- search(external_rows[i])
        ids <- as.integer(query$indices)
        expect_identical(query$backend_used,
            "faissr_native_metal_cagra_file_query")
        expect_true(query$index_reused)
        expect_identical(query$query_staging_bytes, alias$query_staging_bytes)
        expect_gte(query$query_read_seconds, 0)
        expect_gte(query$search_seconds, 0)
        expect_identical(ids[1L], seeded_ids[i])
        expect_true(length(unique(ids)) == k && all(ids %in% seq_len(n)))
        d <- rowSums(sweep(x[reference_first - 1L + ids, , drop = FALSE],
            2L, x[external_rows[i], ])^2)
        expect_equal(as.numeric(query$distances), sqrt(d), tolerance = 2e-6)
    }
    expect_error(search(totals, 2L), "outside")
    expect_error(search(1L, 1025L), "invalid shape or range")
    expect_error(native_query(index$pointer, source, 1L, 1L,
        .Machine$integer.max), "invalid shape or range")
})

test_that("self and external Metal searches share the selected profile", {
    old <- options(faissR.metal_cagra_nn_descent = TRUE,
        faissR.metal_cagra_search_profile = NULL)
    on.exit(options(old), add = TRUE)
    selected <- c(128L, 24L)
    profile <- function(...) getOption("faissR.metal_cagra_search_profile")
    testthat::local_mocked_bindings(
        knn_shape_parameters = function(...) list(build = TRUE,
            search = selected),
        file_metal_cagra_build_cpp = function(...) list(pointer = "mock"),
        file_metal_cagra_search_cpp = profile,
        file_metal_cagra_query_cpp = profile,
        .package = "faissR")
    source <- list(nrow = 40000L, ncol = 96L)
    index <- faissR:::metal_cagra_file(source, 30L, 1024L,
        512 * 1024^2, .99, FALSE)
    expect_identical(index$search_batch(1L, 1L), selected)
    expect_null(profile())
    expect_identical(index$query_batch(source, 1L, 1L, 1L), selected)
    expect_null(profile())
    explicit <- c(256L, 32L)
    options(faissR.metal_cagra_search_profile = explicit)
    expect_identical(index$search_batch(1L, 1L), explicit)
    expect_identical(index$query_batch(source, 1L, 1L, 1L), explicit)
    expect_identical(profile(), explicit)
})
