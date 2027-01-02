test_that("spatial CAGRA packs and merges bounded file-backed rows", {
    scratch <- tempfile("cagra-spatial-")
    dir.create(scratch)
    on.exit(unlink(scratch, recursive = TRUE))
    path <- file.path(scratch, "data.f32")
    x <- cbind(c(0, 1, 9, 10), c(0, 0, 0, 0))
    writeBin(as.numeric(t(x)), path, size = 4L, endian = "little")
    source <- list(path = path, format = "f32", nrow = 4L, ncol = 2L)
    io <- faissR:::cagra_spatial_io
    centers <- x[c(1L, 4L), , drop = FALSE]
    best <- io("pack", source = source, centers = centers,
        prefix = file.path(scratch, "staged"), batch = 2L, workers = 2L,
        capacity = 4L, minimum = 1L, maximum = 2L, margin = 0,
        store_vectors = FALSE)
    both <- io("pack", source = source, centers = centers,
        prefix = file.path(scratch, "packed"), batch = 2L, workers = 2L,
        capacity = 4L, minimum = 2L, maximum = 2L, margin = 0,
        store_vectors = TRUE)
    expect_identical(best$counts, c(2L, 2L, 0L, 0L))
    expect_identical(both$counts, rep(2L, 4))
    expect_identical(readBin(both$ids[[3L]], "integer", n = 2L,
        endian = "little"), 3:4)
    keys <- readBin(best$ids[[1L]], "integer", n = 2L, endian = "little")
    expect_identical(keys, 1:2)
    expect_false(file.exists(best$vectors[[1L]]))
    io("gather", source = source, path = best$vectors[[1L]],
        members = keys, append = FALSE)
    expect_identical(readBin(best$vectors[[1L]], "numeric", n = 4L,
        size = 4L, endian = "little"), as.numeric(t(x[1:2, ])))

    ids <- file.path(scratch, "graph.ids")
    distances <- file.path(scratch, "graph.distances")
    results <- file.path(scratch, c("candidate-a", "candidate-b"))
    for (result in results) {
        io("emit", path = result, members = 1:4, queries = 1:4, first = 1L,
            indices = matrix(c(2L, 1L, 4L, 3L), ncol = 1L),
            distances = matrix(1, nrow = 4L))
    }
    io("merge", paths = results, indices = ids, distances = distances,
        rows = 4L, k = 1L)
    expect_identical(readBin(ids, "integer", n = 4L, endian = "little"),
        c(2L, 1L, 4L, 3L))
    expect_identical(readBin(distances, "numeric", n = 4L,
        size = 4L, endian = "little"), rep(1, 4))
})

test_that("virtual CUDA partitions match physically packed reference rows", {
    api <- asNamespace("faissR")
    skip_if_not(api$file_cagra_compact_supported_cpp())
    skip_if_not(faissR::cuda_available())
    scratch <- tempfile("cagra-spatial-native-")
    dir.create(scratch)
    on.exit(unlink(scratch, recursive = TRUE), add = TRUE)
    set.seed(367L)
    x <- matrix(runif(1024L * 12L), 1024L)
    view <- c(seq(2L, 1024L, 2L), seq(1L, 255L, 2L))
    create <- function(name, value) {
        path <- file.path(scratch, name)
        writeBin(as.numeric(t(value)), path, size = 4L, endian = "little")
        list(path = path, format = "f32", nrow = nrow(value), ncol = ncol(value))
    }
    canonical <- create("canonical.f32", x)
    packed <- create("packed.f32", x[view, ])
    scale <- api$file_cagra_compact_scale_cpp(canonical)
    fit <- function(source, rows, cache) {
        before <- options(faissR.cuvs_cagra_compact_row_view = rows,
            faissR.cuvs_cagra_compact_reference_cache = cache)
        on.exit(options(before), add = TRUE)
        graph <- list()
        gather <- function(first, ids, distances) {
            graph[[as.character(first)]] <<- list(ids = ids, distances = distances)
        }
        details <- api$file_cagra_compact_self_cpp(source, 30L, 64L, 512L,
            2L, 1024^3, 1024^3, 1L, gather, reference_rows = 512L,
            scale = scale, bounded_rerank = TRUE)
        list(graph = graph, details = details)
    }
    regular <- fit(packed, NULL, FALSE)
    streamed <- fit(canonical, view, TRUE)
    expect_true(streamed$details$file_row_view)
    expect_equal(streamed$details$cached_reference_bytes, 512 * 12 * 4)
    expect_equal(regular$details$tie_index_bytes, 0)
    expect_equal(streamed$details$tie_index_bytes, 512 * 12)
    expect_equal(streamed$details$recovered_zero_links, 0)
    expect_equal(streamed$graph, regular$graph, tolerance = 1e-7)
})

test_that("compact CAGRA reports each strategy across all reference groups", {
    plain <- list(candidate_order = "in_place_radix",
        shortlist_merge = "host_pair")
    cached <- list(candidate_order = "cached_reference",
        shortlist_merge = "host_pair")
    gpu <- list(candidate_order = "cached_reference",
        shortlist_merge = "cuda_bitonic")
    expect_identical(compact_group_methods(list(plain, plain)), plain)
    expect_identical(compact_group_methods(list(cached)), cached)
    expect_identical(compact_group_methods(list(plain, cached)),
        list(candidate_order = "mixed", shortlist_merge = "host_pair"))
    expect_identical(compact_group_methods(list(gpu, cached)),
        list(candidate_order = "cached_reference", shortlist_merge = "mixed"))
})

test_that("raw CUDA reference groups validate cached and streaming orders", {
    skip_if_not(file_cagra_compact_supported_cpp())
    skip_if_not(faissR::cuda_available())
    path <- tempfile(fileext = ".f32")
    on.exit(unlink(path), add = TRUE)
    set.seed(42)
    x <- matrix(runif(1024L * 12L), 1024L)
    writeBin(as.numeric(t(x)), path, size = 4L, endian = "little")
    source <- list(path = path, format = "f32", nrow = 1024L, ncol = 12L)
    plan <- list(group_layout = list(build_shard_rows_cap = 512L,
        budget_bytes = 0), device_budget_bytes = 1024^3)
    scale <- file_cagra_compact_scale_cpp(source)
    fit <- function(first, cached) {
        before <- options(faissR.cuvs_cagra_compact_reference_cache = cached,
            faissR.cuvs_cagra_compact_row_view = NULL)
        on.exit(options(before))
        blocks <- list()
        emit <- function(row, start, count, group, values) {
            blocks[[as.character(row)]] <<- values
        }
        details <- compact_raw_group(source, 30L, 64L, 2L, 1024^3, plan,
            scale, first, 512L, 1L, emit)
        expect_equal(details$cached_reference_bytes,
            if (cached) 512 * 12 * 4 else 0)
        expect_identical(details$candidate_order,
            if (cached) "cached_reference" else "in_place_radix")
        expect_length(blocks, 16L)
        blocks
    }
    for (first in c(1L, 513L)) {
        streamed <- fit(first, FALSE)
        cached <- fit(first, TRUE)
        expect_equal(cached, streamed, tolerance = 1e-7)
    }
})
