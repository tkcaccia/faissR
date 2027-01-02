test_that("private shard merge preserves exact IDs and distances", {
    skip_if_not_installed("Rcpp")
    expect_false("faissR_merge_knn_shard_v1" %in%
        getNamespaceExports("faissR"))
    header <- system.file("include", "faissR_api_v1.h",
        package = "faissR")
    Rcpp::cppFunction(
        code = '
        SEXP faissR_test_merge_shard(SEXP arguments, bool read = false,
                                    bool check_unwind = false) {
          if (read) return faissR_get_knn_rows_read_v1()(arguments);
          const auto merge = faissR_get_merge_knn_shard_v1();
          if (!check_unwind) return merge(arguments);
          bool unwound = false;
          struct Guard {
            bool& unwound;
            ~Guard() { unwound = true; }
          };
          try {
            const Guard guard{unwound};
            merge(arguments);
          } catch (const std::exception& error) {
            const std::string message(error.what());
            if (message.find("invalid neighbor") == std::string::npos) throw;
            return Rcpp::wrap(unwound);
          }
          return Rcpp::wrap(false);
        }',
        includes = paste0('#include "', header, '"')
    )
    paths <- paste0(tempfile(), c(".indices.u32", ".distances.f32"))
    on.exit(unlink(paths), add = TRUE)
    first <- list(indices_path = paths[[1L]],
        distances_path = paths[[2L]],
        indices = matrix(c(1L, 2L, 2L, 1L), nrow = 2L,
            byrow = TRUE),
        distances = matrix(c(0, 5, 0, 4), nrow = 2L,
            byrow = TRUE),
        query_first = 1, shard_first = 1, shard_rows = 2,
        n_vertices = 4, k = 2L, first_shard = TRUE,
        n_queries = 2, exclude_self = FALSE)
    identity <- faissR_test_merge_shard(first)
    expect_identical(identity$provider, "faissR")
    expect_identical(identity$method, "shard_merge")
    second <- first
    second$indices <- matrix(c(1L, 2L, 1L, 2L), nrow = 2L,
        byrow = TRUE)
    second$distances <- matrix(c(2, 3, 2, 3), nrow = 2L,
        byrow = TRUE)
    second$shard_first <- 3
    second$first_shard <- FALSE
    faissR_test_merge_shard(second)
    ids <- matrix(readBin(paths[[1L]], integer(), n = 4L,
        size = 4L, endian = "little"), nrow = 2L, byrow = TRUE)
    distances <- matrix(readBin(paths[[2L]], numeric(), n = 4L,
        size = 4L, endian = "little"), nrow = 2L, byrow = TRUE)
    expect_equal(ids, rbind(c(1L, 3L), c(2L, 3L)))
    expect_equal(distances, rbind(c(0, 2), c(0, 2)))
    bad <- second
    bad$indices[1L, 1L] <- 3L
    expect_error(faissR_test_merge_shard(bad),
        "invalid neighbor")
    expect_true(faissR_test_merge_shard(bad, check_unwind = TRUE))
    bad <- second
    bad$n_queries <- 3
    expect_error(faissR_test_merge_shard(bad),
        "unexpected size")
    self_paths <- paste0(tempfile(),
        c(".indices.u32", ".distances.f32"))
    on.exit(unlink(self_paths), add = TRUE)
    self_first <- first
    self_first$indices_path <- self_paths[[1L]]
    self_first$distances_path <- self_paths[[2L]]
    self_first$exclude_self <- TRUE
    faissR_test_merge_shard(self_first)
    self_second <- second
    self_second$indices_path <- self_paths[[1L]]
    self_second$distances_path <- self_paths[[2L]]
    self_second$exclude_self <- TRUE
    faissR_test_merge_shard(self_second)
    self_ids <- matrix(readBin(self_paths[[1L]], integer(), n = 4L,
        size = 4L, endian = "little"), nrow = 2L, byrow = TRUE)
    expect_equal(self_ids, rbind(c(3L, 4L), c(3L, 4L)))

    # Merge ordered rows, an out-of-order tie after conversion to float32,
    # repeated IDs and a replacement for an existing neighbor. Both halves
    # must still be checked even when the first k items are already known.
    merge_paths <- paste0(tempfile(), c(".indices.u32", ".distances.f32"))
    on.exit(unlink(merge_paths), add = TRUE)
    left <- list(indices_path = merge_paths[[1L]],
        distances_path = merge_paths[[2L]],
        indices = rbind(1:5, 1:5, 1:5),
        distances = rbind(c(0, 2, 4, 6, 8), c(0, 1, 2, 3, 4),
                          c(1, 2, 3, 4, 5)),
        query_first = 1, shard_first = 1, shard_rows = 5,
        n_vertices = 10, k = 4L, first_shard = TRUE,
        n_queries = 3, exclude_self = FALSE)
    faissR_test_merge_shard(left)
    right <- left
    right$first_shard <- FALSE
    right$shard_first <- 6
    right$indices <- rbind(1:5, c(4L, 1L, 2L, 3L, 5L),
                            c(3L, 3L, 4L, 1L, 2L))
    right$distances <- rbind(c(1, 3, 5, 7, 9), c(1, 1 + 2^-26, 5, 6, 7),
                              c(.25, .5, .5, 1, 1))
    faissR_test_merge_shard(right)
    read_ids <- function() matrix(readBin(merge_paths[[1L]], integer(),
        n = 12L, size = 4L), nrow = 3L, byrow = TRUE)
    expect_equal(read_ids(), rbind(c(1, 6, 2, 7), c(1, 2, 6, 9),
                                    c(8, 9, 1, 6)))
    right$distances[1L, ] <- c(.5, 3, 5, 7, 9)
    faissR_test_merge_shard(right)
    expect_equal(readBin(merge_paths[[2L]], numeric(), n = 4L, size = 4L),
        c(0, .5, 2, 3))
    right$distances[1L, 5L] <- Inf
    expect_error(faissR_test_merge_shard(right), "invalid neighbor")

    wide_paths <- paste0(tempfile(),
        c(".indices.u64.part", ".distances.f32.part"))
    on.exit(unlink(wide_paths), add = TRUE)
    wide <- list(indices_path = wide_paths[[1L]],
        distances_path = wide_paths[[1L]],
        indices = matrix(1L), distances = matrix(.5),
        query_first = 1, shard_first = 2^32 + 1, shard_rows = 2,
        n_vertices = 2^32 + 2, k = 1L, first_shard = TRUE,
        n_queries = 1, exclude_self = FALSE)
    expect_error(faissR_test_merge_shard(wide), "files must not alias")
    expect_false(file.exists(wide_paths[[1L]]))
    wide$distances_path <- wide_paths[[2L]]
    # The first shard may find just one output from a previous attempt.
    expect_true(file.create(wide_paths[[1L]]))
    wide$distances[1L, 1L] <- 2^128
    expect_error(faissR_test_merge_shard(wide), "invalid neighbor")
    expect_equal(file.size(wide_paths), c(0, 0))
    wide$distances[1L, 1L] <- (2 - 2^-23) * 2^127
    expect_identical(faissR_test_merge_shard(wide)$method, "shard_merge")
    expect_equal(file.size(wide_paths), c(8, 4))
    expect_identical(readBin(wide_paths[[2L]], numeric(), n = 1L, size = 4L),
        wide$distances[1L, 1L])

    if (.Platform$OS.type == "unix") {
        # The two names only become aliases when the first stream opens.
        unlink(wide_paths)
        expect_true(file.symlink(wide_paths[[1L]], wide_paths[[2L]]))
        expect_error(faissR_test_merge_shard(wide), "files must not alias")
        expect_equal(file.size(wide_paths), c(0, 0))
    }

    if (Sys.info()[["sysname"]] != "Linux") return(invisible(NULL))
    unlink(wide_paths)
    expect_true(file.create(wide_paths[[1L]]))
    expect_true(file.link(wide_paths[[1L]], wide_paths[[2L]]))
    expect_error(faissR_test_merge_shard(wide), "files must not alias")
    expect_equal(file.size(wide_paths), c(0, 0))

    work <- tempfile("wide-shard-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    sparse_prefix <- function(path, bytes) {
        stream <- file(path, "wb")
        on.exit(close(stream))
        seek(stream, bytes - 1, rw = "write")
        writeBin(as.raw(0), stream)
    }
    for (width in c(4L, 8L)) {
        query <- if (width == 4L) 2^32 - 6 else 2^32 + 3
        vertices <- if (width == 4L) 2^32 - 1 else 2^32 + 8
        prefix <- file.path(work, paste0("knn-", width))
        path <- paste0(prefix, ".indices.u", 8L * width)
        partial <- paste0(path, ".part")
        distances <- paste0(prefix, ".distances.f32")
        sparse_prefix(partial, (query - 1) * 2 * width)
        sparse_prefix(distances, (query - 1) * 2 * 4)
        shard <- list(indices_path = partial, distances_path = distances,
            indices = rbind(c(2L, 3L, 1L, 4L), c(3L, 1L, 4L, 2L)),
            distances = rbind(c(0, .25, .5, .75), c(0, .25, .5, .75)),
            query_first = query, shard_first = query - 1, shard_rows = 4,
            n_vertices = vertices, k = 2L, first_shard = TRUE,
            n_queries = query + 1, exclude_self = TRUE)
        faissR_test_merge_shard(shard)
        expect_identical(file.size(partial), (query + 1) * 2 * width)
        expect_identical(file.size(distances), (query + 1) * 2 * 4)
        shard$indices <- rbind(1:3, 1:3)
        shard$distances <- rbind(c(.25, .25, .75), c(0, .5, .5))
        shard$shard_first <- query + 1
        shard$shard_rows <- 3
        shard$first_shard <- FALSE
        faissR_test_merge_shard(shard)
        expect_true(file.rename(partial, path))
        read <- list(indices_path = path, distances_path = distances,
            n_rows = query + 1, n_reference = vertices, first_row = query,
            count = 2L, k = 2L, max_bytes = 128)
        result <- faissR_test_merge_shard(read, read = TRUE)
        expect_identical(result$indices,
            rbind(query + c(1, 2), query + c(-1, 2)))
        expect_equal(result$distances, rbind(c(.25, .25), c(.25, .5)))
    }
    bad <- first
    bad$indices_path <- file.path(work, "bad.indices.u32")
    bad$distances_path <- file.path(work, "bad.distances.f32")
    bad$n_vertices <- 2^32 + 1
    expect_error(faissR_test_merge_shard(bad), "needs a \\.u64 index file")
    bad$indices_path <- file.path(work, "bad.indices.u64")
    bad$n_queries <- 2^53 - 1
    bad$k <- 256L
    expect_error(faissR_test_merge_shard(bad), "file offset limit")
    bad$query_first <- 2^53
    expect_error(faissR_test_merge_shard(bad), "Invalid sharded KNN merge")
    expect_false(any(file.exists(c(bad$indices_path, bad$distances_path))))
})
