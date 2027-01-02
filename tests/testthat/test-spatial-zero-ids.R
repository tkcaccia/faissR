test_that("spatial merge keeps distinct zero-distance IDs and suppresses repeats", {
    skip_if(.Platform$endian != "little")
    scratch <- tempfile()
    dir.create(scratch)
    on.exit(unlink(scratch, recursive = TRUE))
    rows <- seq_len(4099L)
    n <- length(rows)
    neighbor <- function(shift) (rows - 1L + shift) %% n + 1L
    emit <- function(name, a, b) {
        path <- file.path(scratch, name)
        cagra_spatial_io("emit", path = path, members = rows, queries = rows,
            first = 1L, indices = cbind(neighbor(a), neighbor(b), neighbor(4L)),
            distances = matrix(rep(c(0, 0, 1), each = n), ncol = 3L))
        path
    }
    a <- emit("a", 1L, 3L)
    b <- emit("b", 2L, 1L)
    expected <- as.integer(apply(cbind(neighbor(1L), neighbor(2L),
        neighbor(3L)), 1L, sort))
    for (workers in c(1L, 2L)) {
        paths <- file.path(scratch, paste0(workers, c(".ids", ".dist")))
        streams <- if (workers == 1L) c(a, b) else c(b, a)
        cagra_spatial_io("merge", paths = streams, indices = paths[1L],
            distances = paths[2L], rows = n, k = 3L, workers = workers)
        expect_identical(readBin(paths[1L], "integer", n * 3L), expected)
        expect_identical(readBin(paths[2L], "numeric", n * 3L, size = 4L),
            numeric(n * 3L))
    }
    expect_error(emit("self", 0L, 2L), "Invalid spatial CAGRA neighbor")
})

test_that("zero-distance spatial records preserve full signed row IDs", {
    skip_if(.Platform$endian != "little")
    path <- tempfile()
    on.exit(unlink(path))
    ids <- c(16777215L, 16777216L, 16777217L, 2147483646L)
    cagra_spatial_io("emit", path = path, members = ids,
        queries = .Machine$integer.max, first = 1L,
        indices = matrix(1:4, nrow = 1L), distances = matrix(0, 1L, 4L))
    record <- readBin(path, "integer", 9L)
    expect_identical(record[c(1L, 3L, 5L, 7L, 9L)],
        c(.Machine$integer.max, rep(0L, 4L)))
    expect_identical(record[c(2L, 4L, 6L, 8L)], ids)
})
