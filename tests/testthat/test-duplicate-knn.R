duplicate_repair_fixture <- function(data = rbind(matrix(0, 34, 2),
        matrix(c(4, 0), 34, 2, byrow = TRUE),
        rbind(c(1, 0), c(1, 0), c(0, 1), c(2, 0), c(5, 0))),
        distances = as.matrix(stats::dist(data))) {
    ordering <- t(vapply(seq_len(nrow(data)), function(row) {
        candidates <- order(distances[row, ], seq_len(nrow(data)))
        candidates[candidates != row][seq_len(30L)]
    }, integer(30L)))
    list(data = data, ids = ordering, distances = matrix(distances[
        cbind(rep(seq_len(nrow(data)), times = 30L), c(ordering))],
        nrow(data), 30L))
}

test_that("duplicate neighbor repair returns sparse Euclidean tail patches", {
    fixture <- duplicate_repair_fixture()
    for (slots in 1:3) {
        result <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
            fixture$distances, slots, workers = 2L)
        expect_equal(result$rows, 1:68)
        expect_equal(result$groups, 2)
        expect_equal(result$search_passes, 1L)
        expect_equal(result$search_backend, "cpu_exact")
        expect_equal(result$idx[1L, ], c(69, 71, 72)[seq_len(slots)])
        expect_equal(result$dist[1L, ], c(1, 1, 2)[seq_len(slots)])
        expect_equal(result$idx[35L, ], c(73, 72, 69)[seq_len(slots)])
        expect_equal(result$dist[35L, ], c(1, 2, 3)[seq_len(slots)])
    }
    fixture$distances[69L, ] <- 0
    result <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 1L)
    expect_equal(result$scanned_zero_rows, 69)
    expect_equal(result$rows, 1:68)
    expect_error(faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 1L, memory_limit = 65536), "memory limit")
})

test_that("duplicate neighbor repair agrees on file-backed and float32 inputs", {
    fixture <- duplicate_repair_fixture()
    paths <- c(tempfile(), tempfile(), tempfile())
    on.exit(unlink(paths))
    writeBin(as.numeric(t(fixture$data)), paths[[1L]], size = 4L,
        endian = "little")
    writeBin(as.integer(t(fixture$ids)), paths[[2L]], size = 4L,
        endian = "little")
    writeBin(as.numeric(t(fixture$distances)), paths[[3L]], size = 4L,
        endian = "little")
    source <- list(format = "f32", path = paths[[1L]],
        nrow = nrow(fixture$data), ncol = ncol(fixture$data))
    checksum <- tools::md5sum(paths)
    expected <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 3L)
    expect_identical(faissr_duplicate_graph_repairs(source, paths[[2L]],
        paths[[3L]], 3L), expected)
    expect_identical(faissr_duplicate_graph_repairs(float::fl(fixture$data),
        fixture$ids, float::fl(fixture$distances), 3L), expected)
    expect_identical(tools::md5sum(paths), checksum)
    writeBin(0, paths[[3L]], size = 4L, endian = "little")
    expect_error(faissr_duplicate_graph_repairs(source, paths[[2L]],
        paths[[3L]], 3L), "wrong extent")
})

test_that("nearby duplicate-only islands cannot anchor each other", {
    source <- rbind(matrix(0, 34, 2),
        matrix(c(0.125, 0), 34, 2, byrow = TRUE), c(3, 0), c(5, 0))
    fixture <- duplicate_repair_fixture(source)
    result <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 2L)
    expect_equal(result$rows, 1:68)
    expect_equal(result$idx[1L, ], c(69, 70))
    expect_equal(result$idx[35L, ], c(69, 70))
    expect_equal(result$dist[35L, ], c(2.875, 4.875))
    failure <- tryCatch(faissr_duplicate_graph_repairs(fixture$data,
        fixture$ids, fixture$distances, 3L), error = identity)
    expect_s3_class(failure, "faissr_duplicate_repair_insufficient_anchors")
    expect_match(conditionMessage(failure), "Too few distinct anchors")
    expect_equal(failure$search$groups, 2)
    expect_equal(failure$search$scanned_zero_rows, 68)
    expect_identical(failure$search$search_passes, 1L)
    expect_identical(failure$search$search_backend, "cpu_exact")
})

test_that("ordinary or wholly repeated inputs cannot yield arbitrary repairs", {
    fixture <- duplicate_repair_fixture()
    no_zero <- fixture$distances + 1
    result <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        no_zero, 1L)
    expect_identical(result$rows, numeric())
    expect_identical(result$search_passes, 0L)
    expect_error(faissr_duplicate_graph_repairs(fixture$data * 0, fixture$ids,
        fixture$distances * 0, 1L), "Too few distinct anchors",
        class = "faissr_duplicate_repair_insufficient_anchors")
    bad <- tryCatch(faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 1L, memory_limit = 65536), error = identity)
    expect_s3_class(bad, "error")
    expect_false(inherits(bad, "faissr_duplicate_repair_insufficient_anchors"))
})

test_that("resident ALTREP buffers are supported under the memory limit", {
    fixture <- duplicate_repair_fixture()
    n <- nrow(fixture$data)
    distances <- as.double(seq_len(n * 30L))
    dim(distances) <- c(n, 30L)
    features <- as.double(seq_len(n * 256L))
    dim(features) <- c(n, 256L)
    expect_error(faissr_duplicate_graph_repairs(features, fixture$ids,
        distances, 1L, memory_limit = 128 * 1024),
        "memory limit cannot materialize input buffers")
    expect_error(faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        distances, 1L, memory_limit = 80 * 1024),
        "memory limit")
    lazy <- faissr_duplicate_graph_repairs(features, fixture$ids,
        distances, 1L, memory_limit = 512 * 1024)
    eager <- faissr_duplicate_graph_repairs(features + 0, fixture$ids,
        distances + 0, 1L, memory_limit = 128 * 1024)
    expect_identical(lazy, eager)
    expect_length(lazy$rows, 0L)
    # A pointer probe itself can allocate. Reserve even for a reused
    # wrapper, and do not charge an ordinary contiguous matrix.
    expect_error(faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        distances, 1L, memory_limit = 80 * 1024), "memory limit")
    expect_identical(faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        distances + 0, 1L, memory_limit = 80 * 1024), lazy)
})

test_that("duplicate repair reserves shared ALTREP storage only once", {
    fixture <- duplicate_repair_fixture()
    values <- function() {
        x <- as.double(seq_len(nrow(fixture$data) * 30L))
        dim(x) <- dim(fixture$ids)
        x
    }
    shared <- values()
    # 96 KiB permits one 17,520-byte payload above the 64 KiB overhead.
    expect_error(faissr_duplicate_graph_repairs(shared, fixture$ids,
        values(), 1L, memory_limit = 96 * 1024), "memory limit")
    result <- faissr_duplicate_graph_repairs(shared, fixture$ids, shared,
        1L, memory_limit = 96 * 1024)
    expect_length(result$rows, 0L)
})

test_that("extreme finite double distances remain eligible and correctly ranked", {
    for (scale in c(1e-200, 1e200, 1e306)) {
        data <- matrix(c(rep(0, 31L), 2 * scale, scale), ncol = 1L)
        exact <- abs(outer(data[, 1L], data[, 1L], "-"))
        fixture <- duplicate_repair_fixture(data, exact)
        result <- faissr_duplicate_graph_repairs(data, fixture$ids,
            fixture$distances, 2L)
        expect_identical(result$idx[1L, ], c(33, 32))
        expect_equal(result$dist[1L, ] / scale, c(1, 2))
    }
})

test_that("multi-block parallel search agrees with serial search", {
    values <- rep(c(0, 0.125, seq_len(12L)), length.out = 600L)
    values[values >= 1] <- seq_len(sum(values >= 1))
    column <- as.double(values)
    fixture <- duplicate_repair_fixture(matrix(rep(column, 12L), ncol = 12L))
    one <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 3L, memory_limit = 160 * 1024, workers = 1L)
    two <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 3L, memory_limit = 160 * 1024, workers = 2L)
    expect_identical(two, one)
    expect_equal(two$groups, 2)
    expect_equal(two$rows, which(column < 1))
    expect_equal(two$idx[1L, ], c(3, 4, 5))
})

test_that("reused file proof-cache slots cannot misidentify another group", {
    data <- cbind(seq_len(500L) / 2 + 1, 0)
    data[c(seq_len(34L), 450:457), 1L] <- 0
    data[104:137, 1L] <- 0.125
    fixture <- duplicate_repair_fixture(data)
    paths <- c(tempfile(), tempfile(), tempfile())
    on.exit(unlink(paths))
    writeBin(as.numeric(t(data)), paths[[1L]], size = 4L, endian = "little")
    writeBin(as.integer(t(fixture$ids)), paths[[2L]], size = 4L,
        endian = "little")
    writeBin(as.numeric(t(fixture$distances)), paths[[3L]], size = 4L,
        endian = "little")
    source <- list(format = "f32", path = paths[[1L]],
        nrow = nrow(data), ncol = ncol(data))
    # At 128 KiB the row IDs 1 and 104 share a proof-cache slot on 64-bit R.
    serial <- faissr_duplicate_graph_repairs(data, fixture$ids,
        fixture$distances, 2L, memory_limit = 128 * 1024)
    file <- faissr_duplicate_graph_repairs(source, paths[[2L]], paths[[3L]],
        2L, memory_limit = 128 * 1024, workers = 2L)
    expect_identical(file, serial)
    expect_equal(file$groups, 2)
    expect_equal(file$rows, which(data[, 1L] < 1))
    expect_equal(file$dist[1L, ], c(18.5, 19))
    expect_equal(file$dist[35L, ], c(18.375, 18.875))
})

test_that("file views preserve offsets above uint32 byte limits", {
    skip_on_os("windows")
    fixture <- duplicate_repair_fixture()
    path <- tempfile()
    on.exit(unlink(path))
    parent_prefix_rows <- 2^31 + 3
    stream <- file(path, "w+b")
    tryCatch({
        seek(stream, parent_prefix_rows * ncol(fixture$data) * 4,
            origin = "start", rw = "write")
        writeBin(as.numeric(t(fixture$data)), stream, size = 4L,
            endian = "little")
    }, finally = close(stream))
    source <- list(format = "view", first = parent_prefix_rows + 1,
        nrow = nrow(fixture$data),
        source = list(format = "f32", path = path,
            nrow = parent_prefix_rows + nrow(fixture$data),
            ncol = ncol(fixture$data)))
    expected <- faissr_duplicate_graph_repairs(fixture$data, fixture$ids,
        fixture$distances, 2L)
    expect_identical(faissr_duplicate_graph_repairs(source, fixture$ids,
        fixture$distances, 2L), expected)
})

test_that("malformed candidate graphs and implicit integer conversion fail", {
    fixture <- duplicate_repair_fixture()
    ids <- fixture$ids
    ids[1L, 2L] <- ids[1L, 1L]
    expect_error(faissr_duplicate_graph_repairs(fixture$data, ids,
        fixture$distances, 1L), "Repeated self-KNN ID")
    ids[1L, 2L] <- 1L
    expect_error(faissr_duplicate_graph_repairs(fixture$data, ids,
        fixture$distances, 1L), "Invalid self-KNN ID")
    integers <- matrix(as.integer(fixture$data), nrow(fixture$data))
    expect_error(faissr_duplicate_graph_repairs(integers, fixture$ids,
        fixture$distances, 1L), "requires double or float32")
})

test_that("resident float32 repair retains the smallest eligible ID across owners", {
    skip_if_not_installed("float")
    n <- 263L
    x <- matrix(0, n, 17L)
    x[, 1L] <- seq_len(n) + 10
    x[1:32, 1L] <- 0
    x[101:132, 1L] <- 0.25
    x[c(41L, 199L), 1L] <- 1
    x[c(70L, 201L), 1L] <- -1
    x[262L, 1L] <- 2
    x[263L, 1L] <- -2
    fixture <- duplicate_repair_fixture(x)
    # A rounded-to-zero KNN row with different vectors remains an anchor.
    fixture$distances[41L, ] <- 0
    file <- tempfile()
    on.exit(unlink(file))
    writeBin(as.numeric(t(x)), file, size = 4L, endian = "little")
    reference <- list(format = "f32", path = file, nrow = n, ncol = ncol(x))
    parent <- float::fl(rbind(10, x, 20))
    view <- list(format = "view", nrow = n, first = 2L,
        source = list(format = "memory", data = parent,
            nrow = n + 2L, ncol = ncol(x)))
    repair <- function(source, slots, workers) faissr_duplicate_graph_repairs(
        source, fixture$ids, fixture$distances, slots, workers = workers)
    for (slots in 1:3) {
        control <- repair(reference, slots, 1L)
        expect_equal(control$idx[1L, ], c(41, 70, 262)[seq_len(slots)])
        for (threads in 1:4) {
            expect_identical(repair(float::fl(x), slots, threads), control)
            expect_identical(repair(view, slots, threads), control)
        }
    }
    x[190L, 17L] <- NaN
    expect_error(repair(float::fl(x), 2L, 4L), "nonfinite")
})

test_that("float screening preserves exact duplicate anchors near ties", {
    skip_if_not_installed("float")
    normal <- matrix(2, 199L, 97L)
    normal[1:34, ] <- 0
    normal[35:199, 1L] <- seq_len(165)
    normal[c(39L, 42L, 158L, 189L), ] <- 1
    normal[39L, 7L] <- 1 + 2^-21
    normal[42L, 7L] <- 1 + 2^-23
    normal[158L, 7L] <- 1 - 2^-24
    # A finite cutoff followed by rows whose squared norm exceeds FLT_MAX.
    # Exercise sums below and above the normal float32 range, too.
    path <- tempfile()
    on.exit(unlink(path))
    for (scale in 2^c(0, -80, 72)) {
        scaled <- normal * scale
        scaled[97:127, 97L] <- 2^64
        x <- float::fl(scaled)
        f <- duplicate_repair_fixture(float::dbl(x))
        writeBin(as.numeric(t(f$data)), path, size = 4L, endian = "little")
        file <- list(format = "f32", path = path, nrow = nrow(x),
            ncol = ncol(x))
        repair <- function(data, w) faissr_duplicate_graph_repairs(
            data, f$ids, f$distances, 3L, workers = w)
        truth <- repair(file, 1L)
        expect_equal(truth$idx[1L, ], c(158, 189, 42))
        for (n in c(1L, 2L, 4L))
            expect_identical(repair(x, n), truth)
    }
})

test_that("explicit repair devices and byte limits are validated", {
    f <- duplicate_repair_fixture()
    repair <- function(ids = NULL, cap = 0) faissr_duplicate_graph_repairs(
        f$data, f$ids, f$distances, 1L, devices = ids, device_limit = cap)
    for (bad in list(integer(), TRUE, NA_real_, -1, 0.5, Inf, 2^31,
            c(0, 0), 0:16, factor(1), matrix(0), "0"))
        expect_error(repair(bad), "device")
    for (bad in list(FALSE, NA_integer_, -1, Inf, 1.5, 2^53, c(1, 2), "0"))
        expect_error(repair(0L, bad), "device_limit")
    expect_error(repair(cap = 1), "explicit devices")
    expect_error(repair(0L), "resident float32|unavailable")
})

test_that("CUDA repair keeps exact winners and reports actual work", {
    skip_if_not_installed("float")
    skip_if_not(cuda_available())
    f <- duplicate_repair_fixture()
    x <- float::fl(f$data)
    repair <- function(slots, ids = NULL, distances = f$distances)
        faissr_duplicate_graph_repairs(x, f$ids, distances, slots,
            devices = ids)
    empty <- repair(1L, 0L, f$distances + 1)
    expect_identical(empty$search_backend, "none")
    expect_identical(empty$search_passes, 0L)
    expect_null(empty$cuda)
    for (slots in 1:3) {
        cpu <- repair(slots)
        gpu <- repair(slots, 0)
        fields <- c("rows", "idx", "dist", "groups", "scanned_zero_rows")
        expect_identical(gpu[fields], cpu[fields])
        expect_identical(gpu$search_backend, "cuda_screen_cpu_exact")
        expect_identical(gpu$cuda$devices, 0L)
        expect_identical(gpu$search_passes, gpu$cuda$batches)
        expect_equal(gpu$cuda$rows, nrow(x))
        expect_gt(gpu$cuda$survivors, 0)
        expect_gt(gpu$cuda$h2d_bytes, 0)
        expect_gt(gpu$cuda$d2h_bytes, 0)
    }
})

test_that("CUDA screening returns exact sparse and saturated anchors", {
    skip_if_not_installed("float")
    skip_if_not(cuda_available())
    for (tail in list(seq_len(512L), rep(c(-1, 1), 25L))) {
        f <- duplicate_repair_fixture(cbind(c(rep(0, 36L), tail), 0))
        x <- float::fl(f$data)
        run <- function(devices) faissr_duplicate_graph_repairs(
            x, f$ids, f$distances, 1L, devices = devices)
        host <- run(NULL)
        gpu <- run(0L)
        keys <- c("rows", "idx", "dist", "groups", "scanned_zero_rows")
        expect_identical(gpu[keys], host[keys])
        expect_identical(gpu$search_backend, "cuda_screen_cpu_exact")
        dense <- 4 * ceiling(nrow(x) / 32) * gpu$groups
        if (length(tail) > 50L)
            expect_lt(gpu$cuda$d2h_bytes, 8 + dense)
        else
            expect_equal(gpu$cuda$d2h_bytes, 8 + dense)
    }
})

test_that("an anchor plan cannot request two owners", {
    run <- getFromNamespace("duplicate_graph_repairs_cpp", "faissR")
    expect_error(run(list(borrow = TRUE, finish = NULL)),
        "Conflicting CUDA anchor ownership")
})

test_that("failed anchor searches preserve their scope", {
    x <- rbind(matrix(0, 34L, 4L), rep(1, 4L))
    d <- duplicate_repair_fixture(x)
    run <- function(...) tryCatch(faissr_duplicate_graph_repairs(
        d$data, d$ids, d$distances, 2L, ...),
        faissr_duplicate_repair_insufficient_anchors = function(e) e$search)
    a <- run()
    expect_true(a$insufficient_anchors)
    expect_identical(a$search_backend, "cpu_exact")
    expect_identical(a$search_passes, 1L)
    expect_equal(a$scanned_zero_rows, 34)
    expect_equal(a$groups, 1)
    expect_null(a$cuda)
    if (cuda_available() && requireNamespace("float", quietly = TRUE)) {
        d$data <- float::fl(d$data)
        d$distances <- float::fl(d$distances)
        b <- run(devices = 0L)
        expect_identical(b$search_backend, "cuda_screen_cpu_exact")
        expect_identical(b$cuda$devices, 0L)
        expect_identical(b$search_passes, b$cuda$batches)
        expect_equal(b$cuda$rows, 35)
    }
})
