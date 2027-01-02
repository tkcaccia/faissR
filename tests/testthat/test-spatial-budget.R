test_that("spatial CAGRA shares host memory and keeps device limits separate", {
    skip_if_not(file_cagra_compact_supported_cpp())
    gib <- 2^30
    spec <- list(rows = 3000000L, columns = 80L, k = 20L, batch = 1024L,
        workers = 4L, devices = c(2L, 0L), ram = 8 * gib, vram = 3 * gib,
        profile = compact_cagra_auto_profile(3000000L, 80L, 20L, .99),
        hardware = list(rss = gib / 2, free = 20 * gib, used = gib / 2))
    plan <- cagra_spatial_io("multi_plan", spec = spec)
    expect_gte(as.double(plan$groups) * plan$capacity, spec$rows)
    expect_lte(2 * plan$host_per_device + spec$hardware$rss, spec$ram)
    expect_lte(plan$device_workspace + plan$vram_reserve, spec$vram)
    expect_gt(plan$vram_reserve, spec$hardware$used)
    constrained <- spec
    constrained$devices <- 0:3
    smaller <- cagra_spatial_io("multi_plan", spec = constrained)
    expect_lt(smaller$host_per_device, plan$host_per_device)
    expect_equal(smaller$device_workspace, plan$device_workspace)
    for (fault in list(list(ram = gib / 2), list(vram = gib / 2),
            list(workers = 1L), list(columns = 512L))) {
        expect_error(cagra_spatial_io("multi_plan",
            spec = utils::modifyList(spec, fault)), "spatial CAGRA")
    }
    expect_error(cagra_spatial_plan(list(nrow = spec$rows,
        ncol = spec$columns), spec$k, .99, 2L, spec$ram, spec$vram,
        c(0L, 0L)), "one CPU worker")
})

test_that("spatial merge requires each nonempty candidate stream", {
    files <- tempfile(pattern = paste0("stream-", 1:4))
    on.exit(unlink(files))
    paths <- list(files[1:2], files[3:4])
    counts <- c(2L, 1L, 0L, 3L)
    writeBin(raw(24L), files[1L])
    writeBin(raw(12L), files[3L])
    expect_error(cagra_spatial_streams(paths, counts, 1L), "incomplete")
    writeBin(raw(35L), files[4L])
    expect_error(cagra_spatial_streams(paths, counts, 1L), "incomplete")
    writeBin(raw(36L), files[4L])
    expect_identical(cagra_spatial_streams(paths, counts, 1L), files[-2L])
})

test_that("only short automatic high-recall split builds get extra rounds", {
    skip_if_not(file_cagra_compact_supported_cpp())
    mib <- 1024^2
    p <- c(1L, 128L, 7L, 42L, 74L)
    old <- options(faissR.cuvs_cagra_compact_profile = p)
    on.exit(options(old), add = TRUE)
    settings <- list(profile = p, k = 30L, batch = 4096L, workers = 8L,
        host_limit = 8000 * mib, layout = list(
            group_layout = list(build_shard_rows_cap = 500000L,
                budget_bytes = 128 * mib),
            device_free_at_planning_bytes = 12000 * mib))
    resolve <- function(s, n, t = .99, manual = NULL)
        cagra_spatial_split_profile(s, 96L, n, t, manual)
    changed <- replace(p, 3L, 9L)
    expect_identical(resolve(settings, 50000L), p)
    expect_identical(resolve(settings, 250000L), changed)
    expect_identical(resolve(settings, 250000L, .95), p)
    expect_identical(resolve(settings, 250000L, .90), p)
    expect_identical(resolve(settings, 250000L, .99, p), p)
    roomy <- settings
    roomy$layout$group_layout$budget_bytes <- 2048 * mib
    expect_identical(resolve(roomy, 250000L), p)
    roomy$layout$group_layout$build_shard_rows_cap <- 120000L
    expect_identical(resolve(roomy, 250000L), changed)
    strong <- settings
    strong$profile[[3L]] <- 16L
    expect_identical(resolve(strong, 250000L), strong$profile)
    settings$spec <- list(devices = 0:1, workers = 8L,
        hardware = list(free = 12000 * mib))
    settings$plan <- list(host_per_device = 4000 * mib,
        device_workspace = 128 * mib)
    expect_identical(resolve(settings, 250000L), changed)
    expect_identical(resolve(settings, 50000L), p)
    expect_identical(settings$profile, p)
})

test_that("search replicas share the reference cache and preserve routes", {
    skip_if_not(file_cagra_compact_supported_cpp())
    gib <- 2^30
    # Imbalanced primary and extra-query counts. Only planning is performed.
    counts <- c(12084719L, 10672959L, 10674837L, 7119985L, 9447500L,
        22708827L, 9567619L, 29219295L, 16606902L, 12313799L)
    spec <- list(rows = sum(counts[1:5]), columns = 96L, k = 30L,
        batch = 4096L, workers = 8L, ram = floor(12.8 * gib),
        vram = 4.625 * gib, profile = c(2L, 192L, 16L, 64L, 96L),
        hardware = list(rss = 790 * 2^20, free = 90 * gib, used = 565 * 2^20))
    plan <- function(cards, disk = 256 * gib, hits = counts) {
        spec$devices <- seq_len(cards) - 1L
        cagra_spatial_io("multi_plan", spec = spec, counts = hits,
            disk_free = disk)
    }
    layouts <- lapply(c(2L, 4L, 8L), plan)
    expect_equal(unique(vapply(layouts, `[[`, 0L, "groups")), 5L)
    expect_length(unique(vapply(layouts, `[[`, 0L, "capacity")), 1L)
    expect_equal(layouts[[1L]]$tiles, 5L)
    expect_equal(vapply(layouts, function(x) x$tiles, 0L), rep(5L, 3L))
    expect_gt(layouts[[2L]]$replicas, 1L)
    expect_gt(layouts[[3L]]$replicas, 1L)
    for (i in seq_along(layouts)) {
        fit <- layouts[[i]]
        expect_equal(fit$teams * fit$replicas, 2^i)
        expect_equal(fit$tile_query_rows, sum(counts))
        expect_lte(fit$teams * (fit$host_per_team +
            4 * max(counts[1:5] + counts[6:10])) +
            spec$hardware$rss, spec$ram)
        expect_equal(fit$candidate_and_output_bytes,
            fit$tile_query_rows * (4 + 8 * spec$k) + spec$rows * 8 * spec$k)
        expect_lte(2^i * (fit$host_per_device + 4 * max(
            counts[1:5] + counts[6:10])) + spec$hardware$rss, spec$ram)
        expect_lte(fit$device_workspace + fit$vram_reserve, spec$vram)
    }
    need <- layouts[[2L]]$candidate_and_output_bytes + 2 * gib
    expect_equal(plan(4L, need), layouts[[2L]])
    expect_error(plan(4L, need - 1), "Insufficient disk")
    expect_error(plan(4L, hits = replace(counts, 1L, 100L)), "membership")
})

test_that("spatial top-k keeps the closest unique IDs across tile ties", {
    files <- tempfile(pattern = paste0("tile-", 1:4))
    on.exit(unlink(files))
    write_list <- function(f, second) {
        out <- file(f, open = "wb")
        on.exit(close(out))
        for (row in 1:4) {
            writeBin(row, out, size = 4L)
            writeBin(row %% 4L + 1L, out, size = 4L)
            writeBin(0.5, out, size = 4L)
            writeBin((row + second) %% 4L + 1L, out, size = 4L)
            writeBin(1.0, out, size = 4L)
        }
    }
    write_list(files[[1L]], 1L)
    write_list(files[[2L]], 2L)
    cagra_spatial_io("merge", paths = files[2:1], indices = files[[3L]],
        distances = files[[4L]], rows = 4L, k = 2L)
    expect_identical(readBin(files[[3L]], "integer", 8L, size = 4L),
        c(2L, 3L, 3L, 1L, 4L, 1L, 1L, 2L))
    expect_equal(readBin(files[[4L]], "numeric", 8L, size = 4L),
        rep(c(0.5, 1.0), 4L))
})

test_that("billion-row admission charges one routed ID view per team", {
    skip_if_not(file_cagra_compact_supported_cpp())
    gib <- 2^30
    spec <- list(rows = 1000000003L, columns = 96L, k = 30L, batch = 4096L,
        workers = 8L, ram = floor(12.8 * gib), vram = 4.625 * gib,
        profile = c(2L, 192L, 16L, 64L, 96L),
        hardware = list(rss = 790 * 2^20, free = 90 * gib, used = 565 * 2^20))
    for (width in c(4L, 8L)) {
        spec$devices <- seq_len(width) - 1L
        first <- cagra_spatial_io("multi_plan", spec = spec)
        parts <- as.integer(diff(floor((0:first$groups) *
            as.double(spec$rows) / first$groups)))
        counts <- c(parts, 2L * parts)
        plan <- function(disk) cagra_spatial_io("multi_plan", spec = spec,
            counts = counts, disk_free = disk)
        fit <- plan(4 * 1024^4)
        expect_equal(fit$teams * fit$replicas, width)
        expect_equal(fit$membership_bytes_per_team, 12 * max(parts))
        expect_lte(fit$teams * (fit$host_per_team +
            fit$membership_bytes_per_team) + spec$hardware$rss, spec$ram)
        expect_gte(fit$tile_query_rows, 3 * spec$rows)
        need <- 8 * spec$rows * spec$k + fit$tile_query_rows * (4 + 8 * spec$k)
        expect_equal(fit$candidate_and_output_bytes, need)
        expect_error(plan(need + 2 * gib - 1), "Insufficient disk")
    }
})

test_that("bounded merge preserves ties across batches and rejects gaps", {
    root <- tempfile()
    dir.create(root)
    on.exit(unlink(root, recursive = TRUE))
    n <- 4099L
    rows <- seq_len(n)
    ids <- function(offset) (rows + offset - 1L) %% n + 1L
    part <- function(name, offset) {
        path <- file.path(root, name)
        cagra_spatial_io("emit", path = path, members = rows, queries = rows,
            first = 1L, indices = cbind(ids(3L), ids(1L), ids(offset)),
            distances = matrix(rep(c(1, .5, 1), each = n), ncol = 3L))
        path
    }
    a <- part("first", 2L)
    b <- part("second", 4L)
    merge <- function(workers, input, label) {
        paths <- file.path(root, paste0(label, c(".ids", ".dist")))
        cagra_spatial_io("merge", paths = input, indices = paths[1L],
            distances = paths[2L], rows = n, k = 3L, workers = workers)
        lapply(paths, readBin, what = "raw", n = n * 12L)
    }
    one <- merge(1L, c(a, b), "single")
    many <- merge(4L, c(b, a), "parallel")
    expect_identical(one, many)
    best <- t(apply(cbind(ids(2L), ids(3L), ids(4L)), 1L, sort))[, 1:2]
    expect_equal(readBin(many[[1L]], "integer", n * 3L),
        as.vector(t(cbind(ids(1L), best))))
    expect_equal(readBin(many[[2L]], "numeric", n * 3L, size = 4L),
        rep(c(.5, 1, 1), n))
    gap <- part("missing", 1L)
    expect_error(merge(4L, gap, "rejected"), "Incomplete")
    expect_error(merge(0L, a, "invalid"), "Invalid")
})

test_that("replica teams can fit when private host caches cannot", {
    skip_if_not(file_cagra_compact_supported_cpp())
    gib <- 2^30
    spec <- list(rows = 1000000L, columns = 96L, k = 30L, batch = 4096L,
        workers = 8L, devices = 0:7, ram = 2.5 * gib, vram = 4.625 * gib,
        profile = c(2L, 192L, 16L, 64L, 96L),
        hardware = list(rss = gib / 2, free = 90 * gib, used = 565 * 2^20))
    preliminary <- cagra_spatial_io("multi_plan", spec = spec)
    expect_equal(preliminary$tile_capacity, 0L)
    plan <- function(s) cagra_spatial_io("multi_plan", spec = s,
        counts = rep(200000L, 10L), disk_free = 20 * gib)
    fit <- plan(spec)
    expect_gt(fit$replicas, 1L)
    expect_equal(fit$teams * fit$replicas, 8L)
    expect_equal(fit$membership_bytes_per_team, 4 * 400000)
    expect_equal(fit$tile_query_rows, 2000000)
    expect_lte(fit$teams * (fit$host_per_team + fit$membership_bytes_per_team),
        spec$ram - spec$hardware$rss - 512 * 2^20 - 192 * 2^20)
    expect_lte(fit$device_workspace + fit$vram_reserve, spec$vram)
    spec$ram <- 1.5 * gib
    expect_error(plan(spec), "spatial CAGRA")
})

test_that("initial spatial routing honors the requested profile", {
    skip_if_not(file_cagra_compact_supported_cpp())
    gib <- 2^30
    spec <- list(rows = 50000000L, columns = 96L, k = 30L, batch = 4096L,
        workers = 8L, devices = 0:7, ram = floor(12.8 * gib),
        vram = 1345 * 2^20, profile = c(2L, 192L, 16L, 64L, 96L),
        hardware = list(rss = 1300 * 2^20, free = 90 * gib, used = 565 * 2^20))
    old <- options(faissR.cuvs_cagra_compact_profile = NULL)
    on.exit(options(old), add = TRUE)
    automatic <- cagra_spatial_io("multi_plan", spec = spec)
    options(faissR.cuvs_cagra_compact_profile = spec$profile)
    explicit <- cagra_spatial_io("multi_plan", spec = spec)
    expect_identical(automatic, explicit)
    expect_equal(automatic$capacity, 6250000L)
    expect_equal(automatic$groups, 12L)
})
