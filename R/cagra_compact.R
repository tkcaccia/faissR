cagra_reference_device_budget <- function(limit, headroom, device_info) {
    stopifnot(is.numeric(headroom), length(headroom) == 1L,
        is.finite(headroom), headroom >= 0)
    free <- json_get_number(device_info, "free_memory")
    if (!isTRUE(json_get_bool(device_info, "available")) ||
        is.na(free) || free <= headroom) {
        stop("CUDA reference waves have insufficient available device memory")
    }
    list(device_free_at_planning_bytes = free,
        device_budget_bytes = floor(min(limit, free - headroom)))
}

compact_reference_graph_reserve <- function(n, k, block_rows, batch) {
    32 * k * min(n, block_rows) + 4 * k * batch
}

cagra_plan_compact_reference_waves <- function(source, k, profile, host_limit,
        threads, graph_block_rows, shard_rows_cap = source$nrow,
        device_headroom_bytes = 768 * 1024^2, device_info = cuda_device_info_json_cpp(),
        bounded_rerank = FALSE, retain_multiple_shards = FALSE) {
    reserve <- compact_reference_graph_reserve(source$nrow, k,
        graph_block_rows, profile$batch_rows) + 12 * k * profile$batch_rows
    capacity <- cagra_reference_device_budget(profile$memory_limit_bytes,
        device_headroom_bytes, device_info)
    layout <- file_cagra_compact_reference_plan_cpp(source$nrow, source$ncol, k,
        profile$batch_rows, shard_rows_cap, threads, host_limit - reserve,
        capacity$device_budget_bytes, capacity$device_free_at_planning_bytes,
        bounded_rerank, retain_multiple_shards)
    c(layout, capacity)
}

compact_cagra_auto_profile <- function(n, p, k, target) {
    target <- normalize_hnsw_target_recall(target)
    # Conservative starting point outside the calibrated shape range.
    if (n > 20000000 || p > 128L || k > 64L)
        return(c(4L, 512L, 20L))
    if (target == 0.99 && n > 1000000L)
        return(c(3L, 256L, 16L))
    search <- if (target == 0.90) c(1L, 128L, 10L, 1.5) else if (
        target == 0.95) c(2L, 160L, 12L, 1.6) else
        c(2L, 192L, if (n <= 250000L && p <= 32L) 10L else 14L, 2)
    max_candidates <- max(128L, 2L * k + 1L)
    candidates <- min(max_candidates, max(k + 1L,
        as.integer(search[[4L]] * k + 4L)))
    shortlist <- min(max(192L, max_candidates + k), candidates + k + 2L)
    queue <- max(search[[2L]], 32L * ceiling(shortlist / 32L))
    as.integer(c(search[[1L]], queue, search[[3L]], candidates, shortlist))
}

compact_cagra_raw_batch <- function(n, columns, k, profile,
        host_limit, device_limit) {
    max_candidates <- max(128L, 2L * k + 1L)
    candidates <- if (length(profile) == 5L) profile[[4L]] else max_candidates
    shortlist <- if (length(profile) == 5L) profile[[5L]] else
        max(192L, max_candidates + k)
    stride <- 16 * ceiling(columns / 16)
    # Bound the batch independently of reference-group, build and input-tile
    # reserves. The native layout still checks the complete working set.
    row_device <- 5 * stride + 8 * (candidates + shortlist) + 2
    row_host <- 4 * columns + 8 * candidates + 33 * shortlist + 60 * k + 2
    usable <- min(n, floor(device_limit / (20 * row_device)),
        floor(host_limit / (8 * row_host)), 4096L)
    sizes <- c(4096L, 2048L, 1024L, 512L, 256L, 128L)
    as.integer(max(1L, sizes[sizes <= usable]))
}

cagra_file_compact_raw_groups <- function(source, k, device_limit, target,
        n_threads, consume, host_limit) {
    stopifnot(is.function(consume))
    workers <- normalize_nn_threads(n_threads)
    overrides <- getOption("faissR.cuvs_cagra_compact_profile")
    settings <- overrides %||% compact_cagra_auto_profile(
        source$nrow, source$ncol, k, target)
    old <- options(faissR.cuvs_cagra_compact_profile = settings)
    on.exit(options(old))
    batch <- compact_cagra_raw_batch(source$nrow, source$ncol, k,
        settings, host_limit, device_limit)
    reserve <- compact_reference_graph_reserve(source$nrow, k, batch, batch)
    profile <- list(batch_rows = batch, memory_limit_bytes = device_limit)
    plan <- cagra_plan_compact_reference_waves(source, k, profile,
        host_limit, workers, batch, bounded_rerank = TRUE,
        retain_multiple_shards = TRUE)
    start <- proc.time()[["elapsed"]]
    scale <- file_cagra_compact_scale_cpp(source)
    scan <- proc.time()[["elapsed"]] - start
    counts <- plan$shard_rows
    firsts <- cumsum(c(1, counts[-length(counts)]))
    groups <- lapply(seq_along(counts), function(i) {
        compact_raw_group(source, k, batch, workers, host_limit - reserve,
            plan, scale, firsts[[i]], counts[[i]], i, consume)
    })
    total <- function(name) sum(vapply(groups, "[[", numeric(1L), name))
    params <- groups[[1L]][c("candidate_order", "search_width", "search_queue",
        "search_candidates", "rerank_shortlist", "nn_descent_iterations")]
    params$builder <- "nn_descent"
    params$target_recall <- target
    params$query_batch_rows <- batch
    params$profile_source <- if (is.null(overrides)) "shape_and_recall" else "explicit"
    list(backend_used = "cuda_cuvs_cagra_compact_reference_wave",
        device_ids = 0L, params = params, groups = groups,
        shard_rows = counts, workers = workers,
        build_and_upload_seconds = scan +
            total("build_seconds") + total("pack_seconds"),
        query_seconds = total("search_seconds") + total("rerank_seconds"),
        merge_write_seconds = total("merge_write_seconds"),
        device_bytes_estimate = max(vapply(groups, "[[",
            numeric(1L), "planned_peak_device_bytes")),
        host_memory_limit_bytes = host_limit)
}

compact_raw_group <- function(source, k, batch, workers, host_limit, plan,
        scale, first_reference, count, group, consume) {
    next_row <- 1
    merge <- 0
    write <- function(first, ids, distances) {
        stopifnot(first == next_row, nrow(ids) > 0L)
        start <- proc.time()[["elapsed"]]
        if (first_reference > 1L) ids <- ids - as.integer(first_reference - 1)
        consume(first, first_reference, count, group,
            list(indices = ids, distances = distances))
        merge <<- merge + proc.time()[["elapsed"]] - start
        next_row <<- next_row + nrow(ids)
    }
    fit <- file_cagra_compact_self_cpp(source, k, batch,
        min(count, plan$group_layout$build_shard_rows_cap), workers,
        host_limit, plan$device_budget_bytes, 1L, write,
        reference_first = first_reference, reference_rows = count,
        scale = scale, bounded_rerank = TRUE,
        group_layout_budget = plan$group_layout$budget_bytes)
    stopifnot(next_row == as.double(source$nrow) + 1,
        identical(fit$backend_used, "cuda_cuvs_cagra_compact_reference_wave"),
        identical(fit$candidate_order, "in_place_radix"))
    fit$rerank_seconds <- max(0, fit$rerank_and_consume_seconds - merge)
    fit$merge_write_seconds <- merge
    fit
}
