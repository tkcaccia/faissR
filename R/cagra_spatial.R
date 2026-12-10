cagra_spatial_io <- function(action, ...) {
    file_cagra_spatial_io_cpp(list(action = action, ...))
}

cagra_spatial_pack <- function(source, scratch, capacity, workers,
        minimum, maximum, margin, seed, host_limit, store_vectors) {
    groups <- max(maximum + 1, ceiling(1.5 * source$nrow / capacity))
    if (groups > 128L) {
        stop(
            "Spatial CAGRA needs more partitions than the merge fan-in allows.")
    }
    bytes_per_row <- 4 * (source$ncol * (1 + maximum) + 2 * maximum)
    batch <- as.integer(min(32768, floor(host_limit / (16 * bytes_per_row))))
    if (batch < 1L) stop("Spatial CAGRA routing exceeds the host memory cap.")
    attempts <- integer()
    repeat {
        groups <- as.integer(groups)
        attempts <- c(attempts, groups)
        samples <- as.integer(min(source$nrow, 65536, max(8192, groups * 128)))
        points <- cagra_spatial_io("sample", source = source, samples = samples)
        centers <- fast_kmeans(points, centers = groups, backend = "cpu",
            max_iter = 20L, n_init = 1L, n_threads = workers, seed = seed,
            tuning = "fixed")$centers
        prefix <- file.path(scratch, "partition")
        packed <- cagra_spatial_io("pack", source = source, centers = centers,
            prefix = prefix, batch = batch, workers = workers,
            capacity = capacity, minimum = minimum, maximum = maximum,
            margin = margin, store_vectors = store_vectors)
        if (!isTRUE(packed$capacity_exceeded) || groups == 128L) {
            packed$routing_attempts <- attempts
            return(packed)
        }
        paths <- paste0(prefix, "-", seq_len(2L * groups) - 1L)
        if (unlink(c(paste0(paths, ".u32"), paste0(paths, ".f32"))) != 0L)
            stop("Could not release partial CAGRA routing files.")
        groups <- min(128L, ceiling(1.5 * groups))
    }
}

cagra_spatial_search <- function(packed, group, settings, path, source) {
    extra <- group + length(packed$counts) %/% 2L
    rows <- packed$counts[[group]]
    query_rows <- packed$counts[[extra]]
    total_rows <- as.double(rows) + query_rows
    if (total_rows > .Machine$integer.max ||
            8 * query_rows > 0.15 * settings$host_limit) {
        stop("Spatial CAGRA query mapping exceeds its size or memory reserve.")
    }
    members <- cagra_spatial_read_ids(packed$ids[[group]], rows, settings$rows)
    queries <- cagra_spatial_read_ids(packed$ids[[extra]], query_rows,
        settings$rows)
    view <- c(members, queries)
    prior <- options(faissR.cuvs_cagra_compact_row_view = view)
    on.exit(options(prior), add = TRUE)
    emit <- function(first, indices, distances) {
        primary <- first <= rows
        cagra_spatial_io("emit", path = path[[if (primary) 1L else 2L]],
            members = members, queries = if (primary) members else queries,
            first = if (primary) first else first - rows,
            indices = indices, distances = distances)
    }
    windows <- if (query_rows > 0L) rbind(c(1L, rows), c(rows + 1L, query_rows))
    fit <- file_cagra_compact_self_cpp(source, settings$k, settings$batch,
        min(rows, settings$layout$group_layout$build_shard_rows_cap),
        settings$workers, 0.85 * settings$host_limit,
        settings$layout$device_budget_bytes, 1L, emit,
        reference_rows = rows, scale = settings$scale, bounded_rerank = TRUE,
        group_layout_budget = settings$layout$group_layout$budget_bytes,
        query_windows = windows)
    unlink(packed$ids[c(group, extra)])
    fit
}

cagra_spatial_read_ids <- function(path, rows, maximum) {
    if (rows == 0L) return(integer())
    if (file.size(path) != 4 * as.double(rows)) {
        stop("Spatial CAGRA membership size differs from the partition.")
    }
    ids <- readBin(path, "integer", n = rows, size = 4L, endian = "little")
    if (length(ids) != rows || ids[[1L]] < 1L ||
        ids[[rows]] > maximum || is.unsorted(ids, strictly = TRUE)) {
        stop("Spatial CAGRA membership is invalid.")
    }
    ids
}

cagra_file_spatial_default <- function(source, k, output, target, workers,
        host_limit, device_limit) {
    if (source$nrow < 1000000L || source$ncol < 64L ||
            source$ncol > 128L || k > 64L) {
        return(list(reason = "spatial_shape_not_admitted"))
    }
    cagra_file_spatial(source, k, output, target, workers, host_limit,
        device_limit, minimum = 2L, allow_decline = TRUE)
}

cagra_file_spatial <- function(source, k, output, target, workers,
        host_limit, device_limit, minimum = 1L, maximum = 4L,
        margin = 0.30, seed = 42L, allow_decline = FALSE) {
    decline <- function(reason, message) {
        if (allow_decline) return(list(reason = reason))
        stop(message, call. = FALSE)
    }
    stopifnot(file_cagra_compact_supported_cpp(), !file.exists(output),
        k <= 1023, minimum >= 1, maximum >= minimum, maximum <= 4,
        dir.exists(dirname(output)))
    scratch <- tempfile("cagra-spatial-", dirname(output))
    if (!dir.create(scratch)) stop("Cannot create spatial CAGRA scratch.")
    on.exit(unlink(scratch, recursive = TRUE), add = TRUE)
    paths <- paste0(output, c(".indices.u32", ".distances.f32"))
    parts <- paste0(paths, ".part")
    if (any(file.exists(c(paths, parts))))
        stop("KNN graph output already exists.")
    on.exit(unlink(parts), add = TRUE)
    free <- cagra_spatial_io("space", path = scratch) - 2 * 1024^3
    minimum_disk <- as.double(source$nrow) * (8 + 16 * k)
    if (free < minimum_disk) return(decline("spatial_scratch_exceeds_ssd",
        "Insufficient SSD space for routed candidates and graph output."))
    settings <- cagra_spatial_plan(source, k, target, workers,
        host_limit, device_limit)
    if (is.null(settings)) return(decline("spatial_routing_exceeds_ram",
        "Insufficient host memory for routed CAGRA reserves."))
    if (1.5 * as.double(source$nrow) / settings$capacity > 128L)
        return(decline("spatial_partition_count_exceeds_limit",
            "Spatial CAGRA needs more partitions than the merge fan-in allows."
        ))
    old <- options(faissR.cuvs_cagra_compact_profile = settings$profile,
        faissR.cuvs_cagra_compact_reference_cache = TRUE)
    on.exit(options(old), add = TRUE)
    start <- proc.time()[["elapsed"]]
    packed <- cagra_spatial_pack(source, scratch, settings$capacity, workers,
        minimum, maximum, margin, seed, host_limit, FALSE)
    if (isTRUE(packed$capacity_exceeded))
        return(decline("spatial_partition_exceeds_capacity",
            "Spatial CAGRA partition exceeds its bounded row count."))
    memberships <- sum(as.double(packed$counts))
    budget <- memberships * (4 + 8 * k) + 8 * as.double(source$nrow) * k
    if (cagra_spatial_io("space", path = scratch) - 2 * 1024^3 < budget)
        return(decline("spatial_scratch_exceeds_ssd",
            "Insufficient SSD space for routed candidates and graph output."))
    routing <- proc.time()[["elapsed"]] - start
    primary <- seq_len(length(packed$counts) %/% 2L)
    groups <- primary[packed$counts[primary] > 0L]
    if (length(groups) != length(primary) ||
        any(packed$counts[groups] < settings$minimum_rows)) {
        return(decline("spatial_partition_too_small",
            "A spatial partition is too small for the selected CAGRA search."))
    }
    extras <- packed$counts[groups + length(primary)]
    if (any(8 * extras > 0.15 * settings$host_limit))
        return(decline("spatial_query_mapping_exceeds_ram",
            "Spatial CAGRA query mapping exceeds its host memory reserve."))
    start <- proc.time()[["elapsed"]]
    settings$scale <- file_cagra_compact_scale_cpp(source)
    scan <- proc.time()[["elapsed"]] - start
    results <- lapply(groups, function(group) file.path(scratch,
        paste0("candidates-", group, c("-primary.bin", "-other.bin"))))
    fits <- Map(function(group, path) {
        cagra_spatial_search(packed, group, settings, path, source)
    }, groups, results)
    results <- unlist(results, use.names = FALSE)
    results <- results[file.exists(results)]
    start <- proc.time()[["elapsed"]]
    cagra_spatial_io("merge", paths = results, indices = parts[[1L]],
        distances = parts[[2L]], rows = source$nrow, k = k)
    merged <- proc.time()[["elapsed"]] - start
    total <- function(name) sum(vapply(fits, "[[", numeric(1L), name))
    params <- fits[[1L]][c("candidate_order", "search_width", "search_queue",
        "search_candidates", "rerank_shortlist", "nn_descent_iterations")]
    params$builder <- "nn_descent"
    params$target_recall <- target
    params$query_batch_rows <- settings$batch
    result <- list(backend_used = "cuda_cuvs_cagra_compact_routed",
        paths = paths, params = params, device_ids = 0L, workers = workers,
        groups = fits, scan_seconds = scan,
        routing_attempts = packed$routing_attempts,
        partition_rows = packed$counts[groups],
        queried_rows = sum(as.double(packed$counts)),
        stored_all_vectors = FALSE, candidate_and_output_bytes = budget,
        routing_seconds = routing, merge_seconds = merged,
        build_seconds = total("build_seconds"),
        build_and_upload_seconds = routing + scan +
            total("build_seconds") + total("pack_seconds"),
        query_seconds = total("search_seconds") +
            total("rerank_and_consume_seconds"),
        merge_write_seconds = merged,
        device_bytes_estimate = max(vapply(fits, "[[", numeric(1L),
            "planned_peak_device_bytes")),
        memory = list(host_budget_bytes = host_limit,
            device_budget_bytes = device_limit,
            maximum_partition_rows = settings$capacity))
    published <- file.rename(parts, paths)
    if (!all(published)) {
        unlink(paths[published])
        stop("Cannot publish routed KNN graph.")
    }
    result
}

cagra_spatial_plan <- function(source, k, target, workers, host_limit,
        device_limit) {
    params <- getOption("faissR.cuvs_cagra_compact_profile") %||%
        compact_cagra_auto_profile(source$nrow, source$ncol, k, target)
    batch <- compact_cagra_raw_batch(source$nrow, source$ncol, k,
        params, host_limit, device_limit)
    reserve <- compact_reference_graph_reserve(source$nrow, k, batch, batch) +
        8 * as.double(source$nrow) + 64 * 1024^2
    layout <- cagra_plan_compact_reference_waves(source, k,
        list(batch_rows = batch, memory_limit_bytes = device_limit),
        host_limit - reserve, workers, batch,
        bounded_rerank = TRUE, retain_multiple_shards = TRUE,
        allow_decline = TRUE)
    if (is.null(layout)) return(NULL)
    list(rows = source$nrow, columns = source$ncol, k = k, batch = batch,
        capacity = as.integer(max(layout$shard_rows)),
        workers = workers, host_limit = host_limit - reserve, layout = layout,
        minimum_rows = 2L * if (length(params) == 5L) params[[4L]] else
            max(128L, 2L * k + 1L),
        profile = params)
}
