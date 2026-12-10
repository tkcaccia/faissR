# Suggest settings from dimensions alone. Selection is independent of data
# access and GPU availability. Measured recall still depends on the vectors.
knn_shape_parameters <- function(size, k, method, recall, backend = "cuda",
        compact = TRUE, metric = "euclidean") {
    if (!is.numeric(size) || !length(size) %in% 1:2 ||
        any(!is.finite(size) | size < 1 | size > .Machine$integer.max |
            size != trunc(size)) ||
        !is.numeric(k) || length(k) != 1L || !is.finite(k) ||
        k < 1 || k >= size[[1L]] || k != trunc(k)) {
        stop("Supply the row count, optional column count, and a valid k.",
            call. = FALSE)
    }
    n <- as.integer(size[[1L]])
    p <- if (length(size) == 2L) as.integer(size[[2L]]) else NA_integer_
    k <- as.integer(k)
    method <- public_nn_method_label(tolower(method))
    backend <- match.arg(backend, c("cuda", "metal", "cpu"))
    target <- normalize_hnsw_target_recall(recall)
    if (backend == "cuda") {
        if (identical(method, "cagra") && isTRUE(compact)) {
            profile <- compact_cagra_shape_parameters(n, p, k, target)
            names(profile) <- c("width", "queue", "iterations", "candidates",
                "shortlist")[seq_along(profile)]
            return(profile)
        }
        return(select_gpu_tuning_params(n, p, k, method, metric, target))
    }
    if (backend == "metal" && identical(method, "cagra"))
        return(metal_cagra_shape_parameters(n, p, k, target))
    if (backend == "cpu" && identical(method, "hnsw"))
        return(faiss_hnsw_params(k, n, p, metric, target))
    if (backend == "cpu" && identical(method, "ivf"))
        return(faiss_ivf_params(n, k, metric, p, target_recall = target))
    NULL
}

compact_cagra_shape_parameters <- function(n, p, k, target) {
    tier <- match(target, c(.90, .95, .99))
    # The row-only estimate uses the middle dimensional range. The actual
    # compact route always supplies the observed column count.
    if (is.na(p)) p <- 96L
    # Keep conservative defaults for shapes outside the compact calibration.
    if (p < 64L || p > 128L || k > 64L) {
        if (target == .99) {
            if (n > 20000000L || p > 128L || k > 64L)
                return(c(4L, 512L, 20L))
            if (n > 1000000L) return(c(3L, 256L, 16L))
        } else if (n > 20000000L || p > 128L || k > 64L) {
            return(if (target == .95) c(3L, 384L, 16L) else c(2L, 256L, 12L))
        }
        width <- c(1L, 2L, 2L)[[tier]]
        queue <- c(128L, 160L, 192L)[[tier]]
        rounds <- c(10L, 12L, 14L)[[tier]]
        if (target == .99 && n <= 250000L && p <= 32L) rounds <- 10L
        candidates <- ceiling(k * c(1.5, 1.6, 2)[[tier]] + 4)
    } else {
        # Deep1B/96D k=30 anchors. The 1M and 50M settings have full-graph
        # audits; 20M and 100M are backed by full-reference query screens.
        if (n <= 1000000L) {
            anchor <- c(1L, 128L, 7L, 42L)
        } else if (n <= 32000000L) {
            anchor <- c(2L, 192L, 14L, 64L)
        } else if (n <= 71000000L) {
            anchor <- c(2L, 192L, 16L, 64L)
        } else {
            # Modest, bounded extrapolation above the largest measured shape.
            growth <- min(3, max(0, log2(n / 1e8)))
            anchor <- c(2 + as.integer(growth >= 2),
                192 + 32 * floor(growth), 14 + floor(growth),
                64 + 4 * floor(growth))
        }
        width <- max(1L, anchor[[1L]] - as.integer(target == .90))
        queue <- floor(anchor[[2L]] * c(.67, .84, 1)[[tier]] / 32) * 32
        rounds <- max(c(5L, 6L, 7L)[[tier]],
            anchor[[3L]] - c(4L, 2L, 0L)[[tier]])
        extra <- anchor[[4L]] - 30L
        candidates <- k + round(extra * c(.82, .94, 1)[[tier]])
    }
    candidates <- max(k + 1L, min(max(128L, 2L * k + 1L), candidates))
    shortlist <- candidates + k + 2L
    queue <- max(128L, queue, 32L * ceiling(shortlist / 32))
    as.integer(c(width, queue, rounds, candidates, shortlist))
}

metal_cagra_balanced_shape <- function(n, p, k, target) {
    n >= 5000000L && !is.na(p) && p <= 128L && k < 48L && target == .99
}

metal_cagra_shape_parameters <- function(n, p, k, target) {
    tier <- match(target, c(.90, .95, .99))
    build <- list(c(4L, 8L, 6L), c(4L, 12L, 10L), c(8L, 16L, 20L))[[tier]]
    balanced <- metal_cagra_balanced_shape(n, p, k, target)
    queue <- c(128L, 256L, if (balanced) 384L else 512L)[[tier]]
    steps <- if (target == .90) 36L else if (balanced) 60L else 48L
    if (balanced && n > 20000000L) {
        # The 20-round, 384/60 profile missed the 0.99 target at 100M rows.
        # Grow effort above the 20M anchor within the native kernel limits.
        growth <- min(1, log(n / 2e7) / log(5))
        build[[3L]] <- 20L + as.integer(round(4 * growth))
        queue <- 384L + 32L * as.integer(round(4 * growth))
        steps <- 60L + as.integer(round(24 * growth))
    }
    if (!is.na(p) && p >= 64L && p <= 128L && k <= 32L) {
        if (n <= 100000L) {
            queue <- 32L
            steps <- 3L
            build[[3L]] <- c(4L, 6L, 12L)[[tier]]
        } else if (target == .99 && n <= 1000000L) {
            queue <- 192L
            steps <- 32L
            build[[3L]] <- 12L
        }
    }
    list(build = build, search = c(max(k + 1L, queue), steps))
}
