`%||%` <- function(x, y) {
    if (is.null(x) || length(x) == 0L) y else x
}

faissr_quiet_warning <- function(expr) {
    withCallingHandlers(
        expr,
        warning = function(condition) invokeRestart("muffleWarning")
    )
}

nn_gpu_exact_provider <- function(
    metric,
    p,
    faiss_gpu = faiss_gpu_available()
) {
    metric <- normalize_nn_metric(metric)
    p <- normalize_nn_positive_integer(
        p,
        "p",
        "`p` must be a positive integer."
    )
    if (
        !isTRUE(faiss_gpu) ||
            identical(metric, "cosine") ||
            identical(metric, "correlation") ||
            (identical(metric, "euclidean") && p <= 3L)
    ) {
        return("cuda_native_exact")
    }
    "faiss_gpu_bfknn"
}

set_rng_seed <- function(seed) {
    seed_fun <- get("set.seed", envir = asNamespace("base"))
    seed_fun(seed)
    invisible(seed)
}

with_rng_seed <- function(seed, code) {
    had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    if (had_seed) {
        old_seed <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    }
    on.exit(
        {
            if (had_seed) {
                assign(".Random.seed", old_seed, envir = .GlobalEnv)
            } else if (
                exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
            ) {
                rm(".Random.seed", envir = .GlobalEnv)
            }
        },
        add = TRUE
    )
    set_rng_seed(seed)
    force(code)
}

set_env_var <- function(name, value) {
    do.call(Sys.setenv, stats::setNames(list(as.character(value)), name))
}

auto_k <- function(x, include_self = FALSE) {
    n <- if (length(x) == 1L && is.numeric(x)) {
        as.integer(x)
    } else {
        nrow(x)
    }
    if (length(n) != 1L || is.na(n) || !is.finite(n) || n < 2L) {
        stop("`x` must describe at least two observations.", call. = FALSE)
    }

    k <- if (n < 500L) {
        15L
    } else if (n < 10000L) {
        30L
    } else {
        50L
    }
    k <- max(1L, min(k, n - 1L))
    if (isTRUE(include_self)) k + 1L else k
}
