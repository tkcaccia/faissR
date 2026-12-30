# Internal graph repair for embedding callers. Only the tail replacements are
# returned; the supplied graph remains the caller's original self-KNN result.
# File graphs store row-major, one-based uint32 IDs and float32 L2 distances.
# Rows with a verified duplicate-only neighborhood cannot serve as anchors.
faissr_duplicate_graph_repairs <- function(
        data, graph_ids, graph_distances, slots,
        memory_limit = 64 * 1024^2, k = 30L, workers = 1L,
        devices = NULL, device_limit = 0) {
    if (is.matrix(data) || is_float32_matrix_input(data)) {
        dims <- if (is_float32_matrix_input(data))
            float32_matrix_dims(data, "data") else dim(data)
        data <- list(format = "memory", data = data, nrow = dims[[1L]],
            ncol = dims[[2L]])
    }
    result <- duplicate_graph_repairs_cpp(list(source = data, ids = graph_ids,
        distances = graph_distances, slots = slots, k = k,
        max_bytes = memory_limit, workers = workers,
        devices = devices, device_limit = device_limit))
    checked_anchor_result(result)
}

checked_anchor_result <- function(result) {
    if (isTRUE(result[["insufficient_anchors"]])) stop(errorCondition(
        "Too few distinct anchors outside duplicate-only rows",
        class = "faissr_duplicate_repair_insufficient_anchors",
        search = result))
    result
}

# Private two-stage interface. Never use an alternate or transformed PCA
# matrix for the screen. The caller keeps the original graph and features.
faissr_prepare_cuda_anchors <- function(
        data, graph_ids, graph_distances, slots = 2L,
        memory_limit = 64 * 1024^2, k = 30L, workers = 1L) {
    if (!is_float32_matrix_input(data) || !is.integer(graph_ids) ||
        !is.matrix(graph_ids) || !is_float32_matrix_input(graph_distances) ||
        slots != 2L || k != 30L) return(NULL)
    dims <- float32_matrix_dims(data, "data")
    source <- list(format = "memory", data = data, nrow = dims[[1L]],
        ncol = dims[[2L]])
    result <- duplicate_graph_repairs_cpp(list(source = source,
        ids = graph_ids, distances = graph_distances, slots = slots, k = k,
        max_bytes = memory_limit, workers = workers, borrow = TRUE))
    if (length(result)) result else NULL
}

faissr_finish_cuda_anchors <- function(handle) {
    result <- duplicate_graph_repairs_cpp(list(finish = handle))
    checked_anchor_result(result)
}
