test_that("compact CAGRA uses measured shape anchors", {
    estimate <- function(n, recall = .99, k = 30L)
        unname(knn_shape_parameters(c(n, 96L), k, "CAGRA", recall))
    expect_identical(estimate(1000000L), c(1L, 128L, 7L, 42L, 74L))
    expect_identical(estimate(20000000L), c(2L, 192L, 14L, 64L, 96L))
    expect_identical(estimate(50000000L), c(2L, 192L, 16L, 64L, 96L))
    expect_identical(estimate(100000000L), c(2L, 192L, 14L, 64L, 96L))
    expect_identical(estimate(1000000000L), c(3L, 288L, 17L, 76L, 108L))
    expect_identical(compact_cagra_auto_profile(50000000L, 96L, 30L, .99),
        estimate(50000000L))
    expect_identical(unname(knn_shape_parameters(50000000L, 30L, "cagra", .99)),
        estimate(50000000L))
    for (n in c(1000000L, 20000000L, 100000000L, 1000000000L)) {
        cheap <- estimate(n, .90)
        middle <- estimate(n, .95)
        strict <- estimate(n, .99)
        expect_true(all(cheap <= middle & middle <= strict))
        expect_lt(cheap[[4L]], middle[[4L]])
        expect_lt(middle[[4L]], strict[[4L]])
    }
    high_k <- estimate(100000000L, k = 64L)
    expect_true(high_k[[4L]] > 64L && high_k[[5L]] <= high_k[[2L]])
    expect_identical(knn_shape_parameters(c(50000000L, 512L), 30L, "cagra", .99)
        |> unname(), c(4L, 512L, 20L))
    expect_error(knn_shape_parameters(c(500L, 0L), 30L, "cagra", .99), "row count")
})

test_that("Metal file CAGRA scopes automatic parameters to native calls", {
    build_options <- search_options <- NULL
    testthat::local_mocked_bindings(
        file_metal_cagra_build_cpp = function(...) {
            build_options <<- getOption("faissR.metal_cagra_nn_descent")
            list(pointer = NULL)
        },
        file_metal_cagra_search_cpp = function(...) {
            search_options <<- getOption("faissR.metal_cagra_search_profile")
            list()
        }, .package = "faissR")
    withr::local_options(list(faissR.metal_cagra_nn_descent = TRUE,
        faissR.metal_cagra_search_profile = NULL))
    shape <- list(nrow = 1000000L, ncol = 96L)
    index <- metal_cagra_file(shape, 30L, 1024L, 4 * 2^30, .99, FALSE)
    index$search_batch(1L, 30L)
    expect_identical(build_options, c(8L, 16L, 12L))
    expect_identical(search_options, c(192L, 32L))
    expect_identical(getOption("faissR.metal_cagra_nn_descent"), TRUE)
    expect_null(getOption("faissR.metal_cagra_search_profile"))
    shape$nrow <- 100000000L
    index <- metal_cagra_file(shape, 30L, 1024L, 160 * 2^30, .99, FALSE)
    index$search_batch(1L, 30L)
    expect_identical(build_options, c(8L, 16L, 24L))
    expect_identical(search_options, c(512L, 84L))
    expect_identical(getOption("faissR.metal_cagra_nn_descent"), TRUE)
    expect_null(getOption("faissR.metal_cagra_search_profile"))
    options(faissR.metal_cagra_search_profile = c(256L, 48L))
    explicit <- metal_cagra_file(shape, 30L, 1024L, 4 * 2^30, .99, FALSE)
    explicit$search_batch(1L, 30L)
    expect_identical(build_options, TRUE)
    expect_identical(search_options, c(256L, 48L))
})

test_that("Metal CAGRA adds bounded search effort for large strict-recall shapes", {
    estimate <- function(n, recall = .99, p = 96L, k = 30L)
        knn_shape_parameters(c(n, p), k, "cagra", recall, backend = "metal")
    expect_identical(estimate(20000000L),
        list(build = c(8L, 16L, 20L), search = c(384L, 60L)))
    expect_identical(estimate(50000000L),
        list(build = c(8L, 16L, 22L), search = c(448L, 74L)))
    expect_identical(estimate(100000000L),
        list(build = c(8L, 16L, 24L), search = c(512L, 84L)))
    expect_identical(estimate(1000000000L), estimate(100000000L))
    expect_identical(estimate(100000000L, .90), estimate(20000000L, .90))
    expect_identical(estimate(100000000L, .95), estimate(20000000L, .95))
    expect_identical(estimate(100000000L, p = 256L)$search, c(512L, 48L))
})
