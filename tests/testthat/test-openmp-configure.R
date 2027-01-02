openmp_configure_probe <- function(accept = c("compiler", "r", "none")) {
    accept <- match.arg(accept)
    helper <- test_path("../../src/build-faiss.sh")
    if (!file.exists(helper)) skip("Source-only configure test.")
    skip_if_not(nzchar(Sys.which("sh")))
    root <- tempfile("openmp-probe-")
    dir.create(root)
    fake_r <- file.path(root, "R")
    writeLines(c("#!/bin/sh", "case \"$*\" in",
        "  'CMD SHLIB conftest.cpp')",
        paste0("    case ", accept, " in"),
        "      r) exit 0 ;;",
        "      compiler) grep -q -- ' -fopenmp' Makevars && exit 0 ;;",
        "    esac",
        "    echo 'fixture: OpenMP unavailable' >&2; exit 1 ;;",
        "  *) exit 0 ;;", "esac"), fake_r)
    Sys.chmod(fake_r, "0755")
    script <- file.path(root, "probe.sh")
    writeLines(c("#!/bin/sh", "set -eu",
        paste(".", shQuote(normalizePath(helper))),
        paste0("faiss_r_bin=", shQuote(fake_r)),
        "faiss_windows=0", "faissr_configure_openmp",
        'printf "selected=<%s>\\n" "$faiss_openmp_flags"',
        'printf "compile=<%s>\\n" "$extra_cxxflags"'), script)
    old <- setwd(root)
    on.exit(setwd(old), add = TRUE)
    suppressWarnings(system2("sh", shQuote(script), stdout = TRUE, stderr = TRUE))
}

test_that("OpenMP detection retains usable R flags", {
    output <- openmp_configure_probe("r")
    expect_null(attr(output, "status"))
    expect_match(paste(output, collapse = "\n"), "selected=<>", fixed = TRUE)
})

test_that("OpenMP detection tests the compiler when R flags are absent", {
    output <- openmp_configure_probe("compiler")
    expect_null(attr(output, "status"))
    expect_match(paste(output, collapse = "\n"), "selected=<-fopenmp>", fixed = TRUE)
    expect_match(paste(output, collapse = "\n"), "compile=< -fopenmp>", fixed = TRUE)
})

test_that("OpenMP failure includes its diagnostics in installation output", {
    output <- openmp_configure_probe("none")
    expect_identical(attr(output, "status"), 1L)
    expect_match(paste(output, collapse = "\n"), "fixture: OpenMP unavailable", fixed = TRUE)
})

test_that("a macOS OpenMP runtime must load dynamically scheduled loops", {
    helper <- test_path("../../src/build-faiss.sh")
    if (!file.exists(helper)) skip("Source-only configure test.")
    skip_if_not(nzchar(Sys.which("sh")))
    helper <- normalizePath(helper)
    root <- tempfile("openmp-runtime-")
    dir.create(root)
    old <- setwd(root)
    on.exit(setwd(old), add = TRUE)
    for (dir in c("R/lib", "toolchain/include", "toolchain/lib")) {
        dir.create(dir, recursive = TRUE)
    }
    invisible(file.create("R/lib/libomp.dylib", "toolchain/lib/libomp.dylib",
        "toolchain/include/omp.h"))
    writeLines(c("#!/bin/sh", "set -eu", 'case "$*" in',
        '  "CMD SHLIB conftest.cpp") grep -q "schedule(dynamic" conftest.cpp ;;',
        '  *) grep -q "toolchain/lib/libomp.dylib" Makevars ;;',
        "esac"), "R-probe")
    Sys.chmod("R-probe", "0755")
    writeLines(c("#!/bin/sh", "set -eu", paste(".", shQuote(helper)),
        'R_HOME="$PWD/R"', 'faiss_r_bin="$PWD/R-probe"', "faiss_windows=0",
        'macos_recipe_prefix="$PWD/toolchain"', 'libomp_home=""',
        "faissr_macos_openmp",
        'echo "selected=$libomp_libs"', 'libomp_home="$PWD/absent"',
        'if faissr_macos_openmp; then exit 7; fi'), "probe.sh")
    out <- system2("sh", "probe.sh", stdout = TRUE, stderr = TRUE)
    expect_null(attr(out, "status"))
    expect_true(any(grepl("^selected=.*toolchain/lib/libomp.dylib", out)))
    expect_true(any(grepl("failed the compiler probe", out, fixed = TRUE)))
})
