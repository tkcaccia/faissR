# faissR 0.1.3 release preparation

This update to faissR 0.1 adds native interfaces used by fastEmbedR
0.2.0. Submit faissR first. Confirm that a clean installation from
CRAN provides those interfaces before submitting fastEmbedR.

## Build and system requirements

The package uses C++20, GNU make, OpenMP and complete LP64 BLAS and
LAPACK libraries. On Unix it also requires a Fortran compiler. It can
link to a compatible installed FAISS or compile the bundled CPU source.
The installation does not replace FAISS, change numerical libraries or
install a GPU driver. GPU libraries are optional. A diagnostic build
without FAISS does not count as a functional CPU installation.

On macOS, the input validation kernel for tiled search must preserve
infinite and missing values. The compilation options select safe math
on macOS 15 and later. Builds that support older systems disable fast
math there using the API available on those systems.

## Checks for the release archive

1. Build one source archive in a clean checkout and record its SHA-256.
   Use that same archive for the release checks on Linux, macOS and
   Windows. Follow the [package testing guide](docs/package-testing.md).
2. Run the examples, tests and both vignettes with the requested CPU
   limits. Inspect the notes and record the compiler, numerical libraries
   and backend that actually ran. Check both system and bundled FAISS.
3. Exercise optional GPU capabilities separately on supported hardware.
   A clean CPU check alone cannot validate CUDA, cuVS or Metal.
4. Record the final archive hash, platform results and explanations of
   remaining notes before submission. GitHub Actions checks of individual
   commits are linked from the [workflow history](https://github.com/tkcaccia/faissR/actions).

The CPU examples request one search worker. Multi-threaded tests set
their own limits. The package restores the numerical library and OpenMP
settings that its tests change.
