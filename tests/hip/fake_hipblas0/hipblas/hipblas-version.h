#pragma once
// Fake hipBLAS-version header for the hip_hipblas_legacy_branch test: pins the version the cuBLAS shim
// branches on. hipBLAS 0.54 (the Ubuntu 22.04 era) is the oldest API this repo's shim supports; the names
// and the macro layout mirror the real hipblas-version.h. Never linked, never installed.
#define HIPBLAS_VERSION_MAJOR 0
#define HIPBLAS_VERSION_MINOR 54
#define HIPBLAS_VERSION_PATCH 0
#define hipblasVersionMajor HIPBLAS_VERSION_MAJOR
#define hipblasVersionMinor HIPBLAS_VERSION_MINOR
#define hipblasVersionPatch HIPBLAS_VERSION_PATCH
