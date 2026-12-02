#pragma once
// Fake hipBLAS header for the hip_hipblas_legacy_branch test. hipBLAS 0.x contributes nothing to the cuBLAS
// shim (that branch maps onto rocBLAS directly), so this file only carries the version - exactly what the
// shim includes it for when hipblasVersionMajor == 0.
#include "hipblas-version.h"
