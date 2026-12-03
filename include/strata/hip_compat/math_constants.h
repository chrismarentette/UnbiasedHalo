#pragma once
// CUDA spelling used by the attention kernels; included only in HIP builds.
#include <hip/hip_math_constants.h>
#include "win_legacy_macros.h"   // far/near/OUT/IN that <windows.h> leaves behind
#define CUDART_INF_F HIP_INF_F
