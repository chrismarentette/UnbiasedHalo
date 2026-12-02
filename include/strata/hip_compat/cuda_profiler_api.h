#pragma once
#include <hip/hip_runtime_api.h>
#include "win_legacy_macros.h"   // far/near/OUT/IN that <windows.h> leaves behind
#define cudaProfilerStart hipProfilerStart
#define cudaProfilerStop hipProfilerStop
