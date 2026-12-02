// tests/hip/windows_legacy_macros_fixture.cpp - the Windows HIP build's macro collision, reproduced on any host.
//
// <minwindef.h> (pulled in by HIP's headers through <windows.h> on Windows) defines `far`, `near`, `OUT` and `IN`
// as EMPTY macros.  This fixture defines them the same way, includes the shim that is supposed to remove them, and
// then uses all four as ordinary identifiers - which is what src/poly/main.cpp ("const bool far = ...") and
// src/poly/conversations_test.cpp ("int64_t far = 0") do.  It compiles only if the shim undefined the macros.
//
// tools/test_hip_windows_legacy_macros.py compiles this file (expected: success) and the same file with the shim's
// include line stripped (expected: failure, naming `near`).  Both arms need nothing but a C++20 compiler: no ROCm,
// no AMD GPU, no Windows.
//
// The four definitions mirror <minwindef.h>; nothing else from the Windows headers is needed for the collision.
#define far
#define near
#define IN
#define OUT

#include <cstdint>

#include "strata/hip_compat/win_legacy_macros.h"

// (the real sources hit this in a function body and a parameter list; both shapes are here)
int far_near_sum(const bool far, const bool near) {
    return (far ? 1 : 0) + (near ? 2 : 0);
}

int main() {
    int64_t far = 0;                       // src/poly/conversations_test.cpp:66
    const bool near = far < 40000;         // src/ik2/ik2_kernels.cu:1421
    far += far_near_sum(true, near);
    int IN = 1, OUT = 2;                   // the parameter-name shape
    return (far == 3 && IN + OUT == 3) ? 0 : 1;
}
