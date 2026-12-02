#pragma once
// win_legacy_macros.h - the empty legacy macros <windows.h> leaves behind, removed from every translation unit
// that reaches HIP on Windows.  Mined from PolyStrata `v0.2.20-poly.9` (7f19930d, "hip/win32: undefine legacy
// far/near/OUT/IN macros after windows.h"), which hit the collision in its own kernels.cu.
//
// HIP's headers include <windows.h> / <minwindef.h> on Windows, and those define `far`, `near`, `OUT` and `IN` as
// EMPTY macros.  They are not keywords and nothing in this project includes a Windows header that needs them, but
// they rewrite identifiers: `const bool far = ...` (src/poly/main.cpp) and `int64_t far = 0`
// (src/poly/conversations_test.cpp) compile to `const bool = ...` and the Windows HIP build dies in the parser
// several hundred lines away from the cause.
//
// Unlike upstream, the undefinitions are NOT wrapped in `#if defined(_WIN32)`.  Each sits behind its own `#ifdef`,
// so on Linux - where nothing defines these names - the header does nothing at all, and the same file can be
// *tested* on this host: tests/hip/windows_legacy_macros_fixture.cpp defines the four macros exactly as
// <minwindef.h> does, includes this header, and then uses all four names as identifiers.  Without this include that
// fixture does not compile, which is the negative control (tools/test_hip_windows_legacy_macros.py).  A test-only
// `#ifdef _WIN32` escape hatch in a shipped header was the alternative; it is worse.
//
// Included by every header in this directory that reaches a HIP or hipBLAS system header, right after it.

#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#ifdef IN
#undef IN
#endif
#ifdef OUT
#undef OUT
#endif
