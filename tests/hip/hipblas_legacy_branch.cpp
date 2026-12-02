// tests/hip/hipblas_legacy_branch.cpp
//
// The hipBLAS 0.x branch of the cuBLAS shim (include/strata/hip_compat/cublas_v2.h) is not compiled by any
// node in CI or the working fleet (every box carries hipBLAS 1.x), yet hipBLAS 0.54 machines remain a
// supported install - so a name that only the 1.x branch defines, or a mapping whose argument list drifted
// from cuBLAS's, reaches a user as a compile or link error and nothing here would have caught it (upstream
// AMD-AUDIT row 21: the drafter's cublasSgemv was exactly one; the enum names IK2 and prefill pass were
// drift too). This test is a host-only compile contract: tests/hip/fake_hipblas0 pins the rocBLAS of that
// era (values as the shipped rocblas-types.h still carries them), and every name Strata's CUDA-shaped
// sources use must exist on the legacy branch with exactly the cuBLAS argument list. No HIP, no device, no
// BLAS at runtime: the assertions are types, plus the inline SetMathMode's null-handle behaviour.
//
// #include <cublas_v2.h> resolves to the shim because the test target puts the fake headers and
// include/strata/hip_compat first on the include path - the same wiring strata_hip_runtime gives the engine.
#include <cublas_v2.h>

#include <cstdio>
#include <type_traits>

// 1. Every enum the sources pass must carry the era's rocBLAS value, not a renumbered invention.
static_assert(CUBLAS_OP_N == rocblas_operation_none && CUBLAS_OP_T == rocblas_operation_transpose, "operations");
static_assert(CUBLAS_STATUS_SUCCESS == rocblas_status_success &&
                  CUBLAS_STATUS_INTERNAL_ERROR == rocblas_status_internal_error,
              "statuses");
static_assert(CUDA_R_16F == rocblas_datatype_f16_r && CUDA_R_32F == rocblas_datatype_f32_r &&
                  CUDA_R_16BF == rocblas_datatype_bf16_r,
              "data types");
static_assert(CUBLAS_COMPUTE_32F == rocblas_datatype_f32_r && CUBLAS_COMPUTE_32F_PEDANTIC == rocblas_datatype_f32_r &&
                  CUBLAS_COMPUTE_32F_FAST_TF32 == rocblas_datatype_f32_r &&
                  std::is_same<cublasComputeType_t, rocblas_datatype>::value,
              "compute types: the 0.x-era API accumulates FP32 only, and its GemmEx takes the datatype enum");
static_assert(CUBLAS_GEMM_DEFAULT == rocblas_gemm_algo_standard &&
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP == rocblas_gemm_algo_standard &&
                  CUBLAS_GEMM_ALGO2 == rocblas_gemm_algo_standard &&
                  std::is_same<cublasGemmAlgo_t, rocblas_gemm_algo>::value,
              "algorithms: one in this era");

// 2. Exact argument lists. Written as plain cuBLAS prototypes (the int types are the era's rocblas_int):
// a missing define fails to compile, a wrong order or a dropped argument fails here, and the engine's call
// sites (src/prefill/gemm.cu, src/qwen35/q36_engine.cu, src/ik2) are only compatible if these hold.
using SgemmFn = rocblas_status (*)(rocblas_handle, rocblas_operation, rocblas_operation, rocblas_int, rocblas_int,
                                   rocblas_int, const float*, const float*, rocblas_int, const float*, rocblas_int,
                                   const float*, float*, rocblas_int);
static_assert(std::is_same<decltype(&cublasSgemm), SgemmFn>::value, "cublasSgemm must be rocblas_sgemm's 14 arguments");

using SgemvFn = rocblas_status (*)(rocblas_handle, rocblas_operation, rocblas_int, rocblas_int, const float*,
                                   const float*, rocblas_int, const float*, rocblas_int, const float*, float*,
                                   rocblas_int);
static_assert(std::is_same<decltype(&cublasSgemv), SgemvFn>::value,
              "cublasSgemv (the drafter's fold b, src/ik2/ik2_draft.cu) must be the 12-argument rocblas_sgemv");

using SgemmStridedBatchedFn = rocblas_status (*)(rocblas_handle, rocblas_operation, rocblas_operation, rocblas_int,
                                                 rocblas_int, rocblas_int, const float*, const float*, rocblas_int,
                                                 rocblas_stride, const float*, rocblas_int, rocblas_stride,
                                                 const float*, float*, rocblas_int, rocblas_stride, rocblas_int);
static_assert(std::is_same<decltype(&cublasSgemmStridedBatched), SgemmStridedBatchedFn>::value,
              "cublasSgemmStridedBatched must carry the strided batch's three strides and count");

// 3. The inline GemmEx wrappers: cuBLAS's call shape, and the engine only ever asks for the FP32 compute
// the era has, so the wrapper must accept the mapped compute/algo names verbatim.
static_assert(
    std::is_same<decltype(&cublasGemmEx),
                 rocblas_status (*)(rocblas_handle, rocblas_operation, rocblas_operation, int, int, int,
                                    const void*, const void*, rocblas_datatype, int, const void*, rocblas_datatype,
                                    int, const void*, void*, rocblas_datatype, int, rocblas_datatype,
                                    rocblas_gemm_algo)>::value,
    "cublasGemmEx wrapper: the cuBLAS argument list minus the split C/D (the wrapper writes C into D)");
static_assert(std::is_same<decltype(&cublasGemmStridedBatchedEx),
                           rocblas_status (*)(rocblas_handle, rocblas_operation, rocblas_operation, int, int, int,
                                              const void*, const void*, rocblas_datatype, int, long long,
                                              const void*, rocblas_datatype, int, long long, const void*, void*,
                                              rocblas_datatype, int, long long, int, rocblas_datatype,
                                              rocblas_gemm_algo)>::value,
              "cublasGemmStridedBatchedEx wrapper: the cuBLAS argument list, long long strides");

int main() {
    // The inline math-mode gate's contract (it never reaches the library): a null handle is rejected before
    // anything else, and the NVIDIA-era TENSOR_OP_MATH name resolves to this era's only mode.
    if (cublasSetMathMode(nullptr, CUBLAS_DEFAULT_MATH) != rocblas_status_invalid_handle) {
        std::fprintf(stderr, "SetMathMode accepted a null handle\n");
        return 1;
    }
    if (cublasSetMathMode(nullptr, CUBLAS_TENSOR_OP_MATH) != rocblas_status_invalid_handle) {
        std::fprintf(stderr, "TENSOR_OP_MATH did not resolve to the era's single mode\n");
        return 1;
    }
    std::printf("hipblas_legacy_branch: the cuBLAS shim's 0.x branch carries every name Strata uses\n");
    return 0;
}
