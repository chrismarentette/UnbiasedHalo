#pragma once
// Fake rocBLAS of the hipBLAS 0.x era, for the hip_hipblas_legacy_branch test only: this is the API surface
// the cuBLAS shim's `hipblasVersionMajor == 0` branch maps onto, and the test's compile contract is only as
// honest as this file. Declarations, typedefs and enum values mirror the real headers of that era (and the
// values the shipped rocblas-types.h still carries: rocblas_int = int32_t with the 64-bit-index build off,
// operations 111/112, datatypes 150/151/152/168, statuses success 0 / invalid_handle 1 / not_implemented 2 /
// internal_error 6 / invalid_value 11, algo standard 0x0). Functions are declared, never called - the test
// compiles and links without any BLAS.
#include <cstddef>
#include <cstdint>

extern "C" {

typedef struct _rocblas_handle* rocblas_handle;
typedef int32_t rocblas_int;
typedef int64_t rocblas_stride;

typedef enum {
    rocblas_operation_none      = 111,
    rocblas_operation_transpose = 112
} rocblas_operation;

typedef enum {
    rocblas_datatype_f16_r = 150,
    rocblas_datatype_f32_r = 151,
    rocblas_datatype_f64_r = 152,
    rocblas_datatype_bf16_r = 168
} rocblas_datatype;

typedef enum {
    rocblas_gemm_algo_standard = 0x0
} rocblas_gemm_algo;

typedef enum {
    rocblas_status_success        = 0,
    rocblas_status_invalid_handle = 1,
    rocblas_status_not_implemented = 2,
    rocblas_status_internal_error = 6,
    rocblas_status_invalid_value  = 11
} rocblas_status;

rocblas_status rocblas_create_handle(rocblas_handle* handle);
rocblas_status rocblas_destroy_handle(rocblas_handle handle);
rocblas_status rocblas_get_stream(rocblas_handle handle, void** stream);
rocblas_status rocblas_set_stream(rocblas_handle handle, void* stream);
rocblas_status rocblas_set_workspace(rocblas_handle handle, void* addr, size_t size);

rocblas_status rocblas_sgemm(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB,
                             rocblas_int m, rocblas_int n, rocblas_int k, const float* alpha, const float* a,
                             rocblas_int lda, const float* b, rocblas_int ldb, const float* beta, float* c,
                             rocblas_int ldc);

rocblas_status rocblas_sgemv(rocblas_handle handle, rocblas_operation trans, rocblas_int m, rocblas_int n,
                             const float* alpha, const float* a, rocblas_int lda, const float* x, rocblas_int incx,
                             const float* beta, float* y, rocblas_int incy);

rocblas_status rocblas_sgemm_strided_batched(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB,
                                             rocblas_int m, rocblas_int n, rocblas_int k, const float* alpha,
                                             const float* a, rocblas_int lda, rocblas_stride strideA, const float* b,
                                             rocblas_int ldb, rocblas_stride strideB, const float* beta, float* c,
                                             rocblas_int ldc, rocblas_stride strideC, rocblas_int batch_count);

rocblas_status rocblas_gemm_ex(rocblas_handle handle, rocblas_operation transA, rocblas_operation transB,
                               rocblas_int m, rocblas_int n, rocblas_int k, const void* alpha, const void* a,
                               rocblas_datatype a_type, rocblas_int lda, const void* b, rocblas_datatype b_type,
                               rocblas_int ldb, const void* beta, const void* c, rocblas_datatype c_type,
                               rocblas_int ldc, void* d, rocblas_datatype d_type, rocblas_int ldd,
                               rocblas_datatype compute_type, rocblas_gemm_algo algo, int32_t solution_index,
                               uint32_t flags);

rocblas_status rocblas_gemm_strided_batched_ex(rocblas_handle handle, rocblas_operation transA,
                                               rocblas_operation transB, rocblas_int m, rocblas_int n, rocblas_int k,
                                               const void* alpha, const void* a, rocblas_datatype a_type,
                                               rocblas_int lda, rocblas_stride stride_a, const void* b,
                                               rocblas_datatype b_type, rocblas_int ldb, rocblas_stride stride_b,
                                               const void* beta, const void* c, rocblas_datatype c_type,
                                               rocblas_int ldc, rocblas_stride stride_c, void* d,
                                               rocblas_datatype d_type, rocblas_int ldd, rocblas_stride stride_d,
                                               rocblas_int batch_count, rocblas_datatype compute_type,
                                               rocblas_gemm_algo algo, int32_t solution_index, uint32_t flags);

}  // extern "C"
