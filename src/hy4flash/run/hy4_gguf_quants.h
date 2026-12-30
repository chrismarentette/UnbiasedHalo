// hy4_gguf_quants.h - Native GGUF v3 quant codecs for Hy4-Flash:
//   F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), BF16 (30),
//   Q4_0_ROCMFP4_FAST (101), Q8_0_ROCMFPX (103).
//
// Pure host+device header (compiles cleanly with g++, clang++, hipcc, nvcc).
//
// ROCmFP4 / ROCmFPX block layouts, Codebook10 table, and UE4M3 scale decoding
// are ported directly from ROCmFPX (MIT License):
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HY4_GGUF_HD __host__ __device__ __forceinline__
#else
#define HY4_GGUF_HD inline
#endif

namespace hy4 {

// ---- GGML quant type IDs (verified against ROCmFPX ggml/include/ggml.h) ----
constexpr uint32_t GGML_TYPE_F32_ID = 0;
constexpr uint32_t GGML_TYPE_F16_ID = 1;
constexpr uint32_t GGML_TYPE_Q4_0_ID = 2;
constexpr uint32_t GGML_TYPE_Q8_0_ID = 8;
constexpr uint32_t GGML_TYPE_BF16_ID = 30;
constexpr uint32_t GGML_TYPE_Q4_0_ROCMFP4_FAST_ID = 101;
constexpr uint32_t GGML_TYPE_Q8_0_ROCMFPX_ID = 103;

// ---- Block sizes (elements per block) ----
constexpr int QK_HY4_Q4_0 = 32;
constexpr int QK_HY4_Q8_0 = 32;
constexpr int QK_HY4_ROCMFP4 = 32;
constexpr int QK_HY4_ROCMFP8 = 32;

// ---- Exact packed block structs (zero padding, matches ggml-common.h / rocmfp4.h / rocmfpx.h) ----
struct block_q4_0_hy4 {
    uint16_t d;              // IEEE-754 fp16 delta
    uint8_t qs[QK_HY4_Q4_0 / 2];  // split-half packed nibbles (offset by 8)
};
static_assert(sizeof(block_q4_0_hy4) == 18, "block_q4_0_hy4 must be 18 bytes");

struct block_q8_0_hy4 {
    uint16_t d;              // IEEE-754 fp16 delta
    int8_t qs[QK_HY4_Q8_0];  // signed int8 quants
};
static_assert(sizeof(block_q8_0_hy4) == 34, "block_q8_0_hy4 must be 34 bytes");

// GGML_TYPE_Q4_0_ROCMFP4_FAST (101): 32 split-half Codebook10 nibbles + 1 UE4M3 scale byte.
struct block_rocmfp4_fast_hy4 {
    uint8_t qs[QK_HY4_ROCMFP4 / 2];
    uint8_t e;
};
static_assert(sizeof(block_rocmfp4_fast_hy4) == 17, "block_rocmfp4_fast_hy4 must be 17 bytes");

// GGML_TYPE_Q8_0_ROCMFPX (103): 32 signed int8 quants + 1 UE4M3 scale byte.
struct block_rocmfp8_hy4 {
    int8_t qs[QK_HY4_ROCMFP8];
    uint8_t e;
};
static_assert(sizeof(block_rocmfp8_hy4) == 33, "block_rocmfp8_hy4 must be 33 bytes");

// ---- Engine-side Fmt mapping (200+ range avoids collisions with .strata Fmt 0..8, 100, 101) ----
constexpr int HY4_FMT_F32 = 101;            // matches skgemm.hip.h FMT_F32
constexpr int HY4_FMT_F16 = 201;
constexpr int HY4_FMT_Q4_0 = 202;
constexpr int HY4_FMT_Q8_0 = 208;
constexpr int HY4_FMT_BF16 = 230;
constexpr int HY4_FMT_ROCMFP4_FAST = 241;   // GGML type 101
constexpr int HY4_FMT_Q8_0_ROCMFPX = 243;   // GGML type 103

HY4_GGUF_HD bool is_gguf_hy4_fmt(int fmt) {
    return fmt == HY4_FMT_F16 || fmt == HY4_FMT_Q4_0 || fmt == HY4_FMT_Q8_0 ||
           fmt == HY4_FMT_BF16 || fmt == HY4_FMT_ROCMFP4_FAST || fmt == HY4_FMT_Q8_0_ROCMFPX;
}

HY4_GGUF_HD int ggml_type_to_hy4_fmt(uint32_t ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_F32_ID: return HY4_FMT_F32;
        case GGML_TYPE_F16_ID: return HY4_FMT_F16;
        case GGML_TYPE_Q4_0_ID: return HY4_FMT_Q4_0;
        case GGML_TYPE_Q8_0_ID: return HY4_FMT_Q8_0;
        case GGML_TYPE_BF16_ID: return HY4_FMT_BF16;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST_ID: return HY4_FMT_ROCMFP4_FAST;
        case GGML_TYPE_Q8_0_ROCMFPX_ID: return HY4_FMT_Q8_0_ROCMFPX;
        default: return -1;
    }
}

HY4_GGUF_HD uint32_t hy4_fmt_to_ggml_type(int fmt) {
    switch (fmt) {
        case HY4_FMT_F32: return GGML_TYPE_F32_ID;
        case HY4_FMT_F16: return GGML_TYPE_F16_ID;
        case HY4_FMT_Q4_0: return GGML_TYPE_Q4_0_ID;
        case HY4_FMT_Q8_0: return GGML_TYPE_Q8_0_ID;
        case HY4_FMT_BF16: return GGML_TYPE_BF16_ID;
        case HY4_FMT_ROCMFP4_FAST: return GGML_TYPE_Q4_0_ROCMFP4_FAST_ID;
        case HY4_FMT_Q8_0_ROCMFPX: return GGML_TYPE_Q8_0_ROCMFPX_ID;
        default: return 0xFFFFFFFFu;
    }
}

inline const char* gguf_hy4_type_name(uint32_t ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_F32_ID: return "F32";
        case GGML_TYPE_F16_ID: return "F16";
        case GGML_TYPE_Q4_0_ID: return "Q4_0";
        case GGML_TYPE_Q8_0_ID: return "Q8_0";
        case GGML_TYPE_BF16_ID: return "BF16";
        case GGML_TYPE_Q4_0_ROCMFP4_FAST_ID: return "Q4_0_ROCMFP4_FAST";
        case GGML_TYPE_Q8_0_ROCMFPX_ID: return "Q8_0_ROCMFPX";
        default: return "UNKNOWN";
    }
}

HY4_GGUF_HD bool gguf_hy4_block_geometry(uint32_t ggml_type, int& elems, int& bytes) {
    switch (ggml_type) {
        case GGML_TYPE_F32_ID: elems = 1; bytes = 4; return true;
        case GGML_TYPE_F16_ID: elems = 1; bytes = 2; return true;
        case GGML_TYPE_BF16_ID: elems = 1; bytes = 2; return true;
        case GGML_TYPE_Q4_0_ID: elems = QK_HY4_Q4_0; bytes = (int)sizeof(block_q4_0_hy4); return true;
        case GGML_TYPE_Q8_0_ID: elems = QK_HY4_Q8_0; bytes = (int)sizeof(block_q8_0_hy4); return true;
        case GGML_TYPE_Q4_0_ROCMFP4_FAST_ID: elems = QK_HY4_ROCMFP4; bytes = (int)sizeof(block_rocmfp4_fast_hy4); return true;
        case GGML_TYPE_Q8_0_ROCMFPX_ID: elems = QK_HY4_ROCMFP8; bytes = (int)sizeof(block_rocmfp8_hy4); return true;
        default: return false;
    }
}

inline bool gguf_hy4_row_bytes(uint32_t ggml_type, uint64_t cols, uint64_t& out_bytes) {
    int elems = 0, bytes = 0;
    if (!gguf_hy4_block_geometry(ggml_type, elems, bytes)) return false;
    if (cols % (uint64_t)elems != 0) return false;
    const uint64_t nb = cols / (uint64_t)elems;
    if (nb > std::numeric_limits<uint64_t>::max() / (uint64_t)bytes) return false;
    out_bytes = nb * (uint64_t)bytes;
    return true;
}

inline bool gguf_hy4_tensor_bytes(uint32_t ggml_type, const uint64_t* dims, size_t ndims, uint64_t& out_bytes) {
    if (ndims == 0 || !dims) return false;
    uint64_t rb = 0;
    if (!gguf_hy4_row_bytes(ggml_type, dims[0], rb)) return false;
    uint64_t total = rb;
    for (size_t i = 1; i < ndims; ++i) {
        if (dims[i] == 0) return false;
        if (total > std::numeric_limits<uint64_t>::max() / dims[i]) return false;
        total *= dims[i];
    }
    out_bytes = total;
    return true;
}

// ---- Exact scalar decoders (host + device) ----
HY4_GGUF_HD float hy4_u32_as_f32(uint32_t bits) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

HY4_GGUF_HD uint16_t hy4_ld_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

HY4_GGUF_HD uint32_t hy4_ld_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// IEEE-754 binary16 -> binary32 (exact for normals, subnormals, zero, inf, NaN)
HY4_GGUF_HD float fp16_to_f32_hy4(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#elif defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 113;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    return hy4_u32_as_f32(bits);
#endif
}

// IEEE-754 bfloat16 -> binary32
HY4_GGUF_HD float bf16_to_f32_hy4(uint16_t b) {
    return hy4_u32_as_f32((uint32_t)b << 16);
}

// ROCmFP4 / ROCmFPX unsigned E4M3 scale validity: 0x00..0x7E are finite, 0x7F (NaN) and >= 0x80 are invalid.
HY4_GGUF_HD bool rocmfpx_scale_is_valid_hy4(uint8_t e) {
    return e <= 0x7Eu;
}

// Exact bit-for-bit match to ROCmFPX rocmfp4_ue4m3_to_fp32_half() and rocmfpx_ue4m3_to_fp32():
//   exp == 0 -> man * 2^-10
//   exp >  0 -> (8 + man) * 2^(exp - 11) == IEEE-754 ((exp + 119) << 23) | (man << 20)
//   e > 0x7E -> 0.0f
HY4_GGUF_HD float ue4m3_to_f32_rocmfpx(uint8_t e) {
    const uint32_t exp = (uint32_t)((e >> 3) & 0x0Fu);
    const uint32_t man = (uint32_t)(e & 0x07u);
#ifdef STRATA_NEGCTL_HY4_GGUF_BAD_SCALE
    const float sub = (float)man * (1.0f / 512.0f);
    const float nrm = hy4_u32_as_f32(((exp + 120u) << 23) | (man << 20));
#else
    const float sub = (float)man * (1.0f / 1024.0f);
    const float nrm = hy4_u32_as_f32(((exp + 119u) << 23) | (man << 20));
#endif
    return (e <= 0x7Eu) ? ((exp == 0u) ? sub : nrm) : 0.0f;
}

// Exact ROCmFP4 Codebook10: [0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10]
// Matches ROCmFPX ggml/src/ggml-common.h kvalues_rocmfp4 and ggml/rocmfp4/rocmfp4.c rocmfp4_decode().
HY4_GGUF_HD int8_t rocmfp4_decode_nibble_hy4(uint8_t q) {
    q &= 0x0Fu;
    const int mag3 = (int)(q & 0x07u);
    const int mag = mag3 <= 4 ? mag3 : (2 * mag3 - 4);
    return (int8_t)((q & 0x08u) ? -mag : mag);
}

// ---- Exact CPU / reference row validators ----
inline bool validate_rocmfp4_fast_bytes(const void* data, size_t nbytes) {
    if (!data || (nbytes % sizeof(block_rocmfp4_fast_hy4)) != 0) return false;
    const uint8_t* p = (const uint8_t*)data;
    const size_t nb = nbytes / sizeof(block_rocmfp4_fast_hy4);
    for (size_t i = 0; i < nb; ++i) {
        if (!rocmfpx_scale_is_valid_hy4(p[i * sizeof(block_rocmfp4_fast_hy4) + 16])) return false;
    }
    return true;
}

inline bool validate_rocmfp8_bytes(const void* data, size_t nbytes) {
    if (!data || (nbytes % sizeof(block_rocmfp8_hy4)) != 0) return false;
    const uint8_t* p = (const uint8_t*)data;
    const size_t nb = nbytes / sizeof(block_rocmfp8_hy4);
    for (size_t i = 0; i < nb; ++i) {
        if (!rocmfpx_scale_is_valid_hy4(p[i * sizeof(block_rocmfp8_hy4) + 32])) return false;
    }
    return true;
}

// ---- Exact CPU reference row dequantizers (strict alignment-free byte loads, bounds-checked) ----
inline bool dequant_q4_0_row(const void* src, float* dst, int64_t k, float tensor_scale = 1.0f) {
    if (!src || !dst || k < 0 || (k % QK_HY4_Q4_0) != 0) return false;
    const uint8_t* p = (const uint8_t*)src;
    const int64_t nb = k / QK_HY4_Q4_0;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_q4_0_hy4);
        const float d = fp16_to_f32_hy4(hy4_ld_u16_le(blk)) * tensor_scale;
        float* y = dst + ib * QK_HY4_Q4_0;
        for (int j = 0; j < QK_HY4_Q4_0 / 2; ++j) {
            const uint8_t byte = blk[2 + j];
            const int x0 = (int)(byte & 0x0Fu) - 8;
            const int x1 = (int)(byte >> 4) - 8;
            y[j] = (float)x0 * d;
            y[j + QK_HY4_Q4_0 / 2] = (float)x1 * d;
        }
    }
    return true;
}

inline bool dequant_q8_0_row(const void* src, float* dst, int64_t k, float tensor_scale = 1.0f) {
    if (!src || !dst || k < 0 || (k % QK_HY4_Q8_0) != 0) return false;
    const uint8_t* p = (const uint8_t*)src;
    const int64_t nb = k / QK_HY4_Q8_0;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_q8_0_hy4);
        const float d = fp16_to_f32_hy4(hy4_ld_u16_le(blk)) * tensor_scale;
        float* y = dst + ib * QK_HY4_Q8_0;
        for (int j = 0; j < QK_HY4_Q8_0; ++j) {
            y[j] = (float)(int8_t)blk[2 + j] * d;
        }
    }
    return true;
}

inline bool dequant_rocmfp4_fast_row(const void* src, float* dst, int64_t k, float tensor_scale = 1.0f) {
    if (!src || !dst || k < 0 || (k % QK_HY4_ROCMFP4) != 0) return false;
    const uint8_t* p = (const uint8_t*)src;
    const int64_t nb = k / QK_HY4_ROCMFP4;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_rocmfp4_fast_hy4);
        const float d = ue4m3_to_f32_rocmfpx(blk[16]) * tensor_scale;
        float* y = dst + ib * QK_HY4_ROCMFP4;
        for (int j = 0; j < QK_HY4_ROCMFP4 / 2; ++j) {
            const uint8_t byte = blk[j];
            y[j] = (float)rocmfp4_decode_nibble_hy4(byte & 0x0Fu) * d;
            y[j + QK_HY4_ROCMFP4 / 2] = (float)rocmfp4_decode_nibble_hy4(byte >> 4) * d;
        }
    }
    return true;
}

inline bool dequant_rocmfp8_row(const void* src, float* dst, int64_t k, float tensor_scale = 1.0f) {
    if (!src || !dst || k < 0 || (k % QK_HY4_ROCMFP8) != 0) return false;
    const uint8_t* p = (const uint8_t*)src;
    const int64_t nb = k / QK_HY4_ROCMFP8;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_rocmfp8_hy4);
        const float d = ue4m3_to_f32_rocmfpx(blk[32]) * tensor_scale;
        float* y = dst + ib * QK_HY4_ROCMFP8;
        for (int j = 0; j < QK_HY4_ROCMFP8; ++j) {
            y[j] = (float)(int8_t)blk[j] * d;
        }
    }
    return true;
}

inline bool dequant_row_gguf(uint32_t ggml_type, const void* src, float* dst, int64_t k, float tensor_scale = 1.0f) {
    if (!src || !dst || k < 0) return false;
    const uint8_t* p = (const uint8_t*)src;
    switch (ggml_type) {
        case GGML_TYPE_F32_ID:
            for (int64_t i = 0; i < k; ++i) {
                dst[i] = hy4_u32_as_f32(hy4_ld_u32_le(p + (size_t)i * 4)) * tensor_scale;
            }
            return true;
        case GGML_TYPE_F16_ID:
            for (int64_t i = 0; i < k; ++i) {
                dst[i] = fp16_to_f32_hy4(hy4_ld_u16_le(p + (size_t)i * 2)) * tensor_scale;
            }
            return true;
        case GGML_TYPE_BF16_ID:
            for (int64_t i = 0; i < k; ++i) {
                dst[i] = bf16_to_f32_hy4(hy4_ld_u16_le(p + (size_t)i * 2)) * tensor_scale;
            }
            return true;
        case GGML_TYPE_Q4_0_ID:
            return dequant_q4_0_row(src, dst, k, tensor_scale);
        case GGML_TYPE_Q8_0_ID:
            return dequant_q8_0_row(src, dst, k, tensor_scale);
        case GGML_TYPE_Q4_0_ROCMFP4_FAST_ID:
            return dequant_rocmfp4_fast_row(src, dst, k, tensor_scale);
        case GGML_TYPE_Q8_0_ROCMFPX_ID:
            return dequant_rocmfp8_row(src, dst, k, tensor_scale);
        default:
            return false;
    }
}

// ---- Exact CPU reference dot products (match ROCmFPX block-wise fp32 accumulation + companion .scale) ----
inline bool vec_dot_q4_0_f32(const void* w_row, const float* x, int64_t k, float& out, float tensor_scale = 1.0f) {
    if (!w_row || !x || k < 0 || (k % QK_HY4_Q4_0) != 0) return false;
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = k / QK_HY4_Q4_0;
    float sum = 0.0f;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_q4_0_hy4);
        const float d = fp16_to_f32_hy4(hy4_ld_u16_le(blk));
        const float* xb = x + ib * QK_HY4_Q4_0;
        float bsum = 0.0f;
        for (int j = 0; j < QK_HY4_Q4_0 / 2; ++j) {
            const uint8_t byte = blk[2 + j];
            bsum += (float)((int)(byte & 0x0Fu) - 8) * xb[j];
            bsum += (float)((int)(byte >> 4) - 8) * xb[j + QK_HY4_Q4_0 / 2];
        }
        sum += d * bsum;
    }
    out = sum * tensor_scale;
    return true;
}

inline bool vec_dot_q8_0_f32(const void* w_row, const float* x, int64_t k, float& out, float tensor_scale = 1.0f) {
    if (!w_row || !x || k < 0 || (k % QK_HY4_Q8_0) != 0) return false;
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = k / QK_HY4_Q8_0;
    float sum = 0.0f;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_q8_0_hy4);
        const float d = fp16_to_f32_hy4(hy4_ld_u16_le(blk));
        const float* xb = x + ib * QK_HY4_Q8_0;
        float bsum = 0.0f;
        for (int j = 0; j < QK_HY4_Q8_0; ++j) {
            bsum += (float)(int8_t)blk[2 + j] * xb[j];
        }
        sum += d * bsum;
    }
    out = sum * tensor_scale;
    return true;
}

inline bool vec_dot_rocmfp4_fast_f32(const void* w_row, const float* x, int64_t k, float& out, float tensor_scale = 1.0f) {
    if (!w_row || !x || k < 0 || (k % QK_HY4_ROCMFP4) != 0) return false;
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = k / QK_HY4_ROCMFP4;
    float sum = 0.0f;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_rocmfp4_fast_hy4);
        const float d = ue4m3_to_f32_rocmfpx(blk[16]);
        const float* xb = x + ib * QK_HY4_ROCMFP4;
        float bsum = 0.0f;
        for (int j = 0; j < QK_HY4_ROCMFP4 / 2; ++j) {
            const uint8_t byte = blk[j];
            bsum += (float)rocmfp4_decode_nibble_hy4(byte & 0x0Fu) * xb[j];
            bsum += (float)rocmfp4_decode_nibble_hy4(byte >> 4) * xb[j + QK_HY4_ROCMFP4 / 2];
        }
        sum += d * bsum;
    }
    out = sum * tensor_scale;
    return true;
}

inline bool vec_dot_rocmfp8_f32(const void* w_row, const float* x, int64_t k, float& out, float tensor_scale = 1.0f) {
    if (!w_row || !x || k < 0 || (k % QK_HY4_ROCMFP8) != 0) return false;
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = k / QK_HY4_ROCMFP8;
    float sum = 0.0f;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = p + (size_t)ib * sizeof(block_rocmfp8_hy4);
        const float d = ue4m3_to_f32_rocmfpx(blk[32]);
        const float* xb = x + ib * QK_HY4_ROCMFP8;
        float bsum = 0.0f;
        for (int j = 0; j < QK_HY4_ROCMFP8; ++j) {
            bsum += (float)(int8_t)blk[j] * xb[j];
        }
        sum += d * bsum;
    }
    out = sum * tensor_scale;
    return true;
}

inline bool vec_dot_gguf_f32(uint32_t ggml_type, const void* w_row, const float* x, int64_t k, float& out, float tensor_scale = 1.0f) {
    if (!w_row || !x || k < 0) return false;
    const uint8_t* p = (const uint8_t*)w_row;
    switch (ggml_type) {
        case GGML_TYPE_F32_ID: {
            float sum = 0.0f;
            for (int64_t i = 0; i < k; ++i) sum += hy4_u32_as_f32(hy4_ld_u32_le(p + (size_t)i * 4)) * x[i];
            out = sum * tensor_scale;
            return true;
        }
        case GGML_TYPE_F16_ID: {
            float sum = 0.0f;
            for (int64_t i = 0; i < k; ++i) sum += fp16_to_f32_hy4(hy4_ld_u16_le(p + (size_t)i * 2)) * x[i];
            out = sum * tensor_scale;
            return true;
        }
        case GGML_TYPE_BF16_ID: {
            float sum = 0.0f;
            for (int64_t i = 0; i < k; ++i) sum += bf16_to_f32_hy4(hy4_ld_u16_le(p + (size_t)i * 2)) * x[i];
            out = sum * tensor_scale;
            return true;
        }
        case GGML_TYPE_Q4_0_ID:
            return vec_dot_q4_0_f32(w_row, x, k, out, tensor_scale);
        case GGML_TYPE_Q8_0_ID:
            return vec_dot_q8_0_f32(w_row, x, k, out, tensor_scale);
        case GGML_TYPE_Q4_0_ROCMFP4_FAST_ID:
            return vec_dot_rocmfp4_fast_f32(w_row, x, k, out, tensor_scale);
        case GGML_TYPE_Q8_0_ROCMFPX_ID:
            return vec_dot_rocmfp8_f32(w_row, x, k, out, tensor_scale);
        default:
            return false;
    }
}

// ---- Pure-host 3D GGUF MoE expert reference (supports 101/103/Q4_0/Q8_0/F16/BF16/F32 + per-expert 512 scales) ----
// Matches Hy4-Flash LatentMoE math:
//   g = W_gate[e] @ z[t] * gate_scale[e]
//   u = W_up[e]   @ z[t] * up_scale[e]
//   h = min(silu(g), 10.0f) * clamp(u, -10.0f, 10.0f)
//   y = W_down[e] @ h    * dn_scale[e]
//   z_out[t] = sum_{s in 0..top_k-1} topk_w[t,s] * y
inline bool gguf_moe_eval_pair_ref(uint32_t g_type, const void* gate_base, const float* gate_scales,
                                   uint32_t u_type, const void* up_base, const float* up_scales,
                                   uint32_t d_type, const void* dn_base, const float* dn_scales,
                                   int dim, int expert_id, const float* z_t, float weight,
                                   float* z_out_accum, float swiglu_limit = 10.0f) {
    if (!gate_base || !up_base || !dn_base || !z_t || !z_out_accum || dim <= 0 || expert_id < 0) return false;
    uint64_t g_rb = 0, u_rb = 0, d_rb = 0;
    if (!gguf_hy4_row_bytes(g_type, (uint64_t)dim, g_rb) ||
        !gguf_hy4_row_bytes(u_type, (uint64_t)dim, u_rb) ||
        !gguf_hy4_row_bytes(d_type, (uint64_t)dim, d_rb)) return false;
    const uint64_t g_eb = g_rb * (uint64_t)dim;
    const uint64_t u_eb = u_rb * (uint64_t)dim;
    const uint64_t d_eb = d_rb * (uint64_t)dim;
    const uint8_t* gp = (const uint8_t*)gate_base + (uint64_t)expert_id * g_eb;
    const uint8_t* up = (const uint8_t*)up_base + (uint64_t)expert_id * u_eb;
    const uint8_t* dp = (const uint8_t*)dn_base + (uint64_t)expert_id * d_eb;
    const float gs = gate_scales ? gate_scales[expert_id] : 1.0f;
    const float us = up_scales ? up_scales[expert_id] : 1.0f;
    const float ds = dn_scales ? dn_scales[expert_id] : 1.0f;

    float h_buf_stack[2048];
    if (dim > 2048) return false;
    for (int r = 0; r < dim; ++r) {
        float gv = 0.0f, uv = 0.0f;
        if (!vec_dot_gguf_f32(g_type, gp + (uint64_t)r * g_rb, z_t, dim, gv, gs)) return false;
        if (!vec_dot_gguf_f32(u_type, up + (uint64_t)r * u_rb, z_t, dim, uv, us)) return false;
        float sil = gv / (1.0f + std::exp(-gv));
        if (sil > swiglu_limit) sil = swiglu_limit;
        if (uv > swiglu_limit) uv = swiglu_limit;
        if (uv < -swiglu_limit) uv = -swiglu_limit;
        h_buf_stack[r] = sil * uv;
    }
    for (int r = 0; r < dim; ++r) {
        float yv = 0.0f;
        if (!vec_dot_gguf_f32(d_type, dp + (uint64_t)r * d_rb, h_buf_stack, dim, yv, ds)) return false;
        z_out_accum[r] += weight * yv;
    }
    return true;
}

// ---- Block-level device dot helper: decodes each 32-element block scale ONCE (zero per-element scale decode) ----
HY4_GGUF_HD int gguf_block_bytes_for_fmt(int fmt) {
    switch (fmt) {
        case HY4_FMT_F32: return 4;
        case HY4_FMT_F16: return 2;
        case HY4_FMT_BF16: return 2;
        case HY4_FMT_Q4_0: return (int)sizeof(block_q4_0_hy4);
        case HY4_FMT_Q8_0: return (int)sizeof(block_q8_0_hy4);
        case HY4_FMT_ROCMFP4_FAST: return (int)sizeof(block_rocmfp4_fast_hy4);
        case HY4_FMT_Q8_0_ROCMFPX: return (int)sizeof(block_rocmfp8_hy4);
        default: return 0;
    }
}

HY4_GGUF_HD int gguf_block_elems_for_fmt(int fmt) {
    return (fmt == HY4_FMT_F32 || fmt == HY4_FMT_F16 || fmt == HY4_FMT_BF16) ? 1 : 32;
}

// Dequantizes one whole 32-element block into `out[32]` decoding the block scale ONCE.
HY4_GGUF_HD void gguf_dequant_block32(int fmt, const uint8_t* blk, float out[32]) {
    if (fmt == HY4_FMT_Q4_0) {
        const float d = fp16_to_f32_hy4(hy4_ld_u16_le(blk));
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = blk[2 + j];
            out[j] = (float)((int)(b & 0x0Fu) - 8) * d;
            out[j + 16] = (float)((int)(b >> 4) - 8) * d;
        }
    } else if (fmt == HY4_FMT_Q8_0) {
        const float d = fp16_to_f32_hy4(hy4_ld_u16_le(blk));
        for (int j = 0; j < 32; ++j) out[j] = (float)(int8_t)blk[2 + j] * d;
    } else if (fmt == HY4_FMT_ROCMFP4_FAST) {
        const float d = ue4m3_to_f32_rocmfpx(blk[16]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = blk[j];
            out[j] = (float)rocmfp4_decode_nibble_hy4(b & 0x0Fu) * d;
            out[j + 16] = (float)rocmfp4_decode_nibble_hy4(b >> 4) * d;
        }
    } else if (fmt == HY4_FMT_Q8_0_ROCMFPX) {
        const float d = ue4m3_to_f32_rocmfpx(blk[32]);
        for (int j = 0; j < 32; ++j) out[j] = (float)(int8_t)blk[j] * d;
    } else if (fmt == HY4_FMT_F16) {
        for (int j = 0; j < 32; ++j) out[j] = fp16_to_f32_hy4(hy4_ld_u16_le(blk + (size_t)j * 2));
    } else if (fmt == HY4_FMT_BF16) {
        for (int j = 0; j < 32; ++j) out[j] = bf16_to_f32_hy4(hy4_ld_u16_le(blk + (size_t)j * 2));
    } else if (fmt == HY4_FMT_F32) {
        for (int j = 0; j < 32; ++j) out[j] = hy4_u32_as_f32(hy4_ld_u32_le(blk + (size_t)j * 4));
    } else {
        for (int j = 0; j < 32; ++j) out[j] = 0.0f;
    }
}

// ---- Device element decode helper for GGUF linear/embed kernels ----
HY4_GGUF_HD float gguf_decode_weight_elem(int fmt, const uint8_t* row_ptr, int k, float tensor_scale) {
    switch (fmt) {
        case HY4_FMT_F32:
            return hy4_u32_as_f32(hy4_ld_u32_le(row_ptr + (size_t)k * 4)) * tensor_scale;
        case HY4_FMT_F16:
            return fp16_to_f32_hy4(hy4_ld_u16_le(row_ptr + (size_t)k * 2)) * tensor_scale;
        case HY4_FMT_BF16:
            return bf16_to_f32_hy4(hy4_ld_u16_le(row_ptr + (size_t)k * 2)) * tensor_scale;
        case HY4_FMT_Q4_0: {
            const uint8_t* blk = row_ptr + (size_t)(k >> 5) * sizeof(block_q4_0_hy4);
            const int j = k & 31;
            const uint8_t byte = blk[2 + (j & 15)];
            const int q = (j < 16 ? (int)(byte & 0x0Fu) : (int)(byte >> 4)) - 8;
            return (float)q * fp16_to_f32_hy4(hy4_ld_u16_le(blk)) * tensor_scale;
        }
        case HY4_FMT_Q8_0: {
            const uint8_t* blk = row_ptr + (size_t)(k >> 5) * sizeof(block_q8_0_hy4);
            return (float)(int8_t)blk[2 + (k & 31)] * fp16_to_f32_hy4(hy4_ld_u16_le(blk)) * tensor_scale;
        }
        case HY4_FMT_ROCMFP4_FAST: {
            const uint8_t* blk = row_ptr + (size_t)(k >> 5) * sizeof(block_rocmfp4_fast_hy4);
            const int j = k & 31;
            const uint8_t byte = blk[j & 15];
            const uint8_t nib = j < 16 ? (uint8_t)(byte & 0x0Fu) : (uint8_t)(byte >> 4);
            return (float)rocmfp4_decode_nibble_hy4(nib) * ue4m3_to_f32_rocmfpx(blk[16]) * tensor_scale;
        }
        case HY4_FMT_Q8_0_ROCMFPX: {
            const uint8_t* blk = row_ptr + (size_t)(k >> 5) * sizeof(block_rocmfp8_hy4);
            return (float)(int8_t)blk[k & 31] * ue4m3_to_f32_rocmfpx(blk[32]) * tensor_scale;
        }
        default:
            return 0.0f;
    }
}

}  // namespace hy4
