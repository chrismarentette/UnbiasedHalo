#pragma once
// Ported from Niko1221/Strata@058c03a5 and 9f4a45e8 (MIT License).
// Bit-exact 32-bit vectorized GGUF decode/unpack helpers and RDNA3.5 verify/MoE
// dispatch thresholds (M <= 8 dense verify, M <= 16 sparse MoE).

#include <cstdint>
#include <cstring>

namespace strata::iq_vec32 {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_IQ_HD __host__ __device__ __forceinline__
#else
#define STRATA_IQ_HD inline
#endif

// RDNA3/3.5/4 Wave32 verify/MoE dispatch thresholds (Niko1221/Strata@9f4a45e8, MIT).
constexpr int kRdna35DenseVerifyMaxM = 8;
constexpr int kRdna35SparseMoeMaxM = 16;

// Unaligned little-endian 16-bit and 32-bit loads using memcpy (strict-aliasing safe).
STRATA_IQ_HD uint16_t ld16u(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

STRATA_IQ_HD uint32_t ld32u(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// Q8_0: unpack 8 int8 values via two 32-bit loads and multiply by d.
STRATA_IQ_HD void unpack_q8_0_8(const uint8_t* q_ptr, float d, float w[8]) {
    const uint32_t q0 = ld32u(q_ptr);
    const uint32_t q1 = ld32u(q_ptr + 4);
    for (int j = 0; j < 4; ++j) {
        w[j]     = d * static_cast<float>(static_cast<int8_t>((q0 >> (8 * j)) & 0xFFu));
        w[j + 4] = d * static_cast<float>(static_cast<int8_t>((q1 >> (8 * j)) & 0xFFu));
    }
}

// Q6_K: unpack 8 6-bit signed values via paired 32-bit ql/qh loads.
STRATA_IQ_HD void unpack_q6_k_8(const uint8_t* ql_ptr, const uint8_t* qh_ptr,
                                int ql_sh, int qh_sh, float eff, float w[8]) {
    const uint32_t ql0 = ld32u(ql_ptr);
    const uint32_t ql1 = ld32u(ql_ptr + 4);
    const uint32_t qh0 = ld32u(qh_ptr);
    const uint32_t qh1 = ld32u(qh_ptr + 4);
    for (int j = 0; j < 4; ++j) {
        const int lo0 = static_cast<int>((ql0 >> (8 * j + ql_sh)) & 0xFu);
        const int hi0 = static_cast<int>((qh0 >> (8 * j + qh_sh)) & 3u);
        const int lo1 = static_cast<int>((ql1 >> (8 * j + ql_sh)) & 0xFu);
        const int hi1 = static_cast<int>((qh1 >> (8 * j + qh_sh)) & 3u);
        w[j]     = eff * static_cast<float>((lo0 | (hi0 << 4)) - 32);
        w[j + 4] = eff * static_cast<float>((lo1 | (hi1 << 4)) - 32);
    }
}

// Q3_K: unpack 8 3-bit signed values via paired 32-bit qs/hm loads.
STRATA_IQ_HD void unpack_q3_k_8(const uint8_t* qs_ptr, const uint8_t* hm_ptr,
                                int qsh, int hsh, float eff, float w[8]) {
    const uint32_t qs0 = ld32u(qs_ptr);
    const uint32_t qs1 = ld32u(qs_ptr + 4);
    const uint32_t hm0 = ld32u(hm_ptr);
    const uint32_t hm1 = ld32u(hm_ptr + 4);
    for (int j = 0; j < 4; ++j) {
        const int q2_0 = static_cast<int>((qs0 >> (8 * j + qsh)) & 3u);
        const int mb_0 = static_cast<int>((hm0 >> (8 * j + hsh)) & 1u);
        const int q2_1 = static_cast<int>((qs1 >> (8 * j + qsh)) & 3u);
        const int mb_1 = static_cast<int>((hm1 >> (8 * j + hsh)) & 1u);
        w[j]     = eff * static_cast<float>(q2_0 - (mb_0 ? 0 : 4));
        w[j + 4] = eff * static_cast<float>(q2_1 - (mb_1 ? 0 : 4));
    }
}

// IQ2_XXS: unpack 8 magnitudes from a 64-bit grid entry split into two 32-bit words.
STRATA_IQ_HD void unpack_iq2_xxs_8(uint64_t gval, uint32_t sgn, float db, float w[8]) {
    const uint32_t g0 = static_cast<uint32_t>(gval);
    const uint32_t g1 = static_cast<uint32_t>(gval >> 32);
    for (int j = 0; j < 4; ++j) {
        const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
        const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
        w[j]     = (((sgn >> j) & 1u)       ? -db : db) * m0;
        w[j + 4] = (((sgn >> (j + 4)) & 1u) ? -db : db) * m1;
    }
}

// IQ3_XXS: unpack 8 magnitudes from two 32-bit grid entries.
STRATA_IQ_HD void unpack_iq3_xxs_8(uint32_t g0, uint32_t g1, uint32_t sgn, float db, float w[8]) {
    for (int j = 0; j < 4; ++j) {
        const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
        const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
        w[j]     = (((sgn >> j) & 1u)       ? -db : db) * m0;
        w[j + 4] = (((sgn >> (j + 4)) & 1u) ? -db : db) * m1;
    }
}

#undef STRATA_IQ_HD

}  // namespace strata::iq_vec32
