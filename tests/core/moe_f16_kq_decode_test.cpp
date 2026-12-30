// tests/core/moe_f16_kq_decode_test.cpp - host proof of the gfx11 Q5_K/Q6_K down decode math
// (src/prefill/moe_f16_kq_decode.hpp, shared by moe_f16_kq.cu's down_q5k_kernel / down_q6k_kernel and this test).
//
// For synthetic Q5_K (176 B / 256 values) and Q6_K (210 B / 256 values) blocks it reconstructs every value in the
// kernels' stage/sub-block/word order (header 6-bit scale/min or int8 scale pairs, qh bit planes, the 4-byte word
// grouping) and compares against an independent direct transcription of ggml's dequantize_row_q5_K /
// dequantize_row_q6_K (per-block scalar loop).  No GPU, no ggml library link, no model.
// It also proves the F16A exact-baseline FP32 weight decode (decode::kq_weight_f32 / q51_weight_f32 /
// q6k_weight_f32) rounds to the same FP16 bits as the baseline dequantize_row_q4_K / q5_K / q5_1 / q6_K formulas
// (f16_from_f32, round-to-nearest-even) over 512 random blocks each.
// Planted negative controls (compile with -D... -> MUST exit rc=1):
//   -DSTRATA_NEGCTL_KQ_DECODE_BAD_Q5K_MIN     (q5k_scale_min flips the minimum's high bit)
//   -DSTRATA_NEGCTL_KQ_DECODE_BAD_Q6K_SCALE   (q6k_down_scale_index swaps the two 16-value scales)
//   -DSTRATA_NEGCTL_KQ_F16A_PRE_ROUND         (kq/q51/q6k_weight_f32 pre-rounds the scale to FP16)
#include "moe_f16_kq_decode.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace dec = strata::prefill::fused::f16kq::decode;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++g_fail;                                                 \
            if (g_fail <= 16) {                                       \
                std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                std::fprintf(stderr, __VA_ARGS__);                    \
                std::fprintf(stderr, "\n");                           \
            }                                                         \
        }                                                             \
    } while (0)

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0)
            f = sign << 31;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31)
        f = (sign << 31) | 0x7F800000u | (man << 13);
    else
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t read_u16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

uint32_t read_u32le(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// random positive fp16 normal scale (exponent 5..18, random mantissa)
uint16_t rand_scale(std::mt19937& rng) {
    const uint32_t exp = 5 + rng() % 14;
    const uint32_t man = rng() & 0x3FFu;
    return (uint16_t) ((exp << 10) | man);
}

// ---- independent reference transcriptions of dequantize_row_q5_K / dequantize_row_q6_K ----
void ref_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void ref_dequant_q5_K(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(read_u16(block));
    const float mn = fp16_to_f32(read_u16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    float* y = out;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        ref_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        ref_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float) sc, m2 = mn * (float) m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t) (u1 << 2);
        u2 = (uint8_t) (u2 << 2);
    }
}

void ref_dequant_q6_K(const uint8_t* block, float* out) {
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* sc = (const int8_t*) (block + 192);
    const float d = fp16_to_f32(read_u16(block + 208));
    float* y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * (float) sc[is + 0] * (float) q1;
            y[l + 32] = d * (float) sc[is + 2] * (float) q2;
            y[l + 64] = d * (float) sc[is + 4] * (float) q3;
            y[l + 96] = d * (float) sc[is + 6] * (float) q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// ---- kernel-order reconstruction using the shared decode helpers ----
void kernel_q5_K(const uint8_t* block, float* out) {
    const uint32_t hx = read_u32le(block + 0), hy = read_u32le(block + 4);
    const uint32_t hz = read_u32le(block + 8), hw = read_u32le(block + 12);
    const float d = fp16_to_f32(read_u16(block + 0));
    const float mn = fp16_to_f32(read_u16(block + 2));
    uint32_t qh_words[8];
    for (int i = 0; i < 8; ++i) qh_words[i] = read_u32le(block + 16 + 4 * i);
    for (int s = 0; s < 4; ++s) {   // local 64-value stage inside the block
        const uint8_t* qs_group = block + 48 + 32 * s;
        uint32_t words[8];
        for (int i = 0; i < 8; ++i) words[i] = read_u32le(qs_group + 4 * i);
        for (int kb = 0; kb < 2; ++kb) {   // two 32-value sub-blocks of the stage
            const int sb = 2 * s + kb;
            uint32_t sc, m6;
            dec::q5k_scale_min(sb, hx, hy, hz, hw, sc, m6);
            uint32_t hb = 0;
            for (int i = 0; i < 8; ++i) hb |= dec::gather_bit(qh_words[i], sb) << (4 * i);
            const float d1 = d * (float) sc, m1 = mn * (float) m6;
            const int base = 64 * s + 32 * kb;
            for (int i = 0; i < 8; ++i) {
                uint32_t nib = (words[i] >> (4U * (unsigned) kb)) & 0x0F0F0F0Fu;
                nib |= dec::spread_high_bits((hb >> (4 * i)) & 0xFu);
                for (int b = 0; b < 4; ++b) {
                    const int code = (int) ((nib >> (8 * b)) & 0xFFu);
                    out[base + 4 * i + b] = d1 * (float) code - m1;
                }
            }
        }
    }
}

void kernel_q6_K(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(read_u16(block + 208));
    const int8_t* scales = (const int8_t*) (block + 192);
    for (int s = 0; s < 4; ++s) {
        const uint32_t qh_words[8] = {
            read_u32le(block + 128 + 32 * (s / 2) + 0),  read_u32le(block + 128 + 32 * (s / 2) + 4),
            read_u32le(block + 128 + 32 * (s / 2) + 8),  read_u32le(block + 128 + 32 * (s / 2) + 12),
            read_u32le(block + 128 + 32 * (s / 2) + 16), read_u32le(block + 128 + 32 * (s / 2) + 20),
            read_u32le(block + 128 + 32 * (s / 2) + 24), read_u32le(block + 128 + 32 * (s / 2) + 28)};
        const int nib_shift = dec::q6k_down_nibble_shift(s);
        for (int kb = 0; kb < 2; ++kb) {
            const uint8_t* qlp = block + dec::q6k_down_ql_offset(s, kb);
            uint32_t ql_words[8];
            for (int i = 0; i < 8; ++i) ql_words[i] = read_u32le(qlp + 4 * i);
            const int sc0 = (int) scales[dec::q6k_down_scale_index(s, kb, 0)];
            const int sc1 = (int) scales[dec::q6k_down_scale_index(s, kb, 1)];
            const int field_shift = dec::q6k_down_field_shift(s, kb);
            const int base = 64 * s + 32 * kb;
            for (int i = 0; i < 8; ++i) {
                const uint32_t nib = (ql_words[i] >> nib_shift) & 0x0F0F0F0Fu;
                const uint32_t high = ((qh_words[i] >> field_shift) & 0x03030303u) << 4u;
                const uint32_t codes = nib | high;
                const int sc = i < 4 ? sc0 : sc1;   // words 0..3: first 16 values; 4..7: second 16
                for (int b = 0; b < 4; ++b) {
                    const int code = (int) ((codes >> (8 * b)) & 0xFFu);
                    out[base + 4 * i + b] = d * (float) sc * (float) (code - 32);
                }
            }
        }
    }
}

// ---- exact FP16 weight decode: baseline dequantize formulas vs decode::kq/q51/q6k_weight_f32 ----
void ref_q4_K_f32(const uint8_t* block, float* out) {
    const float d = fp16_to_f32(read_u16(block));
    const float mn = fp16_to_f32(read_u16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qs = block + 16;
    for (int il = 0; il < 4; ++il) {
        for (int sb = 0; sb < 2; ++sb) {
            uint8_t sc, m;
            ref_scale_min_k4(2 * il + sb, scales, sc, m);
            const float d1 = d * (float) sc, m1 = mn * (float) m;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q = qs[32 * il + l];
                const int code = sb == 0 ? (q & 0x0F) : (q >> 4);
                out[64 * il + 32 * sb + l] = d1 * (float) code - m1;
            }
        }
    }
}
void exact_q4_K_f16(const uint8_t* block, uint16_t* out) {
    const uint32_t hx = read_u32le(block + 0), hy = read_u32le(block + 4);
    const uint32_t hz = read_u32le(block + 8), hw = read_u32le(block + 12);
    const float d = fp16_to_f32(read_u16(block + 0));
    const float mn = fp16_to_f32(read_u16(block + 2));
    for (int s = 0; s < 4; ++s) {
        const uint8_t* qs = block + 16 + 32 * s;
        for (int kb = 0; kb < 2; ++kb) {
            uint32_t sc, m6;
            dec::q5k_scale_min(2 * s + kb, hx, hy, hz, hw, sc, m6);
            const float d1 = d * (float) sc, m1 = mn * (float) m6;
            for (int l = 0; l < 32; ++l) {
                const uint32_t code = kb == 0 ? (qs[l] & 0x0Fu) : (qs[l] >> 4);
                out[64 * s + 32 * kb + l] = strata::kernels::f16_from_f32(dec::kq_weight_f32(d1, m1, code));
            }
        }
    }
}
void ref_q5_1_f16(const uint8_t* block, uint16_t* out) {
    const float d = fp16_to_f32(read_u16(block));
    const float m = fp16_to_f32(read_u16(block + 2));
    const uint32_t qh = read_u32le(block + 4);
    const uint8_t* qs = block + 8;
    for (int iqs = 0; iqs < 16; ++iqs) {
        const int xh0 = ((qh >> iqs) << 4) & 0x10;
        const int xh1 = (qh >> (iqs + 16)) & 0x10;
        const int c0 = (qs[iqs] & 0x0F) | xh0;
        const int c1 = (qs[iqs] >> 4) | xh1;
        out[iqs] = strata::kernels::f16_from_f32((float) c0 * d + m);
        out[iqs + 16] = strata::kernels::f16_from_f32((float) c1 * d + m);
    }
}
void exact_q5_1_f16(const uint8_t* block, uint16_t* out) {
    const float d = fp16_to_f32(read_u16(block));
    const float m = fp16_to_f32(read_u16(block + 2));
    const uint32_t qh = read_u32le(block + 4);
    const uint8_t* qs = block + 8;
    for (int iqs = 0; iqs < 16; ++iqs) {
        const int xh0 = ((qh >> iqs) << 4) & 0x10;
        const int xh1 = (qh >> (iqs + 16)) & 0x10;
        const int c0 = (qs[iqs] & 0x0F) | xh0;
        const int c1 = (qs[iqs] >> 4) | xh1;
        out[iqs] = strata::kernels::f16_from_f32(dec::q51_weight_f32(d, m, (uint32_t) c0));
        out[iqs + 16] = strata::kernels::f16_from_f32(dec::q51_weight_f32(d, m, (uint32_t) c1));
    }
}
void exact_q5_K_f16(const uint8_t* block, uint16_t* out) {
    const uint32_t hx = read_u32le(block + 0), hy = read_u32le(block + 4);
    const uint32_t hz = read_u32le(block + 8), hw = read_u32le(block + 12);
    const float d = fp16_to_f32(read_u16(block + 0));
    const float mn = fp16_to_f32(read_u16(block + 2));
    uint32_t qh_words[8];
    for (int i = 0; i < 8; ++i) qh_words[i] = read_u32le(block + 16 + 4 * i);
    for (int s = 0; s < 4; ++s) {
        const uint8_t* qs_group = block + 48 + 32 * s;
        uint32_t words[8];
        for (int i = 0; i < 8; ++i) words[i] = read_u32le(qs_group + 4 * i);
        for (int kb = 0; kb < 2; ++kb) {
            const int sb = 2 * s + kb;
            uint32_t sc, m6;
            dec::q5k_scale_min(sb, hx, hy, hz, hw, sc, m6);
            uint32_t hb = 0;
            for (int i = 0; i < 8; ++i) hb |= dec::gather_bit(qh_words[i], sb) << (4 * i);
            const float d1 = d * (float) sc, m1 = mn * (float) m6;
            const int base = 64 * s + 32 * kb;
            for (int i = 0; i < 8; ++i) {
                uint32_t nib = (words[i] >> (4U * (unsigned) kb)) & 0x0F0F0F0Fu;
                nib |= dec::spread_high_bits((hb >> (4 * i)) & 0xFu);
                for (int b = 0; b < 4; ++b) {
                    const uint32_t code = (nib >> (8 * b)) & 0xFFu;
                    out[base + 4 * i + b] = strata::kernels::f16_from_f32(dec::kq_weight_f32(d1, m1, code));
                }
            }
        }
    }
}
void exact_q6_K_f16(const uint8_t* block, uint16_t* out) {
    const float d = fp16_to_f32(read_u16(block + 208));
    const int8_t* scales = (const int8_t*) (block + 192);
    for (int s = 0; s < 4; ++s) {
        const uint32_t qh_words[8] = {
            read_u32le(block + 128 + 32 * (s / 2) + 0),  read_u32le(block + 128 + 32 * (s / 2) + 4),
            read_u32le(block + 128 + 32 * (s / 2) + 8),  read_u32le(block + 128 + 32 * (s / 2) + 12),
            read_u32le(block + 128 + 32 * (s / 2) + 16), read_u32le(block + 128 + 32 * (s / 2) + 20),
            read_u32le(block + 128 + 32 * (s / 2) + 24), read_u32le(block + 128 + 32 * (s / 2) + 28)};
        const int nib_shift = dec::q6k_down_nibble_shift(s);
        for (int kb = 0; kb < 2; ++kb) {
            const uint8_t* qlp = block + dec::q6k_down_ql_offset(s, kb);
            uint32_t ql_words[8];
            for (int i = 0; i < 8; ++i) ql_words[i] = read_u32le(qlp + 4 * i);
            const int sc0 = (int) scales[dec::q6k_down_scale_index(s, kb, 0)];
            const int sc1 = (int) scales[dec::q6k_down_scale_index(s, kb, 1)];
            const int field_shift = dec::q6k_down_field_shift(s, kb);
            const float dsc0 = d * (float) sc0, dsc1 = d * (float) sc1;
            const int base = 64 * s + 32 * kb;
            for (int i = 0; i < 8; ++i) {
                const uint32_t nib = (ql_words[i] >> nib_shift) & 0x0F0F0F0Fu;
                const uint32_t high = ((qh_words[i] >> field_shift) & 0x03030303u) << 4u;
                const uint32_t codes = nib | high;
                for (int b = 0; b < 4; ++b) {
                    const uint32_t code = (codes >> (8 * b)) & 0xFFu;
                    out[base + 4 * i + b] = strata::kernels::f16_from_f32(dec::q6k_weight_f32(i < 4 ? dsc0 : dsc1, code));
                }
            }
        }
    }
}
void compare_bits(const char* name, int blk, const uint16_t* want, const uint16_t* got) {
    for (int i = 0; i < 256; ++i)
        CHECK(want[i] == got[i], "%s block %d idx %d: baseline fp16 0x%04x != exact 0x%04x", name, blk, i, want[i], got[i]);
}

void compare_one(const char* name, int blk, const std::vector<float>& want, const std::vector<float>& got) {
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double diff = std::fabs((double) got[i] - (double) want[i]);
        max_abs = std::fmax(max_abs, diff);
        max_ref = std::fmax(max_ref, std::fabs((double) want[i]));
    }
    CHECK(max_abs <= 2e-5 * (1.0 + max_ref), "%s block %d: max_abs %.3e (ref max %.3e)", name, blk, max_abs, max_ref);
}

void fill(std::vector<uint8_t>& b, size_t off, size_t n, std::mt19937& rng) {
    for (size_t i = 0; i < n; ++i) b[off + i] = (uint8_t) (rng() & 0xFFu);
}

}  // namespace

int main() {
    constexpr int kBlocks = 512;
    std::mt19937 rng(20261230);
    std::vector<uint8_t> q5((size_t) kBlocks * 176), q6((size_t) kBlocks * 210);
    std::vector<uint8_t> q4((size_t) kBlocks * 144), q51((size_t) kBlocks * 24);
    for (int blk = 0; blk < kBlocks; ++blk) {
        uint8_t* b4 = q4.data() + (size_t) blk * 144;
        fill(q4, (size_t) blk * 144, 144, rng);
        const uint16_t d4 = rand_scale(rng), dm4 = rand_scale(rng) | (uint16_t) ((rng() & 1u) << 15);
        std::memcpy(b4, &d4, 2);
        std::memcpy(b4 + 2, &dm4, 2);
        uint8_t* b51 = q51.data() + (size_t) blk * 24;
        fill(q51, (size_t) blk * 24, 24, rng);
        const uint16_t d51 = rand_scale(rng), m51 = rand_scale(rng) | (uint16_t) ((rng() & 1u) << 15);
        std::memcpy(b51, &d51, 2);
        std::memcpy(b51 + 2, &m51, 2);
        uint8_t* b5 = q5.data() + (size_t) blk * 176;
        fill(q5, (size_t) blk * 176, 176, rng);
        const uint16_t d5 = rand_scale(rng), dm5 = rand_scale(rng) | (uint16_t) ((rng() & 1u) << 15);
        std::memcpy(b5, &d5, 2);
        std::memcpy(b5 + 2, &dm5, 2);
        uint8_t* b6 = q6.data() + (size_t) blk * 210;
        fill(q6, (size_t) blk * 210, 210, rng);
        const uint16_t d6 = rand_scale(rng);
        std::memcpy(b6 + 208, &d6, 2);
        if (blk == 0) {   // Q5_K edge: all codes 0, all scales/mins max, positive d/dmin
            std::memset(b5, 0, 176);
            const uint16_t d = 0x2C00, dm = 0x2C00;   // 0.0625
            std::memcpy(b5, &d, 2);
            std::memcpy(b5 + 2, &dm, 2);
            std::memset(b5 + 4, 0xFF, 12);
        }
        if (blk == 1) {   // Q5_K edge: all codes 31, qh all 1, negative dmin, min scales
            std::memset(b5 + 4, 0x00, 12);
            std::memset(b5 + 16, 0xFF, 32);
            std::memset(b5 + 48, 0xFF, 128);
            const uint16_t d = 0x2000, dm = 0xA000;   // 0.03125, -0.03125
            std::memcpy(b5, &d, 2);
            std::memcpy(b5 + 2, &dm, 2);
        }
        if (blk == 3) {   // Q5_K edge: 6-bit scales/mins high nibbles set
            std::memset(b5 + 4, 0xFF, 12);
            std::memset(b5 + 48, 0x55, 128);
        }
        if (blk == 0) {   // Q6_K edge: all codes 0 (-32), alternating scales
            std::memset(b6, 0, 210);
            const uint16_t d = 0x2C00;
            std::memcpy(b6 + 208, &d, 2);
            for (int i = 0; i < 16; ++i) b6[192 + i] = (uint8_t) (i & 1 ? 127 : -128);
        }
        if (blk == 1) {   // Q6_K edge: all ql/qh bits 1 (code 63), scales full signed range
            std::memset(b6, 0xFF, 192);
            std::memset(b6 + 192, 0x80, 16);
            const uint16_t d = 0x2400;
            std::memcpy(b6 + 208, &d, 2);
        }
        if (blk == 2) {   // Q6_K edge: qh field only 1, ql nibbles sweep
            std::memset(b6, 0, 210);
            std::memset(b6 + 128, 0x55, 64);
            const uint16_t d = 0x2800;
            std::memcpy(b6 + 208, &d, 2);
            for (int i = 0; i < 16; ++i) b6[192 + i] = (int8_t) (i - 8);
        }
    }

    std::vector<float> want5(256), got5(256), want6(256), got6(256), want4(256);
    std::vector<uint16_t> w16(256), g16(256);
    for (int blk = 0; blk < kBlocks; ++blk) {
        const uint8_t* b5 = q5.data() + (size_t) blk * 176;
        ref_dequant_q5_K(b5, want5.data());
        kernel_q5_K(b5, got5.data());
        compare_one("Q5_K", blk, want5, got5);
        const uint8_t* b6 = q6.data() + (size_t) blk * 210;
        ref_dequant_q6_K(b6, want6.data());
        kernel_q6_K(b6, got6.data());
        compare_one("Q6_K", blk, want6, got6);
        // F16A exact-baseline FP32 weight decode: FP16 bits must equal the baseline dequant formulas
        const uint8_t* b4 = q4.data() + (size_t) blk * 144;
        ref_q4_K_f32(b4, want4.data());
        for (int i = 0; i < 256; ++i) w16[i] = strata::kernels::f16_from_f32(want4[i]);
        exact_q4_K_f16(b4, g16.data());
        compare_bits("Q4_K exact", blk, w16.data(), g16.data());
        for (int i = 0; i < 256; ++i) w16[i] = strata::kernels::f16_from_f32(want5[i]);
        exact_q5_K_f16(b5, g16.data());
        compare_bits("Q5_K exact", blk, w16.data(), g16.data());
        for (int i = 0; i < 256; ++i) w16[i] = strata::kernels::f16_from_f32(want6[i]);
        exact_q6_K_f16(b6, g16.data());
        compare_bits("Q6_K exact", blk, w16.data(), g16.data());
        const uint8_t* b51 = q51.data() + (size_t) blk * 24;
        ref_q5_1_f16(b51, w16.data());
        exact_q5_1_f16(b51, g16.data());
        compare_bits("Q5_1 exact", blk, w16.data(), g16.data());
    }
    // Direct-FP16 activation stage layout (moe_f16_kq.cu ActStage16): reconstruct each 64-value stage through the
    // shared row-offset/slot helpers for BN=64 and BN=128 and compare with the row-major F16 source.
    for (int BN : {64, 128}) {
        const int kStride = BN + 1;
        constexpr int kStages = 4;
        const int ld = kStages * 128;   // bytes per row (F=512 -> 1024)
        std::vector<uint8_t> base((size_t) BN * ld);
        for (int r = 0; r < BN; ++r)
            for (int i = 0; i < ld; ++i) base[(size_t) r * ld + i] = (uint8_t) ((r * 37 + i * 13 + 5) & 0xFF);
        for (int s = 0; s < kStages; ++s) {
            std::vector<uint8_t> tile((size_t) 8 * kStride * 16, 0);
            for (int r = 0; r < BN; ++r)
                for (int c = 0; c < 8; ++c) {
                    const uint8_t* src = base.data() + (size_t) r * ld + dec::f16_act_row_offset(s, c);
                    uint8_t* dst = tile.data() + (size_t) dec::f16_act_slot(c, r, kStride) * 16;
                    std::memcpy(dst, src, 16);
                }
            for (int r = 0; r < BN; ++r)
                for (int c = 0; c < 8; ++c) {
                    const uint8_t* got = tile.data() + (size_t) dec::f16_act_slot(c, r, kStride) * 16;
                    const uint8_t* want = base.data() + (size_t) r * ld + (size_t) s * 128 + c * 16;
                    CHECK(std::memcmp(got, want, 16) == 0, "F16 act stage BN=%d s=%d row=%d chunk=%d layout mismatch", BN, s, r, c);
                }
        }
    }
    std::printf("moe_f16_kq_decode_test: %d Q4_K + %d Q5_K + %d Q5_1 + %d Q6_K blocks, failures %d %s\n", kBlocks,
                kBlocks, kBlocks, kBlocks, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
