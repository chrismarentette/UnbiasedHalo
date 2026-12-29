// Host-only 0-ULP bit-exact parity & negative-control test for unbiased-halo:12b9ca
// (Pillar-C B3: NemoChonk warp_dot_q8_0 lossless load-time qs/d plane repack).
//
// Models the exact 32-lane warp semantics of third_party/strata-nemochonk/src/nemochonk/nc_kquant_kernels.cu:
//   - GGUF Q8_0 reference: 34 B/block ([uint16 d, int8 qs[32]]), 2-byte aligned ld_u32_a2 loads
//   - Packed Q8_0 plane:   qs[N*K] (32 B/block, 16 B/half aligned) | d[N*K/32] (2 B/block),
//                          strictly 4-byte aligned uint32_t dword loads (UBSan-enforced)
//   - Identical 4-deep STRATA_DP4A chain, fmaf((float)isum, dw * da, acc), kq_warp_sum XOR tree
//     (16 -> 8 -> 4 -> 2 -> 1), and OutT conversion (float and bf16 RNE).
//   - Covers all ncols 1..8 (both direct NC=1..8 and launch_kquant_gemv_q8_0_packed buckets 1/4/6/8),
//     R=1/2, WPB=2/4, out_stride equal and padded, odd N, partial b0+=16 tails, K=2560,
//     subnormal/negative/zero fp16 scales, and extreme int8 values.
//
// Planted negative controls (each must fail by name and exit non-zero):
//   -DNEGCTL_SHUFFLED_QS    : shuffles qs plane bytes during repack
//   -DNEGCTL_CORRUPT_D_PLANE: perturbs one fp16 scale entry in d plane
//   -DNEGCTL_SWAP_WARP_SUM  : reverses kq_warp_sum XOR tree order (1,2,4,8,16)
//   -DNEGCTL_BAD_PACK_SIZE  : corrupts d-plane offset

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int kWarp = 32;

inline size_t act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}

inline size_t act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * act_img_dsz(K);
}

inline size_t q8_0_plane_qs_bytes(int N, int K) noexcept {
    return (N > 0 && K > 0 && (K & 31) == 0) ? (size_t)N * (size_t)K : 0u;
}

inline size_t q8_0_plane_d_bytes(int N, int K) noexcept {
    return (N > 0 && K > 0 && (K & 31) == 0) ? (size_t)N * (size_t)(K >> 5) * sizeof(uint16_t) : 0u;
}

inline size_t q8_0_plane_bytes(int N, int K) noexcept {
    return q8_0_plane_qs_bytes(N, K) + q8_0_plane_d_bytes(N, K);
}

// IEEE-754 binary16 -> binary32 (bit-exact match with CUDA/HIP __half2float(__ushort_as_half(h))).
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u; // 127 - 14
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Exact match with kq_f32_to_bf16 (nc_kquant_kernels.cu:25-37).
inline uint16_t f32_to_bf16_bits(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

inline uint16_t ld_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float ld_f16_f32(const uint8_t* p) noexcept {
    return f16_to_f32(ld_u16_le(p));
}

// Mirrors ld_u32_a2 (nc_kquant_kernels.cu:82-86): two 16-bit loads + OR + SHL.
inline uint32_t ld_u32_a2(const uint8_t* p) noexcept {
    const uint16_t lo = ld_u16_le(p);
    const uint16_t hi = ld_u16_le(p + 2);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// Strictly aligned 32-bit dword load (UBSan will trap on any misalignment).
inline uint32_t ld_u32_aligned(const uint32_t* p) noexcept {
    return *p;
}

// Exact 4-way signed int8 DP4A with unsigned wrap to avoid signed-overflow UB under UBSan.
inline int dp4a_s8(int a, int b, int c) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    int32_t sum = 0;
    for (int k = 0; k < 4; ++k) {
        const int8_t sa = static_cast<int8_t>((ua >> (8 * k)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((ub >> (8 * k)) & 0xFFu);
        sum = static_cast<int32_t>(static_cast<uint32_t>(sum) +
                                   static_cast<uint32_t>(static_cast<int32_t>(sa) * static_cast<int32_t>(sb)));
    }
    return static_cast<int>(static_cast<uint32_t>(c) + static_cast<uint32_t>(sum));
}

// Exact 32-lane warp butterfly reduction matching kq_warp_sum (nc_kquant_kernels.cu:46-53).
inline void warp_sum_ref(std::array<float, kWarp>& v) noexcept {
    constexpr int masks[5] = {16, 8, 4, 2, 1};
    for (int mask : masks) {
        std::array<float, kWarp> next{};
        for (int lane = 0; lane < kWarp; ++lane) {
            next[(size_t)lane] = v[(size_t)lane] + v[(size_t)(lane ^ mask)];
        }
        v = next;
    }
}

inline void warp_sum_packed(std::array<float, kWarp>& v) noexcept {
#ifdef NEGCTL_SWAP_WARP_SUM
    constexpr int masks[5] = {1, 2, 4, 8, 16};
#else
    constexpr int masks[5] = {16, 8, 4, 2, 1};
#endif
    for (int mask : masks) {
        std::array<float, kWarp> next{};
        for (int lane = 0; lane < kWarp; ++lane) {
            next[(size_t)lane] = v[(size_t)lane] + v[(size_t)(lane ^ mask)];
        }
        v = next;
    }
}

// Mirrors k_repack_q8_0_to_planes (byte-exact lossless repack, zero padding overhead).
inline void repack_q8_0_to_planes_host(const uint8_t* src_q8_0, uint8_t* dst_planes, int N, int K) {
    const int64_t n_blk = (int64_t)N * (int64_t)(K >> 5);
    uint8_t* dst_qs = dst_planes;
#ifdef NEGCTL_BAD_PACK_SIZE
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst_planes + (size_t)n_blk * 32u - 32u);
#else
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst_planes + (size_t)n_blk * 32u);
#endif
    for (int64_t blk = 0; blk < n_blk; ++blk) {
        const uint8_t* p = src_q8_0 + blk * 34;
        for (int lane = 0; lane < 32; ++lane) {
            dst_qs[blk * 32 + lane] = p[2 + lane];
        }
        dst_d[blk] = ld_u16_le(p);
    }
#ifdef NEGCTL_SHUFFLED_QS
    if (n_blk >= 1) {
        std::swap(dst_qs[0], dst_qs[1]);
    }
#endif
#ifdef NEGCTL_CORRUPT_D_PLANE
    if (n_blk >= 1) {
        dst_d[0] = (uint16_t)(dst_d[0] ^ 0x0001u);
    }
#endif
}

// Aligned buffer wrapper guaranteeing 32-byte base alignment (mirrors cudaMalloc >= 256 B alignment).
struct AlignedBuf {
    std::vector<uint64_t> words;
    explicit AlignedBuf(size_t bytes) : words((bytes + 7u) / 8u + 4u, 0u) {}
    uint8_t* data() noexcept {
        uintptr_t p = reinterpret_cast<uintptr_t>(words.data());
        p = (p + 31u) & ~uintptr_t(31u);
        return reinterpret_cast<uint8_t*>(p);
    }
    const uint8_t* data() const noexcept {
        uintptr_t p = reinterpret_cast<uintptr_t>(words.data());
        p = (p + 31u) & ~uintptr_t(31u);
        return reinterpret_cast<const uint8_t*>(p);
    }
};

struct Int4 { int x, y, z, w; };

inline Int4 ld_int4(const uint8_t* p) noexcept {
    Int4 out{};
    std::memcpy(&out, p, sizeof(out));
    return out;
}

inline float ld_f32(const uint8_t* p) noexcept {
    float out = 0.0f;
    std::memcpy(&out, p, sizeof(out));
    return out;
}

// Execute k_kquant_gemv<Q8_0, NC, R, OutT, WPB> on CPU across all blocks and all 32 lanes.
template <int NC, int R, typename OutT, int WPB>
void run_ref_gemv(const uint8_t* W, const uint8_t* act_img, OutT* C,
                  int M, int N, int K, size_t cs, int out_stride) {
    const int nb = K >> 5;
    const size_t rb = (size_t)nb * 34u;
    const int ldc = (out_stride > 0) ? out_stride : N;
    const int blocks = (N + WPB * R - 1) / (WPB * R);
    for (int bidx = 0; bidx < blocks; ++bidx) {
        for (int wid = 0; wid < WPB; ++wid) {
            const int row0 = (bidx * WPB + wid) * R;
            if (row0 >= N) continue;
            const uint8_t* wr[R];
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                wr[r] = W + (size_t)rr * rb;
            }
            std::array<std::array<std::array<float, kWarp>, NC>, R> acc{};
            for (int lane = 0; lane < kWarp; ++lane) {
                const int bl = lane >> 1;
                const int hf = lane & 1;
                for (int b0 = 0; b0 < nb; b0 += 16) {
                    const int b = b0 + bl;
                    if (b < nb) {
                        uint32_t w0[R], w1[R], w2[R], w3[R];
                        float dw[R];
                        for (int r = 0; r < R; ++r) {
                            const uint8_t* p = wr[r] + (size_t)34 * b;
                            dw[r] = ld_f16_f32(p);
                            const uint8_t* q = p + 2 + 16 * hf;
                            w0[r] = ld_u32_a2(q + 0);
                            w1[r] = ld_u32_a2(q + 4);
                            w2[r] = ld_u32_a2(q + 8);
                            w3[r] = ld_u32_a2(q + 12);
                        }
                        for (int j = 0; j < NC; ++j) {
                            if (j < M) {
                                const uint8_t* xc = act_img + (size_t)j * cs;
                                const float da = ld_f32(xc + K + 4 * b);
                                const Int4 a4 = ld_int4(xc + 32 * b + 16 * hf);
                                for (int r = 0; r < R; ++r) {
                                    int isum = dp4a_s8((int)w0[r], a4.x, 0);
                                    isum = dp4a_s8((int)w1[r], a4.y, isum);
                                    isum = dp4a_s8((int)w2[r], a4.z, isum);
                                    isum = dp4a_s8((int)w3[r], a4.w, isum);
                                    acc[(size_t)r][(size_t)j][(size_t)lane] =
                                        std::fmaf((float)isum, dw[r] * da, acc[(size_t)r][(size_t)j][(size_t)lane]);
                                }
                            }
                        }
                    }
                }
            }
            for (int r = 0; r < R; ++r) {
                for (int j = 0; j < NC; ++j) {
                    if (j < M) warp_sum_ref(acc[(size_t)r][(size_t)j]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row < N) {
                    for (int j = 0; j < NC; ++j) {
                        if (j < M) {
                            if constexpr (sizeof(OutT) == 4) {
                                C[(size_t)j * (size_t)ldc + (size_t)row] = acc[(size_t)r][(size_t)j][0];
                            } else {
                                C[(size_t)j * (size_t)ldc + (size_t)row] = f32_to_bf16_bits(acc[(size_t)r][(size_t)j][0]);
                            }
                        }
                    }
                }
            }
        }
    }
}

// Execute k_kquant_gemv_q8_0_packed<NC, R, OutT, WPB> using strictly aligned 32-bit dword loads.
template <int NC, int R, typename OutT, int WPB>
bool run_packed_gemv(const uint8_t* qs, const uint16_t* dpl, const uint8_t* act_img, OutT* C,
                     int M, int N, int K, size_t cs, int out_stride) {
    if ((reinterpret_cast<uintptr_t>(qs) & 3u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(dpl) & 1u) != 0u) return false;
    const int nb = K >> 5;
    const size_t row_qs = (size_t)K;
    const size_t row_d = (size_t)nb;
    const int ldc = (out_stride > 0) ? out_stride : N;
    const int blocks = (N + WPB * R - 1) / (WPB * R);
    for (int bidx = 0; bidx < blocks; ++bidx) {
        for (int wid = 0; wid < WPB; ++wid) {
            const int row0 = (bidx * WPB + wid) * R;
            if (row0 >= N) continue;
            const uint8_t* qr[R];
            const uint16_t* dr[R];
            for (int r = 0; r < R; ++r) {
                const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
                qr[r] = qs + (size_t)rr * row_qs;
                dr[r] = dpl + (size_t)rr * row_d;
            }
            std::array<std::array<std::array<float, kWarp>, NC>, R> acc{};
            for (int lane = 0; lane < kWarp; ++lane) {
                const int bl = lane >> 1;
                const int hf = lane & 1;
                for (int b0 = 0; b0 < nb; b0 += 16) {
                    const int b = b0 + bl;
                    if (b < nb) {
                        uint32_t w0[R], w1[R], w2[R], w3[R];
                        float dw[R];
                        for (int r = 0; r < R; ++r) {
                            dw[r] = f16_to_f32(dr[r][b]);
                            const uint8_t* q_bytes = qr[r] + (size_t)32 * b + 16 * hf;
                            if ((reinterpret_cast<uintptr_t>(q_bytes) & 15u) != 0u) return false;
                            const uint32_t* q = reinterpret_cast<const uint32_t*>(q_bytes);
                            w0[r] = ld_u32_aligned(q + 0);
                            w1[r] = ld_u32_aligned(q + 1);
                            w2[r] = ld_u32_aligned(q + 2);
                            w3[r] = ld_u32_aligned(q + 3);
                        }
                        for (int j = 0; j < NC; ++j) {
                            if (j < M) {
                                const uint8_t* xc = act_img + (size_t)j * cs;
                                const float da = ld_f32(xc + K + 4 * b);
                                const Int4 a4 = ld_int4(xc + 32 * b + 16 * hf);
                                for (int r = 0; r < R; ++r) {
                                    int isum = dp4a_s8((int)w0[r], a4.x, 0);
                                    isum = dp4a_s8((int)w1[r], a4.y, isum);
                                    isum = dp4a_s8((int)w2[r], a4.z, isum);
                                    isum = dp4a_s8((int)w3[r], a4.w, isum);
                                    acc[(size_t)r][(size_t)j][(size_t)lane] =
                                        std::fmaf((float)isum, dw[r] * da, acc[(size_t)r][(size_t)j][(size_t)lane]);
                                }
                            }
                        }
                    }
                }
            }
            for (int r = 0; r < R; ++r) {
                for (int j = 0; j < NC; ++j) {
                    if (j < M) warp_sum_packed(acc[(size_t)r][(size_t)j]);
                }
            }
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row < N) {
                    for (int j = 0; j < NC; ++j) {
                        if (j < M) {
                            if constexpr (sizeof(OutT) == 4) {
                                C[(size_t)j * (size_t)ldc + (size_t)row] = acc[(size_t)r][(size_t)j][0];
                            } else {
                                C[(size_t)j * (size_t)ldc + (size_t)row] = f32_to_bf16_bits(acc[(size_t)r][(size_t)j][0]);
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}

uint32_t lcg(uint32_t& s) noexcept {
    s = s * 1664525u + 1013904223u;
    return s;
}

uint16_t rand_f16_finite(uint32_t& s, bool allow_subnormal) noexcept {
    const uint32_t r = lcg(s);
    const uint16_t sign = (uint16_t)((r & 1u) << 15);
    const uint32_t mode = (r >> 1) & 15u;
    if (mode == 0) return sign; // +0 or -0
    if (allow_subnormal && mode == 1) {
        return (uint16_t)(sign | (uint16_t)(1u + ((r >> 5) & 0x03FFu)));
    }
    // Keep exponent in a safe finite range so products stay finite and test rounding diversity.
    const uint16_t exp = (uint16_t)(8u + ((r >> 5) % 13u));
    const uint16_t mant = (uint16_t)((r >> 12) & 0x03FFu);
    return (uint16_t)(sign | (exp << 10) | mant);
}

void fill_q8_0_gguf(uint8_t* dst, int N, int K, uint32_t& seed, bool stress_order) {
    const int nb = K >> 5;
    for (int row = 0; row < N; ++row) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = dst + ((size_t)row * (size_t)nb + (size_t)b) * 34u;
            uint16_t dh = rand_f16_finite(seed, true);
            if (stress_order && row == 0) {
                // Plant alternating huge/tiny cancellation values across lanes to catch warp_sum reordering.
                if (b == 0) dh = 0x5C00u;      // +256.0
                else if (b == 1) dh = 0x3C00u; // +1.0
                else if (b == 2) dh = 0x1C00u; // +2^-8
                else if (b == 8) dh = 0xDC00u; // -256.0
                else if (b == 9) dh = 0x2400u; // +2^-6
                else if (b == 10) dh = 0x5400u; // +64.0
                else if (b == 11) dh = 0xD400u; // -64.0
                else dh = 0x3C00u;
            }
            std::memcpy(p, &dh, sizeof(dh));
            for (int k = 0; k < 32; ++k) {
                int8_t q = 0;
                if (stress_order && row == 0) {
                    q = (int8_t)((b & 1) ? 1 : 127);
                } else {
                    const uint32_t r = lcg(seed);
                    if ((r & 31u) == 0u) q = -128;
                    else if ((r & 31u) == 1u) q = 127;
                    else q = static_cast<int8_t>((int)(r % 256u) - 128);
                }
                p[2 + k] = static_cast<uint8_t>(q);
            }
        }
    }
}

void fill_act_img(uint8_t* dst, int M, int K, size_t cs, uint32_t& seed, bool stress_order) {
    const int nb = K >> 5;
    for (int j = 0; j < M; ++j) {
        uint8_t* xc = dst + (size_t)j * cs;
        for (int b = 0; b < nb; ++b) {
            float da = 0.0f;
            if (stress_order) {
                if (b == 0) da = 1.0f;
                else if (b == 1) da = 1.0f / 16777216.0f;
                else if (b == 2) da = 1.0f / 65536.0f;
                else if (b == 8) da = 1.0f;
                else if (b == 9) da = 1.0f / 8388608.0f;
                else if (b == 10) da = 1.0f / 3.0f;
                else if (b == 11) da = 1.0f / 7.0f;
                else da = 1.0f / 127.0f;
            } else {
                const int32_t s = (int32_t)(lcg(seed) % 2001u) - 1000;
                da = (float)s * (1.0f / 10000.0f);
            }
            std::memcpy(xc + (size_t)K + (size_t)b * 4u, &da, sizeof(da));
            for (int k = 0; k < 32; ++k) {
                int8_t q = stress_order ? (int8_t)1 : (int8_t)((int)(lcg(seed) % 255u) - 127);
                xc[(size_t)b * 32u + (size_t)k] = static_cast<uint8_t>(q);
            }
        }
    }
}

template <int NC, int R, typename OutT, int WPB>
bool check_case(const char* label, int M, int N, int K, int out_stride, uint32_t& seed, bool stress_order) {
    const size_t cs = act_img_col_bytes(K);
    const size_t gguf_bytes = (size_t)N * (size_t)(K >> 5) * 34u;
    const size_t plane_bytes = q8_0_plane_bytes(N, K);
    if (plane_bytes != gguf_bytes) {
        std::fprintf(stderr, "FAIL [plane_size] %s: plane_bytes=%zu != gguf_bytes=%zu\n",
                     label, plane_bytes, gguf_bytes);
        return false;
    }

    AlignedBuf w_gguf(gguf_bytes);
    AlignedBuf w_plane(plane_bytes);
    AlignedBuf act((size_t)M * cs);
    fill_q8_0_gguf(w_gguf.data(), N, K, seed, stress_order);
    fill_act_img(act.data(), M, K, cs, seed, stress_order);
    repack_q8_0_to_planes_host(w_gguf.data(), w_plane.data(), N, K);

    const uint8_t* qs = w_plane.data();
    const uint16_t* dpl = reinterpret_cast<const uint16_t*>(qs + q8_0_plane_qs_bytes(N, K));

    const int ldc = (out_stride > 0) ? out_stride : N;
    const OutT sentinel = []() constexpr {
        if constexpr (sizeof(OutT) == 4) return std::numeric_limits<float>::quiet_NaN();
        else return (uint16_t)0xBEEFu;
    }();
    std::vector<OutT> out_ref((size_t)M * (size_t)ldc, sentinel);
    std::vector<OutT> out_got((size_t)M * (size_t)ldc, sentinel);

    run_ref_gemv<NC, R, OutT, WPB>(w_gguf.data(), act.data(), out_ref.data(), M, N, K, cs, out_stride);
    if (!run_packed_gemv<NC, R, OutT, WPB>(qs, dpl, act.data(), out_got.data(), M, N, K, cs, out_stride)) {
        std::fprintf(stderr, "FAIL [alignment] %s: packed plane pointer misalignment detected\n", label);
        return false;
    }

    for (size_t i = 0; i < out_ref.size(); ++i) {
        if (std::memcmp(&out_ref[i], &out_got[i], sizeof(OutT)) != 0) {
            const int j = (int)(i / (size_t)ldc);
            const int r = (int)(i % (size_t)ldc);
            if constexpr (sizeof(OutT) == 4) {
                uint32_t rb = 0, gb = 0;
                std::memcpy(&rb, &out_ref[i], 4);
                std::memcpy(&gb, &out_got[i], 4);
                std::fprintf(stderr,
                             "FAIL [0-ULP mismatch] %s (M=%d N=%d K=%d ldc=%d col=%d row=%d): "
                             "ref=%.9g (0x%08x) got=%.9g (0x%08x)\n",
                             label, M, N, K, ldc, j, r, out_ref[i], rb, out_got[i], gb);
            } else {
                std::fprintf(stderr,
                             "FAIL [0-ULP bf16 mismatch] %s (M=%d N=%d K=%d ldc=%d col=%d row=%d): "
                             "ref=0x%04x got=0x%04x\n",
                             label, M, N, K, ldc, j, r, out_ref[i], out_got[i]);
            }
            return false;
        }
    }
    return true;
}

template <int NC>
bool check_nc_all_shapes(uint32_t& seed) {
    constexpr int WPB = (NC == 1) ? 2 : 4;
    const int Ms[] = {NC, (NC > 1) ? (NC - 1) : 1};
    const int Ks[] = {32, 64, 96, 480, 512, 544, 1024};
    for (int M : Ms) {
        for (int K : Ks) {
            if (!check_case<NC, 1, float, WPB>("f32_R1_oddN", M, 9, K, 0, seed, false)) return false;
            if (!check_case<NC, 1, float, WPB>("f32_R1_pad", M, 7, K, 19, seed, false)) return false;
            if (!check_case<NC, 1, uint16_t, WPB>("bf16_R1", M, 9, K, 15, seed, false)) return false;
        }
    }
    // Real dense K=2560 shape with R=2, WPB=4 and N=17 (odd boundary clamp).
    if (!check_case<NC, 2, float, 4>("f32_R2_K2560", NC, 17, 2560, 0, seed, false)) return false;
    if (!check_case<NC, 2, uint16_t, 4>("bf16_R2_K2560", NC, 17, 2560, 0, seed, false)) return false;
    return true;
}

const char* active_negctl_name() noexcept {
#ifdef NEGCTL_SHUFFLED_QS
    return "NEGCTL_SHUFFLED_QS";
#elif defined(NEGCTL_CORRUPT_D_PLANE)
    return "NEGCTL_CORRUPT_D_PLANE";
#elif defined(NEGCTL_SWAP_WARP_SUM)
    return "NEGCTL_SWAP_WARP_SUM";
#elif defined(NEGCTL_BAD_PACK_SIZE)
    return "NEGCTL_BAD_PACK_SIZE";
#else
    return nullptr;
#endif
}

} // namespace

int main() {
    uint32_t seed = 0x12B9CA03u;
    int checks = 0;

    // 1. Direct NC = 1..8 parity sweep across odd N, padded out_stride, partial b0+=16 tails, K=2560.
    const bool ok_nc =
        check_nc_all_shapes<1>(seed) &&
        check_nc_all_shapes<2>(seed) &&
        check_nc_all_shapes<3>(seed) &&
        check_nc_all_shapes<4>(seed) &&
        check_nc_all_shapes<5>(seed) &&
        check_nc_all_shapes<6>(seed) &&
        check_nc_all_shapes<7>(seed) &&
        check_nc_all_shapes<8>(seed);
    if (!ok_nc) {
        if (const char* nc = active_negctl_name()) {
            std::fprintf(stderr, "NEGCTL_CAUGHT %s\n", nc);
        }
        return 1;
    }
    checks += 8;

    // 2. Exact launch_kquant_gemv_q8_0_packed dispatch buckets for M=1..8 (including N=1024 R=2 boundary).
    const bool ok_buckets =
        check_case<1, 1, float, 2>("bucket_M1_Nlt1024_f32", 1, 1, 512, 0, seed, false) &&
        check_case<1, 1, float, 2>("bucket_M1_N3_f32", 1, 3, 96, 0, seed, false) &&
        check_case<1, 2, float, 4>("bucket_M1_N1024_f32", 1, 1024, 512, 0, seed, false) &&
        check_case<1, 2, uint16_t, 4>("bucket_M1_N1025_bf16", 1, 1025, 512, 0, seed, false) &&
        check_case<4, 1, float, 4>("bucket_M2_NC4_f32", 2, 13, 544, 0, seed, false) &&
        check_case<4, 1, uint16_t, 4>("bucket_M3_NC4_bf16", 3, 13, 544, 0, seed, false) &&
        check_case<4, 1, float, 4>("bucket_M4_NC4_f32", 4, 13, 544, 21, seed, false) &&
        check_case<6, 1, float, 4>("bucket_M5_NC6_f32", 5, 11, 544, 0, seed, false) &&
        check_case<6, 1, uint16_t, 4>("bucket_M6_NC6_bf16", 6, 11, 544, 17, seed, false) &&
        check_case<8, 1, float, 4>("bucket_M7_NC8_f32", 7, 11, 544, 0, seed, false) &&
        check_case<8, 1, uint16_t, 4>("bucket_M8_NC8_bf16", 8, 11, 544, 19, seed, false);
    if (!ok_buckets) {
        if (const char* nc = active_negctl_name()) {
            std::fprintf(stderr, "NEGCTL_CAUGHT %s\n", nc);
        }
        return 1;
    }
    checks += 11;

    // 3. Non-associative cancellation stress case targeting kq_warp_sum butterfly ordering (16,8,4,2,1).
    const bool ok_stress =
        check_case<1, 1, float, 2>("stress_warp_sum_order_M1", 1, 2, 512, 0, seed, true) &&
        check_case<8, 1, float, 4>("stress_warp_sum_order_M8", 8, 2, 512, 0, seed, true);
    if (!ok_stress) {
        if (const char* nc = active_negctl_name()) {
            std::fprintf(stderr, "NEGCTL_CAUGHT %s\n", nc);
        }
        return 1;
    }
    checks += 2;

    if (const char* nc = active_negctl_name()) {
        std::fprintf(stderr, "FAIL: planted negative control %s unexpectedly PASSED!\n", nc);
        return 2;
    }

    std::printf("PASS test_nc_q8_plane_repack_0ulp: %d/%d groups 0-ULP bit-exact (ncols 1..8, f32+bf16, aligned dword loads)\n",
                checks, checks);
    return 0;
}
