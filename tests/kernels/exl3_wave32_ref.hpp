// tests/kernels/exl3_wave32_ref.hpp - host-only independent reference and Wave32 arithmetic model for card 54aa90.
//
// Two implementations, deliberately not sharing the lane-fragment path:
//   * ref_*: scalar, float64, decodes each trellis step from the bit-stream definition and applies
//            y = H(H(x * suh) W') * svh directly (the exllamav3 format definition).
//   * wave32_model_*: emulates the Wave32 kernel's arithmetic: 32-lane fragment decode (header lane_frag_full),
//            FP16 activation rotation, FP16x2 accumulation widened to F32 every 128 inputs, xor1/xor2 quartet
//            reduction, then FP32 output rotation and svh.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "strata/kernels/exl3_wave32.hpp"

namespace exl3_w32_test {

using namespace strata::kernels::exl3_w32;

inline float fadd(float a, float b) { return a + b; }
inline float fmul(float a, float b) { return a * b; }
inline uint16_t f16_bits_from_f32(float f) { return strata::kernels::f16_from_f32(f); }
inline float f32_from_bits(uint16_t h) { return strata::kernels::f32_from_f16(h); }

// ---------------------------------------------------------------- independent scalar reference (float64)
inline uint16_t ref_step_state(const uint32_t* w, int k2, int step) {
    const int nw = tile_words(k2);
    int e;
    if ((k2 & 1) == 0) {
        e = (step + 1) * (k2 / 2);
    } else {
        const int ka = k2 / 2;
        e = ((step + 1) / 2) * k2 + ((step % 2) == 0 ? ka : 0);
    }
    const int total_bits = 256 * k2 / 2;
    e %= total_bits;
    if (e == 0) e = total_bits;
    const int hi = (e - 1) / 32;
    const int lo = (hi + nw - 1) % nw;
    const int hiw = hi % nw;
    const int sh = (hiw + 1) * 32 - e;
    const uint64_t pair = (static_cast<uint64_t>(w[lo]) << 32) | static_cast<uint64_t>(w[hiw]);
    return static_cast<uint16_t>((pair >> sh) & 0xffffu);
}

inline void ref_step_rowcol(int step, int& r, int& c) {
    r = (step / 8 % 4) * 2 + (step & 1) + 8 * ((step / 2) & 1);
    c = step / 32 + 8 * ((step / 4) & 1);
}

inline void ref_tile_values(const uint32_t* w, int k2, int cb, uint16_t* tile_bits /* 256 row-major */) {
    for (int p = 0; p < 256; ++p) {
        const uint16_t st = ref_step_state(w, k2, p);
        uint16_t lo = 0, hi = 0;
        decode_pair_bits(cb, st, 0, lo, hi);
        int r, c;
        ref_step_rowcol(p, r, c);
        tile_bits[r * 16 + c] = lo;
    }
}

inline void fwht128(std::vector<double>& v, size_t off) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double a = v[off + j], b = v[off + j + h];
                v[off + j] = a + b;
                v[off + j + h] = a - b;
            }
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[off + i] *= s;
}

inline std::vector<double> ref_apply(const std::vector<uint32_t>& tr, const std::vector<uint16_t>& suh,
                                     const std::vector<uint16_t>& svh, int k, int n, int k2, int cb,
                                     const std::vector<float>& x, int ld = 0) {
    const int nt = ld != 0 ? ld : n / 16;
    const int nw = tile_words(k2);
    std::vector<double> xh(k);
    for (int i = 0; i < k; ++i) xh[i] = static_cast<double>(x[i]) * f32_from_bits(suh[i]);
    for (int b = 0; b < k; b += 128) fwht128(xh, b);
    std::vector<double> y(n, 0.0);
    for (int ks = 0; ks < k / 16; ++ks) {
        for (int tc = 0; tc < n / 16; ++tc) {
            const uint32_t* tile = tr.data() + ((size_t) ks * nt + tc) * nw;
            uint16_t bits[256];
            ref_tile_values(tile, k2, cb, bits);
            for (int r = 0; r < 16; ++r) {
                const double xv = xh[ks * 16 + r];
                for (int c = 0; c < 16; ++c)
                    y[tc * 16 + c] += xv * f32_from_bits(bits[r * 16 + c]);
            }
        }
    }
    for (int b = 0; b < n; b += 128) fwht128(y, b);
    for (int c = 0; c < n; ++c) y[c] *= f32_from_bits(svh[c]);
    return y;
}

// ---------------------------------------------------------------- Wave32 arithmetic model (matches the kernel)
// 128-vector held 4 values per lane; applies had128_dev's pre-butterfly, xor masks 1,2,4,8,16, and kHad scale.
inline void had128_all_lanes(float* vals) {
    float cur[128];
    for (int i = 0; i < 128; ++i) cur[i] = vals[i];
    for (int lane = 0; lane < 32; ++lane) {
        float v[4];
        for (int i = 0; i < 4; ++i) v[i] = cur[lane * 4 + i];
        const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
        v[0] = s0 + s1;
        v[1] = d0 + d1;
        v[2] = s0 - s1;
        v[3] = d0 - d1;
        for (int i = 0; i < 4; ++i) cur[lane * 4 + i] = v[i];
    }
    for (int m = 1; m < 32; m <<= 1) {
        float nxt[128];
        for (int lane = 0; lane < 32; ++lane) {
            const int partner = lane ^ m;
            for (int i = 0; i < 4; ++i) {
                const float self = cur[lane * 4 + i];
                const float o = cur[partner * 4 + i];
                nxt[lane * 4 + i] = (lane & m) ? o - self : self + o;
            }
        }
        for (int i = 0; i < 128; ++i) cur[i] = nxt[i];
    }
    for (int i = 0; i < 128; ++i) vals[i] = cur[i] * kHad;
}

inline void h2_fma_dev(uint32_t w_bits, uint32_t x_bits, uint16_t& acc_lo, uint16_t& acc_hi) {
    const uint16_t w_lo = static_cast<uint16_t>(w_bits & 0xffffu);
    const uint16_t w_hi = static_cast<uint16_t>(w_bits >> 16);
    const uint16_t x_lo = static_cast<uint16_t>(x_bits & 0xffffu);
    const uint16_t x_hi = static_cast<uint16_t>(x_bits >> 16);
    acc_lo = f16_fma_bits(w_lo, x_lo, acc_lo);
    acc_hi = f16_fma_bits(w_hi, x_hi, acc_hi);
}

template <int K, int CB>
inline std::vector<float> wave32_model_gemv_t(const std::vector<uint32_t>& tr,
                                              const std::vector<uint16_t>& suh,
                                              const std::vector<uint16_t>& svh, int k, int n,
                                              const std::vector<float>& x, int T, float alpha,
                                              const float* bias,
                                              const std::vector<uint16_t>* xhat_in, int ld) {
    const int nt = ld != 0 ? ld : n / 16;
    const int nw = tile_words(2 * K);
    std::vector<float> out(static_cast<size_t>(T) * n, 0.0f);

    // Rotate all T tokens' inputs (or take pre-rotated xhat) per 128 chunk.
    std::vector<std::vector<uint16_t>> xhat(static_cast<size_t>(T), std::vector<uint16_t>(k));
    for (int tok = 0; tok < T; ++tok) {
        for (int k0 = 0; k0 < k; k0 += 128) {
            if (xhat_in != nullptr) {
                for (int i = 0; i < 128; ++i) xhat[tok][k0 + i] = (*xhat_in)[(size_t) tok * k + k0 + i];
            } else {
                float v[128];
                for (int lane = 0; lane < 32; ++lane)
                    for (int i = 0; i < 4; ++i) {
                        const int idx = k0 + lane * 4 + i;
                        v[lane * 4 + i] = fmul(x[(size_t) tok * k + idx], f32_from_bits(suh[idx]));
                    }
                had128_all_lanes(v);
                for (int i = 0; i < 128; ++i) xhat[tok][k0 + i] = f16_bits_from_f32(v[i]);
            }
        }
    }

    for (int tok = 0; tok < T; ++tok) {
        for (int band = 0; band < n / 128; ++band) {
            float raw[128];
            for (int i = 0; i < 128; ++i) raw[i] = 0.0f;
            for (int warp = 0; warp < 8; ++warp) {
                const int tc = band * 8 + warp;
                uint16_t ha0[32], ha1[32], hb0[32], hb1[32];
                float fa[32], fb[32];
                for (int lane = 0; lane < 32; ++lane) {
                    ha0[lane] = ha1[lane] = hb0[lane] = hb1[lane] = 0;
                    fa[lane] = fb[lane] = 0.0f;
                }
                for (int k0 = 0; k0 < k; k0 += 128) {
                    for (int s = 0; s < 8; ++s) {
                        const int ks = k0 / 16 + s;
                        const uint32_t* tile = tr.data() + ((size_t) ks * nt + tc) * nw;
                        const uint16_t* xh = xhat[tok].data() + k0 + s * 16;
                        for (int lane = 0; lane < 32; ++lane) {
                            uint32_t f[4];
                            lane_frag_full<K, CB>(tile, lane, f);
                            const int t4 = lane & 3;
                            // pair index in xh (uint16 pairs): rows 2*t4, 2*t4+1 -> pair t4; rows 8+ -> pair t4+4
                            const uint32_t x0 = static_cast<uint32_t>(xh[2 * t4]) |
                                                (static_cast<uint32_t>(xh[2 * t4 + 1]) << 16);
                            const uint32_t x8 = static_cast<uint32_t>(xh[8 + 2 * t4]) |
                                                (static_cast<uint32_t>(xh[9 + 2 * t4]) << 16);
                            h2_fma_dev(f[0], x0, ha0[lane], ha1[lane]);
                            h2_fma_dev(f[1], x8, ha0[lane], ha1[lane]);
                            h2_fma_dev(f[2], x0, hb0[lane], hb1[lane]);
                            h2_fma_dev(f[3], x8, hb0[lane], hb1[lane]);
                        }
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        fa[lane] = fadd(fa[lane], fadd(f32_from_bits(ha0[lane]), f32_from_bits(ha1[lane])));
                        fb[lane] = fadd(fb[lane], fadd(f32_from_bits(hb0[lane]), f32_from_bits(hb1[lane])));
                        ha0[lane] = ha1[lane] = hb0[lane] = hb1[lane] = 0;
                    }
                }
                for (int g = 0; g < 8; ++g) {
                    float sa[4], sb[4];
                    for (int t4 = 0; t4 < 4; ++t4) {
                        sa[t4] = fa[g * 4 + t4];
                        sb[t4] = fb[g * 4 + t4];
                    }
                    raw[warp * 16 + g] = fadd(fadd(sa[0], sa[1]), fadd(sa[2], sa[3]));
                    raw[warp * 16 + g + 8] = fadd(fadd(sb[0], sb[1]), fadd(sb[2], sb[3]));
                }
            }
            had128_all_lanes(raw);
            for (int i = 0; i < 128; ++i) {
                const int c = band * 128 + i;
                const float b = bias != nullptr ? bias[c] : 0.0f;
                out[(size_t) tok * n + c] =
                    std::fma(fmul(alpha, raw[i]), f32_from_bits(svh[c]), b);
            }
        }
    }
    return out;
}

template <int K>
inline std::vector<float> wave32_model_gemv_k(const std::vector<uint32_t>& tr,
                                              const std::vector<uint16_t>& suh,
                                              const std::vector<uint16_t>& svh, int k, int n, int cb,
                                              const std::vector<float>& x, int T, float alpha,
                                              const float* bias,
                                              const std::vector<uint16_t>* xhat_in, int ld) {
    switch (cb) {
        case 0: return wave32_model_gemv_t<K, 0>(tr, suh, svh, k, n, x, T, alpha, bias, xhat_in, ld);
        case 1: return wave32_model_gemv_t<K, 1>(tr, suh, svh, k, n, x, T, alpha, bias, xhat_in, ld);
        case 2: return wave32_model_gemv_t<K, 2>(tr, suh, svh, k, n, x, T, alpha, bias, xhat_in, ld);
        default: return {};
    }
}

inline std::vector<float> wave32_model_gemv(const std::vector<uint32_t>& tr, const std::vector<uint16_t>& suh,
                                            const std::vector<uint16_t>& svh, int k, int n, int k2, int cb,
                                            const std::vector<float>& x, int T, float alpha = 1.0f,
                                            const float* bias = nullptr,
                                            const std::vector<uint16_t>* xhat_in = nullptr, int ld = 0) {
    switch (k2 / 2) {
        case 1: return wave32_model_gemv_k<1>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        case 2: return wave32_model_gemv_k<2>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        case 3: return wave32_model_gemv_k<3>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        case 4: return wave32_model_gemv_k<4>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        case 5: return wave32_model_gemv_k<5>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        case 6: return wave32_model_gemv_k<6>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        case 7: return wave32_model_gemv_k<7>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        case 8: return wave32_model_gemv_k<8>(tr, suh, svh, k, n, cb, x, T, alpha, bias, xhat_in, ld);
        default: return {};
    }
}

}  // namespace exl3_w32_test
