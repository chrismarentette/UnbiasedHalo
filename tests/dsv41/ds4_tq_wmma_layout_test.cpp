// tests/dsv41/ds4_tq_wmma_layout_test.cpp - host unit test for the trellis-expert GEMV's WMMA lane layout
// (include/strata/dsv41/ds4_tq_wmma_layout.hpp).  No GPU, no model: pure layout / hi-lo-split logic plus a full
// 32-lane wavefront simulation of BOTH the gfx12 (hv8, 8 * hi + q) and the gfx11 (h16v, 2 * q + hi) trellis GEMV
// WMMA lane mappings, proving 0-ULP bitwise identity between the gfx11 WMMA, the gfx12 WMMA, and the reference
// dot product.  Included directly (NO shadow copies of the header).
//
// The simulation models the device's arithmetic exactly: the activation hi + residual lo F16 split (the device's
// `(_Float16) v` / `(_Float16) (v - (float) h)`), the F16 x F16 products (exact in F32), and the F32 sums in the
// device's fixed order (the hi WMMA then the lo WMMA per k-step, the steps then the blocks in order), so the
// reference dot product and both lane mappings agree bitwise.
//
// Planted negative controls (compile with -D to prove the test goes RED):
//   -DSTRATA_NEGCTL_TQ_DROW      : tq_wmma_d_row returns the gfx12 mapping (8 * hi + q) on gfx11 too -> the
//                                  gfx11 D-row placement / rearrangement checks MUST fail.
//   -DSTRATA_NEGCTL_TQ_HALF_SWAP : tq_wmma_k_index_gfx11 swaps the fragment's two 8-half K packs -> the
//                                  fragment / product checks MUST fail.
#include "strata/dsv41/ds4_tq_wmma_layout.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#define CHECK(expr)                                                                             \
    do {                                                                                        \
        if (!(expr)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);               \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace {

using namespace strata::ds4::gguf::iq::tq;

bool bits_equal(float a, float b) {
    std::uint32_t ua = 0, ub = 0;
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// ---------------------------------------------------------------- the deterministic inputs
// Entries 0..15 x K values of activations and rows 0..15 x K values of weights, over nblk blocks of 128 k.  The
// activations mix exactly-F16 values (lo = 0) with values needing the lo residual (so the hi + lo split is
// exercised); the weights are exact F16 values (the trellis codebook's).
constexpr int kEnt = 16, kRows = 16, kBlkK = 128, kSteps = 8;   // 8 k-steps of 16 per block
constexpr int kNblk = 2;

float act_val(int m, int k) {   // the activation of entry m at k (a deterministic, non-trivial mix)
    const int i = m * 131 + k * 17;
    if ((i & 3) == 0) return (float) ((i % 19) - 9);   // exact in F16 (lo = 0)
    return (float) ((i % 251) - 125) * 0.1f;   // 0.1 is not F16-exact: needs the lo residual
}
float wgt_val(int n, int k) {   // the weight of row n at k (exact F16, as the trellis codebook's)
    const int i = n * 97 + k * 29;
    return (float) ((i % 61) - 30) * 0.125f;   // multiples of 2^-3: exact in F16
}

// the device's hi + lo split, as the header's reference helper models it
void split_of(float v, float& hi, float& lo) { tq_wmma_hi_lo_split(v, hi, lo); }

// ---------------------------------------------------------------- 1. the D-row mappings
void test_d_row() {
    // gfx11: D row 2 * q + hi; gfx12: 8 * hi + q - both bijective over rows 0..15 (each (hi, q) at a fixed
    // column lane % 16 hits a distinct row; across the two halves every row is hit exactly once)
    bool seen11[16] = {false}, seen12[16] = {false};
    for (int hi = 0; hi < 2; ++hi) {
        for (int q = 0; q < 8; ++q) {
            const int r11 = tq_wmma_d_row(true, hi, q), r12 = tq_wmma_d_row(false, hi, q);
            CHECK(r11 == 2 * q + hi && r11 >= 0 && r11 < 16);
            CHECK(r12 == 8 * hi + q && r12 >= 0 && r12 < 16);
            CHECK(!seen11[r11] && !seen12[r12]);
            seen11[r11] = seen12[r12] = true;
        }
    }
    for (int r = 0; r < 16; ++r) CHECK(seen11[r] && seen12[r]);   // every row hit exactly once
    // the exact lane equations of the proven kernels (ds4_gguf.cu's set_wmma_row / rdna_wmma.hpp's wmma_row)
    CHECK(tq_wmma_d_row(true, 0, 0) == 0 && tq_wmma_d_row(true, 1, 0) == 1 && tq_wmma_d_row(true, 0, 7) == 14 &&
          tq_wmma_d_row(true, 1, 7) == 15);
    CHECK(tq_wmma_d_row(false, 0, 0) == 0 && tq_wmma_d_row(false, 1, 0) == 8 && tq_wmma_d_row(false, 0, 7) == 7 &&
          tq_wmma_d_row(false, 1, 7) == 15);
}

// ---------------------------------------------------------------- 2. the gfx11 fragment K packs
void test_k_index() {
    // both half-warps hold the row's / column's whole 16 K values, packed as two 8-half K packs (elements
    // 0..7 = K 0..7, 8..15 = K 8..15) - the mapping is the same for every row / column of the fragment
    for (int l16 = 0; l16 < 16; ++l16) {
        for (int step = 0; step < 16; ++step) {
            const int k = tq_wmma_k_index_gfx11(l16, step);
            CHECK(k == step && k >= 0 && k < 16);
            CHECK(k < 8 ? step < 8 : step >= 8);   // the two 8-half K packs, in order
        }
    }
}

// ---------------------------------------------------------------- 3. the hi + lo split
void test_hi_lo_split() {
    // the header's reference models the device's `(_Float16) v` / `(_Float16) (v - (float) h)` split exactly
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 65504.0f, 65520.0f, 1e-3f, -1e-3f, 3.14159265f,
                          -2.71828183f, 123.456f, -0.0009765625f, 2.0e-4f, 1.0f / 8192.0f, 65536.0f, 1e30f};
    for (float v : vals) {
        float hi, lo;
        split_of(v, hi, lo);
        const _Float16 h = (_Float16) v;   // the device's conversion
        CHECK(bits_equal(hi, (float) h));
        CHECK(bits_equal(lo, (float) (_Float16) (v - (float) h)));
        // hi + lo reproduces v to ~2^-22 relative when the residual stays in the F16 normal range (the WMMA
        // sums the hi and lo products separately in F32); a subnormal residual carries fewer bits, so the
        // reconstruction bound only applies there
        const float resid = std::fabs(v - hi);
        if (std::isfinite(v) && resid >= 0.00006103515625f) {   // 2^-14: the F16 minimum normal
            const float sum = hi + lo;
            const float err = std::fabs((sum - v) / v);
            CHECK(!(err > 0.000001f));   // ~2^-20, comfortably inside the ~2^-22 design point
        }
    }
    // a dense sweep over the exponent range (normals, subnormals, the rounding boundaries)
    for (int e = 0; e < 256; ++e) {
        for (std::uint32_t m = 0; m < 0x800000u; m += 0x37f1bdu) {
            const float v = __builtin_bit_cast(float, ((std::uint32_t) e << 23) | m);
            if (std::isnan(v) || std::isinf(v)) continue;
            float hi, lo;
            split_of(v, hi, lo);
            const _Float16 h = (_Float16) v;
            CHECK(bits_equal(hi, (float) h));
            CHECK(bits_equal(lo, (float) (_Float16) (v - (float) h)));
        }
    }
}

// ---------------------------------------------------------------- 4. the full 32-lane wavefront simulation
// One WMMA k-step's product for (entry m, weight row n): the hi then lo WMMA per step, the F16 x F16 products
// exact in F32, the sums in the device's fixed order.
float step_product(int m, int n, int b, int ks) {
    float p_hi = 0.0f, p_lo = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const int k = b * kBlkK + 16 * ks + j;
        float hi, lo;
        split_of(act_val(m, k), hi, lo);
        const float w = wgt_val(n, k);
        p_hi += hi * w;   // the hi WMMA's F32 sum, in order
        p_lo += lo * w;   // the lo WMMA's F32 sum, in order
    }
    return p_hi + p_lo;   // the hi WMMA then the lo WMMA, accumulated in F32
}

// the reference dot product: D[entry][row] = sum over the blocks and k-steps of the step products (the same
// fixed F32 order as the device's WMMA path)
void reference_dot(float D[16][16]) {
    for (int m = 0; m < kEnt; ++m)
        for (int n = 0; n < kRows; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < kNblk; ++b)
                for (int ks = 0; ks < kSteps; ++ks) acc += step_product(m, n, b, ks);
            D[m][n] = acc;
        }
}

// the gfx11 simulation: every lane runs the two WMMA halves per k-step over its D entries and reads them back
// into the caller's layout with the epilogue's partner exchange.  tot[l][q] holds D[2 * q + hi][l % 16] after
// the blocks.  (The B fragment - the row's 16 weights of the k-step - is decoded by the owning half-warp and
// fetched by the other with the xor-16 exchange; both half-warps hold the same row, so the exchange carries
// the same weights - modelled here by the row's weights directly.)
void sim_gfx11(float out[32][8]) {
    float tot[32][8];
    for (int l = 0; l < 32; ++l)
        for (int q = 0; q < 8; ++q) tot[l][q] = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const int r = l & 15, kg = l >> 4, l16 = r;
        for (int b = 0; b < kNblk; ++b) {
            for (int ks = 0; ks < kSteps; ++ks) {
                // the k-step's 16 fragment elements: element j holds the k value at index
                // tq_wmma_k_index_gfx11(l16, j) within the step (the two 8-half K packs)
                for (int q = 0; q < 8; ++q) {
                    const int m = tq_wmma_d_row(true, kg, q);   // D row 2 * q + hi = the entry this element holds
                    float p_hi = 0.0f, p_lo = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const int k_idx = tq_wmma_k_index_gfx11(l16, j);
                        const int k = b * kBlkK + 16 * ks + k_idx;
                        float hi, lo;
                        split_of(act_val(m, k), hi, lo);   // the A operand: entry m's activation, hi + lo
                        const float w = wgt_val(r, k);     // the B operand: row r's weight of the step
                        p_hi += hi * w;   // the hi WMMA's F32 sum, in order
                        p_lo += lo * w;   // the lo WMMA's F32 sum, in order
                    }
                    tot[l][q] += p_hi + p_lo;   // the hi WMMA then the lo WMMA, accumulated in F32
                }
            }
        }
    }
    // the epilogue: element q of a lane with half hi holds D row 2 * q + hi of column lane % 16, so entry
    // 8 * kg + i of row r sits in element (8 * kg + i) >> 1 of the lane with half (8 * kg + i) & 1 (the
    // partner half-warp when (i & 1) != kg): one xor-16 exchange, then the pick.
    for (int l = 0; l < 32; ++l) {
        const int kg = l >> 4;
        float pt[8];
        for (int q = 0; q < 8; ++q) pt[q] = tot[l ^ 16][q];   // the xor-16 exchange
        for (int i = 0; i < 8; ++i) {
            const int e = 8 * kg + i;
            const int q_src = e >> 1, hi_src = e & 1;
            out[l][i] = (hi_src == kg) ? tot[l][q_src] : pt[q_src];
        }
    }
}

// the gfx12 simulation: the 8-half operands (each lane gives its half of the row's / column's 16 K values),
// the same products, D row 8 * hi + q - which is natively the caller's layout (entry 8 * kg + i at register
// i), so no epilogue exchange.
void sim_gfx12(float out[32][8]) {
    float tot[32][8];
    for (int l = 0; l < 32; ++l)
        for (int q = 0; q < 8; ++q) tot[l][q] = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const int r = l & 15, kg = l >> 4;
        for (int b = 0; b < kNblk; ++b) {
            for (int ks = 0; ks < kSteps; ++ks) {
                for (int q = 0; q < 8; ++q) {
                    const int m = tq_wmma_d_row(false, kg, q);   // D row 8 * hi + q = the entry this element holds
                    float p_hi = 0.0f, p_lo = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const int k = b * kBlkK + 16 * ks + j;
                        float hi, lo;
                        split_of(act_val(m, k), hi, lo);
                        p_hi += hi * wgt_val(r, k);
                        p_lo += lo * wgt_val(r, k);
                    }
                    tot[l][q] += p_hi + p_lo;
                }
            }
        }
    }
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 8; ++i) out[l][i] = tot[l][i];   // natively the caller's layout
}

void test_wavefront_parity() {
    float D[16][16], out11[32][8], out12[32][8];
    reference_dot(D);
    sim_gfx11(out11);
    sim_gfx12(out12);
    // 0-ULP bitwise identity: every (entry, weight row) writes to the exact same destination element on
    // gfx11, gfx12, and the reference - acc_out[l][i] = D[entry 8 * kg + i][row r]
    for (int l = 0; l < 32; ++l) {
        const int r = l & 15, kg = l >> 4;
        for (int i = 0; i < 8; ++i) {
            const int e = 8 * kg + i;
            CHECK(bits_equal(out11[l][i], D[e][r]));   // gfx11 == reference, 0-ULP
            CHECK(bits_equal(out12[l][i], D[e][r]));   // gfx12 == reference, 0-ULP
            CHECK(bits_equal(out11[l][i], out12[l][i]));   // gfx11 == gfx12, 0-ULP
        }
    }
    // the inputs are non-trivial: the products are not all zero and the hi + lo split is exercised (some
    // activations need the lo residual)
    bool any_nonzero = false, any_lo = false;
    for (int m = 0; m < kEnt; ++m)
        for (int n = 0; n < kRows; ++n)
            if (D[m][n] != 0.0f) any_nonzero = true;
    for (int m = 0; m < kEnt; ++m)
        for (int k = 0; k < kNblk * kBlkK; ++k) {
            float hi, lo;
            split_of(act_val(m, k), hi, lo);
            if (lo != 0.0f) any_lo = true;
        }
    CHECK(any_nonzero);
    CHECK(any_lo);
}

}  // namespace

int main() {
    test_d_row();
    test_k_index();
    test_hi_lo_split();
    test_wavefront_parity();
    std::printf("ds4_tq_wmma_layout_test: PASS\n");
    return 0;
}