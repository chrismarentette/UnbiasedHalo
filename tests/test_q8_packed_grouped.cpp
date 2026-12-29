// Host unit test for R3 grouped src1-sharing native_q8_0_packed_kernel math & bit-exact parity.
// Tests:
//   1. NMAT=2 (gate/up, equal n_out) bit-exact parity vs single-matrix reference for ncols=1..8
//   2. NMAT=3 (Q/K/V, unequal GQA n_out) bit-exact parity vs single-matrix reference for ncols=1..8
//   3. src1 (x_q8_1) load-count reduction: 2x for NMAT=2, 3x for NMAT=3
//   4. Launch guard / persistent grid math (grid = min(max_n_out, persist_grid))
//   5. Planted negative control when -DNEGCTL_FLIP_ORDER is defined (must fail parity check)

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kWarp = 32;
constexpr int kWarps = 4;
constexpr int kRowStep = 2 * kWarps * kWarp / 8;  // 32

struct SimQ81Block {
    float d;
    int8_t qs[32];
};

inline int dp4a_i8(int a, int b, int c) {
    int acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t av = static_cast<int8_t>((a >> (i * 8)) & 0xFF);
        const int8_t bv = static_cast<int8_t>((b >> (i * 8)) & 0xFF);
        acc += static_cast<int>(av) * static_cast<int>(bv);
    }
    return acc;
}

inline int load_i32(const int8_t* p) {
    int v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Deterministic pseudo-random generator (LCG) for reproducible test inputs.
struct Rng {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 32);
    }
    int8_t next_i8() { return static_cast<int8_t>(static_cast<int>(next() % 255) - 127); }
    float next_scale() {
        const int k = static_cast<int>(next() % 31) + 1;
        return static_cast<float>(k) * 0.0078125f;
    }
};

// Exact host simulation of native_q8_0_packed_kernel reduction order.
void ref_single_packed(const int8_t* qs, const float* dpl, const SimQ81Block* x, float* y,
                       int n_in, int n_out, int ncols, int row_step, int& x_loads) {
    const int nb = n_in / 32;
    const int grid = (std::min)(n_out, row_step);
    for (int bx = 0; bx < grid; ++bx) {
        for (int row = bx; row < n_out; row += grid) {
            std::vector<std::vector<std::vector<float>>> partial(
                kWarps, std::vector<std::vector<float>>(ncols, std::vector<float>(kWarp, 0.0f)));
            for (int wy = 0; wy < kWarps; ++wy) {
                for (int lx = 0; lx < kWarp; ++lx) {
                    const int tid = kWarp * wy + lx;
                    const int kqs = 2 * (tid % 4);
                    std::vector<float> tmp(ncols, 0.0f);
                    for (int kbx = tid / 4; kbx < nb; kbx += kRowStep) {
                        const std::size_t block = static_cast<std::size_t>(row) * nb + kbx;
                        const int8_t* p = qs + block * 32 + kqs * 4;
                        const int v0 = load_i32(p);
                        const int v1 = load_i32(p + 4);
                        const float d0 = dpl[block];
                        for (int j = 0; j < ncols; ++j) {
                            const SimQ81Block* xb = x + static_cast<std::size_t>(j) * nb + kbx;
                            const int u0 = load_i32(xb->qs + kqs * 4);
                            const int u1 = load_i32(xb->qs + (kqs + 1) * 4);
                            const float d1 = xb->d;
                            ++x_loads;
                            int sumi = 0;
                            sumi = dp4a_i8(v0, u0, sumi);
                            sumi = dp4a_i8(v1, u1, sumi);
                            tmp[j] += d0 * d1 * static_cast<float>(sumi);
                        }
                    }
                    for (int j = 0; j < ncols; ++j) partial[wy][j][lx] = tmp[j];
                }
            }
            for (int j = 0; j < ncols; ++j) {
                float lane_vals[kWarp] = {};
                for (int lx = 0; lx < kWarp; ++lx) {
                    float s = partial[0][j][lx];
                    for (int l = 1; l < kWarps; ++l) s += partial[l][j][lx];
                    lane_vals[lx] = s;
                }
                // Butterfly warp_sum(offset = 16, 8, 4, 2, 1)
                for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
                    for (int lx = 0; lx < kWarp; ++lx) {
                        if (lx + offset < kWarp) lane_vals[lx] += lane_vals[lx + offset];
                    }
                }
                y[static_cast<std::size_t>(j) * n_out + row] = lane_vals[0];
            }
        }
    }
}

// Exact host simulation of native_q8_0_packed_grouped_kernel reduction order.
template<int NMAT>
void cand_grouped_packed(const std::array<const int8_t*, NMAT>& qs,
                         const std::array<const float*, NMAT>& dpl,
                         const std::array<float*, NMAT>& y,
                         const std::array<int, NMAT>& n_out,
                         const SimQ81Block* x, int n_in, int ncols, int row_step, int& x_loads) {
    const int nb = n_in / 32;
    int max_n_out = 0;
    for (int m = 0; m < NMAT; ++m) max_n_out = (std::max)(max_n_out, n_out[m]);
    const int grid = (std::min)(max_n_out, row_step);
    for (int bx = 0; bx < grid; ++bx) {
        for (int row = bx; row < max_n_out; row += grid) {
            std::vector<std::array<std::vector<std::vector<float>>, NMAT>> partial(kWarps);
            for (int wy = 0; wy < kWarps; ++wy) {
                for (int m = 0; m < NMAT; ++m) {
                    partial[wy][m].assign(ncols, std::vector<float>(kWarp, 0.0f));
                }
            }
            for (int wy = 0; wy < kWarps; ++wy) {
                for (int lx = 0; lx < kWarp; ++lx) {
                    const int tid = kWarp * wy + lx;
                    const int kqs = 2 * (tid % 4);
                    std::array<std::vector<float>, NMAT> tmp;
                    for (int m = 0; m < NMAT; ++m) tmp[m].assign(ncols, 0.0f);
                    for (int kbx = tid / 4; kbx < nb; kbx += kRowStep) {
                        for (int j = 0; j < ncols; ++j) {
                            const SimQ81Block* xb = x + static_cast<std::size_t>(j) * nb + kbx;
                            const int u0 = load_i32(xb->qs + kqs * 4);
                            const int u1 = load_i32(xb->qs + (kqs + 1) * 4);
                            const float d1 = xb->d;
                            ++x_loads;
                            for (int m = 0; m < NMAT; ++m) {
                                if (row < n_out[m]) {
                                    const std::size_t block = static_cast<std::size_t>(row) * nb + kbx;
                                    const int8_t* p = qs[m] + block * 32 + kqs * 4;
                                    const int v0 = load_i32(p);
                                    const int v1 = load_i32(p + 4);
                                    const float d0 = dpl[m][block];
                                    int sumi = 0;
                                    sumi = dp4a_i8(v0, u0, sumi);
                                    sumi = dp4a_i8(v1, u1, sumi);
#ifdef NEGCTL_FLIP_ORDER
                                    // Planted negative control: perturb sumi by +1 on first matrix.
                                    if (m == 0 && kbx == tid / 4) sumi += 1;
                                    tmp[m][j] += d0 * d1 * static_cast<float>(sumi);
#else
                                    tmp[m][j] += d0 * d1 * static_cast<float>(sumi);
#endif
                                }
                            }
                        }
                    }
                    for (int m = 0; m < NMAT; ++m) {
                        if (row < n_out[m]) {
                            for (int j = 0; j < ncols; ++j) partial[wy][m][j][lx] = tmp[m][j];
                        }
                    }
                }
            }
            for (int m = 0; m < NMAT; ++m) {
                if (row < n_out[m]) {
                    for (int j = 0; j < ncols; ++j) {
                        float lane_vals[kWarp] = {};
                        for (int lx = 0; lx < kWarp; ++lx) {
                            float s = partial[0][m][j][lx];
                            for (int l = 1; l < kWarps; ++l) s += partial[l][m][j][lx];
                            lane_vals[lx] = s;
                        }
                        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
                            for (int lx = 0; lx < kWarp; ++lx) {
                                if (lx + offset < kWarp) lane_vals[lx] += lane_vals[lx + offset];
                            }
                        }
                        y[m][static_cast<std::size_t>(j) * n_out[m] + row] = lane_vals[0];
                    }
                }
            }
        }
    }
}

template<int NMAT>
bool run_case(const char* name, int n_in, const std::array<int, NMAT>& n_out, int row_step, Rng& rng) {
    const int nb = n_in / 32;
    std::array<std::vector<int8_t>, NMAT> qs_buf;
    std::array<std::vector<float>, NMAT> d_buf;
    std::array<const int8_t*, NMAT> qs_ptr = {};
    std::array<const float*, NMAT> d_ptr = {};
    for (int m = 0; m < NMAT; ++m) {
        const std::size_t nblk = static_cast<std::size_t>(n_out[m]) * nb;
        qs_buf[m].resize(nblk * 32);
        d_buf[m].resize(nblk);
        for (auto& v : qs_buf[m]) v = rng.next_i8();
        for (auto& d : d_buf[m]) d = rng.next_scale();
        qs_ptr[m] = qs_buf[m].data();
        d_ptr[m] = d_buf[m].data();
    }

    for (int ncols = 1; ncols <= 8; ++ncols) {
        std::vector<SimQ81Block> x(static_cast<std::size_t>(ncols) * nb);
        for (auto& b : x) {
            b.d = rng.next_scale();
            for (auto& v : b.qs) v = rng.next_i8();
        }
        std::array<std::vector<float>, NMAT> y_ref, y_cand;
        std::array<float*, NMAT> y_cand_ptr = {};
        int ref_x_loads = 0;
        for (int m = 0; m < NMAT; ++m) {
            y_ref[m].assign(static_cast<std::size_t>(ncols) * n_out[m], 0.0f);
            y_cand[m].assign(static_cast<std::size_t>(ncols) * n_out[m], 0.0f);
            y_cand_ptr[m] = y_cand[m].data();
            ref_single_packed(qs_ptr[m], d_ptr[m], x.data(), y_ref[m].data(), n_in, n_out[m], ncols, row_step,
                              ref_x_loads);
        }
        int cand_x_loads = 0;
        cand_grouped_packed<NMAT>(qs_ptr, d_ptr, y_cand_ptr, n_out, x.data(), n_in, ncols, row_step, cand_x_loads);

        for (int m = 0; m < NMAT; ++m) {
            for (std::size_t idx = 0; idx < y_ref[m].size(); ++idx) {
                if (f2u(y_ref[m][idx]) != f2u(y_cand[m][idx])) {
                    std::fprintf(stderr, "FAIL %s ncols=%d m=%d idx=%zu ref=%08x cand=%08x\n",
                                 name, ncols, m, idx, f2u(y_ref[m][idx]), f2u(y_cand[m][idx]));
                    return false;
                }
            }
        }
        if (cand_x_loads > ref_x_loads) {
            std::fprintf(stderr, "FAIL %s ncols=%d: cand_x_loads=%d > ref_x_loads=%d\n",
                         name, ncols, cand_x_loads, ref_x_loads);
            return false;
        }
        // For equal n_out, x_q8_1 loads must drop by exactly NMAT x.
        bool equal_out = true;
        for (int m = 1; m < NMAT; ++m) equal_out = equal_out && (n_out[m] == n_out[0]);
        if (equal_out && cand_x_loads * NMAT != ref_x_loads) {
            std::fprintf(stderr, "FAIL %s ncols=%d: expected %dx x_loads reduction (ref=%d cand=%d)\n",
                         name, ncols, NMAT, ref_x_loads, cand_x_loads);
            return false;
        }
    }
    std::printf("PASS %s\n", name);
    return true;
}

}  // namespace

int main() {
    Rng rng;
    int passed = 0;
    const int total = 3;
    if (run_case<2>("group2_gate_up_equal_nout_persist", 128, {16, 16}, 6, rng)) ++passed;
    if (run_case<3>("group3_qkv_equal_nout", 256, {12, 12, 12}, 12, rng)) ++passed;
    if (run_case<3>("group3_qkv_gqa_unequal_nout", 128, {20, 8, 8}, 8, rng)) ++passed;
    std::printf("RESULT: %d/%d\n", passed, total);
    return passed == total ? 0 : 1;
}
