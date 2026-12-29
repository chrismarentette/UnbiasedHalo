#include <strata/kernels/q8_packed_grouped.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using strata::kernels::MmvqPackedGroup;
using strata::kernels::Q8PackedGroupTilePlan;
using strata::kernels::q8_packed_group_eligible;
using strata::kernels::q8_packed_group_grid;
using strata::kernels::q8_packed_group_max_n_out;
using strata::kernels::q8_packed_group_output_offset;
using strata::kernels::q8_packed_group_row_in_bounds;
using strata::kernels::q8_packed_group_x_offset;

constexpr int kWarp = 32;
constexpr int kWarps = 4;

// Host mirror of strata::kernels::s26ts (src/kernels/cuda/s26_tsum.cuh)
namespace sim_s26ts {
constexpr int log2c(int p) { return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5; }

template<int P>
int tsum_token(int lane) {
    constexpr int L = log2c(P);
    int k = 0;
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}

template<int P>
int tsum_lane(int k) {
    constexpr int L = log2c(P);
    int lane = 0;
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

template<int CNT, int O = 16>
void tsum_warp(std::array<std::array<float, CNT>, kWarp>& v, std::array<float, kWarp>& out) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        std::array<std::array<float, H>, kWarp> next = {};
        for (int lane = 0; lane < kWarp; ++lane) {
            const bool hi = (lane & O) != 0;
            const int partner = lane ^ O;
            for (int j = 0; j < H; ++j) {
                const float keep = hi ? v[lane][j + H] : v[lane][j];
                const float partner_send = ((partner & O) != 0) ? v[partner][j] : v[partner][j + H];
                next[lane][j] = keep + partner_send;
            }
        }
        tsum_warp<H, O / 2>(next, out);
    } else {
        std::array<float, kWarp> x = {};
        for (int lane = 0; lane < kWarp; ++lane) x[lane] = v[lane][0];
        for (int o = O; o >= 1; o >>= 1) {
            std::array<float, kWarp> nx = {};
            for (int lane = 0; lane < kWarp; ++lane) nx[lane] = x[lane] + x[lane ^ o];
            x = nx;
        }
        out = x;
    }
}
}  // namespace sim_s26ts

inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 2685821657736338717ULL) >> 32);
    }
    int8_t next_i8() { return static_cast<int8_t>(static_cast<int>(next_u32() & 0xffu) - 128); }
    float next_scale() {
        const float u = static_cast<float>(next_u32() & 0xffffu) / 65535.0f;
        return (u - 0.5f) * 0.25f;
    }
};

struct SimQ81Block {
    float d;
    int8_t qs[32];
};

int32_t dp4a_i32(int32_t a, int32_t b, int32_t acc) {
    const auto* ap = reinterpret_cast<const int8_t*>(&a);
    const auto* bp = reinterpret_cast<const int8_t*>(&b);
    for (int i = 0; i < 4; ++i) acc += static_cast<int32_t>(ap[i]) * static_cast<int32_t>(bp[i]);
    return acc;
}

bool test_eligibility_guards() {
    int dummy_w[2] = {1, 2};
    float dummy_y[2] = {0.0f, 0.0f};

    // Valid count=2 across ncols=1..8
    for (int ncols = 1; ncols <= 8; ++ncols) {
        MmvqPackedGroup g = {{&dummy_w[0], &dummy_w[1]},
                             {&dummy_y[0], &dummy_y[1]},
                             {16, 12},
                             2};
        if (!q8_packed_group_eligible(g, 128, ncols, true, true, true)) {
            std::fprintf(stderr, "FAIL guard: valid count=2 ncols=%d rejected\n", ncols);
            return false;
        }
        // T=1 MUST be eligible even when multi_exact=false
        const bool expect_no_multi = (ncols == 1);
        if (q8_packed_group_eligible(g, 128, ncols, false, true, true) != expect_no_multi) {
            std::fprintf(stderr, "FAIL guard: multi_exact=false count=2 ncols=%d mismatch\n", ncols);
            return false;
        }
        if (q8_packed_group_max_n_out(g) != 16) {
            std::fprintf(stderr, "FAIL guard: max_n_out != 16\n");
            return false;
        }
    }

    // Invalid count, ncols, n_in, nulls
    MmvqPackedGroup g2 = {{&dummy_w[0], &dummy_w[1]},
                          {&dummy_y[0], &dummy_y[1]},
                          {16, 16},
                          2};
    MmvqPackedGroup g1 = g2;
    g1.count = 1;
    MmvqPackedGroup g3 = g2;
    g3.count = 3;
    if (q8_packed_group_eligible(g1, 128, 1, true, true, true)) return false;
    if (q8_packed_group_eligible(g3, 128, 1, true, true, true)) return false;
    if (q8_packed_group_eligible(g2, 128, 0, true, true, true)) return false;
    if (q8_packed_group_eligible(g2, 128, 9, true, true, true)) return false;
    if (q8_packed_group_eligible(g2, 100, 1, true, true, true)) return false;
    if (q8_packed_group_eligible(g2, 0, 1, true, true, true)) return false;
    if (q8_packed_group_eligible(g2, 128, 1, true, false, true)) return false;
    if (q8_packed_group_eligible(g2, 128, 1, true, true, false)) return false;

    // Null weight / output / non-positive n_out fallback
    MmvqPackedGroup g_null_w = g2;
    g_null_w.w[1] = nullptr;
    if (q8_packed_group_eligible(g_null_w, 128, 2, true, true, true)) return false;
    MmvqPackedGroup g_null_y = g2;
    g_null_y.y[0] = nullptr;
    if (q8_packed_group_eligible(g_null_y, 128, 2, true, true, true)) return false;
    MmvqPackedGroup g_bad_nout = g2;
    g_bad_nout.n_out[1] = 0;
    if (q8_packed_group_eligible(g_bad_nout, 128, 2, true, true, true)) return false;

    std::printf("PASS eligibility_guards\n");
    return true;
}

bool test_tile_plan() {
    const Q8PackedGroupTilePlan p_persist = q8_packed_group_grid(20, 4096, 8, 128);
    if (!p_persist.persist || p_persist.grid != 8 || p_persist.row_step != 8) return false;
    const Q8PackedGroupTilePlan p_small = q8_packed_group_grid(4, 4096, 8, 128);
    if (!p_small.persist || p_small.grid != 4 || p_small.row_step != 4) return false;
    const Q8PackedGroupTilePlan p_nopersist = q8_packed_group_grid(20, 4096, 8, 8192);
    if (p_nopersist.persist || p_nopersist.grid != 20 || p_nopersist.row_step != 20) return false;
    if (!q8_packed_group_row_in_bounds(0, 8) || q8_packed_group_row_in_bounds(8, 8) || q8_packed_group_row_in_bounds(-1, 8))
        return false;
    if (q8_packed_group_output_offset(3, 12, 5) != 41u) return false;
    if (q8_packed_group_x_offset(2, 4, 3) != 11u) return false;
    std::printf("PASS tile_plan\n");
    return true;
}

void ref_single(const int8_t* qs, const float* dpl, const SimQ81Block* x, float* y,
                int n_in, int n_out, int ncols, int row_step, int& x_loads) {
    const int nb = n_in / 32;
    for (int block_x = 0; block_x < row_step; ++block_x) {
        for (int row = block_x; row < n_out; row += row_step) {
            std::vector<std::array<float, kWarp>> partial(kWarps, std::array<float, kWarp>{});
            for (int j = 0; j < ncols; ++j) {
                for (auto& w : partial) w.fill(0.0f);
                for (int wy = 0; wy < kWarps; ++wy) {
                    for (int lx = 0; lx < kWarp; ++lx) {
                        const int tid = kWarp * wy + lx;
                        const int kqs = 2 * (tid % 4);
                        float tmp = 0.0f;
                        for (int kbx = tid / 4; kbx < nb; kbx += 2 * kWarps * kWarp / 8) {
                            const SimQ81Block* xb = x + q8_packed_group_x_offset(j, nb, kbx);
                            int32_t u0 = 0, u1 = 0;
                            std::memcpy(&u0, xb->qs + kqs * 4, 4);
                            std::memcpy(&u1, xb->qs + (kqs + 1) * 4, 4);
                            x_loads += 1;
                            const std::size_t blk = static_cast<std::size_t>(row) * nb + kbx;
                            int32_t v0 = 0, v1 = 0;
                            std::memcpy(&v0, qs + blk * 32 + kqs * 4, 4);
                            std::memcpy(&v1, qs + blk * 32 + (kqs + 1) * 4, 4);
                            int32_t sumi = dp4a_i32(v0, u0, 0);
                            sumi = dp4a_i32(v1, u1, sumi);
                            tmp += dpl[blk] * xb->d * static_cast<float>(sumi);
                        }
                        partial[wy][lx] = tmp;
                    }
                }
                float lane[kWarp] = {};
                for (int lx = 0; lx < kWarp; ++lx) {
                    float s = partial[0][lx];
                    for (int l = 1; l < kWarps; ++l) s += partial[l][lx];
                    lane[lx] = s;
                }
                for (int off = kWarp / 2; off > 0; off >>= 1) {
                    float next_lane[kWarp] = {};
                    for (int lx = 0; lx < kWarp; ++lx) next_lane[lx] = lane[lx] + lane[lx ^ off];
                    for (int lx = 0; lx < kWarp; ++lx) lane[lx] = next_lane[lx];
                }
                y[q8_packed_group_output_offset(j, n_out, row)] = lane[0];
            }
        }
    }
}

template<int NMAT, bool TS>
void cand_grouped(const std::array<const int8_t*, NMAT>& qs,
                  const std::array<const float*, NMAT>& dpl,
                  const std::array<float*, NMAT>& y,
                  const std::array<int, NMAT>& n_out,
                  const SimQ81Block* x, int n_in, int ncols, int row_step, int& x_loads) {
    const int nb = n_in / 32;
    int max_n_out = 0;
    for (int m = 0; m < NMAT; ++m) {
        if (n_out[m] > max_n_out) max_n_out = n_out[m];
    }
    for (int block_x = 0; block_x < row_step; ++block_x) {
        for (int row = block_x; row < max_n_out; row += row_step) {
            float partial[kWarps][NMAT][8][kWarp] = {};
            for (int wy = 0; wy < kWarps; ++wy) {
                for (int lx = 0; lx < kWarp; ++lx) {
                    const int tid = kWarp * wy + lx;
                    const int kqs = 2 * (tid % 4);
                    float tmp[NMAT][8] = {};
                    for (int kbx = tid / 4; kbx < nb; kbx += 2 * kWarps * kWarp / 8) {
                        for (int j = 0; j < ncols; ++j) {
                            const SimQ81Block* xb = x + q8_packed_group_x_offset(j, nb, kbx);
                            int32_t u0 = 0, u1 = 0;
                            std::memcpy(&u0, xb->qs + kqs * 4, 4);
                            std::memcpy(&u1, xb->qs + (kqs + 1) * 4, 4);
                            const float d1 = xb->d;
                            x_loads += 1;
                            for (int m = 0; m < NMAT; ++m) {
                                if (q8_packed_group_row_in_bounds(row, n_out[m])) {
                                    const std::size_t blk = static_cast<std::size_t>(row) * nb + kbx;
                                    int32_t v0 = 0, v1 = 0;
                                    std::memcpy(&v0, qs[m] + blk * 32 + kqs * 4, 4);
                                    std::memcpy(&v1, qs[m] + blk * 32 + (kqs + 1) * 4, 4);
                                    int32_t sumi = dp4a_i32(v0, u0, 0);
                                    sumi = dp4a_i32(v1, u1, sumi);
#ifdef TEST_NEGCTL_BREAK_GUARD
                                    // Planted negative control: corrupt matrix 0 sign.
                                    tmp[m][j] -= dpl[m][blk] * d1 * static_cast<float>(sumi);
#else
                                    tmp[m][j] += dpl[m][blk] * d1 * static_cast<float>(sumi);
#endif
                                }
                            }
                        }
                    }
                    for (int m = 0; m < NMAT; ++m) {
                        if (q8_packed_group_row_in_bounds(row, n_out[m])) {
                            for (int j = 0; j < ncols; ++j) partial[wy][m][j][lx] = tmp[m][j];
                        }
                    }
                }
            }
            for (int m = 0; m < NMAT; ++m) {
                if (!q8_packed_group_row_in_bounds(row, n_out[m])) continue;
                if constexpr (TS) {
                    constexpr int P = 8;  // pow2_ceil(max ncols=8)
                    std::array<std::array<float, P>, kWarp> v = {};
                    for (int lx = 0; lx < kWarp; ++lx) {
                        for (int j = 0; j < ncols; ++j) {
                            float s = partial[0][m][j][lx];
                            for (int l = 1; l < kWarps; ++l) s += partial[l][m][j][lx];
                            v[lx][j] = s;
                        }
                        for (int j = ncols; j < P; ++j) v[lx][j] = 0.0f;
                    }
                    std::array<float, kWarp> out = {};
                    sim_s26ts::tsum_warp<P>(v, out);
                    for (int lx = 0; lx < kWarp; ++lx) {
                        const int j = sim_s26ts::tsum_token<P>(lx);
                        if (lx == sim_s26ts::tsum_lane<P>(j) && j < ncols) {
                            y[m][q8_packed_group_output_offset(j, n_out[m], row)] = out[lx];
                        }
                    }
                } else {
                    for (int j = 0; j < ncols; ++j) {
                        float lane[kWarp] = {};
                        for (int lx = 0; lx < kWarp; ++lx) {
                            float s = partial[0][m][j][lx];
                            for (int l = 1; l < kWarps; ++l) s += partial[l][m][j][lx];
                            lane[lx] = s;
                        }
                        for (int off = kWarp / 2; off > 0; off >>= 1) {
                            float next_lane[kWarp] = {};
                            for (int lx = 0; lx < kWarp; ++lx) next_lane[lx] = lane[lx] + lane[lx ^ off];
                            for (int lx = 0; lx < kWarp; ++lx) lane[lx] = next_lane[lx];
                        }
                        y[m][q8_packed_group_output_offset(j, n_out[m], row)] = lane[0];
                    }
                }
            }
        }
    }
}

template<int NMAT, bool TS>
bool run_case(const char* name, int n_in, const std::array<int, NMAT>& n_out, int persist_grid, Rng& rng) {
    const int nb = n_in / 32;
    std::array<std::vector<int8_t>, NMAT> qs_buf;
    std::array<std::vector<float>, NMAT> d_buf;
    std::array<const int8_t*, NMAT> qs_ptr = {};
    std::array<const float*, NMAT> d_ptr = {};
    int max_n_out = 0;
    for (int m = 0; m < NMAT; ++m) {
        if (n_out[m] > max_n_out) max_n_out = n_out[m];
        const std::size_t nblk = static_cast<std::size_t>(n_out[m]) * nb;
        qs_buf[m].resize(nblk * 32);
        d_buf[m].resize(nblk);
        for (auto& v : qs_buf[m]) v = rng.next_i8();
        for (auto& d : d_buf[m]) d = rng.next_scale();
        qs_ptr[m] = qs_buf[m].data();
        d_ptr[m] = d_buf[m].data();
    }
    const Q8PackedGroupTilePlan plan = q8_packed_group_grid(max_n_out, 4096, persist_grid, n_in);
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
            ref_single(qs_ptr[m], d_ptr[m], x.data(), y_ref[m].data(), n_in, n_out[m], ncols, plan.row_step, ref_x_loads);
        }
        int cand_x_loads = 0;
        cand_grouped<NMAT, TS>(qs_ptr, d_ptr, y_cand_ptr, n_out, x.data(), n_in, ncols, plan.row_step, cand_x_loads);
        for (int m = 0; m < NMAT; ++m) {
            for (std::size_t idx = 0; idx < y_ref[m].size(); ++idx) {
                if (f2u(y_ref[m][idx]) != f2u(y_cand[m][idx])) {
                    std::fprintf(stderr, "FAIL %s ncols=%d m=%d idx=%zu ref=%08x cand=%08x\n",
                                 name, ncols, m, idx, f2u(y_ref[m][idx]), f2u(y_cand[m][idx]));
                    return false;
                }
            }
        }
        if (cand_x_loads > ref_x_loads) return false;
    }
    std::printf("PASS %s\n", name);
    return true;
}

}  // namespace

int main() {
    Rng rng;
    int passed = 0;
    const int total = 6;
    if (test_eligibility_guards()) ++passed;
    if (test_tile_plan()) ++passed;
    if (run_case<2, false>("group2_gate_up_ts0", 128, {16, 16}, 6, rng)) ++passed;
    if (run_case<2, true>("group2_gate_up_ts1", 128, {16, 16}, 6, rng)) ++passed;
    if (run_case<2, false>("group2_qkv_gate_10240_6144_ts0", 128, {10240, 6144}, 6, rng)) ++passed;
    if (run_case<2, true>("group2_qkv_gate_10240_6144_ts1", 128, {10240, 6144}, 6, rng)) ++passed;
    std::printf("RESULT: %d/%d\n", passed, total);
    return passed == total ? 0 : 1;
}
