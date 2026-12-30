// tests/kernels/exl3_wave32_parity.cpp - host-runnable CPU reference parity harness for the gfx1151 Wave32 EXL3
// decode/verify kernel contract (card 54aa90, workstream c). No GPU, no ROCm, no model weights.
//
// Covers:
//   * lane fragment extraction vs the format's bit-stream definition, exact bits, K=1..8 and odd half-step k2=3,5,7;
//   * K=1..8 and rectangular matrix shapes (128x256, 256x128, 256x640, 640x256, 384x512) through the Wave32
//     arithmetic model against an independent float64 reference, with declared tolerance gates;
//   * verify window T=1..4: T=4 token outputs are bitwise the T=1 outputs for each token;
//   * pre-rotated xhat hook (e) is bitwise the on-the-fly rotation;
//   * negative controls: svh*2, corrupted trellis, wrong codebook, unsupported shape/k2/cb rejection;
//   * bounded packed-blob hook (b) adapter and prompt reconstruct hook signature/offset math.
//
// Build/run: python3 tools/exl3_wave32_parity.py [--json OUT] [--quick]
// Direct:    g++ -O2 -std=c++17 -ffp-contract=off -I include tests/kernels/exl3_wave32_parity.cpp -o /tmp/x
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "exl3_wave32_ref.hpp"
#include "strata/kernels/exl3_wave32.hpp"

using namespace strata::kernels::exl3_w32;
using namespace exl3_w32_test;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 16);
    }
    uint16_t next16() { return static_cast<uint16_t>(next() & 0xffffu); }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() & 0xffffffu) / 16777216.0f);
    }
    float normal() {
        // Irwin-Hall-ish sum of uniforms, deterministic, no libm RNG dependence.
        float s = 0.0f;
        for (int i = 0; i < 12; ++i) s += uniform(-1.0f, 1.0f);
        return s;
    }
};

struct Err {
    double max_abs = 0.0, rel = 0.0, rmse = 0.0;
};

Err compare(const std::vector<float>& a, const std::vector<double>& b) {
    Err e;
    double maxb = 0.0, sq = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
        e.max_abs = std::max(e.max_abs, d);
        maxb = std::max(maxb, std::fabs(b[i]));
        sq += d * d;
    }
    e.rel = e.max_abs / std::max(maxb, 1e-12);
    e.rmse = std::sqrt(sq / static_cast<double>(std::max<size_t>(1, a.size())));
    return e;
}

Err compare_f(const std::vector<float>& a, const std::vector<float>& b) {
    Err e;
    double maxb = 0.0, sq = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        e.max_abs = std::max(e.max_abs, d);
        maxb = std::max(maxb, std::fabs(static_cast<double>(b[i])));
        sq += d * d;
    }
    e.rel = e.max_abs / std::max(maxb, 1e-12);
    e.rmse = std::sqrt(sq / static_cast<double>(std::max<size_t>(1, a.size())));
    return e;
}

void make_matrix(Rng& rng, int k, int n, int k2, std::vector<uint32_t>& tr, std::vector<uint16_t>& suh,
                 std::vector<uint16_t>& svh) {
    const size_t nw = static_cast<size_t>(tile_words(k2));
    tr.resize(static_cast<size_t>(k / 16) * static_cast<size_t>(n / 16) * nw);
    for (auto& w : tr) w = rng.next();
    suh.resize(k);
    svh.resize(n);
    for (int i = 0; i < k; ++i)
        suh[i] = f16_bits_from_f32(rng.uniform(0.004f, 0.02f) * (rng.next() & 1 ? -1.0f : 1.0f));
    for (int i = 0; i < n; ++i)
        svh[i] = f16_bits_from_f32(rng.uniform(0.6f, 1.6f) * (rng.next() & 1 ? -1.0f : 1.0f));
}

std::vector<float> make_x(Rng& rng, int T, int k) {
    std::vector<float> x(static_cast<size_t>(T) * k);
    for (auto& v : x) v = rng.normal();
    return x;
}

// ---------------------------------------------------------------- exact lane-fragment checks
template <int K, int CB>
bool check_lane_mapping(Rng& rng, const char* tag) {
    const int k2 = 2 * K;
    const int nw = tile_words(k2);
    std::vector<uint32_t> tile(nw);
    for (auto& w : tile) w = rng.next();
    uint64_t mismatches = 0;
    uint64_t placement_bad = 0;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t f[4];
        lane_frag_full<K, CB>(tile.data(), lane, f);
        for (int pair = 0; pair < 4; ++pair) {
            const uint16_t st0 = tile_step_state(tile.data(), k2, lane * 8 + 2 * pair);
            const uint16_t st1 = tile_step_state(tile.data(), k2, lane * 8 + 2 * pair + 1);
            uint16_t e0 = 0, e1 = 0;
            decode_pair_bits(CB, st0, st1, e0, e1);
            const uint16_t g0 = static_cast<uint16_t>(f[pair] & 0xffffu);
            const uint16_t g1 = static_cast<uint16_t>(f[pair] >> 16);
            if (g0 != e0 || g1 != e1) ++mismatches;
        }
        if constexpr (K == 4) {
            // The device's K=4 register path: each lane reads word `lane`, shuffles the previous lane's word.
            const uint32_t w0 = tile[lane];
            const uint32_t wp = tile[(lane + 31) & 31];
            uint32_t s[8];
            states4_local(wp, w0, s);
            uint32_t f2[4];
            for (int i = 0; i < 4; ++i) {
                uint16_t a = 0, b = 0;
                decode_pair_bits(CB, s[2 * i] & 0xffffu, s[2 * i + 1] & 0xffffu, a, b);
                f2[i] = static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
            }
            for (int i = 0; i < 4; ++i)
                if (f2[i] != f[i]) ++mismatches;
        }
        for (int j = 0; j < 8; ++j) {
            int r = 0, c = 0;
            lane_step_rowcol(lane, j, r, c);
            int rr = 0, cc = 0;
            ref_step_rowcol(lane * 8 + j, rr, cc);
            if (r != rr || c != cc) ++placement_bad;
        }
    }
    const bool ok = mismatches == 0 && placement_bad == 0;
    std::printf("  lane-mapping %s K=%d cb=%d: bit-exact mismatches=%llu placement_bad=%llu %s\n", tag, K, CB,
                static_cast<unsigned long long>(mismatches), static_cast<unsigned long long>(placement_bad),
                ok ? "PASS" : "FAIL");
    return ok;
}

// Generic half-step k2=3/5/7 lane mapping vs the flow-scalar reference (format-b hook).
bool check_odd_k2_lane(Rng& rng, int k2) {
    const int nw = tile_words(k2);
    std::vector<uint32_t> tile(nw);
    for (auto& w : tile) w = rng.next();
    uint16_t ref[256];
    ref_tile_values(tile.data(), k2, 2, ref);
    uint64_t bad = 0;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t f[4];
        lane_frag_generic(k2, 2, tile.data(), lane, f);
        for (int pair = 0; pair < 4; ++pair) {
            for (int half = 0; half < 2; ++half) {
                const int step = lane * 8 + 2 * pair + half;
                int r = 0, c = 0;
                ref_step_rowcol(step, r, c);
                const uint16_t got = static_cast<uint16_t>((f[pair] >> (16 * half)) & 0xffffu);
                if (got != ref[r * 16 + c]) ++bad;
            }
        }
    }
    // Also verify k2 validity contract.
    const bool ok = bad == 0 && k2_valid(k2) && !k2_native_wave32(k2);
    std::printf("  format-b half-step k2=%d: generic lane mismatches=%llu supported-valid=%d native=%d %s\n",
                k2, static_cast<unsigned long long>(bad), (int) k2_valid(k2), (int) k2_native_wave32(k2),
                ok ? "PASS" : "FAIL");
    return ok;
}

// Exact digest over all 65,536 mul1 codebook entries, generated read-only from the bootstrap branch's independent
// numpy oracle (tools/exl3_ref.py mul1_table()): FNV-1a 64 mixing each state's uint16 fp16 bits in state order.
bool check_mul1_oracle_digest() {
    uint64_t h = 14695981039346656037ull;
    for (uint32_t st = 0; st < 65536u; ++st) {
        uint16_t lo = 0, hi = 0;
        decode_pair_bits(2, st, 0u, lo, hi);
        h ^= static_cast<uint64_t>(lo);
        h *= 1099511628211ull;
    }
    const uint64_t expected = 0x65248af2541fe19dull;
    const bool ok = h == expected;
    std::printf("  mul1 codebook all 65536 states vs bootstrap oracle digest: %016llx (expected %016llx) %s\n",
                static_cast<unsigned long long>(h), static_cast<unsigned long long>(expected),
                ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------- model vs reference
constexpr double kOutputRelTol = 5e-3;   // declared tolerance: FP16 weight/xhat + FP16x2 block accumulation

struct ShapeResult {
    int k = 0, n = 0, K = 0, cb = 0, T = 0;
    Err err;
    bool ok = false;
};

bool check_shapes(Rng& rng, bool quick, std::vector<ShapeResult>& rows) {
    struct Shape {
        int k, n;
    };
    const std::vector<Shape> shapes = quick ? std::vector<Shape>{{128, 256}, {256, 128}, {256, 640}}
                                            : std::vector<Shape>{{128, 256}, {256, 128}, {256, 640}, {640, 256},
                                                                 {384, 512}};
    bool all_ok = true;
    for (const auto& sh : shapes) {
        for (int K = 1; K <= 8; ++K) {
            const int k2 = 2 * K;
            std::vector<uint32_t> tr;
            std::vector<uint16_t> suh, svh;
            make_matrix(rng, sh.k, sh.n, k2, tr, suh, svh);
            const auto x = make_x(rng, 1, sh.k);
            const auto y_ref = ref_apply(tr, suh, svh, sh.k, sh.n, k2, 2, x);
            const auto y_w32 = wave32_model_gemv(tr, suh, svh, sh.k, sh.n, k2, 2, x, 1);
            const Err e = compare(y_w32, y_ref);
            const bool ok = e.rel <= kOutputRelTol;
            all_ok &= ok;
            rows.push_back({sh.k, sh.n, K, 2, 1, e, ok});
            std::printf("  model %dx%d K=%d cb=2: rel=%.3e rmse=%.3e %s\n", sh.k, sh.n, K, e.rel, e.rmse,
                        ok ? "PASS" : "FAIL");
        }
    }
    // Other codebooks at K=4, rectangular 256x128.
    for (int cb : {0, 1}) {
        std::vector<uint32_t> tr;
        std::vector<uint16_t> suh, svh;
        make_matrix(rng, 256, 128, 8, tr, suh, svh);
        const auto x = make_x(rng, 1, 256);
        const auto y_ref = ref_apply(tr, suh, svh, 256, 128, 8, cb, x);
        const auto y_w32 = wave32_model_gemv(tr, suh, svh, 256, 128, 8, cb, x, 1);
        const Err e = compare(y_w32, y_ref);
        const bool ok = e.rel <= kOutputRelTol;
        all_ok &= ok;
        rows.push_back({256, 128, 4, cb, 1, e, ok});
        std::printf("  model 256x128 K=4 cb=%d: rel=%.3e rmse=%.3e %s\n", cb, e.rel, e.rmse, ok ? "PASS" : "FAIL");
    }
    // Verify window T=4 vs independent reference and T=4 == T=1 bitwise per token.
    {
        const int k = 256, n = 128, K = 4, k2 = 8;
        std::vector<uint32_t> tr;
        std::vector<uint16_t> suh, svh;
        make_matrix(rng, k, n, k2, tr, suh, svh);
        const auto x4 = make_x(rng, 4, k);
        const auto y4 = wave32_model_gemv(tr, suh, svh, k, n, k2, 2, x4, 4);
        uint64_t bitwise_bad = 0;
        double worst_rel = 0.0;
        for (int t = 0; t < 4; ++t) {
            std::vector<float> xt(x4.begin() + (size_t) t * k, x4.begin() + (size_t) (t + 1) * k);
            const auto yr = ref_apply(tr, suh, svh, k, n, k2, 2, xt);
            std::vector<float> yt(y4.begin() + (size_t) t * n, y4.begin() + (size_t) (t + 1) * n);
            const Err e = compare(yt, yr);
            worst_rel = std::max(worst_rel, e.rel);
            const auto y1 = wave32_model_gemv(tr, suh, svh, k, n, k2, 2, xt, 1);
            for (int i = 0; i < n; ++i) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &yt[i], 4);
                std::memcpy(&b, &y1[i], 4);
                if (a != b) ++bitwise_bad;
            }
        }
        const bool ok = worst_rel <= kOutputRelTol && bitwise_bad == 0;
        all_ok &= ok;
        rows.push_back({k, n, K, 2, 4, Err{0.0, worst_rel, 0.0}, ok});
        std::printf("  verify T=4 256x128 K=4: worst_rel=%.3e T4-vs-T1 bitwise_bad=%llu %s\n", worst_rel,
                    static_cast<unsigned long long>(bitwise_bad), ok ? "PASS" : "FAIL");

        // Pre-rotated xhat hook (e) bitwise-equivalent to on-the-fly rotation.
        std::vector<uint16_t> xhat((size_t) 4 * k);
        for (int t = 0; t < 4; ++t) {
            for (int k0 = 0; k0 < k; k0 += 128) {
                float v[128];
                for (int lane = 0; lane < 32; ++lane)
                    for (int i = 0; i < 4; ++i) {
                        const int idx = k0 + lane * 4 + i;
                        v[lane * 4 + i] = fmul(x4[(size_t) t * k + idx], f32_from_bits(suh[idx]));
                    }
                had128_all_lanes(v);
                for (int i = 0; i < 128; ++i) xhat[(size_t) t * k + k0 + i] = f16_bits_from_f32(v[i]);
            }
        }
        const auto yh = wave32_model_gemv(tr, suh, svh, k, n, k2, 2, x4, 4, 1.0f, nullptr, &xhat);
        const bool hook_ok = compare_f(yh, y4).max_abs == 0.0;
        all_ok &= hook_ok;
        std::printf("  prompt hook xhat pre-rotated vs on-the-fly: bitwise %s\n", hook_ok ? "PASS" : "FAIL");
    }
    return all_ok;
}

// ---------------------------------------------------------------- external format oracle golden (bootstrap exl3_ref.py)
// Generated read-only from the bootstrap branch's independent numpy EXL3 reference (tools/exl3_ref.py, card 54aa90
// ref): synthetic 128x256 K=3 mul1 matrix, deterministic trellis/vector formulas below. Eight float64 outputs pin our
// ref_apply to the external oracle; the Wave32 model must also stay inside the declared tolerance.
bool check_bootstrap_golden() {
    const int k = 128, n = 256, K = 3, k2 = 2 * K, nw = 8 * K;
    std::vector<uint32_t> tr;
    tr.reserve((size_t) (k / 16) * (n / 16) * nw);
    for (size_t i = 0; i < (size_t) (k / 16) * (n / 16) * nw; ++i) {
        uint32_t x = static_cast<uint32_t>(i * 2654435761ull + 0x9e3779b9ull);
        x ^= x >> 13;
        x = x * 1274126177u;
        x ^= x >> 16;
        tr.push_back(x);
    }
    std::vector<uint16_t> suh(k), svh(n);
    std::vector<float> x(k);
    for (int i = 0; i < k; ++i) {
        suh[i] = f16_bits_from_f32((0.004f + 0.001f * static_cast<float>(i % 13)) * ((i % 3) ? 1.0f : -1.0f));
        x[i] = static_cast<float>((static_cast<double>((static_cast<uint64_t>(i) * 1103515245ull + 12345ull) &
                                                       0x7fffffffull) /
                                   1073741824.0) -
                                  1.0);
    }
    for (int i = 0; i < n; ++i)
        svh[i] = f16_bits_from_f32((0.5f + 0.03f * static_cast<float>(i % 17)) * ((i % 5) ? 1.0f : -1.0f));
    const double golden[8] = {-0.003440904421442607, 0.03328354558489614, 0.03086199015772798,
                              0.005837898320374715, 0.030843551841328847, 0.022784898197834608,
                              0.016003288949753225, 0.00523220932880049};
    const auto y_ref = ref_apply(tr, suh, svh, k, n, k2, 2, x);
    double max_golden_err = 0.0;
    for (int i = 0; i < 8; ++i) max_golden_err = std::max(max_golden_err, std::fabs(y_ref[i] - golden[i]));
    const auto y_w32 = wave32_model_gemv(tr, suh, svh, k, n, k2, 2, x, 1);
    const Err e = compare(y_w32, y_ref);
    const bool ok = max_golden_err <= 1e-12 && e.rel <= kOutputRelTol;
    std::printf("  bootstrap exl3_ref golden: ref max_abs=%.3e (<=1e-12), model rel=%.3e %s\n", max_golden_err,
                e.rel, ok ? "PASS" : "FAIL");
    return ok;
}

// Realistic pack-v1 expert blob (pack workstream b docs/EXL3_PACK_FORMAT.md §5/§8.1): gate/up share gu_type and
// n_embd->n_ff; down is transposed n_ff->n_embd with independent d_type/cb/k2; 64-byte alignment between parts.
void fill_pack_matrix(uint8_t* base, int k, int n, int k2, Rng& rng) {
    const size_t suh_bytes = static_cast<size_t>(2) * k;
    const size_t svh_bytes = static_cast<size_t>(2) * n;
    const size_t nw = static_cast<size_t>(tile_words(k2));
    const size_t words = static_cast<size_t>(k / 16) * static_cast<size_t>(n / 16) * nw;
    auto* suh = reinterpret_cast<uint16_t*>(base);
    auto* svh = reinterpret_cast<uint16_t*>(base + suh_bytes);
    auto* tr = reinterpret_cast<uint32_t*>(base + suh_bytes + svh_bytes);
    for (int i = 0; i < k; ++i)
        suh[i] = f16_bits_from_f32(rng.uniform(0.004f, 0.02f) * (rng.next() & 1 ? -1.0f : 1.0f));
    for (int i = 0; i < n; ++i)
        svh[i] = f16_bits_from_f32(rng.uniform(0.6f, 1.6f) * (rng.next() & 1 ? -1.0f : 1.0f));
    for (size_t i = 0; i < words; ++i) tr[i] = rng.next();
}

bool check_pack_expert_hook(Rng& rng) {
    bool ok = true;
    const int H = 256, F = 512;   // n_embd, n_ff (multiples of 128)
    const int gcb = 2, gk2 = 8;   // gu: K=4 mul1
    const int dcb = 1, dk2 = 6;   // down: K=3 mcg (independent cb/k2)
    const uint16_t gu_type = pack_exl3_type_id(gcb, gk2);
    const uint16_t d_type = pack_exl3_type_id(dcb, dk2);
    const size_t gate_bytes = pack_matrix_bytes(H, F, gk2);
    const size_t down_bytes = pack_matrix_bytes(F, H, dk2);
    const size_t up_off = pack_align64(gate_bytes);
    const size_t down_off = up_off + pack_align64(gate_bytes);
    const size_t total = down_off + down_bytes;
    std::vector<uint8_t> blob(total, 0);
    fill_pack_matrix(blob.data(), H, F, gk2, rng);
    fill_pack_matrix(blob.data() + up_off, H, F, gk2, rng);
    fill_pack_matrix(blob.data() + down_off, F, H, dk2, rng);

    PackedExpertHook hook{blob.data(), total, H, F, gu_type, d_type};
    const PackedExpertMats m = packed_expert_mats(hook);
    bool layout = m.layout_ok && m.native_ok;
    layout &= m.gate_off == 0 && m.up_off == up_off && m.down_off == down_off;
    layout &= m.gate.k == H && m.gate.n == F && m.gate.k2 == gk2 && m.gate.cb == gcb;
    layout &= m.up.k == H && m.up.n == F && m.up.k2 == gk2 && m.up.cb == gcb;
    layout &= m.down.k == F && m.down.n == H && m.down.k2 == dk2 && m.down.cb == dcb;   // transposed down
    layout &= m.gate.trellis == reinterpret_cast<const uint32_t*>(blob.data() + 2 * (H + F));
    layout &= m.up.trellis == reinterpret_cast<const uint32_t*>(blob.data() + up_off + 2 * (H + F));
    layout &= m.down.trellis == reinterpret_cast<const uint32_t*>(blob.data() + down_off + 2 * (F + H));
    layout &= supported_wave32(m.gate) && supported_wave32(m.up) && supported_wave32(m.down);
    std::printf("  pack hook (b) realistic expert gate/up 256x512 K4 cb2 + down 512x256 K3 cb1: layout %s\n",
                layout ? "PASS" : "FAIL");
    ok &= layout;

    // Decode all three matrices through the Wave32 model vs the float64 reference (checks down transpose).
    const size_t gate_off = 0;
    auto run_part = [&](const Wave32Mat& mat, size_t off, const char* name) {
        const uint8_t* base = blob.data() + off;
        std::vector<uint32_t> tr;
        const size_t nw = static_cast<size_t>(tile_words(mat.k2));
        const size_t words = static_cast<size_t>(mat.k / 16) * static_cast<size_t>(mat.n / 16) * nw;
        const auto* p = reinterpret_cast<const uint32_t*>(base + 2 * (mat.k + mat.n));
        tr.assign(p, p + words);
        std::vector<uint16_t> suh(mat.k), svh(mat.n);
        std::memcpy(suh.data(), base, static_cast<size_t>(2) * mat.k);
        std::memcpy(svh.data(), base + static_cast<size_t>(2) * mat.k, static_cast<size_t>(2) * mat.n);
        const auto x = make_x(rng, 1, mat.k);
        const auto yr = ref_apply(tr, suh, svh, mat.k, mat.n, mat.k2, mat.cb, x);
        const auto ym = wave32_model_gemv(tr, suh, svh, mat.k, mat.n, mat.k2, mat.cb, x, 1);
        const Err e = compare(ym, yr);
        const bool part_ok = e.rel <= kOutputRelTol;
        std::printf("  pack hook (b) expert %s %dx%d K=%d cb=%d: model-vs-ref rel=%.3e %s\n", name, mat.k, mat.n,
                    mat.k2 / 2, mat.cb, e.rel, part_ok ? "PASS" : "FAIL");
        return part_ok;
    };
    ok &= run_part(m.gate, gate_off, "gate");
    ok &= run_part(m.up, up_off, "up");
    ok &= run_part(m.down, down_off, "down");

    // Half-step d_type (K=1.5 mul1, k2=3) is representable by the seam but not native Wave32 dispatch.
    {
        const uint16_t hs_type = pack_exl3_type_id(2, 3);
        const size_t hs_down_bytes = pack_matrix_bytes(F, H, 3);
        const size_t hs_total = down_off + hs_down_bytes;
        std::vector<uint8_t> hs_blob(hs_total, 0);
        fill_pack_matrix(hs_blob.data(), H, F, gk2, rng);
        fill_pack_matrix(hs_blob.data() + up_off, H, F, gk2, rng);
        fill_pack_matrix(hs_blob.data() + down_off, F, H, 3, rng);
        PackedExpertHook hh{hs_blob.data(), hs_total, H, F, gu_type, hs_type};
        const PackedExpertMats hm = packed_expert_mats(hh);
        const bool hs_ok = hm.layout_ok && !hm.native_ok && hm.down.k2 == 3 && hm.down.cb == 2 &&
                           hm.gate.k2 == gk2;
        std::printf("  pack hook (b) half-step down K=1.5 layout_ok/native_false: %s\n", hs_ok ? "PASS" : "FAIL");
        ok &= hs_ok;
    }

    // Negative controls for the pack seam: truncated blob, bad type tag, half-step cb1, misaligned dims.
    bool neg = true;
    {
        PackedExpertHook bad = hook;
        bad.blob_bytes = total - 1;
        neg &= !packed_expert_mats(bad).layout_ok;
        bad = hook;
        bad.gu_type = 0x1234;
        neg &= !packed_expert_mats(bad).layout_ok;
        bad = hook;
        bad.d_type = static_cast<uint16_t>(0xE300u | (1 << 5) | 3);   // half-step requires cb=2
        neg &= !packed_expert_mats(bad).layout_ok;
        bad = hook;
        bad.n_embd = H + 64;
        neg &= !packed_expert_mats(bad).layout_ok;
        int pcb = 0, pk2 = 0;
        neg &= pack_exl3_type_id(1, 3) == 0 && !parse_pack_exl3_type(0xE303u, pcb, pk2);
        // Canonical packfmt rejects stray noncanonical bits (bit7 / 0x1C80); these must not parse or yield layout_ok.
        for (uint16_t stray : {static_cast<uint16_t>(0xE388u), static_cast<uint16_t>(0xE3A8u),
                               static_cast<uint16_t>(0xE3C8u), static_cast<uint16_t>(0xE327u)}) {
            neg &= !parse_pack_exl3_type(stray, pcb, pk2);
            PackedExpertHook bh = hook;
            bh.gu_type = stray;
            neg &= !packed_expert_mats(bh).layout_ok;
            bh = hook;
            bh.d_type = stray;
            neg &= !packed_expert_mats(bh).layout_ok;
        }
    }
    std::printf("  pack hook (b) negctls truncated/type-tag/stray-0x1C80-tags/half-step-cb1/dims: %s\n",
                neg ? "PASS" : "FAIL");
    ok &= neg;
    return ok;
}

// ---------------------------------------------------------------- negative controls + interface checks
bool check_negctls(Rng& rng) {
    bool ok = true;
    const int k = 256, n = 128, k2 = 8;
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh;
    make_matrix(rng, k, n, k2, tr, suh, svh);
    const auto x = make_x(rng, 1, k);
    const auto base = wave32_model_gemv(tr, suh, svh, k, n, k2, 2, x, 1);

    // 1) svh * 2 must change outputs materially.
    std::vector<uint16_t> svh2(n);
    for (int i = 0; i < n; ++i) svh2[i] = f16_bits_from_f32(f32_from_bits(svh[i]) * 2.0f);
    const auto y2 = wave32_model_gemv(tr, suh, svh2, k, n, k2, 2, x, 1);
    const double rel_svh = compare_f(y2, base).rel;
    const bool n1 = rel_svh > 0.1;
    std::printf("  negctl svh*2 rel diff %.3f (>0.1): %s\n", rel_svh, n1 ? "PASS" : "FAIL");
    ok &= n1;

    // 2) corrupted trellis word must break outputs.
    auto tr_bad = tr;
    tr_bad[0] ^= 0xffffffffu;
    const auto yb = wave32_model_gemv(tr_bad, suh, svh, k, n, k2, 2, x, 1);
    const double rel_tree = compare_f(yb, base).rel;
    const bool n2 = rel_tree > 1e-3;
    std::printf("  negctl trellis corrupt rel diff %.3e (>1e-3): %s\n", rel_tree, n2 ? "PASS" : "FAIL");
    ok &= n2;

    // 3) wrong codebook must fail the reference tolerance.
    const auto yr = ref_apply(tr, suh, svh, k, n, k2, 2, x);
    const auto ycb = wave32_model_gemv(tr, suh, svh, k, n, k2, 0, x, 1);
    const double rel_cb = compare(ycb, yr).rel;
    const bool n3 = rel_cb > kOutputRelTol * 10.0;
    std::printf("  negctl wrong codebook rel diff %.3e (>%.1e): %s\n", rel_cb, kOutputRelTol * 10.0,
                n3 ? "PASS" : "FAIL");
    ok &= n3;

    // 4) contract rejection: unsupported shapes/k2/cb/null pointers.
    bool reject_ok = true;
    auto expect_false = [&](const Wave32Mat& m, const char* what) {
        if (supported_wave32(m)) {
            std::printf("  negctl supported_wave32 unexpectedly accepted %s\n", what);
            reject_ok = false;
        }
    };
    const Wave32Mat good = make_wave32_mat(tr.data(), suh.data(), svh.data(), k, n, k2, 2);
    if (!supported_wave32(good)) {
        std::printf("  negctl supported_wave32 rejected the valid matrix\n");
        reject_ok = false;
    }
    expect_false(make_wave32_mat(tr.data(), suh.data(), svh.data(), k + 1, n, k2, 2), "k%128!=0");
    expect_false(make_wave32_mat(tr.data(), suh.data(), svh.data(), k, n - 1, k2, 2), "n%128!=0");
    expect_false(make_wave32_mat(tr.data(), suh.data(), svh.data(), k, n, 0, 2), "k2=0");
    expect_false(make_wave32_mat(tr.data(), suh.data(), svh.data(), k, n, 3, 2), "k2=3 non-native");
    expect_false(make_wave32_mat(tr.data(), suh.data(), svh.data(), k, n, 18, 2), "k2=18");
    expect_false(make_wave32_mat(tr.data(), suh.data(), svh.data(), k, n, k2, 3), "cb=3");
    expect_false(make_wave32_mat(nullptr, suh.data(), svh.data(), k, n, k2, 2), "null trellis");
    expect_false(make_wave32_mat(tr.data(), suh.data(), svh.data(), k, n, k2, 2, n / 16 - 1), "ld too small");
    std::printf("  negctl supported_wave32 rejects invalid shape/k2/cb/null/ld: %s\n", reject_ok ? "PASS" : "FAIL");
    ok &= reject_ok;

    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    const char* json_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--quick] [--json OUT]\n", argv[0]);
            return 2;
        }
    }
    Rng rng(0x54aa90c0ffee1234ull);
    bool ok = true;
    std::printf("EXL3 Wave32 host parity (card 54aa90 workstream c; no ROCm, no model weights)\n");

    std::printf("[1] lane fragment mapping (exact bits)\n");
    ok &= check_lane_mapping<1, 2>(rng, "mul1");
    ok &= check_lane_mapping<2, 2>(rng, "mul1");
    ok &= check_lane_mapping<3, 2>(rng, "mul1");
    ok &= check_lane_mapping<4, 2>(rng, "mul1");
    ok &= check_lane_mapping<5, 2>(rng, "mul1");
    ok &= check_lane_mapping<6, 2>(rng, "mul1");
    ok &= check_lane_mapping<7, 2>(rng, "mul1");
    ok &= check_lane_mapping<8, 2>(rng, "mul1");
    ok &= check_lane_mapping<4, 0>(rng, "3inst");
    ok &= check_lane_mapping<4, 1>(rng, "mcg");
    ok &= check_odd_k2_lane(rng, 3);
    ok &= check_odd_k2_lane(rng, 5);
    ok &= check_odd_k2_lane(rng, 7);
    ok &= check_mul1_oracle_digest();

    std::printf("[2] Wave32 arithmetic model vs float64 reference (tol rel<=%.1e)\n", kOutputRelTol);
    std::vector<ShapeResult> rows;
    ok &= check_shapes(rng, quick, rows);

    std::printf("[3] external format oracle golden\n");
    ok &= check_bootstrap_golden();

    std::printf("[4] negative controls and hooks\n");
    ok &= check_negctls(rng);
    ok &= check_pack_expert_hook(rng);

    std::printf("HOST PARITY %s\n", ok ? "OK" : "FAILED");
    if (json_path != nullptr) {
        FILE* f = std::fopen(json_path, "w");
        if (f != nullptr) {
            std::fprintf(f, "{\"ok\": %s, \"output_rel_tol\": %.6g, \"quick\": %s, \"rows\": [\n",
                         ok ? "true" : "false", kOutputRelTol, quick ? "true" : "false");
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& r = rows[i];
                std::fprintf(f,
                             "  {\"k\": %d, \"n\": %d, \"K\": %d, \"cb\": %d, \"T\": %d, \"rel\": %.9g, "
                             "\"rmse\": %.9g, \"ok\": %s}%s\n",
                             r.k, r.n, r.K, r.cb, r.T, r.err.rel, r.err.rmse, r.ok ? "true" : "false",
                             i + 1 == rows.size() ? "" : ",");
            }
            std::fprintf(f, "]}\n");
            std::fclose(f);
        }
    }
    return ok ? 0 : 1;
}
