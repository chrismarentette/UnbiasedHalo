// tests/dsv41/ds4_hc_msn_selfcheck_test.cpp - node3 host / unit / self-check-contract regression test for the
// DS4_HC_MSN load-time self-check false positive (unbiased-halo:99c337).
//
// Root cause reproduced here without a GPU: hc=4's split leaves the unused lanes of the per-row outputs
// uninitialised (post[4..7] of 8, comb[16..63] of 64).  `hc_msn_check_one` pre-filled pre/pre_copy with 0xA5 but
// not post/comb (nor x/q/qd), so two separate cudaMalloc buffers kept different dirty tails and the full-buffer
// bitwise memcmp reported `hc_msn_check mismatch in comb (T=1)` / `post (T=1)` even though the kernels agreed on
// every lane they actually write.  The fix pre-fills every output buffer with 0xA5 in both allocations.
//
// This test models the exact buffer layout / fill / compare contract, tests the dirty-tail defect and the fix for
// T=1 and T=kWin, runs planted wrong-value controls in every written section, and source-checks that the real
// hc_msn_check_one() in ds4_model.cu fills every output buffer.
//
// Planted negative controls (compile with -D; each MUST make the test exit non-zero):
//   -DSTRATA_NEGCTL_DS4_HC_MSN_UNFILLED : skip the post/comb/x fill (old buggy pre-fill) -> positive checks FAIL.
//   -DSTRATA_NEGCTL_DS4_HC_MSN_SKIP_CMP : skip the post/comb compares -> planted wrong-value checks FAIL.
//   -DSTRATA_NEGCTL_DS4_HC_MSN_SRC_FILL: skip one expected source-fill check -> source-wiring check FAILS.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef DS4_SRC_DIR
#define DS4_SRC_DIR "src/dsv41"
#endif

namespace {

constexpr int kHc = 4;
constexpr int kMixes = 32;      // mixes row stride (floats)
constexpr int kNMix = 24;       // (2 + hc) * hc for hc = 4
constexpr int kPreStride = 8;   // pre row stride (floats), lanes 0..3 written
constexpr int kPostStride = 8;  // post row stride (floats), lanes 0..3 written
constexpr int kCombStride = 64; // comb row stride (floats), lanes 0..15 written
constexpr int kPreLanes = 4;
constexpr int kPostLanes = 4;
constexpr int kCombLanes = 16;
constexpr int kWin = 16;
constexpr int kDim = 256;       // multiple of 32, synthetic
constexpr uint8_t kFill = 0xA5;

int g_failed = 0;
int g_passed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]\n", name);
    }
}

struct RawBuf {
    std::vector<uint8_t> b;
    explicit RawBuf(size_t bytes = 0, uint8_t v = 0) : b(bytes, v) {}
    uint8_t* data() { return b.data(); }
    const uint8_t* data() const { return b.data(); }
    size_t size() const { return b.size(); }
};

void put_f32(RawBuf& buf, size_t idx, float v) {
    static_assert(sizeof(float) == 4, "f32 expected");
    std::memcpy(buf.data() + idx * 4, &v, 4);
}

void put_i8(RawBuf& buf, size_t idx, int8_t v) { buf.data()[idx] = (uint8_t) v; }

// The output buffers of hc_msn_check_one (both the unfused reference pair and the fused pair).
struct Pair {
    RawBuf mx, pre, post, comb, pc, x, q, qd;
};

struct Buffers {
    int T = 1;
    bool q8 = true;
    Pair r, f;
};

RawBuf make_filled(size_t bytes, uint8_t fill) { return RawBuf(bytes, fill); }

// Models the fill block of hc_msn_check_one.  old_unfilled=true reproduces the production bug: only pre and
// pre_copy are pre-filled; post/comb/x/q/qd keep each allocation's dirty contents.
Buffers make_buffers(int T, bool q8, bool old_unfilled, uint8_t r_dirty, uint8_t f_dirty) {
    Buffers B;
    B.T = T;
    B.q8 = q8;
    const size_t n_mx = (size_t) T * kMixes * 4;
    const size_t n_pre = (size_t) T * kPreStride * 4;
    const size_t n_post = (size_t) T * kPostStride * 4;
    const size_t n_comb = (size_t) T * kCombStride * 4;
    const size_t n_x = (size_t) T * kDim * 4;
    const size_t n_q = (size_t) T * kDim;
    const size_t n_qd = (size_t) T * (kDim / 32) * 4;

    const uint8_t rp = old_unfilled ? r_dirty : kFill;
    const uint8_t fp = old_unfilled ? f_dirty : kFill;
    B.r.mx = make_filled(n_mx, 0);
    B.f.mx = make_filled(n_mx, 0);
    B.r.pre = make_filled(n_pre, kFill);
    B.f.pre = make_filled(n_pre, kFill);
    B.r.pc = make_filled(n_pre, kFill);
    B.f.pc = make_filled(n_pre, kFill);
    B.r.post = make_filled(n_post, rp);
    B.f.post = make_filled(n_post, fp);
    B.r.comb = make_filled(n_comb, rp);
    B.f.comb = make_filled(n_comb, fp);
    B.r.x = make_filled(n_x, rp);
    B.f.x = make_filled(n_x, fp);
    B.r.q = make_filled(q8 ? n_q : 0, rp);
    B.f.q = make_filled(q8 ? n_q : 0, fp);
    B.r.qd = make_filled(q8 ? n_qd : 0, rp);
    B.f.qd = make_filled(q8 ? n_qd : 0, fp);
    return B;
}

// Writes the cells the real hc_mix / hc_msn / hc_split_pre_norm kernels write, with deterministic bit patterns.
// `seed` differs only between reference and fused if a caller wants a planted discrepancy.
void kernel_write(Pair& P, int T, bool q8, uint32_t seed) {
    auto fv = [&](int t, int m, uint32_t salt) {
        uint32_t s = seed * 2654435761u + (uint32_t) t * 40503u + salt * 97u + (uint32_t) m;
        s = s * 1664525u + 1013904223u;
        const float v = (float) (int32_t) (s >> 8) / (float) (1 << 23) - 0.5f;
        return v;
    };
    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < kNMix; ++m) put_f32(P.mx, (size_t) t * kMixes + m, fv(t, m, 1));
        for (int l = 0; l < kPreLanes; ++l) put_f32(P.pre, (size_t) t * kPreStride + l, fv(t, l, 2));
        for (int l = 0; l < kPostLanes; ++l) put_f32(P.post, (size_t) t * kPostStride + l, fv(t, l, 3));
        for (int l = 0; l < kCombLanes; ++l) put_f32(P.comb, (size_t) t * kCombStride + l, fv(t, l, 4));
        for (int l = 0; l < kPreLanes; ++l) put_f32(P.pc, (size_t) t * kPreStride + l, fv(t, l, 5));
        for (int e = 0; e < kDim; ++e) put_f32(P.x, (size_t) t * kDim + e, fv(t, e, 6));
        if (q8) {
            for (int e = 0; e < kDim; ++e) put_i8(P.q, (size_t) t * kDim + e, (int8_t) ((t + e) & 0x7f));
            for (int e = 0; e < kDim / 32; ++e)
                put_f32(P.qd, (size_t) t * (kDim / 32) + e, fv(t, e, 7));
        }
    }
}

enum class Planted {
    kNone,
    kPreLane,
    kPostLane,
    kCombLane,
    kCombLastLane,
    kPostTail,
    kCombTail,
    kXLane,
    kQLane,
    kQdLane,
    kMixesLane,
};

void plant(Pair& P, int T, bool q8, Planted p) {
    const int t = T - 1;   // last token row catches per-row stride bugs
    switch (p) {
    case Planted::kNone: break;
    case Planted::kPreLane: put_f32(P.pre, (size_t) t * kPreStride + 2, 12345.0f); break;
    case Planted::kPostLane: put_f32(P.post, (size_t) t * kPostStride + 3, 12345.0f); break;
    case Planted::kCombLane: put_f32(P.comb, (size_t) t * kCombStride + 5, 12345.0f); break;
    case Planted::kCombLastLane: put_f32(P.comb, (size_t) t * kCombStride + kCombLanes - 1, 12345.0f); break;
    case Planted::kPostTail: put_f32(P.post, (size_t) t * kPostStride + kPostLanes, 12345.0f); break;
    case Planted::kCombTail: put_f32(P.comb, (size_t) t * kCombStride + kCombLanes, 12345.0f); break;
    case Planted::kXLane: put_f32(P.x, (size_t) t * kDim + kDim - 1, 12345.0f); break;
    case Planted::kQLane:
        if (q8) put_i8(P.q, (size_t) t * kDim + kDim - 1, (int8_t) 99);
        break;
    case Planted::kQdLane:
        if (q8) put_f32(P.qd, (size_t) t * (kDim / 32) + (kDim / 32) - 1, 12345.0f);
        break;
    case Planted::kMixesLane: put_f32(P.mx, (size_t) t * kMixes + kNMix - 1, 12345.0f); break;
    }
}

struct CompareResult {
    bool ok = true;
    std::string first_fail;
};

// Mirrors hc_msn_check_one's compare order and full-buffer memcmp.
CompareResult compare_all(const Buffers& B) {
    struct Sec {
        const char* name;
        const RawBuf* r;
        const RawBuf* f;
    };
#ifdef STRATA_NEGCTL_DS4_HC_MSN_SKIP_CMP
    const bool skip_post_comb = true;
#else
    const bool skip_post_comb = false;
#endif
    const Sec secs[] = {
        {"mixes", &B.r.mx, &B.f.mx},
        {"pre", &B.r.pre, &B.f.pre},
        {"post", &B.r.post, &B.f.post},
        {"comb", &B.r.comb, &B.f.comb},
        {"pre_copy", &B.r.pc, &B.f.pc},
        {"x", &B.r.x, &B.f.x},
        {"q", &B.r.q, &B.f.q},
        {"qd", &B.r.qd, &B.f.qd},
    };
    CompareResult out;
    for (const Sec& s : secs) {
        const bool is_post_comb = std::strcmp(s.name, "post") == 0 || std::strcmp(s.name, "comb") == 0;
        if (s.r->size() == 0 && s.f->size() == 0) continue;   // q8 disabled
        if (skip_post_comb && is_post_comb) continue;
        bool eq = s.r->size() == s.f->size() &&
                  (s.r->size() == 0 ||
                   std::memcmp(s.r->data(), s.f->data(), s.r->size()) == 0);
        if (!eq) {
            out.ok = false;
            out.first_fail = std::string("hc_msn_check mismatch in ") + s.name + " (T=" + std::to_string(B.T) + ")";
            return out;
        }
    }
    return out;
}

CompareResult run_case(int T, bool q8, bool old_unfilled, uint8_t r_dirty, uint8_t f_dirty, Planted p) {
    Buffers B = make_buffers(T, q8, old_unfilled, r_dirty, f_dirty);
    // Reference path: hc_mix + hc_split_pre_norm.  Fused path: hc_msn (both write the same cells/values).
    kernel_write(B.r, T, q8, 1);
    kernel_write(B.f, T, q8, 1);
    plant(B.f, T, q8, p);
    return compare_all(B);
}

// 1. Root-cause reproduction: with the old partial pre-fill, independent dirty allocations leave different
//    uninitialised post/comb tails -> the self-check fails on post or comb even when every written lane matches.
void test_defect_repro_old_unfilled() {
    for (int T : {1, kWin}) {
        const CompareResult res = run_case(T, true, /*old_unfilled=*/true, 0xA5, 0x5A, Planted::kNone);
        check(!res.ok, "old_unfilled_must_fail");
        check(res.first_fail.find("post") != std::string::npos ||
                  res.first_fail.find("comb") != std::string::npos,
              "old_unfilled_fails_on_post_or_comb");
        // Only the unwritten tail differs: zeroing both tails after the kernels makes the same compare pass.
        // (Equivalent to the new fill for the tail lanes.)
        Buffers B = make_buffers(T, true, /*old_unfilled=*/true, 0xA5, 0x5A);
        kernel_write(B.r, T, true, 1);
        kernel_write(B.f, T, true, 1);
        for (int t = 0; t < T; ++t) {
            for (int l = kPostLanes; l < kPostStride; ++l) {
                put_f32(B.r.post, (size_t) t * kPostStride + l, 0.0f);
                put_f32(B.f.post, (size_t) t * kPostStride + l, 0.0f);
            }
            for (int l = kCombLanes; l < kCombStride; ++l) {
                put_f32(B.r.comb, (size_t) t * kCombStride + l, 0.0f);
                put_f32(B.f.comb, (size_t) t * kCombStride + l, 0.0f);
            }
        }
        check(compare_all(B).ok, "written_lanes_only_match");
    }
}

// 2. Positive control for the fix: every output buffer filled 0xA5 in both allocations, so unwritten tails are
//    identical and the bitwise check passes for T=1 and T=kWin, with and without q8.
void test_fixed_fill_passes() {
    for (int T : {1, kWin}) {
        for (bool q8 : {false, true}) {
#ifdef STRATA_NEGCTL_DS4_HC_MSN_UNFILLED
            const bool old_unfilled = true;
#else
            const bool old_unfilled = false;
#endif
            const CompareResult res = run_case(T, q8, old_unfilled, 0xA5, 0x5A, Planted::kNone);
            check(res.ok, "fixed_fill_selfcheck_passes");
            if (!res.ok) std::fprintf(stderr, "  unexpected: %s\n", res.first_fail.c_str());
        }
    }
}

// 3. Planted wrong-value controls in every written section (including the last comb lane and last token row)
//    must be caught; a write into the formerly-uninitialised tail is caught too because both buffers were 0xA5.
void test_planted_wrong_values_caught() {
    const Planted plants[] = {
        Planted::kMixesLane, Planted::kPreLane,   Planted::kPostLane, Planted::kCombLane,
        Planted::kCombLastLane, Planted::kPostTail, Planted::kCombTail, Planted::kXLane,
        Planted::kQLane,     Planted::kQdLane,
    };
    for (int T : {1, kWin}) {
        for (Planted p : plants) {
            const CompareResult res = run_case(T, true, /*old_unfilled=*/false, kFill, kFill, p);
            check(!res.ok, "planted_wrong_value_must_fail");
        }
        // q8 disabled skips q/qd checks; a wrong x still fails.
        const CompareResult res = run_case(T, false, /*old_unfilled=*/false, kFill, kFill, Planted::kXLane);
        check(!res.ok, "planted_x_fails_without_q8");
    }
}

// 4. Both q8=true and q8=false positive runs, and a real mismatch in one token of a kWin window fails only there.
void test_multi_token_row_precision() {
    for (bool q8 : {false, true}) {
#ifdef STRATA_NEGCTL_DS4_HC_MSN_UNFILLED
        const bool old_unfilled = true;
#else
        const bool old_unfilled = false;
#endif
        check(run_case(kWin, q8, old_unfilled, kFill, kFill, Planted::kNone).ok,
              "kwin_multi_token_passes");
    }
    // Plant on row T/2, not only the last row, to prove row addressing in the model catches it (mutation below).
    Buffers B = make_buffers(kWin, true, false, kFill, kFill);
    kernel_write(B.r, kWin, true, 1);
    kernel_write(B.f, kWin, true, 1);
    put_f32(B.f.post, (size_t) (kWin / 2) * kPostStride + 1, 12345.0f);
    check(!compare_all(B).ok, "mid_row_post_mismatch_caught");
}

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string extract_function(const std::string& src, const std::string& sig) {
    const size_t p = src.find(sig);
    if (p == std::string::npos) return {};
    const size_t b = src.find('{', p);
    if (b == std::string::npos) return {};
    int depth = 0;
    for (size_t i = b; i < src.size(); ++i) {
        if (src[i] == '{') ++depth;
        else if (src[i] == '}') {
            if (--depth == 0) return src.substr(b, i - b + 1);
        }
    }
    return {};
}

// 5. Source-wiring: the actual hc_msn_check_one() must pre-fill every output buffer with 0xA5 before launching
//    the kernels, and must keep comparing post/comb/pre/pre_copy/x/q/qd.
void test_source_wiring() {
    const std::string cu = slurp(std::string(DS4_SRC_DIR) + "/ds4_model.cu");
    check(!cu.empty(), "read_ds4_model_cu");
    const std::string fn = extract_function(cu, "bool hc_msn_check_one(");
    check(!fn.empty(), "find_hc_msn_check_one");
    auto has = [&](const char* s) { return fn.find(s) != std::string::npos; };
    check(has("fill(r_pre") && has("fill(f_pre"), "source_fills_pre");
    check(has("fill(r_post") && has("fill(f_post"), "source_fills_post");
    check(has("fill(r_comb") && has("fill(f_comb"), "source_fills_comb");
    check(has("fill(r_pc") && has("fill(f_pc"), "source_fills_pre_copy");
    check(has("fill(r_x") && has("fill(f_x"), "source_fills_x");
    check(has("fill(r_q") && has("fill(f_q"), "source_fills_q");
    check(has("fill(r_qd") && has("fill(f_qd"), "source_fills_qd");
    check(has("mixes") && has("pre") && has("post") && has("comb") && has("pre_copy") && has("x") &&
              has("qd"),
          "source_compares_all_sections");
    check(has("hc_mix(") && has("hc_split_pre_norm(") && has("hc_msn("), "source_runs_ref_and_fused");
    check(has("cudaMemsetAsync(d.hc_cnt, 0"), "source_resets_cnt");
#ifdef STRATA_NEGCTL_DS4_HC_MSN_SRC_FILL
    // Planted source-control: claim one required fill is absent -> this MUST go red.
    check(!has("fill(r_post") && has("fill(f_post"), "negctl_source_missing_post_fill");
#endif
}

} // namespace

int main() {
    test_defect_repro_old_unfilled();
    test_fixed_fill_passes();
    test_planted_wrong_values_caught();
    test_multi_token_row_precision();
    test_source_wiring();

    if (g_failed != 0) {
        std::fprintf(stderr, "ds4_hc_msn_selfcheck_test: FAILED (%d passed, %d failed)\n", g_passed, g_failed);
        return 1;
    }
    std::printf("ds4_hc_msn_selfcheck_test: PASS (%d checks)\n", g_passed);
    return 0;
}
