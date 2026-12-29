// Wiring and boundary-decision unit test for unbiased-halo:5b43d8.
//
// Verifies:
//   1. tkp_launch_ok(pos_start, T, DSA_TOPK=2048, scratch_words=2052+max_ctx)
//      accepts valid decode shapes and declines T=9, pos_start=16383, and
//      short scratch (T*2568 - 1).
//   2. ncx_main.cu wires ncx::launch_topk_par in the det_topk branch with
//      scratch_words = (size_t)2052 + (size_t)max_ctx and fallback preserved.
//   3. ncx_main.cu calls ncx::launch_gdp_in_iq6 without a !defined(STRATA_USE_HIP)
//      guard so the HIP dispatch path is enabled.
//
// Negctls (must fail/exit non-zero):
//   -DNEGCTL_WIRE_TOPK_PAR_T9
//   -DNEGCTL_WIRE_TOPK_PAR_SHORT_SCRATCH

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

constexpr int kTkpChunk = 4096;
constexpr int kTkpMaxChunks = 256;
constexpr int kTkpRowWords = 2048 + 8 + 2 * kTkpMaxChunks;  // 2568
constexpr int kDsaTopk = 2048;

// Exact mirror of ncx::dsapp::tkp_launch_ok (ncx_topk_par.cuh:13-19).
bool tkp_launch_ok(int pos_start, int T, int topk, size_t scratch_words) {
    if (T <= 0 || T > 8 || topk <= 0) return false;
    if (pos_start < 4 * kTkpChunk || pos_start < topk) return false;
    if (pos_start > kTkpMaxChunks * kTkpChunk - T) return false;
    const int chunks = (pos_start + T + kTkpChunk - 1) / kTkpChunk;
    return chunks <= kTkpMaxChunks && scratch_words >= static_cast<size_t>(T) * kTkpRowWords;
}

bool read_file(const char* path, std::string* out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    *out = oss.str();
    return true;
}

bool test_wiring_guard_decisions() {
    const int min_pos = 4 * kTkpChunk;  // 16384
    const size_t min_ctx_for_t8 = 18492;  // 2052 + 18492 == 20544 == 8 * 2568

    // Valid production decode shapes: T in [1..8], pos_start >= 16384, topk = 2048.
    for (int T = 1; T <= 8; ++T) {
        const size_t scratch_words = static_cast<size_t>(2052) + min_ctx_for_t8;
        if (!tkp_launch_ok(min_pos, T, kDsaTopk, scratch_words)) {
            std::fprintf(stderr, "FAIL: expected tkp_launch_ok=true for T=%d scratch=%zu\n", T, scratch_words);
            return false;
        }
    }

    // Exact threshold for T=8: max_ctx = 18492 accepts, 18491 declines.
    if (!tkp_launch_ok(min_pos, 8, kDsaTopk, static_cast<size_t>(2052) + 18492)) {
        std::fprintf(stderr, "FAIL: expected T=8 max_ctx=18492 to pass\n");
        return false;
    }
    if (tkp_launch_ok(min_pos, 8, kDsaTopk, static_cast<size_t>(2052) + 18491)) {
        std::fprintf(stderr, "FAIL: expected T=8 max_ctx=18491 to decline\n");
        return false;
    }

    // Declines pos_start = 16383.
    if (tkp_launch_ok(min_pos - 1, 1, kDsaTopk, static_cast<size_t>(2052) + 32768)) {
        std::fprintf(stderr, "FAIL: expected pos_start=16383 to decline\n");
        return false;
    }

    // Declines T = 9 (prefill/oversize).
    const bool t9_ok = tkp_launch_ok(min_pos, 9, kDsaTopk, static_cast<size_t>(2052) + 65536);
#ifdef NEGCTL_WIRE_TOPK_PAR_T9
    if (!t9_ok) {
        std::fprintf(stderr, "NEGCTL FAIL: T=9 was rejected as expected\n");
        return false;
    }
#else
    if (t9_ok) {
        std::fprintf(stderr, "FAIL: expected T=9 to decline\n");
        return false;
    }
#endif

    // Declines short scratch (T * 2568 - 1).
    const bool short_ok = tkp_launch_ok(min_pos, 8, kDsaTopk, static_cast<size_t>(8) * kTkpRowWords - 1);
#ifdef NEGCTL_WIRE_TOPK_PAR_SHORT_SCRATCH
    if (!short_ok) {
        std::fprintf(stderr, "NEGCTL FAIL: short scratch was rejected as expected\n");
        return false;
    }
#else
    if (short_ok) {
        std::fprintf(stderr, "FAIL: expected short scratch to decline\n");
        return false;
    }
#endif

    return true;
}

bool test_ncx_main_source_wiring() {
#ifdef NCX_MAIN_CU_PATH
    const char* path = NCX_MAIN_CU_PATH;
#else
    const char* path = "third_party/strata-nemochonk/src/nemochonk/ncx/ncx_main.cu";
#endif
    std::string src;
    if (!read_file(path, &src)) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path);
        return false;
    }

    // 1. launch_topk_par wired with scratch_words = (size_t)2052 + (size_t)max_ctx and fallback.
    if (src.find("const bool par_done = topk_fast && ncx::launch_topk_par(") == std::string::npos) {
        std::fprintf(stderr, "FAIL: missing topk_fast && ncx::launch_topk_par callsite\n");
        return false;
    }
    if (src.find("d_idx_topk_scratch, (size_t)2052 + (size_t)max_ctx, st);") == std::string::npos) {
        std::fprintf(stderr, "FAIL: missing d_idx_topk_scratch / (size_t)2052 + (size_t)max_ctx argument\n");
        return false;
    }
    if (src.find("if (!par_done) {") == std::string::npos) {
        std::fprintf(stderr, "FAIL: missing !par_done fallback branch\n");
        return false;
    }

    // 2. launch_gdp_in_iq6 must not be guarded out by #if !defined(STRATA_USE_HIP).
    const size_t iq6_pos = src.find("ncx::launch_gdp_in_iq6(");
    if (iq6_pos == std::string::npos) {
        std::fprintf(stderr, "FAIL: missing ncx::launch_gdp_in_iq6 callsite\n");
        return false;
    }
    const size_t window_start = iq6_pos > 600 ? iq6_pos - 600 : 0;
    const std::string before = src.substr(window_start, iq6_pos - window_start);
    if (before.find("#if !defined(STRATA_USE_HIP)") != std::string::npos) {
        std::fprintf(stderr, "FAIL: launch_gdp_in_iq6 is still guarded by !defined(STRATA_USE_HIP)\n");
        return false;
    }

    // 3. wide_step must be enabled for pack.is_gguf and pass prebaked=pack.is_gguf at both callsites.
#ifdef NEGCTL_WIRE_WIDE_STEP_PREBAKED
    const bool wstep_enabled = src.find("const bool use_wstep = !pack.is_gguf &&") != std::string::npos;
    if (!wstep_enabled) {
        std::fprintf(stderr, "NEGCTL FAIL: use_wstep is no longer gated out by !pack.is_gguf\n");
        return false;
    }
#else
    if (src.find("const bool use_wstep = wstep_env &&") == std::string::npos) {
        std::fprintf(stderr, "FAIL: use_wstep must not be gated out by !pack.is_gguf\n");
        return false;
    }
    if (src.find("rp0, nw0, out0, rp1, nw1, out1, T, H, EPS, st, pack.is_gguf);") == std::string::npos) {
        std::fprintf(stderr, "FAIL: flush_wstep launch_wide_step missing prebaked=pack.is_gguf\n");
        return false;
    }
    if (src.find("l.f_read, l.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr, T, H, EPS, st, pack.is_gguf);") == std::string::npos) {
        std::fprintf(stderr, "FAIL: mixer_body launch_wide_step missing prebaked=pack.is_gguf\n");
        return false;
    }
#endif

    return true;
}

}  // namespace

int main() {
    if (!test_wiring_guard_decisions()) return 1;
    if (!test_ncx_main_source_wiring()) return 1;
    std::printf("PASS: test_ncx_wire_topk_iq6 (guard=OK, wiring=OK)\n");
    return 0;
}
