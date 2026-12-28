// tests/prefill/hc_pad_policy_test.cpp - CPU-only unit test for Bug 2 (hc_pad + STRATA_HIP_PROMPT_F16 guard).
#include "strata/prefill/hc_pad_policy.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

using strata::prefill::hc_pad_active;
using strata::prefill::hc_pad_ldx;

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
    constexpr int64_t D = 10240;
    constexpr int64_t XN_PAD = 64;

    // 1. Exhaustive 8-case truth table for hc_pad_active(pf_hcdown, hcd_exact, f16_io)
    for (bool pf : {false, true}) {
        for (bool exact : {false, true}) {
            for (bool f16_io : {false, true}) {
#if defined(STRATA_NEGCTL_HC_PAD)
                const bool got = (pf || exact);  // pre-fix bug: missing !f16_io
#else
                const bool got = hc_pad_active(pf, exact, f16_io);
#endif
                const bool want = !f16_io && (pf || exact);
                check(got == want, "hc_pad_active truth table mismatch");
                if (f16_io) {
                    check(!got, "hc_pad_active must be false whenever f16_io is true");
                }
            }
        }
    }

    // 2. Stride helper checks (bit-exact preservation when f16_io=false; unpadded when f16_io=true)
    check(hc_pad_ldx(D, XN_PAD, false, true, false, 128, 64, false, false) == D + XN_PAD,
          "hcd_exact with f16_io=false keeps padded stride");
    check(hc_pad_ldx(D, XN_PAD, true, false, false, 128, 64, false, false) == D + XN_PAD,
          "pf_hcdown with f16_io=false keeps padded stride");
    check(hc_pad_ldx(D, XN_PAD, false, false, false, 128, 64, false, false) == D,
          "both flags off keeps unpadded stride");
    check(hc_pad_ldx(D, XN_PAD, false, true, true, 128, 64, false, false) == D,
          "hcd_exact with f16_io=true must force unpadded stride");
    check(hc_pad_ldx(D, XN_PAD, true, false, true, 128, 64, false, false) == D,
          "pf_hcdown with f16_io=true must force unpadded stride");
    check(hc_pad_ldx(D, XN_PAD, true, true, true, 512, 32, false, false) == D,
          "both flags on with f16_io=true must force unpadded stride");
    check(hc_pad_ldx(D, XN_PAD, true, true, false, 63, 32, false, false) == D,
          "T < 64 keeps unpadded stride");
    check(hc_pad_ldx(D, XN_PAD, true, true, false, 128, 64, true, false) == D,
          "gr_unfused keeps unpadded stride");
    check(hc_pad_ldx(D, XN_PAD, true, true, false, 128, 64, false, true) == D,
          "xn16_lo keeps unpadded stride");

    // 3. Verify live src/prefill/prefill.cpp has no unguarded hc_pad() calls
    const std::string cpp_path = (argc > 1) ? std::string(argv[1]) : std::string("src/prefill/prefill.cpp");
    const std::string src = read_text(cpp_path);
    check(!src.empty(), "must be able to read prefill.cpp");
    if (!src.empty()) {
        check(src.find("hc_pad_policy.hpp") != std::string::npos,
              "prefill.cpp must include hc_pad_policy.hpp");
        check(src.find("inline bool hc_pad() {") == std::string::npos,
              "prefill.cpp must not keep unguarded 0-arg hc_pad()");
        check(src.find("hc_pad()") == std::string::npos,
              "prefill.cpp must have zero 0-arg hc_pad() calls");
        check(src.find("hc_pad_active(pf_hcdown(), hcd_exact(), f16_io)") != std::string::npos,
              "prefill.cpp must guard hc_pad via hc_pad_active(..., f16_io)");
        check(src.find("hc_pad_ldx(D, XN_PAD, pf_hcdown(), hcd_exact(), m.f16_io") != std::string::npos,
              "prefill.cpp must compute ldx via hc_pad_ldx(..., m.f16_io, ...)");
        check(src.find("if (!m.f16_io && wd->q8_scale == nullptr && ldx != D && !pf_hcdown())") != std::string::npos,
              "prefill.cpp bf16_hcd_exact branch must explicitly guard !m.f16_io");
        check(src.find("else if (!m.f16_io && wd->q8_scale == nullptr && ldx != D)") != std::string::npos,
              "prefill.cpp strata_pf_hcdown_bf16 branch must explicitly guard !m.f16_io");
    }

    std::printf("hc_pad_policy_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
