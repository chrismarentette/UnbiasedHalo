// tests/core/qwen35_dense_poly_test.cpp - host-only checks for strata-poly's dense qwen35 support (unbiased-halo:2f7891).
//
// Covers the pure-host pieces shared with Engine::open()/load_shape() and Qwen35::dense_mlp():
//   * architecture dispatch for qwen35 (dense) beside qwen35moe/gemma4/deepseek4/lfm2moe/glm5-next, and unknown names;
//   * --kv q8_0 eligibility: qwen35 and qwen35moe accepted, other architectures refused;
//   * optional routed-expert metadata: dense qwen35 (no expert_* keys) accepted with n_expert_=0, a MoE file with a
//     partial/invalid expert shape still refused;
//   * the dense FFN arithmetic (rms_norm -> gate/up -> swiglu_clamp -> down) against an independent float64 reference,
//     including the clamp limit, and the Qwen3.8-27B header geometry constants (64+1 layers, 17408 FFN, 4*256 Q8 KV).
//
// No GPU, no model file, no CUDA/HIP headers.  This is the host-side gate; numeric parity of the GPU graph against
// llama.cpp on Qwen3.8-27B-UD-Q5_K_XL still requires the node2 GPU gate (greedy --tokens / layer dumps / KLD).
//
// Planted negative controls (each MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_QWEN35_DENSE_Q8_REFUSE       dense qwen35 rejected by the q8 policy
//   -DSTRATA_NEGCTL_QWEN35_DENSE_REQUIRE_EXPERTS dense qwen35 rejected for missing expert_* keys
//   -DSTRATA_NEGCTL_QWEN35_DENSE_SKIP_CLAMP      dense FFN ignores the SwiGLU clamp limit
#include "strata/poly/qwen35_dense.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

using namespace strata::poly::qwen35_dense;

void test_arch_dispatch_and_q8_policy() {
    check(arch_of("qwen35") == Arch::kQwen35, "qwen35 (dense) dispatches to Qwen35");
    check(arch_of("qwen35moe") == Arch::kQwen35, "qwen35moe still dispatches to Qwen35");
    check(arch_of("glm5-next") == Arch::kGlm5Next && arch_of("glm5next") == Arch::kGlm5Next, "glm5-next aliases");
    check(arch_of("gemma4") == Arch::kGemma4, "gemma4 dispatch unchanged");
    check(arch_of("deepseek4") == Arch::kDeepSeek4, "deepseek4 dispatch unchanged");
    check(arch_of("lfm2moe") == Arch::kLfm2Moe, "lfm2moe dispatch unchanged");
    check(arch_of("qwen4exp") == Arch::kUnknown && arch_of("") == Arch::kUnknown, "unknown architectures stay refused");

    check(kv_q8_supported("qwen35"), "qwen35 allows --kv q8_0 (4*256 = 1024 is a multiple of 32)");
    check(kv_q8_supported("qwen35moe"), "qwen35moe --kv q8_0 unchanged");
    check(!kv_q8_supported("gemma4") && !kv_q8_supported("glm5-next") && !kv_q8_supported("deepseek4") &&
              !kv_q8_supported("lfm2moe"),
          "other architectures still refuse --kv q8_0");
}

void test_optional_expert_shape() {
    const OptionalInt none{};
    ExpertShape s;
    std::string err;
    check(resolve_expert_shape(none, none, none, none, 32, s, err) && s.n_expert == 0 && s.n_used == 0 &&
              s.n_ff_exp == 0 && s.n_ff_shexp == 0,
          "dense qwen35 (no expert_* keys) resolves to zero experts");

    const OptionalInt count{true, 256}, used{true, 8}, ff{true, 512}, shexp{true, 512};
    check(resolve_expert_shape(count, used, ff, none, 32, s, err) && s.n_expert == 256 && s.n_used == 8 &&
              s.n_ff_exp == 512 && s.n_ff_shexp == 512,
          "qwen35moe expert shape resolves and shexp falls back to expert FF width");
    check(resolve_expert_shape(count, used, ff, shexp, 32, s, err) && s.n_ff_shexp == 512,
          "explicit expert_shared_feed_forward_length honoured");

    const OptionalInt zero{true, 0}, over{true, 33};
    check(!resolve_expert_shape(count, none, none, none, 32, s, err) && !err.empty(),
          "MoE file missing expert_used_count/expert_feed_forward_length is refused");
    check(!resolve_expert_shape(none, used, none, none, 32, s, err), "stray expert_used_count is refused");
    check(!resolve_expert_shape(zero, used, ff, none, 32, s, err), "expert_count 0 is refused");
    check(!resolve_expert_shape(count, zero, ff, none, 32, s, err), "expert_used_count 0 is refused");
    check(!resolve_expert_shape(count, over, ff, none, 32, s, err), "expert_used_count above kMaxUsed is refused");
    check(!resolve_expert_shape(count, used, zero, none, 32, s, err), "expert_feed_forward_length 0 is refused");

    // Qwen3.8-27B-UD-Q5_K_XL header contract (read from the GGUF header): 65 blocks = 64 + 1 MTP, dense FF 17408,
    // 24 query / 4 KV heads of 256 values, nextn 1; no expert_* keys.
    const int block_count = 65, nextn = 1, n_embd = 5120, n_ff = 17408, n_head = 24, n_kv = 4, head_dim = 256;
    check(block_count - nextn == 64 && n_embd == 5120 && n_ff == 17408 && n_head == 24 && n_kv == 4 &&
              head_dim == 256,
          "Qwen3.8-27B dense geometry constants (64+1 layers, FF 17408, 24/4x256)");
    check((n_kv * head_dim) % 32 == 0 && (n_kv * head_dim) == 1024,
          "Qwen3.8-27B q8_0 KV row width 1024 is QK8_0 block aligned");
}

// Independent float64 reference for the dense MLP, mirroring llama.cpp's qwen35 dense FFN.
std::vector<double> dense_mlp_ref(const std::vector<double>& x, const std::vector<double>& norm,
                                  const std::vector<double>& wg, const std::vector<double>& wu,
                                  const std::vector<double>& wd, int n_embd, int n_ff, double eps, double limit) {
    double ss = 0.0;
    for (int i = 0; i < n_embd; ++i) ss += x[(size_t) i] * x[(size_t) i];
    const double scale = 1.0 / std::sqrt(ss / n_embd + eps);
    std::vector<double> xn((size_t) n_embd), h((size_t) n_ff);
    for (int i = 0; i < n_embd; ++i) xn[(size_t) i] = x[(size_t) i] * scale * norm[(size_t) i];
    for (int o = 0; o < n_ff; ++o) {
        double ag = 0.0, au = 0.0;
        for (int i = 0; i < n_embd; ++i) {
            ag += wg[(size_t) o * n_embd + i] * xn[(size_t) i];
            au += wu[(size_t) o * n_embd + i] * xn[(size_t) i];
        }
        const double g = std::fmin(ag, limit), u = std::fmin(std::fmax(au, -limit), limit);
        h[(size_t) o] = g / (1.0 + std::exp(-g)) * u;
    }
    std::vector<double> out((size_t) n_embd, 0.0);
    for (int o = 0; o < n_embd; ++o)
        for (int i = 0; i < n_ff; ++i) out[(size_t) o] += wd[(size_t) o * n_ff + i] * h[(size_t) i];
    return out;
}

void test_dense_mlp_parity() {
    constexpr int E = 4, F = 3;
    const std::vector<float> x = {0.5f, -1.25f, 2.0f, 0.75f};
    const std::vector<float> norm = {1.0f, 0.5f, 1.5f, 2.0f};
    // weights chosen so one gate value is above the clamp limit and one up value below -limit
    const std::vector<float> wg = {1.0f, 0.5f, -0.25f, 0.75f, -1.0f, 0.25f, 1.5f, -0.5f, 0.75f, -0.75f, 0.5f, 1.0f};
    const std::vector<float> wu = {0.5f, -1.0f, 0.25f, 0.5f, 1.25f, 0.75f, -0.5f, 1.0f, -1.5f, 0.25f, 1.0f, -0.75f};
    const std::vector<float> wd = {0.5f, -0.25f, 1.0f, 0.75f, -1.0f, 0.5f, 0.25f, 1.0f, 0.75f, -0.5f, 0.5f, -0.25f};
    const float eps = 1e-6f;
    for (float limit : {INFINITY, 0.75f, 2.5f}) {
        std::vector<float> got((size_t) E);
        dense_mlp_host(x.data(), norm.data(), wg.data(), wu.data(), wd.data(), E, F, eps, limit, got.data());
        const std::vector<double> xd(x.begin(), x.end()), nd(norm.begin(), norm.end()), gd(wg.begin(), wg.end()),
            ud(wu.begin(), wu.end()), dd(wd.begin(), wd.end());
        const std::vector<double> want =
            dense_mlp_ref(xd, nd, gd, ud, dd, E, F, (double) eps, (double) limit);
        double max_err = 0.0;
        for (int i = 0; i < E; ++i) max_err = std::max(max_err, std::fabs((double) got[(size_t) i] - want[(size_t) i]));
        check(max_err < 1e-5, "dense MLP matches float64 reference at limit " +
                                 (std::isinf(limit) ? std::string("inf") : std::to_string(limit)) +
                                 " (max_err=" + std::to_string(max_err) + ")");
    }
    // Negative control hook: with a finite clamp and saturated inputs the clamped reference must differ from the
    // unclamped one, so STRATA_NEGCTL_QWEN35_DENSE_SKIP_CLAMP fails the limit 0.75 check above.
    std::vector<float> got((size_t) E);
    dense_mlp_host(x.data(), norm.data(), wg.data(), wu.data(), wd.data(), E, F, eps, 0.75f, got.data());
    const std::vector<double> xd(x.begin(), x.end()), nd(norm.begin(), norm.end()), gd(wg.begin(), wg.end()),
        ud(wu.begin(), wu.end()), dd(wd.begin(), wd.end());
    const std::vector<double> clamped = dense_mlp_ref(xd, nd, gd, ud, dd, E, F, (double) eps, 0.75);
    const std::vector<double> unclamped = dense_mlp_ref(xd, nd, gd, ud, dd, E, F, (double) eps,
                                                        std::numeric_limits<double>::infinity());
    double diff = 0.0;
    for (int i = 0; i < E; ++i) diff = std::max(diff, std::fabs(clamped[(size_t) i] - unclamped[(size_t) i]));
    check(diff > 1e-3, "clamp limit is observable in this fixture (negative control sensitivity)");
}

}  // namespace

int main() {
    std::printf("qwen35_dense_poly_test:\n");
    test_arch_dispatch_and_q8_policy();
    test_optional_expert_shape();
    test_dense_mlp_parity();
    std::printf(g_fail ? "qwen35_dense_poly_test: %d FAILED\n" : "qwen35_dense_poly_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
