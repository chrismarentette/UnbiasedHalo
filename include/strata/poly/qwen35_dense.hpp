// include/strata/poly/qwen35_dense.hpp - host-side helpers for strata-poly's dense `qwen35` support.
//
// These are pure-host pieces shared by Engine::open()/load_shape() and the host unit test
// (tests/core/qwen35_dense_poly_test.cpp): architecture dispatch, the optional routed-expert metadata rule,
// the --kv q8_0 eligibility rule, and the dense FFN arithmetic the GPU path in qwen35.cpp mirrors.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace strata::poly::qwen35_dense {

enum class Arch { kUnknown, kGlm5Next, kQwen35, kGemma4, kDeepSeek4, kLfm2Moe };

inline Arch arch_of(const std::string& name) {
    if (name == "glm5-next" || name == "glm5next") return Arch::kGlm5Next;
    if (name == "qwen35moe" || name == "qwen35") return Arch::kQwen35;
    if (name == "gemma4") return Arch::kGemma4;
    if (name == "deepseek4") return Arch::kDeepSeek4;
    if (name == "lfm2moe") return Arch::kLfm2Moe;
    return Arch::kUnknown;
}

/// The Q8_0 KV cache uses qwen35's GDN/attention kernels (store_q8/store_q8_at, q8 attention reads); both the MoE
/// qwen35moe and the dense qwen35 layout share them.
inline bool kv_q8_supported(const std::string& name) {
#ifdef STRATA_NEGCTL_QWEN35_DENSE_Q8_REFUSE
    return name == "qwen35moe";   // planted negative control: dense qwen35 stays refused
#else
    return name == "qwen35moe" || name == "qwen35";
#endif
}

struct OptionalInt {
    bool present = false;
    long long value = 0;
};

struct ExpertShape {
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
};

/// Resolve the routed-expert metadata.  A dense architecture (qwen35) has none of the expert keys: all absent is
/// accepted with zero experts.  If any expert key is present, expert_count / expert_used_count /
/// expert_feed_forward_length must all be present and valid (a MoE file with a missing key is still refused).
inline bool resolve_expert_shape(const OptionalInt& count, const OptionalInt& used, const OptionalInt& ff,
                                 const OptionalInt& shexp, int max_used, ExpertShape& out, std::string& err) {
    out = {};
    err.clear();
#ifdef STRATA_NEGCTL_QWEN35_DENSE_REQUIRE_EXPERTS
    if (!count.present) {
        err = "expert_count is required";   // planted negative control: dense qwen35 wrongly refused
        return false;
    }
#endif
    if (!count.present && !used.present && !ff.present && !shexp.present) return true;
    if (!count.present || !used.present || !ff.present) {
        err = "expert_count, expert_used_count and expert_feed_forward_length must be present together";
        return false;
    }
    if (count.value <= 0) {
        err = "bad expert_count";
        return false;
    }
    if (used.value < 1 || used.value > max_used || used.value > count.value) {
        err = "bad expert_used_count";
        return false;
    }
    if (ff.value <= 0) {
        err = "bad expert_feed_forward_length";
        return false;
    }
    out.n_expert = (int) count.value;
    out.n_used = (int) used.value;
    out.n_ff_exp = (int) ff.value;
    out.n_ff_shexp = shexp.present ? (int) shexp.value : out.n_ff_exp;
    return true;
}

/// Host oracle for Qwen35::dense_mlp(): xn = rms_norm(x, norm, eps), gate = W_gate * xn, up = W_up * xn,
/// h = swiglu_clamp(gate, up, limit), out = W_down * h.  Matrices are row-major [n_out][n_in].  This is the exact
/// arithmetic the GPU path composes from rms_norm / lin / swiglu_clamp / lin, for host unit checks and future
/// dump comparisons; it is not used by the GPU engine itself.
inline void dense_mlp_host(const float* x, const float* norm, const float* w_gate, const float* w_up,
                           const float* w_down, int n_embd, int n_ff, float eps, float limit, float* out) {
    float ss = 0.f;
    for (int i = 0; i < n_embd; ++i) ss += x[i] * x[i];
    const float scale = 1.f / std::sqrt(ss / (float) n_embd + eps);
    std::vector<float> xn((size_t) n_embd), g((size_t) n_ff), u((size_t) n_ff), h((size_t) n_ff);
    for (int i = 0; i < n_embd; ++i) xn[i] = x[i] * scale * norm[i];
    for (int o = 0; o < n_ff; ++o) {
        float ag = 0.f, au = 0.f;
        for (int i = 0; i < n_embd; ++i) {
            ag += w_gate[(size_t) o * n_embd + i] * xn[i];
            au += w_up[(size_t) o * n_embd + i] * xn[i];
        }
        g[o] = ag;
        u[o] = au;
    }
#ifdef STRATA_NEGCTL_QWEN35_DENSE_SKIP_CLAMP
    (void) limit;
    const float lim = INFINITY;   // planted negative control: ignores the layer's SwiGLU clamp
#else
    const float lim = limit;
#endif
    for (int o = 0; o < n_ff; ++o) {
        const float gc = std::min(g[o], lim);
        const float uc = std::min(std::max(u[o], -lim), lim);
        h[o] = gc / (1.f + std::exp(-gc)) * uc;
    }
    for (int o = 0; o < n_embd; ++o) {
        float a = 0.f;
        for (int i = 0; i < n_ff; ++i) a += w_down[(size_t) o * n_ff + i] * h[i];
        out[o] = a;
    }
}

}  // namespace strata::poly::qwen35_dense
