// src/ik2/ik2_logpos.hpp - IK2_LOGPOS / STRATA_LOGPOS teacher-forced TSV writer & quant_quality CLI compatibility.
//
// Row format matches Verifier::window_logprobs (src/core/verify.cpp):
//   pos \t tgt \t logp(tgt) \t argmax \t logp(argmax) \t (argmax==tgt) \t logp(extra) \t logp(tgt|!extra) [\t id:logp ...]
// Natural logs throughout, computed in double precision via log-sum-exp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

inline const char* ik2_logpos_env_path() {
    const char* p = std::getenv("IK2_LOGPOS");
    if (p != nullptr && *p != '\0') return p;
    p = std::getenv("STRATA_LOGPOS");
    return (p != nullptr && *p != '\0') ? p : nullptr;
}

inline int ik2_logpos_env_topk() {
    const char* v = std::getenv("IK2_LOGPOS_TOPK");
    if (v == nullptr || *v == '\0') v = std::getenv("STRATA_LOGPOS_TOPK");
    return v != nullptr && *v != '\0' ? std::max(0, std::min(256, std::atoi(v))) : 0;
}

inline int32_t ik2_logpos_env_extra(int n_vocab, const std::vector<int>& eos_ids) {
    const char* v = std::getenv("IK2_LOGPOS_EXTRA");
    if (v == nullptr || *v == '\0') v = std::getenv("STRATA_LOGPOS_EXTRA");
    if (v != nullptr && *v != '\0') return (int32_t) std::atoi(v);
    if (!eos_ids.empty() && eos_ids[0] >= 0 && eos_ids[0] < n_vocab) return (int32_t) eos_ids[0];
    if (n_vocab > 248046) return (int32_t) 248046;
    if (n_vocab > 199999) return (int32_t) 199999;
    return -1;
}

inline bool ik2_logpos_write_rows(const float* logits, int T, int n_vocab, int64_t pos0, const int* targets,
                                  int32_t extra_id, int topk, std::FILE* out, std::string& err) {
    if (logits == nullptr || n_vocab <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "ik2_logpos_write_rows: invalid arguments";
        return false;
    }
    const int k_out = std::max(0, std::min(std::min(256, n_vocab), topk));
    std::vector<int32_t> order;
    if (k_out > 0) order.resize((size_t) n_vocab);
    for (int t = 0; t < T; ++t) {
        const float* row = logits + (size_t) t * (size_t) n_vocab;
        const int32_t tgt = (int32_t) targets[t];
        if (tgt < 0 || tgt >= n_vocab) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < (int64_t) n_vocab; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = (double) row[top];
        if (!std::isfinite(maxv)) {
            err = "ik2_logpos_write_rows: non-finite logits";
            return false;
        }
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < (int64_t) n_vocab;
        double sum = 0.0, sum_without = 0.0;
        for (int64_t v = 0; v < (int64_t) n_vocab; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        if (!std::isfinite(lse)) {
            err = "ik2_logpos_write_rows: non-finite log-sum-exp";
            return false;
        }
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without))
                                   : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        if (k_out > 0) {
            for (int64_t v = 0; v < (int64_t) n_vocab; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + k_out, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < k_out; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

template <typename NextFn, typename DieFn>
inline bool ik2_logpos_compat_arg(const std::string& a, NextFn&& next, int& chunk, std::vector<int>& eos_ids,
                                  std::string& drafting, int& kv_cli, DieFn&& die_fn) {
    if (a == "--kv") {
        const std::string v = next();
        if (v == "f16" || v == "fp16") kv_cli = 0;
        else if (v == "fp8" || v == "e4m3") kv_cli = 1;
        else if (v == "q4") kv_cli = 2;
        else die_fn("unknown --kv=" + v + " (expected q4, fp8 or f16)");
        return true;
    }
    if (a == "--prefill") {
        const std::string v = next();
        if (v != "auto") {
            const int n = std::atoi(v.c_str());
            if (n > 0) chunk = n;
        }
        return true;
    }
    if (a == "--suffix-draft") {
        if (std::atoi(next().c_str()) == 0) drafting = "off";
        return true;
    }
    if (a == "--eos-ids") {
        const std::string v = next();
        for (const char* p = v.c_str(); *p;) {
            eos_ids.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
        return true;
    }
    if (a == "--expert-cache" || a == "--adapt-every" || a == "--pcie-frac" || a == "--prompt-cache" ||
        a == "--short-read" || a == "--resident-budget-gib" || a == "--expert-profile" ||
        a == "--prompt-cache-every" || a == "--conversation-cache-mib") {
        (void) next();
        return true;
    }
    if (a == "--resident-experts" || a == "--resident-cpu-experts" || a == "--vision") {
        return true;
    }
    return false;
}
