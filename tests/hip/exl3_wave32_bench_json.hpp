// tests/hip/exl3_wave32_bench_json.hpp - host-side JSON formatting for tests/hip/exl3_wave32_bench.cu.
// Header-only (no HIP/GPU dependency) so the exact v2 paired-median JSON writer is prevalidated on node3:
// the previous fixed char[512] case buffer silently truncated the 7-rep object mid-string and made the
// microbench JSON unparseable. All formatting here uses dynamically sized std::string buffers.
#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace exl3_w32_bench_json {

struct RepSample {
    size_t rep = 0;
    bool gemv_first = false;
    double ms = 0.0;
    double gbs = 0.0;
    double stream_ms = 0.0;
    double stream_gbs = 0.0;
    double ratio = 0.0;
};

struct CaseReport {
    std::string name;
    int k = 0;
    int n = 0;
    int K = 0;
    int T = 0;
    bool gate = false;
    bool ok = false;
    bool stable = false;
    bool reps_ok = false;
    int reps = 0;
    double ms = 0.0;
    double gbs = 0.0;
    double stream_ms = 0.0;
    double stream_gbs = 0.0;
    double ratio = 0.0;
    double median_rep_ratio = 0.0;
    double gbs_spread = 0.0;
    double stream_spread = 0.0;
    unsigned long long tr_align_ok = 0;
    std::vector<RepSample> samples;
};

inline std::string format_string(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int need = std::vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return std::string();
    }
    std::string out(static_cast<size_t>(need) + 1, '\0');
    std::vsnprintf(out.data(), out.size(), fmt, ap2);
    va_end(ap2);
    out.resize(static_cast<size_t>(need));
    return out;
}

inline std::string format_case_json(const CaseReport& c) {
    std::string reps_json;
    for (size_t i = 0; i < c.samples.size(); ++i) {
        const RepSample& s = c.samples[i];
        reps_json += format_string(
            "%s{\"rep\": %zu, \"gemv_first\": %s, \"ms\": %.4f, \"gbs\": %.3f, "
            "\"stream_ms\": %.4f, \"stream_gbs\": %.3f, \"ratio\": %.4f}",
            i ? ", " : "", s.rep, s.gemv_first ? "true" : "false", s.ms, s.gbs,
            s.stream_ms, s.stream_gbs, s.ratio);
    }
    return format_string(
        "  {\"name\": \"%s\", \"k\": %d, \"n\": %d, \"K\": %d, \"T\": %d, \"gate\": %s, "
        "\"ok\": %s, \"stable\": %s, \"reps_ok\": %s, \"reps\": %d, "
        "\"ms\": %.4f, \"gbs\": %.3f, \"stream_ms\": %.4f, \"stream_gbs\": %.3f, "
        "\"ratio\": %.4f, \"median_rep_ratio\": %.4f, \"gbs_spread\": %.4f, "
        "\"stream_spread\": %.4f, \"tr_align_ok\": %llu, \"samples\": [%s]}",
        c.name.c_str(), c.k, c.n, c.K, c.T, c.gate ? "true" : "false",
        c.ok ? "true" : "false", c.stable ? "true" : "false", c.reps_ok ? "true" : "false",
        c.reps, c.ms, c.gbs, c.stream_ms, c.stream_gbs,
        c.ratio, c.median_rep_ratio, c.gbs_spread, c.stream_spread,
        c.tr_align_ok, reps_json.c_str());
}

struct Report {
    bool ok = false;
    int reps = 0;
    int iters = 0;
    int stream_iters = 0;
    int warmup_iters = 0;
    size_t alignment_bytes = 0;
    double gate_ratio = 0.0;
    double gate_median_ratio = 0.0;
    double gate_gbs = 0.0;
    double gate_stream_gbs = 0.0;
    double gate_gbs_spread = 0.0;
    double gate_stream_spread = 0.0;
    std::string cases_json;
};

inline std::string format_report_json(const Report& r) {
    return format_string(
        "{\"ok\": %s, \"bench_protocol\": \"v2-paired-median\", "
        "\"gate\": \"T1_large_median_gbs>=0.85*median_stream_gbs AND median_rep_ratio>=0.85\", "
        "\"threshold\": 0.85, \"max_spread\": 0.05, \"reps\": %d, \"iters\": %d, "
        "\"stream_iters\": %d, \"warmup_iters\": %d, \"alignment_bytes\": %zu, "
        "\"seed\": \"0x9e3779b97f4a7c15 ^ words\", "
        "\"gate_ratio\": %.4f, \"gate_median_ratio\": %.4f, \"gate_gbs\": %.3f, "
        "\"gate_stream_gbs\": %.3f, \"gate_gbs_spread\": %.4f, \"gate_stream_spread\": %.4f, "
        "\"cases\": [\n%s\n]}\n",
        r.ok ? "true" : "false", r.reps, r.iters, r.stream_iters, r.warmup_iters, r.alignment_bytes,
        r.gate_ratio, r.gate_median_ratio, r.gate_gbs, r.gate_stream_gbs,
        r.gate_gbs_spread, r.gate_stream_spread, r.cases_json.c_str());
}

}  // namespace exl3_w32_bench_json
