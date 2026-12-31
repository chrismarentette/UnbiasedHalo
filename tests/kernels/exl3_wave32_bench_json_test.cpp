// Host-only regression test for the v2 paired-median bench JSON writer (no HIP/GPU).
// Emits a synthetic 7-rep report using the exact header-only writer used by tests/hip/exl3_wave32_bench.cu;
// tools/test_exl3_wave32_node2_prereg.py compiles/runs it and asserts json.loads + evaluate_bench PASS.
#include "../hip/exl3_wave32_bench_json.hpp"

#include <cstdio>

int main() {
    using namespace exl3_w32_bench_json;
    CaseReport cr;
    cr.name = "large_16384x8192_K4_T1";
    cr.k = 16384;
    cr.n = 8192;
    cr.K = 4;
    cr.T = 1;
    cr.gate = true;
    cr.ok = true;
    cr.stable = true;
    cr.reps_ok = true;
    cr.reps = 7;
    cr.ms = 330.2;
    cr.gbs = 203.3;
    cr.stream_ms = 292.1;
    cr.stream_gbs = 229.9;
    cr.ratio = 0.8844;
    cr.median_rep_ratio = 0.8844;
    cr.gbs_spread = 0.015;
    cr.stream_spread = 0.007;
    cr.tr_align_ok = 1;
    for (int i = 0; i < 7; ++i) {
        RepSample s;
        s.rep = static_cast<size_t>(i);
        s.gemv_first = (i % 2 == 0);
        s.ms = 329.5 + 0.4 * i;
        s.gbs = 202.8 + 0.3 * i;
        s.stream_ms = 291.0 + 0.5 * i;
        s.stream_gbs = 229.0 + 0.6 * i;
        s.ratio = 0.885 - 0.002 * i;
        cr.samples.push_back(s);
    }
    Report r;
    r.ok = true;
    r.reps = 7;
    r.iters = 30;
    r.stream_iters = 30;
    r.warmup_iters = 5;
    r.alignment_bytes = 4096;
    r.gate_ratio = 0.8844;
    r.gate_median_ratio = 0.8844;
    r.gate_gbs = 203.3;
    r.gate_stream_gbs = 229.9;
    r.gate_gbs_spread = 0.015;
    r.gate_stream_spread = 0.007;
    r.cases_json = format_case_json(cr);
    const std::string out = format_report_json(r);
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
