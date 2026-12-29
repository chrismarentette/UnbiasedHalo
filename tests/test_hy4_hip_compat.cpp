// Host-only compatibility test for src/hy4flash/ headers under HIP defines.
// Verifies pure-host headers (hy4_json.h, hy4_sampling.h, hy4_manifest.h, hy4_engram.h)
// compile and run cleanly with -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 without ROCm headers.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "hy4_engram.h"
#include "hy4_json.h"
#include "hy4_manifest.h"
#include "hy4_sampling.h"

#ifdef STRATA_NEGCTL_HY4_HIP_COMPAT
static_assert(false, "STRATA_NEGCTL_HY4_HIP_COMPAT: intentional compile-time negative control");
#endif

static void test_json() {
    const std::string src = R"({"arch":"gfx1151","layers":42,"ok":true,"arr":[1,2,3]})";
    hy4::JVal root = hy4::json_parse(src);
    assert(root.at("arch").s == "gfx1151");
    assert(root.at("layers").i() == 42);
    assert(root.at("ok").b == true);
    assert(root.at("arr").size() == 3);
    assert(root.at("arr")[2].i() == 3);
    assert(root.get("missing") == nullptr);
}

static void test_sampling() {
    hy4::SampleOpts opts;
    assert(opts.greedy());
    assert(!opts.penalties());

    opts.temperature = 1.0f;
    opts.top_k = 3;
    assert(!opts.greedy());

    const int32_t ids[4] = {10, 20, 30, 40};
    const float scores[4] = {1.0f, 3.0f, 2.0f, 0.5f};
    std::vector<int32_t> hist;
    hy4::SparseDist dist;
    hy4::compute_dist_cand(ids, scores, 4, opts, hist, dist);
    assert(dist.size() == 3);
    double sum = 0.0;
    for (const auto& kv : dist) sum += kv.second;
    assert(std::fabs(sum - 1.0) < 1e-6);
    assert(dist[0].first == 20);
}

static void test_manifest_and_engram() {
    hy4::TInfo ti;
    ti.shape = {128, 256};
    assert(ti.rows() == 128);
    assert(ti.cols() == 256);

    hy4::Cfg cfg;
    assert(cfg.n_layers == 42);
    assert(cfg.hidden == 3072);

    static_assert(hy4::ENGRAM_MODULES == 4, "ENGRAM_MODULES mismatch");
    static_assert(hy4::ENGRAM_ROW_BYTES == 100, "ENGRAM_ROW_BYTES mismatch");
    hy4::EngramMeta em;
    assert(em.n_mod == 0);
    assert(em.n_gram == 3);
}

int main() {
#if !defined(STRATA_USE_HIP) || !defined(__HIP_PLATFORM_AMD__)
    static_assert(false, "Expected -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1");
#endif
    test_json();
    test_sampling();
    test_manifest_and_engram();
    std::puts("test_hy4_hip_compat: PASS");
    return 0;
}
