// tests/prefill/exl3_prompt_graph_test.cpp - host-only tests for the EXL3 prompt/fp16-dequant path,
// graph-capture zone/node-budget guard, and per-expert v8 placement/peer-refusal policy.
//
// Planted negative controls (compile with -D... -> MUST exit rc=1 with a failing check):
//   -DSTRATA_NEGCTL_EXL3_LAYOUT_IGNORE_UNIFORM   (claims variable v8 blobs are uniform)
//   -DSTRATA_NEGCTL_EXL3_PEER_ALLOW_V8           (peer mode allowed on non-uniform v8)
//   -DSTRATA_NEGCTL_EXL3_PLACEMENT_SLOT_OVERLAP  (zero-room/overlapping VRAM slots)
//   -DSTRATA_NEGCTL_EXL3_PLACEMENT_HOOK_SKIP     (placement hooks not invoked)
//   -DSTRATA_NEGCTL_EXL3_PROMPT_BAD_LAYOUT       (invalid/overlapping layout accepted)
//   -DSTRATA_NEGCTL_EXL3_PROMPT_DEQUANT_PER_ROW  (dequantizes W once per routed row)
//   -DSTRATA_NEGCTL_EXL3_GRAPH_ALLOW_HOST_PREP   (host-only ops allowed inside capture)
//   -DSTRATA_NEGCTL_EXL3_GRAPH_NODE_CAP=N        (lowers HIP graph node cap)
#include "strata/prefill/exl3_layout.hpp"
#include "strata/prefill/exl3_prompt.hpp"
#include "strata/prefill/exl3_prompt_graph.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::prefill::exl3;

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

V8LayerTable make_uniform_layer(int64_t layer, int64_t n_expert, uint64_t blob, uint64_t base = 4096) {
    V8LayerTable t;
    t.layer = layer;
    t.n_expert = n_expert;
    for (int64_t e = 0; e < n_expert; ++e) {
        V8Record r;
        r.gu_type = 200;
        r.d_type = 200;
        r.offset = base + (uint64_t) e * blob;
        r.blob_bytes = blob;
        t.experts.push_back(r);
    }
    return t;
}

V8LayerTable make_v8_mixed_layer(int64_t layer) {
    V8LayerTable t;
    t.layer = layer;
    t.n_expert = 4;
    const uint64_t sizes[4] = {1000, 1400, 800, 1600};
    uint64_t off = 100;
    for (int i = 0; i < 4; ++i) {
        V8Record r;
        r.gu_type = 200 + i;   // per-expert rate/type shaping
        r.d_type = 200;
        r.offset = off;
        r.blob_bytes = sizes[i];
        off += sizes[i];
        t.experts.push_back(r);
    }
    return t;
}

void test_v8_layout() {
    std::string err;
    {
        const V8LayerTable t = make_uniform_layer(3, 8, 2048);
        const V8LayerSummary s = summarize_v8_layer(t, &err);
        check(s.valid, "uniform v8 layer valid");
        check(s.uniform_types && s.uniform_blob_bytes && s.contiguous && s.uniform_stride,
              "uniform v8 layer flags");
        check(s.base_offset == 4096 && s.blob_bytes_per_expert == 2048 && s.stride_bytes == 2048 && s.total_bytes == 8 * 2048,
              "uniform v8 summary values");
        check(!s.has_variable_rate, "uniform v8 has no variable rate");
        uint64_t off = 0, bytes = 0;
        check(v8_blob_offset(t, s, 5, &off, &bytes, &err), "v8_blob_offset valid");
        check(off == 4096 + 5 * 2048 && bytes == 2048, "uniform v8 offset matches record");
    }
    {
        const V8LayerTable t = make_v8_mixed_layer(7);
        const V8LayerSummary s = summarize_v8_layer(t, &err);
        check(s.valid, "mixed v8 layer valid");
        check(!s.uniform_types, "mixed v8 per-expert type variance detected");
        check(!s.uniform_blob_bytes, "mixed v8 per-expert size variance detected");
        check(!s.uniform_stride, "mixed v8 non-uniform stride detected");
        check(s.contiguous, "mixed v8 tightly packed is contiguous");
        check(s.has_variable_rate, "mixed v8 has_variable_rate");
        check(s.min_blob_bytes == 800 && s.max_blob_bytes == 1600 &&
              s.total_bytes == 1000 + 1400 + 800 + 1600, "mixed v8 min/max/sum");
        check(s.span_bytes == 4800, "mixed v8 span covers min offset + total bytes");
        uint64_t off = 0, bytes = 0;
        check(v8_blob_offset(t, s, 2, &off, &bytes, &err), "mixed v8_blob_offset expert 2");
        check(off == 100 + 1000 + 1400 && bytes == 800,
              "mixed v8 uses per-expert record offset, never base + e * stride");
        check(off != s.base_offset + 2 * s.max_blob_bytes,
              "mixed v8 offset differs from a uniform-stride guess");
    }
    {
        V8LayerTable t = make_uniform_layer(0, 2, 1024);
        t.experts[1].offset = 6000;   // gap, so contiguous false and stride false
        const V8LayerSummary s = summarize_v8_layer(t, &err);
        check(s.valid && !s.contiguous && !s.uniform_stride, "gapped v8 layer is non-contiguous");
    }
    {
        V8LayerTable t = make_uniform_layer(0, 2, 1024);
        t.experts[1].offset = 4096 + 512;   // overlaps expert 0
        const V8LayerSummary s = summarize_v8_layer(t, &err);
        check(!s.valid && err.find("overlap") != std::string::npos, "overlapping v8 blobs rejected");
    }
    {
        V8LayerTable t = make_uniform_layer(0, 2, 1024);
        t.experts.pop_back();
        const V8LayerSummary s = summarize_v8_layer(t, &err);
        check(!s.valid, "truncated v8 table rejected");
    }
    {
        V8LayerTable t = make_uniform_layer(0, 1, 1024);
        t.experts[0].blob_bytes = 0;
        const V8LayerSummary s = summarize_v8_layer(t, &err);
        check(!s.valid, "zero-size v8 blob rejected");
    }
}

void test_uniformity_audit() {
    const V8LayerTable uni = make_uniform_layer(0, 4, 1024);
    const V8LayerTable mix = make_v8_mixed_layer(1);
    V8LayerSummary su = summarize_v8_layer(uni);
    V8LayerSummary sm = summarize_v8_layer(mix);

    const V8UniformityAudit au = audit_v8_uniformity({su});
    check(au.uniform_layout, "uniform audit layout");
    check(au.expert_profile_uniform_cost, "uniform audit profile cost");
    check(au.expert_profile_limitation.empty(), "uniform audit has no profile limitation");
    check(au.peer_allowed && au.peer_refusal.empty(), "uniform v8 peer allowed");

    const V8UniformityAudit am = audit_v8_uniformity({su, sm});
    check(!am.uniform_layout, "mixed audit non-uniform layout");
    check(!am.expert_profile_uniform_cost, "mixed audit profile cost non-uniform");
    check(!am.expert_profile_limitation.empty() &&
          am.expert_profile_limitation.find("expert_profile") != std::string::npos,
          "mixed audit records the expert_profile limitation");
    check(!am.peer_allowed, "mixed v8 peer refused");
    check(am.peer_refusal.find("v8 peer refusal") != std::string::npos &&
          am.peer_refusal.find("uniform per-layer strides") != std::string::npos,
          "mixed v8 refusal records basin peer uniform-stride reason");
}

struct HookCtx {
    int vram_calls = 0, ram_calls = 0, file_calls = 0;
    std::vector<uint64_t> vram_offsets;
    std::vector<uint64_t> ram_offsets;
    bool fail_ram = false;
};

bool h_vram(void* ctx, const V8PlacementEntry& e, uint64_t off) {
    auto* c = (HookCtx*) ctx;
    ++c->vram_calls;
    c->vram_offsets.push_back(off);
    return e.vram_slot >= 0 && e.slot_bytes > 0;
}
bool h_ram(void* ctx, const V8PlacementEntry&, uint64_t off) {
    auto* c = (HookCtx*) ctx;
    ++c->ram_calls;
    c->ram_offsets.push_back(off);
    return !c->fail_ram;
}
bool h_file(void* ctx, const V8PlacementEntry&) {
    auto* c = (HookCtx*) ctx;
    ++c->file_calls;
    return true;
}

void test_v8_placement() {
    const V8LayerTable t0 = make_v8_mixed_layer(0);
    const V8LayerTable t1 = make_v8_mixed_layer(1);
    const std::vector<std::pair<int32_t, int32_t>> ranked = {
        {0, 0}, {1, 3}, {0, 1}, {1, 0}, {0, 2}, {1, 1}, {0, 3}, {1, 2},
    };
    V8PlacementBudgets b;
    b.guard_bytes = 64;
    // Mixed blob sizes are 1000, 1400, 800, 1600 -> aligned(slot)=1280,1536,1024,1792
    b.vram_bytes = 1280 + 1792 + 1536;   // 3 slots: (0,0), (1,3), (0,1)
    b.ram_bytes = 1024 + 1280;           // 2 RAM residents: (1,0) 1000->1024, (0,2)... order
    b.max_vram_slots = 4;
    const V8PlacementPlan p = plan_v8_placement({t0, t1}, ranked, b);
    check(p.ok, "v8 placement plan ok");
    check(p.entries.size() == ranked.size(), "v8 placement keeps every ranked pair");
    check(p.vram_slot_sizes.size() == 3, "v8 placement fills 3 VRAM slots under budget");
    check(p.vram_slot_offsets.size() == p.vram_slot_sizes.size() + 1, "v8 slot offset table size");
    check(p.vram_slot_sizes[0] == 1000 && p.vram_slot_sizes[1] == 1600 && p.vram_slot_sizes[2] == 1400,
          "v8 vram_slot_sizes is the raw-blob list (no guard/alignment pre-add)");
    check(p.vram_slot_offsets[1] == 1280 && p.vram_slot_offsets[2] == 1280 + 1792 &&
          p.vram_slot_offsets[3] == 1280 + 1792 + 1536,
          "v8 arena offsets include slot_stride(blob, guard)");
    check(p.vram_total_bytes == 1280 + 1792 + 1536, "v8 VRAM total");
    int vram_n = 0, ram_n = 0, file_n = 0;
    for (size_t i = 0; i < p.entries.size(); ++i) {
        const auto& e = p.entries[i];
        if (e.location == V8Location::Vram) {
            ++vram_n;
            check(e.slot_bytes == align_up_u64(e.blob_bytes + b.guard_bytes, kExl3SlotAlign),
                  "v8 VRAM slot size is 256-aligned blob + guard");
            check(e.slot_bytes % kExl3SlotAlign == 0, "v8 VRAM slot is 256-byte aligned");
            check(e.vram_slot >= 0, "v8 VRAM slot index valid");
            const size_t si = (size_t) e.vram_slot;
            check(p.vram_slot_sizes[si] == e.blob_bytes,
                  "v8 vram_slot_sizes carries RAW blob bytes for ExpertCache::open_sized");
            check(p.vram_slot_offsets[si + 1] >= p.vram_slot_offsets[si],
                  "v8 slot offsets monotonic");
            check(p.vram_slot_offsets[si + 1] - p.vram_slot_offsets[si] == e.slot_bytes,
                  "v8 arena offset room equals entry slot_bytes (blob+guard aligned)");
            check(p.vram_slot_offsets[si] % kExl3SlotAlign == 0, "v8 slot offset 256-aligned");
            {
                const V8LayerTable* src = nullptr;
                for (const V8LayerTable* cand : {&t0, &t1}) if (cand->layer == e.layer) src = cand;
                check(src != nullptr && e.expert >= 0 && e.expert < src->n_expert, "v8 entry maps to source layer");
                if (src && e.expert >= 0 && e.expert < src->n_expert) {
                    const V8Record& rec = src->experts[(size_t) e.expert];
                    check(e.offset == rec.offset && e.blob_bytes == rec.blob_bytes,
                          "v8 entry preserves source record offset and blob_bytes");
                }
            }
            if (e.layer == 1 && e.expert == 3) check(e.blob_bytes == 1600, "record 1600 B preserved");
            if (e.layer == 0 && e.expert == 0) check(e.blob_bytes == 1000, "record 1000 B preserved");
        } else if (e.location == V8Location::Ram) {
            ++ram_n;
            check(e.ram_offset % kExl3SlotAlign == 0, "v8 RAM offset aligned");
            check(e.vram_slot == -1, "v8 RAM entry has no VRAM slot");
        } else {
            ++file_n;
        }
    }
    check(vram_n == 3 && ram_n == 2 && file_n == 3, "v8 placement tier split 3/2/3");
    check(p.vram_slot_offsets.back() == p.vram_total_bytes, "v8 slot offsets end at vram_total");
    check(p.ram_total_bytes == 1024 + 1024, "v8 RAM total aligned for two 1000-byte entries");
    check(!p.audit.peer_allowed && !p.audit.peer_refusal.empty(), "v8 placement carries peer refusal");
    check(!p.audit.expert_profile_uniform_cost, "v8 placement carries profile limitation");
    check(p.entries[0].location == V8Location::Vram && p.entries[0].layer == 0 && p.entries[0].expert == 0,
          "v8 placement follows rank order");

    // Duplicate pairs are deduplicated (first rank wins).
    {
        V8PlacementBudgets b2;
        b2.vram_bytes = 4096;
        b2.max_vram_slots = 1;
        const V8PlacementPlan d = plan_v8_placement({t0}, {{0, 0}, {0, 0}, {0, 1}}, b2);
        check(d.ok && d.entries.size() == 2, "v8 placement deduplicates repeated profile pairs");
        check(d.entries[0].expert == 0 && d.entries[1].expert == 1, "v8 dedupe preserves rank order");
    }
    // Out-of-range pair fails closed.
    {
        V8PlacementBudgets b2;
        const V8PlacementPlan bad = plan_v8_placement({t0}, {{0, 4}}, b2);
        check(!bad.ok && bad.error.find("out of range") != std::string::npos,
              "v8 placement rejects out-of-range expert");
        const V8PlacementPlan badl = plan_v8_placement({t0}, {{9, 0}}, b2);
        check(!badl.ok, "v8 placement rejects unknown layer");
    }
    // Uniform v8 layer: peer allowed, profile uniform cost.
    {
        const V8LayerTable u = make_uniform_layer(0, 4, 1024);
        V8PlacementBudgets b2;
        b2.vram_bytes = 2048;
        const V8PlacementPlan up = plan_v8_placement({u}, {{0, 0}, {0, 1}}, b2);
        check(up.ok && up.audit.peer_allowed, "uniform v8 placement allows peer");
        check(up.audit.expert_profile_limitation.empty(), "uniform v8 has no profile limitation");
        check(up.vram_slot_sizes.size() == 2 && up.vram_slot_sizes[0] == 1024,
              "uniform v8 raw slot size is blob size");
        check(up.vram_slot_offsets[1] == 1024, "uniform v8 guard=0 slot room aligned to 256");
    }
    // Guard set vs guard=0: open_sized receives raw blobs and applies slot_stride itself (no double guard).
    {
        V8PlacementBudgets b0;
        b0.vram_bytes = 2560;   // align(1000,256) + align(1400,256)
        b0.ram_bytes = 0;
        b0.guard_bytes = 0;
        const V8PlacementPlan g0 = plan_v8_placement({t0}, {{0, 0}, {0, 1}}, b0);
        check(g0.ok && g0.vram_slot_sizes.size() == 2, "guard=0 plan takes two mixed slots");
        check(g0.vram_slot_sizes[0] == 1000 && g0.vram_slot_sizes[1] == 1400,
              "guard=0 raw slot list preserves mixed blob bytes");
        check(g0.entries[0].slot_bytes == align_up_u64(1000, 256),
              "guard=0 entry slot_bytes is 256-aligned raw blob");
        check(g0.vram_slot_offsets[2] == align_up_u64(1000, 256) + align_up_u64(1400, 256),
              "guard=0 offsets cumulative aligned room");
        V8PlacementBudgets bg;
        bg.vram_bytes = 2048;
        bg.ram_bytes = 0;
        bg.guard_bytes = 512;
        const V8PlacementPlan gg = plan_v8_placement({t0}, {{0, 0}}, bg);
        check(gg.ok && gg.vram_slot_sizes.size() == 1 && gg.vram_slot_sizes[0] == 1000,
              "guard>0 raw slot list still passes raw blob_bytes");
        check(gg.entries[0].slot_bytes == align_up_u64(1000 + 512, 256),
              "guard>0 entry slot_bytes matches ExpertCache::slot_stride(raw, guard)");
        check(gg.vram_slot_offsets[1] == align_up_u64(1000 + 512, 256),
              "guard>0 offset table uses slot_stride(raw, guard) once, not twice");
    }
    // Overflow near UINT64_MAX fails closed (guard addition and alignment).
    {
        V8LayerTable huge;
        huge.layer = 0;
        huge.n_expert = 1;
        V8Record r;
        r.gu_type = 200;
        r.d_type = 200;
        r.offset = 0;
        r.blob_bytes = UINT64_MAX - 5;
        huge.experts.push_back(r);
        V8PlacementBudgets bo;
        bo.vram_bytes = UINT64_MAX;
        bo.ram_bytes = UINT64_MAX;
        const V8PlacementPlan po = plan_v8_placement({huge}, {{0, 0}}, bo);
        check(!po.ok && po.error.find("overflow") != std::string::npos,
              "placement rejects align-up overflow near UINT64_MAX");
        V8PlacementBudgets bg;
        bg.vram_bytes = UINT64_MAX;
        bg.guard_bytes = 16;
        const V8PlacementPlan pg = plan_v8_placement({huge}, {{0, 0}}, bg);
        check(!pg.ok && pg.error.find("overflow") != std::string::npos,
              "placement rejects blob_bytes + guard overflow");
        check(!align_up_u64_checked(UINT64_MAX - 5, 256, nullptr),
              "align_up_u64_checked reports overflow");
        check(align_up_u64_checked(1000, 256, nullptr) && align_up_u64(1000, 256) == 1024,
              "align_up_u64_checked rounds normally");
    }
    // Open/peer refusal seam verdicts.
    {
        const V8LayerSummary su = summarize_v8_layer(make_uniform_layer(0, 4, 1024));
        const V8LayerSummary su2 = summarize_v8_layer(make_uniform_layer(1, 4, 2048));
        const V8LayerSummary sm = summarize_v8_layer(make_v8_mixed_layer(2));
        const V8OpenVerdict uo = v8_uniform_cache_open_verdict({su});
        check(uo.allowed, "uniform identical-size v8 allowed by uniform cache open seam");
        const V8OpenVerdict up = v8_uniform_cache_open_verdict({su, su2});
        check(!up.allowed && up.refusal.find("open_sized") != std::string::npos,
              "per-layer differing blob sizes refused by uniform open, directed to open_sized");
        const V8OpenVerdict um = v8_uniform_cache_open_verdict({su, sm});
        check(!um.allowed && um.refusal.find("non-uniform") != std::string::npos,
              "mixed v8 refused by uniform cache open seam");
        const V8OpenVerdict sz = v8_sized_cache_open_verdict({su, su2, sm});
        check(sz.allowed, "sized cache open seam allows valid mixed v8");
        const V8OpenVerdict pv = v8_peer_open_verdict({su, su2});
        check(pv.allowed, "peer open seam allows per-layer uniform v8");
        const V8OpenVerdict pm = v8_peer_open_verdict({su, sm});
        check(!pm.allowed && pm.refusal.find("basin peer") != std::string::npos,
              "peer open seam refuses mixed v8 with basin reason");
    }

    // Hooks: invoked once per entry with the planned offsets.
    HookCtx hc;
    V8PlacementHooks hooks;
    hooks.ctx = &hc;
    hooks.on_vram_slot = h_vram;
    hooks.on_ram_resident = h_ram;
    hooks.on_file_offload = h_file;
    std::string herr;
    check(apply_v8_placement_hooks(p, hooks, &herr), "v8 placement hooks apply ok");
    check(hc.vram_calls == vram_n && hc.ram_calls == ram_n && hc.file_calls == file_n,
          "v8 placement hooks called once per entry");
    check(hc.vram_offsets.size() == 3 && hc.vram_offsets[0] == 0 &&
          hc.vram_offsets[1] == 1280 && hc.vram_offsets[2] == 1280 + 1792,
          "v8 placement hooks receive exact slot offsets");
    HookCtx hc_bad;
    hc_bad.fail_ram = true;
    V8PlacementHooks bad_hooks = hooks;
    bad_hooks.ctx = &hc_bad;
    check(!apply_v8_placement_hooks(p, bad_hooks, &herr), "v8 placement hook failure fails closed");
    V8PlacementHooks missing = hooks;
    missing.on_ram_resident = nullptr;
    check(!apply_v8_placement_hooks(p, missing, &herr), "v8 placement missing hook fails closed");
}

ExpertDequantLayout synth_expert_layout(uint64_t blob_base, int64_t k, int64_t n, int K, int cb,
                                        uint64_t* blob_bytes_out) {
    // gate/up: [n][k] (shape k inputs, n outputs); down: [k][n] (shape n inputs, k outputs)
    ExpertDequantLayout lay;
    lay.blob_offset = blob_base;
    uint64_t at = 0;
    lay.gate = make_matrix_layout(at, k, n, K, cb);
    at += lay.gate.bytes;
    lay.up = make_matrix_layout(at, k, n, K, cb);
    at += lay.up.bytes;
    lay.down = make_matrix_layout(at, n, k, K, cb);
    at += lay.down.bytes;
    lay.blob_bytes = at;
    if (blob_bytes_out) *blob_bytes_out = at;
    return lay;
}

void test_prompt_plan_and_run() {
    const int64_t k = 128, n = 128;
    uint64_t blob_bytes = 0;
    const ExpertDequantLayout lay = synth_expert_layout(0, k, n, 4, 2, &blob_bytes);
    std::string err;
    check(validate_expert_dequant_layout(lay, k, n, &err), "synthetic 128x128 K=4 expert layout valid");
    check(exl3_matrix_storage_bytes(k, n, 4) ==
              8ull * 8ull * 32ull * 4ull + 2ull * k + 2ull * n,
          "exl3 matrix storage bytes formula");
    const DequantPlan plan = plan_exl3_expert_dequant(lay, k, n, 2ull * n * k * 2ull, n * k * 2ull);
    check(plan.eligible, "prompt plan eligible for full scratch");
    check(plan.gu_bytes == 2ull * (uint64_t) n * (uint64_t) k * 2ull, "gu scratch byte size");
    check(plan.down_bytes == (uint64_t) k * (uint64_t) n * 2ull, "down scratch byte size");

    // Insufficient scratch fails closed.
    const DequantPlan small = plan_exl3_expert_dequant(lay, k, n, plan.gu_bytes - 1, plan.down_bytes);
    check(!small.eligible && small.reason.find("scratch too small") != std::string::npos,
          "small gate/up scratch rejected");

    // Invalid shapes and layouts fail closed.
    {
        uint64_t bb = 0;
        const ExpertDequantLayout bad_shape = synth_expert_layout(0, 64, 128, 4, 2, &bb);
        check(!validate_expert_dequant_layout(bad_shape, 64, 128, &err),
              "non-128-multiple axis rejected");
        const ExpertDequantLayout bad_k = synth_expert_layout(0, 128, 128, 9, 2, &bb);
        check(!validate_expert_dequant_layout(bad_k, 128, 128, &err), "K=9 rejected");
        const ExpertDequantLayout bad_cb = synth_expert_layout(0, 128, 128, 4, 3, &bb);
        check(!validate_expert_dequant_layout(bad_cb, 128, 128, &err), "cb=3 rejected");
    }
    {
        ExpertDequantLayout bad = lay;
        bad.up.trellis_off = bad.gate.trellis_off;   // overlap gate/up
        check(!validate_expert_dequant_layout(bad, k, n, &err), "overlapping gate/up rejected");
        ExpertDequantLayout bad2 = lay;
        bad2.gate.bytes -= 4;   // wrong storage bytes
        check(!validate_expert_dequant_layout(bad2, k, n, &err), "wrong matrix byte count rejected");
        ExpertDequantLayout bad3 = lay;
        bad3.down.suh_off = bad3.blob_bytes;   // out of blob
        check(!validate_expert_dequant_layout(bad3, k, n, &err), "matrix range outside blob rejected");
    }

    // Run with fake hooks: dequantize W once, then reuse for all 3 routed rows.
    std::vector<uint16_t> gu_buf((size_t) (2 * n * k), 0);
    std::vector<uint16_t> down_buf((size_t) (k * n), 0);
    std::vector<float> gu_acc((size_t) (3 * 2 * n), 0.0f);
    std::vector<uint16_t> h_buf((size_t) (3 * n), 0);
    std::vector<float> down_acc((size_t) (3 * k), 0.0f);
    std::vector<uint16_t> x_buf((size_t) (3 * k), 0);
    std::vector<uint8_t> blob((size_t) blob_bytes, 0x5a);
    struct Fake {
        std::vector<std::string> log;
        const uint8_t* blob = nullptr;
        uint64_t bytes = 0;
    } fk;
    fk.blob = blob.data();
    fk.bytes = blob_bytes;
    Exl3PromptHooks hooks;
    hooks.ctx = &fk;
    hooks.resolve_expert = [](void* c, int64_t, int64_t, const uint8_t** b, uint64_t* n) {
        auto* f = (Fake*) c;
        f->log.push_back("resolve");
        *b = f->blob;
        *n = f->bytes;
        return true;
    };
    hooks.dequant_expert_f16 = [](void* c, const uint8_t* b, const ExpertDequantLayout& l, uint16_t* gu,
                                  uint16_t* dn, void*) {
        auto* f = (Fake*) c;
        f->log.push_back("dequant");
        return b != nullptr && l.blob_bytes > 0 && gu != nullptr && dn != nullptr;
    };
    hooks.gemm_f16 = [](void* c, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N,
                        int64_t K, void*) {
        auto* f = (Fake*) c;
        f->log.push_back("gemm:T" + std::to_string(T) + ":N" + std::to_string(N) + ":K" + std::to_string(K));
        return x != nullptr && w != nullptr && y != nullptr && T > 0;
    };
    hooks.swiglu_interleaved = [](void* c, const float* gu, uint16_t* h, int64_t rows, int64_t n_ff, void*) {
        auto* f = (Fake*) c;
        f->log.push_back("swiglu:rows" + std::to_string(rows) + ":nf" + std::to_string(n_ff));
        return gu != nullptr && h != nullptr;
    };

    PromptRun run;
    run.layer = 0;
    run.expert = 3;
    run.layout = &lay;
    run.n_embd = k;
    run.n_ff = n;
    run.gu_capacity_bytes = gu_buf.size() * 2;
    run.down_capacity_bytes = down_buf.size() * 2;
    run.x = x_buf.data();
    run.routed_rows = 3;
    run.gu16 = gu_buf.data();
    run.down16 = down_buf.data();
    run.gu_acc = gu_acc.data();
    run.h16 = h_buf.data();
    run.down_acc = down_acc.data();
    PromptRunStats st;
    check(run_exl3_prompt_expert(run, hooks, st, &err), "prompt run succeeds");
    check(st.dequant_calls == 1, "dequantize W ONCE per expert regardless of routed rows");
    check(st.gemm_calls == 2 && st.swiglu_calls == 1, "two FP16 GEMMs + one swiglu");
    check(st.routed_rows == 3 && st.blob_bytes == (int64_t) blob_bytes, "routed rows/blob bytes recorded");
    const std::vector<std::string> want_log = {
        "resolve", "dequant",
        "gemm:T3:N" + std::to_string(2 * n) + ":K" + std::to_string(k),
        "swiglu:rows3:nf" + std::to_string(n),
        "gemm:T3:N" + std::to_string(k) + ":K" + std::to_string(n),
    };
    check(fk.log == want_log, "prompt hook order and GEMM shapes match the existing FP16 path");

    // Zero routed rows: no dequant/GEMM.
    fk.log.clear();
    PromptRun zero = run;
    zero.routed_rows = 0;
    check(run_exl3_prompt_expert(zero, hooks, st, &err), "zero-row prompt run succeeds");
    check(st.dequant_calls == 0 && st.gemm_calls == 0 && fk.log.empty(), "zero rows does no work");
    {
        Exl3PromptHooks zero_missing = hooks;
        zero_missing.resolve_expert = nullptr;
        check(!run_exl3_prompt_expert(zero, zero_missing, st, &err),
              "zero-row path still fails closed on a missing hook");
        PromptRun zero_null = zero;
        zero_null.x = nullptr;
        check(!run_exl3_prompt_expert(zero_null, hooks, st, &err),
              "zero-row path still fails closed on a null buffer");
    }

    // Short blob and missing hooks fail closed.
    fk.bytes = blob_bytes - 1;
    check(!run_exl3_prompt_expert(run, hooks, st, &err) &&
          err.find("shorter than the v8 record") != std::string::npos,
          "short blob fails closed");
    fk.bytes = blob_bytes;
    Exl3PromptHooks missing = hooks;
    missing.dequant_expert_f16 = nullptr;
    check(!run_exl3_prompt_expert(run, missing, st, &err), "missing dequant hook fails closed");
    PromptRun null_buf = run;
    null_buf.gu16 = nullptr;
    check(!run_exl3_prompt_expert(null_buf, hooks, st, &err), "null scratch fails closed");
}

void test_graph_zone() {
    Exl3GraphRequest req;
    req.n_steps = 48;
    req.fixed_nodes_per_step = 20;
    req.exl3_experts_per_step = 10;
    req.dequant_nodes_per_expert = 1;
    req.gemm_nodes_per_expert = 2;
    req.swiglu_nodes_per_expert = 1;
    req.prologue_nodes = 10;
    req.epilogue_nodes = 10;
    // est = 48 * (20 + 10*4) + 20 = 2900 <= 3072 -> one chunk
    const Exl3GraphZonePlan p = plan_exl3_graph_zone(req);
    check(p.ok && p.capture_safe, "48L QFN-shaped EXL3 graph zone ok");
    check(p.per_expert_nodes == 4 && p.per_step_nodes == 60, "per-expert/per-step node accounting");
    check(p.est_nodes == 2900, "graph node estimate exact");
    check(p.chunks.valid() && p.chunks.n_chunks == 1, "QFN-shaped zone is one chunk");
    check(p.effective_cap == strata::core::kHipGraphMaxNodes && p.chunk_target == strata::core::kHipGraphChunkTarget,
          "zone uses existing 4096 cap / 3072 target");
    check(p.est_nodes <= p.effective_cap, "zone under hard cap");

    // Larger workload splits into contiguous chunks, each under the cap.
    Exl3GraphRequest big = req;
    big.fixed_nodes_per_step = 30;
    big.exl3_experts_per_step = 16;   // 30 + 64 = 94/step -> 48*94 + 20 = 4532 > 3072
    const Exl3GraphZonePlan pb = plan_exl3_graph_zone(big);
    check(pb.ok && pb.chunks.n_chunks >= 2, "larger EXL3 graph zone auto-splits");
    check(pb.chunks.chunks[0].begin == 0 && pb.chunks.chunks[pb.chunks.n_chunks - 1].end == 48,
          "chunk plan covers every layer step");
    for (int i = 0; i < pb.chunks.n_chunks; ++i) {
        const size_t len = pb.chunks.chunks[i].end - pb.chunks.chunks[i].begin;
        const size_t nodes = len * pb.per_step_nodes;
        check(nodes <= pb.effective_cap, "each EXL3 chunk is under the 4096-node hard cap");
        if (i > 0) check(pb.chunks.chunks[i].begin == pb.chunks.chunks[i - 1].end, "chunks contiguous");
    }

    // Oversized single step cannot be split away: fail closed with the 8192-node guard message.
    Exl3GraphRequest huge = req;
    huge.fixed_nodes_per_step = 5000;
    const Exl3GraphZonePlan ph = plan_exl3_graph_zone(huge);
    check(!ph.ok, "per-step over cap fails closed");
    check(ph.error.find("8192-node hang guard") != std::string::npos,
          "cap refusal names the 8192-node hang guard");
    check(!ph.capture_safe, "failed zone is not marked capture-safe");

    // Host-only operations inside capture are refused with a specific name.
    for (uint32_t op : {kCaptureOpHostAlloc, kCaptureOpHostSync, kCaptureOpHostLoader, kCaptureOpHostCopy}) {
        Exl3GraphRequest hr = req;
        hr.host_ops_inside_capture = op;
        const Exl3GraphZonePlan hp = plan_exl3_graph_zone(hr);
        check(!hp.ok, "host-only op inside capture refused");
        check(hp.error.find(exl3_capture_op_name(op)) != std::string::npos,
              "refusal names the forbidden host operation");
    }
    {
        Exl3GraphRequest hr = req;
        hr.host_ops_inside_capture = kCaptureOpHostAlloc;
        Exl3GraphZoneRules rules;
        rules.allowed_inside_capture = kCaptureOpHostAlloc;
        const Exl3GraphZonePlan hp = plan_exl3_graph_zone(hr, rules);
        check(hp.ok && hp.capture_safe, "explicitly allowed capture op is accepted and marked capture-safe");
        Exl3GraphRequest hs = req;
        hs.host_ops_inside_capture = kCaptureOpHostSync;
        const Exl3GraphZonePlan hps = plan_exl3_graph_zone(hs, rules);
        check(!hps.ok && hps.error.find("host synchronization") != std::string::npos,
              "allowing one op does not allow other host ops");
    }

    // Post-capture node-count validation.
    check(validate_exl3_captured_nodes(4096).ok, "4096 captured nodes allowed");
    const auto over = validate_exl3_captured_nodes(4097);
    check(!over.ok && over.error.find("8192-node hang guard") != std::string::npos,
          "4097 captured nodes refused by 8192-node hang guard");
    const auto zero = validate_exl3_captured_nodes(1, 0);
    check(!zero.ok, "zero node cap fails closed");
}

}  // namespace

int main() {
    test_v8_layout();
    test_uniformity_audit();
    test_v8_placement();
    test_prompt_plan_and_run();
    test_graph_zone();
    std::printf("exl3_prompt_graph_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
