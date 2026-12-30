// bench/exl3_prompt_plan_bench.cpp - synthetic host-only benchmark/preflight for the EXL3 prompt/placement/
// graph policy (no GPU, no weights, no model files).  Used by bench/exl3_prompt_graph_window.sh on node2.
#include "strata/prefill/exl3_layout.hpp"
#include "strata/prefill/exl3_prompt.hpp"
#include "strata/prefill/exl3_prompt_graph.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::prefill::exl3;

namespace {

std::vector<V8LayerTable> make_layers(int64_t n_layers, int64_t n_expert, bool mixed_rate) {
    std::vector<V8LayerTable> layers;
    layers.reserve((size_t) n_layers);
    const uint64_t rates[4] = {620000, 760000, 900000, 1020000};   // synthetic ~3.0..4.0 bpw QFN-shaped blobs
    for (int64_t l = 0; l < n_layers; ++l) {
        V8LayerTable t;
        t.layer = l;
        t.n_expert = n_expert;
        t.experts.resize((size_t) n_expert);
        uint64_t off = (uint64_t) l * 100000000ull;
        for (int64_t e = 0; e < n_expert; ++e) {
            const uint64_t b = mixed_rate ? rates[(size_t) ((l + e) & 3)] : rates[2];
            V8Record& r = t.experts[(size_t) e];
            r.gu_type = 200 + (mixed_rate ? (int32_t) ((l + e) & 3) : 2);
            r.d_type = r.gu_type;
            r.offset = off;
            r.blob_bytes = b;
            off += b;
        }
        layers.push_back(std::move(t));
    }
    return layers;
}

std::vector<std::pair<int32_t, int32_t>> make_ranked(int64_t n_layers, int64_t n_expert, int64_t n) {
    std::vector<std::pair<int32_t, int32_t>> ranked;
    ranked.reserve((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t l = i % n_layers;
        const int64_t e = (i / n_layers) % n_expert;
        ranked.emplace_back((int32_t) l, (int32_t) e);
    }
    return ranked;
}

struct NoopCtx { int n = 0; };
bool noop_vram(void* c, const V8PlacementEntry&, uint64_t) { ++((NoopCtx*) c)->n; return true; }
bool noop_ram(void* c, const V8PlacementEntry&, uint64_t) { ++((NoopCtx*) c)->n; return true; }
bool noop_file(void* c, const V8PlacementEntry&) { ++((NoopCtx*) c)->n; return true; }

void run_case(const char* name, int64_t n_layers, int64_t n_expert, bool mixed) {
    const auto layers = make_layers(n_layers, n_expert, mixed);
    const auto ranked = make_ranked(n_layers, n_expert, 12288);
    V8PlacementBudgets b;
    b.vram_bytes = 6ull << 30;
    b.ram_bytes = 2ull << 30;
    b.guard_bytes = 4096;
    V8PlacementHooks hooks;
    NoopCtx ctx;
    hooks.ctx = &ctx;
    hooks.on_vram_slot = noop_vram;
    hooks.on_ram_resident = noop_ram;
    hooks.on_file_offload = noop_file;

    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    V8PlacementPlan plan;
    bool hooks_ok = true;
    for (int i = 0; i < iters; ++i) {
        plan = plan_v8_placement(layers, ranked, b);
        hooks_ok = hooks_ok && apply_v8_placement_hooks(plan, hooks);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    Exl3GraphRequest gr;
    gr.n_steps = (size_t) n_layers;
    gr.fixed_nodes_per_step = 20;
    gr.exl3_experts_per_step = 10;
    const Exl3GraphZonePlan gp = plan_exl3_graph_zone(gr);

    int vram = 0, ram = 0, file = 0;
    for (const auto& e : plan.entries) {
        if (e.location == V8Location::Vram) ++vram;
        else if (e.location == V8Location::Ram) ++ram;
        else ++file;
    }
    std::printf("{\"case\":\"%s\",\"layers\":%lld,\"experts\":%lld,\"mixed_v8\":%s,"
                "\"ok\":%s,\"hooks_ok\":%s,\"vram_slots\":%d,\"ram_entries\":%d,\"file_entries\":%d,"
                "\"vram_bytes\":%llu,\"ram_bytes\":%llu,\"peer_allowed\":%s,"
                "\"profile_uniform\":%s,\"graph_ok\":%s,\"graph_nodes\":%zu,\"graph_chunks\":%d,"
                "\"plan_ms\":%.3f}\n",
                name, (long long) n_layers, (long long) (n_layers * n_expert), mixed ? "true" : "false",
                plan.ok ? "true" : "false", hooks_ok ? "true" : "false", vram, ram, file,
                (unsigned long long) plan.vram_total_bytes, (unsigned long long) plan.ram_total_bytes,
                plan.audit.peer_allowed ? "true" : "false",
                plan.audit.expert_profile_uniform_cost ? "true" : "false",
                gp.ok ? "true" : "false", gp.est_nodes, gp.chunks.n_chunks, ms);
}

}  // namespace

int main() {
    run_case("qfn_mixed_v8", 48, 512, true);
    run_case("qwen4_uniform_v8", 40, 256, false);
    return 0;
}
