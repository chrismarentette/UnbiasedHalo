// include/strata/prefill/exl3_prompt_graph.hpp - HIP graph-capture zone rules and node-budget guard for the
// EXL3 prompt path (dequantize-W-once-to-FP16 + existing FP16 expert GEMMs).
//
// Pure host-only header (no CUDA/HIP runtime dependency).  Builds on include/strata/core/hip_graph_guard.hpp:
//   - kHipGraphMaxNodes (4096) is the fail-closed ceiling per instantiated graph, 50% below ROCm 7.14.1's
//     8192-node/packet hang cliff; kHipGraphChunkTarget (3072) is the split target.
//   - Host-only work (allocations, host syncs, loader resolution / dynamic H2D copies) is NOT capture-safe.
//     The plan refuses any such operation inside the capture zone and requires it in the surrounding host
//     prepare zone, where device pointers are resolved before capture and stay stable for every replay.
//   - Every EXL3 expert contributes a deterministic number of graph nodes (dequant launches + gate/up GEMM +
//     swiglu + down GEMM + optional extras).  The planner estimates the total, splits across layer steps with
//     the existing contiguous chunk planner when needed, and re-checks each chunk against the hard cap.
#pragma once

#include "strata/core/hip_graph_guard.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::prefill::exl3 {

/// Non-graph host operations that must stay outside a capture zone (bitmask).
enum Exl3CaptureOp : uint32_t {
    kCaptureOpNone = 0,
    kCaptureOpHostAlloc = 1u << 0,
    kCaptureOpHostSync = 1u << 1,
    kCaptureOpHostLoader = 1u << 2,
    kCaptureOpHostCopy = 1u << 3,
};

struct Exl3GraphZoneRules {
    /// Operations permitted inside the capture zone.  Default 0: nothing host-only may run inside capture.
    uint32_t allowed_inside_capture = kCaptureOpNone;
    bool require_stable_pointers = true;   ///< all buffers allocated/stable before capture
    bool require_device_only_args = true;  ///< per-replay values (ids/positions) live in device buffers
};

/// Workload description for one capture zone (all layer steps of a prompt chunk / verify window).
struct Exl3GraphRequest {
    size_t n_steps = 0;                 ///< layer steps in this capture (contiguous steps are chunkable)
    size_t fixed_nodes_per_step = 0;    ///< non-EXL3 nodes per step (attention, router, combine, ...)
    size_t exl3_experts_per_step = 0;   ///< distinct EXL3 experts dequantized per step
    size_t dequant_nodes_per_expert = 1;   ///< dequantize gate/up+down launches (fused=1, split=2)
    size_t gemm_nodes_per_expert = 2;      ///< gate/up GEMM + down GEMM
    size_t swiglu_nodes_per_expert = 1;    ///< swiglu_interleaved (gate/up output -> H)
    size_t extra_nodes_per_expert = 0;     ///< scatter/gather or future fused epilogue nodes
    size_t prologue_nodes = 0;             ///< nodes only in the first chunk (capture prologue)
    size_t epilogue_nodes = 0;             ///< nodes only in the last chunk (sampling/commit epilogue)
    uint32_t host_ops_inside_capture = kCaptureOpNone;   ///< MUST be 0 under default rules
    size_t host_prepare_nodes = 0;         ///< host-zone work (counted only when explicitly allowed)
};

struct Exl3GraphZonePlan {
    bool ok = false;
    std::string error;
    bool capture_safe = false;
    size_t est_nodes = 0;
    size_t per_expert_nodes = 0;
    size_t per_step_nodes = 0;
    size_t effective_cap = 0;
    size_t chunk_target = 0;
    strata::core::GraphChunkPlan chunks;
};

inline size_t exl3_sat_add(size_t a, size_t b) {
    return (a > SIZE_MAX - b) ? SIZE_MAX : a + b;
}
inline size_t exl3_sat_mul(size_t a, size_t b) {
    if (a == 0 || b == 0) return 0;
    return (a > SIZE_MAX / b) ? SIZE_MAX : a * b;
}

inline size_t exl3_effective_graph_node_cap(size_t base = strata::core::kHipGraphMaxNodes) {
    size_t c = strata::core::effective_hip_graph_max_nodes(base);
#if defined(STRATA_NEGCTL_EXL3_GRAPH_NODE_CAP)
    const size_t neg = (size_t) (STRATA_NEGCTL_EXL3_GRAPH_NODE_CAP);
    if (neg < c) c = neg;
#endif
    return c;
}

inline const char* exl3_capture_op_name(uint32_t op) {
    switch (op) {
        case kCaptureOpHostAlloc: return "host allocation";
        case kCaptureOpHostSync: return "host synchronization";
        case kCaptureOpHostLoader: return "loader resolution/dynamic load";
        case kCaptureOpHostCopy: return "host H2D/D2H copy";
        default: return "unknown capture op";
    }
}

/// Fail-closed planner for one EXL3 graph capture zone.
inline Exl3GraphZonePlan plan_exl3_graph_zone(const Exl3GraphRequest& req,
                                              const Exl3GraphZoneRules& rules = Exl3GraphZoneRules{}) {
    Exl3GraphZonePlan p;
    auto fail = [&](const std::string& why) {
        p.ok = false;
        p.error = why;
        return p;
    };
    if (req.n_steps == 0) return fail("exl3 graph zone: n_steps must be positive");

    const uint32_t forbidden = req.host_ops_inside_capture & ~rules.allowed_inside_capture;
#if defined(STRATA_NEGCTL_EXL3_GRAPH_ALLOW_HOST_PREP)
    // Planted negative control: silently allow host-only operations inside the capture zone.
    (void) forbidden;
#else
    if (forbidden != 0) {
        for (uint32_t bit = 1u; bit != 0; bit <<= 1) {
            if (forbidden & bit) {
                return fail(std::string("exl3 graph zone: ") + exl3_capture_op_name(bit) +
                            " is not capture-safe; move it to the host prepare zone before cudaStreamBeginCapture");
            }
        }
        return fail("exl3 graph zone: forbidden capture-zone host operation");
    }
#endif

    p.per_expert_nodes = exl3_sat_add(
        exl3_sat_add(req.dequant_nodes_per_expert, req.gemm_nodes_per_expert),
        exl3_sat_add(req.swiglu_nodes_per_expert, req.extra_nodes_per_expert));
    const size_t expert_nodes_step = exl3_sat_mul(req.exl3_experts_per_step, p.per_expert_nodes);
    p.per_step_nodes = exl3_sat_add(req.fixed_nodes_per_step, expert_nodes_step);
    size_t total = exl3_sat_mul(req.n_steps, p.per_step_nodes);
    if (rules.allowed_inside_capture != kCaptureOpNone) total = exl3_sat_add(total, req.host_prepare_nodes);
    total = exl3_sat_add(total, exl3_sat_add(req.prologue_nodes, req.epilogue_nodes));
    p.est_nodes = total;

    p.effective_cap = exl3_effective_graph_node_cap();
    p.chunk_target = strata::core::kHipGraphChunkTarget;
    if (p.chunk_target > p.effective_cap) p.chunk_target = p.effective_cap;
    if (p.effective_cap == 0) {
        return fail("exl3 graph zone: HIP graph node cap is 0 (ROCm 7.14.1 8192-node hang guard)");
    }
    if (p.per_step_nodes > p.effective_cap) {
        return fail("exl3 graph zone: " + std::to_string(p.per_step_nodes) + " nodes per step exceeds safe cap " +
                    std::to_string(p.effective_cap) + " (ROCm 7.14.1 8192-node hang guard)");
    }

    p.chunks = strata::core::plan_graph_chunks(p.est_nodes, req.n_steps, p.effective_cap, p.chunk_target);
    if (!p.chunks.valid()) {
        return fail("exl3 graph zone: chunk planner could not split the capture under the cap (ROCm 7.14.1 "
                    "8192-node hang guard)");
    }
    for (int i = 0; i < p.chunks.n_chunks; ++i) {
        const auto& c = p.chunks.chunks[i];
        const size_t len = c.end >= c.begin ? c.end - c.begin : 0;
        size_t nodes = exl3_sat_mul(len, p.per_step_nodes);
        if (c.with_prologue) nodes = exl3_sat_add(nodes, req.prologue_nodes);
        if (c.with_epilogue) nodes = exl3_sat_add(nodes, req.epilogue_nodes);
        if (rules.allowed_inside_capture != kCaptureOpNone && c.with_prologue) {
            nodes = exl3_sat_add(nodes, req.host_prepare_nodes);
        }
        if (nodes > p.effective_cap) {
            return fail("exl3 graph zone: chunk " + std::to_string(i) + " has " + std::to_string(nodes) +
                        " nodes, exceeding safe cap " + std::to_string(p.effective_cap) +
                        " (ROCm 7.14.1 8192-node hang guard)");
        }
    }
    p.capture_safe = (forbidden == 0) && p.chunks.valid();
    p.ok = true;
    return p;
}

/// Post-capture node-count validation wrapper (call after cudaStreamEndCapture / hipStreamEndCapture and
/// before cudaGraphInstantiate).  Fails closed on the 8192-node hang guard.
inline strata::core::GraphNodeValidation validate_exl3_captured_nodes(
    size_t nn, size_t max_nodes = strata::core::kHipGraphMaxNodes) {
    return strata::core::validate_captured_node_count(nn, max_nodes);
}

}  // namespace strata::prefill::exl3
