// include/strata/prefill/exl3_layout.hpp - EXL3 experts.layout v8: per-expert records, uniform-stride audit,
// placement / offload planning, and peer (second-GPU) refusal policy.
//
// Pure host-only header (no CUDA/HIP runtime dependency).  The loader / pack-format workstreams own the
// on-disk v8 parser and the device kernels; this header is the shared *policy* they and the prompt path
// consult so that per-expert records are never silently treated as the old uniform per-layer layout.
//
// Why this exists (docs/STQ-TRELLIS-FEASIBILITY.md §7):
//   - experts.layout v8 stores per-expert (gu_type, d_type, offset, blob_bytes) records.  A pack may give
//     every expert its own bitrate, so blob sizes and strides vary inside a layer.
//   - expert_profile ranks (layer, expert) pairs only; it carries no byte cost.  Placement code that
//     assumes a uniform expert cost or indexes blobs as `base + e * stride` is wrong for v8.
//   - The peer GPU path (basin / multi-GPU peer experts) takes uniform per-layer strides in its kernels, so
//     it is refused for a non-uniform v8 layer rather than reading the wrong expert.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill::exl3 {

inline constexpr int kExl3V8Version = 8;
inline constexpr uint64_t kExl3SlotAlign = 256;   // mirrors ExpertCache::slot_stride's 256-byte alignment

/// One experts.layout v8 record (the four fields the format carries per expert).
struct V8Record {
    int32_t gu_type = -1;
    int32_t d_type = -1;
    uint64_t offset = 0;       ///< byte offset of this expert's blob in the pack's expert stream
    uint64_t blob_bytes = 0;   ///< bytes of this expert's blob (may differ per expert in v8)
};

/// One layer's v8 table (records in expert-id order).
struct V8LayerTable {
    int64_t layer = -1;
    int64_t n_expert = 0;
    std::vector<V8Record> experts;
};

/// Summary of one v8 layer.  `uniform_stride` is the strict property old placement / peer code assumes:
/// identical blob_bytes and types, contiguous from `base_offset` at a fixed stride.
struct V8LayerSummary {
    bool valid = false;
    bool uniform_types = false;
    bool uniform_blob_bytes = false;
    bool contiguous = false;
    bool uniform_stride = false;
    bool has_variable_rate = false;
    uint64_t base_offset = 0;
    uint64_t blob_bytes_per_expert = 0;
    uint64_t stride_bytes = 0;
    uint64_t min_blob_bytes = 0;
    uint64_t max_blob_bytes = 0;
    uint64_t total_bytes = 0;       ///< sum of blob_bytes
    uint64_t span_bytes = 0;        ///< max(offset + blob_bytes) - min(offset)
};

/// Overflow-safe round-up to a power-of-two/multiple `a` (returns false in *out if v + pad overflows).
inline bool align_up_u64_checked(uint64_t v, uint64_t a, uint64_t* out) {
    if (a == 0) { if (out) *out = v; return true; }
    const uint64_t rem = v % a;
    if (rem == 0) { if (out) *out = v; return true; }
    const uint64_t pad = a - rem;
    if (v > UINT64_MAX - pad) return false;
    if (out) *out = v + pad;
    return true;
}
/// Convenience wrapper: UINT64_MAX signals overflow (callers on the placement path use the checked form).
inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    uint64_t out = 0;
    return align_up_u64_checked(v, a, &out) ? out : UINT64_MAX;
}

/// Validate + summarize one layer's v8 table.  Fails closed on an empty/truncated table, negative types,
/// zero-size records, offset overflow, or overlapping expert spans.
inline V8LayerSummary summarize_v8_layer(const V8LayerTable& t, std::string* err = nullptr) {
    V8LayerSummary s;
    auto fail = [&](const std::string& why) {
        s.valid = false;
        if (err) *err = why;
        return s;
    };
    if (t.layer < 0) return fail("v8 layer: negative layer index");
    if (t.n_expert <= 0) return fail("v8 layer: n_expert must be positive");
    if ((int64_t) t.experts.size() != t.n_expert) {
        return fail("v8 layer: n_expert " + std::to_string(t.n_expert) + " but " +
                    std::to_string(t.experts.size()) + " records");
    }
    for (int64_t e = 0; e < t.n_expert; ++e) {
        const V8Record& r = t.experts[(size_t) e];
        if (r.gu_type < 0 || r.d_type < 0) {
            return fail("v8 layer: expert " + std::to_string(e) + " has a negative type");
        }
        if (r.blob_bytes == 0) {
            return fail("v8 layer: expert " + std::to_string(e) + " has blob_bytes 0");
        }
        if (r.offset > UINT64_MAX - r.blob_bytes) {
            return fail("v8 layer: expert " + std::to_string(e) + " offset+blob_bytes overflows");
        }
    }
    // Non-overlap check over sorted expert spans (v8 records are expert-id ordered; gaps are allowed).
    std::vector<size_t> order((size_t) t.n_expert);
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    for (size_t i = 1; i < order.size(); ++i) {   // insertion sort; n_expert is small and deterministic
        const size_t cur = order[i];
        size_t j = i;
        while (j > 0 && t.experts[order[j - 1]].offset > t.experts[cur].offset) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = cur;
    }
    uint64_t prev_end = 0;
    bool first = true;
    for (size_t idx : order) {
        const V8Record& r = t.experts[idx];
        if (!first && r.offset < prev_end) {
            return fail("v8 layer: expert blobs overlap at offset " + std::to_string(r.offset));
        }
        first = false;
        prev_end = r.offset + r.blob_bytes;
    }

    const V8Record& r0 = t.experts[0];
    s.base_offset = r0.offset;
    s.blob_bytes_per_expert = r0.blob_bytes;
    s.stride_bytes = r0.blob_bytes;
    s.uniform_types = true;
    s.uniform_blob_bytes = true;
    s.contiguous = true;
    s.min_blob_bytes = UINT64_MAX;
    s.max_blob_bytes = 0;
    s.total_bytes = 0;
    uint64_t min_off = r0.offset;
    uint64_t max_end = r0.offset + r0.blob_bytes;
    uint64_t prev_off = r0.offset, prev_bytes = r0.blob_bytes;
    for (int64_t e = 0; e < t.n_expert; ++e) {
        const V8Record& r = t.experts[(size_t) e];
        if (r.gu_type != r0.gu_type || r.d_type != r0.d_type) s.uniform_types = false;
        if (r.blob_bytes != r0.blob_bytes) s.uniform_blob_bytes = false;
        if (r.offset < min_off) min_off = r.offset;
        if (r.offset + r.blob_bytes > max_end) max_end = r.offset + r.blob_bytes;
        if (r.blob_bytes < s.min_blob_bytes) s.min_blob_bytes = r.blob_bytes;
        if (r.blob_bytes > s.max_blob_bytes) s.max_blob_bytes = r.blob_bytes;
        if (r.offset > UINT64_MAX - r.blob_bytes) return fail("v8 layer: total byte overflow");
        s.total_bytes += r.blob_bytes;
        if (e > 0 && r.offset != prev_off + prev_bytes) s.contiguous = false;
        prev_off = r.offset;
        prev_bytes = r.blob_bytes;
    }
    s.span_bytes = max_end - min_off;
    s.uniform_blob_bytes = (s.min_blob_bytes == s.max_blob_bytes);
    s.uniform_stride = s.uniform_types && s.uniform_blob_bytes && s.contiguous;
    s.blob_bytes_per_expert = s.uniform_blob_bytes ? s.max_blob_bytes : 0;
    s.stride_bytes = s.uniform_blob_bytes && s.contiguous ? s.max_blob_bytes : 0;
    s.has_variable_rate = !s.uniform_types || !s.uniform_blob_bytes || !s.uniform_stride;
#if defined(STRATA_NEGCTL_EXL3_LAYOUT_IGNORE_UNIFORM)
    // Planted negative control: wrongly claim a variable-size / variable-stride v8 layer is uniform.
    s.uniform_blob_bytes = true;
    s.uniform_stride = true;
    s.has_variable_rate = false;
#endif
    s.valid = true;
    return s;
}

/// Byte offset of one expert's blob.  For a uniform layer this is base + e * stride; for v8 it is always
/// the per-expert record's own offset (never base + e * stride when the table is non-uniform).
inline bool v8_blob_offset(const V8LayerTable& t, const V8LayerSummary& s, int64_t expert,
                           uint64_t* offset_out, uint64_t* bytes_out, std::string* err = nullptr) {
    if (!s.valid || expert < 0 || expert >= t.n_expert || expert >= (int64_t) t.experts.size()) {
        if (err) *err = "v8_blob_offset: invalid layer table or expert index";
        return false;
    }
    const V8Record& r = t.experts[(size_t) expert];
    if (offset_out) *offset_out = r.offset;
    if (bytes_out) *bytes_out = r.blob_bytes;
    return true;
}

/// Empty when the peer GPU tier (and the basin peer path) may safely consume these v8 layers; otherwise the
/// exact refusal reason to record.  Peer kernels take uniform per-layer strides and types, so any non-uniform
/// v8 layer is refused (never truncated or probed as uniform).
inline std::string peer_refusal_reason(const std::vector<V8LayerSummary>& layers) {
#if defined(STRATA_NEGCTL_EXL3_PEER_ALLOW_V8)
    (void) layers;
    return {};
#else
    for (size_t i = 0; i < layers.size(); ++i) {
        const V8LayerSummary& s = layers[i];
        if (!s.valid) {
            return "v8 peer refusal: layer " + std::to_string(i) + " has an invalid v8 table";
        }
        if (!s.uniform_types) {
            return "v8 peer refusal (basin peer mode): layer " + std::to_string(i) +
                   " has per-expert type variance; peer kernels take uniform per-layer strides and types";
        }
        if (!s.uniform_blob_bytes) {
            return "v8 peer refusal (basin peer mode): layer " + std::to_string(i) +
                   " has per-expert blob size variance (" + std::to_string(s.min_blob_bytes) + ".." +
                   std::to_string(s.max_blob_bytes) + " B); peer kernels take uniform per-layer strides";
        }
        if (!s.uniform_stride) {
            return "v8 peer refusal (basin peer mode): layer " + std::to_string(i) +
                   " has a non-uniform per-expert stride; peer kernels take uniform per-layer strides";
        }
    }
    return {};
#endif
}

/// Open-path seam verdicts (policy contract for the loader/ExpertCache/PeerExperts call sites):
/// - v8_uniform_cache_open_verdict: ExpertCache::open() takes ONE blob_bytes for every slot/layer.  Uniform
///   v8 is allowed only when every layer has one type/size/stride and all layers share that same blob_bytes;
///   per-layer-uniform-but-different sizes must go through open_sized(); mixed v8 is refused.
/// - v8_sized_cache_open_verdict: ExpertCache::open_sized() accepts one slot size per expert, so a mixed v8
///   layer is placeable by passing the raw per-expert blob_bytes list (open_sized applies slot_stride with
///   its configured guard internally).  Always allowed for valid tables; the non-uniform profile limitation
///   is recorded in V8UniformityAudit.
/// - v8_peer_open_verdict: PeerExperts::open() is refused for any non-uniform v8 layer (basin peer kernels
///   take uniform per-layer strides/types); uniform per-layer v8 stays eligible.
struct V8OpenVerdict {
    bool allowed = true;
    std::string refusal;
};

inline V8OpenVerdict v8_uniform_cache_open_verdict(const std::vector<V8LayerSummary>& layers) {
    V8OpenVerdict v;
    if (layers.empty()) { v.allowed = false; v.refusal = "v8 uniform cache open: no layers"; return v; }
    for (size_t i = 0; i < layers.size(); ++i) {
        const V8LayerSummary& s = layers[i];
        if (!s.valid) {
            v.allowed = false; v.refusal = "v8 uniform cache open: layer " + std::to_string(i) + " invalid";
            return v;
        }
        if (!s.uniform_types || !s.uniform_blob_bytes || !s.uniform_stride) {
            v.allowed = false;
            v.refusal = "v8 uniform cache open refused: layer " + std::to_string(i) +
                        " is non-uniform (per-expert strides/types); use per-expert sized slots";
            return v;
        }
        const V8LayerSummary& s0 = layers[0];
        if (s.blob_bytes_per_expert != s0.blob_bytes_per_expert || !s.uniform_types ||
            s.min_blob_bytes != s0.min_blob_bytes) {
            v.allowed = false;
            v.refusal = "v8 uniform cache open refused: per-layer blob sizes differ; use open_sized()";
            return v;
        }
    }
    return v;
}

inline V8OpenVerdict v8_sized_cache_open_verdict(const std::vector<V8LayerSummary>& layers) {
    V8OpenVerdict v;
    if (layers.empty()) { v.allowed = false; v.refusal = "v8 sized cache open: no layers"; return v; }
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!layers[i].valid) {
            v.allowed = false;
            v.refusal = "v8 sized cache open: layer " + std::to_string(i) + " invalid";
            return v;
        }
    }
    return v;
}

inline V8OpenVerdict v8_peer_open_verdict(const std::vector<V8LayerSummary>& layers) {
    V8OpenVerdict v;
    v.refusal = peer_refusal_reason(layers);
    v.allowed = v.refusal.empty();
    return v;
}

/// Rejection / limitation record the placement path carries so callers cannot miss the v8 caveat.
struct V8UniformityAudit {
    bool uniform_layout = true;
    bool expert_profile_uniform_cost = true;
    bool peer_allowed = true;
    std::string peer_refusal;
    std::string expert_profile_limitation;
};

inline V8UniformityAudit audit_v8_uniformity(const std::vector<V8LayerSummary>& layers) {
    V8UniformityAudit a;
    for (const V8LayerSummary& s : layers) {
        if (!s.valid || !s.uniform_stride || !s.uniform_blob_bytes ||
            s.min_blob_bytes != s.max_blob_bytes) {
            a.uniform_layout = false;
            a.expert_profile_uniform_cost = false;
        }
    }
    if (!a.expert_profile_uniform_cost) {
        a.expert_profile_limitation =
            "expert_profile ranks (layer, expert) pairs by routing only and assumes a uniform expert cost; "
            "v8 per-expert blob_bytes/strides vary, so placement must weight each pair by its blob_bytes and "
            "must not index blobs as base + expert*stride or reuse an ExpertCache::open_sized slot across sizes";
    }
    a.peer_refusal = peer_refusal_reason(layers);
    a.peer_allowed = a.peer_refusal.empty();
    return a;
}

/// Budgets for the placement plan.  Byte budgets are the caller's (VRAM / host RAM); guard_bytes mirrors
/// ExpertCache::set_slot_guard (STRATA_MMQ_DIRECT's post-blob guard).
struct V8PlacementBudgets {
    uint64_t vram_bytes = 0;
    uint64_t ram_bytes = 0;
    uint64_t guard_bytes = 0;
    int64_t max_vram_slots = 0;   ///< <= 0: unlimited (byte budget still applies)
};

enum class V8Location : uint8_t { Vram = 0, Ram = 1, File = 2 };

struct V8PlacementEntry {
    int64_t layer = -1;
    int64_t expert = -1;
    uint64_t offset = 0;        ///< pack-stream offset from the v8 record
    uint64_t blob_bytes = 0;
    uint64_t slot_bytes = 0;    ///< actual 256-aligned blob + guard room (VRAM); 0 for RAM/File
    int32_t vram_slot = -1;     ///< index in vram_slot_sizes(), -1 if not VRAM placed
    uint64_t ram_offset = 0;    ///< 256-aligned RAM residency offset (when location == Ram)
    V8Location location = V8Location::File;
};

struct V8PlacementPlan {
    bool ok = false;
    std::string error;
    std::vector<V8PlacementEntry> entries;      ///< ranked order, deduplicated
    /// Raw blob_bytes per VRAM slot, in slot order: pass DIRECTLY to ExpertCache::open_sized() when its
    /// set_slot_guard(guard_bytes) is set (open_sized applies slot_stride(blob, guard) internally, so
    /// pre-adding the guard here would double it).  Entries' slot_bytes is the resulting arena room.
    std::vector<uint64_t> vram_slot_sizes;
    /// slots + 1 cumulative ARENA offsets (each slot room = slot_stride(raw_blob, guard)); hooks receive
    /// offsets into this table, matching ExpertCache::slot_offsets() after open_sized().
    std::vector<uint64_t> vram_slot_offsets;
    uint64_t vram_total_bytes = 0;
    uint64_t ram_total_bytes = 0;
    V8UniformityAudit audit;
};

/// Pure-host placement planner: ranks pairs into per-expert-sized VRAM slots (ExpertCache::open_sized),
/// then a RAM residency tier, then file/offload; records the v8 uniformity / peer refusal / profile caveat.
inline V8PlacementPlan plan_v8_placement(const std::vector<V8LayerTable>& layers,
                                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                         const V8PlacementBudgets& budgets) {
    V8PlacementPlan p;
    auto fail = [&](const std::string& why) {
        p.ok = false;
        p.error = why;
        return p;
    };
    if (layers.empty()) return fail("v8 placement: no layers");
    std::vector<V8LayerSummary> sums(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        std::string err;
        sums[i] = summarize_v8_layer(layers[i], &err);
        if (!sums[i].valid) return fail("v8 placement: layer " + std::to_string(layers[i].layer) + ": " + err);
        for (size_t j = 0; j < i; ++j) {
            if (layers[j].layer == layers[i].layer) {
                return fail("v8 placement: duplicate layer " + std::to_string(layers[i].layer));
            }
        }
    }
    p.audit = audit_v8_uniformity(sums);

    auto find_layer = [&](int64_t layer) -> int64_t {
        for (size_t i = 0; i < layers.size(); ++i) if (layers[i].layer == layer) return (int64_t) i;
        return -1;
    };

    std::vector<uint8_t> seen;
    size_t total_pairs = 0;
    for (const auto& t : layers) total_pairs += (size_t) t.n_expert;
    seen.assign(total_pairs, 0);
    std::vector<size_t> layer_base(layers.size() + 1, 0);
    for (size_t i = 0; i < layers.size(); ++i) layer_base[i + 1] = layer_base[i] + (size_t) layers[i].n_expert;

    p.vram_slot_offsets.push_back(0);
    uint64_t vram_used = 0, ram_used = 0;
    for (const auto& pr : ranked) {
        const int64_t li = find_layer(pr.first);
        if (li < 0) return fail("v8 placement: ranked pair names unknown layer " + std::to_string(pr.first));
        const V8LayerTable& t = layers[(size_t) li];
        if (pr.second < 0 || pr.second >= t.n_expert) {
            return fail("v8 placement: ranked pair (" + std::to_string(pr.first) + "," +
                        std::to_string(pr.second) + ") expert out of range");
        }
        const size_t seen_at = layer_base[(size_t) li] + (size_t) pr.second;
        if (seen[seen_at]) continue;   // profile may repeat a pair; first rank wins
        seen[seen_at] = 1;
        uint64_t offset = 0, bytes = 0;
        std::string oerr;
        if (!v8_blob_offset(t, sums[(size_t) li], pr.second, &offset, &bytes, &oerr)) {
            return fail("v8 placement: " + oerr);
        }
        V8PlacementEntry e;
        e.layer = pr.first;
        e.expert = pr.second;
        e.offset = offset;
        e.blob_bytes = bytes;
        if (budgets.guard_bytes > UINT64_MAX - bytes) {
            return fail("v8 placement: blob_bytes + guard overflows uint64");
        }
        uint64_t room = 0;
        if (!align_up_u64_checked(bytes + budgets.guard_bytes, kExl3SlotAlign, &room)) {
            return fail("v8 placement: slot_stride alignment overflows uint64");
        }
#if defined(STRATA_NEGCTL_EXL3_PLACEMENT_SLOT_OVERLAP)
        // Planted negative control: neglect alignment/guard so slots overlap / claim the wrong size.
        const uint64_t slot_bytes_ctl = bytes;
#else
        const uint64_t slot_bytes_ctl = room;
#endif
        const bool slot_budget_ok = (budgets.max_vram_slots <= 0 ||
                                     (int64_t) p.vram_slot_sizes.size() < budgets.max_vram_slots);
        const bool fits_vram = slot_budget_ok && vram_used <= budgets.vram_bytes &&
                               slot_bytes_ctl <= budgets.vram_bytes - vram_used;
        if (fits_vram) {
            e.location = V8Location::Vram;
            e.slot_bytes = slot_bytes_ctl;
            e.vram_slot = (int32_t) p.vram_slot_sizes.size();
            // ExpertCache::open_sized takes RAW blob bytes and applies slot_stride(raw, guard) itself.
            p.vram_slot_sizes.push_back(bytes);
            const uint64_t slot_off = vram_used;
            vram_used += slot_bytes_ctl;   // fits_vram proved no overflow against budgets.vram_bytes
#if defined(STRATA_NEGCTL_EXL3_PLACEMENT_SLOT_OVERLAP)
            // Planted negative control: publish the slot's start as its end (zero room / overlap).
            p.vram_slot_offsets.push_back(slot_off);
#else
            p.vram_slot_offsets.push_back(slot_off + slot_bytes_ctl);
#endif
        } else {
            uint64_t ram_need = 0;
            if (!align_up_u64_checked(bytes, kExl3SlotAlign, &ram_need)) {
                return fail("v8 placement: RAM alignment overflows uint64");
            }
            const bool fits_ram = ram_used <= budgets.ram_bytes && ram_need <= budgets.ram_bytes - ram_used;
            if (fits_ram) {
                e.location = V8Location::Ram;
                e.ram_offset = ram_used;
                ram_used += ram_need;
            } else {
                e.location = V8Location::File;
            }
        }
        p.entries.push_back(e);
    }
    p.vram_total_bytes = vram_used;
    p.ram_total_bytes = ram_used;
    p.ok = true;
    return p;
}

/// Host-side hooks the loader / ExpertCache / RAM tier implement (pure function pointers, no GPU runtime).
struct V8PlacementHooks {
    void* ctx = nullptr;
    bool (*on_vram_slot)(void* ctx, const V8PlacementEntry& e, uint64_t slot_offset) = nullptr;
    bool (*on_ram_resident)(void* ctx, const V8PlacementEntry& e, uint64_t ram_offset) = nullptr;
    bool (*on_file_offload)(void* ctx, const V8PlacementEntry& e) = nullptr;
};

/// Invoke the placement hooks for every planned entry, fail-closed on a missing hook or false return.
inline bool apply_v8_placement_hooks(const V8PlacementPlan& p, const V8PlacementHooks& hooks,
                                     std::string* err = nullptr) {
    if (!p.ok) {
        if (err) *err = "v8 placement hooks: plan is not ok: " + p.error;
        return false;
    }
#if defined(STRATA_NEGCTL_EXL3_PLACEMENT_HOOK_SKIP)
    (void) hooks;
    return true;
#else
    for (const V8PlacementEntry& e : p.entries) {
        bool ok = false;
        if (e.location == V8Location::Vram) {
            if (!hooks.on_vram_slot) {
                if (err) *err = "v8 placement hooks: missing on_vram_slot";
                return false;
            }
            if (e.vram_slot < 0 || (size_t) e.vram_slot + 1 >= p.vram_slot_offsets.size()) {
                if (err) *err = "v8 placement hooks: VRAM slot index out of range";
                return false;
            }
            ok = hooks.on_vram_slot(hooks.ctx, e, p.vram_slot_offsets[(size_t) e.vram_slot]);
        } else if (e.location == V8Location::Ram) {
            if (!hooks.on_ram_resident) {
                if (err) *err = "v8 placement hooks: missing on_ram_resident";
                return false;
            }
            ok = hooks.on_ram_resident(hooks.ctx, e, e.ram_offset);
        } else {
            if (!hooks.on_file_offload) {
                if (err) *err = "v8 placement hooks: missing on_file_offload";
                return false;
            }
            ok = hooks.on_file_offload(hooks.ctx, e);
        }
        if (!ok) {
            if (err) *err = "v8 placement hooks: callback failed for (" + std::to_string(e.layer) + "," +
                            std::to_string(e.expert) + ")";
            return false;
        }
    }
    return true;
#endif
}

}  // namespace strata::prefill::exl3
