// include/strata/program/merge_first.hpp - pure decision gate for short-tail prompt folding (c18d7c / 1a).
//
// Determines whether the tail of the last windowed prompt part can be folded into the first verify/reply window
// so short agentic tails (<= kVerifyMaxT, <= stage max_t) run in the same window that emits the first reply token.
// PURE: no CUDA or HIP headers, so tests/program/merge_first_test.cpp can exercise every gate on the host.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program::merge_first {

/// Parse STRATA_ADMIT_MERGE_FIRST: default-enabled (true) unless explicitly set to "0" (opt-out).
inline bool parse_merge_first_env(const char* env_value) {
    if (env_value == nullptr) return true;
    return env_value[0] != '0';
}

struct MergeFirstInputs {
    bool env_on = true;               ///< STRATA_ADMIT_MERGE_FIRST (default true unless "0")
    bool is_serve = false;            ///< solo --serve multi-turn agentic request
    int admit_slot = -1;              ///< batch admission slot (>= 0) or solo (-1)
    int64_t max_new = 1;              ///< requested max_new tokens
    bool batch_mtp = false;           ///< --batch-mtp active
    bool pipe = false;                ///< --pipeline-windows active

    int64_t a0 = 0;                   ///< current read cursor within prompt
    int64_t to = 0;                   ///< end index (exclusive? matching generate.cpp: to == n - 1)
    int64_t n = 0;                    ///< total prompt length

    int64_t turn_at = -1;             ///< checkpoint cut: turn boundary
    int64_t root_at = -1;             ///< checkpoint cut: root boundary
    int64_t message_at = -1;          ///< checkpoint cut: message boundary
    int64_t pin_at = -1;              ///< checkpoint cut: pin boundary

    bool has_embd_rows = false;       ///< picture / embedding rows present
    bool kvg_on = false;              ///< KV-streaming active
    bool peer_valid = false;          ///< peer cache active
    bool remote_caches = false;       ///< remote caches active
    bool remote_opt = false;          ///< remote opt active
    bool fs_swap = false;             ///< fs-swap active
    bool logpos_on = false;           ///< STRATA_LOGPOS set

    bool host_res_empty = false;      ///< host residency table empty
    bool pending_empty = true;        ///< no expert-cache loan pending
    bool has_unresident = false;      ///< any host_res entry < 0

    bool all_stages_ar_live = false;  ///< every pipeline stage has ar_live()
    bool loop_passes_match = true;    ///< request loop_passes matches active engine/slot setting
    int min_stage_max_t = 0;          ///< minimum stage verifier max_t()
    int max_t_cap = 8;                ///< strata::kernels::kVerifyMaxT
    bool mtp_active = false;          ///< --mtp active for this request
    int mtp_max_t = 0;                ///< mtp.max_t() when mtp_active
};

/// Returns the prompt index `merge_at` at which the first verify/reply window should start,
/// or -1 if folding is disallowed for this request.
inline int64_t merge_from_decision(const MergeFirstInputs& in) {
    if (!in.env_on || in.batch_mtp || in.pipe) return -1;
    // Allow batch-admission first-token requests (admit_slot >= 0 && max_new == 1)
    // AND solo --serve multi-turn agentic requests (is_serve && admit_slot < 0 && max_new >= 1).
    const bool admit_ok = (in.admit_slot >= 0 && in.max_new == 1);
    const bool solo_serve_ok = (in.is_serve && in.admit_slot < 0 && in.max_new >= 1);
    if (!admit_ok && !solo_serve_ok) return -1;

#if !defined(STRATA_NEGCTL_MERGE_IGNORE_CUT)
    if (in.to != in.n - 1 || in.to == in.turn_at || in.to == in.root_at ||
        in.to == in.message_at || in.to == in.pin_at) {
        return -1;
    }
#else
    if (in.to != in.n - 1) return -1;
#endif

    if (in.has_embd_rows || in.kvg_on || in.peer_valid || in.remote_caches ||
        in.remote_opt || in.fs_swap || in.logpos_on) {
        return -1;
    }
    if (in.host_res_empty || !in.pending_empty || in.has_unresident) return -1;
    if (!in.all_stages_ar_live || !in.loop_passes_match) return -1;

    int mt = std::min(in.max_t_cap, in.min_stage_max_t);
    if (in.mtp_active) mt = std::min(mt, in.mtp_max_t);
    if (mt < 2) return -1;
    if (in.n <= 0 || in.a0 >= in.n) return -1;

    return std::max(in.a0, in.n - static_cast<int64_t>(mt));
}

/// Build the committed next-token sequence for MTP on a merged window 0 of length `T`.
/// Rows [0..T-2] are prompt rows and MUST receive the actual prompt tokens `window[1..T-1]`;
/// row T-1 receives the emitted token `emitted` (i.e. `outv[T-1]`).
inline std::vector<int32_t> merged_window_mtp_tokens(const int32_t* window, int T, int32_t emitted) {
    std::vector<int32_t> toks;
    if (T <= 0 || window == nullptr) return toks;
    toks.reserve(static_cast<std::size_t>(T));
    for (int i = 1; i < T; ++i) toks.push_back(window[i]);
    toks.push_back(emitted);
    return toks;
}

}  // namespace strata::program::merge_first
