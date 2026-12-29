// src/ik2/ik2_multislot.hpp - Pure-host multi-slot helpers for strata-ik2 (unbiased-halo:ac313a):
//   1. bind_slot_visit(): copies ALL slot-owned Visit pointers including Q4 KV (kc4, vc4, ksc4, vsc4).
//      Before ac313a, bind_slot() omitted kc4/vc4/ksc4/vsc4 so concurrent prompt prefill under IK2_KV=q4
//      corrupted slot 0's Q4 KV cache.
//   2. BGEN / BGENI / BSTOP / BYIELD protocol adapter matching unbiased-strata's MultiSlotRouter
//      (frontend/engine.hpp, frontend/multislot_router.hpp, src/poly/main.cpp) while preserving legacy
//      rid= (GEN/GENI/STOP <rid>) compatibility.
//   3. --check-batch K prompt construction and strict 0-ULP token equality comparator.
//
// Zero CUDA/HIP/llama dependencies and zero environment reads so this header is host-unit-testable under
// g++-15 and clang++-21 with -Wall -Wextra -Werror -fsanitize=address,undefined.
//
// Planted negative controls (compile-time only; prove tests go RED):
//   -DSTRATA_NEGCTL_IK2_BIND_SLOT_DROP_Q4     omit kc4/vc4/ksc4/vsc4 in bind_slot_visit()
//   -DSTRATA_NEGCTL_IK2_BGEN_SKIP_BUSY_CHECK  allow BGEN admission into an already-busy slot
//   -DSTRATA_NEGCTL_IK2_BGEN_BADM_INVERT      invert BADM <slot> <1|0>
//   -DSTRATA_NEGCTL_IK2_BGEN_DROP_PROMPT_N    emit prompt_n=0 in BGEN DONE line
//   -DSTRATA_NEGCTL_IK2_BDONE_DROP_SPEC       zero out draft_accepted/draft_offered/verify_steps in BDONE
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_UNBOUND_RECS omit rec_old[0..3]/rec_x[0..3] in bind_slot_visit()
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace ik2 {
namespace ms {

/// Copies every slot-owned KV and short-conv pointer from SlotVisit `src` into Visit `dst`.
/// Guarantees full slot isolation across f16 (kc/vc), fp8 (kc8/vc8), q4 (kc4/vc4/ksc4/vsc4),
/// and short-conv histories (h_k/h_v/h_attn/h_mlp).
template <class VisitT, class SlotVisitT>
inline void bind_slot_visit(VisitT& dst, const SlotVisitT& src) {
    dst.kc8 = src.kc8;
    dst.vc8 = src.vc8;
#ifndef STRATA_NEGCTL_IK2_BIND_SLOT_DROP_Q4
    dst.kc4 = src.kc4;
    dst.vc4 = src.vc4;
    dst.ksc4 = src.ksc4;
    dst.vsc4 = src.vsc4;
#endif
    dst.kc = src.kc;
    dst.vc = src.vc;
    dst.h_k = src.h_k;
    dst.h_v = src.h_v;
    dst.h_attn = src.h_attn;
    dst.h_mlp = src.h_mlp;
#ifndef STRATA_NEGCTL_IK2_PAR_SPEC_UNBOUND_RECS
    for (int i = 0; i < 4; ++i) {
        dst.rec_old[i] = src.rec_old[i];
        dst.rec_x[i] = src.rec_x[i];
    }
#endif
}

/// Value advertised in `INFO ... batch_slots=<N>` (0 when solo so frontend keeps solo GEN mode).
inline int info_batch_slots(int g_par) {
    return g_par > 1 ? g_par : 0;
}

enum class ParCmdKind {
    IGNORE = 0,
    QUIT,
    BYIELD,
    STOP,
    BSTOP,
    GEN,
    GENI,
    BGEN,
    BGENI,
};

struct ParCommand {
    ParCmdKind kind = ParCmdKind::IGNORE;
    bool bgen = false;          // true for BGEN / BGENI
    bool has_images = false;    // true for GENI / BGENI
    bool stop_all = false;      // STOP without argument
    int slot = -1;              // BGEN / BGENI / BSTOP slot index
    int rid = 0;                // legacy rid= tag
    int max_new = 0;
    int top_k = 0;
    int hv_req = -1;            // -1 auto, 0 subset, 1 full, 2 invalid
    double temp = 0.0;
    double top_p = 1.0;
    long long seed = -1;
    std::string emb_path;
    std::string ids_str;
    std::string err;
};

inline bool parse_strict_int(const char* s, int& out) {
    if (!s || !*s) return false;
    while (*s && std::isspace((unsigned char) *s)) ++s;
    if (!*s) return false;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s) return false;
    while (*end && std::isspace((unsigned char) *end)) ++end;
    if (*end != '\0') return false;
    out = (int) v;
    return true;
}

inline bool parse_int_token(std::istringstream& in, int& out) {
    std::string tok;
    if (!(in >> tok)) return false;
    return parse_strict_int(tok.c_str(), out);
}

inline bool parse_par_command(const std::string& line, int max_slots, const uint32_t busy_mask, ParCommand& out) {
    out = ParCommand{};
    std::istringstream in(line);
    std::string cmd;
    if (!(in >> cmd)) return true;

    if (cmd == "QUIT") {
        out.kind = ParCmdKind::QUIT;
        return true;
    }
    if (cmd == "BYIELD") {
        out.kind = ParCmdKind::BYIELD;
        return true;
    }
    if (cmd == "STOP") {
        out.kind = ParCmdKind::STOP;
        std::string w;
        if (!(in >> w)) {
            out.stop_all = true;
            return true;
        }
        int rid = -1;
        if (!parse_strict_int(w.c_str(), rid)) {
            out.err = "STOP: invalid rid";
            return false;
        }
        out.rid = rid;
        return true;
    }
    if (cmd == "BSTOP") {
        out.kind = ParCmdKind::BSTOP;
        int slot = -1;
        if (!parse_int_token(in, slot) || slot < 0 || slot >= max_slots) {
            out.err = "BSTOP: invalid slot";
            return false;
        }
        out.slot = slot;
        return true;
    }

    const bool is_bgen = (cmd == "BGEN" || cmd == "BGENI");
    const bool is_gen = (cmd == "GEN" || cmd == "GENI");
    if (!is_bgen && !is_gen) {
        out.kind = ParCmdKind::IGNORE;
        return true;
    }

    out.bgen = is_bgen;
    out.has_images = (cmd == "GENI" || cmd == "BGENI");
    out.kind = is_bgen ? (out.has_images ? ParCmdKind::BGENI : ParCmdKind::BGEN)
                       : (out.has_images ? ParCmdKind::GENI : ParCmdKind::GEN);

    if (is_bgen) {
        int slot = -1;
        int mn = 0;
        if (!parse_int_token(in, slot) || !parse_int_token(in, mn) ||
            slot < 0 || slot >= max_slots || mn < 1) {
            out.err = "BGEN: no such free slot (--parallel " + std::to_string(max_slots) + ") or a bad max_new";
            return false;
        }
#ifndef STRATA_NEGCTL_IK2_BGEN_SKIP_BUSY_CHECK
        if (slot < 32 && ((busy_mask & (1u << slot)) != 0u)) {
            out.err = "BGEN: slot " + std::to_string(slot) + " is busy";
            return false;
        }
#else
        (void) busy_mask;
#endif
        out.slot = slot;
        out.max_new = mn;
    } else {
        if (!(in >> out.max_new)) {
            out.err = "GEN: missing max_new";
            return false;
        }
    }

    std::string w;
    while (in >> w) {
        const size_t eq = w.find('=');
        if (eq == std::string::npos) {
            if (out.has_images && out.emb_path.empty() && out.ids_str.empty() &&
                w.find_first_not_of("0123456789,-") != std::string::npos) {
                out.emb_path = w;
            } else {
                out.ids_str = w;
            }
            continue;
        }
        const std::string k = w.substr(0, eq);
        const std::string v = w.substr(eq + 1);
        if (k == "temperature") out.temp = std::atof(v.c_str());
        else if (k == "top_p") out.top_p = std::atof(v.c_str());
        else if (k == "top_k") out.top_k = std::atoi(v.c_str());
        else if (k == "seed") out.seed = std::atoll(v.c_str());
        else if (k == "rid") out.rid = std::atoi(v.c_str());
        else if (k == "head_vocab") out.hv_req = v == "full" ? 1 : v == "subset" ? 0 : v == "auto" ? -1 : 2;
    }
    return true;
}

struct AdmitDecision {
    bool goes_on = false;
    const char* finish = "length";
};

/// Decides whether a BGEN request continues into batched decode after emitting its first token.
/// Matches src/poly/main.cpp:888-889 and frontend/strata_context.cpp:1432-1454.
inline AdmitDecision decide_bgen_admit(bool is_eos, bool cancelled, int max_new, size_t prompt_n, int ctx_s) {
    if (cancelled) return {false, "cancel"};
    if (is_eos) return {false, "stop"};
    if (max_new <= 1 || (int) prompt_n + 2 > ctx_s) return {false, "length"};
    return {true, "length"};
}

/// Decides whether a batch-decoding BGEN slot finishes after emitting a BT token.
/// Returns nullptr to continue, or the BDONE finish string ("stop" | "cancel" | "length").
inline const char* decide_bgen_step_finish(bool is_eos, bool cancelled, int produced, int max_new,
                                           size_t held_n, int ctx_s) {
    if (is_eos) return "stop";
    if (cancelled) return "cancel";
    if (produced >= max_new) return "length";
    if ((int) held_n + 2 > ctx_s) return "length";
    return nullptr;
}

inline std::string format_bgen_pp(size_t done, size_t total, double ms, double tps, int cached) {
    char b[160];
    std::snprintf(b, sizeof b, "PP %zu %zu %.0f %.1f %d\n", done, total, ms, tps, cached);
    return std::string(b);
}

inline std::string format_bgen_first_token(int tok) {
    char b[64];
    std::snprintf(b, sizeof b, "T %d\n", tok);
    return std::string(b);
}

inline std::string format_bgen_done(int produced, size_t prompt_n, double prompt_ms, double decode_ms,
                                    const char* finish, int cached, unsigned long long hits,
                                    unsigned long long picks) {
#ifdef STRATA_NEGCTL_IK2_BGEN_DROP_PROMPT_N
    prompt_n = 0;
#endif
    char b[256];
    std::snprintf(b, sizeof b, "DONE %d %zu %.1f %.1f %s 0 0 %d %llu %llu\n",
                  produced, prompt_n, prompt_ms, decode_ms, finish, cached, hits, picks);
    return std::string(b);
}

inline std::string format_badm(int slot, bool ok) {
#ifdef STRATA_NEGCTL_IK2_BGEN_BADM_INVERT
    ok = !ok;
#endif
    char b[64];
    std::snprintf(b, sizeof b, "BADM %d %d\n", slot, ok ? 1 : 0);
    return std::string(b);
}

inline std::string format_bt(int slot, int tok) {
    char b[64];
    std::snprintf(b, sizeof b, "BT %d %d\n", slot, tok);
    return std::string(b);
}

inline std::string format_bdone(int slot, int produced, const char* finish, double decode_ms,
                                long long draft_accepted = 0, long long draft_offered = 0,
                                long long verify_steps = 0) {
    char b[192];
    if (draft_accepted > 0 || draft_offered > 0 || verify_steps > 0) {
#ifdef STRATA_NEGCTL_IK2_BDONE_DROP_SPEC
        draft_accepted = 0;
        draft_offered = 0;
        verify_steps = 0;
#endif
        std::snprintf(b, sizeof b, "BDONE %d %d %s %.1f %lld %lld %lld\n",
                      slot, produced, finish, decode_ms,
                      draft_accepted, draft_offered, verify_steps);
    } else {
        std::snprintf(b, sizeof b, "BDONE %d %d %s %.1f\n", slot, produced, finish, decode_ms);
    }
    return std::string(b);
}

/// Builds K prompts of distinct lengths: base_ids[j..end) for j in 0..k-1 (mirrors src/poly/main.cpp:970).
inline std::vector<std::vector<int>> make_check_batch_prompts(const std::vector<int>& base_ids, int k) {
    std::vector<std::vector<int>> prompts;
    if (k <= 0 || base_ids.size() < (size_t) k) return prompts;
    prompts.reserve((size_t) k);
    for (int j = 0; j < k; ++j) {
        prompts.emplace_back(base_ids.begin() + j, base_ids.end());
    }
    return prompts;
}

struct BatchParityResult {
    bool ok = true;
    std::vector<size_t> matched;
    int first_bad_slot = -1;
    size_t first_bad_pos = 0;
};

/// Strict 0-ULP greedy token equality check across K concurrent slots vs solo references.
inline BatchParityResult compare_batch_tokens(const std::vector<std::vector<int>>& want,
                                              const std::vector<std::vector<int>>& got,
                                              int max_new) {
    BatchParityResult res;
    if (want.size() != got.size() || max_new < 0) {
        res.ok = false;
        return res;
    }
    res.matched.assign(want.size(), 0);
    for (size_t j = 0; j < want.size(); ++j) {
        const size_t expected_n = (size_t) max_new;
        if (want[j].size() != expected_n || got[j].size() != expected_n) {
            res.ok = false;
        }
        size_t same = 0;
        const size_t lim = want[j].size() < got[j].size() ? want[j].size() : got[j].size();
        while (same < lim && want[j][same] == got[j][same]) ++same;
        res.matched[j] = same;
        if (same < expected_n) {
            if (res.first_bad_slot < 0) {
                res.first_bad_slot = (int) j;
                res.first_bad_pos = same;
            }
            res.ok = false;
        }
    }
    return res;
}

/// Decides whether the prefill loop should save an early-prefix or periodic snapshot
/// into the `snaps` ring before `prompt_done()` runs on the final chunk.
/// Saves on the first non-final chunk that advances past `cached`, and periodically
/// whenever progress since `last_snap_pos` reaches `snap_period`.
/// Guards `p0 > 0 && cached >= 0` so invalid offsets never trigger a save.
inline bool should_save_early_snap(int p0, int cached, int prompt_n, bool last_c, bool has_early_snap,
                                   int last_snap_pos = -1, int snap_period = 1024) {
#ifdef STRATA_NEGCTL_IK2_EARLY_SNAP_DISABLE
    (void) p0;
    (void) cached;
    (void) prompt_n;
    (void) last_c;
    (void) has_early_snap;
    (void) last_snap_pos;
    (void) snap_period;
    return false;
#else
    if (last_c || p0 <= 0 || cached < 0 || p0 <= cached || p0 >= prompt_n) return false;
    if (!has_early_snap) return true;
    return last_snap_pos >= 0 && snap_period > 0 && (p0 - last_snap_pos) >= snap_period;
#endif
}

/// Selects a victim snapshot index using per-slot ring partitioning and stateless
/// oldest-non-anchor eviction.
/// Partitions `snaps` evenly across `g_par` slots when `g_par > 1 && cap >= g_par`.
/// Within the slot's partition `[lo, hi)`:
///   1. Reuses any empty (`pos < 0`) entry first; when partitioned, also reuses
///      any foreign (`snap.slot != slot`) entry inside `[lo, hi)`.
///   2. Retains the earliest valid snapshot (smallest `pos`, the anchor) whenever `hi - lo >= 2`.
///   3. Evicts the oldest non-anchor entry (smallest `pos` with `i != anchor`),
///      breaking ties by smallest index. Stateless — no shared `snap_next` coupling.
template <class SnapT>
inline int select_snap_victim(const std::vector<SnapT>& snaps, int slot, int g_par, int& snap_next) {
    const int cap = (int) snaps.size();
    if (cap <= 0) return -1;
#ifdef STRATA_NEGCTL_IK2_SNAP_GLOBAL_FIFO
    (void) slot;
    (void) g_par;
    const int idx = ((snap_next % cap) + cap) % cap;
    snap_next = (idx + 1) % cap;
    return idx;
#else
    (void) snap_next;
    int lo = 0;
    int hi = cap;
    const bool partitioned = (g_par > 1 && cap >= g_par && slot >= 0 && slot < g_par);
    if (partitioned) {
        const int per = cap / g_par;
        lo = slot * per;
        hi = (slot == g_par - 1) ? cap : (lo + per);
    }
    for (int i = lo; i < hi; ++i) {
        if (snaps[i].pos < 0 || (partitioned && snaps[i].slot != slot)) return i;
    }
    const int span = hi - lo;
    if (span <= 1) return lo;
    int anchor = lo;
    for (int i = lo + 1; i < hi; ++i) {
        if (snaps[i].pos < snaps[anchor].pos) anchor = i;
    }
    int victim = -1;
    for (int i = lo; i < hi; ++i) {
        if (i == anchor) continue;
        if (victim < 0 || snaps[i].pos < snaps[victim].pos) victim = i;
    }
    return (victim >= 0) ? victim : anchor;
#endif
}

/// Selects the latest valid snapshot for `slot` whose `pos <= L` and `pos < prompt_n`.
/// Returns the index in `snaps`, or `-1` if no snapshot can be restored (forcing reset).
template <class SnapT>
inline int select_best_snap(const std::vector<SnapT>& snaps, int slot, size_t L, size_t prompt_n) {
#ifdef STRATA_NEGCTL_IK2_SNAP_IGNORE_EARLY
    (void) snaps;
    (void) slot;
    (void) L;
    (void) prompt_n;
    return -1;
#else
    int best = -1;
    for (int i = 0; i < (int) snaps.size(); ++i) {
        if (snaps[i].slot == slot && snaps[i].pos >= 0 && snaps[i].pos <= (int) L &&
            snaps[i].pos < (int) prompt_n && (best < 0 || snaps[i].pos > snaps[best].pos)) {
            best = i;
        }
    }
    return best;
#endif
}

}   // namespace ms
}   // namespace ik2
