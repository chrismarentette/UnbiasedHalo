// Pure-host multi-slot BGEN/BT/BDONE/BADM/BSTOP router for the UnbiasedStrata frontend.
//
// Zero CUDA / llama / httplib dependencies so it can be unit-tested directly on any host compiler.
// Performs zero floating-point arithmetic on logits or activations: it only routes integer token IDs
// and slot lifecycle transitions, guaranteeing 0-ULP bit-exact parity with solo GEN/T/DONE.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata_frontend {

enum class MultiSlotState {
    FREE = 0,
    ADMITTING,
    ACTIVE,
    STOPPING,
};

inline double compute_kv_cache_usage_ratio(uint64_t kv_used, int64_t n_ctx, int capacity) {
    if (n_ctx <= 0 || capacity <= 0 || kv_used == 0) {
        return 0.0;
    }
#ifdef NEGCTL_KV_DENOM
    const double denom = static_cast<double>(n_ctx);
    (void) capacity;
#else
    const double denom = static_cast<double>(n_ctx) * static_cast<double>(capacity);
#endif
    if (!(denom > 0.0)) {
        return 0.0;
    }
    return std::clamp(static_cast<double>(kv_used) / denom, 0.0, 1.0);
}

struct MultiSlotEntry {
    int            id              = 0;
    MultiSlotState state           = MultiSlotState::FREE;
    int32_t        task_id         = -1;
    int32_t        max_new         = 0;
    int32_t        produced        = 0;
    uint64_t       n_prompt_tokens = 0;
    uint64_t       prefill_done    = 0;
    bool           stop_sent       = false;

    bool active() const { return state != MultiSlotState::FREE; }
};

// Shared-prefix cache metadata for one batch slot (card f0fc35).
// Only the first kMaxPrefixTokens IDs are retained so memory stays tiny and deterministic;
// prefix_hash is a deterministic FNV-1a digest of exactly those retained IDs, used as a
// fast metadata tag - exact token comparison always decides a prefix match.
struct SharedPrefixSlot {
    uint64_t             prefix_hash      = 0;
    size_t               prefix_len       = 0;
    std::vector<int32_t> prefix_tokens;
    int                  donor_slot       = -1;  // active sibling matching at admission (-1: none)
    size_t               donor_prefix_len = 0;

    bool valid() const { return prefix_len > 0 && !prefix_tokens.empty(); }

    void clear() {
        prefix_hash      = 0;
        prefix_len       = 0;
        prefix_tokens.clear();
        donor_slot       = -1;
        donor_prefix_len = 0;
    }
};

// Result of donor-aware prefix lookup against all recorded slots.
struct PrefixDonorMatch {
    int      slot               = -1;
    size_t   matched_prefix_len = 0;
    uint64_t prefix_hash        = 0;
    bool     active             = false;  // donor is an ACTIVE/ADMITTING/STOPPING sibling
};

// Result of donor-aware free-slot admission selection.
struct SlotSelection {
    int      slot                    = -1;
    size_t   cached_prefix_len       = 0;  // exact prefix match on the selected free slot
    uint64_t uncached_prompt_tokens  = 0;  // n_prompt - cached_prefix_len (saturating)
    int      active_donor_slot       = -1; // best active sibling donor sharing prefix (-1: none)
    size_t   active_donor_prefix_len = 0;
};

enum class MultiSlotEventKind {
    NONE = 0,
    TOKEN,
    DONE,
    ADM_OK,
    ADM_REFUSED,
    ERR,
    IGNORED,
};

struct MultiSlotEvent {
    MultiSlotEventKind kind             = MultiSlotEventKind::NONE;
    int                slot             = -1;
    int32_t            token            = -1;
    long long          produced         = 0;
    double             decode_ms        = 0.0;
    long long          draft_accepted   = 0;
    long long          draft_offered    = 0;
    long long          verify_steps     = 0;
    bool               has_verify_steps = false;
    std::string        finish;
    std::string        message;
};

class MultiSlotRouter {
public:
    explicit MultiSlotRouter(int capacity = 1) {
        reset(capacity);
    }

    void reset(int capacity) {
        const int cap = std::max(1, capacity);
        slots_.clear();
        slots_.reserve(static_cast<size_t>(cap));
        for (int i = 0; i < cap; ++i) {
            MultiSlotEntry e;
            e.id = i;
            slots_.push_back(e);
        }
        slot_prefix_info_.assign(static_cast<size_t>(cap), SharedPrefixSlot{});
    }

    int capacity() const { return static_cast<int>(slots_.size()); }
    bool enabled() const { return slots_.size() > 1; }

    int active_count() const {
        int n = 0;
        for (const auto & s : slots_) {
            if (s.active()) {
                ++n;
            }
        }
        return n;
    }

    bool any_active() const {
        for (const auto & s : slots_) {
            if (s.active()) {
                return true;
            }
        }
        return false;
    }

    int find_free_slot() const {
        for (const auto & s : slots_) {
            if (s.state == MultiSlotState::FREE) {
                return s.id;
            }
        }
        return -1;
    }

    // Selects a FREE slot maximizing exact longest common prefix (LCP) length against each
    // free slot's last recorded prompt token IDs (fewest uncached prompt tokens).
    // When capacity() <= 1, prompt is empty, or multiple free slots tie (including 0-token match),
    // preserves exact FIFO lowest-index tie-breaker (0..cap-1).
    int select_free_slot_for_prompt(const int32_t * prompt_ids, size_t n_prompt) const {
        if (slots_.size() <= 1 || prompt_ids == nullptr || n_prompt == 0) {
            return find_free_slot();
        }
#ifdef NEGCTL_IGNORE_PREFIX_AFFINITY
        return find_free_slot();
#else
        int    best_slot = -1;
        size_t best_lcp  = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].state != MultiSlotState::FREE) {
                continue;
            }
            const size_t lcp = slot_prefix_lcp(i, prompt_ids, n_prompt);
            if (best_slot < 0 || lcp > best_lcp) {
                best_slot = slots_[i].id;
                best_lcp  = lcp;
            }
        }
        return best_slot;
#endif
    }

    int select_free_slot_for_prompt(const std::vector<int32_t> & prompt_ids) const {
        return select_free_slot_for_prompt(prompt_ids.data(), prompt_ids.size());
    }

    // Best exact matching recorded prefix across all slots, preferring a FREE (idle/finished)
    // slot over an active sibling on an equal-length tie, then the lowest slot id.
    PrefixDonorMatch find_prefix_donor(const int32_t * prompt_ids, size_t n_prompt) const {
        PrefixDonorMatch best;
        if (slots_.size() <= 1 || prompt_ids == nullptr || n_prompt == 0) {
            return best;
        }
        for (size_t i = 0; i < slots_.size() && i < slot_prefix_info_.size(); ++i) {
            const auto & meta = slot_prefix_info_[i];
            if (!meta.valid()) {
                continue;
            }
#ifdef NEGCTL_PREFIX_NO_EXACT
            // Planted negative control: length/hash metadata only, ignoring the actual token IDs.
            const size_t lcp = std::min(meta.prefix_len, n_prompt);
#else
            const size_t lcp = longest_common_prefix(meta.prefix_tokens, prompt_ids, n_prompt);
#endif
            if (lcp == 0) {
                continue;
            }
            const bool active = slots_[i].active();
            if (best.slot < 0 || lcp > best.matched_prefix_len ||
                (lcp == best.matched_prefix_len &&
                 ((!active && best.active) || (active == best.active && static_cast<int>(i) < best.slot)))) {
                best.slot               = slots_[i].id;
                best.matched_prefix_len = lcp;
                best.prefix_hash        = meta.prefix_hash;
                best.active             = active;
            }
        }
        return best;
    }

    PrefixDonorMatch find_prefix_donor(const std::vector<int32_t> & prompt_ids) const {
        return find_prefix_donor(prompt_ids.data(), prompt_ids.size());
    }

    // Donor-aware admission selection: the free slot with the longest exact cached prefix
    // (fewest uncached prompt tokens), plus active sibling donor metadata when it exists.
    SlotSelection pick_slot_for_tokens(const int32_t * prompt_ids, size_t n_prompt) const {
        SlotSelection sel;
        if (slots_.size() <= 1) {
            // Solo mode is 100% untouched: no prefix metadata path is consulted.
            sel.slot = find_free_slot();
            sel.uncached_prompt_tokens = static_cast<uint64_t>(n_prompt);
            return sel;
        }
        sel.slot = select_free_slot_for_prompt(prompt_ids, n_prompt);
        if (sel.slot < 0) {
            return sel;
        }
        if (prompt_ids != nullptr && n_prompt > 0) {
            const size_t cached = slot_prefix_lcp(static_cast<size_t>(sel.slot), prompt_ids, n_prompt);
            sel.cached_prefix_len = cached;
            sel.uncached_prompt_tokens = cached < n_prompt ? static_cast<uint64_t>(n_prompt - cached) : 0;
            // Prefer an active sibling donor metadata tag (never the slot we are about to allocate).
            size_t best_lcp = 0;
            for (size_t i = 0; i < slots_.size() && i < slot_prefix_info_.size(); ++i) {
                if (slots_[i].id == sel.slot || !slots_[i].active() || !slot_prefix_info_[i].valid()) {
                    continue;
                }
                const size_t lcp = slot_prefix_lcp(i, prompt_ids, n_prompt);
                if (lcp > best_lcp) {
                    best_lcp = lcp;
                    sel.active_donor_slot = slots_[i].id;
                    sel.active_donor_prefix_len = lcp;
                }
            }
        } else {
            sel.uncached_prompt_tokens = static_cast<uint64_t>(n_prompt);
        }
        return sel;
    }

    SlotSelection pick_slot_for_tokens(const std::vector<int32_t> & prompt_ids) const {
        return pick_slot_for_tokens(prompt_ids.data(), prompt_ids.size());
    }

    uint64_t estimate_uncached_prompt_tokens(int slot, const int32_t * prompt_ids, size_t n_prompt) const {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return static_cast<uint64_t>(n_prompt);
        }
        if (slots_.size() <= 1 || prompt_ids == nullptr || n_prompt == 0) {
            return static_cast<uint64_t>(n_prompt);
        }
        const size_t cached = slot_prefix_lcp(static_cast<size_t>(slot), prompt_ids, n_prompt);
        return cached < n_prompt ? static_cast<uint64_t>(n_prompt - cached) : 0;
    }

    void record_prompt_prefix(int slot, const int32_t * prompt_ids, size_t n_prompt) {
        if (slots_.size() <= 1 || slot < 0 || slot >= static_cast<int>(slot_prefix_info_.size())) {
            return;
        }
        auto & dst = slot_prefix_info_[static_cast<size_t>(slot)];
        dst.clear();
        if (prompt_ids == nullptr || n_prompt == 0) {
            return;
        }
        const size_t copy_n = std::min(n_prompt, kMaxPrefixTokens);
        dst.prefix_tokens.assign(prompt_ids, prompt_ids + copy_n);
        dst.prefix_len  = dst.prefix_tokens.size();
        dst.prefix_hash = hash_tokens(dst.prefix_tokens.data(), dst.prefix_len);
        // Tag donor metadata only for an admitted/active slot: the best active sibling sharing prefix.
        if (slots_[static_cast<size_t>(slot)].active()) {
            size_t best_lcp = 0;
            for (size_t i = 0; i < slots_.size() && i < slot_prefix_info_.size(); ++i) {
                if (static_cast<int>(i) == slot || !slots_[i].active() || !slot_prefix_info_[i].valid()) {
                    continue;
                }
                const size_t lcp = longest_common_prefix(
                    slot_prefix_info_[i].prefix_tokens, prompt_ids, n_prompt);
                if (lcp > best_lcp) {
                    best_lcp       = lcp;
                    dst.donor_slot = slots_[i].id;
                }
            }
            dst.donor_prefix_len = best_lcp;
        }
    }

    void record_prompt_prefix(int slot, const std::vector<int32_t> & prompt_ids) {
        record_prompt_prefix(slot, prompt_ids.data(), prompt_ids.size());
    }

    void clear_prompt_prefix(int slot) {
        if (slot < 0 || slot >= static_cast<int>(slot_prefix_info_.size())) {
            return;
        }
        slot_prefix_info_[static_cast<size_t>(slot)].clear();
    }

    // Prefix metadata accessors (bounded to first kMaxPrefixTokens token IDs).
    const SharedPrefixSlot * shared_prefix(int slot) const {
        if (slot < 0 || slot >= static_cast<int>(slot_prefix_info_.size())) {
            return nullptr;
        }
        return &slot_prefix_info_[static_cast<size_t>(slot)];
    }

    size_t prefix_len(int slot) const {
        const SharedPrefixSlot * p = shared_prefix(slot);
        return p != nullptr ? p->prefix_len : 0;
    }

    uint64_t prefix_hash(int slot) const {
        const SharedPrefixSlot * p = shared_prefix(slot);
        return p != nullptr ? p->prefix_hash : 0;
    }

    int donor_slot(int slot) const {
        const SharedPrefixSlot * p = shared_prefix(slot);
        return p != nullptr ? p->donor_slot : -1;
    }

    size_t donor_prefix_len(int slot) const {
        const SharedPrefixSlot * p = shared_prefix(slot);
        return p != nullptr ? p->donor_prefix_len : 0;
    }

    int find_slot_by_task(int32_t task_id) const {
        for (const auto & s : slots_) {
            if (s.active() && s.task_id == task_id) {
                return s.id;
            }
        }
        return -1;
    }

    const MultiSlotEntry * get(int slot) const {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return nullptr;
        }
        return &slots_[static_cast<size_t>(slot)];
    }

    const std::vector<MultiSlotEntry> & entries() const { return slots_; }

    uint64_t kv_used_tokens() const {
        uint64_t total = 0;
        for (const auto & s : slots_) {
            if (s.active()) {
                const uint64_t gen = s.produced > 0 ? static_cast<uint64_t>(s.produced) : 0;
                total += s.n_prompt_tokens + gen;
            }
        }
        return total;
    }

    double kv_cache_usage_ratio(int64_t n_ctx) const {
        return compute_kv_cache_usage_ratio(kv_used_tokens(), n_ctx, capacity());
    }

    bool try_admit(int slot, int32_t task_id, int32_t max_new, uint64_t n_prompt_tokens = 0) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || max_new < 1) {
            return false;
        }
        auto & s = slots_[static_cast<size_t>(slot)];
        if (s.state != MultiSlotState::FREE) {
            return false;
        }
        s.state           = MultiSlotState::ADMITTING;
        s.task_id         = task_id;
        s.max_new         = max_new;
        s.produced        = 0;
        s.n_prompt_tokens = n_prompt_tokens;
        s.prefill_done    = 0;
        s.stop_sent       = false;
        return true;
    }

    void record_prefill_progress(int slot, uint64_t done) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return;
        }
#ifdef NEGCTL_PP_UNWIRED
        (void) done;
        return;
#else
        auto & s = slots_[static_cast<size_t>(slot)];
        if (!s.active()) {
            return;
        }
        const uint64_t clamped = std::min(done, s.n_prompt_tokens);
        if (clamped > s.prefill_done) {
            s.prefill_done = clamped;
        }
#endif
    }

    void mark_prefill_done(int slot) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return;
        }
        auto & s = slots_[static_cast<size_t>(slot)];
        if (s.active()) {
            s.prefill_done = s.n_prompt_tokens;
        }
    }

    bool mark_stop_sent(int slot) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return false;
        }
        auto & s = slots_[static_cast<size_t>(slot)];
        if (!s.active()) {
            return false;
        }
        s.state     = MultiSlotState::STOPPING;
        s.stop_sent = true;
        return true;
    }

    void record_token(int slot) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return;
        }
        auto & s = slots_[static_cast<size_t>(slot)];
        if (s.active()) {
            s.prefill_done = s.n_prompt_tokens;
            ++s.produced;
        }
    }

    void release(int slot) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return;
        }
        auto & s = slots_[static_cast<size_t>(slot)];
        s.state           = MultiSlotState::FREE;
        s.task_id         = -1;
        s.max_new         = 0;
        s.produced        = 0;
#ifndef NEGCTL_KV_RESET
        s.n_prompt_tokens = 0;
        s.prefill_done    = 0;
#endif
        s.stop_sent       = false;
#ifdef NEGCTL_RELEASE_CORRUPT
        // Planted negative control: wrongly drop the slot's cached prompt prefix on release.
        if (slot >= 0 && slot < static_cast<int>(slot_prefix_info_.size())) {
            slot_prefix_info_[static_cast<size_t>(slot)].clear();
        }
#else
        // Keep prefix_tokens/hash/len cached for future reuse after the slot finishes; only the
        // active donor links are cleared so no slot keeps a stale reference to a released sibling.
        if (slot >= 0 && slot < static_cast<int>(slot_prefix_info_.size())) {
            slot_prefix_info_[static_cast<size_t>(slot)].donor_slot       = -1;
            slot_prefix_info_[static_cast<size_t>(slot)].donor_prefix_len = 0;
            for (auto & meta : slot_prefix_info_) {
                if (meta.donor_slot == slot) {
                    meta.donor_slot       = -1;
                    meta.donor_prefix_len = 0;
                }
            }
        }
#endif
    }

    // Converts "GEN <max_new> ..." -> "BGEN <slot> <max_new> ... <id,id,...>\n"
    // and      "GENI <max_new> ..." -> "BGENI <slot> <max_new> ... <id,id,...>\n".
    static std::string format_bgen(int slot, const std::string & header, const std::vector<int32_t> & ids) {
        std::string req;
        const std::string slot_str = std::to_string(slot);
        if (header.rfind("GENI ", 0) == 0) {
            req.reserve(header.size() + slot_str.size() + ids.size() * 7 + 8);
            req += "BGENI ";
            req += slot_str;
            req += header.substr(4);
        } else if (header.rfind("GEN ", 0) == 0) {
            req.reserve(header.size() + slot_str.size() + ids.size() * 7 + 8);
            req += "BGEN ";
            req += slot_str;
            req += header.substr(3);
        } else {
            req.reserve(header.size() + slot_str.size() + ids.size() * 7 + 8);
            req += "BGEN ";
            req += slot_str;
            req += ' ';
            req += header;
        }
        req += ' ';
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) {
                req += ',';
            }
            req += std::to_string(ids[i]);
        }
        req += '\n';
        return req;
    }

    static std::string format_bstop(int slot) {
        return "BSTOP " + std::to_string(slot) + "\n";
    }

    // Parses engine batch protocol lines:
    //   BT <slot> <token>
    //   BDONE <slot> <produced> <finish> <decode_ms> [<drafts_accepted> <drafts_offered> <verify_steps>]
    //   BADM <slot> <0|1>
    //   ERR ...
    static MultiSlotEvent parse_line(const std::string & line) {
        MultiSlotEvent ev;
        if (line.rfind("BT ", 0) == 0) {
            int s = -1;
            int tok = -1;
            if (std::sscanf(line.c_str() + 3, "%d %d", &s, &tok) == 2 && s >= 0) {
                ev.kind  = MultiSlotEventKind::TOKEN;
                ev.slot  = s;
                ev.token = static_cast<int32_t>(tok);
            } else {
                ev.kind = MultiSlotEventKind::IGNORED;
            }
            return ev;
        }
        if (line.rfind("BDONE ", 0) == 0) {
            int s = -1;
            long long prod = 0;
            char fin[32] = {0};
            double ms = 0.0;
            long long d_acc = 0, d_off = 0, v_steps = 0;
            const int got = std::sscanf(line.c_str() + 6, "%d %lld %31s %lf %lld %lld %lld",
                                        &s, &prod, fin, &ms, &d_acc, &d_off, &v_steps);
            if (got >= 3 && s >= 0) {
                ev.kind      = MultiSlotEventKind::DONE;
                ev.slot      = s;
                ev.produced  = prod;
                ev.finish    = fin;
                ev.decode_ms = (got >= 4) ? ms : 0.0;
                if (got >= 6) {
                    ev.draft_accepted = d_acc;
                    ev.draft_offered  = d_off;
                }
                if (got >= 7) {
                    ev.verify_steps     = v_steps;
                    ev.has_verify_steps = true;
                }
            } else {
                ev.kind = MultiSlotEventKind::IGNORED;
            }
            return ev;
        }
        if (line.rfind("BADM ", 0) == 0) {
            int s = -1;
            int ok = 0;
            if (std::sscanf(line.c_str() + 5, "%d %d", &s, &ok) == 2 && s >= 0) {
                ev.kind = (ok != 0) ? MultiSlotEventKind::ADM_OK : MultiSlotEventKind::ADM_REFUSED;
                ev.slot = s;
            } else {
                ev.kind = MultiSlotEventKind::IGNORED;
            }
            return ev;
        }
        if (line.rfind("ERR", 0) == 0) {
            ev.kind    = MultiSlotEventKind::ERR;
            ev.message = line.size() > 4 ? line.substr(4) : "the engine reported an error";
            return ev;
        }
        ev.kind = MultiSlotEventKind::IGNORED;
        return ev;
    }

    // Parses a line and applies the corresponding slot state transition.
    MultiSlotEvent route_line(const std::string & line) {
        MultiSlotEvent ev = parse_line(line);
        if (ev.slot < 0 || ev.slot >= static_cast<int>(slots_.size())) {
            return ev;
        }
        auto & s = slots_[static_cast<size_t>(ev.slot)];
        switch (ev.kind) {
            case MultiSlotEventKind::ADM_OK:
                if (s.state == MultiSlotState::ADMITTING) {
                    s.state = MultiSlotState::ACTIVE;
                }
                if (s.active()) {
                    s.prefill_done = s.n_prompt_tokens;
                }
                break;
            case MultiSlotEventKind::ADM_REFUSED:
                if (s.state == MultiSlotState::ADMITTING || s.state == MultiSlotState::STOPPING) {
                    release(ev.slot);
                }
                break;
            case MultiSlotEventKind::TOKEN:
                if (s.active()) {
                    s.prefill_done = s.n_prompt_tokens;
                    ++s.produced;
                }
                break;
            case MultiSlotEventKind::DONE:
                if (s.active()) {
                    release(ev.slot);
                }
                break;
            default:
                break;
        }
        return ev;
    }

private:
    static constexpr size_t kMaxPrefixTokens = 512;

    static size_t longest_common_prefix(const std::vector<int32_t> & a, const int32_t * b, size_t b_len) {
        const size_t n = std::min(a.size(), b_len);
        size_t i = 0;
        while (i < n && a[i] == b[i]) {
            ++i;
        }
        return i;
    }

    static uint64_t hash_tokens(const int32_t * ids, size_t n) {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = static_cast<uint32_t>(ids[i]);
            for (int shift = 0; shift < 32; shift += 8) {
                h ^= static_cast<uint64_t>((v >> shift) & 0xffU);
                h *= 1099511628211ULL;
            }
        }
        return h;
    }

    size_t slot_prefix_lcp(size_t slot, const int32_t * prompt_ids, size_t n_prompt) const {
        if (slot >= slot_prefix_info_.size() || slot_prefix_info_[slot].prefix_len == 0) {
            return 0;
        }
        const auto & meta = slot_prefix_info_[slot];
#ifdef NEGCTL_PREFIX_NO_EXACT
        (void) prompt_ids;
        return std::min(meta.prefix_len, n_prompt);
#else
        return longest_common_prefix(meta.prefix_tokens, prompt_ids, n_prompt);
#endif
    }

    std::vector<MultiSlotEntry>     slots_;
    std::vector<SharedPrefixSlot>   slot_prefix_info_;
};

} // namespace strata_frontend
