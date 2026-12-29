// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
    }
    if (best_len < min_match_) return 0;
    // ---- EDIT CARRY (see the header). The exact winner may be the ORIGINAL block while a strictly newer
    // candidate is the model's own EDITED rewrite of it: the rename is in the newer copy's continuation. If a
    // newer candidate still matches at least min_match_ tokens back AND its forward continuation is a
    // bounded edit of the winner's (prefix, one <= kMaxCarrySubst run per side, re-alignment), propose from
    // the EDITED copy so the substitution carries into the copy. Slots are most-recent-first, so the first
    // hit is the freshest applied edit. Anything else leaves the exact-match proposal untouched.
    size_t carry_end = best_end;
    int carry_len = best_len;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p <= best_end || p >= cur) continue;            // only STRICTLY newer than the winner
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
        if (len < min_match_) continue;
        if (edited_copy_of(best_end, p, (size_t) len)) { carry_end = p; carry_len = len; break; }
    }
    last_match_ = carry_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = carry_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

// True when the continuation of `p_new` is the continuation of `p_old` with ONE bounded substitution run:
// a (possibly empty) shared prefix, then 1..kMaxCarrySubst tokens replaced on each side, then at least
// min_match_ re-aligned tokens. Everything is bounded: the old side reads only indices < p_new (past that,
// the older text's continuation IS the newer occurrence's matched region, and any repeating block would
// "re-align" with itself), and the new side only indices < hist_.size() - new_len (the current suffix's
// matched region is prediction territory, not evidence of a past edit).
bool SuffixDrafter::edited_copy_of(size_t p_old, size_t p_new, size_t new_len) const {
    const size_t old_bound = p_new + 1 >= new_len ? p_new + 1 - new_len : 0;   // exclusive
    const size_t n = hist_.size();
    const size_t new_bound = n > new_len ? n - new_len : 0;   // exclusive
    size_t a = p_old + 1, b = p_new + 1;
    if (a >= old_bound || b >= new_bound) return false;
    size_t t = 0;
    // the shared prefix: both copies say the same thing up to the edit
    while (t < (size_t) max_match_ && a + t < old_bound && b + t < new_bound && hist_[a + t] == hist_[b + t]) ++t;
    if (t >= (size_t) max_match_ || a + t >= old_bound || b + t >= new_bound) return false;   // no divergence in the window
    // one substituted run of 1..kMaxCarrySubst tokens per side, then re-alignment of min_match_ tokens
    for (int ea = 1; ea <= kMaxCarrySubst; ++ea) {
        if (a + t + (size_t) ea >= old_bound) return false;
        for (int eb = 1; eb <= kMaxCarrySubst; ++eb) {
            if (b + t + (size_t) eb >= new_bound) break;
            size_t r = 0;
            while (r < (size_t) min_match_ && a + t + (size_t) ea + r < old_bound &&
                   b + t + (size_t) eb + r < new_bound && hist_[a + t + (size_t) ea + r] == hist_[b + t + (size_t) eb + r])
                ++r;
            if ((int) r >= min_match_) return true;     // re-aligned: the newer continuation IS the edit
        }
    }
    return false;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
