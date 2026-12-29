// include/strata/spec/draft_source.hpp - a source of draft tokens beside the MTP layer (--lookup-chain).
//
// A source proposes how the context continues; the verify window checks the proposal, so a source can only change
// the speed, never the output. The engine asks its sources after the MTP has drafted: the context it passes ends
// with those MTP drafts (not yet verified), and whatever a source returns is appended to the same window.
//
// The built-in source is the request's own text (PromptLookupSource: the suffix drafter over prompt + output).
// Other sources (a retrieval store over a codebase or earlier conversations) register with
// extra_draft_sources() before the first request; the engine takes the proposal with the longest match.
#pragma once

#include "strata/spec/suffix_drafter.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata::spec {

/// Capabilities advertised by a DraftSource.
struct DraftCaps {
    int max_k = 0;                     ///< Maximum draft tokens proposed in a single call (0 = unspecified).
    bool supports_chain = false;       ///< Can chain onto pending unverified drafts (n_pending > 0).
    bool supports_confidence = false;  ///< Populates confidence / match scores.
    bool supports_tree = false;        ///< Supports tree-structured draft proposals.
    bool supports_slots = false;       ///< Supports per-slot independent state.
};

/// Result returned by propose_from_sources() metadata overload.
struct DraftResult {
    const int32_t* tokens = nullptr;    ///< Pointer to proposed tokens (caller's `out` buffer, or nullptr).
    int count = 0;                      ///< Number of tokens proposed (0 = none).
    int match = 0;                      ///< Match length / confidence proxy (0 = none).
    float confidence = 0.0f;            ///< Optional normalized confidence [0, 1] (0 when unavailable).
    int source_index = -1;              ///< Winning source index (0 = own, >=1 = extra, -1 = none).
    const char* source_name = nullptr;  ///< Winning source name (nullptr when none).
};

/// Optional counters for speculative drafting (zero overhead when pointer is null).
struct SpecTelemetry {
    uint64_t proposals = 0;      ///< Number of propose_from_sources() calls.
    uint64_t hits = 0;           ///< Calls returning >= 1 token meeting min_match.
    uint64_t draft_tokens = 0;   ///< Total draft tokens proposed across hits.
    uint64_t accepted = 0;       ///< Total draft tokens accepted by verify.
    uint64_t verify_tokens = 0;  ///< Total tokens processed by verify.

    void record_proposal(int n_proposed) noexcept {
        ++proposals;
        if (n_proposed > 0) {
            ++hits;
            draft_tokens += static_cast<uint64_t>(n_proposed);
        }
    }
    void record_verify(int n_verified, int n_accepted) noexcept {
        if (n_verified > 0) verify_tokens += static_cast<uint64_t>(n_verified);
        if (n_accepted > 0) accepted += static_cast<uint64_t>(n_accepted);
    }
    double hit_rate() const noexcept {
        return proposals == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(proposals);
    }
    double accept_rate() const noexcept {
        return draft_tokens == 0 ? 0.0 : static_cast<double>(accepted) / static_cast<double>(draft_tokens);
    }
    void reset() noexcept { *this = SpecTelemetry{}; }
};

class DraftSource {
public:
    virtual ~DraftSource() = default;
    virtual const char* name() const = 0;
    /// Static capabilities of this draft source (backward-compatible default).
    virtual DraftCaps caps() const noexcept { return {}; }
    /// A new request starts (its prompt follows through append()).
    virtual void reset() {}
    /// Committed context, in order: the request's prompt, then every token the verify windows accept.
    virtual void append(const int32_t* tokens, size_t n) { (void) tokens; (void) n; }
    /// Propose up to `max_k` tokens that follow the context. `tail` holds the context's last `n_tail` tokens (at most
    /// 64); its last `n_pending` are drafts not yet verified (never passed to append()). Writes `out`, returns how
    /// many (0 = nothing to propose) and sets `*match` to the number of trailing context tokens the proposal is based
    /// on (its confidence: the engine requires --lookup-chain-min and prefers the longest).
    virtual int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) = 0;
};

/// The request's own text: the suffix drafter (prompt lookup) behind the DraftSource interface.
class PromptLookupSource final : public DraftSource {
public:
    explicit PromptLookupSource(SuffixDrafter& d) : d_(d) {}
    const char* name() const override { return "prompt-lookup"; }
    DraftCaps caps() const noexcept override {
        DraftCaps c;
        c.max_k = 0;
        c.supports_chain = true;
        c.supports_confidence = true;
        c.supports_tree = false;
        c.supports_slots = false;
        return c;
    }
    void reset() override { d_.reset(); }
    void append(const int32_t* tokens, size_t n) override { d_.append(tokens, n); }
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        n_pending = n_pending < n_tail ? n_pending : n_tail;
        const int k = d_.propose_after(tail + (n_tail - n_pending), n_pending, max_k, out);
        *match = k > 0 ? d_.last_match() : 0;
        return k;
    }

private:
    SuffixDrafter& d_;
};

/// Sources besides the request's own text, asked after it (empty unless something registered one at startup).
std::vector<std::unique_ptr<DraftSource>>& extra_draft_sources();

/// Ask `own` and then every extra source; the proposal with the longest match of at least `min_match` wins
/// (ties keep the earlier source). Returns its length (0 = none); `*match` and `*source` (index: 0 = own) describe it.
int propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k, int min_match,
                         int32_t* out, int* match, int* source);

/// Same selection rules as above, returning a DraftResult and optionally updating `telemetry` (nullptr = no overhead).
DraftResult propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k,
                                 int min_match, int32_t* out, SpecTelemetry* telemetry);

}  // namespace strata::spec
