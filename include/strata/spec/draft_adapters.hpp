// include/strata/spec/draft_adapters.hpp - thin host-only DraftSource adapters for MTP, DSpark, and DFly2.
//
// These adapters expose a unified DraftSource interface without touching GPU code or src/hy4flash/.
// When constructed without a callback they act as safe no-op stubs (returning 0 tokens).
#pragma once

#include "strata/spec/draft_source.hpp"

#include <cstdint>
#include <functional>

namespace strata::spec {

/// Callback signature used by host-only draft adapters.
/// Returns the number of tokens written to `out` (0 = nothing proposed) and sets `*match`.
using DraftAdapterFn = std::function<int(const int32_t* tail, int n_tail, int n_pending, int max_k,
                                         int32_t* out, int* match)>;

/// Thin DraftSource wrapper for MTP draft heads.
class MtpAdapter final : public DraftSource {
public:
    explicit MtpAdapter(DraftAdapterFn fn = {}, int max_k = 0)
        : fn_(std::move(fn)), max_k_(max_k) {}

    const char* name() const override { return "mtp"; }
    DraftCaps caps() const noexcept override {
        DraftCaps c;
        c.max_k = max_k_;
        c.supports_chain = false;
        c.supports_confidence = true;
        c.supports_tree = false;
        c.supports_slots = true;
        return c;
    }
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        if (!fn_ || max_k <= 0) {
            if (match) *match = 0;
            return 0;
        }
        return fn_(tail, n_tail, n_pending, max_k, out, match);
    }

private:
    DraftAdapterFn fn_;
    int max_k_ = 0;
};

/// Thin DraftSource wrapper for DSpark draft heads.
class DSparkAdapter final : public DraftSource {
public:
    explicit DSparkAdapter(DraftAdapterFn fn = {}, int max_k = 0)
        : fn_(std::move(fn)), max_k_(max_k) {}

    const char* name() const override { return "dspark"; }
    DraftCaps caps() const noexcept override {
        DraftCaps c;
        c.max_k = max_k_;
        c.supports_chain = true;
        c.supports_confidence = true;
        c.supports_tree = false;
        c.supports_slots = true;
        return c;
    }
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        if (!fn_ || max_k <= 0) {
            if (match) *match = 0;
            return 0;
        }
        return fn_(tail, n_tail, n_pending, max_k, out, match);
    }

private:
    DraftAdapterFn fn_;
    int max_k_ = 0;
};

/// Thin DraftSource wrapper for DFly2 draft heads.
class DFly2Adapter final : public DraftSource {
public:
    explicit DFly2Adapter(DraftAdapterFn fn = {}, int max_k = 0)
        : fn_(std::move(fn)), max_k_(max_k) {}

    const char* name() const override { return "dfly2"; }
    DraftCaps caps() const noexcept override {
        DraftCaps c;
        c.max_k = max_k_;
        c.supports_chain = true;
        c.supports_confidence = true;
        c.supports_tree = true;
        c.supports_slots = true;
        return c;
    }
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        if (!fn_ || max_k <= 0) {
            if (match) *match = 0;
            return 0;
        }
        return fn_(tail, n_tail, n_pending, max_k, out, match);
    }

private:
    DraftAdapterFn fn_;
    int max_k_ = 0;
};

}  // namespace strata::spec
