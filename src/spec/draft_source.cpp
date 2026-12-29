// src/spec/draft_source.cpp - see include/strata/spec/draft_source.hpp.
#include "strata/spec/draft_source.hpp"

#include <array>
#include <vector>

namespace strata::spec {

std::vector<std::unique_ptr<DraftSource>>& extra_draft_sources() {
    static std::vector<std::unique_ptr<DraftSource>> sources;
    return sources;
}

int propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k, int min_match,
                         int32_t* out, int* match, int* source) {
    DraftResult res = propose_from_sources(own, tail, n_tail, n_pending, max_k, min_match, out, nullptr);
    if (match) *match = res.match;
    if (source) *source = res.source_index;
    return res.count;
}

DraftResult propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k,
                                 int min_match, int32_t* out, SpecTelemetry* telemetry) {
    DraftResult res;
    if (max_k <= 0 || out == nullptr) {
        if (telemetry) telemetry->record_proposal(0);
        return res;
    }
    constexpr int kStackMax = 32;
    std::array<int32_t, kStackMax> stack_buf{};
    std::vector<int32_t> heap_buf;
    int32_t* buf = stack_buf.data();
    if (max_k > kStackMax) {
        heap_buf.resize((size_t) max_k);
        buf = heap_buf.data();
    }
    auto ask = [&](DraftSource& s, int index) {
        int m = 0;
        const int k = s.propose(tail, n_tail, n_pending, max_k, buf, &m);
        if (k <= 0 || m < min_match) return;
        if (res.source_index >= 0 && m <= res.match) return;
        const int n = k < max_k ? k : max_k;
        for (int i = 0; i < n; ++i) out[i] = buf[i];
        res.tokens = out;
        res.count = n;
        res.match = m;
        res.source_index = index;
        res.source_name = s.name();
    };
    ask(own, 0);
    int index = 1;
    for (auto& s : extra_draft_sources())
        if (s) ask(*s, index++);
    if (telemetry) telemetry->record_proposal(res.count);
    return res;
}

}  // namespace strata::spec
