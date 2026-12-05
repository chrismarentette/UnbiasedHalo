#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

inline bool parse_rb_id_list(const std::string& text, int vocab, std::vector<int32_t>& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) {
        error = "empty token list or invalid vocabulary";
        return false;
    }
    const char* p = text.c_str();
    for (;;) {
        if (*p < '0' || *p > '9') {
            error = "invalid reasoning_budget token ID";
            return false;
        }
        char* end = nullptr;
        const unsigned long id = std::strtoul(p, &end, 10);
        if (end == p || id >= (unsigned long) vocab || (*end && *end != ',')) {
            error = "reasoning_budget token ID outside vocabulary";
            return false;
        }
        out.push_back((int32_t) id);
        if (!*end) break;
        p = end + 1;
    }
    return true;
}

inline bool parse_rb_id_seqs(const std::string& text, int vocab, std::vector<std::vector<int32_t>>& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) {
        error = "empty reasoning_budget end sequences";
        return false;
    }
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t semi = text.find(';', pos);
        const std::string part = semi == std::string::npos ? text.substr(pos) : text.substr(pos, semi - pos);
        std::vector<int32_t> seq;
        if (!parse_rb_id_list(part, vocab, seq, error)) return false;
        out.push_back(std::move(seq));
        if (semi == std::string::npos) break;
        pos = semi + 1;
    }
    return true;
}

struct ReasoningBudgetTracker {
    enum State : int { Idle = 0, Counting = 1, Forcing = 2, Done = 3 };

    int32_t budget = -1;
    int32_t remaining = 0;
    State state = Idle;
    std::vector<int32_t> start_seq;
    std::vector<std::vector<int32_t>> end_seqs;
    std::vector<int32_t> forced;
    size_t force_pos = 0;

    std::vector<int32_t> hist_start;
    std::vector<int32_t> hist_end;
    size_t max_end_len = 0;

    void init(int32_t budget_tokens, int init_state, std::vector<int32_t> start,
              std::vector<std::vector<int32_t>> ends, std::vector<int32_t> forced_seq) {
        budget = budget_tokens;
        remaining = budget_tokens;
        state = (init_state >= Idle && init_state <= Done) ? (State) init_state : Idle;
        start_seq = std::move(start);
        end_seqs = std::move(ends);
        forced = std::move(forced_seq);
        force_pos = 0;
        hist_start.clear();
        hist_end.clear();
        max_end_len = 0;
        for (const auto& s : end_seqs) {
            if (s.size() > max_end_len) max_end_len = s.size();
        }
        if (budget >= 0 && state == Counting && remaining <= 0) {
            state = Forcing;
        }
    }

    bool active() const { return budget >= 0; }
    bool forcing() const { return budget >= 0 && state == Forcing && force_pos < forced.size(); }

    static bool ends_with(const std::vector<int32_t>& hist, const std::vector<int32_t>& seq) {
        if (seq.empty() || hist.size() < seq.size()) return false;
        const size_t off = hist.size() - seq.size();
        for (size_t i = 0; i < seq.size(); ++i) {
            if (hist[off + i] != seq[i]) return false;
        }
        return true;
    }

    static void push_capped(std::vector<int32_t>& hist, int32_t tok, size_t cap) {
        if (cap == 0) return;
        hist.push_back(tok);
        if (hist.size() > cap) {
            hist.erase(hist.begin(), hist.begin() + (ptrdiff_t) (hist.size() - cap));
        }
    }

    // Returns true iff `tok` exhausted the remaining reasoning budget and triggered Forcing.
    bool observe(int32_t tok) {
        if (budget < 0) return false;
        switch (state) {
            case Idle:
            case Done:
                push_capped(hist_start, tok, start_seq.size());
                if (ends_with(hist_start, start_seq)) {
                    state = Counting;
                    remaining = budget;
                    hist_start.clear();
                    hist_end.clear();
                    if (remaining <= 0) {
                        state = Forcing;
                        force_pos = 0;
                        return !forced.empty();
                    }
                }
                return false;
            case Counting:
                push_capped(hist_end, tok, max_end_len);
                for (const auto& es : end_seqs) {
                    if (ends_with(hist_end, es)) {
                        state = Done;
                        hist_end.clear();
                        return false;
                    }
                }
                --remaining;
                if (remaining <= 0) {
                    state = Forcing;
                    force_pos = 0;
                    hist_end.clear();
                    return !forced.empty();
                }
                return false;
            case Forcing:
                return false;
        }
        return false;
    }

    int32_t next_forced() {
        const int32_t tok = forced[force_pos++];
        if (force_pos >= forced.size()) {
            state = Done;
        }
        return tok;
    }
};

} // namespace strata::core
