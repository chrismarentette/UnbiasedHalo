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

struct MultiSlotEntry {
    int            id        = 0;
    MultiSlotState state     = MultiSlotState::FREE;
    int32_t        task_id   = -1;
    int32_t        max_new   = 0;
    int32_t        produced  = 0;
    bool           stop_sent = false;

    bool active() const { return state != MultiSlotState::FREE; }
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
    MultiSlotEventKind kind      = MultiSlotEventKind::NONE;
    int                slot      = -1;
    int32_t            token     = -1;
    long long          produced  = 0;
    double             decode_ms = 0.0;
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

    bool try_admit(int slot, int32_t task_id, int32_t max_new) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size()) || max_new < 1) {
            return false;
        }
        auto & s = slots_[static_cast<size_t>(slot)];
        if (s.state != MultiSlotState::FREE) {
            return false;
        }
        s.state     = MultiSlotState::ADMITTING;
        s.task_id   = task_id;
        s.max_new   = max_new;
        s.produced  = 0;
        s.stop_sent = false;
        return true;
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
            ++s.produced;
        }
    }

    void release(int slot) {
        if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
            return;
        }
        auto & s = slots_[static_cast<size_t>(slot)];
        s.state     = MultiSlotState::FREE;
        s.task_id   = -1;
        s.max_new   = 0;
        s.produced  = 0;
        s.stop_sent = false;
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
    //   BDONE <slot> <produced> <finish> <decode_ms>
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
            const int got = std::sscanf(line.c_str() + 6, "%d %lld %31s %lf", &s, &prod, fin, &ms);
            if (got >= 3 && s >= 0) {
                ev.kind      = MultiSlotEventKind::DONE;
                ev.slot      = s;
                ev.produced  = prod;
                ev.finish    = fin;
                ev.decode_ms = (got >= 4) ? ms : 0.0;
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
                break;
            case MultiSlotEventKind::ADM_REFUSED:
                if (s.state == MultiSlotState::ADMITTING || s.state == MultiSlotState::STOPPING) {
                    release(ev.slot);
                }
                break;
            case MultiSlotEventKind::TOKEN:
                if (s.active()) {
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
    std::vector<MultiSlotEntry> slots_;
};

} // namespace strata_frontend
