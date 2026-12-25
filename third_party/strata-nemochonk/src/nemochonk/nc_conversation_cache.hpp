// third_party/strata-nemochonk/src/nemochonk/nc_conversation_cache.hpp
// Cleanroom port of QFN conversation RAM cache, NVMe spill-on-eviction tier,
// message-boundary checkpoint pinning, and vision safety guards for strata-nemochonk.
//
// Pure C++20 host code (no CUDA/HIP dependency): compiles standalone, in nc_unit_test,
// and in both CUDA and HIP engine builds.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#  include <process.h>
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

static_assert(std::endian::native == std::endian::little, "NCSESS01 spill format requires little-endian");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "NCSESS01 spill format requires IEEE-754 floating point");

namespace strata::nemochonk {

// ---- 64-bit xxHash64-style streaming hasher (matches QFN SessionHasher rounds) ----
class NcSessionHasher {
public:
    explicit NcSessionHasher(uint64_t seed = 0) {
        lane_[0] = seed + kP1 + kP2;
        lane_[1] = seed + kP2;
        lane_[2] = seed;
        lane_[3] = seed - kP1;
    }

    void update(const void* data, size_t n) {
        if (!data || n == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (npending_ + n < 32) {
            std::memcpy(pending_ + npending_, p, n);
            npending_ += n;
            return;
        }
        if (npending_ > 0) {
            const size_t fill = 32 - npending_;
            std::memcpy(pending_ + npending_, p, fill);
            block(pending_);
            p += fill;
            n -= fill;
            npending_ = 0;
        }
        while (n >= 32) {
            block(p);
            p += 32;
            n -= 32;
        }
        if (n > 0) {
            std::memcpy(pending_, p, n);
            npending_ = n;
        }
    }

    uint64_t digest() const {
        uint64_t h = 0;
        if (total_ >= 32) {
            h = rotl(lane_[0], 1) + rotl(lane_[1], 7) + rotl(lane_[2], 12) + rotl(lane_[3], 18);
            for (int i = 0; i < 4; ++i) {
                h ^= round1(0, lane_[i]);
                h = h * kP1 + kP4;
            }
        } else {
            h = lane_[2] + kP5;
        }
        h += total_;
        size_t i = 0;
        while (i + 8 <= npending_) {
            h ^= round1(0, load64(pending_ + i));
            h = rotl(h, 27) * kP1 + kP4;
            i += 8;
        }
        while (i + 4 <= npending_) {
            uint32_t v = 0;
            std::memcpy(&v, pending_ + i, 4);
            h ^= (uint64_t)v * kP1;
            h = rotl(h, 23) * kP2 + kP3;
            i += 4;
        }
        while (i < npending_) {
            h ^= (uint64_t)pending_[i] * kP5;
            h = rotl(h, 11) * kP1;
            ++i;
        }
        h ^= h >> 33;
        h *= kP2;
        h ^= h >> 29;
        h *= kP3;
        h ^= h >> 32;
        return h;
    }

private:
    static constexpr uint64_t kP1 = 0x9E3779B185EBCA87ull;
    static constexpr uint64_t kP2 = 0xC2B2AE3D27D4EB4Full;
    static constexpr uint64_t kP3 = 0x165667B19E3779F9ull;
    static constexpr uint64_t kP4 = 0x85EBCA77C2B2AE63ull;
    static constexpr uint64_t kP5 = 0x27D4EB2F165667C5ull;

    static uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    static uint64_t round1(uint64_t acc, uint64_t w) { return rotl(acc + w * kP2, 31) * kP1; }
    static uint64_t load64(const uint8_t* p) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        return v;
    }

    void block(const uint8_t* p) {
        for (int i = 0; i < 4; ++i) lane_[i] = round1(lane_[i], load64(p + i * 8));
    }

    uint64_t lane_[4]{};
    uint8_t pending_[32]{};
    size_t npending_ = 0;
    uint64_t total_ = 0;
};

inline uint64_t nc_hash_bytes(const void* data, size_t n, uint64_t seed = 0) {
    NcSessionHasher h(seed);
    h.update(data, n);
    return h.digest();
}

struct NcSessionIdentity {
    uint64_t model = 0;
    uint64_t config = 0;
    bool operator==(const NcSessionIdentity&) const = default;
};

// ---- Host physical RAM / cgroup admission probe (fail closed on unparsable files) ----
inline std::optional<uint64_t> nc_parse_mem_available(std::istream& meminfo) {
    std::string key;
    while (meminfo >> key) {
        if (key == "MemAvailable:") {
            uint64_t kib = 0;
            std::string unit;
            if (!(meminfo >> kib >> unit) || unit != "kB") return std::nullopt;
            if (kib > UINT64_MAX / 1024ull) return UINT64_MAX;
            return kib * 1024ull;
        }
        meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return std::nullopt;
}

inline std::optional<uint64_t> nc_available_host_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return std::nullopt;
    return (uint64_t)ms.ullAvailPhys;
#else
    std::ifstream mi("/proc/meminfo");
    if (!mi) return std::nullopt;
    auto avail = nc_parse_mem_available(mi);
    if (!avail) return std::nullopt;
    uint64_t best = *avail;
    // Also honor cgroup v2 memory.max / memory.high if readable
    std::ifstream cgf("/proc/self/cgroup");
    if (cgf) {
        std::string line;
        while (std::getline(cgf, line)) {
            if (line.rfind("0::", 0) != 0) continue;
            std::string rel = line.substr(3);
            while (!rel.empty()) {
                const std::string dir = "/sys/fs/cgroup" + rel;
                uint64_t cur = 0;
                bool have_cur = false;
                {
                    std::ifstream fcur(dir + "/memory.current");
                    if (fcur && (fcur >> cur)) have_cur = true;
                }
                if (have_cur) {
                    // Reclaimable file cache inflates memory.current, but parked conversation
                    // heap is anon (reclaimed last). Charge only the non-file portion against
                    // the cgroup limit; fall back to raw current when memory.stat is unparsable.
                    {
                        std::ifstream fst(dir + "/memory.stat");
                        uint64_t file_bytes = 0;
                        bool have_file = false;
                        std::string skey;
                        while (fst >> skey) {
                            if (skey == "file") {
                                if (fst >> file_bytes) have_file = true;
                                break;
                            }
                            fst.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                        }
                        if (have_file && cur > file_bytes) cur -= file_bytes;
                        else if (have_file) cur = 0;
                    }
                    for (const char* lim_name : {"/memory.max", "/memory.high"}) {
                        std::ifstream flim(dir + lim_name);
                        if (!flim) continue;
                        std::string s;
                        if (!(flim >> s)) continue;
                        if (s == "max") continue;
                        char* end = nullptr;
                        errno = 0;
                        unsigned long long lim = std::strtoull(s.c_str(), &end, 10);
                        if (errno != 0 || !end || *end != '\0') return std::nullopt; // fail closed
                        const uint64_t room = (lim > cur) ? (uint64_t)(lim - cur) : 0ull;
                        best = std::min(best, room);
                    }
                }
                if (rel == "/") break;
                const size_t sl = rel.find_last_of('/');
                rel = (sl == std::string::npos || sl == 0) ? (rel == "/" ? "" : "/") : rel.substr(0, sl);
            }
            break;
        }
    }
    return best;
#endif
}

inline bool nc_memory_admit(std::optional<uint64_t> available, uint64_t incoming, uint64_t floor_bytes) {
    return available && *available >= floor_bytes && incoming <= *available - floor_bytes;
}

// ---- Conversation identity keys & state snapshots ----
struct NcImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const NcImageKey&) const = default;
};

struct NcGdpSnap {
    std::vector<uint8_t> q_conv;
    std::vector<uint8_t> k_conv;
    std::vector<uint8_t> v_conv;
    std::vector<uint8_t> ssm;

    size_t bytes() const {
        return q_conv.size() + k_conv.size() + v_conv.size() + ssm.size();
    }
    size_t cap_bytes() const {
        return q_conv.capacity() + k_conv.capacity() + v_conv.capacity() + ssm.capacity();
    }
    bool operator==(const NcGdpSnap&) const = default;
};

struct NcDsaKvSnap {
    int32_t pos = 0;
    uint64_t kv_row_bytes = 0;
    uint64_t idx_row_bytes = 0;
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    std::vector<uint8_t> idx_k;

    size_t bytes() const { return k.size() + v.size() + idx_k.size(); }
    size_t cap_bytes() const { return k.capacity() + v.capacity() + idx_k.capacity(); }
    bool operator==(const NcDsaKvSnap&) const = default;
};

struct NcConversationCheckpoint {
    int32_t pos = 0;
    int32_t mtp_pos = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> mtp_tokens;
    std::vector<NcImageKey> images;
    bool has_images = false;
    bool pinned = false;       // checkpoint-ring retention (message-boundary checkpoints survive transient churn)
    bool cache_pinned = false; // runtime-only RAM-cache pin (QFN pin=N): resists RAM eviction & borrow splits
    uint64_t used = 0;
    std::vector<NcGdpSnap> gdp;
    std::vector<uint16_t> saved_last_h;

    size_t bytes() const {
        size_t n = tokens.capacity() * sizeof(int32_t) +
                   mtp_tokens.capacity() * sizeof(int32_t) +
                   images.capacity() * sizeof(NcImageKey) +
                   saved_last_h.capacity() * sizeof(uint16_t) +
                   gdp.capacity() * sizeof(NcGdpSnap);
        for (const auto& g : gdp) n += g.cap_bytes();
        return n;
    }
};

struct NcSavedConversation {
    std::array<int64_t, 16> geometry{};
    NcConversationCheckpoint live;
    std::vector<NcConversationCheckpoint> checkpoints;
    std::vector<NcDsaKvSnap> dsa_kv;  // all 8 DSA layers (k, v, idx_k)
    NcDsaKvSnap mtp_kv;               // 1 MTP layer KV (pos == 0 if unused/unloaded)

    // True iff any checkpoint carries an explicit runtime RAM-cache pin (QFN pin=N).
    // Ordinary message-boundary checkpoints (`c.pinned`) only govern checkpoint-ring retention
    // and MUST remain evictable from RAM cache (and spillable to NVMe).
    bool pinned() const {
        for (const auto& c : checkpoints) {
            if (c.cache_pinned) return true;
        }
        return false;
    }

    size_t bytes() const {
        size_t n = live.bytes() +
                   checkpoints.capacity() * sizeof(NcConversationCheckpoint) +
                   dsa_kv.capacity() * sizeof(NcDsaKvSnap) +
                   mtp_kv.cap_bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& d : dsa_kv) n += d.cap_bytes();
        return n;
    }
};

// Telemetry exposed on /slots and /metrics for lsmtop
struct NcConversationCacheTelemetry {
    bool enabled = false;
    size_t slots_used = 0;
    size_t slots_max = 0;
    uint64_t ram_bytes = 0;
    uint64_t ram_budget_bytes = 0;
    uint64_t ram_hits = 0;
    uint64_t ram_misses = 0;
    uint64_t ram_parks = 0;
    uint64_t ram_evictions = 0;
    uint64_t ram_borrows = 0;
    uint64_t ram_superseded = 0;
    uint64_t ram_skipped_min_tokens = 0;
    uint64_t ram_skipped_min_free = 0;

    bool spill_enabled = false;
    size_t spill_slots_used = 0;
    size_t spill_slots_max = 0;
    uint64_t spill_bytes = 0;
    uint64_t spill_budget_bytes = 0;
    uint64_t spill_hits = 0;
    uint64_t spill_writes = 0;
    uint64_t spill_write_failures = 0;
    uint64_t spill_corrupt_drops = 0;
    uint64_t spill_evictions = 0;
};

// Prefix matching helper with strict token, image-key, and vision-safety guards.
template <typename Token>
inline int64_t nc_conversation_prefix_match(const std::vector<int32_t>& ids,
                                            const std::vector<NcImageKey>& c_imgs,
                                            bool c_has_images,
                                            const std::vector<Token>& prompt,
                                            const std::vector<NcImageKey>& p_imgs,
                                            bool p_has_images) {
    // Vision safety guard: never match a text-only query against an image-bearing entry or vice versa.
    if (c_has_images != p_has_images) return 0;
    const size_t n = ids.size();
    // Always leave at least 1 token in the prompt to forward for logits.
    if (n == 0 || n >= prompt.size()) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || (int64_t)ids[i] != (int64_t)prompt[i]) return 0;
    }
    if (c_has_images) {
        size_t j = 0;
        for (const auto& img : p_imgs) {
            if (img.start >= (int64_t)n) continue;
            if (j == c_imgs.size() || !(c_imgs[j++] == img)) return 0;
        }
        if (j != c_imgs.size()) return 0;
    }
    return (int64_t)n;
}

// ---- Message-boundary checkpoint pinning helpers ----
struct NcPinnedBoundaries {
    int system_boundary = 0;  // end of initial system/tools block before first user turn (0 if none)
    int turn_boundary = 0;    // deepest [/INST] or EOS strictly before prompt_len - 1 (0 if none)
};

// Identify reusable system/tool prompt boundary and deepest turn boundary.
// With images present, returns zeros so text-only boundary pinning never corrupts vision state.
inline NcPinnedBoundaries nc_find_pinned_boundaries(const int* ids,
                                                    int prompt_len,
                                                    int reused,
                                                    int id_eos,
                                                    int id_inst,
                                                    int id_inst_end,
                                                    bool has_images) {
    NcPinnedBoundaries out;
    if (has_images || !ids || prompt_len < 3) return out;
    // Tekken v15 layout: [BOS] ([SYS]..[/SYS])? ([AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS])?
    // ([MODEL_SETTINGS]..[/MODEL_SETTINGS])? [INST] user [/INST] ...
    // The shared system/tool/settings prefix ends right BEFORE the first [INST] (when first_inst > 1).
    int first_inst = -1;
    for (int i = 0; i < prompt_len - 1; ++i) {
        if (ids[i] == id_inst) { first_inst = i; break; }
    }
    if (first_inst > 1 && first_inst > reused && first_inst < prompt_len - 1) {
        out.system_boundary = first_inst;
    }
    // Deepest turn boundary: EOS or [/INST] strictly between reused and prompt_len - 1.
    for (int i = prompt_len - 2; i > reused; --i) {
        if (ids[i] == id_inst_end || ids[i] == id_eos) {
            out.turn_boundary = i + 1;
            break;
        }
    }
    if (out.system_boundary == out.turn_boundary) out.system_boundary = 0;
    return out;
}

// Checkpoint ring retention helper: evict oldest UNPINNED checkpoint first; only drop a pinned
// checkpoint if every checkpoint in the ring is pinned.
template <typename CheckpointVec>
inline void nc_evict_checkpoint_ring_one(CheckpointVec& cps) {
    if (cps.empty()) return;
    size_t victim = SIZE_MAX;
    uint64_t oldest_used = UINT64_MAX;
    for (size_t i = 0; i < cps.size(); ++i) {
        if (!cps[i].pinned && cps[i].used <= oldest_used) {
            oldest_used = cps[i].used;
            victim = i;
        }
    }
    if (victim == SIZE_MAX) {
        // All pinned: evict the least-recently-used pinned entry.
        for (size_t i = 0; i < cps.size(); ++i) {
            if (cps[i].used <= oldest_used) {
                oldest_used = cps[i].used;
                victim = i;
            }
        }
    }
    if (victim != SIZE_MAX && victim < cps.size()) {
        cps.erase(cps.begin() + (std::ptrdiff_t)victim);
    }
}

// ---- Non-destructive RAM Conversation Cache ----
class NcConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;
    };

    NcConversationCache(size_t budget_bytes = 0, size_t max_slots = 0,
                        int64_t min_tokens = 0, uint64_t min_free_bytes = 0)
        : budget_(budget_bytes), slots_(max_slots), min_tokens_(min_tokens), min_free_(min_free_bytes) {}

    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return bytes_; }
    size_t budget() const { return budget_; }
    size_t size() const { return entries_.size(); }
    size_t slots() const { return slots_; }
    uint64_t min_free_bytes() const { return min_free_; }
    size_t evictions() const { return evictions_; }
    size_t superseded() const { return superseded_; }
    size_t borrowed() const { return borrowed_; }

    size_t index_of(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (serials_[i] == serial) return i;
        }
        return SIZE_MAX;
    }

    const NcSavedConversation* find(uint64_t serial) const {
        const size_t idx = index_of(serial);
        return idx == SIZE_MAX ? nullptr : &entries_[idx];
    }

    void guard(uint64_t serial) { guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
    bool has_guard() const { return guarded_ != 0 && index_of(guarded_) != SIZE_MAX; }
    void count_borrow() { ++borrowed_; }

    template <typename Token>
    Match best(const std::vector<Token>& prompt,
               const std::vector<NcImageKey>& images = {},
               bool has_images = false) const {
        Match best_m;
        // Ties prefer the most recently parked conversation.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            auto consider = [&](const NcConversationCheckpoint& c, bool is_live) {
                const int64_t n = nc_conversation_prefix_match(
                    c.tokens, c.images, c.has_images, prompt, images, has_images);
                if (n > best_m.tokens) best_m = {i, n, is_live, serials_[i]};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best_m;
    }

    // Borrow rule: a match on a non-live checkpoint strictly shorter than the entry's deepest
    // checkpoint is another conversation sharing a system/tool/history prefix -> keep the donor parked.
    // A match on live state or deepest checkpoint is the same conversation continuing -> take().
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index].checkpoints) {
            if (c.cache_pinned && (int64_t)c.tokens.size() <= m.tokens) return false;
            deepest = std::max(deepest, c.tokens.size());
        }
        return (size_t)m.tokens < deepest;
    }

    NcSavedConversation take(size_t index) {
        NcSavedConversation out = std::move(entries_.at(index));
        bytes_ -= out.bytes();
        erase(index);
        return out;
    }

    size_t evictable_bytes() const {
        size_t n = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (!stays(i)) n += entries_[i].bytes();
        }
        return n;
    }

    bool can_make_room(size_t incoming, size_t held = 0) const {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        size_t kept = 0, kept_bytes = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (stays(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
        }
        return kept < slots_ && kept_bytes <= budget_ - held - incoming;
    }

    std::optional<NcSavedConversation> pop_oldest_evictable() {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (stays(i)) continue;
            NcSavedConversation out = std::move(entries_[i]);
            bytes_ -= out.bytes();
            erase(i);
            ++evictions_;
            return out;
        }
        return std::nullopt;
    }

    template <typename OnEvict>
    bool make_room(size_t incoming, size_t held, OnEvict&& on_evict) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        if (!can_make_room(incoming, held)) {
            if (has_guard()) guard_blocked_ = true;
            return false;
        }
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ > budget_ - held - incoming)) {
            auto victim = pop_oldest_evictable();
            if (!victim) return false;
            on_evict(*victim);
        }
        return true;
    }

    bool make_room(size_t incoming, size_t held = 0) {
        return make_room(incoming, held, [](NcSavedConversation&) {});
    }

    size_t drop_superseded(const std::vector<int32_t>& live_ids,
                           const std::vector<NcImageKey>& live_imgs,
                           bool live_has_images,
                           const std::vector<NcConversationCheckpoint>& checkpoints) {
        auto held = [&](const NcConversationCheckpoint& c) {
            if (c.has_images == live_has_images && c.tokens == live_ids && c.images == live_imgs) return true;
            for (const auto& k : checkpoints) {
                if (k.has_images == c.has_images && k.tokens == c.tokens && k.images == c.images) return true;
            }
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const NcConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints) {
                if (!deepest || c.tokens.size() > deepest->tokens.size()) deepest = &c;
            }
            if (deepest && !deepest->tokens.empty() && held(*deepest) &&
                !(guarded_ != 0 && serials_[i] == guarded_)) {
                bytes_ -= e.bytes();
                erase(i);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }

    template <typename OnEvict>
    bool put(NcSavedConversation&& image, size_t held, OnEvict&& on_evict) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;
        drop_superseded(image.live.tokens, image.live.images, image.live.has_images, image.checkpoints);
        if (!make_room(n, held, std::forward<OnEvict>(on_evict))) return false;
        entries_.push_back(std::move(image));
        serials_.push_back(next_serial_++);
        bytes_ += n;
        return true;
    }

    bool put(NcSavedConversation&& image, size_t held = 0) {
        return put(std::move(image), held, [](NcSavedConversation&) {});
    }

    size_t clear() {
        const size_t n = entries_.size();
        entries_.clear();
        serials_.clear();
        bytes_ = 0;
        guarded_ = 0;
        guard_blocked_ = false;
        return n;
    }

private:
    // entries_[i] never leaves on its own: it holds a runtime RAM-cache pin (cache_pinned) or is the guarded borrow donor.
    bool stays(size_t i) const {
        return entries_[i].pinned() || (guarded_ != 0 && serials_[i] == guarded_);
    }
    void erase(size_t index) {
        entries_.erase(entries_.begin() + (std::ptrdiff_t)index);
        serials_.erase(serials_.begin() + (std::ptrdiff_t)index);
    }

    size_t budget_ = 0;
    size_t slots_ = 0;
    int64_t min_tokens_ = 0;
    uint64_t min_free_ = 0;
    size_t bytes_ = 0;
    size_t evictions_ = 0;
    size_t superseded_ = 0;
    size_t borrowed_ = 0;
    std::deque<NcSavedConversation> entries_;
    std::deque<uint64_t> serials_;
    uint64_t next_serial_ = 1;
    uint64_t guarded_ = 0;
    bool guard_blocked_ = false;
};

// ---- NCSESS01 binary spill file format (checksummed, identity-bound, atomic publish, fail-closed) ----
struct NcSpillReadLimits {
    uint64_t max_file_bytes = UINT64_MAX;
    uint64_t max_tokens = 1u << 22;
    uint64_t max_images = 4096;
    uint64_t max_checkpoints = 64;
    uint64_t max_dsa_layers = 64;
    uint64_t max_gdp_layers = 128;
    uint64_t max_kv_vec_bytes = 16ull << 30;
    uint64_t max_state_vec_bytes = 1ull << 30;
    std::optional<std::array<int64_t, 16>> geometry;
};

struct NcSpillWriteOptions {
    uint64_t min_free_bytes = 0;
    bool durable = false;
};

namespace spill_detail {

inline constexpr char kMagic[8] = {'N', 'C', 'S', 'E', 'S', 'S', '\x01', '\0'};
inline constexpr char kEnd[8]   = {'N', 'C', 'S', 'E', 'N', 'D', '\x01', '\0'};
inline constexpr uint32_t kFormatVersion = 1;
inline constexpr size_t kHeaderSize = 64;
inline constexpr size_t kTrailerSize = 16;

inline void put_u64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
inline void put_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
inline uint64_t get_u64(const uint8_t* p) { uint64_t v = 0; std::memcpy(&v, p, 8); return v; }
inline uint32_t get_u32(const uint8_t* p) { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }

inline uint64_t random64() {
    std::random_device rd;
    uint64_t r = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    r ^= (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() * 0x9E3779B185EBCA87ull;
#ifdef _WIN32
    r ^= (uint64_t)_getpid() * 0xC2B2AE3D27D4EB4Full;
#else
    r ^= (uint64_t)::getpid() * 0xC2B2AE3D27D4EB4Full;
#endif
    return r;
}

inline std::string temp_name(const std::string& leaf) {
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)random64());
    const size_t keep = std::min<size_t>(leaf.size(), 48);
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

inline uint64_t disk_free_bytes(const std::string& dir) {
    std::error_code ec;
    const auto sp = std::filesystem::space(dir.empty() ? "." : dir, ec);
    return ec ? 0ull : (uint64_t)sp.available;
}

inline void split_path(const std::string& path, std::string& dir, std::string& leaf) {
    const size_t cut = path.find_last_of("/\\");
    if (cut == std::string::npos) {
        dir = ".";
        leaf = path;
    } else {
        dir = (cut == 0) ? "/" : path.substr(0, cut);
        leaf = path.substr(cut + 1);
    }
}

struct HashWriter {
    int fd = -1;
    NcSessionHasher hasher;
    uint64_t written = 0;
    std::string err;

    bool write_all(const void* data, size_t n, bool hash_it = true) {
        if (n == 0) return true;
        if (hash_it) hasher.update(data, n);
        const auto* p = static_cast<const uint8_t*>(data);
        size_t rem = n;
        while (rem > 0) {
#ifdef _WIN32
            const unsigned chunk = (unsigned)std::min<size_t>(rem, 1u << 24);
            const int w = ::_write(fd, p, chunk);
#else
            const size_t chunk = std::min<size_t>(rem, 16u << 20);
            const ssize_t w = ::write(fd, p, chunk);
#endif
            if (w <= 0) {
#ifndef _WIN32
                if (w < 0 && errno == EINTR) continue;
#endif
                err = std::string("write failed: ") + std::strerror(errno);
                return false;
            }
            p += (size_t)w;
            rem -= (size_t)w;
            written += (uint64_t)w;
        }
        return true;
    }

    template <typename T>
    bool write_pod(const T& v) { return write_all(&v, sizeof(T), true); }

    bool write_bytes(const void* p, uint64_t n) {
        return write_pod(n) && write_all(p, (size_t)n, true);
    }

    template <typename T>
    bool write_vec(const std::vector<T>& v) {
        const uint64_t n = (uint64_t)v.size();
        return write_pod(n) && (n == 0 || write_all(v.data(), (size_t)(n * sizeof(T)), true));
    }

    bool write_gdp(const NcGdpSnap& g) {
        return write_vec(g.q_conv) && write_vec(g.k_conv) && write_vec(g.v_conv) && write_vec(g.ssm);
    }

    bool write_ckpt(const NcConversationCheckpoint& c) {
        const uint8_t flags = (c.has_images ? 1u : 0u) | (c.pinned ? 2u : 0u);
        if (!write_pod(c.pos) || !write_pod(c.mtp_pos) || !write_pod(flags) || !write_pod(c.used)) return false;
        if (!write_vec(c.tokens) || !write_vec(c.mtp_tokens) || !write_vec(c.images)) return false;
        const uint64_t ng = (uint64_t)c.gdp.size();
        if (!write_pod(ng)) return false;
        for (const auto& g : c.gdp) {
            if (!write_gdp(g)) return false;
        }
        return write_vec(c.saved_last_h);
    }

    bool write_dsa(const NcDsaKvSnap& d) {
        return write_pod(d.pos) && write_pod(d.kv_row_bytes) && write_pod(d.idx_row_bytes) &&
               write_vec(d.k) && write_vec(d.v) && write_vec(d.idx_k);
    }
};

struct HashReader {
    int fd = -1;
    NcSessionHasher hasher;
    uint64_t remaining = 0;
    std::string err;

    bool read_all(void* data, size_t n, bool hash_it = true) {
        if (n == 0) return true;
        if (hash_it && (uint64_t)n > remaining) {
            err = "truncated payload";
            return false;
        }
        auto* p = static_cast<uint8_t*>(data);
        size_t rem = n;
        while (rem > 0) {
#ifdef _WIN32
            const unsigned chunk = (unsigned)std::min<size_t>(rem, 1u << 24);
            const int r = ::_read(fd, p, chunk);
#else
            const size_t chunk = std::min<size_t>(rem, 16u << 20);
            const ssize_t r = ::read(fd, p, chunk);
#endif
            if (r < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                err = std::string("read failed: ") + std::strerror(errno);
                return false;
            }
            if (r == 0) {
                err = "unexpected EOF";
                return false;
            }
            p += (size_t)r;
            rem -= (size_t)r;
        }
        if (hash_it) {
            hasher.update(data, n);
            remaining -= (uint64_t)n;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& v) { return read_all(&v, sizeof(T), true); }

    template <typename T>
    bool read_vec(std::vector<T>& v, uint64_t max_count, const char* what) {
        uint64_t n = 0;
        if (!read_pod(n)) return false;
        if (n > max_count) {
            err = std::string(what) + " count exceeds limit";
            return false;
        }
        if (sizeof(T) > 0 && n > remaining / sizeof(T)) {
            err = std::string(what) + " exceeds remaining payload";
            return false;
        }
        v.resize((size_t)n);
        if (n == 0) return true;
        return read_all(v.data(), (size_t)(n * sizeof(T)), true);
    }

    bool read_gdp(NcGdpSnap& g, const NcSpillReadLimits& lim) {
        return read_vec(g.q_conv, lim.max_state_vec_bytes, "q_conv") &&
               read_vec(g.k_conv, lim.max_state_vec_bytes, "k_conv") &&
               read_vec(g.v_conv, lim.max_state_vec_bytes, "v_conv") &&
               read_vec(g.ssm, lim.max_state_vec_bytes, "ssm");
    }

    bool read_ckpt(NcConversationCheckpoint& c, const NcSpillReadLimits& lim) {
        uint8_t flags = 0;
        if (!read_pod(c.pos) || !read_pod(c.mtp_pos) || !read_pod(flags) || !read_pod(c.used)) return false;
        if (c.pos < 0 || c.mtp_pos < 0) { err = "negative checkpoint position"; return false; }
        c.has_images = (flags & 1u) != 0;
        c.pinned = (flags & 2u) != 0;
        if (!read_vec(c.tokens, lim.max_tokens, "tokens")) return false;
        if (!read_vec(c.mtp_tokens, lim.max_tokens, "mtp_tokens")) return false;
        if (!read_vec(c.images, lim.max_images, "images")) return false;
        uint64_t ng = 0;
        if (!read_pod(ng)) return false;
        if (ng > lim.max_gdp_layers) { err = "gdp layer count exceeds limit"; return false; }
        c.gdp.resize((size_t)ng);
        for (uint64_t i = 0; i < ng; ++i) {
            if (!read_gdp(c.gdp[(size_t)i], lim)) return false;
        }
        return read_vec(c.saved_last_h, lim.max_state_vec_bytes / sizeof(uint16_t), "saved_last_h");
    }

    bool read_dsa(NcDsaKvSnap& d, const NcSpillReadLimits& lim) {
        return read_pod(d.pos) && read_pod(d.kv_row_bytes) && read_pod(d.idx_row_bytes) &&
               d.pos >= 0 &&
               read_vec(d.k, lim.max_kv_vec_bytes, "dsa_k") &&
               read_vec(d.v, lim.max_kv_vec_bytes, "dsa_v") &&
               read_vec(d.idx_k, lim.max_kv_vec_bytes, "dsa_idx_k");
    }
};

}  // namespace spill_detail

// Atomic temp-file + rename publish. Returns true iff the file is fully written and published.
inline bool nc_spill_write_file(const std::string& path,
                                const NcSavedConversation& image,
                                const NcSessionIdentity& id,
                                size_t& out_bytes,
                                std::string& error,
                                const NcSpillWriteOptions& opt = {}) {
    using namespace spill_detail;
    out_bytes = 0;
    std::string dir, leaf;
    split_path(path, dir, leaf);
    if (leaf.empty() || leaf == "." || leaf == "..") {
        error = "invalid spill file path";
        return false;
    }
    const uint64_t est = (uint64_t)image.bytes() + kHeaderSize + kTrailerSize + 4096;
    const uint64_t free_now = disk_free_bytes(dir);
    if (free_now == 0 || est + opt.min_free_bytes > free_now) {
        error = "insufficient free disk space for spill write";
        return false;
    }

    const std::string tmp_path = dir + "/" + temp_name(leaf);
#ifdef _WIN32
    int fd = -1;
    if (::_sopen_s(&fd, tmp_path.c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _SH_DENYNO, _S_IREAD | _S_IWRITE) != 0 || fd < 0) {
        error = "failed to create temp spill file";
        return false;
    }
#else
    int fd = ::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
    if (fd < 0) {
        error = std::string("failed to create temp spill file: ") + std::strerror(errno);
        return false;
    }
#endif

    auto cleanup = [&]() {
        if (fd >= 0) {
#ifdef _WIN32
            ::_close(fd);
#else
            ::close(fd);
#endif
            fd = -1;
        }
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    uint8_t header[kHeaderSize]{};
    HashWriter hw;
    hw.fd = fd;
    if (!hw.write_all(header, kHeaderSize, false)) {
        error = hw.err;
        cleanup();
        return false;
    }

    bool ok = hw.write_all(image.geometry.data(), sizeof(image.geometry), true) &&
              hw.write_ckpt(image.live);
    if (ok) {
        const uint64_t nc = (uint64_t)image.checkpoints.size();
        ok = hw.write_pod(nc);
        for (uint64_t i = 0; ok && i < nc; ++i) ok = hw.write_ckpt(image.checkpoints[(size_t)i]);
    }
    if (ok) {
        const uint64_t nd = (uint64_t)image.dsa_kv.size();
        ok = hw.write_pod(nd);
        for (uint64_t i = 0; ok && i < nd; ++i) ok = hw.write_dsa(image.dsa_kv[(size_t)i]);
    }
    if (ok) ok = hw.write_dsa(image.mtp_kv);
    if (!ok) {
        error = hw.err;
        cleanup();
        return false;
    }

    const uint64_t payload_bytes = hw.written - kHeaderSize;
    const uint64_t payload_hash = hw.hasher.digest();

    uint8_t trailer[kTrailerSize]{};
    std::memcpy(trailer, kEnd, 8);
    put_u64(trailer + 8, payload_hash);
    if (!hw.write_all(trailer, kTrailerSize, false)) {
        error = hw.err;
        cleanup();
        return false;
    }

    // Fill header and seek back to offset 0.
    std::memcpy(header, kMagic, 8);
    put_u32(header + 8, kFormatVersion);
    put_u32(header + 12, 0u);
    put_u64(header + 16, id.model);
    put_u64(header + 24, id.config);
    put_u64(header + 32, payload_bytes);
    put_u64(header + 40, payload_hash);
    const uint64_t hdr_hash = nc_hash_bytes(header, 48, 0xA5A5A5A55A5A5A5Aull);
    put_u64(header + 48, hdr_hash);

#ifdef _WIN32
    if (::_lseeki64(fd, 0, SEEK_SET) != 0) {
        error = "seek failed";
        cleanup();
        return false;
    }
#else
    if (::lseek(fd, 0, SEEK_SET) != 0) {
        error = std::string("seek failed: ") + std::strerror(errno);
        cleanup();
        return false;
    }
#endif
    if (!hw.write_all(header, kHeaderSize, false)) {
        error = hw.err;
        cleanup();
        return false;
    }
#ifndef _WIN32
    if (opt.durable && ::fsync(fd) != 0) {
        error = std::string("fsync failed: ") + std::strerror(errno);
        cleanup();
        return false;
    }
    if (::close(fd) != 0) {
        error = std::string("close failed: ") + std::strerror(errno);
        fd = -1;
        cleanup();
        return false;
    }
#else
    if (opt.durable) ::_commit(fd);
    ::_close(fd);
#endif
    fd = -1;

    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        error = "atomic rename failed: " + ec.message();
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
#ifndef _WIN32
    if (opt.durable) {
        int dfd = ::open(dir.c_str(), O_RDONLY);
        if (dfd >= 0) {
            (void)::fsync(dfd);
            ::close(dfd);
        }
    }
#endif
    out_bytes = (size_t)(kHeaderSize + payload_bytes + kTrailerSize);
    return true;
}

// Fail-closed read: refuses symlinks, hardlinks, corrupt headers/trailers/hashes, wrong identity,
// foreign geometry, truncation, and out-of-bounds counts. Leaves `out_image` untouched on failure.
inline bool nc_spill_read_file(const std::string& path,
                               const NcSessionIdentity& id,
                               NcSavedConversation& out_image,
                               size_t& out_bytes,
                               std::string& error,
                               const NcSpillReadLimits& lim = {}) {
    using namespace spill_detail;
    out_bytes = 0;

#ifdef _WIN32
    int fd = -1;
    if (::_sopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY, _SH_DENYNO, 0) != 0 || fd < 0) {
        error = "cannot open spill file";
        return false;
    }
    const int64_t fsz_i = ::_filelengthi64(fd);
    if (fsz_i < (int64_t)(kHeaderSize + kTrailerSize)) {
        ::_close(fd);
        error = "spill file too small";
        return false;
    }
    const uint64_t file_size = (uint64_t)fsz_i;
    auto close_fd = [&]() { if (fd >= 0) { ::_close(fd); fd = -1; } };
#else
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        error = (errno == ELOOP) ? "refusing symlink spill file" : (std::string("cannot open spill file: ") + std::strerror(errno));
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        error = "fstat failed on spill file";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        error = "spill path is not a regular file";
        return false;
    }
    if (st.st_nlink != 1) {
        ::close(fd);
        error = "refusing hardlinked spill file";
        return false;
    }
    if (st.st_size < (off_t)(kHeaderSize + kTrailerSize)) {
        ::close(fd);
        error = "spill file too small";
        return false;
    }
    const uint64_t file_size = (uint64_t)st.st_size;
    auto close_fd = [&]() { if (fd >= 0) { ::close(fd); fd = -1; } };
#endif

    if (file_size > lim.max_file_bytes) {
        close_fd();
        error = "spill file exceeds max_file_bytes limit";
        return false;
    }

    HashReader hr;
    hr.fd = fd;
    uint8_t header[kHeaderSize]{};
    if (!hr.read_all(header, kHeaderSize, false)) {
        error = hr.err;
        close_fd();
        return false;
    }
    if (std::memcmp(header, kMagic, 8) != 0 || get_u32(header + 8) != kFormatVersion) {
        close_fd();
        error = "invalid spill magic or version";
        return false;
    }
    const uint64_t expected_hdr_hash = get_u64(header + 48);
    if (nc_hash_bytes(header, 48, 0xA5A5A5A55A5A5A5Aull) != expected_hdr_hash) {
        close_fd();
        error = "spill header checksum mismatch";
        return false;
    }
    const uint64_t f_model = get_u64(header + 16);
    const uint64_t f_cfg = get_u64(header + 24);
    if (f_model != id.model || f_cfg != id.config) {
        close_fd();
        error = "spill identity mismatch (foreign model or config)";
        return false;
    }
    const uint64_t payload_bytes = get_u64(header + 32);
    const uint64_t expected_payload_hash = get_u64(header + 40);
    if (payload_bytes != file_size - kHeaderSize - kTrailerSize) {
        close_fd();
        error = "spill payload size mismatch";
        return false;
    }

    hr.remaining = payload_bytes;
    NcSavedConversation tmp;
    if (!hr.read_all(tmp.geometry.data(), sizeof(tmp.geometry), true)) {
        error = hr.err;
        close_fd();
        return false;
    }
    if (lim.geometry && tmp.geometry != *lim.geometry) {
        close_fd();
        error = "spill geometry mismatch";
        return false;
    }
    if (!hr.read_ckpt(tmp.live, lim)) {
        error = hr.err;
        close_fd();
        return false;
    }
    uint64_t nc = 0;
    if (!hr.read_pod(nc) || nc > lim.max_checkpoints) {
        error = hr.err.empty() ? "checkpoint count exceeds limit" : hr.err;
        close_fd();
        return false;
    }
    tmp.checkpoints.resize((size_t)nc);
    for (uint64_t i = 0; i < nc; ++i) {
        if (!hr.read_ckpt(tmp.checkpoints[(size_t)i], lim)) {
            error = hr.err;
            close_fd();
            return false;
        }
    }
    uint64_t nd = 0;
    if (!hr.read_pod(nd) || nd > lim.max_dsa_layers) {
        error = hr.err.empty() ? "dsa layer count exceeds limit" : hr.err;
        close_fd();
        return false;
    }
    tmp.dsa_kv.resize((size_t)nd);
    for (uint64_t i = 0; i < nd; ++i) {
        if (!hr.read_dsa(tmp.dsa_kv[(size_t)i], lim)) {
            error = hr.err;
            close_fd();
            return false;
        }
    }
    if (!hr.read_dsa(tmp.mtp_kv, lim)) {
        error = hr.err;
        close_fd();
        return false;
    }
    if (hr.remaining != 0) {
        close_fd();
        error = "spill payload has trailing unparsed bytes";
        return false;
    }

    uint8_t trailer[kTrailerSize]{};
    if (!hr.read_all(trailer, kTrailerSize, false)) {
        error = hr.err;
        close_fd();
        return false;
    }
    close_fd();

    if (std::memcmp(trailer, kEnd, 8) != 0) {
        error = "spill trailer magic mismatch";
        return false;
    }
    const uint64_t actual_hash = hr.hasher.digest();
    if (actual_hash != expected_payload_hash || get_u64(trailer + 8) != expected_payload_hash) {
        error = "spill payload checksum mismatch";
        return false;
    }

    out_image = std::move(tmp);
    out_bytes = (size_t)file_size;
    return true;
}

// ---- NVMe Spill Store with RAM-only metadata index & LRU eviction ----
struct NcSpillOptions {
    std::string dir;
    uint64_t budget_bytes = 0;
    size_t slots = 16;
    uint64_t min_free_bytes = 0;
    bool durable = false;
};

struct NcSpillCkptMeta {
    std::vector<int32_t> tokens;
    std::vector<NcImageKey> images;
    bool has_images = false;
    bool pinned = false;
};

struct NcSpillEntry {
    uint64_t serial = 0;
    std::string path;
    uint64_t file_bytes = 0;
    std::vector<int32_t> live_tokens;
    std::vector<NcImageKey> live_images;
    bool live_has_images = false;
    std::vector<NcSpillCkptMeta> checkpoints;
};

class NcConversationSpillStore {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;
    };

    explicit NcConversationSpillStore(NcSpillOptions opt = {}) : opt_(std::move(opt)) {
        if (!enabled()) return;
        std::error_code ec;
        const bool created = std::filesystem::create_directories(opt_.dir, ec);
        if (ec) { opt_.budget_bytes = 0; return; }
#ifndef _WIN32
        if (created) {
            std::filesystem::permissions(opt_.dir, std::filesystem::perms::owner_all,
                                         std::filesystem::perm_options::replace, ec);
        }
#else
        (void)created;
#endif
        // Sweep stale spill files & orphaned temps from prior runs (index is process-local).
        std::filesystem::directory_iterator it(opt_.dir, std::filesystem::directory_options::skip_permission_denied, ec);
        if (ec) { opt_.budget_bytes = 0; return; }
        for (const auto& de : it) {
            std::error_code dec;
            if (de.is_symlink(dec) || !de.is_regular_file(dec)) continue;
            const std::string name = de.path().filename().string();
            if (is_spill_name(name) || is_temp_name(name)) {
                std::filesystem::remove(de.path(), dec);
            }
        }
    }

    ~NcConversationSpillStore() { (void)clear(); }

    NcConversationSpillStore(const NcConversationSpillStore&) = delete;
    NcConversationSpillStore& operator=(const NcConversationSpillStore&) = delete;

    bool enabled() const { return !opt_.dir.empty() && opt_.budget_bytes != 0 && opt_.slots != 0; }
    const std::string& dir() const { return opt_.dir; }
    size_t size() const { return entries_.size(); }
    uint64_t bytes() const { return total_bytes_; }
    uint64_t budget() const { return opt_.budget_bytes; }
    size_t slots() const { return opt_.slots; }
    uint64_t writes() const { return writes_; }
    uint64_t failed() const { return failed_; }
    uint64_t evictions() const { return evictions_; }

    const NcSpillEntry* find(uint64_t serial) const {
        for (const auto& e : entries_) {
            if (e.serial == serial) return &e;
        }
        return nullptr;
    }

    template <typename Token>
    Match best(const std::vector<Token>& prompt,
               const std::vector<NcImageKey>& images = {},
               bool has_images = false) const {
        Match best_m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            auto consider = [&](const std::vector<int32_t>& ids,
                                const std::vector<NcImageKey>& imgs,
                                bool e_has_img,
                                bool is_live) {
                const int64_t n = nc_conversation_prefix_match(ids, imgs, e_has_img, prompt, images, has_images);
                if (n > best_m.tokens) best_m = {i, n, is_live, e.serial};
            };
            consider(e.live_tokens, e.live_images, e.live_has_images, true);
            for (const auto& c : e.checkpoints) consider(c.tokens, c.images, c.has_images, false);
        }
        return best_m;
    }

    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || entries_[m.index].serial != m.serial) return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index].checkpoints) {
            deepest = std::max(deepest, c.tokens.size());
        }
        return (size_t)m.tokens < deepest;
    }

    bool spill_image(const NcSavedConversation& image,
                     const NcSessionIdentity& id,
                     std::string& error,
                     uint64_t protect_serial = 0) {
        if (!enabled()) return false;
        const uint64_t estimate = (uint64_t)image.bytes();
        if (estimate > opt_.budget_bytes) {
            ++failed_;
            error = "spill image exceeds budget";
            return false;
        }
        evict_disk_(estimate, protect_serial);
        const uint64_t serial = next_serial_++;
        const std::string path = opt_.dir + "/" + kPrefix + std::to_string(serial) + kSuffix;
        NcSpillWriteOptions wo;
        wo.min_free_bytes = opt_.min_free_bytes;
        wo.durable = opt_.durable;
        size_t written = 0;
        if (!nc_spill_write_file(path, image, id, written, error, wo)) {
            ++failed_;
            std::error_code ec;
            std::filesystem::remove(path, ec);
            return false;
        }
        NcSpillEntry e;
        e.serial = serial;
        e.path = path;
        e.file_bytes = written;
        e.live_tokens = image.live.tokens;
        e.live_images = image.live.images;
        e.live_has_images = image.live.has_images;
        e.checkpoints.reserve(image.checkpoints.size());
        for (const auto& c : image.checkpoints) {
            e.checkpoints.push_back({c.tokens, c.images, c.has_images, c.pinned});
        }
        entries_.push_back(std::move(e));
        total_bytes_ += written;
        ++writes_;
        for (size_t i = 0; i + 1 < entries_.size() && (entries_.size() > opt_.slots || total_bytes_ > opt_.budget_bytes);) {
            if (entries_[i].serial == protect_serial) { ++i; continue; }
            unlink_entry_(i, true);
        }
        return true;
    }

    bool drop_superseded(const std::vector<int32_t>& live_ids,
                         const std::vector<NcImageKey>& live_imgs,
                         bool live_has_images,
                         const std::vector<NcConversationCheckpoint>& checkpoints) {
        if (!enabled()) return false;
        auto held = [&](const NcSpillCkptMeta& c) {
            if (c.has_images == live_has_images && c.tokens == live_ids && c.images == live_imgs) return true;
            for (const auto& k : checkpoints) {
                if (k.has_images == c.has_images && k.tokens == c.tokens && k.images == c.images) return true;
            }
            return false;
        };
        bool any = false;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const NcSpillCkptMeta* deepest = nullptr;
            for (const auto& c : e.checkpoints) {
                if (!deepest || c.tokens.size() > deepest->tokens.size()) deepest = &c;
            }
            if (deepest && !deepest->tokens.empty() && held(*deepest)) {
                unlink_entry_(i, false);
                any = true;
                continue;
            }
            ++i;
        }
        return any;
    }

    void consume(uint64_t serial) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].serial == serial) { unlink_entry_(i, false); return; }
        }
    }

    void drop(uint64_t serial) { consume(serial); }

    size_t clear() {
        const size_t n = entries_.size();
        while (!entries_.empty()) unlink_entry_(0, false);
        return n;
    }

private:
    static constexpr const char* kPrefix = "spill-";
    static constexpr const char* kSuffix = ".ncsess";

    static bool is_spill_name(const std::string& name) {
        const size_t plen = std::strlen(kPrefix);
        const size_t slen = std::strlen(kSuffix);
        return name.size() > plen + slen &&
               name.compare(0, plen, kPrefix) == 0 &&
               name.compare(name.size() - slen, slen, kSuffix) == 0;
    }
    static bool is_temp_name(const std::string& name) { return !name.empty() && name[0] == '.'; }

    void unlink_entry_(size_t index, bool is_evict) {
        std::error_code ec;
        std::filesystem::remove(entries_[index].path, ec);
        total_bytes_ -= std::min(total_bytes_, entries_[index].file_bytes);
        entries_.erase(entries_.begin() + (std::ptrdiff_t)index);
        if (is_evict) ++evictions_;
    }

    void evict_disk_(uint64_t incoming_estimate, uint64_t protect_serial) {
        for (size_t i = 0; i < entries_.size();) {
            const bool over_slots = entries_.size() >= opt_.slots;
            const bool over_bytes = incoming_estimate > opt_.budget_bytes - std::min(total_bytes_, opt_.budget_bytes);
            if (!over_slots && !over_bytes) return;
            if (entries_[i].serial == protect_serial) { ++i; continue; }
            unlink_entry_(i, true);
        }
    }

    NcSpillOptions opt_;
    std::deque<NcSpillEntry> entries_;
    uint64_t total_bytes_ = 0;
    uint64_t next_serial_ = 1;
    uint64_t writes_ = 0;
    uint64_t failed_ = 0;
    uint64_t evictions_ = 0;
};

// ---- Server telemetry formatting helpers (shared with nc_http_server.hpp & unit tests) ----
inline std::string nc_format_cache_slots_json(const NcConversationCacheTelemetry& t) {
    std::ostringstream os;
    os << "{\"enabled\":" << (t.enabled ? "true" : "false")
       << ",\"slots_used\":" << t.slots_used
       << ",\"slots_max\":" << t.slots_max
       << ",\"ram_bytes\":" << t.ram_bytes
       << ",\"ram_budget_bytes\":" << t.ram_budget_bytes
       << ",\"ram_hits\":" << t.ram_hits
       << ",\"ram_misses\":" << t.ram_misses
       << ",\"ram_parks\":" << t.ram_parks
       << ",\"ram_evictions\":" << t.ram_evictions
       << ",\"ram_borrows\":" << t.ram_borrows
       << ",\"ram_superseded\":" << t.ram_superseded
       << ",\"ram_skipped_min_tokens\":" << t.ram_skipped_min_tokens
       << ",\"ram_skipped_min_free\":" << t.ram_skipped_min_free
       << ",\"spill_enabled\":" << (t.spill_enabled ? "true" : "false")
       << ",\"spill_slots_used\":" << t.spill_slots_used
       << ",\"spill_slots_max\":" << t.spill_slots_max
       << ",\"spill_bytes\":" << t.spill_bytes
       << ",\"spill_budget_bytes\":" << t.spill_budget_bytes
       << ",\"spill_hits\":" << t.spill_hits
       << ",\"spill_writes\":" << t.spill_writes
       << ",\"spill_write_failures\":" << t.spill_write_failures
       << ",\"spill_corrupt_drops\":" << t.spill_corrupt_drops
       << ",\"spill_evictions\":" << t.spill_evictions
       << "}";
    return os.str();
}

inline std::string nc_format_cache_metrics_prom(const NcConversationCacheTelemetry& t) {
    std::ostringstream os;
    os << "# TYPE strata:conversation_cache_slots_used gauge\n"
       << "strata:conversation_cache_slots_used " << t.slots_used << "\n"
       << "# TYPE strata:conversation_cache_bytes gauge\n"
       << "strata:conversation_cache_bytes " << t.ram_bytes << "\n"
       << "# TYPE strata:conversation_cache_hits_total counter\n"
       << "strata:conversation_cache_hits_total " << t.ram_hits << "\n"
       << "# TYPE strata:conversation_cache_misses_total counter\n"
       << "strata:conversation_cache_misses_total " << t.ram_misses << "\n"
       << "# TYPE strata:conversation_cache_parks_total counter\n"
       << "strata:conversation_cache_parks_total " << t.ram_parks << "\n"
       << "# TYPE strata:conversation_cache_evictions_total counter\n"
       << "strata:conversation_cache_evictions_total " << t.ram_evictions << "\n"
       << "# TYPE strata:conversation_cache_borrows_total counter\n"
       << "strata:conversation_cache_borrows_total " << t.ram_borrows << "\n"
       << "# TYPE strata:conversation_spill_slots_used gauge\n"
       << "strata:conversation_spill_slots_used " << t.spill_slots_used << "\n"
       << "# TYPE strata:conversation_spill_bytes gauge\n"
       << "strata:conversation_spill_bytes " << t.spill_bytes << "\n"
       << "# TYPE strata:conversation_spill_hits_total counter\n"
       << "strata:conversation_spill_hits_total " << t.spill_hits << "\n"
       << "# TYPE strata:conversation_spill_writes_total counter\n"
       << "strata:conversation_spill_writes_total " << t.spill_writes << "\n"
       << "# TYPE strata:conversation_spill_write_failures_total counter\n"
       << "strata:conversation_spill_write_failures_total " << t.spill_write_failures << "\n"
       << "# TYPE strata:conversation_spill_corrupt_drops_total counter\n"
       << "strata:conversation_spill_corrupt_drops_total " << t.spill_corrupt_drops << "\n"
       << "# TYPE strata:conversation_spill_evictions_total counter\n"
       << "strata:conversation_spill_evictions_total " << t.spill_evictions << "\n";
    return os.str();
}

}  // namespace strata::nemochonk
