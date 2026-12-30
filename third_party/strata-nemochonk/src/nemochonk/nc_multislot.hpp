// third_party/strata-nemochonk/src/nemochonk/nc_multislot.hpp
// Pure-host multi-slot Phase 1 helpers for strata-nemochonk (unbiased-halo:6cc0d7):
//   1. Self-contained FIPS 180-4 SHA-256 (NcSha256) for --check-batch state parity digests.
//   2. Per-slot mutable state descriptor, pointer-disjointness checker, and canonical state hash.
//   3. Solo-vs-interleaved --check-batch parity comparator (strict 0-ULP tokens + SHA-256).
//   4. Phase 1 sticky slot picker and /props + /slots JSON formatters.
//
// Zero CUDA/HIP dependencies and zero environment reads so this header compiles cleanly under
// both g++-15 and clang++-21 with -Wall -Wextra -Werror -fsanitize=address,undefined.
//
// Planted negative controls (compile-time only; prove tests go RED):
//   -DSTRATA_NEGCTL_NC_ALIAS_SLOT1_SSM      alias slot-1 GDP ssm pointer onto slot-0
//   -DSTRATA_NEGCTL_NC_ALIAS_DSA_KCACHE     alias slot-1 trunk DSA k_cache pointer onto slot-0
//   -DSTRATA_NEGCTL_NC_GLOBAL_MTP_POS       share a single global mtp.pos across all slots
//   -DSTRATA_NEGCTL_NC_GRAPH_KEY_NO_SLOT    omit slot_id from CUDA/HIP graph segment key (Phase 2)
//   -DSTRATA_NEGCTL_NC_SLOT_ALLOC_RACE      bypass mutex in NcSlotAllocator::try_acquire (Phase 2)
//   -DSTRATA_NEGCTL_NC_PROMO_NO_STREAM_FENCE omit per-slot dec_ctxs streams from promo/defer_free fence (P0-1)
//   -DSTRATA_NEGCTL_NC_CONV_GUARD_ORDER     unlock conv_mu before ConvTelemGuard refresh runs (P0-2)
//   -DSTRATA_NEGCTL_NC_ALLOW_ELASTIC_BATCH  allow --elastic combined with --batch > 1 (P0-3)
//   -DSTRATA_NEGCTL_NC_HEAD_Q8_IGNORE_SKIP_MTP omit skip_mtp_update from head_q8 gate (cc22bd)
//   -DSTRATA_NEGCTL_NC_CHECK_BATCH_IGNORE_ULP bypass per-buffer ULP threshold in --check-batch (abff7e)
//   -DSTRATA_NEGCTL_NC_CHECK_BATCH_IGNORE_EXACT bypass exact token/pos/mtp_pos/ckpt checks in --check-batch (abff7e)
//   -DSTRATA_NEGCTL_NC_DET_MOE_UNORDERED   bypass sequential per-task/per-group MoE launch in deterministic mode (d0a57c)
//   -DSTRATA_NEGCTL_NC_DET_MOE_PLANAR_SPLIT_K ignore force_split_k_1 in nc_planar_grouped_split_k (d0a57c R2)
//   -DSTRATA_NEGCTL_NC_DET_MOE_CPU_UNORDERED ignore deterministic flag in CpuMxfp4Pool::run_groups (d0a57c R2)
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace strata::nemochonk {

// ---- Minimal FIPS 180-4 SHA-256 (zero external deps) ----
class NcSha256 {
public:
    NcSha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) {
        if (!data || len == 0) return;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bytes_ += static_cast<uint64_t>(len);
        if (buf_len_ > 0) {
            const size_t take = std::min(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64u) {
            compress(p);
            p += 64u;
            len -= 64u;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void update_i32_le(int32_t v) {
        uint32_t u = static_cast<uint32_t>(v);
        const uint8_t b[4] = {
            static_cast<uint8_t>(u & 0xFFu),
            static_cast<uint8_t>((u >> 8) & 0xFFu),
            static_cast<uint8_t>((u >> 16) & 0xFFu),
            static_cast<uint8_t>((u >> 24) & 0xFFu),
        };
        update(b, 4);
    }

    void update_u64_le(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
        update(b, 8);
    }

    void update_tag(const char* tag) {
        if (!tag) return;
        const size_t n = std::strlen(tag);
        update_u64_le(static_cast<uint64_t>(n));
        update(tag, n);
    }

    std::array<uint8_t, 32> finalize() {
        uint8_t pad[64];
        std::memset(pad, 0, sizeof(pad));
        pad[0] = 0x80u;
        const uint64_t bit_len = total_bytes_ * 8u;
        if (buf_len_ < 56u) {
            update_no_count(pad, 56u - buf_len_);
        } else {
            update_no_count(pad, 64u - buf_len_);
            std::memset(pad, 0, sizeof(pad));
            update_no_count(pad, 56u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bit_len >> ((7 - i) * 8)) & 0xFFu);
        update_no_count(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

    std::string finalize_hex() {
        const auto d = finalize();
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[i * 2 + 0] = kHex[(d[i] >> 4) & 0xFu];
            s[i * 2 + 1] = kHex[d[i] & 0xFu];
        }
        return s;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void update_no_count(const uint8_t* p, size_t len) {
        while (len > 0) {
            const size_t take = std::min(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

inline std::string nc_sha256_hex(const void* data, size_t len) {
    NcSha256 h;
    h.update(data, len);
    return h.finalize_hex();
}

// ---- Per-slot pointer isolation verification ----
struct NcSlotPtrSet {
    int slot_id = 0;
    std::vector<const void*> gdp_q_conv;
    std::vector<const void*> gdp_k_conv;
    std::vector<const void*> gdp_v_conv;
    std::vector<const void*> gdp_ssm;
    std::vector<const void*> gdp_q_conv_hist;
    std::vector<const void*> gdp_k_conv_hist;
    std::vector<const void*> gdp_v_conv_hist;
    std::vector<const void*> gdp_ssm_hist;
    std::vector<const void*> dsa_k_cache;
    std::vector<const void*> dsa_v_cache;
    std::vector<const void*> dsa_idx_k_cache;
    const void* mtp_k_cache = nullptr;
    const void* mtp_v_cache = nullptr;
    const void* mtp_idx_k_cache = nullptr;
    const void* saved_last_h = nullptr;
};

// Returns true iff every non-null pointer owned by every slot is pairwise unique across slots.
// Also catches intra-slot aliasing of k/v/idx or ssm pointers.
inline bool nc_check_slot_isolation_ptrs(const std::vector<NcSlotPtrSet>& slots, std::string& err) {
    struct OwnedPtr {
        const void* ptr;
        int slot;
        const char* kind;
        int idx;
    };
    std::vector<OwnedPtr> seen;
    auto record = [&](const void* p, int slot, const char* kind, int idx) -> bool {
        if (!p) return true;
        for (const auto& prev : seen) {
            if (prev.ptr == p) {
                std::ostringstream oss;
                oss << "slot pointer alias detected: slot " << slot << " " << kind << "[" << idx
                    << "] == slot " << prev.slot << " " << prev.kind << "[" << prev.idx << "]";
                err = oss.str();
                return false;
            }
        }
        seen.push_back({p, slot, kind, idx});
        return true;
    };

    for (const auto& s : slots) {
        for (size_t i = 0; i < s.gdp_q_conv.size(); ++i)
            if (!record(s.gdp_q_conv[i], s.slot_id, "gdp.q_conv", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.gdp_k_conv.size(); ++i)
            if (!record(s.gdp_k_conv[i], s.slot_id, "gdp.k_conv", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.gdp_v_conv.size(); ++i)
            if (!record(s.gdp_v_conv[i], s.slot_id, "gdp.v_conv", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.gdp_ssm.size(); ++i)
            if (!record(s.gdp_ssm[i], s.slot_id, "gdp.ssm", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.gdp_q_conv_hist.size(); ++i)
            if (!record(s.gdp_q_conv_hist[i], s.slot_id, "gdp.q_conv_hist", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.gdp_k_conv_hist.size(); ++i)
            if (!record(s.gdp_k_conv_hist[i], s.slot_id, "gdp.k_conv_hist", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.gdp_v_conv_hist.size(); ++i)
            if (!record(s.gdp_v_conv_hist[i], s.slot_id, "gdp.v_conv_hist", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.gdp_ssm_hist.size(); ++i)
            if (!record(s.gdp_ssm_hist[i], s.slot_id, "gdp.ssm_hist", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.dsa_k_cache.size(); ++i)
            if (!record(s.dsa_k_cache[i], s.slot_id, "dsa.k_cache", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.dsa_v_cache.size(); ++i)
            if (!record(s.dsa_v_cache[i], s.slot_id, "dsa.v_cache", static_cast<int>(i))) return false;
        for (size_t i = 0; i < s.dsa_idx_k_cache.size(); ++i)
            if (!record(s.dsa_idx_k_cache[i], s.slot_id, "dsa.idx_k_cache", static_cast<int>(i))) return false;
        if (!record(s.mtp_k_cache, s.slot_id, "mtp.k_cache", 0)) return false;
        if (!record(s.mtp_v_cache, s.slot_id, "mtp.v_cache", 0)) return false;
        if (!record(s.mtp_idx_k_cache, s.slot_id, "mtp.idx_k_cache", 0)) return false;
        if (!record(s.saved_last_h, s.slot_id, "saved_last_h", 0)) return false;
    }
    return true;
}

// Per-slot mtp.pos accessor helper (single place where the planted GLOBAL_MTP_POS negctl applies).
template <typename SlotT>
inline int& nc_slot_mtp_pos_ref(SlotT& slot, int& negctl_global_mtp_pos) {
#ifdef STRATA_NEGCTL_NC_GLOBAL_MTP_POS
    (void)slot;
    return negctl_global_mtp_pos;
#else
    (void)negctl_global_mtp_pos;
    return slot.mtp_pos;
#endif
}

template <typename SlotT>
inline int nc_slot_mtp_pos_get(const SlotT& slot, int negctl_global_mtp_pos) {
#ifdef STRATA_NEGCTL_NC_GLOBAL_MTP_POS
    (void)slot;
    return negctl_global_mtp_pos;
#else
    (void)negctl_global_mtp_pos;
    return slot.mtp_pos;
#endif
}

// ---- Strict 0-ULP --check-batch parity comparator ----
struct NcBatchRunResult {
    std::vector<int> tokens;
    std::string state_sha256;
    int final_pos = 0;
    int final_mtp_pos = 0;
};

struct NcBatchParityVerdict {
    bool ok = false;
    bool tokens_exact = false;
    bool sha256_exact = false;
    bool pos_exact = false;
    bool mtp_pos_exact = false;
    int first_diff_idx = -1;
    std::string detail;
};

inline NcBatchParityVerdict nc_verify_batch_parity(const char* label,
                                                   const NcBatchRunResult& solo,
                                                   const NcBatchRunResult& multi) {
    NcBatchParityVerdict v;
    v.pos_exact = (solo.final_pos == multi.final_pos);
    v.mtp_pos_exact = (solo.final_mtp_pos == multi.final_mtp_pos);
    v.tokens_exact = (solo.tokens == multi.tokens);
    if (!v.tokens_exact) {
        const size_t n = std::min(solo.tokens.size(), multi.tokens.size());
        for (size_t i = 0; i < n; ++i) {
            if (solo.tokens[i] != multi.tokens[i]) {
                v.first_diff_idx = static_cast<int>(i);
                break;
            }
        }
        if (v.first_diff_idx < 0) v.first_diff_idx = static_cast<int>(n);
    }
    v.sha256_exact = (!solo.state_sha256.empty() && solo.state_sha256 == multi.state_sha256);
    v.ok = v.tokens_exact && v.sha256_exact && v.pos_exact && v.mtp_pos_exact;
    std::ostringstream oss;
    oss << (label ? label : "seq") << ": "
        << (v.ok ? "PASS" : "FAIL")
        << " tokens=" << (v.tokens_exact ? "EXACT" : "DIFF")
        << "(" << multi.tokens.size() << "/" << solo.tokens.size() << ")"
        << " pos=" << multi.final_pos << "/" << solo.final_pos
        << " mtp_pos=" << multi.final_mtp_pos << "/" << solo.final_mtp_pos
        << " sha256=" << (v.sha256_exact ? "EXACT" : "DIFF")
        << " solo=" << solo.state_sha256.substr(0, 16)
        << " multi=" << multi.state_sha256.substr(0, 16);
    if (v.first_diff_idx >= 0) {
        oss << " first_diff_idx=" << v.first_diff_idx;
    }
    v.detail = oss.str();
    return v;
}

// Compute canonical SHA-256 over a slot's full live state (host-mirrored byte buffers).
struct NcSlotDsaBytes {
    const void* k = nullptr;
    size_t k_bytes = 0;
    const void* v = nullptr;
    size_t v_bytes = 0;
    const void* idx_k = nullptr;
    size_t idx_bytes = 0;
};

struct NcSlotGdpBytes {
    const void* q_conv = nullptr;
    size_t q_bytes = 0;
    const void* k_conv = nullptr;
    size_t k_bytes = 0;
    const void* v_conv = nullptr;
    size_t v_bytes = 0;
    const void* ssm = nullptr;
    size_t ssm_bytes = 0;
};

struct NcSlotCheckpointTag {
    int pos = 0;
    int mtp_pos = 0;
    const int* tokens = nullptr;
    size_t n_tokens = 0;
};

inline std::string nc_hash_slot_state_sha256(int cur_pos,
                                             bool mtp_loaded,
                                             int mtp_pos,
                                             const std::vector<NcSlotDsaBytes>& dsa,
                                             const std::vector<NcSlotGdpBytes>& gdp,
                                             const NcSlotDsaBytes* mtp_kv,
                                             const std::vector<NcSlotCheckpointTag>& checkpoints) {
    NcSha256 h;
    h.update_tag("NC_SLOT_STATE_V1");
    h.update_i32_le(cur_pos);
    h.update_i32_le(mtp_loaded ? 1 : 0);
    h.update_i32_le(mtp_loaded ? mtp_pos : 0);
    h.update_u64_le(static_cast<uint64_t>(dsa.size()));
    for (const auto& d : dsa) {
        h.update_tag("DSA");
        h.update_u64_le(static_cast<uint64_t>(d.k_bytes));
        h.update(d.k, d.k_bytes);
        h.update_u64_le(static_cast<uint64_t>(d.v_bytes));
        h.update(d.v, d.v_bytes);
        h.update_u64_le(static_cast<uint64_t>(d.idx_bytes));
        h.update(d.idx_k, d.idx_bytes);
    }
    h.update_u64_le(static_cast<uint64_t>(gdp.size()));
    for (const auto& g : gdp) {
        h.update_tag("GDP");
        h.update_u64_le(static_cast<uint64_t>(g.q_bytes));
        h.update(g.q_conv, g.q_bytes);
        h.update_u64_le(static_cast<uint64_t>(g.k_bytes));
        h.update(g.k_conv, g.k_bytes);
        h.update_u64_le(static_cast<uint64_t>(g.v_bytes));
        h.update(g.v_conv, g.v_bytes);
        h.update_u64_le(static_cast<uint64_t>(g.ssm_bytes));
        h.update(g.ssm, g.ssm_bytes);
    }
    if (mtp_loaded && mtp_kv) {
        h.update_tag("MTP_KV");
        h.update_u64_le(static_cast<uint64_t>(mtp_kv->k_bytes));
        h.update(mtp_kv->k, mtp_kv->k_bytes);
        h.update_u64_le(static_cast<uint64_t>(mtp_kv->v_bytes));
        h.update(mtp_kv->v, mtp_kv->v_bytes);
        h.update_u64_le(static_cast<uint64_t>(mtp_kv->idx_bytes));
        h.update(mtp_kv->idx_k, mtp_kv->idx_bytes);
    }
    h.update_u64_le(static_cast<uint64_t>(checkpoints.size()));
    for (const auto& cp : checkpoints) {
        h.update_tag("CKPT");
        h.update_i32_le(cp.pos);
        h.update_i32_le(cp.mtp_pos);
        h.update_u64_le(static_cast<uint64_t>(cp.n_tokens));
        for (size_t i = 0; i < cp.n_tokens; ++i) h.update_i32_le(cp.tokens[i]);
    }
    return h.finalize_hex();
}

// ---- Per-buffer ULP-tolerant float verification for --check-batch (unbiased-halo:abff7e) ----
// Pure internal constants (NEVER STRATA_* env vars):
//   bf16 (7 mantissa bits): 4 ULPs (~2 low mantissa bits, handles unordered 10-expert f32 atomicAdd noise)
//   f32  (23 mantissa bits): 1024 ULPs (~10 low mantissa bits, ~1.2e-4 relative tolerance)
inline constexpr uint64_t kNcCheckBatchBf16MaxUlp = 4u;
inline constexpr uint64_t kNcCheckBatchF32MaxUlp = 1024u;

enum class NcStateBufFormat : uint8_t {
    BF16 = 0,
    F32 = 1,
    BYTES = 2,
};

inline const char* nc_state_buf_format_name(NcStateBufFormat fmt) {
    switch (fmt) {
        case NcStateBufFormat::BF16:  return "bf16";
        case NcStateBufFormat::F32:   return "f32";
        case NcStateBufFormat::BYTES: return "bytes";
    }
    return "unknown";
}

inline uint16_t nc_bf16_ordered(uint16_t bits) {
    return (bits & 0x8000u) ? static_cast<uint16_t>(0xFFFFu - bits)
                            : static_cast<uint16_t>(bits | 0x8000u);
}

inline uint32_t nc_f32_ordered(uint32_t bits) {
    return (bits & 0x80000000u) ? (0xFFFFFFFFu - bits)
                                : (bits | 0x80000000u);
}

inline bool nc_bf16_is_finite(uint16_t bits) {
    return (bits & 0x7F80u) != 0x7F80u;
}

inline bool nc_f32_is_finite(uint32_t bits) {
    return (bits & 0x7F800000u) != 0x7F800000u;
}

struct NcSlotDsaSnapshot {
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    std::vector<uint8_t> idx_k;
    size_t kv_row_bytes = 0;
    size_t idx_row_bytes = 0;
    NcStateBufFormat kv_fmt = NcStateBufFormat::BF16;
};

struct NcSlotGdpSnapshot {
    std::vector<uint8_t> q_conv;
    std::vector<uint8_t> k_conv;
    std::vector<uint8_t> v_conv;
    std::vector<uint8_t> ssm;
};

struct NcSlotCheckpointData {
    int pos = 0;
    int mtp_pos = 0;
    std::vector<int> tokens;
};

struct NcSlotStateSnapshot {
    int cur_pos = 0;
    bool mtp_loaded = false;
    int mtp_pos = 0;
    std::vector<NcSlotDsaSnapshot> dsa;
    std::vector<NcSlotGdpSnapshot> gdp;
    bool has_mtp_kv = false;
    NcSlotDsaSnapshot mtp_kv;
    std::vector<NcSlotCheckpointData> checkpoints;
};

struct NcBatchStateRunResult {
    std::vector<int> tokens;
    NcSlotStateSnapshot state;
};

struct NcBufferUlpStat {
    std::string name;
    NcStateBufFormat fmt = NcStateBufFormat::BF16;
    size_t n_elems = 0;
    size_t n_diff_elems = 0;
    size_t n_over_tol = 0;
    uint64_t tol_ulp = 0;
    uint64_t max_abs_ulp = 0;
    int64_t first_diff_elem = -1;
    int64_t first_diff_row = -1;
    int64_t first_over_tol_elem = -1;
    int64_t first_over_tol_row = -1;
    size_t row_elems = 0;
    size_t solo_bytes = 0;
    size_t multi_bytes = 0;
    bool has_nonfinite = false;
    bool size_mismatch = false;
    bool ok = true;
};

inline std::string nc_format_diff_region(const std::string& buf_name,
                                         int64_t elem,
                                         size_t row_elems,
                                         bool size_mismatch,
                                         size_t solo_bytes,
                                         size_t multi_bytes) {
    std::ostringstream oss;
    oss << buf_name;
    if (size_mismatch) {
        oss << ":size=" << multi_bytes << "/" << solo_bytes;
    } else if (elem >= 0) {
        if (row_elems > 0) {
            oss << ":row=" << (static_cast<size_t>(elem) / row_elems) << ",elem=" << elem;
        } else {
            oss << ":elem=" << elem;
        }
    }
    return oss.str();
}

inline NcBufferUlpStat nc_compare_buffer_ulp(const std::string& name,
                                             const std::vector<uint8_t>& solo,
                                             const std::vector<uint8_t>& multi,
                                             NcStateBufFormat fmt,
                                             size_t row_bytes,
                                             uint64_t bf16_tol = kNcCheckBatchBf16MaxUlp,
                                             uint64_t f32_tol = kNcCheckBatchF32MaxUlp) {
    NcBufferUlpStat st;
    st.name = name;
    st.fmt = fmt;
    st.solo_bytes = solo.size();
    st.multi_bytes = multi.size();

    size_t elem_size = 1;
    if (fmt == NcStateBufFormat::BF16) {
        elem_size = 2;
        st.tol_ulp = bf16_tol;
    } else if (fmt == NcStateBufFormat::F32) {
        elem_size = 4;
        st.tol_ulp = f32_tol;
    } else {
        elem_size = 1;
        st.tol_ulp = 0u;
    }
    st.row_elems = (row_bytes > 0 && (row_bytes % elem_size) == 0) ? (row_bytes / elem_size) : 0u;

    if (solo.size() != multi.size() || (solo.size() % elem_size) != 0) {
        st.size_mismatch = true;
        st.max_abs_ulp = UINT64_MAX;
        st.n_elems = std::min(solo.size(), multi.size()) / elem_size;
        st.first_diff_elem = static_cast<int64_t>(st.n_elems);
        st.first_over_tol_elem = st.first_diff_elem;
        if (st.row_elems > 0) {
            st.first_diff_row = static_cast<int64_t>(st.n_elems / st.row_elems);
            st.first_over_tol_row = st.first_diff_row;
        }
        st.ok = false;
        return st;
    }

    const size_t n = solo.size() / elem_size;
    st.n_elems = n;
    for (size_t i = 0; i < n; ++i) {
        uint64_t ulp = 0;
        bool nonfinite = false;
        if (fmt == NcStateBufFormat::BF16) {
            uint16_t a = 0, b = 0;
            std::memcpy(&a, solo.data() + i * 2, 2);
            std::memcpy(&b, multi.data() + i * 2, 2);
            if (!nc_bf16_is_finite(a) || !nc_bf16_is_finite(b)) {
                nonfinite = true;
                ulp = UINT64_MAX;
            } else {
                const uint16_t oa = nc_bf16_ordered(a);
                const uint16_t ob = nc_bf16_ordered(b);
                ulp = (oa >= ob) ? static_cast<uint64_t>(oa - ob)
                                 : static_cast<uint64_t>(ob - oa);
            }
        } else if (fmt == NcStateBufFormat::F32) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, solo.data() + i * 4, 4);
            std::memcpy(&b, multi.data() + i * 4, 4);
            if (!nc_f32_is_finite(a) || !nc_f32_is_finite(b)) {
                nonfinite = true;
                ulp = UINT64_MAX;
            } else {
                const uint32_t oa = nc_f32_ordered(a);
                const uint32_t ob = nc_f32_ordered(b);
                ulp = (oa >= ob) ? static_cast<uint64_t>(oa - ob)
                                 : static_cast<uint64_t>(ob - oa);
            }
        } else {
            const uint8_t a = solo[i];
            const uint8_t b = multi[i];
            ulp = (a >= b) ? static_cast<uint64_t>(a - b)
                           : static_cast<uint64_t>(b - a);
        }

        if (nonfinite) st.has_nonfinite = true;
        if (ulp > 0 || nonfinite) {
            ++st.n_diff_elems;
            if (st.first_diff_elem < 0) {
                st.first_diff_elem = static_cast<int64_t>(i);
                if (st.row_elems > 0) st.first_diff_row = static_cast<int64_t>(i / st.row_elems);
            }
        }
        if (ulp > st.max_abs_ulp) st.max_abs_ulp = ulp;
        if (nonfinite || ulp > st.tol_ulp) {
            ++st.n_over_tol;
            if (st.first_over_tol_elem < 0) {
                st.first_over_tol_elem = static_cast<int64_t>(i);
                if (st.row_elems > 0) st.first_over_tol_row = static_cast<int64_t>(i / st.row_elems);
            }
        }
    }
    st.ok = !st.has_nonfinite && !st.size_mismatch && (st.n_over_tol == 0);
    return st;
}

struct NcSlotStateVerifyVerdict {
    bool ok = false;
    bool tokens_exact = false;
    bool pos_exact = false;
    bool mtp_loaded_exact = false;
    bool mtp_pos_exact = false;
    bool ckpts_exact = false;
    bool state_layout_exact = false;
    bool buffers_ok = false;
    int first_diff_token_idx = -1;
    int first_diff_ckpt_idx = -1;
    uint64_t bf16_tol_ulp = kNcCheckBatchBf16MaxUlp;
    uint64_t f32_tol_ulp = kNcCheckBatchF32MaxUlp;
    uint64_t max_abs_ulp_bf16 = 0;
    uint64_t max_abs_ulp_f32 = 0;
    uint64_t max_abs_ulp_bytes = 0;
    size_t n_buffers_checked = 0;
    size_t n_buffers_diff = 0;
    size_t n_buffers_failed = 0;
    std::string first_diff_region;
    std::string first_fail_region;
    std::string max_bf16_region;
    std::string max_f32_region;
    std::string max_bytes_region;
    std::vector<NcBufferUlpStat> buffers;
    std::string detail;
    std::vector<std::string> buffer_lines;
};

inline NcSlotStateVerifyVerdict nc_verify_batch_state_ulp(const char* label,
                                                          const NcBatchStateRunResult& solo,
                                                          const NcBatchStateRunResult& multi,
                                                          uint64_t bf16_tol = kNcCheckBatchBf16MaxUlp,
                                                          uint64_t f32_tol = kNcCheckBatchF32MaxUlp) {
    NcSlotStateVerifyVerdict v;
    v.bf16_tol_ulp = bf16_tol;
    v.f32_tol_ulp = f32_tol;
    const std::string lbl = label ? label : "seq";

    // Strict bit-exact checks for tokens, cur_pos, mtp_loaded, mtp_pos, and checkpoints.
    v.tokens_exact = (solo.tokens == multi.tokens);
    if (!v.tokens_exact) {
        const size_t n = std::min(solo.tokens.size(), multi.tokens.size());
        for (size_t i = 0; i < n; ++i) {
            if (solo.tokens[i] != multi.tokens[i]) {
                v.first_diff_token_idx = static_cast<int>(i);
                break;
            }
        }
        if (v.first_diff_token_idx < 0) v.first_diff_token_idx = static_cast<int>(n);
    }
    v.pos_exact = (solo.state.cur_pos == multi.state.cur_pos);
    v.mtp_loaded_exact = (solo.state.mtp_loaded == multi.state.mtp_loaded);
    v.mtp_pos_exact = (!solo.state.mtp_loaded && !multi.state.mtp_loaded) ||
                      (solo.state.mtp_pos == multi.state.mtp_pos);

    v.ckpts_exact = (solo.state.checkpoints.size() == multi.state.checkpoints.size());
    if (v.ckpts_exact) {
        for (size_t i = 0; i < solo.state.checkpoints.size(); ++i) {
            const auto& a = solo.state.checkpoints[i];
            const auto& b = multi.state.checkpoints[i];
            if (a.pos != b.pos || a.mtp_pos != b.mtp_pos || a.tokens != b.tokens) {
                v.ckpts_exact = false;
                v.first_diff_ckpt_idx = static_cast<int>(i);
                break;
            }
        }
    } else {
        v.first_diff_ckpt_idx = static_cast<int>(
            std::min(solo.state.checkpoints.size(), multi.state.checkpoints.size()));
    }

    // Structural layout checks.
    v.state_layout_exact = true;
    auto record_layout_fail = [&](const char* region) {
        v.state_layout_exact = false;
        if (v.first_diff_region.empty()) v.first_diff_region = region;
        if (v.first_fail_region.empty()) v.first_fail_region = region;
    };
    if (solo.state.dsa.size() != multi.state.dsa.size()) {
        record_layout_fail("layout.dsa_layers");
    }
    if (solo.state.gdp.size() != multi.state.gdp.size()) {
        record_layout_fail("layout.gdp_layers");
    }
    if (solo.state.has_mtp_kv != multi.state.has_mtp_kv) {
        record_layout_fail("layout.mtp_kv");
    }

    auto compare_and_record = [&](const std::string& name,
                                  const std::vector<uint8_t>& sb,
                                  const std::vector<uint8_t>& mb,
                                  NcStateBufFormat fmt,
                                  size_t row_bytes) {
        NcBufferUlpStat st = nc_compare_buffer_ulp(name, sb, mb, fmt, row_bytes, bf16_tol, f32_tol);
        ++v.n_buffers_checked;
        if (st.n_diff_elems > 0 || st.size_mismatch || st.has_nonfinite) {
            ++v.n_buffers_diff;
            if (v.first_diff_region.empty()) {
                v.first_diff_region = nc_format_diff_region(
                    st.name, st.first_diff_elem, st.row_elems,
                    st.size_mismatch, st.solo_bytes, st.multi_bytes);
            }
        }
        if (!st.ok) {
            ++v.n_buffers_failed;
            if (v.first_fail_region.empty()) {
                v.first_fail_region = nc_format_diff_region(
                    st.name, st.first_over_tol_elem, st.row_elems,
                    st.size_mismatch, st.solo_bytes, st.multi_bytes);
            }
        }
        if (st.fmt == NcStateBufFormat::BF16) {
            if (st.max_abs_ulp > v.max_abs_ulp_bf16 ||
                (v.max_bf16_region.empty() && st.max_abs_ulp > 0)) {
                v.max_abs_ulp_bf16 = st.max_abs_ulp;
                v.max_bf16_region = st.name;
            }
        } else if (st.fmt == NcStateBufFormat::F32) {
            if (st.max_abs_ulp > v.max_abs_ulp_f32 ||
                (v.max_f32_region.empty() && st.max_abs_ulp > 0)) {
                v.max_abs_ulp_f32 = st.max_abs_ulp;
                v.max_f32_region = st.name;
            }
        } else {
            if (st.max_abs_ulp > v.max_abs_ulp_bytes ||
                (v.max_bytes_region.empty() && st.max_abs_ulp > 0)) {
                v.max_abs_ulp_bytes = st.max_abs_ulp;
                v.max_bytes_region = st.name;
            }
        }

        if (st.n_diff_elems > 0 || !st.ok) {
            std::ostringstream bs;
            bs << lbl << " buf=" << st.name
               << " fmt=" << nc_state_buf_format_name(st.fmt)
               << " max_abs_ulp=";
            if (st.has_nonfinite || st.size_mismatch) {
                bs << (st.has_nonfinite ? "NONFINITE" : "SIZE_MISMATCH");
            } else {
                bs << st.max_abs_ulp;
            }
            bs << "/" << st.tol_ulp
               << " diff=" << st.n_diff_elems << "/" << st.n_elems
               << " over_tol=" << st.n_over_tol
               << " first_diff_region=" << nc_format_diff_region(
                      st.name, st.first_diff_elem, st.row_elems,
                      st.size_mismatch, st.solo_bytes, st.multi_bytes);
            if (!st.ok) {
                bs << " status=FAIL";
            }
            v.buffer_lines.push_back(bs.str());
        }
        v.buffers.push_back(std::move(st));
    };

    const size_t n_dsa = std::min(solo.state.dsa.size(), multi.state.dsa.size());
    for (size_t i = 0; i < n_dsa; ++i) {
        const auto& sd = solo.state.dsa[i];
        const auto& md = multi.state.dsa[i];
        const NcStateBufFormat kv_fmt = (sd.kv_fmt == md.kv_fmt) ? sd.kv_fmt : NcStateBufFormat::BYTES;
        const size_t kv_rb = (sd.kv_row_bytes == md.kv_row_bytes) ? sd.kv_row_bytes : 0u;
        const size_t idx_rb = (sd.idx_row_bytes == md.idx_row_bytes) ? sd.idx_row_bytes : 0u;
        const std::string pfx = "dsa[" + std::to_string(i) + "]";
        compare_and_record(pfx + ".k", sd.k, md.k, kv_fmt, kv_rb);
        compare_and_record(pfx + ".v", sd.v, md.v, kv_fmt, kv_rb);
        compare_and_record(pfx + ".idx_k", sd.idx_k, md.idx_k, NcStateBufFormat::BF16, idx_rb);
    }

    const size_t n_gdp = std::min(solo.state.gdp.size(), multi.state.gdp.size());
    for (size_t i = 0; i < n_gdp; ++i) {
        const auto& sg = solo.state.gdp[i];
        const auto& mg = multi.state.gdp[i];
        const std::string pfx = "gdp[" + std::to_string(i) + "]";
        compare_and_record(pfx + ".q_conv", sg.q_conv, mg.q_conv, NcStateBufFormat::BF16, 0u);
        compare_and_record(pfx + ".k_conv", sg.k_conv, mg.k_conv, NcStateBufFormat::BF16, 0u);
        compare_and_record(pfx + ".v_conv", sg.v_conv, mg.v_conv, NcStateBufFormat::BF16, 0u);
        compare_and_record(pfx + ".ssm",    sg.ssm,    mg.ssm,    NcStateBufFormat::F32,  0u);
    }

    if (solo.state.has_mtp_kv && multi.state.has_mtp_kv) {
        const auto& sm = solo.state.mtp_kv;
        const auto& mm = multi.state.mtp_kv;
        const NcStateBufFormat kv_fmt = (sm.kv_fmt == mm.kv_fmt) ? sm.kv_fmt : NcStateBufFormat::BYTES;
        const size_t kv_rb = (sm.kv_row_bytes == mm.kv_row_bytes) ? sm.kv_row_bytes : 0u;
        const size_t idx_rb = (sm.idx_row_bytes == mm.idx_row_bytes) ? sm.idx_row_bytes : 0u;
        compare_and_record("mtp.k",     sm.k,     mm.k,     kv_fmt,                 kv_rb);
        compare_and_record("mtp.v",     sm.v,     mm.v,     kv_fmt,                 kv_rb);
        compare_and_record("mtp.idx_k", sm.idx_k, mm.idx_k, NcStateBufFormat::BF16, idx_rb);
    }

#ifdef STRATA_NEGCTL_NC_CHECK_BATCH_IGNORE_ULP
    v.buffers_ok = true;
#else
    v.buffers_ok = v.state_layout_exact && (v.n_buffers_failed == 0);
#endif
#ifdef STRATA_NEGCTL_NC_CHECK_BATCH_IGNORE_EXACT
    v.ok = v.buffers_ok;
#else
    v.ok = v.tokens_exact && v.pos_exact && v.mtp_loaded_exact && v.mtp_pos_exact &&
           v.ckpts_exact && v.state_layout_exact && v.buffers_ok;
#endif

    std::ostringstream oss;
    oss << lbl << ": " << (v.ok ? "PASS" : "FAIL")
        << " tokens=" << (v.tokens_exact ? "EXACT" : "DIFF")
        << "(" << multi.tokens.size() << "/" << solo.tokens.size() << ")"
        << " pos=" << multi.state.cur_pos << "/" << solo.state.cur_pos
        << " mtp_loaded=" << (multi.state.mtp_loaded ? 1 : 0) << "/" << (solo.state.mtp_loaded ? 1 : 0)
        << " mtp_pos=" << multi.state.mtp_pos << "/" << solo.state.mtp_pos
        << " ckpts=" << (v.ckpts_exact ? "EXACT" : "DIFF")
        << "(" << multi.state.checkpoints.size() << "/" << solo.state.checkpoints.size() << ")"
        << " buffers=" << (v.buffers_ok ? "PASS" : "FAIL")
        << "(" << (v.n_buffers_checked - v.n_buffers_failed) << "/" << v.n_buffers_checked << ")"
        << " bf16_max_ulp=";
    if (v.max_abs_ulp_bf16 == UINT64_MAX) oss << "INF";
    else oss << v.max_abs_ulp_bf16;
    oss << "/" << v.bf16_tol_ulp
        << "(" << (v.max_bf16_region.empty() ? "none" : v.max_bf16_region) << ")"
        << " f32_max_ulp=";
    if (v.max_abs_ulp_f32 == UINT64_MAX) oss << "INF";
    else oss << v.max_abs_ulp_f32;
    oss << "/" << v.f32_tol_ulp
        << "(" << (v.max_f32_region.empty() ? "none" : v.max_f32_region) << ")";
    if (v.max_abs_ulp_bytes > 0 || !v.max_bytes_region.empty()) {
        oss << " bytes_max_ulp=";
        if (v.max_abs_ulp_bytes == UINT64_MAX) oss << "INF";
        else oss << v.max_abs_ulp_bytes;
        oss << "/0(" << (v.max_bytes_region.empty() ? "none" : v.max_bytes_region) << ")";
    }
    oss << " first_diff_region=" << (v.first_diff_region.empty() ? "none" : v.first_diff_region);
    if (!v.first_fail_region.empty()) {
        oss << " first_fail_region=" << v.first_fail_region;
    }
    if (v.first_diff_token_idx >= 0) {
        oss << " first_diff_token_idx=" << v.first_diff_token_idx;
    }
    if (v.first_diff_ckpt_idx >= 0) {
        oss << " first_diff_ckpt_idx=" << v.first_diff_ckpt_idx;
    }
    v.detail = oss.str();
    return v;
}

// ---- Phase 1 sticky slot selection & HTTP JSON helpers ----
struct NcHttpSlotSnapshot {
    int id = 0;
    int n_ctx = 0;
    bool is_processing = false;
    int n_prompt_tokens = 0;
    int n_prompt_tokens_cache = 0;
    int n_prompt_tokens_processed = 0;
    int n_generated_tokens = 0;
    int kv_used = 0;
};

// Selects a slot for an incoming request (serialized under gen_mu in Phase 1):
// 1. Prefer the slot with the longest non-zero matching token prefix (if !has_images).
// 2. Otherwise prefer the least-recently-used slot (tie-breaking on lowest id).
inline int nc_select_sticky_slot(const std::vector<std::vector<int>>& slot_tokens,
                                 const std::vector<uint64_t>& slot_last_used,
                                 const int* prompt_ids,
                                 int prompt_len,
                                 bool has_images) {
    const int n = static_cast<int>(slot_tokens.size());
    if (n <= 1) return 0;
    if (!has_images && prompt_ids && prompt_len > 1) {
        const int max_match = prompt_len - 1;
        int best_slot = -1;
        int best_match = 0;
        for (int s = 0; s < n; ++s) {
            const auto& st = slot_tokens[static_cast<size_t>(s)];
            const int lim = std::min(static_cast<int>(st.size()), max_match);
            int m = 0;
            while (m < lim && st[static_cast<size_t>(m)] >= 0 &&
                   st[static_cast<size_t>(m)] == prompt_ids[m]) {
                ++m;
            }
            if (m > best_match) {
                best_match = m;
                best_slot = s;
            }
        }
        if (best_slot >= 0) return best_slot;
    }
    int lru = 0;
    uint64_t best_tick = (slot_last_used.empty() ? 0u : slot_last_used[0]);
    for (int s = 1; s < n; ++s) {
        const uint64_t t = (static_cast<size_t>(s) < slot_last_used.size()) ? slot_last_used[static_cast<size_t>(s)] : 0u;
        if (t < best_tick) {
            best_tick = t;
            lru = s;
        }
    }
    return lru;
}

// HTTP vision-path prompt accounting: image embeddings are forwarded directly into the KV/forward
// stream (with one terminating [IMG_END] token per image) and never appear in prompt_ids, so the
// reported prompt_tokens must add them on top of the encoded text prompt length.
// Planted negative control (compile-time only): -DSTRATA_NEGCTL_NC_HTTP_DROP_IMAGE_TOKENS
inline int nc_http_effective_prompt_tokens(int text_prompt_tokens, int image_embed_tokens, int image_count) {
#ifdef STRATA_NEGCTL_NC_HTTP_DROP_IMAGE_TOKENS
    (void)image_embed_tokens;
    (void)image_count;
    return text_prompt_tokens;
#else
    return text_prompt_tokens + std::max(0, image_embed_tokens) + std::max(0, image_count);
#endif
}

inline std::string nc_format_props_json(int max_ctx, int total_slots, const std::string& escaped_model_id) {
    const int eff_slots = std::max(1, total_slots);
    std::ostringstream oss;
    oss << "{\"default_generation_settings\":{\"n_ctx\":" << max_ctx
        << "},\"total_slots\":" << eff_slots
        << ",\"arch\":\"nemochonk\",\"model_path\":\"" << escaped_model_id << "\"}";
    return oss.str();
}

inline std::string nc_format_slots_json(const std::vector<NcHttpSlotSnapshot>& slots,
                                        const std::string& conv_cache_json) {
    std::ostringstream oss;
    oss << '[';
    for (size_t i = 0; i < slots.size(); ++i) {
        if (i > 0) oss << ',';
        const auto& s = slots[i];
        oss << "{\"id\":" << s.id
            << ",\"n_ctx\":" << s.n_ctx
            << ",\"is_processing\":" << (s.is_processing ? "true" : "false")
            << ",\"n_prompt_tokens\":" << std::max(s.kv_used, s.n_prompt_tokens)
            << ",\"n_prompt_tokens_cache\":" << s.n_prompt_tokens_cache
            << ",\"n_prompt_tokens_processed\":" << s.n_prompt_tokens_processed
            << ",\"n_generated_tokens\":" << s.n_generated_tokens
            << ",\"conversation_cache\":" << conv_cache_json
            << ",\"next_token\":[{\"n_decoded\":" << s.n_generated_tokens << "}]}";
    }
    oss << ']';
    return oss.str();
}

// ---- Phase 2 concurrent decode helpers (unbiased-halo:6ebafa) ----

// Per-slot CUDA/HIP graph segment key. Always encodes slot_id in high bits so slots NEVER share
// baked buffer addresses across graphs even if stored in a shared table.
inline uint64_t nc_make_segment_graph_key(int slot_id, int block_idx, int chunk,
                                          bool record_gdp_hist, bool dec_q8) {
#ifdef STRATA_NEGCTL_NC_GRAPH_KEY_NO_SLOT
    (void)slot_id;
    return static_cast<uint64_t>(static_cast<uint32_t>(block_idx) & 0xFFFFu) |
           (static_cast<uint64_t>(static_cast<uint32_t>(chunk) & 0xFFu) << 16) |
           (static_cast<uint64_t>(record_gdp_hist ? 1u : 0u) << 24) |
           (static_cast<uint64_t>(dec_q8 ? 1u : 0u) << 25);
#else
    return static_cast<uint64_t>(static_cast<uint32_t>(block_idx) & 0xFFFFu) |
           (static_cast<uint64_t>(static_cast<uint32_t>(chunk) & 0xFFu) << 16) |
           (static_cast<uint64_t>(record_gdp_hist ? 1u : 0u) << 24) |
           (static_cast<uint64_t>(dec_q8 ? 1u : 0u) << 25) |
           (static_cast<uint64_t>(static_cast<uint32_t>(slot_id)) << 28);
#endif
}

// Thread-safe concurrent slot allocator replacing global gen_mu in nc_http_server.hpp.
// Picks strictly among idle slots (longest non-zero matching prefix when !has_images, else LRU).
// Returns -1 when all slots are busy (HTTP layer responds 503 Service Unavailable).
class NcSlotAllocator {
public:
    explicit NcSlotAllocator(int total_slots)
        : total_slots_(std::max(1, total_slots)),
          busy_(static_cast<size_t>(std::max(1, total_slots)), 0),
          last_used_tick_(static_cast<size_t>(std::max(1, total_slots)), 0) {}

    NcSlotAllocator(const NcSlotAllocator&) = delete;
    NcSlotAllocator& operator=(const NcSlotAllocator&) = delete;

    int total_slots() const { return total_slots_; }

    // `tokens_of(sid)` is invoked ONLY while `sid` is idle under the allocator lock (except under
    // the planted race negctl), so callers can read idle slot active_tokens without racing running slots.
    template <typename TokensFn>
    int try_acquire(const int* prompt_ids, int prompt_len, bool has_images, TokensFn&& tokens_of) {
#ifndef STRATA_NEGCTL_NC_SLOT_ALLOC_RACE
        std::lock_guard<std::mutex> lk(mu_);
#endif
        int best_slot = -1;
        int best_match = 0;
        if (!has_images && prompt_ids && prompt_len > 1) {
            const int max_match = prompt_len - 1;
            for (int s = 0; s < total_slots_; ++s) {
                if (busy_[static_cast<size_t>(s)] != 0) continue;
                const auto& st = tokens_of(s);
                const int lim = std::min(static_cast<int>(st.size()), max_match);
                int m = 0;
                while (m < lim && st[static_cast<size_t>(m)] >= 0 &&
                       st[static_cast<size_t>(m)] == prompt_ids[m]) {
                    ++m;
                }
                if (m > best_match) {
                    best_match = m;
                    best_slot = s;
                }
            }
        }
        if (best_slot < 0) {
            uint64_t best_tick = UINT64_MAX;
            for (int s = 0; s < total_slots_; ++s) {
                if (busy_[static_cast<size_t>(s)] != 0) continue;
                const uint64_t t = last_used_tick_[static_cast<size_t>(s)];
                if (t < best_tick) {
                    best_tick = t;
                    best_slot = s;
                }
            }
        }
        if (best_slot < 0) return -1;
        busy_[static_cast<size_t>(best_slot)] = 1;
        last_used_tick_[static_cast<size_t>(best_slot)] = ++tick_;
        return best_slot;
    }

    int try_acquire(const std::vector<std::vector<int>>& slot_tokens,
                    const int* prompt_ids, int prompt_len, bool has_images) {
        static const std::vector<int> kEmpty;
        return try_acquire(prompt_ids, prompt_len, has_images, [&](int sid) -> const std::vector<int>& {
            if (sid >= 0 && static_cast<size_t>(sid) < slot_tokens.size()) {
                return slot_tokens[static_cast<size_t>(sid)];
            }
            return kEmpty;
        });
    }

    void release(int slot_id) {
#ifndef STRATA_NEGCTL_NC_SLOT_ALLOC_RACE
        std::lock_guard<std::mutex> lk(mu_);
#endif
        if (slot_id >= 0 && slot_id < total_slots_) {
            busy_[static_cast<size_t>(slot_id)] = 0;
        }
    }

    bool is_busy(int slot_id) const {
#ifndef STRATA_NEGCTL_NC_SLOT_ALLOC_RACE
        std::lock_guard<std::mutex> lk(mu_);
#endif
        if (slot_id < 0 || slot_id >= total_slots_) return false;
        return busy_[static_cast<size_t>(slot_id)] != 0;
    }

    int busy_count() const {
#ifndef STRATA_NEGCTL_NC_SLOT_ALLOC_RACE
        std::lock_guard<std::mutex> lk(mu_);
#endif
        int c = 0;
        for (int b : busy_) c += (b != 0) ? 1 : 0;
        return c;
    }

private:
    const int total_slots_;
    mutable std::mutex mu_;
    std::vector<int> busy_;
    std::vector<uint64_t> last_used_tick_;
    uint64_t tick_ = 0;
};

// Pure-host thread-safe expert LRU clock & promotion tracker (mirrors MoeLayerWeights atomics/mutex).
struct NcAtomicExpertLru {
    std::atomic<uint64_t> clock{0};
    mutable std::mutex mu;
    std::vector<uint64_t> slot_last_use;
    std::vector<int> pending_cands;
    std::vector<int> pending_slots;

    explicit NcAtomicExpertLru(int vram_slots = 0)
        : clock(1), slot_last_use(static_cast<size_t>(std::max(0, vram_slots)), 0) {}

    uint64_t touch_slot(int slot) {
        const uint64_t ts = clock.fetch_add(1, std::memory_order_relaxed) + 1;
        std::lock_guard<std::mutex> lk(mu);
        if (slot >= 0 && static_cast<size_t>(slot) < slot_last_use.size()) {
            slot_last_use[static_cast<size_t>(slot)] = ts;
        }
        return ts;
    }

    uint64_t read_slot_ts(int slot) const {
        std::lock_guard<std::mutex> lk(mu);
        if (slot >= 0 && static_cast<size_t>(slot) < slot_last_use.size()) {
            return slot_last_use[static_cast<size_t>(slot)];
        }
        return 0;
    }

    bool try_enqueue_promo(int expert_id, int victim_slot) {
        std::lock_guard<std::mutex> lk(mu);
        if (victim_slot < 0 || static_cast<size_t>(victim_slot) >= slot_last_use.size()) return false;
        for (int s : pending_slots) {
            if (s == victim_slot) return false;
        }
        pending_cands.push_back(expert_id);
        pending_slots.push_back(victim_slot);
        return true;
    }

    size_t drain_promos() {
        const uint64_t ts = clock.fetch_add(1, std::memory_order_relaxed) + 1;
        std::lock_guard<std::mutex> lk(mu);
        const size_t n = pending_slots.size();
        for (int sl : pending_slots) {
            if (sl >= 0 && static_cast<size_t>(sl) < slot_last_use.size()) {
                slot_last_use[static_cast<size_t>(sl)] = ts;
            }
        }
        pending_cands.clear();
        pending_slots.clear();
        return n;
    }
};

// Collect deduplicated non-null streams that must be fenced before overwriting an evicted MoE slot
// or freeing a retired planar escape buffer. Under STRATA_NEGCTL_NC_PROMO_NO_STREAM_FENCE, omits
// per-slot dec_ctxs streams (reproducing the R1 P0-1 race).
template <typename StreamT>
inline std::vector<StreamT> nc_collect_fence_streams(StreamT primary,
                                                     const std::vector<StreamT>& dec_streams,
                                                     bool include_copy = false,
                                                     StreamT copy_stream = nullptr,
                                                     bool include_compute = true) {
    std::vector<StreamT> out;
    auto add_unique = [&](StreamT s) {
        if (!s) return;
        for (StreamT existing : out) {
            if (existing == s) return;
        }
        out.push_back(s);
    };
    if (include_compute) {
        add_unique(primary);
#ifndef STRATA_NEGCTL_NC_PROMO_NO_STREAM_FENCE
        for (StreamT s : dec_streams) add_unique(s);
#else
        (void)dec_streams;
#endif
    }
    if (include_copy) add_unique(copy_stream);
    return out;
}

// Returns true iff it is safe to evict/commit a MoE slot on this GPU (no thread is mid-way between
// reading expert_to_slot/d_w*_esc_slots under lru_mu and launching its kernel, and no active stream
// is currently inside CUDA/HIP graph capture).
inline bool nc_can_start_moe_promo(uint32_t enqueue_in_flight, bool any_capturing) {
#ifdef STRATA_NEGCTL_NC_PROMO_NO_STREAM_FENCE
    (void)enqueue_in_flight;
    (void)any_capturing;
    return true;
#else
    return enqueue_in_flight == 0u && !any_capturing;
#endif
}

// Gate --elastic combined with --batch > 1 until elastic VMM resize synchronizes all live slots
// without mutating sibling prefix_kv/checkpoints or unmapping active expert pages (P0-3).
inline bool nc_validate_elastic_batch_combo(bool elastic, int batch_slots, std::string& err) {
#ifdef STRATA_NEGCTL_NC_ALLOW_ELASTIC_BATCH
    (void)elastic;
    (void)batch_slots;
    (void)err;
    return true;
#else
    if (elastic && batch_slots > 1) {
        err = "--elastic cannot be combined with --batch > 1 "
              "(VMM KV/expert resize races concurrent multi-slot decode); "
              "pass --batch 1 or disable --elastic";
        return false;
    }
    return true;
#endif
}

// Run work + telemetry refresh with LIFO guard ordering matching reuse_prefix (P0-2):
// lock MUST be declared before the telemetry guard so ~Guard() runs while conv_mu is still held.
template <typename WorkFn, typename RefreshFn>
inline void nc_run_conv_telem_scoped(std::mutex& conv_mu, bool should_lock, WorkFn&& work, RefreshFn&& refresh) {
    struct Guard {
        RefreshFn& fn;
        ~Guard() { fn(); }
    };
#ifdef STRATA_NEGCTL_NC_CONV_GUARD_ORDER
    Guard guard{refresh};
    std::unique_lock<std::mutex> lk(conv_mu, std::defer_lock);
    if (should_lock) lk.lock();
    work();
#else
    std::unique_lock<std::mutex> lk(conv_mu, std::defer_lock);
    if (should_lock) lk.lock();
    Guard guard{refresh};
    work();
#endif
}

// Build `check_n` distinct deterministic prompts for --check-batch N (supports arbitrary N >= 2).
inline std::vector<std::vector<int>> nc_make_check_batch_prompts(int check_n, int vocab_size, int max_ctx, int bos_id) {
    const int n = std::max(0, check_n);
    const int vocab = std::max(32, vocab_size);
    const int span = std::max(1, vocab - 200);
    const int len_cap = std::max(4, max_ctx - 32);
    std::vector<std::vector<int>> prompts;
    prompts.reserve(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        const int base = (k == 0) ? 17 : ((k == 1) ? 503 : (17 + k * 487));
        const int raw_len = 16 + ((k == 0) ? 0 : ((k == 1) ? 4 : ((k % 5) * 4 + (k / 5) * 2)));
        const int len = std::min(raw_len, len_cap);
        std::vector<int> s;
        s.reserve(static_cast<size_t>(len));
        s.push_back(bos_id);
        const int stride = 37 + (k % 7) * 2;
        for (int i = 1; i < len; ++i) {
            s.push_back(100 + ((base + i * stride) % span));
        }
        prompts.push_back(std::move(s));
    }
    return prompts;
}

// Single source of truth for whether forward_input_impl runs the post-trunk MTP KV catchup.
inline bool nc_should_update_mtp(bool has_token_ids, bool mtp_loaded, bool skip_mtp_update) {
    return has_token_ids && mtp_loaded && !skip_mtp_update;
}

// Single source of truth for whether nc_wide_read_rmsnorm fuses Q8_1 quantization of d_final_h
// into d_act_q8 for the lm_head projection. It is safe (and REQUIRED by step_mtp_impl verify's
// v_head_q8/v_short_q8 consumers) iff MTP KV catchup will NOT run immediately afterward and
// overwrite d_act_q8. Under STRATA_NEGCTL_NC_HEAD_Q8_IGNORE_SKIP_MTP, reproduces the Wave-5
// cc22bd bug where sl.skip_mtp_update replaced m.loaded=false without updating head_q8.
inline bool nc_should_prequant_head_q8(int chunk, bool is_last_chunk,
                                       bool has_token_ids, bool mtp_loaded,
                                       bool skip_mtp_update, bool head_is_kquant) {
#ifdef STRATA_NEGCTL_NC_HEAD_Q8_IGNORE_SKIP_MTP
    (void)skip_mtp_update;
    const bool mtp_update = has_token_ids && mtp_loaded;
#else
    const bool mtp_update = nc_should_update_mtp(has_token_ids, mtp_loaded, skip_mtp_update);
#endif
    return chunk <= 6 && is_last_chunk && !mtp_update && head_is_kquant;
}

// ---- Deterministic MoE W2 combine helpers for --check-batch (unbiased-halo:d0a57c) ----
// In normal production mode (deterministic == false), launches a single batched/grouped kernel
// for maximum throughput. In deterministic verification mode (--check-batch), dispatches one
// task or one expert-group at a time in canonical stream order so no two concurrent thread
// blocks ever atomicAdd into the same latent_accum[tok * L + row] element (k_moe_router_topk
// guarantees strictly distinct experts per token). Zero new device kernels, zero new env vars.
template <typename LaunchOneFn, typename LaunchAllFn>
inline void nc_dispatch_moe_ordered(int count, bool deterministic,
                                    LaunchOneFn&& launch_one,
                                    LaunchAllFn&& launch_all) {
    if (count <= 0) return;
#ifndef STRATA_NEGCTL_NC_DET_MOE_UNORDERED
    if (deterministic && count > 1) {
        for (int i = 0; i < count; ++i) {
            launch_one(i);
        }
        return;
    }
#else
    (void)deterministic;
    (void)launch_one;
#endif
    launch_all(count);
}

// Freeze MoE VRAM/peer/CPU residency while deterministic verification mode is active so solo
// and interleaved multi-slot phases never observe different tier partitions across slots.
inline int nc_effective_promote_thresh(int requested, bool deterministic) {
#ifdef STRATA_NEGCTL_NC_DET_MOE_UNORDERED
    (void)deterministic;
    return requested;
#else
    return deterministic ? 0 : requested;
#endif
}

// Planar MXFP4 grouped W2 split-K selection. In production (force_split_k_1 == false),
// chooses split_k in {1, 2, 4} to saturate CUs on low-group-count decode. In deterministic
// verification mode (force_split_k_1 == true), forces split_k = 1 so no concurrent blockIdx.z
// CTAs atomicAdd into the same latent_accum[tok * L + row] element even when n_groups == 1.
inline int nc_planar_grouped_split_k(int n_groups, int nb2, bool force_split_k_1 = false) {
#ifndef STRATA_NEGCTL_NC_DET_MOE_PLANAR_SPLIT_K
    if (force_split_k_1) return 1;
#else
    (void)force_split_k_1;
#endif
    if (n_groups <= 16 && nb2 >= 16) return 4;
    if (n_groups <= 32 && nb2 >= 8) return 2;
    return 1;
}

}  // namespace strata::nemochonk
