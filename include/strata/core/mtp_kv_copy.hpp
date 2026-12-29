// include/strata/core/mtp_kv_copy.hpp - pure-host layout, validation, and extent planner for direct D2D async MTP KV copy.
//
// UnbiasedHalo Card #4 (unbiased-halo:203db9): eliminate the residual host-staged conversation_kv_save/restore +
// cudaDeviceSynchronize() round trip for batch_mtp slots inside copy_to_slot() when STRATA_SLOT_COPY_DIRECT=1.
// Header-only, zero CUDA/HIP runtime dependencies, zero new STRATA_* env switches.
//
// Byte-exact contract: computes the exact same format id, page-aligned cell count, pool byte extents, and ring refill
// block range [ring_b0, ring_b1) as src/core/conversation_snapshot.cpp for include_index = false (the MTP draft layer
// has no indexer).  When both states reside in device memory (kv_mode == 0), the caller launches pure
// cudaMemcpyDeviceToDevice async copies on the destination drafter's stream, ordered via CUDA/HIP events (RAW + WAR)
// with zero host stalls; when either state uses device-mapped host pools (kv_mode != 0), cudaMemcpyDefault is selected
// and residency refresh runs on the destination drafter's stream (never the legacy null stream).
#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::core {

inline constexpr int kMtpKvQ4BlockSize = 32;
inline constexpr size_t kMtpKvQ4BlockBytes = 18;
inline constexpr int kMtpKvFormatF16 = 0;
inline constexpr int kMtpKvFormatInt8 = 1;
inline constexpr int kMtpKvFormatQ4 = 2;
inline constexpr int kMtpKvFormatHybrid = 3;
inline constexpr int kMtpKvFormatRotatedFlag = 16;

struct MtpKvCopyDesc {
    int64_t max_cells = 0;
    int64_t n_pages = 0;
    int64_t n_slots = 0;
    int kv_mode = 0;
    bool kv_q4 = false;
    bool kv_int8 = false;
    bool kv_hybrid = false;
    bool kv_rot = false;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t page_size = 0;
    bool has_host_pools = false;
    bool has_ring_pools = false;
    bool stream_map_matches = false;
    int64_t keep_cells = 0;  ///< Unchanged prefix token/cell watermark (floored to page_size; 0 = full copy).
    void* pools[4] = {};     ///< Authoritative pools (host.* when kv_mode != 0): {k, v, k_scale, v_scale}.
};

struct MtpKvCopyPlan {
    int format = 0;
    int64_t upto = 0;
    int64_t cells = 0;
    int64_t keep_cells = 0;
    int64_t ring_b0 = 0;
    int64_t ring_b1 = 0;
    std::array<size_t, 4> skip_bytes = {};
    std::array<size_t, 4> bytes = {};
    std::array<const void*, 4> src = {};
    std::array<void*, 4> dst = {};
    bool use_device_to_device = false;
    bool need_ring_restore = false;
    bool need_stream_reset = false;

    bool needs_copy() const {
        return bytes[0] != 0 || bytes[1] != 0 || bytes[2] != 0 || bytes[3] != 0;
    }
    bool needs_work() const {
        return needs_copy() || need_ring_restore || need_stream_reset;
    }
};

namespace mtp_kv_detail {

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_product_size(size_t& out, uint64_t a, uint64_t b, uint64_t c) {
    uint64_t ab = 0;
    uint64_t abc = 0;
    if (!checked_mul_u64(a, b, ab) || !checked_mul_u64(ab, c, abc)) return false;
    if (abc > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
    out = static_cast<size_t>(abc);
    return true;
}

inline bool ranges_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (na == 0 || nb == 0 || a == nullptr || b == nullptr) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a0 == b0) return true;
    if (a0 < b0) return (b0 - a0) < static_cast<uintptr_t>(na);
    return (a0 - b0) < static_cast<uintptr_t>(nb);
}

struct MtpKvSideLayout {
    int format = 0;
    int64_t cells = 0;
    std::array<size_t, 4> bytes = {};
};

inline void set_err(std::string* err, const char* msg) {
    if (err != nullptr) *err = msg;
}

inline bool compute_side_layout(const MtpKvCopyDesc& d, int64_t upto, MtpKvSideLayout& out, std::string* err) {
    if (d.page_size <= 0) {
        set_err(err, "mtp kv copy: invalid page size");
        return false;
    }
    if (upto < 0 || upto > d.max_cells || upto > std::numeric_limits<int64_t>::max() - (d.page_size - 1)) {
        set_err(err, "mtp kv copy: invalid K/V extent");
        return false;
    }
    if (d.kv_hybrid && (d.kv_mode == 2 || d.kv_q4 || d.kv_int8)) {
        set_err(err, "mtp kv copy: hybrid K8V4 cannot be a ring and needs distinct format flags");
        return false;
    }
    const bool int8_keys = d.kv_int8 || d.kv_hybrid;
    if (d.n_head_kv <= 0 || d.head_dim <= 0 || d.head_dim > INT32_MAX ||
        (d.kv_q4 && (d.head_dim % kMtpKvQ4BlockSize) != 0) ||
        (int8_keys && !d.kv_q4 && (d.head_dim % 64) != 0)) {
        set_err(err, "mtp kv copy: invalid K/V geometry");
        return false;
    }
    const int64_t cells = ((upto + d.page_size - 1) / d.page_size) * d.page_size;
    if (d.n_pages < 0 || cells / d.page_size > d.n_pages ||
        d.kv_mode < 0 || d.kv_mode > 2 || d.n_slots <= 0 ||
        (d.kv_mode == 0 && d.n_slots < d.n_pages) ||
        (d.kv_mode != 0 && !d.has_host_pools)) {
        set_err(err, "mtp kv copy: invalid K/V extent or missing authoritative host pool");
        return false;
    }
    if (d.kv_mode == 1 && !d.stream_map_matches) {
        set_err(err, "mtp kv copy: invalid streaming map");
        return false;
    }
    if (d.kv_mode == 2 && !d.has_ring_pools) {
        set_err(err, "mtp kv copy: invalid draft ring");
        return false;
    }
    const int base_fmt = d.kv_hybrid ? kMtpKvFormatHybrid
                                     : (d.kv_q4 ? kMtpKvFormatQ4 : (d.kv_int8 ? kMtpKvFormatInt8 : kMtpKvFormatF16));
    const int rotated = (d.kv_rot && !d.kv_q4 && !d.kv_hybrid) ? kMtpKvFormatRotatedFlag : 0;
    const uint64_t q4_per_head = static_cast<uint64_t>(d.head_dim / kMtpKvQ4BlockSize) * kMtpKvQ4BlockBytes;
    const uint64_t per = d.kv_q4 ? q4_per_head : static_cast<uint64_t>(d.head_dim) * (int8_keys ? 1u : 2u);
    const uint64_t scale_per = (int8_keys && !d.kv_q4) ? static_cast<uint64_t>(d.head_dim / 64) * 2u : 0u;

    size_t data = 0;
    size_t scales = 0;
    if (!checked_product_size(data, static_cast<uint64_t>(cells), static_cast<uint64_t>(d.n_head_kv), per) ||
        !checked_product_size(scales, static_cast<uint64_t>(cells), static_cast<uint64_t>(d.n_head_kv), scale_per)) {
        set_err(err, "mtp kv copy: K/V byte count overflow");
        return false;
    }
    size_t value_data = data;
    size_t value_scales = scales;
    if (d.kv_hybrid) {
        if (!checked_product_size(value_data, static_cast<uint64_t>(cells), static_cast<uint64_t>(d.n_head_kv),
                                  q4_per_head)) {
            set_err(err, "mtp kv copy: hybrid V byte count overflow");
            return false;
        }
        value_scales = 0;
    }
    out.format = base_fmt + rotated;
    out.cells = cells;
    out.bytes = {data, value_data, scales, value_scales};
    return true;
}

}  // namespace mtp_kv_detail

/// Validate and plan a byte-exact direct copy of MTP draft K/V prefix [0, upto) (include_index = false).
/// Leaves `out` unmodified on failure.
inline bool plan_mtp_kv_copy(const MtpKvCopyDesc& from, const MtpKvCopyDesc& to, int64_t upto,
                             MtpKvCopyPlan& out, std::string* err = nullptr) {
    mtp_kv_detail::MtpKvSideLayout lf{};
    mtp_kv_detail::MtpKvSideLayout lt{};
    if (!mtp_kv_detail::compute_side_layout(from, upto, lf, err) ||
        !mtp_kv_detail::compute_side_layout(to, upto, lt, err)) {
        return false;
    }
    if (from.n_head_kv != to.n_head_kv || from.head_dim != to.head_dim || from.page_size != to.page_size ||
        lf.format != lt.format || lf.cells != lt.cells || lf.bytes != lt.bytes) {
        mtp_kv_detail::set_err(err, "mtp kv copy: direct K/V copy between different layouts");
        return false;
    }
    if (from.keep_cells != to.keep_cells) {
        mtp_kv_detail::set_err(err, "mtp kv copy: mismatched keep_cells");
        return false;
    }
    if (from.keep_cells < 0 || from.keep_cells > upto) {
        mtp_kv_detail::set_err(err, "mtp kv copy: invalid keep_cells extent");
        return false;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (lf.bytes[i] == 0) continue;
        if (from.pools[i] == nullptr || to.pools[i] == nullptr) {
            mtp_kv_detail::set_err(err, "mtp kv copy: missing state buffer");
            return false;
        }
    }
    for (size_t i = 0; i < 4; ++i) {
        if (lf.bytes[i] == 0) continue;
        for (size_t j = 0; j < 4; ++j) {
            if (lf.bytes[j] == 0) continue;
            if (mtp_kv_detail::ranges_overlap(from.pools[i], lf.bytes[i], to.pools[j], lf.bytes[j])) {
                mtp_kv_detail::set_err(err, "mtp kv copy: overlapping source and destination buffers");
                return false;
            }
        }
    }

    const int64_t aligned_keep = (from.keep_cells / from.page_size) * from.page_size;
    MtpKvCopyPlan p{};
    p.format = lf.format;
    p.upto = upto;
    p.cells = lf.cells;
    p.keep_cells = aligned_keep;
    for (size_t i = 0; i < 4; ++i) {
        if (lf.bytes[i] == 0) continue;
        const size_t skip =
            lf.cells > 0 ? (lf.bytes[i] / static_cast<size_t>(lf.cells)) * static_cast<size_t>(aligned_keep) : 0;
        p.skip_bytes[i] = skip;
        p.bytes[i] = lf.bytes[i] - skip;
        if (p.bytes[i] == 0) continue;
        p.src[i] = static_cast<const uint8_t*>(from.pools[i]) + skip;
        p.dst[i] = static_cast<uint8_t*>(to.pools[i]) + skip;
    }
    p.use_device_to_device = (from.kv_mode == 0 && to.kv_mode == 0);
    p.need_stream_reset = (to.kv_mode == 1);
    p.need_ring_restore = (to.kv_mode == 2 && upto > 0);
    if (p.need_ring_restore) {
        p.ring_b1 = p.cells / to.page_size;
        p.ring_b0 = std::max<int64_t>(0, p.ring_b1 - to.n_slots);
    }
    out = p;
    return true;
}

}  // namespace strata::core
