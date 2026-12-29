// include/strata/core/mtp_dense_pack_plan.hpp - unbiased-halo:183b72: the PURE HOST planning pass behind the
// MTP drafter's dense Q8_0 packed copies.
//
// `native_q8_0_packed_register` (src/kernels/cuda/native_mmvq.cu) answers every registered matrix's
// `native_q8_0_mmvq` GEMVs from a lossless qs / d plane copy that is bitwise equal to the unpacked GGUF-layout
// kernel (see include/strata/kernels/native_mmvq.hpp, the STRATA_Q8_PACKED comment). src/core/mtp.cpp's dense
// projections (`MtpDrafter::q8` / `wq` out of the one `dense_` blob) never registered, so the drafter's decode
// GEMVs stayed on the unpacked path even though STRATA_Q8_PACKED=1 is the fleet default (src/core/arch_defaults.cpp).
//
// This header decides WHICH of those tensors to repack BEFORE any CUDA is touched: no CUDA/HIP runtime
// dependency, pure C++20, so the host CTest (tests/core/mtp_dense_pack_plan_test.cpp) compiles and runs it
// directly with zero shadow copies. It reuses the existing STRATA_Q8_PACKED switch read (no new env name;
// `switches.h` closed world); the caller passes `packed_enabled` in, keeping the switch read where it lives.
//
// Two planted negative controls (compile-time, tests only - never defined in an engine build) prove the
// guards have teeth; tests/core/mtp_dense_pack_plan_test.cpp must go RED when either is defined:
//   -DSTRATA_NEGCTL_MTP_Q4_BYPASS  breaks the --mtp-q4 suppression guard
//   -DSTRATA_NEGCTL_MTP_ELIG_BYPASS breaks the shape-eligibility guard
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core {

/// One rt/dense.txt row as src/core/mtp.cpp parses it (`MtpDrafter::Tensor`: name kind rows cols off bytes).
/// GGML order: `rows` is n_out (weight row count), `cols` is n_in (the contiguous reduction dimension).
struct MtpDenseRow {
    std::string name;
    std::string kind;   // "q8_0", "f32" or "bf16" (dense.txt)
    int64_t rows = 0;   // n_out
    int64_t cols = 0;   // n_in
    uint64_t off = 0;   // byte offset of the tensor's payload inside dense.bin
    uint64_t bytes = 0; // its declared payload size
};

/// One dense tensor planned for load-time host repack (`native_q8_0_pack_host`), upload and
/// `native_q8_0_packed_register` under the device pointer `dense_ + src_off` that `MtpDrafter::wq` returns.
struct MtpDensePackItem {
    std::string name;
    uint64_t src_off = 0;       // the tensor's offset in dense.bin / the dense_ blob
    uint64_t packed_bytes = 0;  // the packed copy's size: identical to the Q8_0 payload, 34 bytes per 32 values
    int n_in = 0;
    int n_out = 0;
};

/// The MTP dense tensors this repacks. Exactly the drafter's Q8_0 GEMVs whose pointers reach `native_mmvq`
/// and stay valid for the prompt path, with the shapes the persistent packed kernel serves; the K/V pair
/// (n_out = NKV * HD = 512 at every shipped geometry) is not eligible anyway and stays on `native_mmvq_pair`,
/// and the shared expert's projections are out of this card's scope. Names are the real dense.txt names
/// (tools/mtp_rt.py, src/core/mtp.cpp's wq() calls).
inline constexpr std::string_view kMtpDensePackAllowlist[] = {
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.o_proj.weight",
};

inline constexpr bool mtp_dense_pack_allowlisted(std::string_view name) noexcept {
    for (const std::string_view a : kMtpDensePackAllowlist)
        if (a == name) return true;
    return false;
}

/// The packed persistent kernel's shape window, mirrored EXACTLY from `native_q8_0_packed_eligible`
/// (src/kernels/cuda/native_mmvq.cu): `n_in / 32 >= 2 * WARPS * WARP / 8` with WARPS = 4, WARP = 32 (so 32
/// blocks, NOT 64), `n_in <= Q8P_PERSIST_MAX_IN = 4096`, `n_out >= 2048`. If those constants move there,
/// move these (the host test pins the boundaries on both sides).
inline constexpr int64_t kMtpDensePackMinBlocks = 2 * 4 * 32 / 8;   // 32 quantization blocks: n_in >= 1024
inline constexpr int64_t kMtpDensePackMaxIn = 4096;                 // Q8P_PERSIST_MAX_IN
inline constexpr int64_t kMtpDensePackMinOut = 2048;

/// The mirror of `strata::kernels::native_q8_0_packed_eligible` without the CUDA translation unit.
inline constexpr bool mtp_dense_pack_eligible(int64_t n_in, int64_t n_out) noexcept {
#if defined(STRATA_NEGCTL_MTP_ELIG_BYPASS)
    (void) n_in;
    (void) n_out;
    return true;   // PLANTED NEGATIVE CONTROL: never define this macro outside the gate build
#else
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= kMtpDensePackMinBlocks && n_in <= kMtpDensePackMaxIn &&
           n_out >= kMtpDensePackMinOut;
#endif
}

/// The packed copy's bytes: qs plane (n_in * n_out int8) then the d plane (n_in / 32 fp16) - the same
/// 34 bytes per 32 values as the Q8_0 payload (`native_mmvq_weight_bytes(8, n_in, n_out)`), the same
/// (n_in / 32) truncation the dense.txt payload arithmetic uses so the row's declared bytes cross-check.
inline constexpr uint64_t mtp_dense_q8_packed_bytes(int64_t n_in, int64_t n_out) noexcept {
    if (n_in <= 0 || n_out <= 0 || n_out > INT64_MAX / 34 / (n_in / 32 + 1)) return 0;   // overflow guard
    return (uint64_t) (n_in / 32) * (uint64_t) n_out * 34ull;
}

/// Decide the repack plan for one dense.txt table. Suppresses everything when the switch is off or
/// --mtp-q4 is active (Q4_0 copies in dense4_ replace the Q8_0 reads through wq(), so registering the
/// Q8_0 pointers would repack bytes no GEMV reads), non-q8_0 kinds, ineligible shapes, rows whose
/// declared bytes disagree with the Q8_0 payload, and slices that do not sit inside the blob.
/// A duplicated name keeps its FIRST row only, matching `MtpDrafter::q8()`'s first-match lookup, so
/// exactly one registration exists per key. Order follows the table.
inline std::vector<MtpDensePackItem> plan_mtp_dense_packed(const std::vector<MtpDenseRow>& rows,
                                                           uint64_t blob_bytes, bool packed_enabled,
                                                           bool mtp_q4_active) {
    std::vector<MtpDensePackItem> plan;
#if defined(STRATA_NEGCTL_MTP_Q4_BYPASS)
    const bool q4_active = false;   // PLANTED NEGATIVE CONTROL: never define this macro outside the gate build
    (void) mtp_q4_active;
#else
    const bool q4_active = mtp_q4_active;
#endif
    if (!packed_enabled || q4_active) return plan;
    for (const MtpDenseRow& t : rows) {
        if (!mtp_dense_pack_allowlisted(t.name)) continue;
        if (t.kind != "q8_0") continue;
        if (t.rows <= 0 || t.rows > INT32_MAX || t.cols <= 0 || t.cols > INT32_MAX) continue;
        if (!mtp_dense_pack_eligible(t.cols, t.rows)) continue;
        const uint64_t bytes = mtp_dense_q8_packed_bytes(t.cols, t.rows);
        if (bytes == 0 || bytes != t.bytes) continue;                        // a row that is not a clean Q8_0 tensor
        if (t.off > blob_bytes || bytes > blob_bytes - t.off) continue;      // out-of-bounds slice: rejected
        bool duplicate = false;
        for (const MtpDensePackItem& p : plan)
            if (p.name == t.name) { duplicate = true; break; }
        if (duplicate) continue;                                             // first row wins (q8()'s lookup)
        plan.push_back({t.name, t.off, bytes, (int) t.cols, (int) t.rows});
    }
    return plan;
}

}  // namespace strata::core
