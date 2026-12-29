// include/strata/core/batch_fused_commit.hpp - Pure-host helper for batch g_qfuse() GDN q8_1 slice
// offset calculation. Zero CUDA/HIP dependencies, zero new STRATA_* switches.
#pragma once

#include <cstddef>

namespace strata::core {

/// Compute the byte offset into `xq_` for a slot group starting at token `first_tok`
/// within a window whose batch slice starts at `tb`.
/// Each q8_1 block covers 32 FP32 elements and occupies 36 bytes (2B scale + 2B sum + 32B quants).
inline size_t gdn_qfuse_q8_1_offset_bytes(int first_tok, int tb, size_t zv) noexcept {
    if (first_tok < tb || (zv & 31u) != 0) return 0;
    return static_cast<size_t>(first_tok - tb) * (zv / 32u) * 36u;
}

}  // namespace strata::core
