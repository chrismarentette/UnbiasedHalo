// include/strata/kernels/gdn_pairing.hpp - Q/K <-> V head pairing for GatedDeltaNet.
//
// GGUF (llama.cpp convert_hf_to_gguf.py reorders value heads): tiled `head % h_k` (kGdnPairGrouped = false).
// HF checkpoint order (`repeat_interleave`): grouped `head / (h_v / h_k)` (kGdnPairGrouped = true via -DSTRATA_GDN_PAIR_GROUPED).
// Selected at compile time with zero inner-loop runtime branching.
#pragma once

namespace strata::kernels {

#if defined(STRATA_GDN_PAIR_GROUPED)
inline constexpr bool kGdnPairGrouped = true;
#else
inline constexpr bool kGdnPairGrouped = false;
#endif

__host__ __device__ __forceinline__ int gdn_qh(int head, int h_k, int h_v) {
    if constexpr (kGdnPairGrouped) {
        return head / (h_v / h_k);
    } else {
        return head % h_k;
    }
}

__host__ __device__ __forceinline__ int gdn_vh(int qh, int hh, int h_k, int h_v) {
    if constexpr (kGdnPairGrouped) {
        return qh * (h_v / h_k) + hh;
    } else {
        return qh + hh * h_k;
    }
}

}  // namespace strata::kernels

#define STRATA_GDN_QH(head, h_k, h_v) ::strata::kernels::gdn_qh((head), (h_k), (h_v))
#define STRATA_GDN_VH(qh, hh, h_k, h_v) ::strata::kernels::gdn_vh((qh), (hh), (h_k), (h_v))
