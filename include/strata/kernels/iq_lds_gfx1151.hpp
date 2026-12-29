#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::iq_lds {

/// Maximum LDS / shared memory budget per workgroup on gfx1151 (64 KiB).
constexpr std::size_t kLdsMaxBytes = 65536;

/// Overflow-safe exact LDS fit check: dynamic + static <= 65536 bytes.
constexpr bool lds_fits(std::size_t dynamic_bytes, std::size_t static_bytes) noexcept {
#if defined(STRATA_NEGCTL_IGNORE_STATIC)
    (void) static_bytes;
    return dynamic_bytes <= kLdsMaxBytes;
#else
    return static_bytes <= kLdsMaxBytes && dynamic_bytes <= (kLdsMaxBytes - static_bytes);
#endif
}

/// Exact gfx1151 gcnArchName match (allows optional ":feature..." suffix).
constexpr bool is_gfx1151_arch_name(const char* arch) noexcept {
    if (!arch) return false;
    return arch[0] == 'g' && arch[1] == 'f' && arch[2] == 'x' &&
           arch[3] == '1' && arch[4] == '1' && arch[5] == '5' && arch[6] == '1' &&
           (arch[7] == '\0' || arch[7] == ':');
}

/// Wave32 butterfly XOR reduction across 32 lanes (offsets 16, 8, 4, 2, 1).
inline float wave32_butterfly_sum(const float lanes[32]) noexcept {
    float buf[32];
    for (int i = 0; i < 32; ++i) buf[i] = lanes[i];
    for (int o = 16; o > 0; o >>= 1) {
        float next[32];
        for (int i = 0; i < 32; ++i) {
            next[i] = buf[i] + buf[i ^ o];
        }
        for (int i = 0; i < 32; ++i) buf[i] = next[i];
    }
    return buf[0];
}

/// Wave32 strided accumulation across ALL k in [0, count), then butterfly XOR reduction.
/// When STRATA_NEGCTL_DROP_HALF is defined, stride 64 intentionally drops lanes 32..63.
inline float wave32_strided_reduce(const float* values, int count) noexcept {
    float lanes[32];
#if defined(STRATA_NEGCTL_DROP_HALF)
    constexpr int kStride = 64;
#else
    constexpr int kStride = 32;
#endif
    for (int lane = 0; lane < 32; ++lane) {
        float s = 0.0f;
        for (int k = lane; k < count; k += kStride) {
            s += values[k];
        }
        lanes[lane] = s;
    }
    return wave32_butterfly_sum(lanes);
}

}  // namespace strata::kernels::iq_lds
