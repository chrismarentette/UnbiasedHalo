// include/strata/kernels/exl3_wave32.hpp - gfx1151 (RDNA 3.5) Wave32 EXL3 decode/verify kernel contract and
// portable lane-fragment decode primitives (card 54aa90, workstream c; design: docs/EXL3_WAVE32_KERNEL.md).
//
// This file is deliberately isolated from the vendored EXL3 implementation (src/dsv41/vendor/exl3.cu and
// include/strata/dsv41/exl3.hpp): it adds a Wave32-specific entry point without editing vendor files. The
// portable half is header-only C++ shared by the host parity oracle (tests/kernels/exl3_wave32_parity.cpp)
// and the device kernels (src/kernels/exl3_wave32.cu), so the lane mapping and trellis state extraction are
// the same code on both sides.
//
// One 16x16 tile is one tail-biting K-bit trellis over 256 steps (exllamav3 format). Words are little-endian
// uint32, 8*K words per tile (4*k2 words where k2 = 2K; K integer 1..8 on the native Wave32 path).
// A 32-lane wave owns one 16x16 tile. Lane l decodes steps p = l*8 .. l*8+7 into four packed FP16x2 pairs:
//   f[0] = (row 2t+0, 2t+1) at column g        (steps 0,1)
//   f[1] = (row 2t+8, 2t+9) at column g        (steps 2,3)
//   f[2] = (row 2t+0, 2t+1) at column g+8      (steps 4,5)
//   f[3] = (row 2t+8, 2t+9) at column g+8      (steps 6,7)
// with g = lane >> 2 (0..7, output column within the tile) and t = lane & 3 (0..3, input row quartet).
// Reducing the four lanes with the same g (xor 1, xor 2) yields the 16 outputs of the tile.
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata/kernels/f16_bits.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#endif

namespace strata::kernels::exl3_w32 {

constexpr int kTile = 16;            // 16x16 EXL3 tile
constexpr int kWaveLanes = 32;       // gfx1151 wave width
constexpr int kStepsPerLane = 8;     // 256 / 32
constexpr int kBand = 128;           // 8 tiles = one Hadamard-128 output block
constexpr int kChunkInputs = 128;    // one input rotation block = 8 trellis slices
constexpr int kMaxVerifyT = 4;       // decode GEMV T=1; verify window T=2..4
constexpr int kAccSlices = 8;        // FP16x2 accumulators widen to F32 every 128 inputs
constexpr int kWarpsPerBlock = 8;    // 256 workitems, 8 Wave32 waves, 128 outputs per block
constexpr float kHad = 0.088388347648f;   // 1 / sqrt(128)
constexpr uint32_t kMul1Mult = 0x83DCD12Du;

/// One EXL3 matrix view for the Wave32 kernel. `k2` is the bitrate times two: integer K=1..8 is k2=2..16 even.
/// `ld` is the number of 16-column tiles in the backing matrix's row-slice (default 0 means n/16). `k` and `n`
/// must be multiples of 128 (a whole Hadamard band); the launcher rejects anything else with false + stderr.
struct Wave32Mat {
    const uint32_t* trellis = nullptr;   // [k/16][ld][4*k2] uint32 words, k2=2K
    const uint16_t* suh = nullptr;       // FP16 bits [k]
    const uint16_t* svh = nullptr;       // FP16 bits [n]
    int k = 0, n = 0;
    int k2 = 0;                          // 2*K; native Wave32 path takes even k2 in [2, 16]
    int cb = 2;                          // codebook: 0 3inst, 1 mcg, 2 mul1
    int ld = 0;                          // tiles per 16-row slice; 0 -> n/16
};

/// Trellis uint32 words in one tile at k2 (integer K=1..8 -> 8*K words = 4*k2).
inline int tile_words(int k2) { return 4 * k2; }

/// Bitrates the portable reference understands (exllamav3 1.6 half steps 3/5/7 included for format-b hooks).
inline bool k2_valid(int k2) { return (k2 >= 2 && k2 <= 16 && (k2 & 1) == 0) || k2 == 3 || k2 == 5 || k2 == 7; }

/// Pack v1 type rules: half steps 3/5/7 require the mul1 codebook (cb=2); cb 0/1 are integer K only.
inline bool cb_k2_valid(int cb, int k2) {
    if (cb < 0 || cb > 2 || !k2_valid(k2)) return false;
    if ((k2 & 1) != 0 && cb != 2) return false;
    return true;
}

/// The native Wave32 GPU kernel specialises integer K=1..8 (k2 even); odd half-step k2 is format-valid but
/// routes through the generic reference / a future kernel specialisation, not this native dispatch.
inline bool k2_native_wave32(int k2) { return k2 >= 2 && k2 <= 16 && (k2 & 1) == 0; }

inline bool supported_wave32(const Wave32Mat& m) {
    if (m.trellis == nullptr || m.suh == nullptr || m.svh == nullptr) return false;
    if (m.k <= 0 || m.n <= 0 || (m.k % kBand) != 0 || (m.n % kBand) != 0) return false;
    if (!k2_native_wave32(m.k2)) return false;
    if (!cb_k2_valid(m.cb, m.k2)) return false;
    const int ld = m.ld != 0 ? m.ld : m.n / kTile;
    if (ld < m.n / kTile) return false;
    return true;
}

inline Wave32Mat make_wave32_mat(const uint32_t* trellis, const uint16_t* suh, const uint16_t* svh, int k, int n,
                                 int k2, int cb = 2, int ld = 0) {
    Wave32Mat m;
    m.trellis = trellis;
    m.suh = suh;
    m.svh = svh;
    m.k = k;
    m.n = n;
    m.k2 = k2;
    m.cb = cb;
    m.ld = ld;
    return m;
}

// ---------------------------------------------------------------- interface hook (b): pack v1 expert blob layout
// Canonical contract reference (unmerged workstream b branch feat/dd955f-exl3-packfmt @17a5f2805):
// docs/EXL3_PACK_FORMAT.md §3.2, §5, §8.1 and src/core/exl3_pack.cpp parse_exl3_type_id (canonical mask 0xE37F;
// high byte must equal 0xE3 and bits 7/10/11/12 are rejected). Reconcile when dd955f merges.
// One expert blob holds gate, up and down matrix blobs; gate/up share n_embd -> n_ff geometry and `gu_type`;
// down is transposed (n_ff -> n_embd) with its own `d_type` (independent k2 and cb, mixed-rate v8). Matrix blob
// layout is suh fp16[k] at 0, svh fp16[n] at 2k, trellis uint32[k/16][n/16][4*k2] at 2*(k+n).
// Type tag: 0xE300 | (cb << 5) | k2. Padding between gate/up is zero bytes to 64-byte alignment.
constexpr uint16_t kPackTypeBase = 0xE300;
constexpr uint16_t kPackTypeMask = 0xE37F;   // base | (cb<<5) | k2 bits; rejects 0x1C80 noncanonical bits

inline uint16_t pack_exl3_type_id(int cb, int k2) {
    if (!cb_k2_valid(cb, k2)) return 0;
    return static_cast<uint16_t>(kPackTypeBase | (cb << 5) | k2);
}

inline bool parse_pack_exl3_type(uint16_t type_id, int& cb, int& k2) {
    if ((type_id & 0xFF00u) != kPackTypeBase) return false;       // canonical packfmt: high byte == 0xE3
    if ((type_id & ~kPackTypeMask) != 0) return false;            // rejects bit7 / bits10-12 (0x1C80)
    if ((type_id & kPackTypeBase) != kPackTypeBase) return false;
    const int c = (type_id >> 5) & 3;
    const int k = type_id & 0x1F;
    if (!cb_k2_valid(c, k)) return false;
    cb = c;
    k2 = k;
    return true;
}

inline size_t pack_matrix_bytes(int k, int n, int k2) {
    if (k <= 0 || n <= 0 || (k % kTile) != 0 || (n % kTile) != 0 || !k2_valid(k2)) return 0;
    return static_cast<size_t>(2) * k + static_cast<size_t>(2) * n +
           static_cast<size_t>(k / kTile) * static_cast<size_t>(n / kTile) * static_cast<size_t>(16 * k2);
}

inline size_t pack_align64(size_t v) { return (v + 63u) & ~static_cast<size_t>(63u); }

/// One pack-v1 expert blob record (record.offset points at this blob; record.blob_bytes is its exact size).
struct PackedExpertHook {
    const uint8_t* blob = nullptr;
    size_t blob_bytes = 0;
    int n_embd = 0, n_ff = 0;
    uint16_t gu_type = 0;   // type tag shared by gate and up
    uint16_t d_type = 0;    // independent down type tag
};

/// Zero-copy views of the three matrices in a pack-v1 expert blob.
struct PackedExpertMats {
    Wave32Mat gate, up, down;
    size_t gate_off = 0, up_off = 0, down_off = 0;
    bool layout_ok = false;      // offsets/bounds/type tags/dims valid for the pack v1 contract
    bool native_ok = false;      // all three matrices are accepted by the native Wave32 dispatch
};

inline Wave32Mat pack_matrix_view(const uint8_t* base, int k, int n, int cb, int k2) {
    Wave32Mat m;
    m.suh = reinterpret_cast<const uint16_t*>(base);
    m.svh = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(2) * k);
    m.trellis = reinterpret_cast<const uint32_t*>(base + static_cast<size_t>(2) * (k + n));
    m.k = k;
    m.n = n;
    m.k2 = k2;
    m.cb = cb;
    m.ld = 0;   // full matrix row-slice: n/16
    return m;
}

/// Resolve gate(0)/up(1)/down(2) views from a pack v1 expert blob. `layout_ok` validates the exact blob size,
/// 64-byte padded gate/up offsets, transposed down geometry and type tags; `native_ok` additionally requires
/// integer k2 (1..8) and supported_wave32 on all three views. Half-step k2 is representable (layout_ok true,
/// native_ok false) without losing the seam.
inline PackedExpertMats packed_expert_mats(const PackedExpertHook& h) {
    PackedExpertMats out;
    if (h.blob == nullptr || h.blob_bytes == 0 || h.n_embd <= 0 || h.n_ff <= 0) return out;
    if ((h.n_embd % kBand) != 0 || (h.n_ff % kBand) != 0) return out;
    int gcb = 0, gk2 = 0, dcb = 0, dk2 = 0;
    if (!parse_pack_exl3_type(h.gu_type, gcb, gk2)) return out;
    if (!parse_pack_exl3_type(h.d_type, dcb, dk2)) return out;
    const size_t gate_bytes = pack_matrix_bytes(h.n_embd, h.n_ff, gk2);
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = pack_matrix_bytes(h.n_ff, h.n_embd, dk2);
    if (gate_bytes == 0 || down_bytes == 0) return out;
    const size_t gate_off = 0;
    const size_t up_off = pack_align64(gate_bytes);
    const size_t down_off = up_off + pack_align64(up_bytes);
    if (h.blob_bytes != down_off + down_bytes) return out;
    out.gate_off = gate_off;
    out.up_off = up_off;
    out.down_off = down_off;
    out.gate = pack_matrix_view(h.blob + gate_off, h.n_embd, h.n_ff, gcb, gk2);
    out.up = pack_matrix_view(h.blob + up_off, h.n_embd, h.n_ff, gcb, gk2);
    out.down = pack_matrix_view(h.blob + down_off, h.n_ff, h.n_embd, dcb, dk2);
    out.layout_ok = true;
    out.native_ok = supported_wave32(out.gate) && supported_wave32(out.up) && supported_wave32(out.down);
    return out;
}

// ---------------------------------------------------------------- portable arithmetic (host + device)
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_EXL3_W32_HD __host__ __device__
#else
#define STRATA_EXL3_W32_HD
#endif

/// (lo << 32 | hi) >> shift, low 32 bits - the funnel shift the trellis windows use.
STRATA_EXL3_W32_HD inline uint32_t funnel32(uint32_t lo, uint32_t hi, int shift) {
    return static_cast<uint32_t>((((static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi)) >> shift));
}

STRATA_EXL3_W32_HD inline uint32_t mul1_bytesum(uint32_t state) {
    const uint32_t x = state * kMul1Mult;
    return (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
}

STRATA_EXL3_W32_HD inline uint16_t f16_add_bits(uint16_t a, uint16_t b) {
    return strata::kernels::f16_from_f32(strata::kernels::f32_from_f16(a) +
                                         strata::kernels::f32_from_f16(b));
}

// FP16 fused multiply-add, RNE, as __hfma2 on device. The exact double product/sum is rounded once via f32->f16;
// the host parity test checks a 64-bit FNV-1a digest over all 65,536 mul1 codebook entries against the bootstrap
// numpy oracle (tools/exl3_ref.py), pinned in tests/kernels/exl3_wave32_parity.cpp.
STRATA_EXL3_W32_HD inline uint16_t f16_fma_bits(uint16_t a, uint16_t b, uint16_t c) {
    const double v = static_cast<double>(strata::kernels::f32_from_f16(a)) *
                         static_cast<double>(strata::kernels::f32_from_f16(b)) +
                     static_cast<double>(strata::kernels::f32_from_f16(c));
    return strata::kernels::f16_from_f32(static_cast<float>(v));
}

/// Decode one pair of states (s0 low half, s1 high half of the packed FP16x2) with codebook `cb`.
STRATA_EXL3_W32_HD inline void decode_pair_bits(int cb, uint32_t s0, uint32_t s1, uint16_t& o0, uint16_t& o1) {
    if (cb == 2) {
        const uint32_t a = 0x6400u + mul1_bytesum(s0);
        const uint32_t b = 0x6400u + mul1_bytesum(s1);
        o0 = f16_fma_bits(static_cast<uint16_t>(a), 0x1eee, 0xc931);
        o1 = f16_fma_bits(static_cast<uint16_t>(b), 0x1eee, 0xc931);
    } else {
        uint32_t x0 = cb == 1 ? s0 * 0xCBAC1FEDu : s0 * 89226354u + 64248484u;
        uint32_t x1 = cb == 1 ? s1 * 0xCBAC1FEDu : s1 * 89226354u + 64248484u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        o0 = f16_add_bits(static_cast<uint16_t>(x0), static_cast<uint16_t>(x0 >> 16));
        o1 = f16_add_bits(static_cast<uint16_t>(x1), static_cast<uint16_t>(x1 >> 16));
    }
}

/// Step p's 16-bit trellis state in a tile of k2*4 uint32 words (generic, all valid k2 including half steps).
STRATA_EXL3_W32_HD inline uint16_t tile_step_state(const uint32_t* w, int k2, int step) {
    const int nw = tile_words(k2);
    int e;
    if ((k2 & 1) == 0) {
        e = (step + 1) * (k2 / 2);
    } else {
        const int ka = k2 / 2;
        e = ((step + 1) / 2) * k2 + ((step % 2) == 0 ? ka : 0);
    }
    const int hi = (e - 1) / 32;
    int lo = hi - 1;
    while (lo < 0) lo += nw;
    const int hiw = hi % nw;
    const int shift = (hiw + 1) * 32 - e;
    return static_cast<uint16_t>(funnel32(w[lo % nw], w[hiw], shift) & 0xffffu);
}

// Optimised state extraction for integer K=1..8 (same math as the vendored exl3.cu frag8, spelled out here so the
// device Wave32 kernel and the host lane model share one definition). `w` points at the whole tile (8*K words).
template <int K, int G>
STRATA_EXL3_W32_HD inline void states_group(const uint32_t* w, int p, uint32_t* s) {
    constexpr int NW = 8 * K;
    const int b0 = (p + 257) * K - 16;
    const int b2 = b0 + (G - 1) * K + 16;
    const int i0 = b0 >> 5;
    const int i2 = (b2 - 1) >> 5;
    const int s2 = ((i2 + 1) << 5) - b2;
    const uint32_t a = w[i0 % NW];
    const uint32_t b = w[i2 % NW];
#pragma unroll
    for (int j = 0; j < G; ++j) s[G - 1 - j] = funnel32(a, b, s2 + j * K);
}

STRATA_EXL3_W32_HD inline void states4_local(uint32_t a, uint32_t b, uint32_t (&s)[8]) {
    const uint32_t x = funnel32(a, b, 20);
    s[0] = x >> 8;
    s[1] = x >> 4;
    s[2] = x;
    s[3] = b >> 16;
    s[4] = b >> 12;
    s[5] = b >> 8;
    s[6] = b >> 4;
    s[7] = b;
}

template <int K>
STRATA_EXL3_W32_HD inline void lane_states_full(const uint32_t* w, int lane, uint32_t (&s)[8]) {
    const int p = lane * 8;
    if constexpr (K == 4) {
        states4_local(w[(lane + 31) & 31], w[lane], s);
    } else if constexpr (K == 1 || K == 2) {
        constexpr int NW = 8 * K;
        constexpr int per = 32 / (8 * K);
        const int i1 = lane / per;
        const int i0 = (i1 + NW - 1) % NW;
        const uint32_t b = funnel32(w[i0], w[i1], (per - 1 - lane % per) * 8 * K);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = b >> ((7 - j) * K);
    } else if constexpr (K == 3) {
        constexpr int NW = 24;
        const int b1 = (p + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        const int i0 = b0 >> 5;
        const int i2 = (b2 - 1) >> 5;
        const int s2 = ((i2 + 1) << 5) - b2;
        const uint32_t a = w[i0 % NW];
        const uint32_t b = w[i2 % NW];
        const uint32_t hi = funnel32(a, b, s2);
        const uint32_t lo = funnel32(a, b, s2 + 12);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[7 - j] = hi >> (3 * j);
            s[3 - j] = lo >> (3 * j);
        }
    } else if constexpr (K == 7) {
#pragma unroll
        for (int g = 0; g < 4; ++g) states_group<K, 2>(w, p + 2 * g, s + 2 * g);
    } else {   // 5, 6, 8
        states_group<K, 4>(w, p, s);
        states_group<K, 4>(w, p + 4, s + 4);
    }
}

/// Decode a lane's 8 steps from the full 16x16 tile words into four packed FP16x2 values (portable).
template <int K, int CB>
STRATA_EXL3_W32_HD inline void lane_frag_full(const uint32_t* w, int lane, uint32_t (&f)[4]) {
    uint32_t s[8];
    lane_states_full<K>(w, lane, s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t lo = 0, hi = 0;
        decode_pair_bits(CB, s[2 * i] & 0xffffu, s[2 * i + 1] & 0xffffu, lo, hi);
        f[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

/// Generic half-step capable lane decode (reference / future odd-k2 dispatch).
STRATA_EXL3_W32_HD inline void lane_frag_generic(int k2, int cb, const uint32_t* w, int lane, uint32_t (&f)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t s0 = tile_step_state(w, k2, lane * 8 + 2 * i);
        const uint32_t s1 = tile_step_state(w, k2, lane * 8 + 2 * i + 1);
        uint16_t lo = 0, hi = 0;
        decode_pair_bits(cb, s0, s1, lo, hi);
        f[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

/// The (row, column) within the 16x16 tile of step j of lane l (0 <= j < 8).
inline void lane_step_rowcol(int lane, int j, int& r, int& c) {
    r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
    c = (lane >> 2) + 8 * ((j >> 2) & 1);
}

// ---------------------------------------------------------------- device launcher contract (GPU builds only)
#if defined(__CUDACC__) || defined(__HIPCC__)
struct Wave32Args {
    Wave32Mat m;
    const float* x = nullptr;          // [T][x_stride] F32 inputs (used when xhat == nullptr)
    int x_stride = 0;
    const uint16_t* xhat = nullptr;    // optional pre-rotated H(x*suh) FP16 bits [T][xhat_stride] (prompt hook e)
    int xhat_stride = 0;
    const float* bias = nullptr;       // optional [n]
    float* y = nullptr;                // [T][y_stride]
    int y_stride = 0;
    int T = 1;                         // 1 = decode, 2..4 = verify window
    float alpha = 1.0f;
};

/// Prompt-path hook (e): decode W' (no Hadamard) to FP16 bits [k][n], row-major (dst[r * dst_stride + c]).
struct Wave32ReconstructArgs {
    Wave32Mat m;
    uint16_t* dst = nullptr;
    int dst_stride = 0;
};

/// Decode (T=1) or verify (T=2..4): y[t] = alpha * (H(H(x[t]*suh) W') * svh) + bias.
/// Returns false (and writes a diagnostic to stderr) for an unsupported shape/k2/cb or T outside 1..4.
bool launch_wave32_gemv(const Wave32Args& a, cudaStream_t stream = nullptr);

/// Verify-window alias: same kernel with T required in 2..4.
inline bool launch_wave32_verify(const Wave32Args& a, cudaStream_t stream = nullptr) {
    Wave32Args v = a;
    if (v.T < 2 || v.T > kMaxVerifyT) return false;
    return launch_wave32_gemv(v, stream);
}

/// Prompt-path hook (e): decode the inner W' values (no rotations/scales) into FP16 bits [k][n].
bool launch_wave32_reconstruct_inner(const Wave32ReconstructArgs& a, cudaStream_t stream = nullptr);

#endif  // __CUDACC__ || __HIPCC__

}  // namespace strata::kernels::exl3_w32
