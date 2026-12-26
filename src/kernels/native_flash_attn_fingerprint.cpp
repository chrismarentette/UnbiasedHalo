// src/kernels/native_flash_attn_fingerprint.cpp - deterministic output fingerprint for the native short-step
// FlashAttention adapter (Pillar 3 id:654ec7 register-pressure pass gate).
//
// `attend` (native_flash_attn.cu) has no reference-kernel parity harness: its bit-exactness contract is "the pinned
// arithmetic order" (explicit __fmaf_rn/__fmul_rn first-addition contraction). Bare-metal edits to that kernel are
// therefore gated byte-exact against a fingerprint: this tool drives the PUBLIC adapter entry
// (native_flash_attn_short_step) with a fixed synthetic dataset over a width sweep (valid steps 1..256 plus one
// invalid step exercising the NaN/status path, with and without the optional mask), and prints an FNV-1a-64 digest of
// every step's raw output bytes plus the status word. Two builds print identical lines if and only if the device code
// is byte-identical on this sweep.
//
// Usage: native_flash_attn_fingerprint [--selftest]   (the sweep is fixed; the flag is CTest-convention only)
#include "strata/kernels/native_flash_attn.hpp"
#include "strata/kernels/qsa.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace k = strata::kernels;
namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
struct Fnv {
    uint64_t h = 0xcbf29ce484222325ull;
    void add(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    }
};
// deterministic float/half patterns: no NaN/Inf, wide exponent+mantissa coverage.
uint16_t half_bits(uint64_t x) {
    uint64_t s = x & 0x8000, e = 0x380 | ((x >> 4) & 0x3f), m = (x >> 10) & 0x3ff;
    return static_cast<uint16_t>(s | (e << 6) | m);
}
uint64_t mix(uint64_t z) {   // splitmix64
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
}  // namespace
int main(int argc, char** argv) {
    (void) argc; (void) argv;   // fixed sweep
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t capacity = 264;   // >= 256, exercises padded_length 256 with slack
    const int64_t nh = 24, hd = 256, kvh = 2;
    std::vector<float> hq((size_t) nh * hd);
    std::vector<uint16_t> hk((size_t) capacity * 2 * hd), hv((size_t) capacity * 2 * hd), hmask(256);
    for (size_t i = 0; i < hq.size(); ++i) {
        const uint32_t bits = (uint32_t) (mix(i) >> 32);
        // exponents 0.5..2 -> |value| in [~0.3, ~4], finite
        const uint32_t f = (bits & 0x807fffffu) | (126u << 23);
        float v; std::memcpy(&v, &f, 4);
        hq[i] = v;
    }
    for (size_t i = 0; i < hk.size(); ++i) { hk[i] = half_bits(mix(0x10000000ull + i)); hv[i] = half_bits(mix(0x20000000ull + i)); }
    for (size_t i = 0; i < hmask.size(); ++i) hmask[i] = half_bits(mix(0x30000000ull + i));
    float* dq = nullptr; uint16_t* dk = nullptr; uint16_t* dv = nullptr; uint16_t* dm = nullptr;
    float* dout = nullptr; int32_t* dstep = nullptr; int32_t* dstatus = nullptr;
    ck(cudaMalloc(&dq, hq.size() * 4), "cudaMalloc q");
    ck(cudaMalloc(&dk, hk.size() * 2), "cudaMalloc k");
    ck(cudaMalloc(&dv, hv.size() * 2), "cudaMalloc v");
    ck(cudaMalloc(&dm, hmask.size() * 2), "cudaMalloc mask");
    ck(cudaMalloc(&dout, (size_t) nh * hd * 4), "cudaMalloc out");
    ck(cudaMalloc(&dstep, k::kStepCount * 4), "cudaMalloc step");
    ck(cudaMalloc(&dstatus, 4), "cudaMalloc status");
    ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "cpy q");
    ck(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), "cpy k");
    ck(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), "cpy v");
    ck(cudaMemcpy(dm, hmask.data(), hmask.size() * 2, cudaMemcpyHostToDevice), "cpy mask");
    std::vector<int32_t> hstep(k::kStepCount, 0);
    cudaStream_t stream = nullptr;   // the adapter mandates a nonnull explicit stream
    ck(cudaStreamCreate(&stream), "stream");   // legacy-compatible: orders against the default-stream memcpys
    Fnv total;
    std::printf("native_flash_attn_fingerprint capacity=%lld nh=%lld hd=%lld\n", (long long) capacity,
                (long long) nh, (long long) hd);
    for (int pass = 0; pass < 2; ++pass) {   // pass 0: mask=nullptr (the engine path); pass 1: mask set
        for (int width = 1; width <= 256; width += (width < 8 ? 1 : 3)) {
            for (int valid = 1; valid >= 0; --valid) {
                const int32_t w = valid ? width : 0;   // width 0 fails the step validity gate
                hstep[k::kStepPos] = w - 1;
                hstep[k::kStepNKv] = w;
                hstep[k::kStepNBid] = w / 4;
                hstep[k::kStepWidth] = w;
                ck(cudaMemcpy(dstep, hstep.data(), k::kStepCount * 4, cudaMemcpyHostToDevice), "cpy step");
                try {
                    k::native_flash_attn_short_step(dq, dk, dv, dstep, capacity, 256, s, dout, dstatus,
                                                    pass ? dm : nullptr, (void*) stream);
                } catch (const std::exception& e) { std::fprintf(stderr, "adapter: %s\n", e.what()); return 2; }
                ck(cudaStreamSynchronize(stream), "sync");
                std::vector<float> out((size_t) nh * hd);
                ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "cpy out");
                int32_t status = -1;
                ck(cudaMemcpy(&status, dstatus, 4, cudaMemcpyDeviceToHost), "cpy status");
                Fnv one; one.add(out.data(), out.size() * 4);
                total.add(out.data(), out.size() * 4);
                total.add(&status, 4);
                uint32_t bits = 0; std::memcpy(&bits, &out[0], 4);
                std::printf("mask=%d width=%3d valid=%d status=%d fnv=%016llx out0=%08x\n", pass, width, valid,
                            status, (unsigned long long) one.h, bits);
            }
        }
    }
    std::printf("TOTAL fnv=%016llx\n", (unsigned long long) total.h);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dm); cudaFree(dout); cudaFree(dstep); cudaFree(dstatus);
    return 0;
}
