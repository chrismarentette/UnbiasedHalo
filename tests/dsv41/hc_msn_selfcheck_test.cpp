// tests/dsv41/hc_msn_selfcheck_test.cpp - low-footprint GPU unit harness for the DS4_HC_MSN self-check contract
// (unbiased-halo:99c337).  No model weights, no full engine load: allocates a few hundred KB of synthetic device
// buffers and runs hc_mix + hc_split_pre_norm (reference) vs hc_msn (fused) for hc=4, T=1 and T=kWin, dim=256/512,
// q8 off/on, checking every output buffer bit-for-bit with all outputs pre-filled 0xA5.
//
// Run on node2 in a bounded window (node2-run.py --mode script ...): `ds4_hc_msn_gpu_test`.
// Exit 0 = PASS, non-zero = mismatch/error.
#include "ds4_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::ds4;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "hc_msn_gpu_test: GPU error %s at %s:%d\n", cudaGetErrorString(e_),       \
                         __FILE__, __LINE__);                                                              \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

constexpr uint8_t kFill = 0xA5;

struct Bufs {
    int T = 1, D = 0;
    bool q8 = false;
    size_t hcdim = 0, n_mix = 0, n_qd = 0;
    float *h = nullptr, *fn = nullptr, *mix = nullptr, *scale = nullptr, *base = nullptr, *w = nullptr;
    float *r_mx = nullptr, *r_pre = nullptr, *r_post = nullptr, *r_comb = nullptr, *r_pc = nullptr, *r_x = nullptr,
          *r_qd = nullptr;
    float *f_mx = nullptr, *f_pre = nullptr, *f_post = nullptr, *f_comb = nullptr, *f_pc = nullptr, *f_x = nullptr,
          *f_qd = nullptr;
    int8_t *r_q = nullptr, *f_q = nullptr;
    unsigned* cnt = nullptr;
    cudaStream_t st = nullptr;
    std::vector<void*> allocs;

    ~Bufs() { cleanup(); }
    void cleanup() {
        if (st != nullptr) {
            (void) cudaStreamDestroy(st);
            st = nullptr;
        }
        for (void* p : allocs) (void) cudaFree(p);
        allocs.clear();
    }
    template <class Tp>
    void alloc(Tp*& p, size_t n) {
        void* q = nullptr;
        CK(cudaMalloc(&q, std::max<size_t>(1, n) * sizeof(Tp)));
        allocs.push_back(q);
        p = (Tp*) q;
    }
};

void fill_rand(std::vector<float>& v, uint32_t seed, float amp) {
    uint32_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = ((float) ((int32_t) (s >> 8) - (1 << 23)) / (float) (1 << 23)) * amp;
    }
}

template <class Tp>
void up(Tp* dst, const std::vector<Tp>& src, cudaStream_t st) {
    CK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(Tp), cudaMemcpyHostToDevice, st));
}

void fill_dev(void* p, size_t bytes, cudaStream_t st) { CK(cudaMemsetAsync(p, kFill, bytes, st)); }

template <class Tp>
void compare_section(const char* name, const Tp* ra, const Tp* fa, size_t n, std::string& err) {
    std::vector<uint8_t> hr(n * sizeof(Tp)), hf(n * sizeof(Tp));
    CK(cudaMemcpy(hr.data(), ra, hr.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hf.data(), fa, hf.size(), cudaMemcpyDeviceToHost));
    if (std::memcmp(hr.data(), hf.data(), hr.size()) != 0) {
        if (err.empty()) err = std::string("hc_msn_check mismatch in ") + name;
    }
}

std::string run_one(int D, int T, bool q8) {
    const int H = 4, S = 3;
    const int n_mix = (2 + H) * H;
    const size_t hcdim = (size_t) H * D;
    Bufs B;
    B.T = T;
    B.D = D;
    B.q8 = q8;
    B.hcdim = hcdim;
    B.n_mix = (size_t) n_mix;
    B.n_qd = (size_t) T * (D / 32);
    CK(cudaStreamCreate(&B.st));

    std::vector<float> h_h((size_t) T * hcdim), h_fn((size_t) n_mix * hcdim), h_mix((size_t) T * 8),
        h_sc(3, 0.25f), h_ba(32), h_w(D);
    fill_rand(h_h, 0x67890u + (uint32_t) T, 1.3f);
    fill_rand(h_fn, 0x78901u + (uint32_t) D, 0.1f);
    fill_rand(h_mix, 0x89012u + (uint32_t) T, 0.7f);
    fill_rand(h_ba, 0x90123u, 0.2f);
    fill_rand(h_w, 0xA0123u, 1.0f);

    B.alloc(B.h, h_h.size());
    B.alloc(B.fn, h_fn.size());
    B.alloc(B.mix, h_mix.size());
    B.alloc(B.scale, h_sc.size());
    B.alloc(B.base, h_ba.size());
    B.alloc(B.w, h_w.size());
    B.alloc(B.cnt, (size_t) kWin);
    B.alloc(B.r_mx, (size_t) T * 32);
    B.alloc(B.f_mx, (size_t) T * 32);
    B.alloc(B.r_pre, (size_t) T * 8);
    B.alloc(B.f_pre, (size_t) T * 8);
    B.alloc(B.r_post, (size_t) T * 8);
    B.alloc(B.f_post, (size_t) T * 8);
    B.alloc(B.r_comb, (size_t) T * 64);
    B.alloc(B.f_comb, (size_t) T * 64);
    B.alloc(B.r_pc, (size_t) T * 8);
    B.alloc(B.f_pc, (size_t) T * 8);
    B.alloc(B.r_x, (size_t) T * D);
    B.alloc(B.f_x, (size_t) T * D);
    if (q8) {
        B.alloc(B.r_q, (size_t) T * D);
        B.alloc(B.f_q, (size_t) T * D);
        B.alloc(B.r_qd, (size_t) T * (D / 32));
        B.alloc(B.f_qd, (size_t) T * (D / 32));
    }

    up(B.h, h_h, B.st);
    up(B.fn, h_fn, B.st);
    up(B.mix, h_mix, B.st);
    up(B.scale, h_sc, B.st);
    up(B.base, h_ba, B.st);
    up(B.w, h_w, B.st);

    // The exact fill contract fixed in hc_msn_check_one: EVERY output buffer is pre-filled 0xA5, so the unused
    // tails of post[4..7] and comb[16..63] compare equal instead of leaking cudaMalloc dirt.
    CK(cudaMemsetAsync(B.r_mx, 0, (size_t) T * 32 * 4, B.st));
    CK(cudaMemsetAsync(B.f_mx, 0, (size_t) T * 32 * 4, B.st));
    fill_dev(B.r_pre, (size_t) T * 8 * 4, B.st);
    fill_dev(B.f_pre, (size_t) T * 8 * 4, B.st);
    fill_dev(B.r_post, (size_t) T * 8 * 4, B.st);
    fill_dev(B.r_comb, (size_t) T * 64 * 4, B.st);
#ifdef STRATA_NEGCTL_DS4_HC_MSN_GPU_NOFILL
    // Planted node2 negctl: give the fused allocation a different dirty tail (models the old unfilled check).
    // The full-buffer bitwise compare MUST fail (exit 1); a PASS here means the check is vacuous.
    CK(cudaMemsetAsync(B.f_post, 0x5A, (size_t) T * 8 * 4, B.st));
    CK(cudaMemsetAsync(B.f_comb, 0x5A, (size_t) T * 64 * 4, B.st));
#else
    fill_dev(B.f_post, (size_t) T * 8 * 4, B.st);
    fill_dev(B.f_comb, (size_t) T * 64 * 4, B.st);
#endif
    fill_dev(B.r_pc, (size_t) T * 8 * 4, B.st);
    fill_dev(B.f_pc, (size_t) T * 8 * 4, B.st);
    fill_dev(B.r_x, (size_t) T * D * 4, B.st);
    fill_dev(B.f_x, (size_t) T * D * 4, B.st);
    if (q8) {
        fill_dev(B.r_q, (size_t) T * D, B.st);
        fill_dev(B.f_q, (size_t) T * D, B.st);
        fill_dev(B.r_qd, (size_t) T * (D / 32) * 4, B.st);
        fill_dev(B.f_qd, (size_t) T * (D / 32) * 4, B.st);
    }
    CK(cudaMemsetAsync(B.cnt, 0, (size_t) kWin * sizeof(unsigned), B.st));

    // Reference: hc_mix + hc_split_pre_norm (unfused / fused-split reference).
    hc_mix(B.h, B.fn, (int) hcdim, n_mix, T, 1e-6f, B.r_mx, B.st);
    HcFuse rf;
    rf.mixes = B.r_mx;
    rf.scale = B.scale;
    rf.base = B.base;
    rf.hc = H;
    rf.iters = S;
    rf.hc_eps = 1e-6f;
    rf.pre = B.r_pre;
    rf.post = B.r_post;
    rf.comb = B.r_comb;
    rf.pre_copy = B.r_pc;
    rf.h = B.h;
    rf.mix = B.mix;
    rf.w = B.w;
    rf.dim = D;
    rf.eps = 1e-6f;
    rf.x = B.r_x;
    rf.q = q8 ? B.r_q : nullptr;
    rf.qd = q8 ? B.r_qd : nullptr;
    hc_split_pre_norm(rf, B.st, T);

    // Fused: hc_msn (run twice to also check the per-token counter resets to 0 between launches, as the selfcheck does).
    HcMsn ma;
    ma.fn = B.fn;
    ma.n_mix = n_mix;
    ma.mix_eps = 1e-6f;
    ma.cnt = B.cnt;
    ma.f = rf;
    ma.f.mixes = B.f_mx;
    ma.f.pre = B.f_pre;
    ma.f.post = B.f_post;
    ma.f.comb = B.f_comb;
    ma.f.pre_copy = B.f_pc;
    ma.f.x = B.f_x;
    ma.f.q = q8 ? B.f_q : nullptr;
    ma.f.qd = q8 ? B.f_qd : nullptr;
    hc_msn(ma, B.st, T);
    hc_msn(ma, B.st, T);
    CK(cudaStreamSynchronize(B.st));

    std::vector<unsigned> cnt(kWin, 99u);
    CK(cudaMemcpy(cnt.data(), B.cnt, (size_t) kWin * sizeof(unsigned), cudaMemcpyDeviceToHost));
    for (int t = 0; t < kWin; ++t)
        if (cnt[(size_t) t] != 0u) return "hc_msn_check cnt[" + std::to_string(t) + "] not reset to 0";

    std::string err;
    compare_section("mixes", B.r_mx, B.f_mx, (size_t) T * 32, err);
    compare_section("pre", B.r_pre, B.f_pre, (size_t) T * 8, err);
    compare_section("post", B.r_post, B.f_post, (size_t) T * 8, err);
    compare_section("comb", B.r_comb, B.f_comb, (size_t) T * 64, err);
    compare_section("pre_copy", B.r_pc, B.f_pc, (size_t) T * 8, err);
    compare_section("x", B.r_x, B.f_x, (size_t) T * D, err);
    if (q8) {
        compare_section("q", B.r_q, B.f_q, (size_t) T * D, err);
        compare_section("qd", B.r_qd, B.f_qd, (size_t) T * (D / 32), err);
    }
    return err;
}

} // namespace

int main() {
    int failures = 0;
    for (int D : {256, 512}) {
        for (int T : {1, kWin}) {
            for (bool q8 : {false, true}) {
                const std::string err = run_one(D, T, q8);
                if (!err.empty()) {
                    std::fprintf(stderr, "FAIL D=%d T=%d q8=%d: %s\n", D, T, (int) q8, err.c_str());
                    ++failures;
                } else {
                    std::printf("PASS D=%d T=%d q8=%d\n", D, T, (int) q8);
                }
            }
        }
    }
    if (failures != 0) {
        std::fprintf(stderr, "ds4_hc_msn_gpu_test: FAILED (%d cases)\n", failures);
        return 1;
    }
    std::printf("ds4_hc_msn_gpu_test: PASS\n");
    return 0;
}
