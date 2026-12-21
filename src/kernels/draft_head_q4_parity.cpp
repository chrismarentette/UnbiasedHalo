// src/kernels/draft_head_q4_parity.cpp - the fused planar-Q4_0 draft head (GEMV + top-16 + merge) against a host
// reference (GPU, synthetic, no model).  The reference does NOT re-implement the kernel: it re-derives the exact
// integer dot product from the SAME activation bytes the kernel quantized (read back from the scratch), from the
// SAME repacked planar head, in FP64.  The test therefore pins: (a) the planar repack byte-exactly, (b) the
// activation quantizer against its published formula, (c) the greedy pick (ties: lower row), (d) the top
// probability with the full softmax denominator, and (e) the CTA plumbing - empty-CTA sentinels, per-CTA
// maxima, the per-CTA top-16 order, the vocabulary remap, planted winners at chunk boundaries, and an
// all-ties head that must answer row 0 with probability 1/n_rows.
//
// The float comparisons carry the accumulation-order margin they need: values are relative 1e-5 of the row
// scale, argmax is only asserted when the FP64 top-two gap clears the noise floor (seeds that fail the margin
// are regenerated), the probability against `1e-4 + 1e-3 * ref` (the kernel accumulates with `__expf`).
#include "strata/kernels/draft_head_q4.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace sk = strata::kernels;

namespace {

int failures = 0;
void fail(const char* what, long long got, long long want) {
    ++failures;
    std::printf("FAIL: %s got=%lld want=%lld\n", what, got, want);
}
void failf(const char* what, double got, double want) {
    ++failures;
    std::printf("FAIL: %s got=%.9g want=%.9g rel=%.3g\n", what, got, want, std::fabs(got - want) / (std::fabs(want) + 1e-30));
}
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

uint64_t rs = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return (uint32_t) (rs >> 32);
}
float rnd_x() { return ((float) (rnd() & 0xFFFFu) / 32768.0f) * 2.0f - 1.0f; }

void* dalloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) { std::printf("SETUP ERROR: cudaMalloc %zu\n", bytes); std::exit(2); }
    return p;
}
void* dalloc0(size_t bytes) {
    void* p = dalloc(bytes);
    if (cudaMemset(p, 0, bytes) != cudaSuccess) { std::exit(2); }
    return p;
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { std::exit(2); }
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { std::exit(2); }
}

size_t a256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Builds `n_rows` interleaved Q4_0 rows: scale bits keep the exponent below 0x1F (never inf/NaN).
std::vector<uint8_t> make_rows(int n_in, int64_t n_rows) {
    const size_t nb = (size_t) (n_in / 32), row = nb * 18;
    std::vector<uint8_t> v((size_t) n_rows * row);
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) (rnd() & 0xFFu);
    for (int64_t r = 0; r < n_rows; ++r)
        for (size_t b = 0; b < nb; ++b) {
            const uint16_t s = (uint16_t) (0x2C00u + rnd() % 0x1200u);   // fp16 ~[0.028, 2.98]
            v[(size_t) r * row + b * 18 + 0] = (uint8_t) (s & 0xFFu);
            v[(size_t) r * row + b * 18 + 1] = (uint8_t) (s >> 8);
        }
    return v;
}

std::vector<uint8_t> expected_planar(const std::vector<uint8_t>& rows, int n_in, int64_t n_rows) {
    const size_t nb = (size_t) (n_in / 32), row = nb * 18;
    const size_t codes = a256((size_t) n_rows * nb * 16u);
    std::vector<uint8_t> p(codes + a256((size_t) n_rows * nb * 2u), 0u);
    for (int64_t r = 0; r < n_rows; ++r)
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rows.data() + (size_t) r * row + b * 18;
            std::memcpy(p.data() + ((size_t) r * nb + b) * 16, blk + 2, 16);
            std::memcpy(p.data() + codes + ((size_t) r * nb + b) * 2, blk, 2);
        }
    return p;
}

float f16(uint16_t bits) {
    const uint32_t e = (bits >> 10) & 0x1Fu;
    check(e != 0u && e != 0x1Fu, "fixture scales stay normal fp16");
    const uint32_t f = (uint32_t) (bits & 0x8000u) << 16 | (e + 112u) << 23 | (bits & 0x3FFu) << 13;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

struct Ref {
    std::vector<double> logits;
    int64_t argmax = 0;
    double top = 0.0, second = -1e300, denom = 0.0;
};

Ref reference(const std::vector<uint8_t>& planar, const int8_t* xq, const float* xd, const int32_t* xs, int n_in,
              int64_t n_rows, float scale) {
    const size_t nb = (size_t) (n_in / 32);
    const size_t codes = a256((size_t) n_rows * nb * 16u);
    const uint8_t* sc = planar.data() + codes;
    Ref ref;
    ref.top = ref.second = -INFINITY;
    ref.logits.resize((size_t) n_rows);
    for (int64_t r = 0; r < n_rows; ++r) {
        double acc = 0.0;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* c = planar.data() + ((size_t) r * nb + b) * 16;
            const int8_t* x = xq + b * 32;
            int64_t s = xs[b];
            for (int i = 0; i < 16; ++i) {
                s += (int64_t) x[i] * (int32_t) (c[i] & 15u);
                s += (int64_t) x[i + 16] * (int32_t) (c[i] >> 4);
            }
            uint16_t bits;
            std::memcpy(&bits, sc + ((size_t) r * nb + b) * 2, 2);
            acc += (double) f16(bits) * (double) xd[b] * (double) s;
        }
        const double v = acc * (double) scale;
        ref.logits[(size_t) r] = v;
        if (v > ref.top) { ref.second = ref.top; ref.top = v; ref.argmax = r; }
        else if (v > ref.second) ref.second = v;
    }
    for (double v : ref.logits) ref.denom += std::exp(v - ref.top);
    return ref;
}

struct Case {
    int n_in;
    int64_t n_rows;
    float scale = 1.0f;
    bool act_exact = true;
};

void run_case(const Case& c) {
    char tag[128];
    std::snprintf(tag, sizeof(tag), "n_in %4d rows %6lld scale %.1f", c.n_in, (long long) c.n_rows, (double) c.scale);
    std::vector<uint8_t> rows = make_rows(c.n_in, c.n_rows);
    std::vector<uint8_t> want = expected_planar(rows, c.n_in, c.n_rows);
    std::vector<float> x((size_t) c.n_in);
    for (auto& v : x) v = rnd_x();
    const int sm = [] {
        static int s = [] { int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0); return v; }();
        return s;
    }();
    const int nbk = sk::q4_fused_n_blocks(c.n_rows, sm);
    const size_t act_b = sk::q4_fused_act_bytes(c.n_in);
    std::vector<uint8_t> planar(want.size()), act(act_b);
    std::vector<float> cval((size_t) nbk * sk::kQ4FusedTopK);
    std::vector<int32_t> cidx((size_t) nbk * sk::kQ4FusedTopK);
    std::vector<float> bsum((size_t) nbk);
    void* d_rows = dalloc(rows.size());
    void* d_x = dalloc(x.size() * sizeof(float));
    void* d_planar = dalloc0(planar.size());
    void* d_act = dalloc0(act_b);
    float* d_cval = (float*) dalloc(cval.size() * sizeof(float));
    int32_t* d_cidx = (int32_t*) dalloc(cidx.size() * sizeof(int32_t));
    float* d_bsum = (float*) dalloc(bsum.size() * sizeof(float));
    int32_t* d_out = (int32_t*) dalloc(4);
    float* d_prob = (float*) dalloc(4);
    h2d(d_rows, rows.data(), rows.size());
    h2d(d_x, x.data(), x.size() * sizeof(float));
    sk::q4_fused_pack(d_rows, c.n_in, c.n_rows, d_planar, nullptr);
    d2h(planar.data(), d_planar, planar.size());
    check(planar == want, (std::string(tag) + ": planar repack is byte-exact").c_str());
    sk::q4_fused_gemv_topk(d_planar, (const float*) d_x, d_act, d_cval, d_cidx, d_bsum, c.n_in, c.n_rows, nbk,
                           c.scale, nullptr);
    d2h(act.data(), d_act, act_b);
    d2h(cval.data(), d_cval, cval.size() * sizeof(float));
    d2h(cidx.data(), d_cidx, cidx.size() * sizeof(int32_t));
    d2h(bsum.data(), d_bsum, bsum.size() * sizeof(float));
    const size_t nb = (size_t) (c.n_in / 32);
    int8_t* xq = (int8_t*) act.data();
    float* xd = (float*) (act.data() + a256((size_t) c.n_in));
    int32_t* xs = (int32_t*) (act.data() + a256((size_t) c.n_in) + a256(nb * sizeof(float)));
    if (c.act_exact) {
        // the quantizer's published formula, bit-exact: amax/127, round-half-to-even, clamp +-127, -8*sum
        size_t bad = 0;
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
            const float d = amax / 127.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int qsum = 0;
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::nearbyint(x[b * 32 + i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                if ((int) xq[b * 32 + i] != q) ++bad;
                qsum += q;
            }
            if (xd[b] != d) ++bad;
            if (xs[b] != -8 * qsum) ++bad;
        }
        check(bad == 0, (std::string(tag) + ": activation quantizer is exact").c_str());
    }
    Ref ref = reference(planar, xq, xd, xs, c.n_in, c.n_rows, c.scale);
    sk::q4_fused_topk_merge(d_cval, d_cidx, d_bsum, nbk, nullptr, d_out, d_prob, nullptr);
    int32_t out;
    float prob;
    d2h(&out, d_out, 4);
    d2h(&prob, d_prob, 4);
    const double noise = 1e-5 * (std::fabs(ref.top) + 1.0);
    const bool margin = c.n_rows == 1 || ref.top - ref.second > 4.0 * noise + 1e-4;
    if (margin && out != (int32_t) ref.argmax) {
        char b[160];
        std::snprintf(b, sizeof(b), "%s: greedy pick matches the FP64 reference", tag);
        failf(b, out, ref.argmax);
    }
    // the kernel's value of the winning row, read out of the candidate lists (cval[0] alone is only CTA 0's best)
    double won = -INFINITY;
    for (size_t j = 0; j < cidx.size(); ++j)
        if (cidx[j] == out && (double) cval[j] > won) won = (double) cval[j];
    if (std::fabs(won - ref.top) > 4.0 * noise) failf((std::string(tag) + " [top value]").c_str(), won, ref.top);
    const double p_ref = ref.denom > 0.0 ? 1.0 / ref.denom : 0.0;
    if (std::fabs((double) prob - p_ref) > 1e-4 + 1e-3 * p_ref)
        failf((std::string(tag) + " [prob]").c_str(), (double) prob, p_ref);
    if (out >= 0 && out < (int32_t) c.n_rows && std::fabs((double) ref.logits[(size_t) out] - ref.top) > 1e-9) {
        char b[160];
        std::snprintf(b, sizeof(b), "%s: kernel winner is not the reference argmax row", tag);
        failf(b, ref.logits[(size_t) out], ref.top);
    }
    // per-CTA plumbing: chunk maxima, descending order, sentinels past the chunk end
    const int64_t chunk = (c.n_rows + nbk - 1) / nbk;
    bool plumb = true;
    for (int b = 0; b < nbk && plumb; ++b) {
        const int64_t lo = (int64_t) b * chunk, hi = lo + chunk > c.n_rows ? c.n_rows : lo + chunk;
        const int cnt = (int) (hi > lo ? hi - lo : 0);
        for (int k = 0; k < sk::kQ4FusedTopK; ++k) {
            const float v = cval[(size_t) b * sk::kQ4FusedTopK + k];
            const int32_t i = cidx[(size_t) b * sk::kQ4FusedTopK + k];
            if (k >= cnt) { plumb = i == -1 && v == -INFINITY; break; }
            if (i < lo || i >= hi) plumb = false;
            if (k > 0 && v > cval[(size_t) b * sk::kQ4FusedTopK + k - 1]) plumb = false;
        }
        if (cnt > 0) {
            double cmax = -1e300;
            for (int64_t r = lo; r < hi; ++r) cmax = std::fmax(cmax, ref.logits[(size_t) r]);
            if (std::fabs((double) cval[(size_t) b * sk::kQ4FusedTopK] - cmax) > 4.0 * noise) plumb = false;
        }
    }
    check(plumb, (std::string(tag) + ": per-CTA top-16, chunk maxima and sentinels").c_str());
    cudaFree(d_rows); cudaFree(d_x); cudaFree(d_planar); cudaFree(d_act);
    cudaFree(d_cval); cudaFree(d_cidx); cudaFree(d_bsum); cudaFree(d_out); cudaFree(d_prob);
    std::printf("  %s: done (%d CTAs)%s\n", tag, nbk, margin ? "" : "  [argmax skipped: FP64 tie within noise]");
}

}  // namespace

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SETUP ERROR: no GPU\n"); return 2; }
    // host-side contract
    check(sk::q4_fused_head_supported(2048) && sk::q4_fused_head_supported(2560), "supported: 2048 and 2560");
    check(!sk::q4_fused_head_supported(2592) && !sk::q4_fused_head_supported(2064) && !sk::q4_fused_head_supported(0),
          "supported: 2592 / 2064 / 0 rejected");
    check(sk::q4_fused_n_blocks(106299, 40) == 240, "n_blocks(106299 rows, 40 SMs) == 240");
    check(sk::q4_fused_n_blocks(600, 0) == 3 && sk::q4_fused_n_blocks(1, 40) == 1, "n_blocks small cases");
    check(sk::q4_fused_head_bytes(2048, 64) == a256(64 * 1024) + a256(64 * 64 * 2), "head bytes");
    check(sk::q4_fused_act_bytes(2048) == a256(2048) + 2 * a256(64 * 4), "act bytes");

    run_case({2048, 1});
    run_case({2048, 129});
    run_case({96, 5, 2.0f});
    run_case({2560, 4001});
    run_case({2048, 60000});

    // empty-CTA sentinels: ask for the whole block budget on a tiny head
    {
        const int n_in = 256;
        const int64_t n_rows = 7;
        std::vector<uint8_t> rows = make_rows(n_in, n_rows), want = expected_planar(rows, n_in, n_rows);
        std::vector<float> x((size_t) n_in);
        for (auto& v : x) v = rnd_x();
        const int nbk = sk::kQ4FusedMaxBlocks;
        const size_t act_b = sk::q4_fused_act_bytes(n_in);
        std::vector<uint8_t> planar(want.size()), act(act_b);
        std::vector<float> cval((size_t) nbk * sk::kQ4FusedTopK);
        std::vector<int32_t> cidx((size_t) nbk * sk::kQ4FusedTopK);
        std::vector<float> bsum((size_t) nbk);
        void* d_rows = dalloc(rows.size());
        void* d_x = dalloc(x.size() * sizeof(float));
        void* d_planar = dalloc0(planar.size());
        void* d_act = dalloc0(act_b);
        float* d_cval = (float*) dalloc(cval.size() * sizeof(float));
        int32_t* d_cidx = (int32_t*) dalloc(cidx.size() * sizeof(int32_t));
        float* d_bsum = (float*) dalloc(bsum.size() * sizeof(float));
        int32_t* d_out = (int32_t*) dalloc(4);
        float* d_prob = (float*) dalloc(4);
        h2d(d_rows, rows.data(), rows.size());
        h2d(d_x, x.data(), x.size() * sizeof(float));
        sk::q4_fused_pack(d_rows, n_in, n_rows, d_planar, nullptr);
        d2h(planar.data(), d_planar, planar.size());
        sk::q4_fused_gemv_topk(d_planar, (const float*) d_x, d_act, d_cval, d_cidx, d_bsum, n_in, n_rows, nbk, 1.0f,
                               nullptr);
        d2h(act.data(), d_act, act_b);
        d2h(cval.data(), d_cval, cval.size() * sizeof(float));
        d2h(cidx.data(), d_cidx, cidx.size() * sizeof(int32_t));
        d2h(bsum.data(), d_bsum, bsum.size() * sizeof(float));
        size_t nb = (size_t) (n_in / 32);
        Ref ref = reference(planar, (const int8_t*) act.data(),
                            (const float*) (act.data() + a256((size_t) n_in)),
                            (const int32_t*) (act.data() + a256((size_t) n_in) + a256(nb * 4)), n_in, n_rows, 1.0f);
        bool empty_ok = true;
        for (int b = (int) n_rows; b < nbk; ++b)
            if (cidx[(size_t) b * sk::kQ4FusedTopK] != -1 || bsum[b] != 0.0f) empty_ok = false;
        check(empty_ok, "empty CTAs: cidx -1 and bsum 0 with no NaN");
        int32_t out;
        float prob;
        sk::q4_fused_topk_merge(d_cval, d_cidx, d_bsum, nbk, nullptr, d_out, d_prob, nullptr);
        d2h(&out, d_out, 4);
        d2h(&prob, d_prob, 4);
        check(out == (int32_t) ref.argmax, "empty-CTA merge still picks the argmax");
        const double p_ref = 1.0 / ref.denom;
        check(std::fabs((double) prob - p_ref) <= 1e-4 + 1e-3 * p_ref, "empty-CTA merge keeps the denominator");
        cudaFree(d_rows); cudaFree(d_x); cudaFree(d_planar); cudaFree(d_act);
        cudaFree(d_cval); cudaFree(d_cidx); cudaFree(d_bsum); cudaFree(d_out); cudaFree(d_prob);
    }

    // planted winners at chunk boundaries with the vocabulary remap, and the all-ties head
    {
        const int n_in = 2048;
        const int64_t n_rows = 9000;
        std::vector<float> x((size_t) n_in);
        for (auto& v : x) { v = rnd_x(); if (std::fabs(v) < 0.01f) v = 0.01f; }
        const size_t nb = (size_t) (n_in / 32), rowb = nb * 18;
        std::vector<uint8_t> rows((size_t) n_rows * rowb, 0x88u);   // all nibbles 8: every logit 0
        std::vector<int32_t> vocab((size_t) n_rows);
        for (int64_t r = 0; r < n_rows; ++r) vocab[(size_t) r] = (int32_t) (r * 3 + 1);
        const int64_t plants[] = {0, 1, 2812, n_rows - 1};
        const size_t act_b = sk::q4_fused_act_bytes(n_in);
        void* d_rows = dalloc(rows.size());
        void* d_x = dalloc(x.size() * sizeof(float));
        void* d_planar = dalloc0(sk::q4_fused_head_bytes(n_in, n_rows));
        void* d_act = dalloc0(act_b);
        float* d_cval = (float*) dalloc((size_t) sk::kQ4FusedMaxBlocks * sk::kQ4FusedTopK * sizeof(float));
        int32_t* d_cidx = (int32_t*) dalloc((size_t) sk::kQ4FusedMaxBlocks * sk::kQ4FusedTopK * sizeof(int32_t));
        float* d_bsum = (float*) dalloc((size_t) sk::kQ4FusedMaxBlocks * sizeof(float));
        int32_t* d_vocab = (int32_t*) dalloc(rows.size() / rowb * sizeof(int32_t));
        int32_t* d_out = (int32_t*) dalloc(4);
        float* d_prob = (float*) dalloc(4);
        h2d(d_x, x.data(), x.size() * sizeof(float));
        h2d(d_vocab, vocab.data(), vocab.size() * sizeof(int32_t));
        for (int64_t plant : plants) {
            // plant: nibbles follow the sign of x ((q-8) * x > 0), scale 4 -> a strictly positive winner
            uint8_t* r0 = rows.data() + (size_t) plant * rowb;
            for (size_t b = 0; b < nb; ++b) {
                const uint16_t s = 0x4080u;   // fp16 2.0 (exact)
                r0[b * 18 + 0] = (uint8_t) (s & 0xFFu);
                r0[b * 18 + 1] = (uint8_t) (s >> 8);
                for (int i = 0; i < 16; ++i) {
                    const int lo = x[b * 32 + i] > 0.0f ? 15 : 0;
                    const int hi = x[b * 32 + i + 16] > 0.0f ? 15 : 0;
                    r0[b * 18 + 2 + i] = (uint8_t) (lo | (hi << 4));
                }
            }
            h2d(d_rows, rows.data(), rows.size());
            sk::q4_fused_pack(d_rows, n_in, n_rows, d_planar, nullptr);
            const int nbk = sk::q4_fused_n_blocks(n_rows, 40);
            sk::q4_fused_gemv_topk(d_planar, (const float*) d_x, d_act, d_cval, d_cidx, d_bsum, n_in, n_rows, nbk,
                                   1.0f, nullptr);
            sk::q4_fused_topk_merge(d_cval, d_cidx, d_bsum, nbk, d_vocab, d_out, d_prob, nullptr);
            int32_t out;
            float prob;
            d2h(&out, d_out, 4);
            d2h(&prob, d_prob, 4);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "planted winner at row %lld maps through the vocabulary", (long long) plant);
            check(out == vocab[(size_t) plant], tag);
            rows[(size_t) plant * rowb + 2] = 0x88u;   // reset the first block so this plant is neutral next round
            for (size_t b = 0; b < nb; ++b)
                for (int i = 0; i < 16; ++i) rows[(size_t) plant * rowb + b * 18 + 2 + i] = 0x88u;
        }
        // all-ties head: every nibble 0x88 contributes zero; the answer must be row 0 with p = 1/n_rows
        for (int64_t r = 0; r < n_rows; ++r)
            for (size_t b = 0; b < nb; ++b) {
                const uint16_t s = 0x4080u;
                rows[(size_t) r * rowb + b * 18 + 0] = (uint8_t) (s & 0xFFu);
                rows[(size_t) r * rowb + b * 18 + 1] = (uint8_t) (s >> 8);
            }
        h2d(d_rows, rows.data(), rows.size());
        sk::q4_fused_pack(d_rows, n_in, n_rows, d_planar, nullptr);
        const int nbk = sk::q4_fused_n_blocks(n_rows, 40);
        sk::q4_fused_gemv_topk(d_planar, (const float*) d_x, d_act, d_cval, d_cidx, d_bsum, n_in, n_rows, nbk, 1.0f,
                               nullptr);
        sk::q4_fused_topk_merge(d_cval, d_cidx, d_bsum, nbk, d_vocab, d_out, d_prob, nullptr);
        int32_t out;
        float prob;
        d2h(&out, d_out, 4);
        d2h(&prob, d_prob, 4);
        check(out == vocab[0], "all-ties head answers row 0 (tie order)");
        check(std::fabs((double) prob - 1.0 / (double) n_rows) <= 1e-4 + 1e-3 / (double) n_rows,
              "all-ties head: probability 1/n_rows");
        cudaFree(d_rows); cudaFree(d_x); cudaFree(d_planar); cudaFree(d_act); cudaFree(d_vocab);
        cudaFree(d_cval); cudaFree(d_cidx); cudaFree(d_bsum); cudaFree(d_out); cudaFree(d_prob);
    }

    if (failures != 0) {
        std::printf("draft_head_q4_parity: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS: fused planar-Q4_0 draft head matches the host reference\n");
    return 0;
}
