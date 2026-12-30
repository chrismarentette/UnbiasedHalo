// tests/hip/exl3_wave32_parity.cu - GPU parity harness for the gfx1151 Wave32 EXL3 decode/verify kernel
// (card 54aa90, workstream c). Runs ONLY on node2 inside an approved exclusive window; node3 host tests live in
// tests/kernels/exl3_wave32_parity.cpp.
//
// Gates:
//   G1 shape/codebook coverage: K=1..8 on 256x128, rectangular 128x256 and 256x640 at K=4, cb 0/1/2,
//      device y vs host Wave32 model (rel <= 1e-3) and vs independent float64 reference (rel <= 5e-3).
//   G2 verify window: T=4 each token bitwise equals the device T=1 result for that token.
//   G3 prompt hook (e): launch_wave32_reconstruct_inner FP16 bits bitwise equals the host lane decode.
//   G4 negative controls: svh*2 / corrupt trellis change device output; unsupported shapes/k2/cb/T rejected.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "exl3_wave32_ref.hpp"
#include "strata/kernels/exl3_wave32.hpp"

using namespace strata::kernels::exl3_w32;
using namespace exl3_w32_test;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 16);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() & 0xffffffu) / 16777216.0f);
    }
    float normal() {
        float s = 0.0f;
        for (int i = 0; i < 12; ++i) s += uniform(-1.0f, 1.0f);
        return s;
    }
};

void make_matrix(Rng& rng, int k, int n, int k2, std::vector<uint32_t>& tr, std::vector<uint16_t>& suh,
                 std::vector<uint16_t>& svh) {
    const size_t nw = static_cast<size_t>(tile_words(k2));
    tr.resize(static_cast<size_t>(k / 16) * static_cast<size_t>(n / 16) * nw);
    for (auto& w : tr) w = rng.next();
    suh.resize(k);
    svh.resize(n);
    for (int i = 0; i < k; ++i)
        suh[i] = f16_bits_from_f32(rng.uniform(0.004f, 0.02f) * (rng.next() & 1 ? -1.0f : 1.0f));
    for (int i = 0; i < n; ++i)
        svh[i] = f16_bits_from_f32(rng.uniform(0.6f, 1.6f) * (rng.next() & 1 ? -1.0f : 1.0f));
}

std::vector<float> make_x(Rng& rng, int T, int k) {
    std::vector<float> x(static_cast<size_t>(T) * k);
    for (auto& v : x) v = rng.normal();
    return x;
}

double max_rel(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0.0, dmax = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        dmax = std::max(dmax, std::fabs(static_cast<double>(a[i]) - b[i]));
        m = std::max(m, std::fabs(b[i]));
    }
    return dmax / std::max(m, 1e-12);
}

double max_rel_f(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0, dmax = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        dmax = std::max(dmax, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        m = std::max(m, std::fabs(static_cast<double>(b[i])));
    }
    return dmax / std::max(m, 1e-12);
}

bool gpu_gemv(const std::vector<uint32_t>& tr, const std::vector<uint16_t>& suh, const std::vector<uint16_t>& svh,
              int k, int n, int k2, int cb, const std::vector<float>& x, int T, std::vector<float>& y) {
    void *d_tr = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_y = nullptr;
    const bool ok = [&]() {
        if (hipMalloc(&d_tr, tr.size() * sizeof(uint32_t)) != hipSuccess) return false;
        if (hipMalloc(&d_suh, suh.size() * sizeof(uint16_t)) != hipSuccess) return false;
        if (hipMalloc(&d_svh, svh.size() * sizeof(uint16_t)) != hipSuccess) return false;
        if (hipMalloc(&d_x, x.size() * sizeof(float)) != hipSuccess) return false;
        if (hipMalloc(&d_y, static_cast<size_t>(T) * n * sizeof(float)) != hipSuccess) return false;
        if (hipMemcpy(d_tr, tr.data(), tr.size() * sizeof(uint32_t), hipMemcpyHostToDevice) != hipSuccess) return false;
        if (hipMemcpy(d_suh, suh.data(), suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess)
            return false;
        if (hipMemcpy(d_svh, svh.data(), svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess)
            return false;
        if (hipMemcpy(d_x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
        Wave32Args a;
        a.m = make_wave32_mat(static_cast<const uint32_t*>(d_tr), static_cast<const uint16_t*>(d_suh),
                              static_cast<const uint16_t*>(d_svh), k, n, k2, cb);
        a.x = static_cast<const float*>(d_x);
        a.x_stride = k;
        a.y = static_cast<float*>(d_y);
        a.y_stride = n;
        a.T = T;
        a.alpha = 1.0f;
        if (!launch_wave32_gemv(a, nullptr)) return false;
        if (hipDeviceSynchronize() != hipSuccess) return false;
        y.resize(static_cast<size_t>(T) * n);
        if (hipMemcpy(y.data(), d_y, y.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
        return true;
    }();
    if (d_tr) hipFree(d_tr);
    if (d_suh) hipFree(d_suh);
    if (d_svh) hipFree(d_svh);
    if (d_x) hipFree(d_x);
    if (d_y) hipFree(d_y);
    return ok;
}

bool check_case(Rng& rng, int k, int n, int K, int cb, int T) {
    const int k2 = 2 * K;
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh;
    make_matrix(rng, k, n, k2, tr, suh, svh);
    const auto x = make_x(rng, T, k);
    std::vector<float> y_dev;
    if (!gpu_gemv(tr, suh, svh, k, n, k2, cb, x, T, y_dev)) {
        std::printf("  gpu %dx%d K=%d cb=%d T=%d: LAUNCH FAILED\n", k, n, K, cb, T);
        return false;
    }
    const auto y_model = wave32_model_gemv(tr, suh, svh, k, n, k2, cb, x, T);
    const double rel_model = max_rel_f(y_dev, y_model);
    double worst_ref = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<float> xt(x.begin() + static_cast<size_t>(t) * k, x.begin() + static_cast<size_t>(t + 1) * k);
        const auto yr = ref_apply(tr, suh, svh, k, n, k2, cb, xt);
        std::vector<float> yt(y_dev.begin() + static_cast<size_t>(t) * n,
                              y_dev.begin() + static_cast<size_t>(t + 1) * n);
        worst_ref = std::max(worst_ref, max_rel(yt, yr));
    }
    const bool ok = rel_model <= 1e-3 && worst_ref <= 5e-3;
    std::printf("  gpu %dx%d K=%d cb=%d T=%d: dev-vs-model rel=%.3e (<=1e-3) dev-vs-ref rel=%.3e (<=5e-3) %s\n",
                k, n, K, cb, T, rel_model, worst_ref, ok ? "PASS" : "FAIL");
    return ok;
}

bool reconstruct_gpu(const std::vector<uint32_t>& tr, int k, int n, int K, int cb) {
    const int k2 = 2 * K;
    const size_t nw = tile_words(k2);
    const size_t dst_n = static_cast<size_t>(k) * n;
    std::vector<uint16_t> h_dst(dst_n, 0);
    void *d_tr = nullptr, *d_dst = nullptr, *d_suh = nullptr, *d_svh = nullptr;
    const bool ok = [&]() {
        if (hipMalloc(&d_tr, tr.size() * sizeof(uint32_t)) != hipSuccess) return false;
        if (hipMalloc(&d_dst, dst_n * sizeof(uint16_t)) != hipSuccess) return false;
        if (hipMalloc(&d_suh, static_cast<size_t>(k) * sizeof(uint16_t)) != hipSuccess) return false;
        if (hipMalloc(&d_svh, static_cast<size_t>(n) * sizeof(uint16_t)) != hipSuccess) return false;
        if (hipMemcpy(d_tr, tr.data(), tr.size() * sizeof(uint32_t), hipMemcpyHostToDevice) != hipSuccess) return false;
        if (hipMemset(d_dst, 0, dst_n * sizeof(uint16_t)) != hipSuccess) return false;
        if (hipMemset(d_suh, 0, static_cast<size_t>(k) * sizeof(uint16_t)) != hipSuccess) return false;
        if (hipMemset(d_svh, 0, static_cast<size_t>(n) * sizeof(uint16_t)) != hipSuccess) return false;
        Wave32ReconstructArgs a;
        a.m = make_wave32_mat(static_cast<const uint32_t*>(d_tr), static_cast<const uint16_t*>(d_suh),
                              static_cast<const uint16_t*>(d_svh), k, n, k2, cb);
        a.dst = static_cast<uint16_t*>(d_dst);
        a.dst_stride = n;
        if (!launch_wave32_reconstruct_inner(a, nullptr)) return false;
        if (hipDeviceSynchronize() != hipSuccess) return false;
        if (hipMemcpy(h_dst.data(), d_dst, dst_n * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
        return true;
    }();
    if (d_tr) hipFree(d_tr);
    if (d_dst) hipFree(d_dst);
    if (d_suh) hipFree(d_suh);
    if (d_svh) hipFree(d_svh);
    if (!ok) return false;
    uint64_t bad = 0;
    const int nt = n / 16;
    for (int ks = 0; ks < k / 16; ++ks)
        for (int tc = 0; tc < nt; ++tc) {
            const uint32_t* tile = tr.data() + (static_cast<size_t>(ks) * nt + tc) * nw;
            uint16_t ref[256];
            ref_tile_values(tile, k2, cb, ref);
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    if (h_dst[static_cast<size_t>(ks * 16 + r) * n + tc * 16 + c] != ref[r * 16 + c]) ++bad;
        }
    std::printf("  gpu reconstruct_inner %dx%d K=%d cb=%d: bit mismatches=%llu %s\n", k, n, K, cb,
                static_cast<unsigned long long>(bad), bad == 0 ? "PASS" : "FAIL");
    return bad == 0;
}

bool check_negctls(Rng& rng) {
    bool ok = true;
    const int k = 256, n = 128, K = 4, k2 = 8;
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh;
    make_matrix(rng, k, n, k2, tr, suh, svh);
    const auto x = make_x(rng, 1, k);
    std::vector<float> base;
    if (!gpu_gemv(tr, suh, svh, k, n, k2, 2, x, 1, base)) return false;
    std::vector<uint16_t> svh2(n);
    for (int i = 0; i < n; ++i) svh2[i] = f16_bits_from_f32(f32_from_bits(svh[i]) * 2.0f);
    std::vector<float> y2;
    const bool r1 = gpu_gemv(tr, suh, svh2, k, n, k2, 2, x, 1, y2);
    const double rel_svh = r1 ? max_rel_f(y2, base) : 0.0;
    const bool n1 = r1 && rel_svh > 0.1;
    std::printf("  negctl gpu svh*2 rel diff %.3f (>0.1): %s\n", rel_svh, n1 ? "PASS" : "FAIL");
    ok &= n1;
    auto tr_bad = tr;
    tr_bad[0] ^= 0xffffffffu;
    std::vector<float> yb;
    const bool r2 = gpu_gemv(tr_bad, suh, svh, k, n, k2, 2, x, 1, yb);
    const double rel_tree = r2 ? max_rel_f(yb, base) : 0.0;
    const bool n2 = r2 && rel_tree > 1e-3;
    std::printf("  negctl gpu trellis corrupt rel diff %.3e (>1e-3): %s\n", rel_tree, n2 ? "PASS" : "FAIL");
    ok &= n2;
    // contract rejection on the host launcher (no GPU work expected)
    bool reject_ok = true;
    Wave32Args bad;
    bad.m = make_wave32_mat(reinterpret_cast<const uint32_t*>(tr.data()), suh.data(), svh.data(), k + 1, n, k2, 2);
    bad.x = x.data();
    bad.y = base.data();
    bad.T = 1;
    if (launch_wave32_gemv(bad, nullptr)) reject_ok = false;
    bad.m = make_wave32_mat(reinterpret_cast<const uint32_t*>(tr.data()), suh.data(), svh.data(), k, n, 3, 2);
    if (launch_wave32_gemv(bad, nullptr)) reject_ok = false;
    bad.m = make_wave32_mat(reinterpret_cast<const uint32_t*>(tr.data()), suh.data(), svh.data(), k, n, k2, 2);
    bad.T = 5;
    if (launch_wave32_gemv(bad, nullptr)) reject_ok = false;
    std::printf("  negctl launcher rejects invalid shape/k2/T: %s\n", reject_ok ? "PASS" : "FAIL");
    ok &= reject_ok;
    return ok;
}

bool check_verify_bitwise(Rng& rng) {
    const int k = 256, n = 128, K = 4, k2 = 8, T = 4;
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh;
    make_matrix(rng, k, n, k2, tr, suh, svh);
    const auto x4 = make_x(rng, T, k);
    std::vector<float> y4;
    if (!gpu_gemv(tr, suh, svh, k, n, k2, 2, x4, T, y4)) return false;
    uint64_t bad = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<float> xt(x4.begin() + static_cast<size_t>(t) * k, x4.begin() + static_cast<size_t>(t + 1) * k);
        std::vector<float> y1;
        if (!gpu_gemv(tr, suh, svh, k, n, k2, 2, xt, 1, y1)) return false;
        for (int i = 0; i < n; ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &y4[static_cast<size_t>(t) * n + i], 4);
            std::memcpy(&b, &y1[i], 4);
            if (a != b) ++bad;
        }
    }
    const bool ok = bad == 0;
    std::printf("  verify T=4 device outputs bitwise equal T=1 per token: bad=%llu %s\n",
                static_cast<unsigned long long>(bad), ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    Rng rng(0x54aa90d00d1234ull);
    bool ok = true;
    std::printf("EXL3 Wave32 GPU parity (node2/gfx1151; card 54aa90 workstream c)\n");
    for (int K = 1; K <= 8; ++K) ok &= check_case(rng, 256, 128, K, 2, 1);
    ok &= check_case(rng, 128, 256, 4, 2, 1);
    ok &= check_case(rng, 256, 640, 4, 2, 1);
    ok &= check_case(rng, 256, 128, 4, 0, 1);
    ok &= check_case(rng, 256, 128, 4, 1, 1);
    ok &= check_verify_bitwise(rng);
    ok &= check_case(rng, 256, 128, 4, 2, 4);
    {
        std::vector<uint32_t> tr;
        std::vector<uint16_t> suh, svh;
        make_matrix(rng, 128, 256, 8, tr, suh, svh);
        ok &= reconstruct_gpu(tr, 128, 256, 4, 2);
    }
    ok &= check_negctls(rng);
    std::printf("GPU PARITY %s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
