// tests/ik2_head_vocab_test.cu -- the --head-vocab gathers: ik2::k::gather_rows (byte and word
// paths), gather_cols_f16 (the drafter's column-major fold) and remap_ids (compact -> canonical).
// Every case carries a negative control: the same comparison against a deliberately corrupted
// copy MUST report the mismatch, so a PASS cannot come from a comparison that never fires.
#include "ik2_kernels.cuh"

#include <cstdio>
#include <cstring>
#include <vector>

#define cuda_check(q)                                                                     \
    do {                                                                                  \
        const cudaError_t e_ = (q);                                                        \
        if (e_ != cudaSuccess) {                                                           \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));   \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

/// (host) row gather the tests hold the kernel to: dst[j] = src[ids[j]]
std::vector<uint8_t> ref_rows(const std::vector<uint8_t>& src, size_t rb, const std::vector<int32_t>& ids) {
    std::vector<uint8_t> dst(ids.size() * rb);
    for (size_t j = 0; j < ids.size(); ++j)
        std::memcpy(&dst[j * rb], &src[(size_t) ids[j] * rb], rb);
    return dst;
}

int check_gather_rows(cudaStream_t s, int rows, size_t row_bytes) {
    std::vector<uint8_t> src((size_t) rows * row_bytes);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) ((i * 31 + (i / row_bytes) * 7) & 0xFF);
    const std::vector<int32_t> ids = {0, 1, rows - 2, rows - 1, rows / 2};
    const std::vector<uint8_t> want = ref_rows(src, row_bytes, ids);

    uint8_t* d_src = nullptr;
    int32_t* d_ids = nullptr;
    uint8_t* d_dst = nullptr;
    cuda_check(cudaMalloc(&d_src, src.size()));
    cuda_check(cudaMalloc(&d_ids, ids.size() * 4));
    cuda_check(cudaMalloc(&d_dst, want.size()));
    cuda_check(cudaMemcpy(d_src, src.data(), src.size(), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    ik2::k::gather_rows(d_src, row_bytes, d_ids, (int) ids.size(), d_dst, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<uint8_t> got(want.size());
    cuda_check(cudaMemcpy(got.data(), d_dst, got.size(), cudaMemcpyDeviceToHost));

    // (the negative control: one byte off in a gathered row must be seen)
    std::vector<uint8_t> bad = got;
    bad[bad.size() / 2] ^= 0x01;
    const bool pass = got == want, neg_caught = !(bad == want);
    std::printf("gather_rows rows=%d row_bytes=%zu (%s path): %s, negative control %s\n", rows, row_bytes,
                row_bytes % 8 ? "byte" : "word", pass ? "match" : "MISMATCH",
                neg_caught ? "caught" : "MISSED");
    cudaFree(d_src); cudaFree(d_ids); cudaFree(d_dst);
    return (pass && neg_caught) ? 0 : 1;
}

/// the head gather as gather_head does it: a planar Q8_0 row is K value bytes beside K/32 F16
/// scales; both planes go through the same ids and must stay row-paired
int check_planar_pair(cudaStream_t s) {
    const int rows = 97, K = 1152;   // (K % 8 == 0: the word path, like the real head's 2304)
    const size_t sb = (size_t) (K / 32) * 2;
    std::vector<int8_t> q8((size_t) rows * K);
    std::vector<uint16_t> q8d((size_t) rows * (K / 32));
    for (size_t i = 0; i < q8.size(); ++i) q8[i] = (int8_t) ((int) (i * 13 % 251) - 125);
    for (size_t i = 0; i < q8d.size(); ++i) q8d[i] = (uint16_t) (i * 7 & 0xFFFF);
    const std::vector<int32_t> ids = {5, 42, 43, 96};

    int8_t* d_q8 = nullptr;
    uint16_t* d_q8s = nullptr;
    int32_t* d_ids = nullptr;
    cuda_check(cudaMalloc(&d_q8, q8.size()));
    cuda_check(cudaMalloc(&d_q8s, q8d.size() * 2));
    cuda_check(cudaMalloc(&d_ids, ids.size() * 4));
    cuda_check(cudaMemcpy(d_q8, q8.data(), q8.size(), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(d_q8s, q8d.data(), q8d.size() * 2, cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    int8_t *o_q8 = nullptr;
    uint16_t *o_q8d = nullptr;
    cuda_check(cudaMalloc(&o_q8, ids.size() * K));
    cuda_check(cudaMalloc(&o_q8d, ids.size() * sb));
    ik2::k::gather_rows((const uint8_t*) d_q8, K, d_ids, (int) ids.size(), (uint8_t*) o_q8, s);
    ik2::k::gather_rows((const uint8_t*) d_q8s, sb, d_ids, (int) ids.size(), (uint8_t*) o_q8d, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<int8_t> got_q8(ids.size() * K);
    std::vector<uint16_t> got_q8d(ids.size() * sb / 2);
    cuda_check(cudaMemcpy(got_q8.data(), o_q8, got_q8.size(), cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(got_q8d.data(), o_q8d, got_q8d.size() * 2, cudaMemcpyDeviceToHost));
    bool pass = true;
    for (size_t j = 0; j < ids.size() && pass; ++j)
        for (int v = 0; v < K; ++v)
            if (got_q8[j * K + v] != q8[(size_t) ids[j] * K + v]) { pass = false; break; }
    for (size_t j = 0; j < ids.size() && pass; ++j)
        for (size_t v = 0; v < sb / 2; ++v)
            if (got_q8d[j * (sb / 2) + v] != q8d[(size_t) ids[j] * (K / 32) + v]) { pass = false; break; }
    // (the negative control: swap two gathered value rows - the comparison must reject it)
    std::vector<int8_t> swapped = got_q8;
    for (int v = 0; v < K; ++v) std::swap(swapped[v], swapped[K + v]);
    bool neg_caught = false;
    for (size_t j = 0; j < ids.size() && !neg_caught; ++j)
        for (int v = 0; v < K; ++v)
            if (swapped[j * K + v] != q8[(size_t) ids[j] * K + v]) { neg_caught = true; break; }
    std::printf("planar Q8 pair (values + scales, same ids): %s, negative control %s\n",
                pass ? "row-paired" : "BROKEN PAIR", neg_caught ? "caught" : "MISSED");
    cudaFree(d_q8); cudaFree(d_q8s); cudaFree(d_ids); cudaFree(o_q8); cudaFree(o_q8d);
    return (pass && neg_caught) ? 0 : 1;
}

int check_gather_cols(cudaStream_t s) {
    const int R = 41, ld = 23;   // (a fold: [n_rows] as the ld, the shortlist's columns being gathered)
    const std::vector<int32_t> ids = {22, 0, 7, 22, 13};   // (a repeated id on purpose: still gathered)
    std::vector<uint16_t> src((size_t) R * ld);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint16_t) (i * 17 & 0xFFFF);
    uint16_t* d_src = nullptr;
    int32_t* d_ids = nullptr;
    uint16_t* d_dst = nullptr;
    cuda_check(cudaMalloc(&d_src, src.size() * 2));
    cuda_check(cudaMalloc(&d_ids, ids.size() * 4));
    cuda_check(cudaMalloc(&d_dst, src.size() / ld * ids.size() * 2 + ids.size() * 2));
    cuda_check(cudaMemcpy(d_src, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    const int n = (int) ids.size();
    ik2::k::gather_cols_f16(d_src, R, ld, d_ids, n, d_dst, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<uint16_t> got((size_t) R * n);
    cuda_check(cudaMemcpy(got.data(), d_dst, got.size() * 2, cudaMemcpyDeviceToHost));
    bool pass = true;
    for (int r = 0; r < R && pass; ++r)
        for (int j = 0; j < n; ++j)
            if (got[(size_t) r * n + j] != src[(size_t) r * ld + ids[j]]) { pass = false; break; }
    std::vector<uint16_t> bad = got;
    ++bad[10];
    const bool neg_caught = !(bad == [&] {   // (the same reference recomputed: the tamper is caught)
        std::vector<uint16_t> w((size_t) R * n);
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < n; ++j) w[(size_t) r * n + j] = src[(size_t) r * ld + ids[j]];
        return w;
    }());
    std::printf("gather_cols_f16 R=%d ld=%d n=%d: %s, negative control %s\n", R, ld, n,
                pass ? "match" : "MISMATCH", neg_caught ? "caught" : "MISSED");
    cudaFree(d_src); cudaFree(d_ids); cudaFree(d_dst);
    return (pass && neg_caught) ? 0 : 1;
}

int check_remap(cudaStream_t s) {
    const int V = 100;
    const std::vector<int32_t> ids = {4, 9, 40, 41};
    std::vector<int32_t> map(V, -1);
    for (size_t j = 0; j < ids.size(); ++j) map[ids[j]] = (int32_t) j;
    const std::vector<int32_t> in = {4, 41, 9, 40};
    std::vector<int32_t> want(in.size());
    for (size_t j = 0; j < in.size(); ++j) want[j] = map[in[j]];   // ({0, 3, 1, 2}: map applied, not identity)
    int32_t *d_map = nullptr, *d_idx = nullptr;
    cuda_check(cudaMalloc(&d_map, V * 4));
    cuda_check(cudaMalloc(&d_idx, in.size() * 4));
    cuda_check(cudaMemcpy(d_map, map.data(), V * 4, cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(d_idx, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
    ik2::k::remap_ids(d_idx, (int) in.size(), d_map, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<int32_t> got(in.size());
    cuda_check(cudaMemcpy(got.data(), d_idx, got.size() * 4, cudaMemcpyDeviceToHost));
    const bool pass = got == want, neg_caught = [&] {
        std::vector<int32_t> bad = got;
        ++bad[0];
        return !(bad == want);
    }();
    std::printf("remap_ids (canonical -> compact): %s, negative control %s\n", pass ? "match" : "MISMATCH",
                neg_caught ? "caught" : "MISSED");
    cudaFree(d_map); cudaFree(d_idx);
    return (pass && neg_caught) ? 0 : 1;
}

}   // namespace

int main() {
    cudaStream_t s;
    cuda_check(cudaStreamCreate(&s));
    int bad = 0;
    bad += check_gather_rows(s, 50, 34);      // (the Q8_0 block row of K = 32: the byte path)
    bad += check_gather_rows(s, 50, 64);      // (the word path)
    bad += check_planar_pair(s);              // (gather_head's planar Q8: values + scales, one id list)
    bad += check_gather_cols(s);              // (ik2::draft::apply_subset's column-major fold_w)
    bad += check_remap(s);                    // (the drafter's per-step compact -> canonical remap)
    cudaStreamDestroy(s);
    std::printf(bad ? "ik2_head_vocab_test: %d FAILED\n" : "ik2_head_vocab_test: PASS\n", bad);
    return bad ? 1 : 0;
}
