// tests/ik2_head_vocab_test.cu -- the --head-vocab machinery that has no engine to hide in: the gathers
// (ik2::k::gather_rows byte/word paths, gather_cols_f16 for the drafter's column-major fold, the planar
// Q8_0 value+scale pair), the compact -> canonical remap production actually calls, and the startup path
// gates that must not care which head a run holds (ik2_head_vocab.hpp).
//
// HOW THE ORACLES AND THE CONTROLS DIFFER (each line says which it printed):
//   * ORACLE  - a host reimplementation of the same operation (ref_rows / the fold index arithmetic / the
//     table lookup). A kernel that computes the wrong thing fails here; this is what actually proves a case.
//   * CONTROL - comparison liveness: the kernel's OWN output is tampered with and re-compared against the
//     oracle. It proves the comparison fires (a `pass` that can never be false is worthless); on its own it
//     says nothing about the kernel, so it is never called a correctness check.
//   * DIRECTION - one case (remap) additionally runs the kernel with the REVERSE table and requires the
//     oracle to reject it, which pins the production direction rather than just the arithmetic.
#include "ik2_head_vocab.hpp"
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

    // (the liveness control: one byte off in a gathered row must be seen by this very comparison)
    std::vector<uint8_t> bad = got;
    bad[bad.size() / 2] ^= 0x01;
    const bool pass = got == want, live = !(bad == want);
    std::printf("gather_rows rows=%d row_bytes=%zu (%s path): oracle %s, liveness control %s\n", rows, row_bytes,
                row_bytes % 8 ? "byte" : "word", pass ? "match" : "MISMATCH", live ? "fires" : "NEVER FIRES");
    cudaFree(d_src); cudaFree(d_ids); cudaFree(d_dst);
    return (pass && live) ? 0 : 1;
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
        for (int v = 0; v < sb / 2; ++v)
            if (got_q8d[j * (sb / 2) + v] != q8d[(size_t) ids[j] * (K / 32) + v]) { pass = false; break; }
    // (the liveness control: swap two gathered value rows - the oracle comparison must reject it)
    std::vector<int8_t> swapped = got_q8;
    for (int v = 0; v < K; ++v) std::swap(swapped[v], swapped[K + v]);
    bool live = false;
    for (size_t j = 0; j < ids.size() && !live; ++j)
        for (int v = 0; v < K; ++v)
            if (swapped[j * K + v] != q8[(size_t) ids[j] * K + v]) { live = true; break; }
    std::printf("planar Q8 pair (values + scales, same ids): oracle %s, liveness control %s\n",
                pass ? "row-paired" : "BROKEN PAIR", live ? "fires" : "NEVER FIRES");
    cudaFree(d_q8); cudaFree(d_q8s); cudaFree(d_ids); cudaFree(o_q8); cudaFree(o_q8d);
    return (pass && live) ? 0 : 1;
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
    const bool live = !(bad == [&] {   // (the same oracle recomputed: the tamper is caught)
        std::vector<uint16_t> w((size_t) R * n);
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < n; ++j) w[(size_t) r * n + j] = src[(size_t) r * ld + ids[j]];
        return w;
    }());
    std::printf("gather_cols_f16 R=%d ld=%d n=%d: oracle %s, liveness control %s\n", R, ld, n,
                pass ? "match" : "MISMATCH", live ? "fires" : "NEVER FIRES");
    cudaFree(d_src); cudaFree(d_ids); cudaFree(d_dst);
    return (pass && live) ? 0 : 1;
}

/// The remap as production runs it: remap_ids(idx, n, map) with map = g_hv.set.sub_to_id(), a [n_sub]
/// table holding the canonical token id of each compact row (HeadView::map, ik2_main.cu:327; the drafter
/// gets the same table through ik2::draft::set_subset_map). Compact -> canonical is the ONLY direction that
/// keeps a stream decodable, so it is pinned here - not just the arithmetic: the same kernel run with the
/// reverse table must be rejected by the oracle, and it is, below.
int check_remap(cudaStream_t s) {
    const std::vector<int32_t> sub_to_id = {4, 9, 40, 41};   // (ascending canonical ids, one per compact row)
    const int n_sub = (int) sub_to_id.size();
    const std::vector<int32_t> in = {0, 3, 1, 2};            // (compact rows a sample/verify step produced)
    std::vector<int32_t> want(in.size());
    for (size_t j = 0; j < in.size(); ++j) want[j] = sub_to_id[in[j]];   // {4, 41, 9, 40}
    // HeadSubset's OTHER table: the [n_vocab]-wide canonical -> compact one a covered-prompt check reads.
    // (Wide enough for the ids above; the kernel indexes it with the values it is handed, so size 100.)
    std::vector<int32_t> canon_to_compact(100, -1);
    for (int j = 0; j < n_sub; ++j) canon_to_compact[sub_to_id[j]] = j;

    int32_t *d_map = nullptr, *d_rev = nullptr, *d_idx = nullptr;
    cuda_check(cudaMalloc(&d_map, (size_t) n_sub * 4));
    cuda_check(cudaMalloc(&d_rev, canon_to_compact.size() * 4));
    cuda_check(cudaMalloc(&d_idx, in.size() * 4));
    cuda_check(cudaMemcpy(d_map, sub_to_id.data(), (size_t) n_sub * 4, cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(d_rev, canon_to_compact.data(), canon_to_compact.size() * 4, cudaMemcpyHostToDevice));

    // (a) oracle: the production table applied to the compact rows, not identity
    cuda_check(cudaMemcpy(d_idx, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
    ik2::k::remap_ids(d_idx, (int) in.size(), d_map, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<int32_t> got(in.size());
    cuda_check(cudaMemcpy(got.data(), d_idx, got.size() * 4, cudaMemcpyDeviceToHost));
    const bool pass = got == want;

    // (b) liveness control: one id off must be seen by this very comparison
    std::vector<int32_t> tampered = got;
    ++tampered[0];
    const bool live = !(tampered == want);

    // (c) direction control: the REVERSE table on the same input must NOT satisfy the oracle. It answers -1
    // for every entry here (no canonical id below 4 is in the subset) - the undecodable stream a
    // wrong-direction remap really produces - so the direction is pinned, not inferred from acceptance rate.
    cuda_check(cudaMemcpy(d_idx, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
    ik2::k::remap_ids(d_idx, (int) in.size(), d_rev, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<int32_t> got_rev(in.size());
    cuda_check(cudaMemcpy(got_rev.data(), d_idx, got_rev.size() * 4, cudaMemcpyDeviceToHost));
    const bool directed = got_rev != want;

    std::printf("remap_ids (production: sub_to_id, compact -> canonical): oracle %s, liveness control %s, "
                "direction control %s\n", pass ? "match" : "MISMATCH", live ? "fires" : "NEVER FIRES",
                directed ? "reverse table rejected" : "REVERSE TABLE ACCEPTED");
    cudaFree(d_map); cudaFree(d_rev); cudaFree(d_idx);
    return (pass && live && directed) ? 0 : 1;
}

/// A head kept as the GGUF's blocks rather than planar Q8 or FP16: --head-vocab on a Q6_K output.weight (and on a
/// Q8_0 one the planar upload refused).  gather_head() gathers WHOLE BLOCK ROWS of K/block_values * block_bytes bytes
/// by the same ids and the launch decodes the gathered rows where they lie, so two things must hold: the gather is
/// exactly a whole-row copy of the source (the host memcpy oracle), and a gathered row decodes to the same logits, bit
/// for bit, as the source row does.  The row size is what makes a block layout different from a vector of values:
/// Q6_K's 210 bytes per 256 values is not a multiple of 8, so this is gather_rows' byte path, where a wrong stride is
/// a row silently read at an offset - which is what the stride control below asks for.
int check_block_head_gather(cudaStream_t s, int type, const char* name) {
    const int K = 2304;   // (a head row: whole 256-value blocks, as load_mat requires of a quantized matrix)
    const size_t rb = (size_t) K / ik2::k::block_values(type) * ik2::k::block_bytes(type);   // (gather_head's row size)
    const std::vector<int32_t> ids = {5, 42, 43, 96};
    const int rows = 97;
    std::vector<uint8_t> src((size_t) rows * rb);
    unsigned int rs = 12345u;
    for (auto& b : src) rs = rs * 1103515245u + 12345u, b = (uint8_t) ((rs >> 16) & 0xFF);
    for (int r = 0; r < rows; ++r) {   // (the block's FP16 d finite and moderate: Q6_K's at 208, Q8_0's at 0)
        uint8_t* p = src.data() + (size_t) r * rb + (type == ik2::k::kQ6_K ? 208 : 0);
        uint16_t h = (uint16_t) (p[0] | (p[1] << 8));
        h = (uint16_t) ((h & 0x83FF) | ((uint16_t) (8 + (h >> 10) % 8) << 10));
        p[0] = (uint8_t) h, p[1] = (uint8_t) (h >> 8);
    }
    const std::vector<uint8_t> want_rows = ref_rows(src, rb, ids);   // (the oracle: a whole-row copy)

    uint8_t* d_src = nullptr;
    int32_t* d_ids = nullptr;
    uint8_t* d_dst = nullptr;
    cuda_check(cudaMalloc(&d_src, src.size() + 4096));   // (slack: the stride control reads past the last row)
    cuda_check(cudaMalloc(&d_ids, ids.size() * 4));
    cuda_check(cudaMalloc(&d_dst, want_rows.size()));
    cuda_check(cudaMemcpy(d_src, src.data(), src.size(), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    ik2::k::gather_rows(d_src, rb, d_ids, (int) ids.size(), d_dst, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<uint8_t> got(want_rows.size());
    cuda_check(cudaMemcpy(got.data(), d_dst, got.size(), cudaMemcpyDeviceToHost));

    // the logits: the gathered blocks and the source blocks, decoded by the launch's own host decode
    std::vector<float> a(K), b(K);
    bool same_bits = true;
    for (size_t j = 0; j < ids.size() && same_bits; ++j) {
        ik2::k::decode_host(type, &got[j * rb], K, a.data());
        ik2::k::decode_host(type, &src[(size_t) ids[j] * rb], K, b.data());
        for (int v = 0; v < K; ++v)
            if (std::memcmp(&a[v], &b[v], 4) != 0) { same_bits = false; break; }
    }
    // the controls: the comparison must fire on a byte flipped in a gathered row, and on a gather of the WRONG stride
    // (a row of rb + 8 bytes is a row read at an offset - the failure a block layout makes easy)
    std::vector<uint8_t> bad = got;
    bad[got.size() / 2] ^= 0x40;
    const bool live = !(bad == want_rows);
    uint8_t* d_wide = nullptr;
    cuda_check(cudaMalloc(&d_wide, want_rows.size()));
    ik2::k::gather_rows(d_src, rb + 8, d_ids, (int) ids.size(), d_wide, s);
    cuda_check(cudaStreamSynchronize(s));
    std::vector<uint8_t> wide(want_rows.size());
    cuda_check(cudaMemcpy(wide.data(), d_wide, wide.size(), cudaMemcpyDeviceToHost));
    const bool stride_live = !(wide == want_rows);

    std::printf("compact head gather %s (row_bytes=%zu, %s path): rows %s, decoded logits %s, "
                "liveness control %s, stride control %s\n",
                name, rb, rb % 8 ? "byte" : "word", got == want_rows ? "match" : "MISMATCH",
                same_bits ? "identical" : "DIFFER", live ? "fires" : "NEVER FIRES",
                stride_live ? "rejects a wrong stride" : "WRONG STRIDE ACCEPTED");
    cudaFree(d_src); cudaFree(d_ids); cudaFree(d_dst); cudaFree(d_wide);
    return (got == want_rows && same_bits && live && stride_live) ? 0 : 1;
}

/// The startup path gates, with and without a released full head. ik2_main.cu reads a Mat's layout through
/// ik2::hv::blocks_layout() (a template over exactly these members), so the test carries a stand-in rather
/// than reaching into main()'s Model. This is the guard for the B1 defect: compact-only frees the full
/// head's rows, and a gate that then reads M.out_w answers "not kept as blocks" and loses the resident path
/// and DSpark. The engine checks the same predicate and dies; here it is checked without a model.
int check_path_gate() {
    struct FakeMat { const void* q8, *q8d, *raw, *f16; };
    const FakeMat full_q8{(const void*) 1, (const void*) 2, nullptr, nullptr};   // the head as loaded (planar Q8)
    const FakeMat released{nullptr, nullptr, nullptr, nullptr};                  // after release_full_head()
    const FakeMat sub_q8{(const void*) 3, (const void*) 4, nullptr, nullptr};    // the gathered rows, same layout
    const FakeMat full_fp16{nullptr, nullptr, nullptr, (const void*) 5};         // an FP16 head: never resident
    int bad = 0;
    auto check = [&](const char* what, bool got, bool want) {
        std::printf("path gate %-52s %s\n", what, got == want ? "ok"
                                                              : "WRONG (wanted the other verdict)");
        if (got != want) ++bad;
    };
    // the layout answer itself
    check("full head as planar Q8 -> blocks", ik2::hv::blocks_layout(full_q8), true);
    check("released head (what B1 read) -> not blocks", ik2::hv::blocks_layout(released), false);
    check("FP16 head -> not blocks", ik2::hv::blocks_layout(full_fp16), false);
    // the guard the engine runs at both gates and right after the release
    check("B1 caught: released head moved the head term",
          ik2::hv::head_mode_moved_gate(ik2::hv::blocks_layout(released), ik2::hv::blocks_layout(full_q8)), true);
    check("fixed: the compact rows keep the head term",
          ik2::hv::head_mode_moved_gate(ik2::hv::blocks_layout(sub_q8), ik2::hv::blocks_layout(full_q8)), false);
    check("FP16 head in either mode: guard quiet",
          ik2::hv::head_mode_moved_gate(ik2::hv::blocks_layout(full_fp16), ik2::hv::blocks_layout(full_fp16)),
          false);
    // the verdicts: head-mode invariant once the term comes from the launches, and NOT invariant on B1's
    const bool resident_full = ik2::hv::resident_gate(true, ik2::hv::blocks_layout(full_q8), true);
    check("resident: full head -> on", resident_full, true);
    check("resident: compact rows -> same verdict",
          resident_full == ik2::hv::resident_gate(true, ik2::hv::blocks_layout(sub_q8), true), true);
    check("resident: released-head verdict differs (the regression)",
          resident_full == ik2::hv::resident_gate(true, ik2::hv::blocks_layout(released), true), false);
    check("resident: an expert missing keeps it off (guard stays quiet)",
          ik2::hv::resident_gate(false, true, true), false);
    check("resident: a layer kept as FP16 keeps it off", ik2::hv::resident_gate(true, true, false), false);
    check("offload: blocks -> on", ik2::hv::offload_gate(true, true), true);
    check("offload: FP16 head -> off (with or without a subset)", ik2::hv::offload_gate(false, true), false);
    return bad;
}

}   // namespace

int main() {
    int bad = check_path_gate();   // (host logic: no device, so it fails the same way everywhere)
    cudaStream_t s;
    cuda_check(cudaStreamCreate(&s));
    bad += check_gather_rows(s, 50, 34);      // (the Q8_0 block row of K = 32: the byte path)
    bad += check_gather_rows(s, 50, 64);      // (the word path)
    bad += check_planar_pair(s);              // (gather_head's planar Q8: values + scales, one id list)
    bad += check_block_head_gather(s, ik2::k::kQ6_K, "Q6_K");   // (a head kept as its GGUF blocks: the byte path)
    bad += check_block_head_gather(s, ik2::k::kQ8_0, "Q8_0");   // (the same, non-planar Q8_0 rows: the word path)
    bad += check_gather_cols(s);              // (ik2::draft::apply_subset's column-major fold_w)
    bad += check_remap(s);                    // (the per-step compact -> canonical remap, direction pinned)
    cudaStreamDestroy(s);
    std::printf(bad ? "ik2_head_vocab_test: %d FAILED\n" : "ik2_head_vocab_test: PASS\n", bad);
    return bad ? 1 : 0;
}
