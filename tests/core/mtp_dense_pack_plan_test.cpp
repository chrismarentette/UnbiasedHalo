// tests/core/mtp_dense_pack_plan_test.cpp - unbiased-halo:183b72: the host gate for the MTP drafter's dense
// Q8_0 packed-copy plan. Pure host, CPU only, no GPU: it includes include/strata/core/mtp_dense_pack_plan.hpp
// directly (ZERO shadow copies) and pins
//   1. the real dense.txt table (q4_lite geometry, include/strata/core/geometries/q4_lite.hpp: n_embd 2048,
//      16 heads, 2 KV heads, head_dim 256; shapes from src/core/mtp.cpp's native_mmvq calls and tools/mtp_rt.py):
//      fc / q_proj / o_proj selected, k/v (n_out = NKV * HD = 512) and the non-allowlisted rows excluded;
//   2. the eligibility boundaries on both sides, mirroring native_q8_0_packed_eligible EXACTLY
//      (src/kernels/cuda/native_mmvq.cu: n_in / 32 >= 2 * WARPS * WARP / 8 = 32 blocks, NOT 64;
//      n_in <= Q8P_PERSIST_MAX_IN = 4096; n_out >= 2048);
//   3. the suppressions: switch off -> empty, --mtp-q4 -> empty, non-q8_0 kind, declared-bytes mismatch,
//      out-of-bounds slices, duplicate names (first row wins, one registration per key);
//   4. the two planted negative controls - a gate whose controls never went RED proves nothing:
//        g++/clang++ -DSTRATA_NEGCTL_MTP_Q4_BYPASS   must exit NON-ZERO (the --mtp-q4 guard broken)
//        g++/clang++ -DSTRATA_NEGCTL_MTP_ELIG_BYPASS must exit NON-ZERO (the eligibility guard broken)
#include "strata/core/mtp_dense_pack_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::core;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

// The Q8_0 payload bytes of one tensor (34 bytes per 32 values, GGML order cols = n_in, rows = n_out):
// the same (n_in / 32) truncation as tools/mtp_rt.py's q8_0() writer and mtp_dense_q8_packed_bytes.
uint64_t q8_bytes(int64_t n_in, int64_t n_out) { return (uint64_t) (n_in / 32) * (uint64_t) n_out * 34ull; }

// Append a row at the next 256-byte-aligned offset of the simulated dense.bin and return the new size.
uint64_t add_row(std::vector<MtpDenseRow>& rows, uint64_t off, const std::string& name, const std::string& kind,
                 int64_t rows_n_out, int64_t cols_n_in) {
    const uint64_t bytes = (kind == "q8_0") ? q8_bytes(cols_n_in, rows_n_out)
                                            : (uint64_t) rows_n_out * (uint64_t) cols_n_in * 2;   // f32/bf16: any size
    rows.push_back({name, kind, rows_n_out, cols_n_in, off, bytes});
    return (off + bytes + 255) & ~(uint64_t) 255;
}

// The real MTP dense.txt table, q4_lite geometry (n_embd = 2048, NH = 16, NKV = 2, HD = 256):
// fc / q_proj / o_proj are allow-listed AND eligible (q_proj: n_out = NH * 2 * HD = 8192, n_in = 2048,
// src/core/mtp.cpp record_front/record_rest's native_mmvq calls); k/v are n_out = NKV * HD = 512.
struct RealTable {
    std::vector<MtpDenseRow> rows;
    uint64_t blob_bytes = 0;
};

RealTable real_table() {
    RealTable t;
    uint64_t off = 0;
    off = add_row(t.rows, off, "pre_fc_norm_embedding.weight", "f32", 2048, 1);
    off = add_row(t.rows, off, "pre_fc_norm_hidden.weight", "f32", 2048, 1);
    off = add_row(t.rows, off, "fc_embedding.weight", "q8_0", 2048, 2048);
    off = add_row(t.rows, off, "fc_hidden.weight", "q8_0", 2048, 2048);
    off = add_row(t.rows, off, "self_attn.q_proj.weight", "q8_0", 8192, 2048);
    off = add_row(t.rows, off, "self_attn.k_proj.weight", "q8_0", 512, 2048);
    off = add_row(t.rows, off, "self_attn.v_proj.weight", "q8_0", 512, 2048);
    off = add_row(t.rows, off, "self_attn.o_proj.weight", "q8_0", 2048, 4096);
    off = add_row(t.rows, off, "self_attn.indexer.index_qk_proj.weight", "q8_0", 2048, 2048);  // not allow-listed
    off = add_row(t.rows, off, "mlp.shared_expert.gate_proj.weight", "q8_0", 512, 2048);
    off = add_row(t.rows, off, "mlp.shared_expert.up_proj.weight", "q8_0", 512, 2048);
    off = add_row(t.rows, off, "mlp.shared_expert.down_proj.weight", "q8_0", 2048, 512);
    off = add_row(t.rows, off, "attn_hyper_connection.input_mix_weight_down.weight", "bf16", 256, 8192);
    t.blob_bytes = off;
    return t;
}

void test_real_table() {
    const RealTable t = real_table();
    const auto plan = plan_mtp_dense_packed(t.rows, t.blob_bytes, true, false);
    check(plan.size() == 4, "real table: exactly fc_embedding, fc_hidden, q_proj, o_proj selected");
    const char* want[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight",
                          "self_attn.o_proj.weight"};
    const int want_in[] = {2048, 2048, 2048, 4096};
    const int want_out[] = {2048, 2048, 8192, 2048};
    const size_t row_of[] = {2, 3, 4, 7};   // dense.txt row index of each planned tensor
    for (size_t i = 0; i < plan.size() && i < 4; ++i) {
        check(plan[i].name == want[i], "real table: plan order and names");
        check(plan[i].n_in == want_in[i] && plan[i].n_out == want_out[i], "real table: n_in / n_out (GGML order)");
        check(plan[i].packed_bytes == q8_bytes(plan[i].n_in, plan[i].n_out), "real table: packed bytes = Q8_0 payload");
        check(plan[i].src_off + plan[i].packed_bytes <= t.blob_bytes, "real table: slice inside the blob");
        check(plan[i].src_off == t.rows[row_of[i]].off, "real table: src_off matches dense.txt");
    }
    for (const auto& p : plan)
        check(p.name != "self_attn.k_proj.weight" && p.name != "self_attn.v_proj.weight",
              "real table: k/v (512 x 2048) excluded");
    // the non-allow-listed row with an otherwise-eligible shape (2048 x 2048) is excluded by the allow-list alone
    check(plan_mtp_dense_packed({t.rows[8]}, t.blob_bytes, true, false).empty(),
          "index_qk_proj (eligible shape, not allow-listed) excluded");
    // every f32 / bf16 row, allow-listed name or not, stays out
    bool kinds_ok = true;
    for (const auto& p : plan)
        for (const auto& r : t.rows)
            if (r.name == p.name && r.kind != "q8_0") kinds_ok = false;
    check(kinds_ok, "only q8_0 kinds planned");
}

// One synthetic allow-listed q8_0 row at offset 0 of a blob sized from it (or `override_bytes` / `override_off`
// for the malformed-row cases).
MtpDenseRow synthetic(const std::string& name, int64_t n_out, int64_t n_in, uint64_t blob_bytes,
                      uint64_t declared_bytes = 0, uint64_t off = 0) {
    const uint64_t bytes = declared_bytes ? declared_bytes : q8_bytes(n_in, n_out);
    (void) blob_bytes;
    return {name, "q8_0", n_out, n_in, off, bytes};
}

bool plans_row(const std::string& name, int64_t n_out, int64_t n_in) {
    const uint64_t blob = q8_bytes(n_in > 0 ? ((n_in + 31) / 32) * 32 : 32, n_out > 0 ? n_out : 1) + 4096;
    const auto plan = plan_mtp_dense_packed({synthetic(name, n_out, n_in, blob)}, blob, true, false);
    return plan.size() == 1;
}

void test_boundaries() {
    // mtp_dense_pack_eligible mirrors native_q8_0_packed_eligible exactly (native_mmvq.cu):
    // n_in > 0, n_in % 32 == 0, n_in / 32 >= 32 (2 * WARPS * WARP / 8, WARPS = 4, WARP = 32 - NOT 64),
    // n_in <= 4096, n_out >= 2048.
    check(mtp_dense_pack_eligible(1024, 2048), "n_in 1024 (32 blocks, the real floor) eligible");
    check(!mtp_dense_pack_eligible(992, 2048), "n_in 992 (31 blocks) ineligible");
    check(mtp_dense_pack_eligible(2016, 2048), "n_in 2016 (63 blocks) eligible");
    check(mtp_dense_pack_eligible(2048, 2048), "n_in 2048 eligible");
    check(mtp_dense_pack_eligible(4096, 2048), "n_in 4096 (Q8P_PERSIST_MAX_IN) eligible");
    check(!mtp_dense_pack_eligible(4128, 2048), "n_in 4128 above Q8P_PERSIST_MAX_IN ineligible");
    check(!mtp_dense_pack_eligible(2050, 2048), "n_in % 32 != 0 ineligible");
    check(!mtp_dense_pack_eligible(0, 2048), "n_in 0 ineligible");
    check(!mtp_dense_pack_eligible(-2048, 2048), "negative n_in ineligible");
    check(mtp_dense_pack_eligible(2048, 2048), "n_out 2048 eligible");
    check(!mtp_dense_pack_eligible(2048, 2047), "n_out 2047 ineligible");
    check(!mtp_dense_pack_eligible(2048, 512), "n_out 512 (the K/V rows) ineligible");
    // the same boundaries THROUGH the plan, so the eligibility guard itself is on the critical path
    check(plans_row("fc_hidden.weight", 2048, 2048), "plan: 2048 x 2048 selected");
    check(plans_row("fc_hidden.weight", 2048, 4096), "plan: n_in 4096 boundary selected");
    check(!plans_row("fc_hidden.weight", 2047, 2048), "plan: n_out 2047 rejected");
    check(!plans_row("fc_hidden.weight", 2048, 4128), "plan: n_in 4128 rejected");
    check(!plans_row("fc_hidden.weight", 2048, 2050), "plan: n_in % 32 != 0 rejected");
    check(!plans_row("fc_hidden.weight", 2048, 992), "plan: n_in 992 (31 blocks) rejected");
    check(!plans_row("self_attn.k_proj.weight", 512, 2048), "plan: k/v 512 x 2048 rejected");
    check(plans_row("self_attn.q_proj.weight", 8192, 2048), "plan: q_proj 8192 x 2048 selected");
}

void test_suppressions() {
    const RealTable t = real_table();
    check(plan_mtp_dense_packed(t.rows, t.blob_bytes, false, false).empty(),
          "packed_enabled = false -> empty plan (STRATA_Q8_PACKED off keeps the unpacked path)");
    check(plan_mtp_dense_packed(t.rows, t.blob_bytes, true, true).empty(),
          "--mtp-q4 active -> empty plan (Q4_0 copies replace the Q8_0 reads; registering them would repack dead bytes)");
    check(plan_mtp_dense_packed(t.rows, t.blob_bytes, false, true).empty(), "both off -> empty plan");
    check(plan_mtp_dense_packed({}, t.blob_bytes, true, false).empty(), "empty table -> empty plan");

    // out-of-bounds slice: the tensor ends one byte past the blob
    {
        const uint64_t blob = 2048;
        const MtpDenseRow r = synthetic("fc_hidden.weight", 2048, 2048, blob, q8_bytes(2048, 2048), blob);
        check(plan_mtp_dense_packed({r}, blob, true, false).empty(), "slice past the blob end rejected");
        const MtpDenseRow r2 = synthetic("fc_hidden.weight", 2048, 2048, blob, q8_bytes(2048, 2048), blob + 1);
        check(plan_mtp_dense_packed({r2}, blob, true, false).empty(), "offset past the blob end rejected");
        const MtpDenseRow r3 = synthetic("fc_hidden.weight", 2048, 2048, blob, ~0ull, 0);
        check(plan_mtp_dense_packed({r3}, blob, true, false).empty(), "bytes overflow guard rejects");
    }
    // declared bytes disagree with the Q8_0 payload: not a clean tensor, rejected
    {
        const uint64_t blob = q8_bytes(2048, 2048) + 4096;
        const MtpDenseRow r = synthetic("fc_hidden.weight", 2048, 2048, blob, q8_bytes(2048, 2048) + 34);
        check(plan_mtp_dense_packed({r}, blob, true, false).empty(), "declared-bytes mismatch rejected");
    }
    // duplicate tensor name: the FIRST row wins (MtpDrafter::q8()'s first-match lookup), exactly one plan item
    {
        std::vector<MtpDenseRow> rows;
        uint64_t off = 0;
        off = add_row(rows, off, "fc_hidden.weight", "q8_0", 2048, 2048);
        const uint64_t first_off = rows.back().off;
        const uint64_t second_off = off;
        off = add_row(rows, off, "fc_hidden.weight", "q8_0", 2048, 2048);
        off = add_row(rows, off, "fc_embedding.weight", "q8_0", 2048, 2048);
        const auto plan = plan_mtp_dense_packed(rows, off, true, false);
        check(plan.size() == 2, "duplicate name -> one item per key");
        bool first_wins = plan.size() == 2 && plan[0].name == "fc_hidden.weight" && plan[0].src_off == first_off &&
                          plan[0].src_off != second_off && plan[1].name == "fc_embedding.weight";
        check(first_wins, "duplicate name -> the first row (q8()'s lookup target) is the registered key");
    }
    // a zero / negative-shape row cannot crash the plan
    {
        const std::vector<MtpDenseRow> rows = {{"fc_hidden.weight", "q8_0", 0, 2048, 0, 0},
                                               {"fc_hidden.weight", "q8_0", 2048, -2048, 0, 0},
                                               {"fc_hidden.weight", "q8_0", -2048, 2048, 0, 0}};
        check(plan_mtp_dense_packed(rows, 1 << 20, true, false).empty(), "zero / negative shapes rejected");
    }
}

}  // namespace

int main() {
    test_real_table();
    test_boundaries();
    test_suppressions();
    std::printf("mtp_dense_pack_plan_test: PASS (%d checks)\n", checks);
    return 0;
}
