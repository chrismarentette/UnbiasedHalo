// tests/test_nc_check_batch_ulp.cpp - Host-only unit, parity, diagnostic, and source-wiring test
// for --check-batch per-buffer ULP-tolerant float verification (unbiased-halo:abff7e, F-A + F-C).
//
// Zero CUDA/HIP dependencies; compiles cleanly under both g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//
// Planted negative controls (each MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_NC_CHECK_BATCH_IGNORE_ULP    bypass per-buffer ULP threshold checks
//   -DSTRATA_NEGCTL_NC_CHECK_BATCH_IGNORE_EXACT  bypass exact token/pos/mtp_pos/ckpt checks
#include "nc_multislot.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef NC_SRC_DIR
#define NC_SRC_DIR "third_party/strata-nemochonk/src/nemochonk"
#endif

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]\n", name);
    }
}

using strata::nemochonk::kNcCheckBatchBf16MaxUlp;
using strata::nemochonk::kNcCheckBatchF32MaxUlp;
using strata::nemochonk::NcBatchStateRunResult;
using strata::nemochonk::NcBufferUlpStat;
using strata::nemochonk::NcSlotCheckpointData;
using strata::nemochonk::NcSlotDsaSnapshot;
using strata::nemochonk::NcSlotGdpSnapshot;
using strata::nemochonk::NcSlotStateSnapshot;
using strata::nemochonk::NcStateBufFormat;
using strata::nemochonk::nc_bf16_is_finite;
using strata::nemochonk::nc_bf16_ordered;
using strata::nemochonk::nc_compare_buffer_ulp;
using strata::nemochonk::nc_f32_is_finite;
using strata::nemochonk::nc_f32_ordered;
using strata::nemochonk::nc_verify_batch_state_ulp;

uint16_t get_bf16(const std::vector<uint8_t>& buf, size_t idx) {
    uint16_t v = 0;
    std::memcpy(&v, buf.data() + idx * 2, 2);
    return v;
}

void set_bf16(std::vector<uint8_t>& buf, size_t idx, uint16_t v) {
    std::memcpy(buf.data() + idx * 2, &v, 2);
}

uint32_t get_f32_bits(const std::vector<uint8_t>& buf, size_t idx) {
    uint32_t v = 0;
    std::memcpy(&v, buf.data() + idx * 4, 4);
    return v;
}

void set_f32_bits(std::vector<uint8_t>& buf, size_t idx, uint32_t v) {
    std::memcpy(buf.data() + idx * 4, &v, 4);
}

std::vector<uint8_t> make_bf16_buf(size_t n, uint16_t base = 0x3F80u) {
    std::vector<uint8_t> b(n * 2, 0);
    for (size_t i = 0; i < n; ++i) {
        // Spread around finite normal bf16 values near [1.0, 2.0) / [-2.0, -1.0].
        const uint16_t sign = ((i % 5) == 0) ? 0x8000u : 0x0000u;
        const uint16_t val = static_cast<uint16_t>(sign | (base + static_cast<uint16_t>((i * 7u) & 0x007Fu)));
        set_bf16(b, i, val);
    }
    return b;
}

std::vector<uint8_t> make_f32_buf(size_t n, uint32_t base = 0x3F800000u) {
    std::vector<uint8_t> b(n * 4, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t sign = ((i % 3) == 0) ? 0x80000000u : 0x00000000u;
        const uint32_t val = sign | (base + static_cast<uint32_t>((i * 4099u) & 0x000FFFFFu));
        set_f32_bits(b, i, val);
    }
    return b;
}

uint16_t add_bf16_ulp(uint16_t bits, int delta) {
    const int o = static_cast<int>(nc_bf16_ordered(bits)) + delta;
    const uint16_t uo = static_cast<uint16_t>(o);
    return (uo & 0x8000u) ? static_cast<uint16_t>(uo & 0x7FFFu)
                          : static_cast<uint16_t>(0xFFFFu - uo);
}

uint32_t add_f32_ulp(uint32_t bits, int64_t delta) {
    const int64_t o = static_cast<int64_t>(nc_f32_ordered(bits)) + delta;
    const uint32_t uo = static_cast<uint32_t>(o);
    return (uo & 0x80000000u) ? (uo & 0x7FFFFFFFu)
                              : (0xFFFFFFFFu - uo);
}

NcBatchStateRunResult make_baseline_run(int seed, int cur_pos = 16, int mtp_pos = 15,
                                        bool mtp_loaded = true) {
    NcBatchStateRunResult r;
    r.tokens = {101 + seed, 202 + seed, 303 + seed, 404 + seed, 505 + seed, 606 + seed, 707 + seed, 808 + seed};
    r.state.cur_pos = cur_pos;
    r.state.mtp_loaded = mtp_loaded;
    r.state.mtp_pos = mtp_loaded ? mtp_pos : 0;

    const size_t kv_row_bytes = 16;   // 8 bf16 elems/row
    const size_t idx_row_bytes = 8;   // 4 bf16 elems/row
    r.state.dsa.resize(2);
    for (size_t l = 0; l < r.state.dsa.size(); ++l) {
        auto& d = r.state.dsa[l];
        d.kv_row_bytes = kv_row_bytes;
        d.idx_row_bytes = idx_row_bytes;
        d.kv_fmt = NcStateBufFormat::BF16;
        d.k = make_bf16_buf(static_cast<size_t>(cur_pos) * 8u, static_cast<uint16_t>(0x3F80u + (seed * 8) + l));
        d.v = make_bf16_buf(static_cast<size_t>(cur_pos) * 8u, static_cast<uint16_t>(0x4000u + (seed * 8) + l));
        d.idx_k = make_bf16_buf(static_cast<size_t>(cur_pos) * 4u, static_cast<uint16_t>(0x3E80u + (seed * 8) + l));
    }

    r.state.gdp.resize(2);
    for (size_t l = 0; l < r.state.gdp.size(); ++l) {
        auto& g = r.state.gdp[l];
        g.q_conv = make_bf16_buf(12, static_cast<uint16_t>(0x3F00u + (seed * 4) + l));
        g.k_conv = make_bf16_buf(12, static_cast<uint16_t>(0x3F10u + (seed * 4) + l));
        g.v_conv = make_bf16_buf(12, static_cast<uint16_t>(0x3F20u + (seed * 4) + l));
        g.ssm = make_f32_buf(16, 0x3F800000u + static_cast<uint32_t>((seed * 64 + l) * 2048));
    }

    r.state.has_mtp_kv = mtp_loaded;
    if (mtp_loaded) {
        auto& m = r.state.mtp_kv;
        m.kv_row_bytes = kv_row_bytes;
        m.idx_row_bytes = idx_row_bytes;
        m.kv_fmt = NcStateBufFormat::BF16;
        m.k = make_bf16_buf(static_cast<size_t>(mtp_pos) * 8u, static_cast<uint16_t>(0x3F40u + seed * 8));
        m.v = make_bf16_buf(static_cast<size_t>(mtp_pos) * 8u, static_cast<uint16_t>(0x3FC0u + seed * 8));
        m.idx_k = make_bf16_buf(static_cast<size_t>(mtp_pos) * 4u, static_cast<uint16_t>(0x3EC0u + seed * 8));
    }

    NcSlotCheckpointData cp;
    cp.pos = 8;
    cp.mtp_pos = mtp_loaded ? 7 : 0;
    cp.tokens = {1, 17 + seed, 54 + seed, 91 + seed, 128 + seed, 165 + seed, 202 + seed, 239 + seed};
    r.state.checkpoints.push_back(std::move(cp));
    return r;
}

void test_ordered_ulp_primitives() {
    check(nc_bf16_ordered(0x3F80u) - nc_bf16_ordered(0x3F7Fu) == 1u, "bf16_exp_boundary_1ulp");
    check(nc_bf16_ordered(0x0000u) - nc_bf16_ordered(0x8000u) == 1u, "bf16_signed_zero_1ulp");
    check(nc_bf16_is_finite(0x3F80u), "bf16_normal_finite");
    check(!nc_bf16_is_finite(0x7F80u), "bf16_pos_inf_nonfinite");
    check(!nc_bf16_is_finite(0xFF80u), "bf16_neg_inf_nonfinite");
    check(!nc_bf16_is_finite(0x7FC0u), "bf16_nan_nonfinite");

    check(nc_f32_ordered(0x3F800000u) - nc_f32_ordered(0x3F7FFFFFu) == 1u, "f32_exp_boundary_1ulp");
    check(nc_f32_ordered(0x00000000u) - nc_f32_ordered(0x80000000u) == 1u, "f32_signed_zero_1ulp");
    check(nc_f32_is_finite(0x3F800000u), "f32_normal_finite");
    check(!nc_f32_is_finite(0x7F800000u), "f32_pos_inf_nonfinite");
    check(!nc_f32_is_finite(0xFF800000u), "f32_neg_inf_nonfinite");
    check(!nc_f32_is_finite(0x7FC00000u), "f32_nan_nonfinite");

    // Roundtrip check on add_bf16_ulp / add_f32_ulp.
    check(add_bf16_ulp(0x3F80u, 1) == 0x3F81u, "bf16_add_1ulp");
    check(add_bf16_ulp(0x3F80u, -1) == 0x3F7Fu, "bf16_sub_1ulp_cross_exp");
    check(add_f32_ulp(0x3F800000u, 1024) == 0x3F800400u, "f32_add_1024ulp");
    check(add_f32_ulp(0x3F800000u, -1) == 0x3F7FFFFFu, "f32_sub_1ulp_cross_exp");
}

void test_case_a_sub_tolerance_noise_passes() {
    // (a) Small sub-tolerance ULP noise passes with exact tokens/pos/mtp_pos/ckpts.
    const NcBatchStateRunResult solo = make_baseline_run(0);
    NcBatchStateRunResult multi = solo;

    // Identical baseline passes with max_abs_ulp == 0 and first_diff_region=none.
    const auto v0 = nc_verify_batch_state_ulp("slot0", solo, multi);
    check(v0.ok, "exact_identical_ok");
    check(v0.max_abs_ulp_bf16 == 0u && v0.max_abs_ulp_f32 == 0u, "exact_identical_zero_ulp");
    check(v0.first_diff_region.empty(), "exact_identical_no_diff_region");
    check(v0.buffer_lines.empty(), "exact_identical_no_diff_lines");
    check(v0.detail.find("PASS") != std::string::npos, "exact_detail_pass");

    // Inject sub-tolerance noise across DSA K/V/idx, GDP conv, MTP K/V/idx (bf16 <= 4 ULP),
    // and GDP SSM (f32 <= 1024 ULP), including an exponent-boundary crossing (-1 ULP from 1.0).
    set_bf16(multi.state.dsa[0].k, 19, add_bf16_ulp(get_bf16(multi.state.dsa[0].k, 19), 2));
    set_bf16(multi.state.dsa[1].v, 5, add_bf16_ulp(get_bf16(multi.state.dsa[1].v, 5), -static_cast<int>(kNcCheckBatchBf16MaxUlp)));
    set_bf16(multi.state.dsa[0].idx_k, 1, add_bf16_ulp(get_bf16(multi.state.dsa[0].idx_k, 1), 1));
    set_bf16(multi.state.gdp[0].q_conv, 3, add_bf16_ulp(get_bf16(multi.state.gdp[0].q_conv, 3), 3));
    set_bf16(multi.state.gdp[1].k_conv, 0, add_bf16_ulp(get_bf16(multi.state.gdp[1].k_conv, 0), -1));
    set_bf16(multi.state.gdp[1].v_conv, 7, add_bf16_ulp(get_bf16(multi.state.gdp[1].v_conv, 7), 4));
    set_bf16(multi.state.mtp_kv.k, 10, add_bf16_ulp(get_bf16(multi.state.mtp_kv.k, 10), 2));
    set_bf16(multi.state.mtp_kv.v, 2, add_bf16_ulp(get_bf16(multi.state.mtp_kv.v, 2), -2));
    set_bf16(multi.state.mtp_kv.idx_k, 4, add_bf16_ulp(get_bf16(multi.state.mtp_kv.idx_k, 4), 1));
    set_f32_bits(multi.state.gdp[0].ssm, 6, add_f32_ulp(get_f32_bits(multi.state.gdp[0].ssm, 6), 512));
    set_f32_bits(multi.state.gdp[1].ssm, 11, add_f32_ulp(get_f32_bits(multi.state.gdp[1].ssm, 11), -static_cast<int64_t>(kNcCheckBatchF32MaxUlp)));

    // Also test signed zero (+0.0 vs -0.0 => 1 ULP).
    set_bf16(multi.state.dsa[1].k, 0, 0x8000u);
    NcBatchStateRunResult solo_z = solo;
    set_bf16(solo_z.state.dsa[1].k, 0, 0x0000u);

    const auto v = nc_verify_batch_state_ulp("slot0", solo_z, multi);
    check(v.ok, "sub_tol_noise_ok");
    check(v.tokens_exact && v.pos_exact && v.mtp_loaded_exact && v.mtp_pos_exact && v.ckpts_exact,
          "sub_tol_exact_metadata");
    check(v.buffers_ok && v.n_buffers_failed == 0, "sub_tol_buffers_ok");
    check(v.max_abs_ulp_bf16 == kNcCheckBatchBf16MaxUlp, "sub_tol_bf16_exact_max_ulp");
    check(v.max_abs_ulp_f32 == kNcCheckBatchF32MaxUlp, "sub_tol_f32_exact_max_ulp");
    check(v.first_diff_region == "dsa[0].k:row=2,elem=19", "sub_tol_first_diff_region");
    check(v.detail.find("bf16_max_ulp=4/4") != std::string::npos, "sub_tol_detail_bf16");
    check(v.detail.find("f32_max_ulp=1024/1024") != std::string::npos, "sub_tol_detail_f32");
    check(v.detail.find("first_diff_region=dsa[0].k:row=2,elem=19") != std::string::npos,
          "sub_tol_detail_first_diff");
    check(v.buffer_lines.size() == 12u, "sub_tol_per_buffer_diag_lines");

    // Exponent boundary crossing bf16: 1.0 -> 0.99609375 (1 ULP).
    std::vector<uint8_t> a(2), b(2);
    set_bf16(a, 0, 0x3F80u);
    set_bf16(b, 0, 0x3F7Fu);
    const NcBufferUlpStat bs = nc_compare_buffer_ulp("b", a, b, NcStateBufFormat::BF16, 2);
    check(bs.ok && bs.max_abs_ulp == 1u && bs.first_diff_row == 0 && bs.first_diff_elem == 0,
          "bf16_cross_exp_passes");

    // Bytes fallback (for non-BF16 KV like q8_0/q4_0): exact passes.
    std::vector<uint8_t> qb = {0x01, 0x02, 0x7F, 0xAA};
    const NcBufferUlpStat q_ok = nc_compare_buffer_ulp("dsa[0].k", qb, qb, NcStateBufFormat::BYTES, 4);
    check(q_ok.ok && q_ok.max_abs_ulp == 0u, "bytes_fallback_exact_pass");
}

void test_case_b_gross_corruption_trips_red() {
    // (b) Gross float corruption / slot-aliasing / stale-page / rollback mismatch trips max_abs_ulp RED.
    const NcBatchStateRunResult solo = make_baseline_run(0);

    // b1: bf16 just over tolerance (+5 ULP on DSA K).
    {
        NcBatchStateRunResult multi = solo;
        set_bf16(multi.state.dsa[0].k, 17, add_bf16_ulp(get_bf16(multi.state.dsa[0].k, 17),
                                                        static_cast<int>(kNcCheckBatchBf16MaxUlp + 1u)));
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok, "b1_bf16_over_tol_red");
        check(!v.buffers_ok, "b1_buffers_fail");
        check(v.max_abs_ulp_bf16 == kNcCheckBatchBf16MaxUlp + 1u, "b1_max_ulp_5");
        check(v.first_fail_region == "dsa[0].k:row=2,elem=17", "b1_first_fail_region");
        check(v.detail.find("FAIL") != std::string::npos, "b1_detail_fail");
    }

    // b2: f32 just over tolerance (+1025 ULP on GDP SSM).
    {
        NcBatchStateRunResult multi = solo;
        set_f32_bits(multi.state.gdp[1].ssm, 9, add_f32_ulp(get_f32_bits(multi.state.gdp[1].ssm, 9),
                                                            static_cast<int64_t>(kNcCheckBatchF32MaxUlp + 1u)));
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.buffers_ok, "b2_f32_over_tol_red");
        check(v.max_abs_ulp_f32 == kNcCheckBatchF32MaxUlp + 1u, "b2_max_ulp_1025");
        check(v.first_fail_region == "gdp[1].ssm:elem=9", "b2_first_fail_region");
    }

    // b3: slot-aliasing (copy slot 1's state buffers into slot 0's DSA K / GDP SSM).
    {
        const NcBatchStateRunResult other_slot = make_baseline_run(1);
        NcBatchStateRunResult multi = solo;
        multi.state.dsa[0].k = other_slot.state.dsa[0].k;
        const auto v_dsa = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v_dsa.ok && v_dsa.max_abs_ulp_bf16 > kNcCheckBatchBf16MaxUlp, "b3_slot_alias_dsa_red");
        check(v_dsa.first_fail_region.find("dsa[0].k:") == 0, "b3_slot_alias_dsa_region");

        multi = solo;
        multi.state.gdp[0].ssm = other_slot.state.gdp[0].ssm;
        const auto v_ssm = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v_ssm.ok && v_ssm.max_abs_ulp_f32 > kNcCheckBatchF32MaxUlp, "b3_slot_alias_ssm_red");
        check(v_ssm.first_fail_region.find("gdp[0].ssm:") == 0, "b3_slot_alias_ssm_region");
    }

    // b4: stale-page in MTP KV.
    {
        NcBatchStateRunResult multi = solo;
        set_bf16(multi.state.mtp_kv.k, 24, static_cast<uint16_t>(get_bf16(multi.state.mtp_kv.k, 24) ^ 0x0400u));
        const auto v = nc_verify_batch_state_ulp("slot1", solo, multi);
        check(!v.ok && !v.buffers_ok, "b4_stale_mtp_page_red");
        check(v.first_fail_region == "mtp.k:row=3,elem=24", "b4_stale_mtp_region");
    }

    // b5: rollback mismatch in GDP conv state.
    {
        NcBatchStateRunResult multi = solo;
        set_bf16(multi.state.gdp[0].v_conv, 5, static_cast<uint16_t>(get_bf16(multi.state.gdp[0].v_conv, 5) ^ 0x0200u));
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.buffers_ok, "b5_gdp_rollback_red");
        check(v.first_fail_region == "gdp[0].v_conv:elem=5", "b5_gdp_rollback_region");
    }

    // b6: NaN and Inf always fail (even identical NaN/NaN).
    {
        NcBatchStateRunResult s_nan = solo;
        NcBatchStateRunResult m_nan = solo;
        set_bf16(s_nan.state.dsa[0].v, 3, 0x7FC0u);
        set_bf16(m_nan.state.dsa[0].v, 3, 0x7FC0u);
        const auto v_bf16_nan = nc_verify_batch_state_ulp("slot0", s_nan, m_nan);
        check(!v_bf16_nan.ok && !v_bf16_nan.buffers_ok && v_bf16_nan.max_abs_ulp_bf16 == UINT64_MAX,
              "b6_bf16_nan_red");

        NcBatchStateRunResult m_inf = solo;
        set_f32_bits(m_inf.state.gdp[0].ssm, 2, 0x7F800000u);
        const auto v_f32_inf = nc_verify_batch_state_ulp("slot0", solo, m_inf);
        check(!v_f32_inf.ok && !v_f32_inf.buffers_ok && v_f32_inf.max_abs_ulp_f32 == UINT64_MAX,
              "b6_f32_inf_red");
    }

    // b7: bytes fallback (non-BF16 KV) fails on any single byte mismatch.
    {
        NcBatchStateRunResult s_q8 = solo;
        s_q8.state.dsa[0].kv_fmt = NcStateBufFormat::BYTES;
        NcBatchStateRunResult m_q8 = s_q8;
        m_q8.state.dsa[0].k[7] ^= 0x01u;
        const auto v = nc_verify_batch_state_ulp("slot0", s_q8, m_q8);
        check(!v.ok && !v.buffers_ok && v.max_abs_ulp_bytes == 1u, "b7_bytes_fallback_red");
    }

    // b8: buffer size mismatch & unaligned size fail cleanly.
    {
        NcBatchStateRunResult m_sz = solo;
        m_sz.state.dsa[0].k.pop_back();
        m_sz.state.dsa[0].k.pop_back();
        const auto v_sz = nc_verify_batch_state_ulp("slot0", solo, m_sz);
        check(!v_sz.ok && !v_sz.buffers_ok, "b8_size_mismatch_red");

        std::vector<uint8_t> odd = {0x00, 0x3F, 0x01};
        const NcBufferUlpStat st_odd = nc_compare_buffer_ulp("odd", odd, odd, NcStateBufFormat::BF16, 2);
        check(!st_odd.ok && st_odd.size_mismatch, "b8_unaligned_bf16_red");
    }
}

void test_case_c_exact_metadata_mismatch_trips_red() {
    // (c) token / cur_pos / mtp_loaded / mtp_pos / checkpoint mismatch trips RED even with 0-ULP floats.
    const NcBatchStateRunResult solo = make_baseline_run(0);

    // Token flip.
    {
        NcBatchStateRunResult multi = solo;
        multi.tokens[3] += 1;
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.tokens_exact && v.first_diff_token_idx == 3, "c1_token_flip_red");
    }

    // Token length mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.tokens.pop_back();
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.tokens_exact && v.first_diff_token_idx == static_cast<int>(multi.tokens.size()),
              "c2_token_len_red");
    }

    // cur_pos mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.state.cur_pos += 1;
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.pos_exact, "c3_cur_pos_red");
    }

    // mtp_loaded mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.state.mtp_loaded = false;
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.mtp_loaded_exact, "c4_mtp_loaded_red");
    }

    // mtp_pos mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.state.mtp_pos -= 1;
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.mtp_pos_exact, "c5_mtp_pos_red");
    }

    // Checkpoint count mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.state.checkpoints.clear();
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.ckpts_exact && v.first_diff_ckpt_idx == 0, "c6_ckpt_count_red");
    }

    // Checkpoint pos mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.state.checkpoints[0].pos += 1;
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.ckpts_exact && v.first_diff_ckpt_idx == 0, "c7_ckpt_pos_red");
    }

    // Checkpoint mtp_pos mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.state.checkpoints[0].mtp_pos += 1;
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.ckpts_exact && v.first_diff_ckpt_idx == 0, "c8_ckpt_mtp_pos_red");
    }

    // Checkpoint token mismatch.
    {
        NcBatchStateRunResult multi = solo;
        multi.state.checkpoints[0].tokens[2] += 1;
        const auto v = nc_verify_batch_state_ulp("slot0", solo, multi);
        check(!v.ok && !v.ckpts_exact && v.first_diff_ckpt_idx == 0, "c9_ckpt_token_red");
    }
}

std::string slurp(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_source_wiring() {
    const std::string base = NC_SRC_DIR;
    const std::string ms_hpp = slurp(base + "/nc_multislot.hpp");
    const std::string eng_hpp = slurp(base + "/nc_engine.hpp");
    const std::string eng_cu = slurp(base + "/nc_engine.cu");
    const std::string main_cpp = slurp(base + "/nc_main.cpp");

    check(!ms_hpp.empty() && !eng_hpp.empty() && !eng_cu.empty() && !main_cpp.empty(), "src_readable");
    check(ms_hpp.find("getenv(") == std::string::npos, "zero_env_reads_multislot");
    check(ms_hpp.find("STRATA_CHECK_BATCH") == std::string::npos, "no_strata_check_batch_env");
    check(eng_hpp.find("capture_slot_state_snapshot(") != std::string::npos, "engine_hpp_declares_snapshot");
    check(eng_cu.find("NcEngine::capture_slot_state_snapshot(") != std::string::npos, "engine_cu_defines_snapshot");
    check(main_cpp.find("capture_slot_state_snapshot(") != std::string::npos, "main_captures_snapshot");
    check(main_cpp.find("nc_verify_batch_state_ulp(") != std::string::npos, "main_uses_ulp_verifier");
    check(main_cpp.find("nc_verify_batch_parity(") == std::string::npos, "main_replaced_raw_sha256_verify");
}

}  // namespace

int main() {
    test_ordered_ulp_primitives();
    test_case_a_sub_tolerance_noise_passes();
    test_case_b_gross_corruption_trips_red();
    test_case_c_exact_metadata_mismatch_trips_red();
    test_source_wiring();
    std::printf("nc_check_batch_ulp: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
