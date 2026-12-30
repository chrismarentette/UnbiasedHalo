// tests/test_nc_multislot_p1.cpp - Host-only unit, parity, and source-wiring test for
// strata-nemochonk Multi-Slot Phase 1 per-slot mutable state isolation (unbiased-halo:6cc0d7).
//
// Zero CUDA/HIP dependencies; compiles cleanly under both g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//
// Planted negative controls (each MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_NC_ALIAS_SLOT1_SSM
//   -DSTRATA_NEGCTL_NC_ALIAS_DSA_KCACHE
//   -DSTRATA_NEGCTL_NC_GLOBAL_MTP_POS
//   -DSTRATA_NEGCTL_NC_HTTP_DROP_IMAGE_TOKENS (4f01d6 vision prompt accounting)
#include "nc_multislot.hpp"

#include <algorithm>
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

using strata::nemochonk::NcBatchRunResult;
using strata::nemochonk::NcHttpSlotSnapshot;
using strata::nemochonk::NcSha256;
using strata::nemochonk::NcSlotCheckpointTag;
using strata::nemochonk::NcSlotDsaBytes;
using strata::nemochonk::NcSlotGdpBytes;
using strata::nemochonk::NcSlotPtrSet;
using strata::nemochonk::nc_check_slot_isolation_ptrs;
using strata::nemochonk::nc_format_props_json;
using strata::nemochonk::nc_format_slots_json;
using strata::nemochonk::nc_hash_slot_state_sha256;
using strata::nemochonk::nc_http_effective_prompt_tokens;
using strata::nemochonk::nc_select_sticky_slot;
using strata::nemochonk::nc_sha256_hex;
using strata::nemochonk::nc_slot_mtp_pos_get;
using strata::nemochonk::nc_slot_mtp_pos_ref;
using strata::nemochonk::nc_verify_batch_parity;

// Minimal simulated per-slot state mirroring NcEngine::Impl::NcSlotState geometry:
// 32 GDP layers, 8 trunk DSA layers, 1 MTP DSA cache + mtp_pos, checkpoint ring, stats.
struct SimDsa {
    std::vector<uint8_t> k_buf;
    std::vector<uint8_t> v_buf;
    std::vector<uint8_t> idx_buf;
    uint8_t* k_cache = nullptr;
    uint8_t* v_cache = nullptr;
    uint8_t* idx_k_cache = nullptr;
};

struct SimGdp {
    std::vector<uint8_t> q_buf, k_buf, v_buf, s_buf;
    std::vector<uint8_t> qh_buf, kh_buf, vh_buf, sh_buf;
    uint8_t* q_conv = nullptr;
    uint8_t* k_conv = nullptr;
    uint8_t* v_conv = nullptr;
    uint8_t* ssm = nullptr;
    uint8_t* q_conv_hist = nullptr;
    uint8_t* k_conv_hist = nullptr;
    uint8_t* v_conv_hist = nullptr;
    uint8_t* ssm_hist = nullptr;
};

struct SimCkpt {
    int pos = 0;
    int mtp_pos = 0;
    std::vector<int> tokens;
};

struct SimStats {
    uint64_t lookups = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    void reset() { lookups = mtp_drafted = mtp_accepted = 0; }
};

struct SimSlot {
    int slot_id = 0;
    static constexpr int kDsaLayers = 8;
    static constexpr int kGdpLayers = 32;
    static constexpr size_t kKvRowBytes = 32;
    static constexpr size_t kIdxRowBytes = 16;
    static constexpr size_t kMaxPos = 64;
    static constexpr size_t kQBytes = 24;
    static constexpr size_t kKBytes = 24;
    static constexpr size_t kVBytes = 24;
    static constexpr size_t kSsmBytes = 64;

    std::vector<SimDsa> dsa;
    std::vector<SimGdp> gdp;
    SimDsa mtp_cache;
    int mtp_pos = 0;
    int cur_pos = 0;
    std::vector<int> active_tokens;
    std::vector<SimCkpt> checkpoints;
    std::vector<int> suffix_tokens;
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;
    std::vector<uint8_t> saved_last_h_buf;
    uint8_t* d_saved_last_h = nullptr;
    SimStats stats;

    void init_owned(int id) {
        slot_id = id;
        dsa.resize(kDsaLayers);
        for (auto& d : dsa) {
            d.k_buf.assign(kMaxPos * kKvRowBytes, 0);
            d.v_buf.assign(kMaxPos * kKvRowBytes, 0);
            d.idx_buf.assign(kMaxPos * kIdxRowBytes, 0);
            d.k_cache = d.k_buf.data();
            d.v_cache = d.v_buf.data();
            d.idx_k_cache = d.idx_buf.data();
        }
        gdp.resize(kGdpLayers);
        for (auto& g : gdp) {
            g.q_buf.assign(kQBytes, 0); g.k_buf.assign(kKBytes, 0);
            g.v_buf.assign(kVBytes, 0); g.s_buf.assign(kSsmBytes, 0);
            g.qh_buf.assign(kQBytes * 6, 0); g.kh_buf.assign(kKBytes * 6, 0);
            g.vh_buf.assign(kVBytes * 6, 0); g.sh_buf.assign(kSsmBytes * 6, 0);
            g.q_conv = g.q_buf.data(); g.k_conv = g.k_buf.data();
            g.v_conv = g.v_buf.data(); g.ssm = g.s_buf.data();
            g.q_conv_hist = g.qh_buf.data(); g.k_conv_hist = g.kh_buf.data();
            g.v_conv_hist = g.vh_buf.data(); g.ssm_hist = g.sh_buf.data();
        }
        mtp_cache.k_buf.assign(kMaxPos * kKvRowBytes, 0);
        mtp_cache.v_buf.assign(kMaxPos * kKvRowBytes, 0);
        mtp_cache.idx_buf.assign(kMaxPos * kIdxRowBytes, 0);
        mtp_cache.k_cache = mtp_cache.k_buf.data();
        mtp_cache.v_cache = mtp_cache.v_buf.data();
        mtp_cache.idx_k_cache = mtp_cache.idx_buf.data();
        saved_last_h_buf.assign(32, 0);
        d_saved_last_h = saved_last_h_buf.data();
    }

    void reset(int& global_mtp_pos) {
        cur_pos = 0;
        active_tokens.clear();
        checkpoints.clear();
        suffix_tokens.clear();
        mtp_accept_ema = 0.70;
        mtp_eff_depth = 3;
        mtp_cooldown = 0;
        stats.reset();
        nc_slot_mtp_pos_ref(*this, global_mtp_pos) = 0;
        for (auto& g : gdp) {
            std::memset(g.q_conv, 0, kQBytes);
            std::memset(g.k_conv, 0, kKBytes);
            std::memset(g.v_conv, 0, kVBytes);
            std::memset(g.ssm, 0, kSsmBytes);
        }
        std::memset(d_saved_last_h, 0, 32);
    }

    NcSlotPtrSet ptr_set() const {
        NcSlotPtrSet ps;
        ps.slot_id = slot_id;
        for (const auto& g : gdp) {
            ps.gdp_q_conv.push_back(g.q_conv);
            ps.gdp_k_conv.push_back(g.k_conv);
            ps.gdp_v_conv.push_back(g.v_conv);
            ps.gdp_ssm.push_back(g.ssm);
            ps.gdp_q_conv_hist.push_back(g.q_conv_hist);
            ps.gdp_k_conv_hist.push_back(g.k_conv_hist);
            ps.gdp_v_conv_hist.push_back(g.v_conv_hist);
            ps.gdp_ssm_hist.push_back(g.ssm_hist);
        }
        for (const auto& d : dsa) {
            ps.dsa_k_cache.push_back(d.k_cache);
            ps.dsa_v_cache.push_back(d.v_cache);
            ps.dsa_idx_k_cache.push_back(d.idx_k_cache);
        }
        ps.mtp_k_cache = mtp_cache.k_cache;
        ps.mtp_v_cache = mtp_cache.v_cache;
        ps.mtp_idx_k_cache = mtp_cache.idx_k_cache;
        ps.saved_last_h = d_saved_last_h;
        return ps;
    }

    int step_token(int tok, int& global_mtp_pos) {
        const size_t pos = static_cast<size_t>(cur_pos);
        uint32_t acc = static_cast<uint32_t>(tok) * 2654435761u;
        // Update all 32 GDP conv+SSM buffers deterministically.
        for (int gi = 0; gi < kGdpLayers; ++gi) {
            auto& g = gdp[static_cast<size_t>(gi)];
            for (size_t i = 0; i < kQBytes; ++i) g.q_conv[i] = static_cast<uint8_t>((g.q_conv[i] * 33u + tok + gi + i) & 0xFFu);
            for (size_t i = 0; i < kKBytes; ++i) g.k_conv[i] = static_cast<uint8_t>((g.k_conv[i] * 31u + tok + gi + i) & 0xFFu);
            for (size_t i = 0; i < kVBytes; ++i) g.v_conv[i] = static_cast<uint8_t>((g.v_conv[i] * 29u + tok + gi + i) & 0xFFu);
            for (size_t i = 0; i < kSsmBytes; ++i) g.ssm[i] = static_cast<uint8_t>((g.ssm[i] * 17u + tok + gi + i) & 0xFFu);
            acc ^= static_cast<uint32_t>(g.ssm[pos % kSsmBytes]) << (gi & 15);
        }
        // Write trunk DSA KV rows at pos.
        for (int di = 0; di < kDsaLayers; ++di) {
            auto& d = dsa[static_cast<size_t>(di)];
            for (size_t i = 0; i < kKvRowBytes; ++i) {
                d.k_cache[pos * kKvRowBytes + i] = static_cast<uint8_t>((acc + di + i) & 0xFFu);
                d.v_cache[pos * kKvRowBytes + i] = static_cast<uint8_t>((acc + di * 3 + i) & 0xFFu);
            }
            for (size_t i = 0; i < kIdxRowBytes; ++i) {
                d.idx_k_cache[pos * kIdxRowBytes + i] = static_cast<uint8_t>((acc ^ (di * 7u + i)) & 0xFFu);
            }
            acc = (acc * 1664525u + 1013904223u) ^ d.k_cache[pos * kKvRowBytes];
        }
        // Update per-slot MTP KV + mtp_pos.
        int& mp = nc_slot_mtp_pos_ref(*this, global_mtp_pos);
        const size_t mpos = static_cast<size_t>(mp);
        for (size_t i = 0; i < kKvRowBytes; ++i) {
            mtp_cache.k_cache[mpos * kKvRowBytes + i] = static_cast<uint8_t>((tok + mpos + i) & 0xFFu);
            mtp_cache.v_cache[mpos * kKvRowBytes + i] = static_cast<uint8_t>((tok * 3 + mpos + i) & 0xFFu);
        }
        for (size_t i = 0; i < kIdxRowBytes; ++i) {
            mtp_cache.idx_k_cache[mpos * kIdxRowBytes + i] = static_cast<uint8_t>((tok ^ mpos ^ i) & 0xFFu);
        }
        mp += 1;
        cur_pos += 1;
        active_tokens.push_back(tok);
        suffix_tokens.push_back(tok);
        stats.lookups += 1;
        // Derive deterministic next token from BOTH ssm, trunk DSA k_cache, and mtp_pos
        // so aliasing any of those three alters token IDs as well as SHA-256!
        const int next_tok = static_cast<int>((acc ^ static_cast<uint32_t>(mp * 97)) % 50000u) + 10;
        d_saved_last_h[pos % 32] = static_cast<uint8_t>(next_tok & 0xFF);
        return next_tok;
    }

    void save_ckpt(int global_mtp_pos) {
        SimCkpt cp;
        cp.pos = cur_pos;
        cp.mtp_pos = nc_slot_mtp_pos_get(*this, global_mtp_pos);
        cp.tokens = active_tokens;
        checkpoints.push_back(std::move(cp));
    }

    std::string state_sha256(int global_mtp_pos) const {
        std::vector<NcSlotDsaBytes> dsa_v;
        dsa_v.reserve(dsa.size());
        for (const auto& d : dsa) {
            dsa_v.push_back({d.k_cache, static_cast<size_t>(cur_pos) * kKvRowBytes,
                             d.v_cache, static_cast<size_t>(cur_pos) * kKvRowBytes,
                             d.idx_k_cache, static_cast<size_t>(cur_pos) * kIdxRowBytes});
        }
        std::vector<NcSlotGdpBytes> gdp_v;
        gdp_v.reserve(gdp.size());
        for (const auto& g : gdp) {
            gdp_v.push_back({g.q_conv, kQBytes, g.k_conv, kKBytes, g.v_conv, kVBytes, g.ssm, kSsmBytes});
        }
        const int mp = nc_slot_mtp_pos_get(*this, global_mtp_pos);
        NcSlotDsaBytes mtp_v{mtp_cache.k_cache, static_cast<size_t>(mp) * kKvRowBytes,
                             mtp_cache.v_cache, static_cast<size_t>(mp) * kKvRowBytes,
                             mtp_cache.idx_k_cache, static_cast<size_t>(mp) * kIdxRowBytes};
        std::vector<NcSlotCheckpointTag> cp_v;
        for (const auto& c : checkpoints) {
            cp_v.push_back({c.pos, c.mtp_pos, c.tokens.data(), c.tokens.size()});
        }
        return nc_hash_slot_state_sha256(cur_pos, true, mp, dsa_v, gdp_v, &mtp_v, cp_v);
    }
};

void wire_negctls(SimSlot& s0, SimSlot& s1) {
#ifdef STRATA_NEGCTL_NC_ALIAS_SLOT1_SSM
    for (size_t gi = 0; gi < s1.gdp.size(); ++gi) {
        s1.gdp[gi].ssm = s0.gdp[gi].ssm;
    }
#endif
#ifdef STRATA_NEGCTL_NC_ALIAS_DSA_KCACHE
    for (size_t di = 0; di < s1.dsa.size(); ++di) {
        s1.dsa[di].k_cache = s0.dsa[di].k_cache;
    }
#endif
    (void)s0;
    (void)s1;
}

void test_sha256_kat() {
    check(nc_sha256_hex("", 0) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "sha256_empty");
    check(nc_sha256_hex("abc", 3) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256_abc");
    const char* mb = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    check(nc_sha256_hex(mb, std::strlen(mb)) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "sha256_multiblock");
}

void test_slot_isolation_and_check_batch_parity() {
    int global_mtp_pos = 0;
    SimSlot solo_s0, s0, s1;
    solo_s0.init_owned(0);
    s0.init_owned(0);
    s1.init_owned(1);
    wire_negctls(s0, s1);

    std::string iso_err;
    const bool iso_ok = nc_check_slot_isolation_ptrs({s0.ptr_set(), s1.ptr_set()}, iso_err);
    check(iso_ok, "slot_isolation_ptrs_disjoint");

    const std::vector<int> prompt_a = {1, 17, 54, 91, 128, 165, 202, 239};
    const std::vector<int> prompt_b = {1, 503, 540, 577, 614, 651, 688, 725, 762, 799};
    constexpr int kSteps = 8;

    auto run_solo = [&](const std::vector<int>& pr) {
        NcBatchRunResult r;
        solo_s0.reset(global_mtp_pos);
        int nxt = 0;
        for (int t : pr) nxt = solo_s0.step_token(t, global_mtp_pos);
        solo_s0.save_ckpt(global_mtp_pos);
        r.tokens.push_back(nxt);
        for (int st = 1; st < kSteps; ++st) {
            nxt = solo_s0.step_token(nxt, global_mtp_pos);
            r.tokens.push_back(nxt);
        }
        r.final_pos = solo_s0.cur_pos;
        r.final_mtp_pos = nc_slot_mtp_pos_get(solo_s0, global_mtp_pos);
        r.state_sha256 = solo_s0.state_sha256(global_mtp_pos);
        return r;
    };

    const NcBatchRunResult golden_a = run_solo(prompt_a);
    const NcBatchRunResult golden_b = run_solo(prompt_b);

    // Interleaved 2-slot run: prefill A->s0, B->s1, checkpoint both, then alternate steps.
    s0.reset(global_mtp_pos);
    s1.reset(global_mtp_pos);
    int nxt_a = 0, nxt_b = 0;
    for (int t : prompt_a) nxt_a = s0.step_token(t, global_mtp_pos);
    s0.save_ckpt(global_mtp_pos);
    for (int t : prompt_b) nxt_b = s1.step_token(t, global_mtp_pos);
    s1.save_ckpt(global_mtp_pos);

    NcBatchRunResult multi_a, multi_b;
    multi_a.tokens.push_back(nxt_a);
    multi_b.tokens.push_back(nxt_b);
    for (int st = 1; st < kSteps; ++st) {
        nxt_a = s0.step_token(nxt_a, global_mtp_pos);
        multi_a.tokens.push_back(nxt_a);
        nxt_b = s1.step_token(nxt_b, global_mtp_pos);
        multi_b.tokens.push_back(nxt_b);
    }
    multi_a.final_pos = s0.cur_pos;
    multi_a.final_mtp_pos = nc_slot_mtp_pos_get(s0, global_mtp_pos);
    multi_a.state_sha256 = s0.state_sha256(global_mtp_pos);
    multi_b.final_pos = s1.cur_pos;
    multi_b.final_mtp_pos = nc_slot_mtp_pos_get(s1, global_mtp_pos);
    multi_b.state_sha256 = s1.state_sha256(global_mtp_pos);

    const auto va = nc_verify_batch_parity("slot0", golden_a, multi_a);
    const auto vb = nc_verify_batch_parity("slot1", golden_b, multi_b);
    check(va.ok, "check_batch_slot0_0ulp_sha256");
    check(vb.ok, "check_batch_slot1_0ulp_sha256");
    if (!va.ok) std::fprintf(stderr, "  %s\n", va.detail.c_str());
    if (!vb.ok) std::fprintf(stderr, "  %s\n", vb.detail.c_str());

    // Per-slot mtp.pos must remain strictly independent.
    check(s0.cur_pos == static_cast<int>(prompt_a.size()) + kSteps - 1, "slot0_cur_pos");
    check(s1.cur_pos == static_cast<int>(prompt_b.size()) + kSteps - 1, "slot1_cur_pos");
    check(nc_slot_mtp_pos_get(s0, global_mtp_pos) == s0.cur_pos, "slot0_mtp_pos_isolated");
    check(nc_slot_mtp_pos_get(s1, global_mtp_pos) == s1.cur_pos, "slot1_mtp_pos_isolated");

    // Per-slot stats isolation.
    check(s0.stats.lookups == static_cast<uint64_t>(s0.cur_pos), "slot0_stats_isolated");
    check(s1.stats.lookups == static_cast<uint64_t>(s1.cur_pos), "slot1_stats_isolated");
    s0.stats.reset();
    check(s0.stats.lookups == 0 && s1.stats.lookups == static_cast<uint64_t>(s1.cur_pos),
          "slot0_stats_reset_preserves_slot1");

    // Adaptive EMA / suffix drafter state isolation.
    s0.mtp_accept_ema = 0.25;
    s0.mtp_eff_depth = 1;
    s0.mtp_cooldown = 7;
    check(s1.mtp_accept_ema == 0.70 && s1.mtp_eff_depth == 3 && s1.mtp_cooldown == 0,
          "adaptive_ema_isolated");
    check(s0.suffix_tokens.size() == static_cast<size_t>(s0.cur_pos) &&
          s1.suffix_tokens.size() == static_cast<size_t>(s1.cur_pos) &&
          s0.checkpoints.size() == 1 && s1.checkpoints.size() == 1 &&
          s0.checkpoints[0].pos != s1.checkpoints[0].pos,
          "ckpt_and_suffix_isolated");
}

void test_http_json_and_sticky_slots() {
    for (int n : {1, 2, 4}) {
        const std::string props = nc_format_props_json(262144, n, "nemochonk");
        const std::string expect = "\"total_slots\":" + std::to_string(n);
        check(props.find(expect) != std::string::npos, "props_total_slots_matches_N");

        std::vector<NcHttpSlotSnapshot> snaps;
        for (int i = 0; i < n; ++i) {
            NcHttpSlotSnapshot sn;
            sn.id = i;
            sn.n_ctx = 262144;
            sn.is_processing = (i == 0);
            sn.n_prompt_tokens = 100 + i;
            sn.n_generated_tokens = 10 * i;
            sn.kv_used = 100 + 11 * i;
            snaps.push_back(sn);
        }
        const std::string slots = nc_format_slots_json(snaps, "{}");
        check(slots.front() == '[' && slots.back() == ']', "slots_is_json_array");
        for (int i = 0; i < n; ++i) {
            check(slots.find("\"id\":" + std::to_string(i)) != std::string::npos, "slots_contains_id_i");
        }
    }

    // Sticky slot picker prefers longest matching prefix, else LRU.
    std::vector<std::vector<int>> stoks = {{1, 10, 20, 30}, {1, 50, 60, 70}};
    std::vector<uint64_t> ticks = {10, 20};
    const int p_a[] = {1, 10, 20, 30, 40};
    const int p_b[] = {1, 50, 60, 70, 80};
    const int p_new[] = {1, 99, 98};
    check(nc_select_sticky_slot(stoks, ticks, p_a, 5, false) == 0, "sticky_picks_slot0");
    check(nc_select_sticky_slot(stoks, ticks, p_b, 5, false) == 1, "sticky_picks_slot1");
    check(nc_select_sticky_slot(stoks, ticks, p_new, 3, false) == 0, "sticky_lru_picks_slot0");
    check(nc_select_sticky_slot(stoks, ticks, p_b, 5, true) == 0, "sticky_image_skips_prefix");

    // HTTP usage accounting (4f01d6): image embeddings + one [IMG_END] per image add to prompt_tokens.
    check(nc_http_effective_prompt_tokens(15, 0, 0) == 15, "http_prompt_tokens_text_only");
    check(nc_http_effective_prompt_tokens(15, 4, 1) == 20, "http_prompt_tokens_single_image");
    check(nc_http_effective_prompt_tokens(15, 100, 1) == 116, "http_prompt_tokens_large_image");
    check(nc_http_effective_prompt_tokens(15, 4, 2) == 21, "http_prompt_tokens_two_images");
    check(nc_http_effective_prompt_tokens(15, 0, 1) == 16, "http_prompt_tokens_img_end_only");
}

std::string slurp(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_source_wiring_integrity() {
    const std::string base = NC_SRC_DIR;
    const std::string eng_hpp = slurp(base + "/nc_engine.hpp");
    const std::string eng_cu = slurp(base + "/nc_engine.cu");
    const std::string http_hpp = slurp(base + "/nc_http_server.hpp");
    const std::string main_cpp = slurp(base + "/nc_main.cpp");
    const std::string ms_hpp = slurp(base + "/nc_multislot.hpp");

    check(!eng_hpp.empty() && !eng_cu.empty() && !http_hpp.empty() && !main_cpp.empty() && !ms_hpp.empty(),
          "source_files_readable");
    check(eng_cu.find("struct NcSlotState") != std::string::npos, "engine_has_NcSlotState");
    check(eng_cu.find("impl_->gdp_states") == std::string::npos, "no_global_gdp_states");
    check(eng_cu.find("impl_->dsa_caches") == std::string::npos, "no_global_dsa_caches");
    check(eng_cu.find("impl_->mtp.pos") == std::string::npos, "no_global_mtp_pos");
    check(eng_cu.find("impl_->mtp.cache") == std::string::npos, "no_global_mtp_cache");
    check(eng_cu.find("gl.d_saved_last_h") == std::string::npos, "no_global_saved_last_h");
    check(eng_cu.find("g.d_rb_desc") == std::string::npos, "no_gpu_global_rb_desc");
    check(eng_cu.find("nc_make_segment_graph_key(") != std::string::npos, "cuda_graph_key_has_slot_id");
    check(eng_cu.find("STRATA_NEGCTL_NC_ALIAS_SLOT1_SSM") != std::string::npos, "negctl1_wired_in_cu");
    check(eng_cu.find("STRATA_NEGCTL_NC_ALIAS_DSA_KCACHE") != std::string::npos, "negctl2_wired_in_cu");
    check(http_hpp.find("gen_mu") == std::string::npos && http_hpp.find("slot_alloc") != std::string::npos,
          "http_dropped_gen_mu_phase2");
    check(http_hpp.find("nc_format_props_json") != std::string::npos, "http_props_uses_formatter");
    check(http_hpp.find("nc_format_slots_json") != std::string::npos, "http_slots_uses_formatter");
    check(http_hpp.find("nc_http_effective_prompt_tokens(") != std::string::npos,
          "http_usage_uses_effective_prompt_tokens");
    check(http_hpp.find("const int pp_total_n = effective_prompt_tokens;") != std::string::npos,
          "http_usage_reports_effective_prompt_tokens");
    check(main_cpp.find("\"--batch\"") != std::string::npos, "main_has_batch_flag");
    check(main_cpp.find("\"--check-batch\"") != std::string::npos, "main_has_check_batch_flag");
    // Zero new STRATA_* env reads in nc_multislot.hpp or nc_http_server.hpp.
    check(ms_hpp.find("getenv(") == std::string::npos, "nc_multislot_zero_env_reads");
    check(http_hpp.find("getenv(") == std::string::npos, "nc_http_server_zero_env_reads");
}

}  // namespace

int main() {
    test_sha256_kat();
    test_slot_isolation_and_check_batch_parity();
    test_http_json_and_sticky_slots();
    test_source_wiring_integrity();
    std::printf("nc_multislot_p1: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
