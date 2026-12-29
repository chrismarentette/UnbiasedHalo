// src/core/arch_defaults_test.cpp - the per-architecture default table (no GPU needed).
#include "strata/core/arch_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main() {
    using namespace strata::core;
    unset("STRATA_GFX1151_DEFAULTS");
    // other architectures (and CUDA, which passes an empty name): nothing
    CHECK(arch_default_env("gfx1100").empty());
    CHECK(arch_default_env("gfx1150").empty());
    CHECK(arch_default_env("gfx1152").empty());
    CHECK(arch_default_env("gfx11510").empty());   // not a prefix match
    CHECK(arch_default_env("").empty());
    CHECK(arch_default_env(nullptr).empty());
    // gfx1151, plain and with its feature suffix: the table, and no bit-changing switch in it EXCEPT the
    // halo-opt-6a fast-prefill pair (STRATA_PF_GEMM, STRATA_HIPBLASLT_AUTO): on purpose, they carry the
    // KLD/ABBA-gated Aurora profile into the defaults (docs/HALO-OPT6-STRIX-AUDIT.md Rank 1).  The rest of the
    // bit-changing list stays forbidden, and the pair never enters the gfx12 table.
    for (const char* a : {"gfx1151", "gfx1151:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() >= 12);
        bool pf_gemm = false, ltauto = false;
        int qsa_wmma = 0, qsa_d4 = 0;
        int batch_attn_rows = 0, batch_gdn_groups = 0, qsa_slots = 0;
        for (const auto& kv : t) {
            CHECK(kv.first.rfind("STRATA_", 0) == 0);
            if (kv.first == "STRATA_PF_GEMM") { pf_gemm = true; CHECK(kv.second == "1"); }
            if (kv.first == "STRATA_HIPBLASLT_AUTO") { ltauto = true; CHECK(kv.second == "1"); }
            if (kv.first == "STRATA_QSA_DECODE_WMMA") { ++qsa_wmma; CHECK(kv.second == "1"); }
            if (kv.first == "STRATA_QSA_DECODE_D4") { ++qsa_d4; CHECK(kv.second == "0"); }
            if (kv.first == "STRATA_BATCH_ATTN_ROWS") { ++batch_attn_rows; CHECK(kv.second == "1"); }
            if (kv.first == "STRATA_BATCH_GDN_GROUPS") { ++batch_gdn_groups; CHECK(kv.second == "1"); }
            if (kv.first == "STRATA_QSA_SLOTS") { ++qsa_slots; CHECK(kv.second == "1"); }
            for (const char* bits : {"STRATA_PF_FUSED", "STRATA_HC_UPMIX", "STRATA_PA_FAST", "STRATA_HIP_WMMA",
                                     "STRATA_SELECT_WMMA", "STRATA_HC_Q8", "STRATA_PF_HCDOWN", "STRATA_WMMA_GEMM"})
                CHECK(kv.first != bits);
        }
        CHECK(pf_gemm);   // the fast-prefill switches are IN the gfx1151 table (halo-opt-6a)
        CHECK(ltauto);
        CHECK(qsa_wmma == 1);
        CHECK(qsa_d4 == 1);   // unbiased-halo:418925: default 0 on gfx1151 (=1 opt-in)
        CHECK(batch_attn_rows == 1);   // unbiased-halo:b3303e
        CHECK(batch_gdn_groups == 1);
        CHECK(qsa_slots == 1);
    }
    // gfx12: the five prompt switches only, no decode switch, no bit-changing one
    unset("STRATA_GFX12_DEFAULTS");
    for (const char* a : {"gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() == 5);
        for (const auto& kv : t) CHECK(kv.first != "STRATA_HCD_EXACT");
        for (const auto& kv : t) {
            CHECK(kv.first != "STRATA_Q8_PACKED" && kv.first != "STRATA_SH_STREAM" && kv.first != "STRATA_PF_GEMM" &&
                  kv.first != "STRATA_HIPBLASLT_AUTO" && kv.first != "STRATA_PF_FUSED" &&
                  kv.first != "STRATA_QSA_DECODE_WMMA" && kv.first != "STRATA_QSA_DECODE_D4" &&
                  kv.first != "STRATA_BATCH_ATTN_ROWS" && kv.first != "STRATA_BATCH_GDN_GROUPS" &&
                  kv.first != "STRATA_QSA_SLOTS");
        }
    }
    CHECK(arch_default_env("gfx12010").empty());
    put("STRATA_GFX12_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1201").empty());
    unset("STRATA_GFX12_DEFAULTS");
    // a user's setting wins, whatever it is; the rest are set (including STRATA_QSA_DECODE_D4="0")
    put("STRATA_TSUM", "0");
    unset("STRATA_QFUSE");
    unset("STRATA_QSA_DECODE_D4");
    unset("STRATA_BATCH_ATTN_ROWS");
    unset("STRATA_BATCH_GDN_GROUPS");
    unset("STRATA_QSA_SLOTS");
    const auto set = apply_arch_defaults("gfx1151");
    CHECK(std::getenv("STRATA_TSUM") != nullptr && std::string(std::getenv("STRATA_TSUM")) == "0");
    CHECK(std::getenv("STRATA_QFUSE") != nullptr && std::string(std::getenv("STRATA_QFUSE")) == "1");
    CHECK(std::getenv("STRATA_QSA_DECODE_D4") != nullptr && std::string(std::getenv("STRATA_QSA_DECODE_D4")) == "0");
    CHECK(std::getenv("STRATA_BATCH_ATTN_ROWS") != nullptr && std::string(std::getenv("STRATA_BATCH_ATTN_ROWS")) == "1");
    CHECK(std::getenv("STRATA_BATCH_GDN_GROUPS") != nullptr && std::string(std::getenv("STRATA_BATCH_GDN_GROUPS")) == "1");
    CHECK(std::getenv("STRATA_QSA_SLOTS") != nullptr && std::string(std::getenv("STRATA_QSA_SLOTS")) == "1");
    bool saw_d4 = false;
    for (const auto& n : set) {
        CHECK(n != "STRATA_TSUM");
        if (n == "STRATA_QSA_DECODE_D4") saw_d4 = true;
    }
    CHECK(saw_d4);
    // explicit user override STRATA_QSA_DECODE_D4=1 is preserved and not reported as set
    put("STRATA_QSA_DECODE_D4", "1");
    const auto set_override = apply_arch_defaults("gfx1151");
    CHECK(std::getenv("STRATA_QSA_DECODE_D4") != nullptr && std::string(std::getenv("STRATA_QSA_DECODE_D4")) == "1");
    for (const auto& n : set_override) CHECK(n != "STRATA_QSA_DECODE_D4");
    // the opt-out leaves STRATA_QSA_DECODE_D4 unset
    unset("STRATA_QSA_DECODE_D4");
    put("STRATA_GFX1151_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1151").empty());
    CHECK(apply_arch_defaults("gfx1151").empty());
    CHECK(std::getenv("STRATA_QSA_DECODE_D4") == nullptr);
    std::printf(fails ? "arch_defaults_test: %d FAILED\n" : "arch_defaults_test: OK\n", fails);
    return fails ? 1 : 0;
}
