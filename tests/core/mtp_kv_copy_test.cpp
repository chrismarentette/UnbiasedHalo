// UnbiasedHalo Card #4 (unbiased-halo:203db9): pure-host unit test for include/strata/core/mtp_kv_copy.hpp.
// Header-only production logic, zero shadow copies, zero CUDA/HIP runtime dependencies.
//
// Planted negative controls (compile with -DNEG_CTL=1..5 to verify RED rc=1):
//   -DNEG_CTL=1: truncate copied byte extent by 1 cell (must fail 0-ULP byte-exact check RED rc=1).
//   -DNEG_CTL=2: assert kv_mode=2 does NOT need ring restore when upto > 0 (must fail RED rc=1).
//   -DNEG_CTL=3: assert kv_rot mismatch between src and dst is ACCEPTED (must fail RED rc=1).
//   -DNEG_CTL=4: assert overlapping src/dst buffer alias is ACCEPTED (must fail RED rc=1).
//   -DNEG_CTL=5: assert mixed kv_mode 0->2 sets use_device_to_device=true (must fail RED rc=1).
//   -DNEG_CTL=6: reverse slot -> main copy direction (must fail direction check RED rc=1).
//   -DNEG_CTL=7: ceil-align keep_cells instead of floor-aligning (skips partial boundary page, must fail RED rc=1).
//   -DNEG_CTL=8: zero ring_b0/ring_b1 on delta ring copy (must fail ring invariant check RED rc=1).

#include "strata/core/mtp_kv_copy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

struct MockPools {
    std::vector<uint8_t> buf[4];
    void init(size_t total_each, uint8_t fill) {
        for (int i = 0; i < 4; ++i) {
            buf[i].assign(total_each, fill);
        }
    }
    void fill_pattern(uint8_t seed) {
        for (int p = 0; p < 4; ++p) {
            for (size_t i = 0; i < buf[p].size(); ++i) {
                buf[p][i] = static_cast<uint8_t>((seed + p * 37u + i * 131u + (i >> 8) * 17u) & 0xffu);
            }
        }
    }
    void fill_ptrs(strata::core::MtpKvCopyDesc& d) {
        for (int i = 0; i < 4; ++i) {
            d.pools[i] = buf[i].empty() ? nullptr : buf[i].data();
        }
    }
};

strata::core::MtpKvCopyDesc make_desc(int64_t max_cells = 512, int64_t page_size = 4, int64_t n_head_kv = 2,
                                      int64_t head_dim = 256) {
    strata::core::MtpKvCopyDesc d{};
    d.max_cells = max_cells;
    d.page_size = page_size;
    d.n_pages = (max_cells + page_size - 1) / page_size;
    d.n_slots = d.n_pages;
    d.kv_mode = 0;
    d.n_head_kv = n_head_kv;
    d.head_dim = head_dim;
    d.has_host_pools = true;
    d.has_ring_pools = true;
    d.stream_map_matches = true;
    return d;
}

// Execute a planned copy on host buffers, verifying 0-ULP exact equality in [0, cells)
// and untouched sentinel poison bytes in [cells, max_cells).
void verify_format_copy(const char* name, bool kv_q4, bool kv_int8, bool kv_hybrid, bool kv_rot,
                        size_t exp_per_k, size_t exp_per_v, size_t exp_per_ks, size_t exp_per_vs) {
    using namespace strata::core;
    const int64_t max_cells = 256;
    const int64_t page_size = 4;
    const int64_t n_head_kv = 2;
    const int64_t head_dim = 256;

    const size_t full_k = static_cast<size_t>(max_cells * n_head_kv) * exp_per_k;
    const size_t full_v = static_cast<size_t>(max_cells * n_head_kv) * exp_per_v;
    const size_t full_ks = static_cast<size_t>(max_cells * n_head_kv) * exp_per_ks;
    const size_t full_vs = static_cast<size_t>(max_cells * n_head_kv) * exp_per_vs;
    const size_t max_buf = std::max(std::max(full_k, full_v), std::max(full_ks, full_vs));

    const int64_t uptos[] = {0, 1, 3, 4, 5, 7, 8, 63, 64, 65, 255, 256};
    for (int64_t upto : uptos) {
        MockPools src_p, dst_p;
        src_p.init(max_buf + 64, 0xAA);
        src_p.fill_pattern(0x23);
        const uint8_t dst_poison = 0xD5;
        dst_p.init(max_buf + 64, dst_poison);

        MtpKvCopyDesc from = make_desc(max_cells, page_size, n_head_kv, head_dim);
        MtpKvCopyDesc to = make_desc(max_cells, page_size, n_head_kv, head_dim);
        from.kv_q4 = to.kv_q4 = kv_q4;
        from.kv_int8 = to.kv_int8 = kv_int8;
        from.kv_hybrid = to.kv_hybrid = kv_hybrid;
        from.kv_rot = to.kv_rot = kv_rot;
        src_p.fill_ptrs(from);
        dst_p.fill_ptrs(to);
        if (!exp_per_ks) { from.pools[2] = to.pools[2] = nullptr; }
        if (!exp_per_vs) { from.pools[3] = to.pools[3] = nullptr; }

        MtpKvCopyPlan plan{};
        std::string err;
        CHECK(plan_mtp_kv_copy(from, to, upto, plan, &err));
        const int64_t exp_cells = ((upto + page_size - 1) / page_size) * page_size;
        CHECK(plan.upto == upto);
        CHECK(plan.cells == exp_cells);
        CHECK(plan.use_device_to_device);
        CHECK(!plan.need_ring_restore);
        CHECK(!plan.need_stream_reset);

        const size_t exp_bytes[4] = {
            static_cast<size_t>(exp_cells * n_head_kv) * exp_per_k,
            static_cast<size_t>(exp_cells * n_head_kv) * exp_per_v,
            static_cast<size_t>(exp_cells * n_head_kv) * exp_per_ks,
            static_cast<size_t>(exp_cells * n_head_kv) * exp_per_vs,
        };
        for (int i = 0; i < 4; ++i) {
            CHECK(plan.bytes[i] == exp_bytes[i]);
            if (plan.bytes[i] == 0) {
                CHECK(plan.src[i] == nullptr && plan.dst[i] == nullptr);
                continue;
            }
            size_t copy_n = plan.bytes[i];
#if defined(NEG_CTL) && NEG_CTL == 1
            if (i == 0 && upto >= 4) {
                copy_n -= static_cast<size_t>(n_head_kv) * exp_per_k;
            }
#endif
            std::memcpy(plan.dst[i], plan.src[i], copy_n);
            // 0-ULP exact prefix [0, exp_bytes[i]) must match source byte-for-byte.
            const bool eq = std::memcmp(dst_p.buf[i].data(), src_p.buf[i].data(), exp_bytes[i]) == 0;
            if (!eq) std::fprintf(stderr, "0-ULP mismatch: %s upto=%lld part=%d\n", name, (long long) upto, i);
            CHECK(eq);
            // Every byte past exp_bytes[i] must remain untouched sentinel poison.
            for (size_t k = exp_bytes[i]; k < dst_p.buf[i].size(); ++k) {
                if (dst_p.buf[i][k] != dst_poison) {
                    std::fprintf(stderr, "overflow write: %s upto=%lld part=%d off=%zu\n",
                                 name, (long long) upto, i, k);
                    CHECK(false);
                    break;
                }
            }
        }
        CHECK(plan.needs_copy() == (upto > 0));
        CHECK(plan.needs_work() == (upto > 0));
    }
}

void test_all_formats_0ulp() {
    // FP16: 256 * 2 = 512 B/head/cell
    verify_format_copy("fp16", false, false, false, false, 512, 512, 0, 0);
    // INT8: 256 B codes + (256/64)*2 = 8 B scales
    verify_format_copy("int8", false, true, false, false, 256, 256, 8, 8);
    // Rotated INT8: same bytes, format + 16
    verify_format_copy("int8_rot", false, true, false, true, 256, 256, 8, 8);
    // Q4_0: (256/32)*18 = 144 B/head/cell
    verify_format_copy("q4_0", true, false, false, false, 144, 144, 0, 0);
    // Hybrid K8V4: K INT8 (256 B + 8 B scale), V Q4_0 (144 B, no scale)
    verify_format_copy("hybrid_k8v4", false, false, true, false, 256, 144, 8, 0);
}

void test_ring_and_stream_modes() {
    using namespace strata::core;
    MockPools sp, dp;
    sp.init(256 * 2 * 512, 0x11);
    dp.init(256 * 2 * 512, 0x22);

    // kv_mode=2 ring copy with asymmetric n_slots (e.g. solo pipeline_windows>=2 vs slot drafter)
    {
        MtpKvCopyDesc from = make_desc(256, 4, 2, 256);
        MtpKvCopyDesc to = make_desc(256, 4, 2, 256);
        from.kv_mode = 2;
        from.n_slots = 16;
        to.kv_mode = 2;
        to.n_slots = 8;
        sp.fill_ptrs(from);
        dp.fill_ptrs(to);

        MtpKvCopyPlan p{};
        std::string err;
        CHECK(plan_mtp_kv_copy(from, to, 100, p, &err));
        CHECK(!p.use_device_to_device);  // host-mapped pools use cudaMemcpyDefault
        CHECK(!p.need_stream_reset);
#if defined(NEG_CTL) && NEG_CTL == 2
        CHECK(!p.need_ring_restore);
#else
        CHECK(p.need_ring_restore);
#endif
        CHECK(p.ring_b1 == 25);
        CHECK(p.ring_b0 == 17);  // max(0, 25 - 8), using destination's n_slots!

        // upto = 0 -> no ring restore needed
        CHECK(plan_mtp_kv_copy(from, to, 0, p, &err));
        CHECK(!p.need_ring_restore);
        CHECK(!p.needs_copy());
        CHECK(!p.needs_work());

        // upto smaller than dst ring -> ring_b0 clamped to 0
        CHECK(plan_mtp_kv_copy(from, to, 13, p, &err));
        CHECK(p.need_ring_restore);
        CHECK(p.ring_b1 == 4);
        CHECK(p.ring_b0 == 0);
    }

    // Mixed kv_mode 0 -> 2 (must use cudaMemcpyDefault, NOT cudaMemcpyDeviceToDevice)
    {
        MtpKvCopyDesc from = make_desc(256, 4, 2, 256);
        MtpKvCopyDesc to = make_desc(256, 4, 2, 256);
        from.kv_mode = 0;
        to.kv_mode = 2;
        to.n_slots = 10;
        sp.fill_ptrs(from);
        dp.fill_ptrs(to);

        MtpKvCopyPlan p{};
        std::string err;
        CHECK(plan_mtp_kv_copy(from, to, 12, p, &err));
#if defined(NEG_CTL) && NEG_CTL == 5
        CHECK(p.use_device_to_device);
#else
        CHECK(!p.use_device_to_device);
#endif
        CHECK(p.need_ring_restore);
        CHECK(p.ring_b0 == 0 && p.ring_b1 == 3);
    }

    // kv_mode 1 (streamed) target needs stream reset even at upto = 0
    {
        MtpKvCopyDesc from = make_desc(256, 4, 2, 256);
        MtpKvCopyDesc to = make_desc(256, 4, 2, 256);
        from.kv_mode = 1;
        to.kv_mode = 1;
        sp.fill_ptrs(from);
        dp.fill_ptrs(to);

        MtpKvCopyPlan p{};
        std::string err;
        CHECK(plan_mtp_kv_copy(from, to, 0, p, &err));
        CHECK(!p.use_device_to_device);
        CHECK(p.need_stream_reset);
        CHECK(!p.need_ring_restore);
        CHECK(!p.needs_copy());
        CHECK(p.needs_work());
    }
}

void test_rejections_and_format_guards() {
    using namespace strata::core;
    MockPools sp, dp;
    sp.init(256 * 2 * 512, 0x33);
    dp.init(256 * 2 * 512, 0x44);

    auto base_from = [&]() {
        MtpKvCopyDesc d = make_desc(256, 4, 2, 256);
        sp.fill_ptrs(d);
        return d;
    };
    auto base_to = [&]() {
        MtpKvCopyDesc d = make_desc(256, 4, 2, 256);
        dp.fill_ptrs(d);
        return d;
    };

    MtpKvCopyPlan sentinel{};
    sentinel.format = 999;
    sentinel.upto = 42;
    auto expect_fail = [&](const MtpKvCopyDesc& f, const MtpKvCopyDesc& t, int64_t upto, const char* label) {
        MtpKvCopyPlan p = sentinel;
        std::string err;
        const bool ok = plan_mtp_kv_copy(f, t, upto, p, &err);
        if (ok) std::fprintf(stderr, "expected reject but accepted: %s\n", label);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(p.format == sentinel.format && p.upto == sentinel.upto);  // out unmodified on failure
    };

    // Extent / page bounds
    expect_fail(base_from(), base_to(), -1, "negative upto");
    expect_fail(base_from(), base_to(), 257, "upto > max_cells");
    expect_fail(base_from(), base_to(), std::numeric_limits<int64_t>::max(), "upto page-align overflow");
    { auto f = base_from(); f.page_size = 0; expect_fail(f, base_to(), 4, "page_size=0"); }
    { auto f = base_from(); f.n_pages = 1; expect_fail(f, base_to(), 8, "cells/page_size > n_pages"); }
    { auto f = base_from(); f.n_pages = -1; expect_fail(f, base_to(), 0, "n_pages < 0"); }

    // Geometry / alignment
    { auto f = base_from(); f.n_head_kv = 0; expect_fail(f, base_to(), 4, "n_head_kv=0"); }
    { auto f = base_from(); f.head_dim = 0; expect_fail(f, base_to(), 4, "head_dim=0"); }
    { auto f = base_from(); f.head_dim = (int64_t) INT32_MAX + 1; expect_fail(f, base_to(), 4, "head_dim > INT32_MAX"); }
    {
        auto f = base_from(), t = base_to();
        f.kv_q4 = t.kv_q4 = true; f.head_dim = t.head_dim = 48;
        expect_fail(f, t, 4, "q4 head_dim % 32 != 0");
    }
    {
        auto f = base_from(), t = base_to();
        f.kv_int8 = t.kv_int8 = true; f.head_dim = t.head_dim = 96;
        expect_fail(f, t, 4, "int8 head_dim % 64 != 0");
    }

    // Hybrid restrictions
    { auto f = base_from(); f.kv_hybrid = true; f.kv_mode = 2; expect_fail(f, base_to(), 4, "hybrid ring"); }
    { auto f = base_from(); f.kv_hybrid = true; f.kv_q4 = true; expect_fail(f, base_to(), 4, "hybrid+q4"); }
    { auto f = base_from(); f.kv_hybrid = true; f.kv_int8 = true; expect_fail(f, base_to(), 4, "hybrid+int8"); }

    // kv_mode / slot / map / pool validation
    { auto f = base_from(); f.kv_mode = -1; expect_fail(f, base_to(), 4, "kv_mode=-1"); }
    { auto f = base_from(); f.kv_mode = 3; expect_fail(f, base_to(), 4, "kv_mode=3"); }
    { auto f = base_from(); f.n_slots = 0; expect_fail(f, base_to(), 4, "n_slots=0"); }
    { auto f = base_from(); f.n_slots = f.n_pages - 1; expect_fail(f, base_to(), 4, "kv_mode=0 n_slots<n_pages"); }
    { auto f = base_from(); f.kv_mode = 1; f.has_host_pools = false; expect_fail(f, base_to(), 4, "missing host pools"); }
    { auto f = base_from(); f.kv_mode = 1; f.stream_map_matches = false; expect_fail(f, base_to(), 4, "bad stream map"); }
    { auto f = base_from(); f.kv_mode = 2; f.has_ring_pools = false; expect_fail(f, base_to(), 4, "bad draft ring"); }

    // Format & geometry mismatches
    { auto f = base_from(), t = base_to(); f.kv_int8 = true; expect_fail(f, t, 4, "fp16 vs int8"); }
    { auto f = base_from(), t = base_to(); f.kv_q4 = true; expect_fail(f, t, 4, "fp16 vs q4"); }
    {
        auto f = base_from(), t = base_to();
        f.kv_int8 = t.kv_int8 = true;
        f.kv_rot = true;
        t.kv_rot = false;
#if defined(NEG_CTL) && NEG_CTL == 3
        MtpKvCopyPlan p{};
        CHECK(plan_mtp_kv_copy(f, t, 4, p, nullptr));
#else
        expect_fail(f, t, 4, "int8 rotated vs unrotated");
#endif
    }
    { auto f = base_from(), t = base_to(); t.n_head_kv = 4; expect_fail(f, t, 4, "n_head_kv mismatch"); }
    { auto f = base_from(), t = base_to(); t.head_dim = 128; expect_fail(f, t, 4, "head_dim mismatch"); }
    { auto f = base_from(), t = base_to(); t.page_size = 8; t.n_pages = 32; t.n_slots = 32; expect_fail(f, t, 4, "page_size mismatch"); }

    // Null buffer pointer for non-zero extent
    { auto f = base_from(); f.pools[1] = nullptr; expect_fail(f, base_to(), 4, "null src v pool"); }
    { auto t = base_to(); t.pools[0] = nullptr; expect_fail(base_from(), t, 4, "null dst k pool"); }

    // Overlapping buffers (UB guard for cudaMemcpyAsync)
    {
        auto f = base_from();
        auto t = base_from();  // identical pointers!
#if defined(NEG_CTL) && NEG_CTL == 4
        MtpKvCopyPlan p{};
        CHECK(plan_mtp_kv_copy(f, t, 4, p, nullptr));
#else
        expect_fail(f, t, 4, "identical src/dst buffers");
#endif
    }
    {
        auto f = base_from();
        auto t = base_to();
        t.pools[0] = sp.buf[0].data() + 16;  // partial overlap inside K
        expect_fail(f, t, 4, "partial overlap src/dst");
    }
    {
        auto f = base_from();
        auto t = base_to();
        t.pools[1] = sp.buf[0].data();  // cross-pool overlap: dst V aliases src K
        expect_fail(f, t, 4, "cross-pool overlap src.K / dst.V");
    }

    // Non-overlapping adjacent ranges in one contiguous allocation MUST succeed.
    {
        const size_t part = 4 * 2 * 512;  // 4 cells
        std::vector<uint8_t> arena(part * 4, 0);
        auto f = make_desc(256, 4, 2, 256);
        auto t = make_desc(256, 4, 2, 256);
        f.pools[0] = arena.data();
        f.pools[1] = arena.data() + part;
        t.pools[0] = arena.data() + 2 * part;
        t.pools[1] = arena.data() + 3 * part;
        MtpKvCopyPlan p{};
        std::string err;
        CHECK(plan_mtp_kv_copy(f, t, 4, p, &err));
        CHECK(p.bytes[0] == part && p.bytes[1] == part);
    }

    // Byte count overflow
    {
        auto f = base_from(), t = base_to();
        f.max_cells = t.max_cells = 1LL << 50;
        f.n_pages = t.n_pages = (1LL << 50) / 4;
        f.n_slots = t.n_slots = f.n_pages;
        f.n_head_kv = t.n_head_kv = 1LL << 20;
        expect_fail(f, t, 1LL << 49, "byte count overflow");
    }
}

void test_format_ids_match_snapshot_spec() {
    using namespace strata::core;
    MockPools sp, dp;
    sp.init(64 * 2 * 512, 0);
    dp.init(64 * 2 * 512, 0);
    auto run = [&](bool q4, bool i8, bool hyb, bool rot) -> int {
        auto f = make_desc(64, 4, 2, 256), t = make_desc(64, 4, 2, 256);
        f.kv_q4 = t.kv_q4 = q4;
        f.kv_int8 = t.kv_int8 = i8;
        f.kv_hybrid = t.kv_hybrid = hyb;
        f.kv_rot = t.kv_rot = rot;
        sp.fill_ptrs(f);
        dp.fill_ptrs(t);
        MtpKvCopyPlan p{};
        CHECK(plan_mtp_kv_copy(f, t, 4, p, nullptr));
        return p.format;
    };
    CHECK(run(false, false, false, false) == 0);
    CHECK(run(false, true, false, false) == 1);
    CHECK(run(true, false, false, false) == 2);
    CHECK(run(false, false, true, false) == 3);
    CHECK(run(false, true, false, true) == 17);   // kKvInt8 (1) + rotated (16)
    CHECK(run(false, false, false, true) == 16);  // kKvF16 (0) + rotated (16)
    CHECK(run(true, false, false, true) == 2);    // Q4_0 always rotated: no +16 flag
}

void test_slot_to_main_direction() {
    using namespace strata::core;
    const int64_t max_cells = 256;
    const int64_t page_size = 4;
    const int64_t n_head_kv = 2;
    const int64_t head_dim = 256;
    const size_t full = static_cast<size_t>(max_cells * n_head_kv) * 512;

    MockPools slot_p, main_p;
    slot_p.init(full + 64, 0x11);
    slot_p.fill_pattern(0x5A);
    main_p.init(full + 64, 0xD5);

    MtpKvCopyDesc slot_d = make_desc(max_cells, page_size, n_head_kv, head_dim);
    MtpKvCopyDesc main_d = make_desc(max_cells, page_size, n_head_kv, head_dim);
    slot_p.fill_ptrs(slot_d);
    main_p.fill_ptrs(main_d);

    MtpKvCopyPlan p{};
    std::string err;
    CHECK(plan_mtp_kv_copy(slot_d, main_d, 100, p, &err));
#if defined(NEG_CTL) && NEG_CTL == 6
    CHECK(p.src[0] == main_d.pools[0] && p.dst[0] == slot_d.pools[0]);
#else
    CHECK(p.src[0] == slot_d.pools[0] && p.dst[0] == main_d.pools[0]);
    CHECK(p.src[1] == slot_d.pools[1] && p.dst[1] == main_d.pools[1]);
#endif
    CHECK(p.use_device_to_device);
    std::memcpy(p.dst[0], p.src[0], p.bytes[0]);
    std::memcpy(p.dst[1], p.src[1], p.bytes[1]);
    CHECK(std::memcmp(main_p.buf[0].data(), slot_p.buf[0].data(), p.bytes[0]) == 0);
    CHECK(std::memcmp(main_p.buf[1].data(), slot_p.buf[1].data(), p.bytes[1]) == 0);
    CHECK(main_p.buf[0][p.bytes[0]] == 0xD5);

    // Reverse ring mode: slot (n_slots=8) -> main (n_slots=16) uses main's n_slots for ring_b0.
    slot_d.kv_mode = 2;
    slot_d.n_slots = 8;
    main_d.kv_mode = 2;
    main_d.n_slots = 16;
    CHECK(plan_mtp_kv_copy(slot_d, main_d, 100, p, &err));
    CHECK(!p.use_device_to_device);
    CHECK(p.need_ring_restore);
    CHECK(p.ring_b1 == 25);
    CHECK(p.ring_b0 == 9);  // max(0, 25 - 16), using destination (main) n_slots!
}

void test_delta_keep_cells_0ulp() {
    using namespace strata::core;
    const int64_t max_cells = 256;
    const int64_t page_size = 4;
    const int64_t n_head_kv = 2;
    const int64_t head_dim = 256;

    struct Fmt {
        const char* name;
        bool q4, int8, hybrid, rot;
        size_t per_k, per_v, per_ks, per_vs;
    };
    const Fmt fmts[] = {
        {"f16", false, false, false, false, 512, 512, 0, 0},
        {"int8", false, true, false, false, 256, 256, 8, 8},
        {"int8_rot", false, true, false, true, 256, 256, 8, 8},
        {"q4", true, false, false, false, 144, 144, 0, 0},
        {"hybrid", false, false, true, false, 256, 144, 8, 0},
    };
    const int64_t uptos[] = {0, 1, 3, 4, 5, 63, 64, 65, 255, 256};
    for (const Fmt& f : fmts) {
        const size_t full_k = static_cast<size_t>(max_cells * n_head_kv) * f.per_k;
        const size_t max_buf = full_k + 64;
        for (int64_t upto : uptos) {
            const int64_t keeps[] = {0, upto / 2, upto > 0 ? upto - 1 : 0, upto};
            for (int64_t kc : keeps) {
                MockPools src_p, dst_p;
                src_p.init(max_buf, 0xAA);
                src_p.fill_pattern(0x41);
                dst_p.init(max_buf, 0xD5);

                MtpKvCopyDesc from = make_desc(max_cells, page_size, n_head_kv, head_dim);
                MtpKvCopyDesc to = make_desc(max_cells, page_size, n_head_kv, head_dim);
                from.kv_q4 = to.kv_q4 = f.q4;
                from.kv_int8 = to.kv_int8 = f.int8;
                from.kv_hybrid = to.kv_hybrid = f.hybrid;
                from.kv_rot = to.kv_rot = f.rot;
                from.keep_cells = to.keep_cells = kc;
                src_p.fill_ptrs(from);
                dst_p.fill_ptrs(to);
                if (!f.per_ks) { from.pools[2] = to.pools[2] = nullptr; }
                if (!f.per_vs) { from.pools[3] = to.pools[3] = nullptr; }

                MtpKvCopyPlan full_plan{}, delta_plan{};
                std::string err;
                MtpKvCopyDesc full_from = from, full_to = to;
                full_from.keep_cells = full_to.keep_cells = 0;
                CHECK(plan_mtp_kv_copy(full_from, full_to, upto, full_plan, &err));
                CHECK(plan_mtp_kv_copy(from, to, upto, delta_plan, &err));

                const int64_t exp_keep = (kc / page_size) * page_size;
#if defined(NEG_CTL) && NEG_CTL == 7
                const int64_t bad_keep = ((kc + page_size - 1) / page_size) * page_size;
                const int64_t copy_keep = bad_keep <= delta_plan.cells ? bad_keep : exp_keep;
#else
                const int64_t copy_keep = exp_keep;
#endif
                CHECK(delta_plan.keep_cells == exp_keep);
                CHECK(delta_plan.cells == full_plan.cells);

                // Pre-populate ONLY the guaranteed-synced prefix [0, exp_keep) in dst; leave [exp_keep, ...) poisoned.
                const size_t per_cell[4] = {
                    static_cast<size_t>(n_head_kv) * f.per_k,
                    static_cast<size_t>(n_head_kv) * f.per_v,
                    static_cast<size_t>(n_head_kv) * f.per_ks,
                    static_cast<size_t>(n_head_kv) * f.per_vs,
                };
                for (int i = 0; i < 4; ++i) {
                    const size_t exp_skip = static_cast<size_t>(exp_keep) * per_cell[i];
                    CHECK(delta_plan.skip_bytes[i] == exp_skip);
                    CHECK(delta_plan.bytes[i] == full_plan.bytes[i] - exp_skip);
                    if (full_plan.bytes[i] == 0) continue;
                    std::memcpy(dst_p.buf[i].data(), src_p.buf[i].data(), exp_skip);
                    const size_t sim_skip = static_cast<size_t>(copy_keep) * per_cell[i];
                    if (full_plan.bytes[i] > sim_skip) {
                        std::memcpy(dst_p.buf[i].data() + sim_skip, src_p.buf[i].data() + sim_skip,
                                    full_plan.bytes[i] - sim_skip);
                    }
                    // 0-ULP byte-exact match across the full [0, full_plan.bytes[i]) extent.
                    CHECK(std::memcmp(dst_p.buf[i].data(), src_p.buf[i].data(), full_plan.bytes[i]) == 0);
                    // Bytes past full_plan.bytes[i] remain untouched sentinel poison.
                    CHECK(dst_p.buf[i][full_plan.bytes[i]] == 0xD5);
                }
            }
        }
    }

    // Ring and streaming residency refresh remain active even when 0 delta bytes remain.
    {
        MockPools src_p, dst_p;
        src_p.init(256 * 2 * 512, 0x11);
        dst_p.init(256 * 2 * 512, 0x22);
        MtpKvCopyDesc f = make_desc(256, 4, 2, 256);
        MtpKvCopyDesc t = make_desc(256, 4, 2, 256);
        f.kv_mode = t.kv_mode = 2;
        f.n_slots = t.n_slots = 8;
        f.keep_cells = t.keep_cells = 64;
        src_p.fill_ptrs(f);
        dst_p.fill_ptrs(t);
        MtpKvCopyPlan p{};
        std::string err;
        CHECK(plan_mtp_kv_copy(f, t, 64, p, &err));
        CHECK(!p.needs_copy());
        CHECK(p.need_ring_restore);
        CHECK(p.needs_work());
#if defined(NEG_CTL) && NEG_CTL == 8
        p.ring_b0 = 0;
        p.ring_b1 = 0;
#endif
        CHECK(p.ring_b1 == 16 && p.ring_b0 == 8);

        // Streaming mode: need_stream_reset stays true with 0 delta bytes.
        f.kv_mode = t.kv_mode = 1;
        CHECK(plan_mtp_kv_copy(f, t, 64, p, &err));
        CHECK(!p.needs_copy());
        CHECK(p.need_stream_reset);
        CHECK(p.needs_work());
    }

    // Reject mismatched, negative, and out-of-range keep_cells.
    {
        MockPools src_p, dst_p;
        src_p.init(256 * 2 * 512, 0x11);
        dst_p.init(256 * 2 * 512, 0x22);
        MtpKvCopyDesc f = make_desc(256, 4, 2, 256);
        MtpKvCopyDesc t = make_desc(256, 4, 2, 256);
        src_p.fill_ptrs(f);
        dst_p.fill_ptrs(t);
        MtpKvCopyPlan p{};
        std::string err;

        f.keep_cells = 8; t.keep_cells = 4;
        CHECK(!plan_mtp_kv_copy(f, t, 16, p, &err));
        f.keep_cells = t.keep_cells = -1;
        CHECK(!plan_mtp_kv_copy(f, t, 16, p, &err));
        f.keep_cells = t.keep_cells = 17;
        CHECK(!plan_mtp_kv_copy(f, t, 16, p, &err));
    }
}

}  // namespace

int main() {
    test_all_formats_0ulp();
    test_ring_and_stream_modes();
    test_rejections_and_format_guards();
    test_format_ids_match_snapshot_spec();
    test_slot_to_main_direction();
    test_delta_keep_cells_0ulp();
    if (g_failures > 0) {
        std::fprintf(stderr, "mtp_kv_copy_test: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("mtp_kv_copy_test: all tests PASSED\n");
    return 0;
}
