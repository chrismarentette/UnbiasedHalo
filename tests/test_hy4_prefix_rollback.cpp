// tests/test_hy4_prefix_rollback.cpp - pure-host unit test for unbiased-halo:9e3bef (hy4-prefix-rollback).
//
// Covers the pure policy / snapshot geometry in src/hy4flash/run/hy4_prefix_rollback.h used by
// strata-hy4 --serve --session-reuse 1:
//   * exact-append reuse (LCP == held -> RESUME held, no snapshot restore)
//   * <think>-strip rollback: held=56227, prompt=55955, LCP=38188, bounded snapshots at
//     {4096, 8192, ..., 36864} + prompt-end 38188 (and later anchors > LCP that must be ignored) ->
//     selects snapshot 38188, restores exact SWA ring + IndexPool tail bytes, prefills only 17767 tokens
//   * snapshot ring eviction keeps the prompt-end anchor + earliest anchor, stays <= cap and spreads anchors
//   * IndexPool tail (pos % kpool != 0) + wrapped SWA ring segments restore byte-for-byte
//   * mismatch before every snapshot -> clean cold fallback (start = 0, no RESUME)
//   * exact host memory cap for the real Hy4 layout (30 SWA + 12 sparse layers, window 512, kpool 4, 8 snaps)
//
// Planted negative controls (each build MUST exit RED rc=1):
//   -DSTRATA_NEGCTL_HY4_PREFIX_SELECT_GT_LCP  selects a snapshot past the LCP
//   -DSTRATA_NEGCTL_HY4_PREFIX_CORRUPT_RESTORE flips a byte in restored SWA/IndexPool host bytes
//   -DSTRATA_NEGCTL_HY4_PREFIX_RING_UNBOUNDED appends snapshots without enforcing the ring capacity

#include "hy4_prefix_rollback.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace hy4::psnap;

static int g_fails = 0;
static void check(bool cond, const char* what, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, what);
        ++g_fails;
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

static void fill_row(uint8_t* dst, size_t n, int token, int pos, int layer) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = (uint32_t)token * 131u + (uint32_t)pos * 17u + (uint32_t)layer * 29u + (uint32_t)i * 7u;
        dst[i] = (uint8_t)(v ^ (v >> 8) ^ (i >> 3));
    }
}

static void fill_expected(std::vector<uint8_t>& out, size_t n, int token, int pos, int layer) {
    out.resize(n);
    fill_row(out.data(), n, token, pos, layer);
}

struct Sim {
    Layout L;
    int max_pos = 0;
    std::vector<std::vector<uint8_t>> swa;  // per SWA layer: ring * kSwaRowBytes
    std::vector<std::vector<uint8_t>> ivg;  // per sparse layer: max_pos * kIdxRowBytes
    int ready = 0;

    Sim(const Layout& l, int maxp) : L(l), max_pos(maxp) {
        swa.assign((size_t)L.swa_layers, std::vector<uint8_t>((size_t)L.ring * (size_t)kSwaRowBytes, 0));
        ivg.assign((size_t)L.sparse_layers, std::vector<uint8_t>((size_t)max_pos * (size_t)kIdxRowBytes, 0));
    }
    void write_pos(int pos, int token) {
        for (int il = 0; il < L.swa_layers; ++il)
            fill_row(swa[(size_t)il].data() + (size_t)(pos % L.ring) * (size_t)kSwaRowBytes, kSwaRowBytes, token, pos, il);
        for (int il = 0; il < L.sparse_layers; ++il)
            fill_row(ivg[(size_t)il].data() + (size_t)pos * (size_t)kIdxRowBytes, kIdxRowBytes, token, pos, il);
    }
};

struct SnapStore {
    int cap = kMaxSnapshots;
    std::vector<Meta> metas;
    std::vector<std::vector<uint8_t>> swa, idx;

    explicit SnapStore(int c = kMaxSnapshots) : cap(c), metas((size_t)c) {}

    int save(Sim& s, int pos, bool prompt_end) {
        const int ex = find_pos(metas, pos);
        if (ex >= 0) {
            if (prompt_end) metas[(size_t)ex].prompt_end = true;
            return ex;
        }
        const int slot = plan_add_slot(metas, pos, prompt_end, cap);
        if ((int)swa.size() <= slot) {
            swa.resize((size_t)slot + 1);
            idx.resize((size_t)slot + 1);
        }
        const int count = std::min(pos, s.L.window);
        const size_t per_layer = (size_t)count * (size_t)kSwaRowBytes;
        swa[(size_t)slot].resize((size_t)s.L.swa_layers * per_layer);
        for (int il = 0; il < s.L.swa_layers; ++il)
            capture_ring_to_host(s.swa[(size_t)il].data(), s.L.ring, pos, s.L.window,
                                 swa[(size_t)slot].data() + (size_t)il * per_layer);
        const int tail = pos % s.L.kpool;
        const size_t per_idx = (size_t)tail * (size_t)kIdxRowBytes;
        idx[(size_t)slot].resize((size_t)s.L.sparse_layers * per_idx);
        for (int il = 0; il < s.L.sparse_layers; ++il)
            capture_idx_tail_to_host(s.ivg[(size_t)il].data(), pos, s.L.kpool,
                                     idx[(size_t)slot].data() + (size_t)il * per_idx);
        return slot;
    }

    bool restore(Sim& s, int slot) {
        if (slot < 0 || slot >= (int)metas.size() || slot >= (int)swa.size()) return false;
        const Meta m = metas[(size_t)slot];
        if (!valid(m) || m.pos <= 0) return false;
        const int count = std::min(m.pos, s.L.window);
        const size_t per_layer = (size_t)count * (size_t)kSwaRowBytes;
        if (swa[(size_t)slot].size() != (size_t)s.L.swa_layers * per_layer) return false;
        for (int il = 0; il < s.L.swa_layers; ++il)
            restore_ring_from_host(s.swa[(size_t)il].data(), s.L.ring, m.pos, s.L.window,
                                   swa[(size_t)slot].data() + (size_t)il * per_layer);
        const int tail = m.pos % s.L.kpool;
        const size_t per_idx = (size_t)tail * (size_t)kIdxRowBytes;
        if (idx[(size_t)slot].size() != (size_t)s.L.sparse_layers * per_idx) return false;
        for (int il = 0; il < s.L.sparse_layers; ++il)
            restore_idx_tail_from_host(s.ivg[(size_t)il].data(), m.pos, s.L.kpool,
                                       idx[(size_t)slot].data() + (size_t)il * per_idx);
        invalidate_after(metas, m.pos);
        return true;
    }
};

static std::vector<int32_t> make_tokens(int n, int base) {
    std::vector<int32_t> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = base + i;
    return v;
}

// 1. Exact append reuses the full resident prefix without restoring any snapshot.
static void test_exact_append() {
    const std::vector<int32_t> held = make_tokens(1000, 5000);
    std::vector<int32_t> prompt(held.begin(), held.begin() + 800);
    prompt.insert(prompt.end(), 200, 99999);
    std::vector<Meta> metas(8);
    metas[0] = Meta{512, false};
    metas[1] = Meta{2048, true};
    const PrefixReusePlan p = plan_prefix_reuse(held, 800, prompt, metas, true);
    CHECK(p.lcp == 800);
    CHECK(p.resumed);
    CHECK(!p.from_snapshot);
    CHECK(p.start == 800);
    CHECK(p.snapshot_index == -1);

    const PrefixReusePlan off = plan_prefix_reuse(held, 800, prompt, metas, false);
    CHECK(!off.resumed && off.start == 0);

    const PrefixReusePlan cold = plan_prefix_reuse(held, 0, prompt, metas, true);
    CHECK(!cold.resumed && cold.start == 0);
}

// 2. <think>-strip rollback on the observed 56227 -> 55955 (LCP 38188) scenario.
static void test_think_strip_rollback() {
    const Layout L{2, 1, 1024, 512, 4};
    const int HELD = 56227, PROMPT = 55955, LCP = 38188;
    const std::vector<int32_t> held = make_tokens(HELD, 100000);
    std::vector<int32_t> prompt((size_t)PROMPT);
    for (int i = 0; i < LCP; ++i) prompt[(size_t)i] = held[(size_t)i];
    for (int i = LCP; i < PROMPT; ++i) prompt[(size_t)i] = 900000 + (i - LCP);  // stripped <think> changes the tail
    CHECK(prompt[(size_t)LCP] != held[(size_t)LCP]);

    Sim sim(L, HELD + 8);
    SnapStore store(8);
    for (int p = 0; p < HELD; ++p) {
        sim.write_pos(p, held[(size_t)p]);
        const int ready = p + 1;
        if (ready == LCP) store.save(sim, ready, true);
        else if (ready <= 45056 && is_periodic_pos(ready, kPeriodTokens)) store.save(sim, ready, false);
    }
    sim.ready = HELD;

    // Ring capacity respected after save churn; prompt-end anchor survives.
    CHECK((int)store.metas.size() <= 8);
    CHECK(find_pos(store.metas, LCP) >= 0);
    CHECK(store.metas[(size_t)find_pos(store.metas, LCP)].prompt_end);
    bool has_past_lcp = false;
    for (const Meta& m : store.metas)
        if (valid(m) && m.pos > LCP) has_past_lcp = true;
    CHECK(has_past_lcp);  // later decode anchors must be ignored by selection

    const PrefixReusePlan plan = plan_prefix_reuse(held, HELD, prompt, store.metas, true);
    CHECK(plan.lcp == LCP);
    CHECK(plan.resumed);
    CHECK(plan.from_snapshot);
    CHECK(plan.start == LCP);
    CHECK(plan.snapshot_index >= 0 && store.metas[(size_t)plan.snapshot_index].pos == LCP);
    CHECK(PROMPT - plan.start == 17767);

    const int slot = plan.snapshot_index;
    CHECK(store.restore(sim, slot));  // exact SWA + IndexPool restore
    for (const Meta& m : store.metas)
        CHECK(!valid(m) || m.pos <= LCP);  // snapshots past the rollback point invalidated

    // Restored SWA window rows equal what a cold pass over the matching prefix would hold.
    std::vector<uint8_t> want;
    const int w0 = LCP - L.window;
    for (int il = 0; il < L.swa_layers; ++il) {
        CHECK(find_pos(store.metas, LCP) >= 0);
        for (int p = w0; p < LCP; ++p) {
            fill_expected(want, kSwaRowBytes, held[(size_t)p], p, il);
            const uint8_t* got = sim.swa[(size_t)il].data() + (size_t)(p % L.ring) * (size_t)kSwaRowBytes;
            if (std::memcmp(got, want.data(), kSwaRowBytes) != 0) {
                CHECK(false);
                break;
            }
        }
    }

    // Short delta (< window): restored old window rows must participate exactly like a cold full prefill.
    for (int p = LCP; p < LCP + 12; ++p) sim.write_pos(p, prompt[(size_t)p]);
    for (int il = 0; il < L.swa_layers; ++il) {
        for (int p = LCP + 12 - L.window; p < LCP + 12; ++p) {
            fill_expected(want, kSwaRowBytes, prompt[(size_t)p], p, il);
            const uint8_t* got = sim.swa[(size_t)il].data() + (size_t)(p % L.ring) * (size_t)kSwaRowBytes;
            if (std::memcmp(got, want.data(), kSwaRowBytes) != 0) {
                CHECK(false);
                break;
            }
        }
    }

    // Restore again and prefill the full 17767-token delta; the resulting SWA window and every IndexPool
    // ivg row must equal a cold pass over prompt (0-ULP byte exact for the consumed state).
    CHECK(store.restore(sim, slot));
    for (int p = LCP; p < PROMPT; ++p) sim.write_pos(p, prompt[(size_t)p]);
    for (int il = 0; il < L.swa_layers; ++il) {
        for (int p = PROMPT - L.window; p < PROMPT; ++p) {
            fill_expected(want, kSwaRowBytes, prompt[(size_t)p], p, il);
            const uint8_t* got = sim.swa[(size_t)il].data() + (size_t)(p % L.ring) * (size_t)kSwaRowBytes;
            if (std::memcmp(got, want.data(), kSwaRowBytes) != 0) {
                CHECK(false);
                break;
            }
        }
    }
    for (int il = 0; il < L.sparse_layers; ++il) {
        bool ok = true;
        for (int p = 0; p < PROMPT; ++p) {
            fill_expected(want, kIdxRowBytes, prompt[(size_t)p], p, il);
            if (std::memcmp(sim.ivg[(size_t)il].data() + (size_t)p * (size_t)kIdxRowBytes, want.data(), kIdxRowBytes) != 0) {
                ok = false;
                break;
            }
        }
        CHECK(ok);
    }
}

// 3. Ring eviction policy: bounded, retains prompt-end + earliest anchor, spreads anchors (not FIFO).
static void test_ring_eviction_policy() {
    std::vector<Meta> metas;
    const int cap = 8;
    for (int p = 4096; p <= 65536; p += 4096) plan_add_slot(metas, p, false, cap);
    plan_add_slot(metas, 66560, true, cap);  // prompt-end anchor
    CHECK((int)metas.size() <= cap);
    CHECK(find_pos(metas, 66560) >= 0);
    CHECK(metas[(size_t)find_pos(metas, 66560)].prompt_end);
    CHECK(find_pos(metas, 4096) >= 0);  // earliest anchor retained
    int early = 0, valid_n = 0;
    for (int i = 0; i < (int)metas.size(); ++i) {
        if (!valid(metas[(size_t)i])) continue;
        ++valid_n;
        if (metas[(size_t)i].pos <= 36864) ++early;
        for (int j = i + 1; j < (int)metas.size(); ++j)
            if (valid(metas[(size_t)j])) CHECK(metas[(size_t)i].pos != metas[(size_t)j].pos);
    }
    CHECK(valid_n == cap);
    CHECK(early >= 3);  // a FIFO ring would retain only the last 8 positions (>36864)

    // Free-slot reuse after invalidation + invalidation boundary.
    invalidate_after(metas, 33000);
    int live = 0;
    for (const Meta& m : metas) {
        if (valid(m)) {
            ++live;
            CHECK(m.pos <= 33000);
        }
    }
    CHECK(live < cap);
    const int idx = plan_add_slot(metas, 34000, false, cap);
    CHECK(idx >= 0 && idx < (int)metas.size());
    CHECK((int)metas.size() <= cap);

    // Exact host memory cap for the real Hy4 layout.
    Layout real;
    real.swa_layers = kSwaLayersHy4;
    real.sparse_layers = kSparseLayersHy4;
    real.ring = 512 + 512;
    real.window = 512;
    real.kpool = 4;
    CHECK(real.max_total_bytes() == 17713152u);
    CHECK(real.max_total_bytes() * (size_t)kMaxSnapshots == 141705216u);
    CHECK(real.total_bytes(38188) == (size_t)30 * 512 * 1152);
}

// 4. IndexPool tail + wrapped SWA ring segments restore exactly (pos % kpool != 0).
static void test_wrapped_restore_swa_idx() {
    const Layout L{1, 1, 1024, 512, 4};
    const int POS = 4099;  // ring slot start 3587 % 1024 = 515 -> wraps (509 + 3), idx tail = 3 rows
    CHECK(L.idx_tail_count(POS) == 3);
    Sim sim(L, POS + 8);
    for (int p = 0; p < POS; ++p) sim.write_pos(p, 20000 + p);
    SnapStore store(8);
    const int slot = store.save(sim, POS, true);
    CHECK(slot >= 0);
    CHECK(store.swa[(size_t)slot].size() == 512u * (size_t)kSwaRowBytes);
    CHECK(store.idx[(size_t)slot].size() == 3u * (size_t)kIdxRowBytes);

    // Reference copies of what the snapshot must restore.
    const std::vector<uint8_t> want_swa = store.swa[(size_t)slot];
    const std::vector<uint8_t> want_idx = store.idx[(size_t)slot];

    // Clobber the ring slots and ivg tail (simulates stale bytes that must not leak into the restored state).
    for (int p = POS - L.window; p < POS; ++p)
        fill_row(sim.swa[0].data() + (size_t)(p % L.ring) * (size_t)kSwaRowBytes, kSwaRowBytes, 777777, p, 0);
    for (int p = POS - 3; p < POS; ++p)
        fill_row(sim.ivg[0].data() + (size_t)p * (size_t)kIdxRowBytes, kIdxRowBytes, 777777, p, 0);

    CHECK(store.restore(sim, slot));
    CHECK(store.metas[(size_t)slot].pos == POS);  // restore keeps <= pos
    CHECK(std::memcmp(store.swa[(size_t)slot].data(), want_swa.data(), want_swa.size()) == 0);
    CHECK(std::memcmp(store.idx[(size_t)slot].data(), want_idx.data(), want_idx.size()) == 0);
    // Compare via the same layout mapping: the restored bytes must equal the snapshot payload.
    std::vector<uint8_t> got_swa(want_swa.size()), got_idx(want_idx.size());
    capture_ring_to_host(sim.swa[0].data(), L.ring, POS, L.window, got_swa.data());
    capture_idx_tail_to_host(sim.ivg[0].data(), POS, L.kpool, got_idx.data());
    CHECK(got_swa == want_swa);
    CHECK(got_idx == want_idx);
}

// 5. Mismatch before every snapshot -> clean cold fallback.
static void test_prefix_mismatch_fallback() {
    const std::vector<int32_t> held = make_tokens(10000, 100);
    std::vector<int32_t> prompt = held;
    prompt[100] = 777777;  // mismatch at position 100
    std::vector<Meta> metas(8);
    metas[0] = Meta{4096, false};
    metas[1] = Meta{8192, true};
    const PrefixReusePlan p = plan_prefix_reuse(held, 9000, prompt, metas, true);
    CHECK(p.lcp == 100);
    CHECK(!p.resumed);
    CHECK(!p.from_snapshot);
    CHECK(p.start == 0);
    CHECK(p.snapshot_index == -1);

    // Boundary: a snapshot at prompt_n is excluded, so an earlier snapshot is selected.
    metas[2] = Meta{9000, false};
    std::vector<int32_t> same((size_t)9000);
    for (int i = 0; i < 9000; ++i) same[(size_t)i] = held[(size_t)i];
    const PrefixReusePlan q = plan_prefix_reuse(held, 9000, same, metas, true);
    CHECK(q.lcp == 9000);
    CHECK(q.from_snapshot);
    CHECK(q.start == 8192);  // 9000 == prompt_n excluded
    CHECK(q.resumed);

    // A snapshot exactly at LCP is valid when the prompt diverges there and is shorter than held.
    std::vector<int32_t> divergent = same;
    for (int i = 9000; i < 9500; ++i) divergent.push_back(800000 + i);
    std::vector<Meta> metas2(8);
    metas2[0] = Meta{100, false};
    metas2[1] = Meta{4096, true};
    metas2[2] = Meta{9000, false};
    const PrefixReusePlan r = plan_prefix_reuse(held, 10000, divergent, metas2, true);
    CHECK(r.lcp == 9000);
    CHECK(r.from_snapshot);
    CHECK(r.start == 9000);  // snapshot exactly at LCP is valid
    CHECK(r.resumed);
}

int main() {
    test_exact_append();
    test_think_strip_rollback();
    test_ring_eviction_policy();
    test_wrapped_restore_swa_idx();
    test_prefix_mismatch_fallback();
    if (g_fails) {
        std::fprintf(stderr, "FAIL test_hy4_prefix_rollback: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::puts("PASS test_hy4_prefix_rollback (5/5)");
    return 0;
}
