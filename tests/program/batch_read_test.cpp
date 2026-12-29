// batch_read.hpp: the pieces of a --batch prompt read, where the concurrent read runs (synthetic: no model, no GPU).
#include "strata/program/batch_read.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>

using strata::program::batch_read_piece;
using strata::program::concurrent_read_off;
using strata::program::ConcurrentReadSetup;
using strata::program::kStepYieldMinTokens;
using strata::program::piped_decode_budget_ms;
using strata::program::piped_read_lead_in;
using strata::program::piped_read_piece;
using strata::program::step_yield_allowed;
using strata::program::step_yield_boundary;
using strata::program::StepYieldSetup;
using strata::program::StepYieldState;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // no --batch, or the pipelined groups: one run
    CHECK(batch_read_piece(false, false, false, false, 2048, 8) == 0);
    CHECK(batch_read_piece(true, true, true, false, 2048, 8) == 0);
    // one GPU: a chunk per piece, whether or not a slot decodes (the yield point is the chunk boundary)
    CHECK(batch_read_piece(true, false, false, false, 2048, 8) == 2048);
    CHECK(batch_read_piece(true, false, false, true, 2048, 8) == 2048);
    // layer split with slots decoding: a chunk per piece as before
    CHECK(batch_read_piece(true, false, true, true, 2048, 8) == 2048);
    // layer split, nobody decoding: pieces of 8 chunks - the BYIELD of a shorter request can be taken (it was one run)
    CHECK(batch_read_piece(true, false, true, false, 2048, 8) == 8 * 2048);
    CHECK(batch_read_piece(true, false, true, false, 1024, 4) == 4096);
    // STRATA_BATCH_YIELD_CHUNKS=0 keeps the old single run
    CHECK(batch_read_piece(true, false, true, false, 2048, 0) == 0);
    // a degenerate chunk never gives a zero piece
    CHECK(batch_read_piece(true, false, false, false, 0, 8) == 1);
    // a piece is always a multiple of the chunk
    for (int64_t c : {256, 1000, 2048, 4096})
        for (int64_t k : {1, 3, 8, 16}) CHECK(batch_read_piece(true, false, true, false, c, k) % c == 0);
    // concurrent_read_off (STRATA_PIPED_CONCURRENT): runs with nothing set; each setting alone keeps it off, named
    CHECK(concurrent_read_off({}) == nullptr);
    bool ConcurrentReadSetup::*const each[] = {
        &ConcurrentReadSetup::prefill_help, &ConcurrentReadSetup::split_mtp_batch, &ConcurrentReadSetup::fs_slots,
        &ConcurrentReadSetup::pcie_dma,     &ConcurrentReadSetup::helper_caches,   &ConcurrentReadSetup::staged_source,
        &ConcurrentReadSetup::other_source};
    const char* named[std::size(each)] = {};
    auto same = [](const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; };
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        s.*each[i] = true;
        named[i] = concurrent_read_off(s);
        CHECK(named[i] != nullptr);
        for (size_t j = 0; j < i; ++j) CHECK(!same(named[i], named[j]));   // a reason of its own
    }
    CHECK(same(named[0], "STRATA_PREFILL_HELP"));
    CHECK(same(named[3], "--pcie-mode dma"));
    // with several, the first in the struct's order is named
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        for (size_t j = i; j < std::size(each); ++j) s.*each[j] = true;
        CHECK(same(concurrent_read_off(s), named[i]));
    }
    // piped_read_piece (#1906): off -> one run; whole chunks, at least one, at most 32
    CHECK(piped_read_piece(0, 8192) == 0);
    CHECK(piped_read_piece(-5, 8192) == 0);
    CHECK(piped_read_piece(32768, 8192) == 32768);
    CHECK(piped_read_piece(20000, 8192) == 16384);      // rounded down to whole chunks
    CHECK(piped_read_piece(4096, 8192) == 8192);        // never below one chunk
    CHECK(piped_read_piece(1 << 30, 8192) == 32 * 8192);
    CHECK(piped_read_piece(5000, 0) == 32);             // chunk 0 guarded as 1 (and the cap applies)
    for (int64_t c : {1024, 2048, 6144, 8192})
        for (int64_t p : {1, 1000, 9000, 50000, 300000}) CHECK(piped_read_piece(p, c) % c == 0);   // the header's rule
    // piped_decode_budget_ms: share x piece, capped, floored; negatives are 0
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 400.0, 0.0) == 400.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.35, 3000.0, 0.0) == 700.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.0, 400.0, 150.0) == 150.0);
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 0.0, 0.0) == 4000.0);   // no cap
    CHECK(piped_decode_budget_ms(-5.0, -1.0, 400.0, -3.0) == 0.0);
    // piped_read_lead_in: on, beside decoding slots, within 1000 ms + the budget of the previous piecewise read's end
    CHECK(piped_read_lead_in(true, true, 0.0, 400.0));
    CHECK(piped_read_lead_in(true, true, 1400.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, 1401.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, -1.0, 400.0));
    CHECK(!piped_read_lead_in(false, true, 0.0, 400.0));
    CHECK(!piped_read_lead_in(true, false, 0.0, 400.0));
    // ---- intra-chunk step-boundary interleave (5a100d)
    auto ok_setup = [] {
        StepYieldSetup s;
        s.batch = true;
        s.single_device = true;
        s.has_active_slots = true;
        s.same_stream = true;
        s.decode_share = 0.5;
        s.chunk_tokens = 8192;
        return s;
    };
    CHECK(step_yield_allowed(ok_setup()));
    {
        StepYieldSetup s = ok_setup();
        s.chunk_tokens = kStepYieldMinTokens;
        CHECK(step_yield_allowed(s));
        s.chunk_tokens = kStepYieldMinTokens - 1;
        CHECK(!step_yield_allowed(s));
    }
    {
        StepYieldSetup s = ok_setup(); s.batch = false; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.single_device = false; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.has_active_slots = false; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.same_stream = false; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.prefill_head_alias = true; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.peer_device = true; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.has_images = true; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.piped_read = true; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.decode_share = 0.0; CHECK(!step_yield_allowed(s));
        s = ok_setup(); s.decode_share = -0.5; CHECK(!step_yield_allowed(s));
    }
    // strictly between steps: never on the last step, never for <= 1 step, never negative index
    CHECK(!step_yield_boundary(-1, 60));
    CHECK(!step_yield_boundary(0, 0));
    CHECK(!step_yield_boundary(0, 1));
    CHECK(step_yield_boundary(0, 2));
    CHECK(!step_yield_boundary(1, 2));
    CHECK(step_yield_boundary(0, 60));
    CHECK(step_yield_boundary(58, 60));
    CHECK(!step_yield_boundary(59, 60));
    // gfx1151 fast-decode sim: 60 steps x 120 ms prefill, 40 ms batch_step, share 0.5
    {
        StepYieldState st;
        constexpr int64_t N = 60;
        constexpr double step_ms = 120.0, win_ms = 40.0, share = 0.5;
        int64_t max_gap_steps = 0, last_yield = -1;
        double exact_prefill = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            exact_prefill += step_ms;
            const double host_ms = (double) (i + 1) * 0.5;
            if (!st.should_try_yield(share, i, N, 8192, i == 0 ? 0.0 : host_ms)) continue;
            if (st.commit_sync_and_should_run(share, i, exact_prefill)) {
                st.record_window(win_ms);
                const int64_t gap = i - last_yield;
                if (gap > max_gap_steps) max_gap_steps = gap;
                last_yield = i;
            }
        }
        CHECK(st.yields == 59);
        CHECK(max_gap_steps == 1);
        const double total_wall = exact_prefill + st.decode_spent_ms;
        const double rem = st.remaining_chunk_budget_ms(share, total_wall);
        CHECK(std::fabs(rem - (0.5 * exact_prefill - st.decode_spent_ms)) < 1e-6);
        CHECK(rem > 0.0);
        // reset cleanly isolates the next chunk
        st.reset();
        CHECK(st.yields == 0 && st.synced_steps == 0 && st.decode_spent_ms == 0.0);
    }
    // slow-decode sim: 60 steps x 120 ms prefill, 100 ms batch_step, share 0.5 -> bounded spacing, skips without sync
    {
        StepYieldState st;
        constexpr int64_t N = 60;
        constexpr double step_ms = 120.0, win_ms = 100.0, share = 0.5;
        int64_t syncs = 0, max_gap_steps = 0, last_yield = -1;
        double exact_prefill = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            exact_prefill += step_ms;
            if (!st.should_try_yield(share, i, N, 8192, (double) (i + 1))) continue;
            ++syncs;
            if (st.commit_sync_and_should_run(share, i, exact_prefill)) {
                st.record_window(win_ms);
                const int64_t gap = i - last_yield;
                if (gap > max_gap_steps) max_gap_steps = gap;
                last_yield = i;
            }
        }
        CHECK(syncs == st.yields);   // every sync produced a real window (zero wasted syncs on uniform steps)
        CHECK(max_gap_steps <= 2);   // sibling wait <= 2 steps (~240 ms vs 7200 ms)
        CHECK(st.yields >= 30 && st.yields <= 36);
        CHECK(st.remaining_chunk_budget_ms(share, exact_prefill + st.decode_spent_ms) == 0.0);
    }
    // heterogeneous step sim: one fast 1 ms step must not starve later heavy steps
    {
        StepYieldState st;
        constexpr int64_t N = 20;
        constexpr double win_ms = 80.0, share = 0.5;
        double exact_prefill = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            exact_prefill += (i == 1) ? 1.0 : 120.0;
            if (!st.should_try_yield(share, i, N, 1500, (double) (i + 1))) continue;
            if (st.commit_sync_and_should_run(share, i, exact_prefill)) st.record_window(win_ms);
        }
        CHECK(st.yields >= 10);
        CHECK(st.mean_step_ms > 50.0);
    }
    // tiny chunk and zero share stay inert
    {
        StepYieldState st;
        CHECK(!st.should_try_yield(0.5, 0, 60, kStepYieldMinTokens - 1, 10.0));
        CHECK(!st.should_try_yield(0.0, 0, 60, 8192, 10.0));
        CHECK(st.remaining_chunk_budget_ms(0.0, 5000.0) == 0.0);
    }
    if (fails == 0) std::printf("batch_read_test: ok\n");
    return fails == 0 ? 0 : 1;
}
