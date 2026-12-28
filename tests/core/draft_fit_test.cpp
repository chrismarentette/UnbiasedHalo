// tests/core/draft_fit_test.cpp - the draft-context fit budget (id:4174de): the llama.cpp #35189 rule
// (841b0c287) ported into the expert-cache reserve, pinned host-only.  CPU only, no GPU.
//
// Three pins:
//   1. the rule's shape - the ring rule of MtpDrafter::load(), the per-slot multipliers, the post-size split
//      (the reserve term), monotonicity in window / rows / slots;
//   2. the QFN 2-slot residency proof against the 121.2 GiB GTT ceiling, sized from the MEASURED prod
//      workmix (orchestrator note 2026-12-27 15:09: 7d 20,560 requests, prompt lengths up to ~147k with
//      146,839/147,031 prefix reuse) - every constant cited beside it;
//   3. the planted oversubscription control: a budget over its ceiling must FAIL CLOSED with a named error
//      (the gate's teeth - a check that never went red proves nothing).
#include "strata/core/draft_fit.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

using namespace strata::core;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;

// ---- the QFN geometry the kernels are compiled for (docs/UNSLOTH_Q4.md: Qwen3.8-Flash-Next, qwen4exp)
const ModelGeometry& g() { return kCompiledGeometry; }

// An independent transcription of the module's KV formula (the mirror of qsa_state_bytes for the drafter's
// call signature), so an edit to src/core/draft_fit.cpp that drifts from the rule fails here.
uint64_t expect_state_bytes(const ModelGeometry& gm, int64_t max_cells, int64_t max_t, int64_t window,
                            DrafterKvFormat kv) {
    const int64_t page_size = 4;             // qsa_real_shapes(): one page = one indexer block
    const int64_t ring = (window > 0 && window < max_cells) ? window + 4 * max_t + 64 : 0;
    const int64_t pages = ring > 0 ? (ring + page_size - 1) / page_size
                                   : (max_cells + page_size - 1) / page_size;
    const int64_t pooled = ring > 0 ? 2 : max_cells / gm.idx_block + 2;
    const int64_t n_head_kv = gm.n_head_kv, head_dim = gm.head_dim, idx_dim = gm.idx_key_dim;
    uint64_t pool;
    switch (kv) {
    case DrafterKvFormat::Int8: pool = (uint64_t) pages * page_size * (n_head_kv * head_dim * 2 + n_head_kv * (head_dim / 64) * 2 * 2) + 64; break;
    case DrafterKvFormat::Fp16: pool = (uint64_t) pages * page_size * n_head_kv * head_dim * 2 * 2; break;
    default: pool = 0; break;   // Q4 not exercised here
    }
    uint64_t n = pool + 64 + (uint64_t) pages * 4 + (uint64_t) (gm.idx_block - 1) * idx_dim * 4 +
               (uint64_t) idx_dim * 4 + (uint64_t) pooled * idx_dim * 4 + 16 + 16 + 16 + (uint64_t) gm.n_head * 4;
    n = (n + 15) & ~15ull;
    return n + 256;
}

DraftFitInputs qfn_2slot(bool with_slots) {
    DraftFitInputs in;
    in.g = g();
    in.cls = DrafterClass::Mtp;
    in.kv = DrafterKvFormat::Int8;   // prod runs --kv int8 (CHANGELOG.md:69, gfx1151 verified section)
    in.max_t = 4;                    // --spec 4 (audit sec 3.1: QFN n_draft_max ~ 3-4)
    in.slot_max_t = 4;
    in.window = 32768;               // --mtp-window default (generate.cpp:674)
    in.max_cells = 147031;           // the prod workmix's longest prompt (orchestrator note 2026-12-27 15:09)
    in.n_slot_drafters = with_slots ? 2 : 0;   // --batch 2 --batch-mtp
    // bind(): logits (max_t * n_vocab * 4) + the draft head over data/draft_vocab.bin's 106,299 rows
    // (Q8_0 row: 2560 B + 80 scales * 2 B) + the id map.  MtpDrafter::bind_bytes()'s terms, priced by hand.
    const uint64_t logits = 4 * (uint64_t) g().n_vocab * 4;
    const uint64_t head = 106299ull * 2720;
    const uint64_t ids = 106299ull * 4;
    in.bind_bytes_solo = logits + head + ids;
    in.bind_bytes_slot_each = in.bind_bytes_solo;
    // the slot residual-row buffer: spec * hc * n_embd * sizeof(float) (generate.cpp, batch MTP slot rows)
    in.residual_row_bytes_each = 4 * (uint64_t) g().hc * (uint64_t) g().n_embd * 4;
    in.extra_bytes = 0;
    return in;
}

void test_rule_shape() {
    // the ring rule: window + 4 * max_t + 64 cells, page-rounded (MtpDrafter::load())
    DraftFitInputs in = qfn_2slot(false);
    DraftFitBudget b = draft_fit_budget(in);
    check(b.ok, "the solo fixture budgets clean");
    check(b.kv_ring_bytes == expect_state_bytes(g(), 147031, 4, 32768, DrafterKvFormat::Int8),
          "the KV ring matches the independent transcription of the load() ring rule");
    // fully resident when the window is not under the session's capacity
    in.window = 147031;
    DraftFitBudget full = draft_fit_budget(in);
    check(full.ok && full.kv_ring_bytes == expect_state_bytes(g(), 147031, 4, 147031, DrafterKvFormat::Int8),
          "window >= max_cells prices the fully-resident state");
    check(full.kv_ring_bytes > b.kv_ring_bytes, "the fully-resident fallback is never smaller than the ring");
    // (iii) the per-slot multipliers: --batch 2 --batch-mtp carries ring + bind + residual rows per slot
    DraftFitInputs two = qfn_2slot(true);
    DraftFitBudget t2 = draft_fit_budget(two);
    check(t2.ok, "the 2-slot fixture budgets clean");
    check(t2.n_drafters == 3, "three drafters: the solo one and the two slots");
    check(t2.kv_ring_bytes == 3 * b.kv_ring_bytes, "each slot drafter carries its own ring");
    check(t2.bind_bytes == 3 * two.bind_bytes_solo, "each slot drafter carries its own bind");
    check(t2.staging_bytes == 2 * two.residual_row_bytes_each, "each slot carries its residual-row buffer");
    check(t2.total_bytes == t2.kv_ring_bytes + t2.bind_bytes + t2.staging_bytes, "the total is the itemised sum");
    // the reserve term: the ring and the weights are allocated at load(), before the free figure - the
    // reserve carries only what bind() and the slot rows allocate after the sizing
    check(t2.post_size_bytes == t2.bind_bytes + t2.staging_bytes, "the post-size term is bind + staging");
    check(t2.post_size_bytes < t2.total_bytes, "the ring is out of the post-size term (already allocated)");
    // monotonicity: window / rows / slots each grow the budget, never shrink it
    DraftFitInputs w = qfn_2slot(false);
    w.window = 65536;
    check(draft_fit_budget(w).kv_ring_bytes > b.kv_ring_bytes, "a wider window grows the ring");
    DraftFitInputs r = qfn_2slot(false);
    r.max_t = 8;
    check(draft_fit_budget(r).kv_ring_bytes > b.kv_ring_bytes, "deeper chains grow the ring");
    check(t2.kv_ring_bytes > b.kv_ring_bytes && t2.total_bytes > b.total_bytes, "slots grow the budget");
    // (iv) the classes beyond MTP price their extras through the same rule
    DraftFitInputs df = qfn_2slot(false);
    df.cls = DrafterClass::DFlash2;
    df.extra_bytes = 96 * MiB;   // a DFlash2 tap/pack buffer, say
    DraftFitBudget dfb = draft_fit_budget(df);
    check(dfb.ok && dfb.staging_bytes == 96 * MiB && dfb.total_bytes == b.total_bytes + 96 * MiB,
          "a DFlash2 extra prices through the staging term");
    check(std::string(drafter_class_name(DrafterClass::DFly2)) == "DFly2" &&
          std::string(drafter_class_name(DrafterClass::DSpark)) == "DSpark",
          "the drafter classes are named");
}

void test_fail_closed() {
    // the planted oversubscription control: a budget over its ceiling FAILS CLOSED, naming the invariant
    DraftFitInputs in = qfn_2slot(true);
    DraftFitBudget over = draft_fit_budget(in, 64 * MiB);
    check(!over.ok, "a planted oversubscription fails closed");
    check(over.error.find("draft-fit oversubscription") != std::string::npos,
          "the fail-closed error names the invariant");
    check(over.error.find("MTP") != std::string::npos, "the error names the drafter class");
    // the same fixture under a ceiling it fits under stays green (the control is the ceiling, not the fixture)
    DraftFitBudget under = draft_fit_budget(in, 4 * GiB);
    check(under.ok && under.error.empty(), "a budget under its ceiling stays green");
    // out-of-range inputs fail closed too, naming the range
    DraftFitInputs bad = qfn_2slot(false);
    bad.max_t = 0;
    check(!draft_fit_budget(bad).ok, "max_t = 0 fails closed");
    check(draft_fit_budget(bad).error.find("draft-fit inputs out of range") != std::string::npos,
          "the out-of-range error names the range");
    DraftFitInputs bad2 = qfn_2slot(false);
    bad2.n_slot_drafters = -1;
    check(!draft_fit_budget(bad2).ok, "negative slot drafters fail closed");
}

// The QFN 2-slot residency proof: --batch 2 --batch-mtp at the prod workmix's longest prompt must still
// leave the expert cache at the prod floor inside the 121.2 GiB GTT ceiling.  A sizing proof, not a
// measurement: every constant is cited, and the arithmetic mirrors the auto-sizing path it prices
// (generate.cpp: reserve = vram_reserve + prefill + draft post-size + pipe, slots = (free - reserve) / blob).
void test_qfn_2slot_residency() {
    constexpr uint64_t gtt_ceiling = (uint64_t) (121.2 * (double) GiB);   // card id:4174de ACCEPT: the node2 GTT ceiling
    constexpr int64_t vram_reserve_mib = 700;                             // generate.cpp:608 default
    constexpr uint64_t blob = (uint64_t) (3.7 * (double) GiB) / 1280;     // docs/UNSLOTH_Q4.md GPU line: 1,280 experts = 3.7 GiB
    DraftFitInputs in = qfn_2slot(true);
    DraftFitBudget b = draft_fit_budget(in, gtt_ceiling);   // the whole draft context must fit the ceiling
    check(b.ok, "the 2-slot draft context fits the GTT ceiling on its own");
    check(b.total_bytes < 2 * GiB, "the draft context stays small against the ceiling (it is a budget, not the model)");

    // resident BEFORE the cache is sized (the free figure the auto-sizing reads is net of these):
    const uint64_t model_non_expert = (uint64_t) (111334654784.0 - 71.7 * (double) GiB);
    // docs/UNSLOTH_Q4.md:57 (the four shards, 111,334,654,784 B) less :12 (the routed experts, 71.7 GiB)
    const uint64_t native_head = (uint64_t) (0.6 * (double) GiB);   // the Q8_0 output head over 248,320 rows
    // main session KV, 2 slots at the workmix's 147,031 cells, --kv int8: QSA 12 layers x 1056 B/cell
    // (kv_q8_bytes_per_cell) + GDN 36 layers x 3,268,608 B (geometry.hpp: ssm_state_size * ssm_v_heads *
    // ssm_state_size * 4 + ssm_conv_channels * (ssm_d_conv - 1) * 4)
    const uint64_t qsa = 12ull * 147031 * 1056, gdn = 36ull * (128 * 48 * 128 + 10240 * 3) * 4;
    const uint64_t session_kv = 2 * (qsa + gdn);
    const uint64_t drafter_weights = 839 * MiB;   // generate.cpp:4434 (kDrafterMib: "the MTP drafter (839 MiB)")
    const uint64_t resident_before = model_non_expert + native_head + session_kv + drafter_weights + b.kv_ring_bytes;
    check(resident_before < gtt_ceiling, "the resident base alone fits the ceiling");

    // the auto-sizing mirror: free = ceiling - resident; reserve = 700 MiB + the draft post-size (the prompt
    // path borrows the cache slots in prod, so prefill_mib is 0; no --pipeline-windows, so pipe_first is 0)
    const int64_t free_b = (int64_t) (gtt_ceiling - resident_before);
    const int64_t reserve = (vram_reserve_mib << 20) + (int64_t) b.post_size_bytes;
    const int64_t slots = free_b > reserve ? (free_b - reserve) / (int64_t) blob : 0;
    check(slots >= 20000, "the cache still reaches the prod floor (--min-expert-slots 20000, docs/EXPERT_CACHE_RESIDENCY.md): QFN 2-slot residency holds against the 121.2 GiB ceiling");
    // and the fail-closed side of the same proof: a ceiling the draft context cannot live under stops the
    // start with the named error instead of sizing a cache that cannot hold it
    DraftFitBudget over = draft_fit_budget(in, b.total_bytes - 1);
    check(!over.ok && over.error.find("draft-fit oversubscription") != std::string::npos,
          "one byte under the draft context fails closed, naming the invariant");
    std::fprintf(stderr, "draft_fit: QFN 2-slot proof: %lld drafters, total %.1f MiB (ring %.1f, bind %.1f, staging %.1f), "
                         "resident %.2f GiB, reserve %.0f MiB -> %lld slots >= 20000 under the %.1f GiB ceiling\n",
                 (long long) b.n_drafters, (double) b.total_bytes / (double) MiB, (double) b.kv_ring_bytes / (double) MiB,
                 (double) b.bind_bytes / (double) MiB, (double) b.staging_bytes / (double) MiB,
                 (double) resident_before / (double) GiB, (double) reserve / (double) MiB, (long long) slots,
                 121.2);
}

void test_ccd4df_holes(const char* gen_path) {
    // (a) Non-zero ceiling computed from free_after_load + kv_ring_bytes fails closed only when post_size > free_after_load
    DraftFitInputs in = qfn_2slot(true);
    DraftFitBudget base = draft_fit_budget(in);
    check(base.ok && base.post_size_bytes > 0 && base.kv_ring_bytes > 0, "base budget populated");
    check(draft_fit_ceiling_after_load(0, base.kv_ring_bytes) == 0,
          "unavailable free_after_load (0) yields ceiling 0 (no false failure)");
    const uint64_t tight_ok = draft_fit_ceiling_after_load(base.post_size_bytes, base.kv_ring_bytes);
    check(draft_fit_budget(in, tight_ok).ok, "exact free_after_load == post_size_bytes fits (ring not double-charged)");
    const uint64_t tight_over = draft_fit_ceiling_after_load(base.post_size_bytes - 1, base.kv_ring_bytes);
#if defined(STRATA_NEGCTL_DRAFT_FIT_CEILING)
    (void) tight_over;
    check(!draft_fit_budget(in, 0).ok, "negctl: ceiling_bytes=0 never fails closed");
#else
    check(!draft_fit_budget(in, tight_over).ok, "1 byte short of post_size_bytes fails closed against real ceiling");
#endif
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    check(draft_fit_ceiling_after_load(max_u64 - 10, 100) == max_u64, "ceiling addition saturates cleanly");

    // (b) When native_head is unloaded (row_bytes=0) and fit_head is last_st->head, slot drafters must price fit_head
    DraftFitInputs slot_zero = qfn_2slot(true);
    slot_zero.bind_bytes_slot_each = 0;  // old bug when native_head.row_bytes() == 0
    const DraftFitBudget b_zero = draft_fit_budget(slot_zero);
    check(b_zero.bind_bytes < base.bind_bytes, "pricing slot drafters from unloaded native_head under-prices bind_bytes");

    // (c) keep_free deducts post_size_bytes (+ pipe_first) and saturates safely
    const uint64_t res = 700 * MiB;
    const uint64_t pipe = 128 * MiB;
    const uint64_t keep = draft_fit_keep_free_bytes(res, pipe, base.post_size_bytes);
    check(keep == res + pipe + base.post_size_bytes, "keep_free sums reserve + pipe_first + post_size_bytes");
    check(keep > res + pipe, "keep_free strictly exceeds reserve + pipe_first when MTP post_size > 0");
    check(draft_fit_keep_free_bytes(max_u64 - 5, 10, 1) == max_u64, "keep_free saturates cleanly");

    // (d) Verify live generate.cpp fixes all 4 ccd4df holes
    if (gen_path != nullptr) {
        std::ifstream f(gen_path);
        check(static_cast<bool>(f), "must be able to read generate.cpp");
        const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const size_t decl_pos = src.find("strata::core::DraftFitBudget draft_fit_b;");
        const size_t mmap_pos = src.find("if (o.mmap_experts) {");
        check(decl_pos != std::string::npos && mmap_pos != std::string::npos && decl_pos < mmap_pos,
              "draft_fit_b must be hoisted above if (o.mmap_experts)");
        check(src.find("draft_fit_ceiling_after_load(") != std::string::npos,
              "generate.cpp must pass a real headroom ceiling via draft_fit_ceiling_after_load");
        check(src.find("slot_mtp.front()->bind_bytes(native_head.row_bytes()") == std::string::npos,
              "generate.cpp must not pass native_head.row_bytes() for bind_bytes_slot_each");
        check(src.find("slot_mtp.front()->bind_bytes(fit_head->row_bytes()") != std::string::npos,
              "generate.cpp must pass fit_head->row_bytes() for bind_bytes_slot_each");
        const size_t kf1 = src.find("draft_fit_keep_free_bytes(");
        const size_t kf2 = kf1 == std::string::npos ? std::string::npos : src.find("draft_fit_keep_free_bytes(", kf1 + 1);
        check(kf1 != std::string::npos && kf2 != std::string::npos,
              "generate.cpp must reserve post_size_bytes via draft_fit_keep_free_bytes in both sized_slots loops");
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_rule_shape();
    test_fail_closed();
    test_qfn_2slot_residency();
    test_ccd4df_holes(argc > 1 ? argv[1] : nullptr);
    std::fprintf(stderr, "draft_fit_test: %d checks PASS\n", checks);
    return 0;
}
