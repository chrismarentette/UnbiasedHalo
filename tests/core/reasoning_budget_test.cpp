#include "strata/core/reasoning_budget.hpp"

#include <cstdio>
#include <vector>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

int main() {
    using strata::core::ReasoningBudgetTracker;

    // 1. Parser valid & invalid cases
    {
        std::vector<int32_t> ids;
        std::vector<std::vector<int32_t>> seqs;
        std::string err;
        CHECK(strata::core::parse_rb_id_list("10,20,30", 100, ids, err));
        CHECK((ids == std::vector<int32_t>{10, 20, 30}));
        CHECK(!strata::core::parse_rb_id_list("", 100, ids, err));
        CHECK(!strata::core::parse_rb_id_list("10,100", 100, ids, err));
        CHECK(!strata::core::parse_rb_id_list("-1", 100, ids, err));
        CHECK(strata::core::parse_rb_id_seqs("50;51,52", 100, seqs, err));
        CHECK(seqs.size() == 2 && (seqs[0] == std::vector<int32_t>{50}) && (seqs[1] == std::vector<int32_t>{51, 52}));
        CHECK(!strata::core::parse_rb_id_seqs("50;;51", 100, seqs, err));
    }

    // 2. Prompt already inside <think> (init_state = Counting): triggers mid-window clamp, forces multi-token, re-arms on 2nd <think>
    {
        ReasoningBudgetTracker rb;
        rb.init(3, ReasoningBudgetTracker::Counting, {100}, {{101}}, {200, 101});
        CHECK(rb.active() && !rb.forcing());
        CHECK(!rb.observe(1)); // rem 2
        CHECK(!rb.observe(2)); // rem 1
        CHECK(rb.observe(3));  // rem 0 -> Forcing!
        CHECK(rb.forcing());
        CHECK(rb.next_forced() == 200);
        CHECK(rb.forcing());
        CHECK(rb.next_forced() == 101);
        CHECK(!rb.forcing());
        CHECK(rb.state == ReasoningBudgetTracker::Done);
        // Normal tokens in Done stay Done
        CHECK(!rb.observe(42));
        CHECK(rb.state == ReasoningBudgetTracker::Done);
        // Second <think> re-arms
        CHECK(!rb.observe(100));
        CHECK(rb.state == ReasoningBudgetTracker::Counting && rb.remaining == 3);
    }

    // 3. Natural </think> before budget ends transitions to Done without forcing
    {
        ReasoningBudgetTracker rb;
        rb.init(5, ReasoningBudgetTracker::Counting, {100}, {{101, 102}}, {101, 102});
        CHECK(!rb.observe(10));
        CHECK(!rb.observe(101));
        CHECK(!rb.observe(102));
        CHECK(rb.state == ReasoningBudgetTracker::Done);
        CHECK(!rb.forcing());
    }

    // 4. budget=0 starting in Forcing
    {
        ReasoningBudgetTracker rb;
        rb.init(0, ReasoningBudgetTracker::Forcing, {100}, {{101}}, {101});
        CHECK(rb.forcing());
        CHECK(rb.next_forced() == 101);
        CHECK(!rb.forcing());
        CHECK(rb.state == ReasoningBudgetTracker::Done);
    }

    if (failures == 0) std::printf("reasoning_budget_test: ok\n");
    return failures ? 1 : 0;
}
