// UnbiasedStrata: the engine adapter against the fake engine (frontend/tests/fake-engine.py). No GPU, no model.
//
//   c++ -std=c++20 -I frontend frontend/tests/engine_test.cpp -o engine_test && ./engine_test frontend/tests/fake-engine.py
//
// Cases, each the shape of a bug UnbiasedStrata 1 met:
//   1. READY parsed: context and the stop capability
//   2. a request: tokens come back, DONE carries the counts, the adapter is idle afterwards
//   3. cancel: STOP mid-request, the rest is drained to DONE finish=cancel, the next request is clean
//   4. backpressure: a 100k-token burst the caller abandons does not fill the pipe for ever (drain to DONE)
//   5. ERR: a refused request leaves the adapter usable
//   6. the engine dies mid-request: EOF is reported, reap_exit names the exit code
//   7. a DONE whose prompt size does not match is visible to the caller (the context refuses such a reply)
//   8/9/10/11/12. the head_vocab surface: the INFO geometry, the GEN line's head_vocab=, the full-head promote
//      counter
//   13. --slots: the engine's SLOT line reaches the adapter with its figures and does not disturb the request
#include "engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <string>
#include <vector>
#include <fstream>

using strata_frontend::Engine;
using strata_frontend::EngineLine;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

struct Run {
    std::vector<int32_t> tokens;
    EngineLine done, slot, pp;
    bool got_done = false, got_err = false, got_eof = false, got_slot = false, got_pp = false;
    std::string err;
};

// read until DONE/ERR/EOF; `cancel_after` tokens -> send STOP; `abandon_after` tokens -> stop reading tokens into
// the vector (the caller is "gone") but keep draining
static Run run(Engine & e, int cancel_after = -1, int timeout_ms = 5000) {
    Run r;
    EngineLine line;
    const int64_t deadline = Engine::now_ms() + timeout_ms;
    while (Engine::now_ms() < deadline) {
        if (!e.next_line(line, 50)) continue;
        switch (line.kind) {
            case EngineLine::TOKEN:
                r.tokens.push_back(line.token);
                if (cancel_after >= 0 && (int) r.tokens.size() == cancel_after) e.stop();
                break;
            case EngineLine::PP:    r.pp = line; r.got_pp = true; break;
            case EngineLine::SLOT:  r.slot = line; r.got_slot = true; break;
            case EngineLine::DONE: r.done = line; r.got_done = true; return r;
            case EngineLine::ERR:  r.err = line.message; r.got_err = true; return r;
            case EngineLine::EOF_: r.got_eof = true; return r;
            default: break;
        }
    }
    std::fprintf(stderr, "FAIL: timed out waiting for DONE\n");
    ++failures;
    return r;
}

static bool start(Engine & e, const std::string & script, const std::vector<std::pair<std::string, std::string>> & env) {
    for (auto & kv : env) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    std::string err;
    const bool ok = e.start(script, {script}, err) && e.wait_ready(err, 10);
    for (auto & kv : env) ::unsetenv(kv.first.c_str());
    if (!ok) std::fprintf(stderr, "start: %s\n", err.c_str());
    return ok;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: engine_test <fake-engine.py>\n"); return 2; }
    const std::string script = argv[1];

    // 1 + 2: READY, one request echoing the prompt
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_CONTEXT", "2048"}}));
        CHECK(e.ready());
        CHECK(e.max_context() == 2048);
        CHECK(e.can_stop());
        CHECK(e.info().count("engine") && e.info().at("engine") == "fake");
        CHECK(e.send_request("GEN 10 temperature=0.6", {5, 6, 7}));
        CHECK(e.busy());
        Run r = run(e);
        CHECK(r.got_done);
        CHECK((r.tokens == std::vector<int32_t>{5, 6, 7}));
        CHECK(r.done.produced == 3 && r.done.prompt_n == 3 && r.done.finish == "stop");
        CHECK(!e.busy());
        // max_new caps it
        CHECK(e.send_request("GEN 2", {1, 2, 3, 4}));
        r = run(e);
        CHECK(r.got_done && r.tokens.size() == 2 && r.done.finish == "length");
        e.quit();
        CHECK(!e.alive());
    }

    // 3: cancel mid-request, then a clean next request
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_N_TOKENS", "1000"}, {"FAKE_DELAY_MS", "2"}}));
        CHECK(e.send_request("GEN 1000", {1}));
        Run r = run(e, /* cancel_after */ 5);
        CHECK(r.got_done);
        CHECK(r.done.finish == "cancel");
        CHECK(r.tokens.size() < 1000);
        CHECK(e.send_request("GEN 3", {9}));
        r = run(e);
        CHECK(r.got_done && r.done.finish == "length" && r.tokens.size() == 3);
        e.quit();
    }

    // 4: a burst the caller abandons; the pipe would hold ~64 KB, the burst is ~700 KB
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_N_TOKENS", "100000"}}));
        CHECK(e.send_request("GEN 100000", {1}));
        Run r = run(e, /* cancel_after */ 1, /* timeout */ 30000);
        CHECK(r.got_done);
        // FAKE_N_TOKENS still applies, so the reply is one token of id 100 cut by max_new; what matters is
        // that nothing of the abandoned burst leaks into it
        CHECK(e.send_request("GEN 1", {2}));
        r = run(e);
        CHECK(r.got_done && r.tokens.size() == 1 && r.done.finish == "length");
        e.quit();
    }

    // 5: ERR leaves the adapter usable
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_ERR", "prompt too long"}}));
        CHECK(e.send_request("GEN 1", {1}));
        Run r = run(e);
        CHECK(r.got_err && r.err == "prompt too long");
        CHECK(!e.busy());
        CHECK(e.alive());
        e.quit();
    }

    // 6: the engine dies mid-request
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_N_TOKENS", "50"}, {"FAKE_DIE_AFTER", "3"}}));
        CHECK(e.send_request("GEN 50", {1}));
        Run r = run(e);
        CHECK(r.got_eof);
        CHECK(r.tokens.size() == 3);
        std::string why;
        for (int i = 0; i < 50 && !e.reap_exit(why); ++i) ::usleep(10 * 1000);
        CHECK(why == "engine exited with code 3");
        CHECK(!e.alive());
    }

    // 7: prompt size mismatch is visible
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_PROMPT_N", "99"}}));
        CHECK(e.send_request("GEN 5", {1, 2}));
        Run r = run(e);
        CHECK(r.got_done && r.done.prompt_n == 99);
        e.quit();
    }

    // 8: the INFO line carries the head_vocab geometry
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_INFO", "head_vocab=4 head_vocab_fallback=1"}}));
        CHECK(e.info().at("head_vocab") == "4");
        CHECK(e.info().at("head_vocab_fallback") == "1");
        e.quit();
    }
    // 9: a GEN header carrying head_vocab is logged verbatim
    {
        const std::string logfile = "/tmp/head_vocab_engine_test.log";
        ::unlink(logfile.c_str());
        Engine e;
        CHECK(start(e, script, {{"FAKE_GEN_LOG", logfile}}));
        CHECK(e.send_request("GEN 2 head_vocab=subset", {1, 2}));
        Run r = run(e);
        CHECK(r.got_done);
        std::ifstream in(logfile);
        std::string contents((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        CHECK(contents.find("head_vocab=subset") != std::string::npos);
        ::unlink(logfile.c_str());
        e.quit();
    }
    // 10: the full-head promote counter (docs/HEAD_VOCAB.md). The engine owns it, the adapter keeps it current
    //     from the engine's INFO lines, and what it counts is the promote: a request the compact head could not
    //     answer. Zero at start-up, one for the uncovered prompt, and NOT one for the requests the compact head
    //     served - a counter that moved on every request would pass a snapshot test and be useless.
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_INFO", "head_vocab=2 head_vocab_fallback=1"}, {"FAKE_HEAD_SUBSET", "10,11"}}));
        CHECK(e.info().at("head_vocab_full_head_requests") == "0");   // the INFO line seeds it
        CHECK(e.head_vocab_full_head_requests() == 0);
        CHECK(e.send_request("GEN 2 head_vocab=subset", {10, 11, 12}));   // forced compact, uncovered prompt and all
        Run r = run(e);
        CHECK(r.got_done);
        CHECK(e.head_vocab_full_head_requests() == 0);
        CHECK(e.send_request("GEN 2", {10, 11}));   // auto, every token in the subset: the compact head answers
        r = run(e);
        CHECK(r.got_done);
        CHECK(e.head_vocab_full_head_requests() == 0);
        CHECK(e.send_request("GEN 2", {10, 99}));   // auto, token 99 has no compact row: promoted to the full head
        r = run(e);
        CHECK(r.got_done);
        CHECK(e.head_vocab_full_head_requests() == 1);
        CHECK(e.send_request("GEN 2 head_vocab=full", {10}));   // an explicit ask is a full-head request too
        r = run(e);
        CHECK(r.got_done);
        CHECK(e.head_vocab_full_head_requests() == 2);
        e.quit();
    }
    // 11: the seeded zero, which is what every engine in this repo does on its start-up INFO line whether or not
    //     --head-vocab was passed (one unconditional printf in generate.cpp, the same field in ik2). An engine with
    //     nothing to promote to therefore exposes the series at 0 rather than leaving a hole in /metrics, and a
    //     request it answers from its own (full) head does not move it: docs/HEAD_VOCAB.md promises a flat 0 here,
    //     and rate() needs a series that exists from t0.
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_INFO",
                                 "head_vocab=248320 head_vocab_fallback=0 head_vocab_full_head_requests=0"}}));
        CHECK(e.info().count("head_vocab_full_head_requests") == 1);
        CHECK(e.head_vocab_full_head_requests() == 0);
        CHECK(e.send_request("GEN 2", {1, 2}));   // a full head answering its own request is not a promote
        Run r = run(e);
        CHECK(r.got_done);
        CHECK(e.head_vocab_full_head_requests() == 0);
        e.quit();
    }
    // 12: and the other end: an engine that never reports the field (a build from before it existed) gets NO
    //     number invented for it. -1 is the adapter's "never reported", and /metrics turns that into an absent
    //     series (frontend/strata_context.cpp), never a zero the engine never promised.
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_INFO", "head_vocab=248320 head_vocab_fallback=0"}}));
        CHECK(e.info().count("head_vocab_full_head_requests") == 0);
        CHECK(e.head_vocab_full_head_requests() == -1);
        CHECK(e.send_request("GEN 2 head_vocab=full", {1, 2}));   // even an explicit ask invents no count
        Run r = run(e);
        CHECK(r.got_done);
        CHECK(e.head_vocab_full_head_requests() == -1);
        e.quit();
    }
    // 13: --slots. The engine says which conversation a request went on with on a SLOT line before its answer;
    //     the adapter parses it and the request itself is undisturbed. A second identical prompt goes on with the
    //     same slot, holding the whole prompt (the fake mirrors strata-ik2's pick; its stderr scorecard is
    //     invisible here by design - the adapter only ever reads stdout).
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_SLOTS", "2"}, {"FAKE_SCORECARD", "1"}}));
        CHECK(e.info().at("slots") == "2");   // the geometry line carries it, like head_vocab's
        CHECK(e.send_request("GEN 10", {5, 6, 7}));
        Run r = run(e);
        CHECK(r.got_done && r.got_slot);
        CHECK(r.slot.slot == 0 && r.slot.slot_n == 2 && r.slot.slot_prompt_n == 3);
        CHECK((r.tokens == std::vector<int32_t>{5, 6, 7}));
        CHECK(e.send_request("GEN 10", {5, 6, 7}));   // the same conversation again
        r = run(e);
        CHECK(r.got_done && r.got_slot);
        CHECK(r.slot.slot == 0 && r.slot.slot_held == 3);   // the slot that holds it wins, and holds it all
        CHECK(!e.busy());
        e.quit();
    }
    // 14: PP field 5 (reused) parsed when RESUME is omitted (strata-ik2 / strata-dsv41),
    //     and absent on 4-field PP (strata / strata-poly).
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_PP_REUSED", "2"}, {"FAKE_OMIT_RESUME", "1"}}));
        CHECK(e.send_request("GEN 2", {5, 6, 7}));
        Run r = run(e);
        CHECK(r.got_done && r.got_pp);
        CHECK(r.pp.pp_done == 3 && r.pp.pp_total == 3);
#ifdef NEGCTL_PP_REUSED
        CHECK(!r.pp.pp_has_reused);
#else
        CHECK(r.pp.pp_has_reused && r.pp.pp_reused == 2);
#endif
        e.quit();
    }
    {
        Engine e;
        CHECK(start(e, script, {}));
        CHECK(e.send_request("GEN 2", {5, 6, 7}));
        Run r = run(e);
        CHECK(r.got_done && r.got_pp);
        CHECK(!r.pp.pp_has_reused && r.pp.pp_reused == 0);
        e.quit();
    }
    // 15: BDONE 7-field MTP stats propagated through EngineLine.
    {
        Engine e;
        CHECK(start(e, script, {{"FAKE_BATCH_SLOTS", "2"}, {"FAKE_TOKENS", "10,11,12,13"}, {"FAKE_BDONE_MTP", "2,3,2"}}));
        CHECK(e.send_bgen(0, "GEN 8", {1, 2}));
        EngineLine line;
        bool got_bdone = false;
        EngineLine bdone;
        const int64_t deadline = Engine::now_ms() + 5000;
        while (Engine::now_ms() < deadline && !got_bdone) {
            if (!e.next_line(line, 50)) continue;
            if (line.kind == EngineLine::BDONE) { bdone = line; got_bdone = true; }
        }
        CHECK(got_bdone);
        CHECK(bdone.bslot == 0 && bdone.produced == 4 && bdone.finish == "stop");
        CHECK(bdone.draft_accepted == 2 && bdone.draft_offered == 3);
        CHECK(bdone.has_verify_steps && bdone.verify_steps == 2);
        e.quit();
    }
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("engine_test: 15 cases passed\n");
    return 0;
}
