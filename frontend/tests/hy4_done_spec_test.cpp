// Pure-host unit test for the strata-hy4 DONE speculative-telemetry wire (card c78201).
//
// The engine's per-request DONE line carries the speculative decode counters:
//   DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused> <verify_steps>
// (src/hy4flash/run/hy4_serve.hip.h, the proto("DONE ...) at the end of the request loop). The front end parses
// it in frontend/engine.hpp's Engine::classify; strata_context.cpp's on_done then feeds the three
// llamacpp:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total Prometheus counters from it.
//
// The hy4 engine binary is HIP-only, so this test carries the wire format itself (hy4_done_line below, kept
// byte-identical to the engine's proto) and parses it through the REAL production parser (Engine::next_line ->
// classify) via a scripted /bin/sh "engine". check_engine_wire() then reads src/hy4flash/run/hy4_serve.hip.h
// (STRATA_REPO_ROOT) and fails if the engine's format string ever drifts from this test's copy: the wire
// contract is guarded from both ends.
//
// Build & run without a model, a GPU or llama.cpp (STRATA_REPO_ROOT points at the repo root for the wire check):
//   g++-15 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -I frontend
//       -DSTRATA_REPO_ROOT='"$PWD"' frontend/tests/hy4_done_spec_test.cpp -o /tmp/hy4_done_spec_test
//
// Planted negative controls (each build MUST exit RED rc=1):
//   -DHY4_DONE_NEGCTL_SWAP   tamper the wire: swap drafts_accepted <-> drafts_offered
//   -DHY4_DONE_NEGCTL_SHIFT  tamper the wire: verify_steps rides before reused (shifts the reused field)

#include "../engine.hpp"

#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

using strata_frontend::Engine;
using strata_frontend::EngineLine;

static int g_fails = 0;

#define CHECK(cond, msg)                                                                                       \
    do {                                                                                                       \
        if (!(cond)) {                                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                             \
            ++g_fails;                                                                                         \
        }                                                                                                      \
    } while (0)

// The engine's DONE wire format, verbatim from src/hy4flash/run/hy4_serve.hip.h (the proto("DONE ...) at the
// end of the request loop). Keep byte-identical: check_engine_wire() fails if the engine's format string ever
// drifts from this copy.
static std::string hy4_done_line(int made, int prompt_n, double prompt_ms, double decode_ms, const char* finish,
                                 long long d_acc, long long d_off, int reused, long long verify_steps) {
    char b[256];
#ifdef HY4_DONE_NEGCTL_SWAP
    std::swap(d_acc, d_off);  // tampered wire: the drafter's counters cross places
#endif
#ifdef HY4_DONE_NEGCTL_SHIFT
    std::snprintf(b, sizeof b, "DONE %d %d %.1f %.1f %s %lld %lld %lld %d", made, prompt_n, prompt_ms, decode_ms,
                  finish, d_acc, d_off, verify_steps, reused);
#else
    std::snprintf(b, sizeof b, "DONE %d %d %.1f %.1f %s %lld %lld %d %lld", made, prompt_n, prompt_ms, decode_ms,
                  finish, d_acc, d_off, reused, verify_steps);
#endif
    return std::string(b);
}

// Parse one DONE line through the REAL production parser: a scripted /bin/sh "engine" prints READY then the
// line verbatim (the env carries the bytes, so the parser sees exactly what hy4 would emit), then exits.
static bool parse_done_via_engine(const std::string& line, EngineLine& out, std::string& err) {
    Engine e;
    ::setenv("HY4_DONE_SPEC_TEST_LINE", line.c_str(), 1);
    std::string serr;
    const bool ok = e.start("/bin/sh", {"/bin/sh", "-c", "printf 'READY 4096 stop\\n%s\\n' \"$HY4_DONE_SPEC_TEST_LINE\""}, serr);
    ::unsetenv("HY4_DONE_SPEC_TEST_LINE");
    if (!ok) {
        err = "start: " + serr;
        return false;
    }
    if (!e.wait_ready(serr, 10)) {
        err = "ready: " + serr;
        e.quit();
        return false;
    }
    for (int i = 0; i < 8; ++i) {
        EngineLine l;
        if (!e.next_line(l, 5000)) {
            err = "timeout waiting for the DONE line";
            e.quit();
            return false;
        }
        if (l.kind == EngineLine::DONE) {
            out = l;
            e.quit();
            return true;
        }
        if (l.kind == EngineLine::EOF_) {
            err = "the scripted engine exited before DONE";
            e.quit();
            return false;
        }
        // anything else (the script emits none): keep reading, never hang on one
    }
    err = "no DONE line";
    e.quit();
    return false;
}

// The engine's own wire, read from the source tree: the proto("DONE ...) format string in hy4_serve.hip.h must
// be the 9-field one this test formats (verify_steps AFTER reused). Skipped when STRATA_REPO_ROOT is not set.
static void check_engine_wire() {
#ifdef STRATA_REPO_ROOT
    const std::string path = std::string(STRATA_REPO_ROOT) + "/src/hy4flash/run/hy4_serve.hip.h";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        CHECK(false, ("cannot open " + path + " for the wire-consistency check").c_str());
        return;
    }
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        text.append(buf, n);
    }
    std::fclose(f);
    // the request-loop DONE line is the only proto("DONE %d %d ...) in the file (the prefill/vision cancels are
    // proto("DONE 0 ...), the 4-field form without draft fields)
    const std::string needle = "proto(\"DONE %d %d %.1f %.1f %s %lld %lld %d %lld\"";
    CHECK(text.find(needle) != std::string::npos,
          "hy4_serve.hip.h's DONE format is the 9-field wire this test formats (verify_steps after reused)");
#endif
}

// A DFly2 request that drafted and verified: real counters, reused>0, verify_steps present.
static void test_real_spec_request() {
    const std::string wire = hy4_done_line(12, 34, 100.5, 250.2, "stop", 8, 21, 3, 6);
    CHECK(wire == "DONE 12 34 100.5 250.2 stop 8 21 3 6", "the wire bytes are the 9-field hy4 DONE");
    EngineLine d;
    std::string err;
    const bool ok = parse_done_via_engine(wire, d, err);
    CHECK(ok, ("parse via the production parser: " + err).c_str());
    if (!ok) {
        return;
    }
    CHECK(d.kind == EngineLine::DONE, "kind DONE");
    CHECK(d.produced == 12 && d.prompt_n == 34, "produced/prompt");
    CHECK(std::fabs(d.prompt_ms - 100.5) < 1e-9 && std::fabs(d.decode_ms - 250.2) < 1e-9, "prompt_ms/decode_ms");
    CHECK(d.finish == "stop", "finish");
    CHECK(d.draft_accepted == 8 && d.draft_offered == 21, "draft counters in wire positions 6/7");
    CHECK(d.reused == 3, "reused stays field 8 (not shifted by verify_steps)");
    CHECK(d.verify_steps == 6 && d.has_verify_steps, "verify_steps is field 9");
}

// --draft off: the engine still emits the 9-field line, every draft counter zero.
static void test_draft_off() {
    const std::string wire = hy4_done_line(5, 10, 50.0, 80.0, "stop", 0, 0, 0, 0);
    CHECK(wire == "DONE 5 10 50.0 80.0 stop 0 0 0 0", "the --draft off wire bytes");
    EngineLine d;
    std::string err;
    const bool ok = parse_done_via_engine(wire, d, err);
    CHECK(ok, ("parse via the production parser: " + err).c_str());
    if (!ok) {
        return;
    }
    CHECK(d.draft_accepted == 0 && d.draft_offered == 0, "draft off -> 0 0");
    CHECK(d.verify_steps == 0 && d.has_verify_steps, "verify_steps 0 with the field present");
    CHECK(d.reused == 0 && d.finish == "stop", "reused/finish");
}

// reused must not shift or be overwritten when verify_steps is present: three shapes (reused=0 with a
// distinct verify_steps, reused>verify_steps, and a big session-reuse reused with verify_steps=1).
static void test_reused_not_shifted() {
    {
        const std::string wire = hy4_done_line(7, 9, 30.0, 40.0, "length", 4, 10, 0, 9);
        EngineLine d;
        std::string err;
        const bool ok = parse_done_via_engine(wire, d, err);
        CHECK(ok, ("parse via the production parser: " + err).c_str());
        if (!ok) {
            return;
        }
        CHECK(d.reused == 0, "reused=0 is not overwritten by verify_steps");
        CHECK(d.verify_steps == 9 && d.has_verify_steps, "verify_steps=9 rides field 9");
        CHECK(d.draft_accepted == 4 && d.draft_offered == 10, "draft counters untouched by the shift check");
    }
    {
        const std::string wire = hy4_done_line(20, 40, 10.0, 20.0, "length", 15, 30, 5, 2);
        EngineLine d;
        std::string err;
        const bool ok = parse_done_via_engine(wire, d, err);
        CHECK(ok, ("parse via the production parser: " + err).c_str());
        if (!ok) {
            return;
        }
        CHECK(d.reused == 5 && d.verify_steps == 2, "reused=5 / verify_steps=2 keep their fields");
    }
    {
        const std::string wire = hy4_done_line(3, 100, 5.0, 6.0, "stop", 1, 4, 96, 1);
        EngineLine d;
        std::string err;
        const bool ok = parse_done_via_engine(wire, d, err);
        CHECK(ok, ("parse via the production parser: " + err).c_str());
        if (!ok) {
            return;
        }
        CHECK(d.reused == 96 && d.verify_steps == 1, "session-reuse reused=96 / verify_steps=1");
    }
}

// Backward compatibility: a legacy 8-field DONE (fake-engine / pre-c78201 engines) parses exactly as before,
// and the engine's 4-field prefill-cancel DONE yields finish=cancel with 0 0 drafts.
static void test_legacy_and_cancel() {
    {
        EngineLine d;
        std::string err;
        const bool ok = parse_done_via_engine("DONE 5 10 50.0 80.0 stop 0 0 0", d, err);
        CHECK(ok, ("parse via the production parser: " + err).c_str());
        if (!ok) {
            return;
        }
        CHECK(!d.has_verify_steps && d.verify_steps == 0, "legacy 8-field: no verify_steps");
        CHECK(d.produced == 5 && d.prompt_n == 10 && d.finish == "stop" && d.reused == 0, "legacy fields intact");
        CHECK(d.draft_accepted == 0 && d.draft_offered == 0, "legacy drafts 0 0");
    }
    {
        EngineLine d;
        std::string err;
        const bool ok = parse_done_via_engine("DONE 0 34 12.5 0.0 cancel", d, err);
        CHECK(ok, ("parse via the production parser: " + err).c_str());
        if (!ok) {
            return;
        }
        CHECK(d.finish == "cancel", "cancel finish");
        CHECK(d.draft_accepted == 0 && d.draft_offered == 0 && !d.has_verify_steps, "cancel before decode -> 0 0");
    }
}

// Another engine's tail after reused (strata-poly's expert stats, 15 fields): fields 1..8 parse exactly as
// before; field 9 is engine-specific data, not a verify step - on_done consumes it only for strata-hy4
// (engine_is_hy4 gate), so this parser-level shape must not leak into the hy4 counters.
static void test_foreign_tail_not_hy4() {
    EngineLine d;
    std::string err;
    const bool ok = parse_done_via_engine("DONE 12 34 100.5 250.2 stop 8 21 3 5 9 0 0 0.0 7 0", d, err);
    CHECK(ok, ("parse via the production parser: " + err).c_str());
    if (!ok) {
        return;
    }
    CHECK(d.produced == 12 && d.prompt_n == 34 && d.finish == "stop", "foreign tail: fields 1..5 intact");
    CHECK(d.draft_accepted == 8 && d.draft_offered == 21 && d.reused == 3, "foreign tail: fields 6..8 intact");
    CHECK(d.has_verify_steps, "the parser sees field 9 (the hy4 gate in on_done is what keeps it out of the counters)");
}

int main() {
    // The scripted engine exits right after its DONE line; Engine::quit() then writes QUIT into a closed pipe.
    // Ignore SIGPIPE so write() reports EPIPE and quit() reaps the child instead of killing this process (rc 141).
    ::signal(SIGPIPE, SIG_IGN);
    check_engine_wire();
    test_real_spec_request();
    test_draft_off();
    test_reused_not_shifted();
    test_legacy_and_cancel();
    test_foreign_tail_not_hy4();
    if (g_fails != 0) {
        std::fprintf(stderr, "hy4_done_spec_test: %d check(s) FAILED\n", g_fails);
        return 1;
    }
    std::printf("hy4_done_spec_test: all checks passed\n");
    return 0;
}