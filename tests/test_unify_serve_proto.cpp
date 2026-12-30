// Pure-host round-trip parity test for include/strata/serve_proto.hpp (card bd6f8a).
//
// Every line emitted by the canonical formatters is fed to the REAL production parser in
// frontend/engine.hpp (Engine::next_line -> classify) through a scripted /bin/sh engine, proving
// byte-for-byte wire compatibility and exact field equality.
//
// Build & run without a model, a GPU or llama.cpp:
//   g++-15 -std=c++20 -Wall -Wextra -Werror -Wformat=2 -fsanitize=address,undefined
//       -I include -I frontend tests/test_unify_serve_proto.cpp -o /tmp/test_unify_serve_proto
//   /tmp/test_unify_serve_proto
//
// Planted negative controls (each build MUST exit RED rc=1):
//   -DSTRATA_NEGCTL_PROTO_SWAP_DRAFT      swap drafts_accepted <-> drafts_offered
//   -DSTRATA_NEGCTL_PROTO_NEWLINE_INJECT  leave CR/LF unsanitized in ERR
//   -DSTRATA_NEGCTL_PROTO_TRAILING_BADM   allow trailing DONE/BADM after a BGEN admission ERR
//   -DSTRATA_NEGCTL_PROTO_LOOSE_BATCH     accept trailing garbage in --batch N

#include "strata/serve_proto.hpp"
#include "engine.hpp"

#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::serve_proto::BgenErrorGuard;
using strata::serve_proto::Line;
using strata::serve_proto::parse_batch_arg;
using strata_frontend::Engine;
using strata_frontend::EngineLine;

static int g_fails = 0;

#define CHECK(cond, msg)                                                                                   \
    do {                                                                                                   \
        if (!(cond)) {                                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                         \
            ++g_fails;                                                                                     \
        }                                                                                                  \
    } while (0)

// Feeds `line` to a scripted engine printing READY then the line verbatim, parses it through the
// real Engine::next_line, and returns the first non-READY classified line.
static bool parse_via_engine(const std::string & line, EngineLine & out, std::string & err) {
    Engine e;
    ::setenv("SERVE_PROTO_TEST_LINE", line.c_str(), 1);
    std::string serr;
    const bool ok = e.start("/bin/sh",
                            {"/bin/sh", "-c", "printf 'READY 4096 stop\\n%s\\n' \"$SERVE_PROTO_TEST_LINE\""}, serr);
    ::unsetenv("SERVE_PROTO_TEST_LINE");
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
            err = "timeout waiting for the protocol line";
            e.quit();
            return false;
        }
        if (l.kind == EngineLine::EOF_) {
            err = "the scripted engine exited before the line";
            e.quit();
            return false;
        }
        out = l;
        e.quit();
        return true;
    }
    err = "no line";
    e.quit();
    return false;
}

static void test_solo_done_legacy_and_hy4() {
    // Legacy 8-field DONE
    const Line l8 = strata::serve_proto::format_done(12, 34, 100.5, 250.2, "stop", 8, 21, 3);
    CHECK(l8.str() == "DONE 12 34 100.5 250.2 stop 8 21 3", "legacy 8-field DONE wire bytes");
    {
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l8.str(), d, err);
        CHECK(ok, ("parse 8-field DONE: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::DONE, "kind DONE (8-field)");
            CHECK(d.produced == 12 && d.prompt_n == 34, "produced/prompt (8-field)");
            CHECK(d.prompt_ms == 100.5 && d.decode_ms == 250.2, "prompt_ms/decode_ms (8-field)");
            CHECK(d.finish == "stop", "finish (8-field)");
            CHECK(d.draft_accepted == 8 && d.draft_offered == 21, "draft counters in wire positions 6/7");
            CHECK(d.reused == 3, "reused is field 8");
            CHECK(!d.has_verify_steps && d.verify_steps == 0, "no verify_steps on legacy DONE");
        }
    }

    // 9-field DONE (strata-hy4, card c78201)
    const Line l9 = strata::serve_proto::format_done(7, 9, 30.0, 40.0, "length", 4, 10, 2, 6);
    CHECK(l9.str() == "DONE 7 9 30.0 40.0 length 4 10 2 6", "9-field DONE wire bytes");
    {
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l9.str(), d, err);
        CHECK(ok, ("parse 9-field DONE: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::DONE, "kind DONE (9-field)");
            CHECK(d.produced == 7 && d.prompt_n == 9, "produced/prompt (9-field)");
            CHECK(d.finish == "length", "finish (9-field)");
            CHECK(d.draft_accepted == 4 && d.draft_offered == 10, "draft counters untouched by verify_steps");
            CHECK(d.reused == 2, "reused stays field 8");
            CHECK(d.has_verify_steps && d.verify_steps == 6, "verify_steps is field 9");
        }
    }
}

static void test_dsv41_done_and_engine_info() {
    // strata-dsv41 solo DONE wire: 10 fields after DONE, field 9 = verify_steps, field 10 = 0.
    const std::string line = "DONE 5 100 12.3 45.6 length 4 7 2 3 0";
    EngineLine d;
    std::string err;
    const bool ok = parse_via_engine(line, d, err);
    CHECK(ok, ("parse ds4 10-field DONE: " + err).c_str());
    if (ok) {
        CHECK(d.kind == EngineLine::DONE, "ds4 10-field DONE kind");
        CHECK(d.produced == 5 && d.prompt_n == 100, "ds4 produced/prompt");
        CHECK(d.draft_accepted == 4 && d.draft_offered == 7, "ds4 draft counters");
        CHECK(d.reused == 2, "ds4 reused stays field 8");
        CHECK(d.has_verify_steps && d.verify_steps == 3, "ds4 verify_steps is field 9, field 10 ignored");
    }
    // INFO engine_kind=ds4 is what strata_context.cpp maps to engine_is_dsv41 / "strata-dsv41".
    {
        Engine e;
        ::setenv("SERVE_PROTO_TEST_INFO", "INFO engine_kind=ds4", 1);
        std::string serr;
        const bool started = e.start("/bin/sh", {"/bin/sh", "-c",
                                                 "printf '%s\nREADY 4096 stop\n' \"$SERVE_PROTO_TEST_INFO\""}, serr);
        const bool ready = started && e.wait_ready(serr, 10);
        ::unsetenv("SERVE_PROTO_TEST_INFO");
        CHECK(ready, ("ds4 engine INFO parsed: " + serr).c_str());
        if (ready) {
            const auto & info = e.info();
            const auto it = info.find("engine_kind");
            CHECK(it != info.end() && it->second == "ds4", "INFO engine_kind=ds4 lands in Engine::info()");
        }
        e.quit();
    }
}

static void test_batch_bdone_bt_badm() {
    {
        const Line l = strata::serve_proto::format_bdone(1, 7, "length", 12.5, 2, 5, 4);
        CHECK(l.str() == "BDONE 1 7 length 12.5 2 5 4", "BDONE 7-field wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse BDONE: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::BDONE, "kind BDONE");
            CHECK(d.bslot == 1, "BDONE slot");
            CHECK(d.produced == 7, "BDONE produced");
            CHECK(d.finish == "length", "BDONE finish");
            CHECK(d.decode_ms == 12.5, "BDONE decode_ms");
            CHECK(d.draft_accepted == 2 && d.draft_offered == 5, "BDONE draft counters");
            CHECK(d.verify_steps == 4 && d.has_verify_steps, "BDONE verify_steps field 7");
        }
    }
    {
        const Line l = strata::serve_proto::format_btoken(2, 99);
        CHECK(l.str() == "BT 2 99", "BT wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse BT: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::BTOKEN && d.bslot == 2 && d.token == 99, "BT slot/token");
        }
    }
    for (bool ok_flag : {true, false}) {
        const Line l = strata::serve_proto::format_badm(2, ok_flag);
        CHECK(l.str() == (ok_flag ? "BADM 2 1" : "BADM 2 0"), "BADM wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse BADM: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::BADM && d.bslot == 2, "BADM kind/slot");
            CHECK(d.badm_ok == (ok_flag ? 1 : 0), "BADM ok bit");
        }
    }
}

static void test_pp_token_resume_info_ready() {
    {
        const Line l = strata::serve_proto::format_pp(10, 20, 12.5, 800.0);
        CHECK(l.str() == "PP 10 20 12.5 800.0", "PP without reused wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse PP: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::PP && d.pp_done == 10 && d.pp_total == 20, "PP done/total");
            CHECK(!d.pp_has_reused, "PP without reused has no reused field");
        }
    }
    {
        const Line l = strata::serve_proto::format_pp(10, 20, 12.5, 800.0, 5);
        CHECK(l.str() == "PP 10 20 12.5 800.0 5", "PP with reused wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse PP reused: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::PP && d.pp_done == 10 && d.pp_total == 20, "PP reused done/total");
            CHECK(d.pp_has_reused && d.pp_reused == 5, "PP reused field");
        }
    }
    {
        const Line l = strata::serve_proto::format_token(42);
        CHECK(l.str() == "T 42", "T wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse T: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::TOKEN && d.token == 42, "T token");
        }
    }
    {
        const Line l = strata::serve_proto::format_resume(17);
        CHECK(l.str() == "RESUME 17", "RESUME wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse RESUME: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::RESUME && d.n == 17, "RESUME n");
        }
    }
    {
        const Line l = strata::serve_proto::format_info("batch_slots=2 engine=test");
        CHECK(l.str() == "INFO batch_slots=2 engine=test", "INFO wire bytes");
        EngineLine d;
        std::string err;
        const bool ok = parse_via_engine(l.str(), d, err);
        CHECK(ok, ("parse INFO: " + err).c_str());
        if (ok) {
            CHECK(d.kind == EngineLine::INFO && d.raw == "INFO batch_slots=2 engine=test", "INFO kind/raw");
        }
    }
    // READY through the real Engine::wait_ready parser (with and without stop).
    for (bool can_stop : {false, true}) {
        Engine e;
        const std::string line = strata::serve_proto::format_ready(4096, can_stop).str();
        CHECK(line == (can_stop ? "READY 4096 stop" : "READY 4096"), "READY wire bytes");
        ::setenv("SERVE_PROTO_TEST_READY", line.c_str(), 1);
        std::string serr;
        const bool ok = e.start("/bin/sh", {"/bin/sh", "-c", "printf '%s\\n' \"$SERVE_PROTO_TEST_READY\""}, serr) &&
                        e.wait_ready(serr, 10);
        ::unsetenv("SERVE_PROTO_TEST_READY");
        CHECK(ok, ("READY parsed: " + serr).c_str());
        if (ok) {
            CHECK(e.max_context() == 4096, "READY max_context");
            CHECK(e.can_stop() == can_stop, "READY stop capability");
        }
        e.quit();
    }
}

static void test_err_sanitization() {
    const char * raw = "bad\nBADM 0 1\rDONE 1 1 1 1 stop 0 0 0 0";
    const Line l = strata::serve_proto::format_err(raw);
    CHECK(l.view().find('\n') == std::string_view::npos, "ERR line contains no LF");
    CHECK(l.view().find('\r') == std::string_view::npos, "ERR line contains no CR");
    CHECK(l.str() == "ERR bad BADM 0 1 DONE 1 1 1 1 stop 0 0 0 0", "ERR CR/LF replaced by spaces");
    EngineLine d;
    std::string err;
    const bool ok = parse_via_engine(l.str(), d, err);
    CHECK(ok, ("parse ERR: " + err).c_str());
    if (ok) {
        CHECK(d.kind == EngineLine::ERR, "ERR kind");
        CHECK(d.message == "bad BADM 0 1 DONE 1 1 1 1 stop 0 0 0 0", "ERR message sanitized");
    }
    // BGEN error shape stays a single sanitized ERR line.
    const Line be = strata::serve_proto::format_bgen_err("no such free slot\nBADM 0 1");
    CHECK(be.view().find('\n') == std::string_view::npos, "BGEN ERR contains no LF");
    CHECK(be.str() == "ERR BGEN: no such free slot BADM 0 1", "BGEN ERR wire bytes");
}

static void test_bgen_error_guard() {
    BgenErrorGuard guard;
    guard.begin_request();
    const Line err_line = guard.fail_admission("no such free slot (--batch 2)");
    CHECK(guard.admission_failed(), "guard latched after admission error");
    CHECK(err_line.str() == "ERR BGEN: no such free slot (--batch 2)", "guard emits ERR BGEN");
    const Line done = strata::serve_proto::format_done(0, 0, 0.0, 0.0, "cancel", 0, 0, 0);
    const auto ed = guard.emit_done(done);
    CHECK(!ed.ok, "no trailing DONE after BGEN admission ERR");
    CHECK(ed.line.empty(), "suppressed DONE line is empty");
    const auto eb = guard.emit_badm(0, false);
    CHECK(!eb.ok, "no trailing BADM 0 after BGEN admission ERR");
    CHECK(eb.line.empty(), "suppressed BADM line is empty");

    // Next request clears the latch and normal terminal emissions work again.
    guard.begin_request();
    CHECK(!guard.admission_failed(), "guard cleared for next request");
    const auto eb2 = guard.emit_badm(0, true);
    CHECK(eb2.ok && eb2.line.str() == "BADM 0 1", "BADM allowed on a fresh request");
}

static void test_batch_parser() {
    int out = -7;
    CHECK(parse_batch_arg("1", 2, out) && out == 1, "--batch 1 accepted");
    out = -7;
    CHECK(parse_batch_arg("2", 2, out) && out == 2, "--batch 2 accepted");
    out = -7;
    CHECK(!parse_batch_arg("0", 2, out), "--batch 0 rejected");
    CHECK(!parse_batch_arg("-1", 2, out), "--batch -1 rejected");
    CHECK(!parse_batch_arg("3", 2, out), "--batch > max rejected");
    CHECK(!parse_batch_arg("2abc", 2, out), "--batch trailing garbage rejected");
    CHECK(!parse_batch_arg("", 2, out), "--batch empty rejected");
    CHECK(!parse_batch_arg(nullptr, 2, out), "--batch null rejected");
    CHECK(!parse_batch_arg(" 2", 2, out), "--batch leading whitespace rejected");
    CHECK(!parse_batch_arg("+1", 2, out), "--batch plus sign rejected");
    CHECK(!parse_batch_arg("999999999999999999999", 2, out), "--batch overflow rejected");
    CHECK(!parse_batch_arg("1", 0, out), "--batch max_slots<1 rejected");
    CHECK(out == -7, "rejected parse leaves output untouched");
}

int main() {
    // The scripted engine exits after its line; ignore SIGPIPE on quit() writes to the closed pipe.
    std::signal(SIGPIPE, SIG_IGN);
    test_solo_done_legacy_and_hy4();
    test_dsv41_done_and_engine_info();
    test_batch_bdone_bt_badm();
    test_pp_token_resume_info_ready();
    test_err_sanitization();
    test_bgen_error_guard();
    test_batch_parser();
    if (g_fails != 0) {
        std::fprintf(stderr, "test_unify_serve_proto: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("PASS test_unify_serve_proto\n");
    return 0;
}
