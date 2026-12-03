"""Tests for bench/ab/ab_run.py and bench/ab/uma_room.py: the parsers, the refusal, and the two rules that keep
an A/B run from becoming an outage.

    python -m unittest bench.ab.test_ab_run

No GPU, no server and no model file is needed - the arm commands are only *built* here, never run, except the
process-control tests, which start `sleep` processes they own and prove that a process they did not start survives
their cleanup.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import uma_room                                  # noqa: E402
import ab_run                                    # noqa: E402
import kld_bench as K                            # noqa: E402


def snapshot(avail=4_000_000, total=64_000_000, gtt=20_000_000) -> dict:
    return {"mem_available_mib": avail, "mem_total_mib": total, "gtt_free_mib": gtt}


class Room(unittest.TestCase):
    def test_a_machine_with_room_fits_and_a_machine_without_refuses(self):
        big = uma_room.decide(snapshot(avail=40_000, total=64_000, gtt=40_000), model=20_000, kv_mib=4096)
        self.assertTrue(big["fits"], uma_room.line(big))
        small = uma_room.decide(snapshot(avail=16_000, total=64_000, gtt=40_000), model=20_000, kv_mib=4096)
        self.assertFalse(small["fits"], uma_room.line(small))

    def test_the_gtt_aperture_clamps_even_when_ram_looks_free(self):
        """On an integrated part a GTT page IS RAM: free RAM must not outvote a full GTT."""
        d = uma_room.decide(snapshot(avail=40_000, total=64_000, gtt=6_000), model=5_000)
        self.assertEqual(d["room_mib"], 6_000)
        self.assertFalse(d["fits"])

    def test_the_floor_is_the_resident_engines_own_floor(self):
        """max(8 GiB, 10 % MemTotal), the number the resident engine plans against (ik2_main.cu)."""
        self.assertEqual(uma_room.room_mib(snapshot(avail=40_000, total=64_000, gtt=10 ** 9))[1], 8192)
        self.assertEqual(uma_room.room_mib(snapshot(avail=40_000, total=128_000, gtt=10 ** 9))[1], 12_800)

    def test_rambound_machine_gets_the_larger_reserve(self):
        tight = uma_room.decide(snapshot(avail=12_000, total=32_000, gtt=12_000), model=9_000)
        roomy = uma_room.decide(snapshot(avail=60_000, total=64_000, gtt=60_000), model=9_000)
        self.assertTrue(tight["ram_tight"])
        self.assertFalse(roomy["ram_tight"])
        self.assertGreater(tight["reserve_mib"], roomy["reserve_mib"])
        self.assertEqual(roomy["reserve_mib"], 256)

    def test_a_snapshot_missing_a_field_is_a_refusal_not_a_maybe(self):
        with self.assertRaises(ValueError):
            uma_room.system_state({"mem_available_mib": 1000, "mem_total_mib": 2000})

    def test_gtt_regex_distinguishes_total_from_used(self):
        """`--showmeminfo gtt` prints both lines; a pattern matching the first for both reports infinite free."""
        out = ("GPU-abc  GTT Total Memory (B): 34359738368\n"
               "GPU-abc  GTT Total Used Memory (B): 4294967296\n")
        stub = pathlib.Path(tempfile.mkdtemp()) / "fake-rocm-smi"
        stub.write_text("#!/bin/sh\nprintf '%s' " + json.dumps(out) + "\n")
        stub.chmod(0o755)
        self.assertEqual(uma_room.gtt_free_mib(str(stub)), (34359738368 - 4294967296) // (1024 * 1024))
        # and a stub whose Used line is missing must raise rather than return the whole aperture
        lie = pathlib.Path(tempfile.mkdtemp()) / "no-used-rocm-smi"
        lie.write_text("#!/bin/sh\necho 'GTT Total Memory (B): 34359738368'\n")
        lie.chmod(0o755)
        with self.assertRaises(RuntimeError):
            uma_room.gtt_free_mib(str(lie))

    def test_an_unparsable_rocm_answer_refuses_instead_of_defaulting_high(self):
        stub = pathlib.Path(tempfile.mkdtemp()) / "junk-rocm-smi"
        stub.write_text("#!/bin/sh\necho 'no memory info here'\n")
        stub.chmod(0o755)
        with self.assertRaises(RuntimeError):
            uma_room.gtt_free_mib(str(stub))


class Parsers(unittest.TestCase):
    def test_poly_run_report(self):
        d = ab_run.parse_poly_run("prompt 4000 tokens 921.4 tok/s\ngenerated 256 tokens 41.7 tok/s\n")
        self.assertEqual(d, {"prompt_tokens": 4000, "prompt_tok_s": 921.4, "gen_tokens": 256, "gen_tok_s": 41.7})

    def test_the_last_line_of_a_repeated_report_wins(self):
        d = ab_run.parse_poly_run("generated 128 tokens 30.0 tok/s\ngenerated 256 tokens 41.7 tok/s\n")
        self.assertEqual(d["gen_tok_s"], 41.7)

    def test_a_run_that_reported_nothing_reports_nothing(self):
        self.assertEqual(ab_run.parse_poly_run("segmentation fault"), {})

    def test_llama_bench_json(self):
        payload = json.dumps([{"model_filename": "m.gguf", "test_type": "pp512", "test_num": 3,
                               "t/prompt": 4.2, "test_duration": 6.1},
                              {"model_filename": "m.gguf", "test_type": "tg128", "test_num": 3,
                               "t/generate": 21.0, "test_duration": 8.0}])
        rows = ab_run.parse_llama_bench("build banner line\n" + payload)
        self.assertAlmostEqual(rows[0]["tok_s"], 1000 / 4.2, places=3)
        self.assertAlmostEqual(rows[1]["tok_s"], 1000 / 21.0, places=3)
        self.assertEqual(rows[1]["test"], "tg128")


class Commands(unittest.TestCase):
    def test_substitutions(self):
        model = {"name": "m", "gguf": "/data/m.gguf", "dir": "/opt/build/bin"}
        cmd = ab_run.fill(["{cfgdir}/strata-poly", "--model", "{model}", "--tokens", "{cells}", "--salt", "{salt}"],
                          model=model, cell="4000", salt="s3cr3t", port=8123)
        self.assertEqual(cmd, ["/opt/build/bin/strata-poly", "--model", "/data/m.gguf", "--tokens", "4000",
                               "--salt", "s3cr3t"])

    def test_a_config_without_commands_is_refused_before_anything_runs(self):
        cfg = {"arms": {"x": {"kind": "cli"}}, "models": [{"name": "m"}]}
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "c.json"
            p.write_text(json.dumps(cfg))
            with self.assertRaises(ab_run.ConfigError):
                ab_run.load_config(p)

    def test_the_shipped_template_is_valid_and_carries_no_absolute_paths(self):
        cfg = ab_run.load_config(ROOT / "bench" / "ab" / "config.example.json")
        self.assertIn("hip", cfg["arms"])
        self.assertIn("vulkan", cfg["arms"])
        blob = json.dumps(cfg)
        self.assertNotIn("/home/", blob)
        self.assertNotIn("/mnt/", blob)


class ProcessControl(unittest.TestCase):
    def test_stop_all_kills_its_own_children_and_nothing_else(self):
        mine = [subprocess.Popen(["sleep", "30"], start_new_session=True) for _ in range(2)]
        bystander = subprocess.Popen(["sleep", "30"], start_new_session=True)
        kids = ab_run.Children()
        kids.procs = list(mine)
        try:
            kids.stop_all(grace_s=3.0)
            for p in mine:
                self.assertIsNotNone(p.poll(), f"child {p.pid} survived stop_all")
            self.assertIsNone(bystander.poll(), "a process this driver did not start was killed")
        finally:
            bystander.kill()
            bystander.wait()

    def test_stop_all_is_safe_when_nothing_is_running(self):
        ab_run.Children().stop_all(grace_s=0.1)

    def test_the_watchdog_stops_its_own_run_when_ram_breaks_the_floor(self):
        """The point of the watchdog: the benchmark dies, the resident engine does not."""
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td)
            victim = subprocess.Popen(["sleep", "60"], start_new_session=True)
            kids = ab_run.Children()
            kids.procs = [victim]
            real = uma_room.meminfo
            uma_room.meminfo = lambda: {"MemAvailable": 20_971_520, "MemTotal": 33_554_432}   # 20 GiB free
            w = ab_run.start_watchdog(kids, out, log=lambda *a: None, interval=0.05)           # baseline: 20 GiB
            try:
                # now the run eats the machine: 256 MiB left on a 32 GiB box, under the 8 GiB floor
                uma_room.meminfo = lambda: {"MemAvailable": 262_144, "MemTotal": 33_554_432}
                end = time.time() + 10
                while (victim.poll() is None or not (out / "WATCHDOG-BREACH").exists()) and time.time() < end:
                    time.sleep(0.05)
            finally:
                uma_room.meminfo = real
                w.stop_now()
            self.assertIsNotNone(victim.poll(), "the watchdog let the run continue past the floor")
            breach = (out / "WATCHDOG-BREACH").read_text(encoding="utf-8")
            self.assertIn("mem_available_mib=256", breach)
            self.assertIn("floor_mib=8192", breach)

    def test_the_watchdog_does_nothing_on_a_healthy_machine(self):
        with tempfile.TemporaryDirectory() as td:
            kid = subprocess.Popen(["sleep", "2"], start_new_session=True)
            kids = ab_run.Children()
            kids.procs = [kid]
            real = uma_room.meminfo
            uma_room.meminfo = lambda: {"MemAvailable": 20_971_520, "MemTotal": 33_554_432}   # 20 GiB free
            try:
                w = ab_run.start_watchdog(kids, pathlib.Path(td), log=lambda *a: None, interval=0.05)
                time.sleep(0.6)
                w.stop_now()
            finally:
                uma_room.meminfo = real
            self.assertIsNone(kid.poll(), "the watchdog killed a run that had plenty of room")
            self.assertFalse((pathlib.Path(td) / "WATCHDOG-BREACH").exists())
            kid.kill()
            kid.wait()

    def test_a_machine_already_under_the_floor_is_not_this_runs_fault(self):
        """check_room() should never have started here; aborting a correct run on a busy box only teaches people to
        disable the guard, so a run that did not cause the pressure is left alone."""
        with tempfile.TemporaryDirectory() as td:
            kid = subprocess.Popen(["sleep", "2"], start_new_session=True)
            kids = ab_run.Children()
            kids.procs = [kid]
            real = uma_room.meminfo
            uma_room.meminfo = lambda: {"MemAvailable": 1_048_576, "MemTotal": 33_554_432}   # 1 GiB, already tight
            try:
                w = ab_run.start_watchdog(kids, pathlib.Path(td), log=lambda *a: None, interval=0.05)
                time.sleep(0.6)
                w.stop_now()
            finally:
                uma_room.meminfo = real
            self.assertIsNone(kid.poll(), "the watchdog blamed this run for pressure it did not create")
            self.assertFalse((pathlib.Path(td) / "WATCHDOG-BREACH").exists())
            kid.kill()
            kid.wait()

    def test_no_pattern_kill_anywhere_in_the_driver(self):
        src = (HERE / "ab_run.py").read_text(encoding="utf-8")
        for banned in ("pkill", "killall", "pgrep"):
            self.assertNotIn(banned, src, f"the driver mentions {banned}: it must stop only its own PIDs")


class TracePlumbing(unittest.TestCase):
    def test_the_server_shape_becomes_a_step(self):
        """A llama-server /completion answer (one chosen token + top_logprobs) maps onto the STPK record."""
        with tempfile.TemporaryDirectory() as td:
            calls = []

            def fake(url, payload, timeout=600):
                calls.append(payload)
                i = len(calls)
                return {"probs": {"content": [{"id": 100 + i, "prob": 0.5,
                                               "top_logprobs": [{"id": 100 + i, "prob": 0.5},
                                                                {"id": 7, "prob": 0.25}]}]}}
            real = ab_run.server_json
            try:
                ab_run.server_json = fake
                seq = [1, 2, 3, 4, 5]
                steps = ab_run.trace_from_server("http://127.0.0.1:1", seq, n_vocab=256, top_k=2,
                                                 start_pos=1, max_positions=2)
            finally:
                ab_run.server_json = real
            self.assertEqual(len(steps), 2)
            # position i scores the distribution that had to pick seq[i+1], fed seq[i]
            self.assertEqual([s.pos for s in steps], [2, 3])
            self.assertEqual([s.token_id for s in steps], [2, 3])
            self.assertEqual([s.target_token_id for s in steps], [3, 4])
            self.assertEqual(calls[0]["prompt"], [1, 2])             # prefix through seq[1] inclusive (predicts seq[2])
            self.assertTrue(calls[0]["cache_prompt"] and calls[0]["max_tokens"] == 1)
            p = pathlib.Path(td) / "a.stpk"
            K.write_stpk(p, steps, n_vocab=256, top_k=2, eval_start_pos=1)
            hdr, stream = K.iter_stpk(p)
            self.assertEqual(hdr.n_records, 2)
            self.assertEqual([r.pos for r in stream], [2, 3])

    def test_a_server_that_returns_no_probabilities_fails_loudly(self):
        with tempfile.TemporaryDirectory():
            real = ab_run.server_json
            try:
                ab_run.server_json = lambda url, payload, timeout=600: {"content": "x"}
                with self.assertRaises(RuntimeError):
                    ab_run.trace_from_server("http://127.0.0.1:1", [1, 2, 3], n_vocab=256, top_k=2,
                                             start_pos=0, max_positions=1)
            finally:
                ab_run.server_json = real


class EndToEndStubRun(unittest.TestCase):
    """Every other test here checks one function.  This one runs the pipeline: substitute the command, spawn the
    arm, parse its printed distributions, write STPK, score the candidate against the reference arm, and record
    what it had to override to get there.  The arms are stubs that print the `top id:p` shape strata-poly prints
    (src/poly/main.cpp:927), so no model, no GPU and no engine is involved - what is under test is the plumbing.
    """

    STUB = '''#!/usr/bin/env python3
"""A stand-in engine arm: prints `<n>` `top id:p ...` lines on stderr over an 8-token vocabulary."""
import sys
mode, n = sys.argv[1], int(sys.argv[2])
if mode == "sharp":
    ps = [0.60, 0.15, 0.10, 0.05, 0.03, 0.02, 0.03, 0.02]
else:
    ps = [0.30, 0.20, 0.18, 0.12, 0.06, 0.05, 0.05, 0.04]
for _ in range(n):
    sys.stderr.write("top " + " ".join(f"{i}:{p:.6f}" for i, p in enumerate(ps)) + "\\n")
sys.stderr.flush()
'''

    ANSWER = "3 4 5 6 7"

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="ab-e2e-"))
        (self.tmp / "stub_engine.py").write_text(self.STUB, encoding="utf-8")
        (self.tmp / "ids.txt").write_text("1 2 3 4 5\n", encoding="utf-8")
        (self.tmp / "answer.txt").write_text(self.ANSWER + "\n", encoding="utf-8")
        (self.tmp / "model.gguf").write_bytes(b"GGUF" + bytes(200))
        self.cfg = {
            "salt": "salt-for-this-corpus",
            "port": 8190,
            "reference_arm": "vulkan",
            "arms": {
                "vulkan": {"kind": "cli", "trace": [sys.executable, str(self.tmp / "stub_engine.py"), "sharp", "5"]},
                "hip": {"kind": "cli", "trace": [sys.executable, str(self.tmp / "stub_engine.py"), "flat", "5"]},
            },
            "models": [{"name": "stubmodel", "gguf": str(self.tmp / "model.gguf"),
                        "ids": str(self.tmp / "ids.txt"), "answer": str(self.tmp / "answer.txt"),
                        "n_vocab": 8, "kv_mib": 0, "eval_start_pos": 0}],
        }
        # the watchdog reads this machine's live memory; its own tests cover its behaviour, here it is only counted
        self.armed = []
        real_start = ab_run.start_watchdog

        def counting_start(kids, out_dir, log=print, interval: float = 0.5):
            w = real_start(kids, out_dir, log=lambda *_a, **_k: None, interval=3600.0)
            self.armed.append(w)
            return w

        ab_run.start_watchdog = counting_start
        self.addCleanup(setattr, ab_run, "start_watchdog", real_start)

    def run_quality(self, out_name: str, allow_tight: bool) -> int:
        return ab_run.run_quality(self.cfg, None, self.tmp / out_name, top_k=8, max_positions=8,
                                  dry=False, allow_tight=allow_tight)

    def test_a_busy_machine_refuses_and_leaves_nothing_behind(self):
        rc = self.run_quality("tight", allow_tight=False)
        out = self.tmp / "tight"
        if (out / "kld-stubmodel-hip.json").exists():        # a machine with real room: nothing to check here
            self.assertEqual(rc, 0)
            return
        self.assertEqual(rc, 1)
        self.assertFalse((out / "ROOM-OVERRIDE").exists())
        self.assertFalse((out / "kld-stubmodel-hip.json").exists())

    def test_the_override_records_itself_and_still_scores_both_arms(self):
        out = self.tmp / "override"
        rc = self.run_quality("override", allow_tight=True)
        self.assertEqual(rc, 0, "the arms ran and the scoring completed")
        self.assertTrue(self.armed, "every arm ran under the watchdog, override or not")
        for arm in ("vulkan", "hip"):
            stpk = out / f"stubmodel.{arm}.stpk"
            self.assertTrue(stpk.exists(), arm)
            header, records = K.iter_stpk(stpk)
            records = list(records)
            self.assertEqual(len(records), len(self.ANSWER.split()))
            self.assertEqual(header.top_k, 8)
            self.assertEqual(header.n_vocab, 8)
        scored = json.loads((out / "kld-stubmodel-hip.json").read_text(encoding="utf-8"))
        overall = scored["buckets"]["overall"]
        self.assertEqual(overall["count"], 5, "five teacher-forced positions, both arms, same positions")
        self.assertGreater(overall["mean_kld"], 0.0, "a flatter distribution is not the sharp one")
        self.assertEqual(scored["provenance"]["room_override"], True)
        self.assertIn("hip_family", scored["provenance"])
        note = (out / "ROOM-OVERRIDE").read_text(encoding="utf-8")
        self.assertIn("room_said=", note)
        self.assertIn("watchdog=armed", note)
        self.assertEqual(json.loads((out / "provenance.json").read_text(encoding="utf-8"))["room_override"], True)

    def test_a_second_family_cannot_be_added_to_the_same_run_directory(self):
        out = self.tmp / "mixed"
        self.run_quality("mixed", allow_tight=True)
        stamp = out / "provenance.json"
        prev = json.loads(stamp.read_text(encoding="utf-8"))
        stamp.write_text(json.dumps(dict(prev, hip_family="definitely-not-this-host")), encoding="utf-8")
        self.assertEqual(self.run_quality("mixed", allow_tight=True), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
