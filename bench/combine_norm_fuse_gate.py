#!/usr/bin/env python3
"""Node2 gate harness for card 754b96: opt-in exact moe_combine + gr_write_norm_rs fusion.

Two modes (both run ONLY on node2 inside node2-run.py + gpu_gate.py; --dry-run is host-only):

  parity  base binary vs fused binary on the frozen 6000-word long prompt:
          - output content sha256 bit-identical
          - STRATA_PREFILL_DUMP_R FP32 residual dump bit-identical (memcmp)
          - combine phase timing parsed (descriptive)
  abba    4-round counterbalanced ABBA on frozen v060 prompts (3 chat + long), temp 0, max_new 256:
          - paired long-prompt prefill tok/s delta
          - combine phase median delta
          - output sha256 identical on every prompt/round
          - short prompt / decode not regressed beyond noise

The harness never stops/restarts :8086 or edits live config/binaries.  It refuses if :8086/running is loaded or the
isolated port 18092 is busy, fails closed on any unexpected :8086/running payload (accepts only a list or a dict
with a `running` list, mirroring `scripts/verify_exl3_env.py`), guards memory pressure (avg10 > 5 or MemAvailable
< 12 GiB aborts its own process group), and writes a JSON receipt under --outdir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROCM = "/home/ctmar/rocm/install"
D4 = "/home/ctmar/models/Qwen4-35B-GGUF/UD-Q4_K_XL"
D3 = "/home/ctmar/models/Qwen4-35B-GGUF/UD-IQ3_XXS"
PORT = 18092
BASE = f"http://127.0.0.1:{PORT}"
FRONTEND = "/home/ctmar/engines/unbiased-halo/bin/unbiased-strata"
ENV_BASE = {
    "HOME": "/home/ctmar", "USER": "ctmar",
    "PATH": f"{ROCM}/bin:{ROCM}/lib/llvm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "LD_LIBRARY_PATH": f"{ROCM}/lib:{ROCM}/lib/rocm_sysdeps/lib:{ROCM}/lib/llvm/lib",
    "SDK": ROCM, "ROCM_PATH": ROCM, "HIP_PATH": ROCM, "HIP_PLATFORM": "amd",
    "STRATA_HIPBLASLT_TUNING": "/home/ctmar/engines/unbiased-halo/tuning/gfx1151-hipblaslt-100401.txt",
    "STRATA_PF_GEMM": "1", "STRATA_PF_FUSED": "1", "STRATA_HIP_WMMA": "1",
    "STRATA_SELECT_WMMA": "1", "STRATA_HC_Q8": "1", "STRATA_SUFFIX_HYST": "8",
    "STRATA_RESIDENT_HEADROOM_GIB": "0.5", "STRATA_PREFILL_TIMING": "1",
}


def strata_cmd(engine: str) -> list[str]:
    return [FRONTEND, "--engine", engine,
            "-m", f"{D4}/Qwen4-35B-A3B-UD-Q4_K_XL-trunk40.gguf",
            "--mmproj", "/home/ctmar/models/Qwen4-35B-GGUF/mmproj-F16.gguf",
            "--host", "127.0.0.1", "--port", str(PORT), "--alias", "Qwen4-35B", "--ctx-size", "32768",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
            "--reasoning-format", "deepseek", "--reasoning-preserve", "--jinja", "--threads", "16", "--",
            "--pack", f"{D4}/pack-trunk40", "--native", f"{D4}/Qwen4-35B-A3B-UD-Q4_K_XL-trunk40.gguf",
            "--native-dense-gguf", f"{D4}/Qwen4-35B-A3B-UD-Q4_K_XL-trunk40.gguf",
            "--ple-gguf", f"{D4}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            "--native-head-gguf", f"{D4}/Qwen4-35B-A3B-UD-Q4_K_XL-trunk40.gguf",
            "--expert-profile", f"{D3}/expert-profile-40x256.bin",
            "--expert-cache", "24576", "--expert-cache-per-layer", "--resident-experts",
            "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5", "--suffix-draft", "3",
            "--mtp", f"{D4}/q4-mtp-rt", "--max-context", "32768", "--kv", "int8", "--vision",
            "--batch", "2", "--batch-mtp"]


def long_prompt(words: int = 6000, seed: int = 7) -> str:
    rng = random.Random(seed)
    vocab = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
             "ledger quartz meadow anchor violet thunder").split()
    body = " ".join(rng.choice(vocab) for _ in range(words))
    return f"Here is a list of words:\n{body}\n\nSummarize what kinds of words appear in the list, in five sentences."


PROMPTS = [
    ("chat0", "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests."),
    ("chat1", "Explain in two paragraphs how a refrigerator moves heat from inside to outside."),
    ("chat2", "List ten practical tips for learning a new language as an adult, one sentence each."),
    ("long", long_prompt()),
]


def read_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return float("nan")


def read_pressure_avg10() -> float:
    try:
        with open("/proc/pressure/memory", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("some "):
                    for tok in line.split():
                        if tok.startswith("avg10="):
                            return float(tok.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return float("nan")


class MemoryGuard:
    def __init__(self, min_avail_gib: float = 12.0, max_pressure_avg10: float = 5.0, interval_s: float = 2.0):
        self.min_avail_gib = min_avail_gib
        self.max_pressure_avg10 = max_pressure_avg10
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self.aborted = False
        self.reason = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mem-guard", daemon=True)
        self._lock = threading.Lock()
        self.on_abort = None

    def start(self):
        self._record()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def _record(self):
        s = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "mem_available_gib": round(read_mem_available_gib(), 3),
             "pressure_avg10": round(read_pressure_avg10(), 3)}
        with self._lock:
            self.samples.append(s)
            if len(self.samples) > 20000:
                self.samples = self.samples[-20000:]

    def _run(self):
        while not self._stop.wait(self.interval_s):
            self._record()
            s = self.samples[-1]
            breach = None
            if s["pressure_avg10"] == s["pressure_avg10"] and s["pressure_avg10"] > self.max_pressure_avg10:
                breach = f"pressure_avg10={s['pressure_avg10']:.2f} > {self.max_pressure_avg10:.2f}"
            elif s["mem_available_gib"] == s["mem_available_gib"] and s["mem_available_gib"] < self.min_avail_gib:
                breach = f"MemAvailable={s['mem_available_gib']:.2f} GiB < {self.min_avail_gib:.2f} GiB"
            if breach and not self.aborted:
                with self._lock:
                    if self.aborted:
                        return
                    self.aborted = True
                    self.reason = breach
                if self.on_abort:
                    try:
                        self.on_abort(breach)
                    except Exception:
                        pass

    def summary(self) -> dict:
        with self._lock:
            samples = list(self.samples)
        mems = [s["mem_available_gib"] for s in samples if s["mem_available_gib"] == s["mem_available_gib"]]
        press = [s["pressure_avg10"] for s in samples if s["pressure_avg10"] == s["pressure_avg10"]]
        return {"aborted": self.aborted, "abort_reason": self.reason, "samples": len(samples),
                "min_mem_available_gib": min(mems) if mems else None,
                "max_pressure_avg10": max(press) if press else None,
                "last": samples[-1] if samples else None}


def terminate_group(proc, grace_s: float = 10.0):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    t0 = time.time()
    while time.time() - t0 < grace_s:
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


def http_json(path: str, body=None, timeout: int = 1800):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(proc, timeout: float = 900.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("server not ready")


def port_free(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) != 0


def preflight() -> dict:
    # Mirror scripts/verify_exl3_env.py: accept a list or a dict with a `running` list; fail closed on ANY other
    # payload (non-dict, missing/non-list `running`, invalid JSON).  Connection refused/unreachable is expected in an
    # exclusive window and is recorded, not treated as a loaded service.
    running = None
    note = "ok"
    try:
        with urllib.request.urlopen("http://10.42.0.2:8086/running", timeout=5) as r:
            raw = r.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        note = f"not_listening_or_unreachable ({type(e).__name__})"
    else:
        try:
            data = json.loads(raw)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"unexpected :8086/running payload (invalid JSON): {raw!r}") from e
        if isinstance(data, list):
            running = data
        elif isinstance(data, dict) and isinstance(data.get("running"), list):
            running = data["running"]
        else:
            raise RuntimeError(f"unexpected :8086/running payload: {data!r}")
        if running:
            raise RuntimeError(f":8086 still loaded: {running!r}")
    if not port_free(PORT):
        raise RuntimeError(f"port {PORT} busy")
    return {"running": running if running is not None else note, "port_free": True}


def chat(prompt: str, max_tokens: int = 256) -> dict:
    body = {"model": "Qwen4-35B", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    t0 = time.monotonic()
    r = http_json("/v1/chat/completions", body)
    dt = time.monotonic() - t0
    tm = r.get("timings") or {}
    content = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {"decode_tps": tm.get("predicted_per_second"), "prompt_tps": tm.get("prompt_per_second"),
            "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"), "wall_s": round(dt, 2),
            "finish": (r.get("choices") or [{}])[0].get("finish_reason"),
            "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "content_len": len(content)}


RE_TIMING = re.compile(
    r"strata prefill timing:\s*(\d+) tokens,\s*GPU timeline\s*([0-9.]+) ms,\s*wall\s*([0-9.]+) ms,"
    r"\s*host staging\s*([0-9.]+) ms:(.*)$")
RE_PHASE = re.compile(r"([A-Za-z0-9_+ /-]+?)\s+([0-9.]+)\s*\(([0-9.]+)%\)")


def parse_timing(log_text: str) -> list[dict]:
    out = []
    for line in log_text.splitlines():
        m = RE_TIMING.search(line)
        if not m:
            continue
        phases = {}
        for pm in RE_PHASE.finditer(m.group(5)):
            phases[pm.group(1).strip()] = float(pm.group(2))
        out.append({"tokens": int(m.group(1)), "gpu_timeline_ms": float(m.group(2)),
                    "wall_ms": float(m.group(3)), "host_staging_ms": float(m.group(4)),
                    "phases": phases})
    return out


def run_engine(engine: str, outdir: Path, tag: str, prompts: list[tuple[str, str]], max_new: int,
               extra_env: dict | None = None, guard: MemoryGuard | None = None):
    log = outdir / f"{tag}.log"
    env = dict(os.environ, **ENV_BASE)
    if extra_env:
        env.update(extra_env)
    rec = {"engine": engine, "tag": tag, "rows": [], "env_overrides": extra_env or {}}
    holder = [None]
    if guard is not None:
        guard.on_abort = lambda reason: terminate_group(holder[0], grace_s=10.0)
    t0 = time.time()
    try:
        with open(log, "wb") as lf:
            p = subprocess.Popen(strata_cmd(engine), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
            holder[0] = p
            rec["ready_s"] = wait_ready(p)
            for name, prompt in prompts:
                if guard is not None and guard.aborted:
                    raise RuntimeError(f"guard abort before {name}: {guard.reason}")
                row = chat(prompt, max_new)
                row["name"] = name
                rec["rows"].append(row)
                print(f"[{tag} {name:5s}] prompt={row['prompt_tps']} decode={row['decode_tps']} "
                      f"prompt_n={row['prompt_n']} sha={row['content_sha256'][:12]}", flush=True)
            time.sleep(1.0)
            terminate_group(p, grace_s=10.0)
    except Exception as e:
        rec["error"] = repr(e)
        terminate_group(holder[0], grace_s=10.0)
    finally:
        text = log.read_text(errors="replace") if log.exists() else ""
        rec["log"] = str(log)
        rec["timings"] = parse_timing(text)
        rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def paired_ratio(a_vals: list[float], b_vals: list[float]) -> dict:
    ratios = [(a / b - 1.0) * 100.0 for a, b in zip(a_vals, b_vals) if a is not None and b not in (None, 0)]
    if not ratios:
        return {"n_pairs": 0}
    return {"n_pairs": len(ratios), "mean_pct": statistics.mean(ratios),
            "median_pct": statistics.median(ratios), "pairs_pct": ratios}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("parity", "abba"), required=True)
    ap.add_argument("--base-engine", required=True)
    ap.add_argument("--fused-engine", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        plan = {"mode": a.mode, "base_engine": a.base_engine, "fused_engine": a.fused_engine,
                "outdir": str(out), "rounds": a.rounds, "max_new": a.max_new,
                "prompts": [p[0] for p in PROMPTS], "port": PORT,
                "env_base": ENV_BASE,
                "commands": {"base": strata_cmd(a.base_engine), "fused": strata_cmd(a.fused_engine)}}
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan, indent=2))
        return 0
    receipt = {"mode": a.mode, "base_engine": a.base_engine, "fused_engine": a.fused_engine,
               "status": "refused", "runs": []}
    try:
        receipt["preflight"] = preflight()
    except Exception as e:
        receipt["refusal"] = str(e)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print("REFUSED:", e, file=sys.stderr)
        return 2
    guard = MemoryGuard(min_avail_gib=12.0, max_pressure_avg10=5.0, interval_s=2.0)
    guard.start()
    t_start = time.time()
    try:
        if a.mode == "parity":
            dump_base = out / "R-base.bin"
            dump_fused = out / "R-fused.bin"
            for p in (dump_base, dump_fused):
                if p.exists():
                    p.unlink()
            rb = run_engine(a.base_engine, out, "parity-base", [("long", PROMPTS[3][1])], a.max_new,
                            {"STRATA_PREFILL_DUMP_R": str(dump_base)}, guard)
            receipt["runs"].append(rb)
            rf = run_engine(a.fused_engine, out, "parity-fused", [("long", PROMPTS[3][1])], a.max_new,
                            {"STRATA_PREFILL_DUMP_R": str(dump_fused)}, guard)
            receipt["runs"].append(rf)
            sha_match = (rb["rows"][0]["content_sha256"] == rf["rows"][0]["content_sha256"]) if rb["rows"] and rf["rows"] else False
            r_match = False
            r_sizes = {}
            if dump_base.exists() and dump_fused.exists():
                bb, bf = dump_base.read_bytes(), dump_fused.read_bytes()
                r_sizes = {"base": len(bb), "fused": len(bf)}
                r_match = (len(bb) == len(bf) and bb == bf)
            receipt["parity"] = {"output_sha_match": sha_match, "r_dump_bitwise_match": r_match,
                                 "r_dump_bytes": r_sizes}
            receipt["status"] = "pass" if (sha_match and r_match and not guard.aborted and
                                           not rb.get("error") and not rf.get("error")) else "fail"
        else:
            for rnd in range(a.rounds):
                order = [("base", a.base_engine), ("fused", a.fused_engine)] if rnd % 2 == 0 else \
                        [("fused", a.fused_engine), ("base", a.base_engine)]
                print(f"=== round {rnd} order={[x[0] for x in order]} ===", flush=True)
                for arm, eng in order:
                    if guard.aborted:
                        raise RuntimeError(f"guard abort before r{rnd}/{arm}: {guard.reason}")
                    rec = run_engine(eng, out, f"r{rnd}-{arm}", PROMPTS, a.max_new, None, guard)
                    rec["round"] = rnd
                    rec["arm"] = arm
                    receipt["runs"].append(rec)
                    if rec.get("error"):
                        raise RuntimeError(f"r{rnd}/{arm}: {rec['error']}")
            summary = {"output_sha_match": {}, "paired_long_prompt_pct": None,
                       "paired_decode_pct": {}, "paired_short_prompt_pct": {},
                       "combine_ms": {}, "gpu_ms": {}}
            def paired_rows(pname: str, metric: str):
                b_vals, f_vals = [], []
                for rnd in range(a.rounds):
                    br = next((r for r in receipt["runs"] if r.get("round") == rnd and r.get("arm") == "base"), None)
                    fr = next((r for r in receipt["runs"] if r.get("round") == rnd and r.get("arm") == "fused"), None)
                    if not br or not fr:
                        continue
                    b = next((r for r in br.get("rows", []) if r["name"] == pname), None)
                    f = next((r for r in fr.get("rows", []) if r["name"] == pname), None)
                    if b and f and b.get(metric) and f.get(metric):
                        b_vals.append(b[metric])
                        f_vals.append(f[metric])
                return paired_ratio(f_vals, b_vals)
            for pname, _ in PROMPTS:
                eq = []
                for rnd in range(a.rounds):
                    br = next((r for r in receipt["runs"] if r.get("round") == rnd and r.get("arm") == "base"), None)
                    fr = next((r for r in receipt["runs"] if r.get("round") == rnd and r.get("arm") == "fused"), None)
                    if not br or not fr:
                        continue
                    b = next((r for r in br.get("rows", []) if r["name"] == pname), None)
                    f = next((r for r in fr.get("rows", []) if r["name"] == pname), None)
                    if b and f:
                        eq.append(b["content_sha256"] == f["content_sha256"])
                summary["output_sha_match"][pname] = eq
                summary["paired_decode_pct"][pname] = paired_rows(pname, "decode_tps")
                if pname != "long":
                    summary["paired_short_prompt_pct"][pname] = paired_rows(pname, "prompt_tps")
            summary["paired_long_prompt_pct"] = paired_rows("long", "prompt_tps")
            # combine phase medians on long prompt (tokens >= 4000)
            long_timing_counts = {}
            for arm in ("base", "fused"):
                comb, gpu = [], []
                for run in receipt["runs"]:
                    if run.get("arm") != arm:
                        continue
                    for t in run.get("timings", []):
                        if t.get("tokens", 0) >= 4000:
                            comb.append(t["phases"].get("combine"))
                            gpu.append(t["gpu_timeline_ms"])
                long_timing_counts[arm] = len([x for x in comb if x is not None])
                summary["combine_ms"][arm] = statistics.median([x for x in comb if x is not None]) if any(x is not None for x in comb) else None
                summary["gpu_ms"][arm] = statistics.median([x for x in gpu if x is not None]) if any(x is not None for x in gpu) else None
            summary["long_timing_counts"] = long_timing_counts
            receipt["summary"] = summary
            # G3 gates (fail-closed: missing timing or missing pairs fails; no silent ok).
            gates = {}
            gates["output_sha_all_match"] = all(
                len(v) == a.rounds and all(v) for v in summary["output_sha_match"].values())
            lp = summary["paired_long_prompt_pct"]
            gates["long_prompt_prefill_ge_1pct"] = (
                lp.get("n_pairs") == a.rounds and lp.get("median_pct") is not None and
                lp.get("mean_pct") is not None and lp["median_pct"] >= 1.0 and lp["mean_pct"] >= 1.0)
            cb, cf = summary["combine_ms"].get("base"), summary["combine_ms"].get("fused")
            gates["combine_phase_ge_10pct_lower"] = (
                cb is not None and cf is not None and cb > 0 and cf <= cb * 0.90)
            gates["long_timing_present"] = (
                long_timing_counts.get("base", 0) >= a.rounds and
                long_timing_counts.get("fused", 0) >= a.rounds and
                summary["gpu_ms"].get("base") is not None and summary["gpu_ms"].get("fused") is not None)
            gates["decode_not_regressed"] = all(
                d.get("n_pairs") == a.rounds and d.get("median_pct") is not None and d["median_pct"] >= -3.0
                for d in summary["paired_decode_pct"].values())
            gates["short_prompts_not_regressed"] = all(
                d.get("n_pairs") == a.rounds and d.get("median_pct") is not None and d["median_pct"] >= -2.0
                for d in summary["paired_short_prompt_pct"].values())
            gates["no_guard_abort"] = not guard.aborted
            gates["no_errors"] = not receipt.get("error") and all(not r.get("error") for r in receipt["runs"])
            receipt["gates"] = gates
            receipt["status"] = "ok" if all(gates.values()) else "fail"
    except Exception as e:
        receipt["error"] = repr(e)
        receipt["status"] = "failed"
    finally:
        guard.stop()
        receipt["guard"] = guard.summary()
        receipt["wall_s"] = round(time.time() - t_start, 1)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt.get(k) for k in ("status", "parity", "summary", "gates", "error", "guard") if k in receipt},
                     indent=2))
    return 0 if receipt["status"] in ("pass", "ok") else 1


if __name__ == "__main__":
    sys.exit(main())
