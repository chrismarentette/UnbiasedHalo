#!/usr/bin/env python3
"""Single sequential ABBA burst runner for card c8f071 (staged by 5d0269). No GPU use unless --go is given.

    python bench/v060/run_burst.py --preflight          # CPU only: checks files, binaries, manifest; prints the plan
    python bench/v060/run_burst.py --go --out DIR       # the GPU window: runs the whole burst back to back

Per round, every arm is launched once (frontend + engine, warm-up, then the frozen workload, stop); odd rounds run the
arms in reverse order (A B C D E | E D C B A ...).  Results append to DIR/results.jsonl; DIR/summary.json holds per-arm
medians and 95% Student-t CIs, and paired deltas against the reference arm.  --start-round N resumes a partial run.
Stops processes by own process group only.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, random, signal, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "harness.json").read_text())
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df: int) -> float:
    return T975[max(k for k in T975 if k <= max(df, 1))]


def ci95(xs: list[float]) -> tuple[float, float, float]:
    m = statistics.mean(xs)
    if len(xs) < 2:
        return m, float("nan"), float("nan")
    h = t975(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))
    return m, m - h, m + h


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def paths(arm: str) -> dict:
    wt = Path(CFG["worktree_pattern"].format(arm=arm))
    return {"wt": wt, "engine": wt / CFG["engine_rel"], "frontend": wt / CFG["frontend_rel"]}


def model_paths() -> dict:
    m = CFG["model"]
    d = Path(m["dir"])
    return {"gguf": d / m["trunk40"], "ple": d / m["ple_shard"], "pack": d / m["pack"], "mtp": d / m["mtp_rt"]}


def preflight(verify_manifest: bool) -> int:
    bad = []
    mp = model_paths()
    for k, p in mp.items():
        if not p.exists():
            bad.append(f"missing {k}: {p}")
    if not Path(CFG["model"]["expert_profile"]).exists():
        bad.append("missing expert_profile")
    if mp["gguf"].exists() and mp["gguf"].stat().st_size != CFG["model"]["trunk40_bytes"]:
        bad.append(f"trunk40 size {mp['gguf'].stat().st_size} != {CFG['model']['trunk40_bytes']}")
    for a in CFG["arms"]:
        p = paths(a)
        for k in ("engine", "frontend"):
            if not os.access(p[k], os.X_OK):
                bad.append(f"{a}: {k} not executable: {p[k]}")
        if p["wt"].exists():
            head = subprocess.run(["git", "-C", str(p["wt"]), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            want = CFG["head_commit"] if a == "HEAD" else subprocess.run(
                ["git", "-C", str(p["wt"]), "rev-parse", a + "^{commit}"], capture_output=True, text=True).stdout.strip()
            if head != want:
                bad.append(f"{a}: worktree at {head[:8]}, expected {want[:8]}")
    mf = HERE / "manifest.sha256"
    if verify_manifest:
        if not mf.exists():
            bad.append("manifest.sha256 missing")
        else:
            for line in mf.read_text().splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                digest, path = line.split("  ", 1)
                p = Path(path)
                if not p.exists() or sha256(p) != digest:
                    bad.append(f"manifest mismatch: {path}")
    n = len(CFG["arms"]) * CFG["design"]["rounds"]
    print(f"plan: {len(CFG['arms'])} arms x {CFG['design']['rounds']} rounds = {n} launches, ABBA reversal on odd rounds, "
          f"{len(CFG['workload']['prompts']) + 1} requests/launch at max_new={CFG['workload']['max_new_tokens']}")
    for b in bad:
        print("PREFLIGHT FAIL:", b)
    print("PREFLIGHT", "FAILED" if bad else "OK")
    return 1 if bad else 0


def long_prompt(words: int, seed: int) -> str:
    rng = random.Random(seed)
    vocab = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
             "ledger quartz meadow anchor violet thunder").split()
    return ("Here is a list of words:\n" + " ".join(rng.choice(vocab) for _ in range(words)) +
            "\n\nSummarize what kinds of words appear in the list, in five sentences.")


def post(port: int, prompt: str) -> dict:
    w = CFG["workload"]
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": w["max_new_tokens"],
            "temperature": w["temperature"], "chat_template_kwargs": w["chat_template_kwargs"]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def command(arm: str) -> tuple[list[str], dict]:
    p, mp, m, s = paths(arm), model_paths(), CFG["model"], CFG["server"]
    cmd = [str(p["frontend"]), "--engine", str(p["engine"]), "-m", str(mp["gguf"]),
           "--host", s["host"], "--port", str(s["port"]), *s["frontend_args"], "--",
           "--pack", str(mp["pack"]), "--native", str(mp["gguf"]), "--native-dense-gguf", str(mp["gguf"]),
           "--ple-gguf", str(mp["ple"]), "--native-head-gguf", str(mp["gguf"]),
           "--expert-profile", m["expert_profile"], *s["engine_args"], "--mtp", str(mp["mtp"])]
    return cmd, dict(os.environ, **s["env"])


def run_launch(arm: str, rnd: int, out: Path, log_dir: Path) -> None:
    cmd, env = command(arm)
    port = CFG["server"]["port"]
    log = open(log_dir / f"{arm}_r{rnd}.log", "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"{arm} r{rnd}: server exited {proc.returncode}")
            if time.time() - t0 > CFG["server"]["ready_timeout_s"]:
                raise TimeoutError(f"{arm} r{rnd}: not ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(3)
        ready_s = time.time() - t0
        for _ in range(CFG["design"]["warmup_requests_per_launch"]):
            post(port, "Say hi.")
        w = CFG["workload"]
        reqs = [(f"chat{i}", t) for i, t in enumerate(w["prompts"])] + [("long", long_prompt(w["long_prompt_words"], w["long_prompt_seed"]))]
        for tag, prompt in reqs:
            r = post(port, prompt)
            t = r.get("timings", {})
            row = {"round": rnd, "arm": arm, "req": tag, "ready_s": round(ready_s, 1), "decode_tps": t.get("predicted_per_second"),
                   "prompt_tps": t.get("prompt_per_second"), "prompt_n": t.get("prompt_n"),
                   "n": r.get("usage", {}).get("completion_tokens"), "draft_n": t.get("draft_n"),
                   "draft_accepted": t.get("draft_n_accepted"), "text80": r["choices"][0]["message"].get("content", "")[:80]}
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  r{rnd} {arm:7s} {tag:6s} decode {row['decode_tps']} prompt {row['prompt_tps']}", flush=True)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(60)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        log.close()
        time.sleep(5)


def summarize(out: Path) -> dict:
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
    # per (arm, round): median decode over the chat requests + long; one number per round is the CI sample
    per = {}
    for r in rows:
        if r["decode_tps"]:
            per.setdefault((r["arm"], r["round"], "decode_tps"), []).append(r["decode_tps"])
        if r["prompt_tps"] and r["req"] == "long":
            per.setdefault((r["arm"], r["round"], "prompt_tps"), []).append(r["prompt_tps"])
    res = {}
    ref = CFG["design"]["reference_arm"]
    for metric in ("decode_tps", "prompt_tps"):
        sample = {a: {k[1]: statistics.median(v) for k, v in per.items() if k[0] == a and k[2] == metric} for a in CFG["arms"]}
        for a in CFG["arms"]:
            m, lo, hi = ci95(list(sample[a].values()))
            d = {"n_rounds": len(sample[a]), "mean": m, "ci95": [lo, hi]}
            common = sorted(set(sample[a]) & set(sample.get(ref, {})))
            if a != ref and len(common) >= 2:
                dm, dlo, dhi = ci95([sample[a][r] / sample[ref][r] - 1 for r in common])
                d["delta_vs_ref_pct"] = {"mean": 100 * dm, "ci95": [100 * dlo, 100 * dhi], "significant": not (dlo <= 0 <= dhi)}
            res.setdefault(metric, {})[a] = d
    (out / "summary.json").write_text(json.dumps({"reference": ref, "results": res}, indent=1))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--go", action="store_true", help="actually use the GPU")
    ap.add_argument("--out")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--start-round", type=int, default=0)
    ap.add_argument("--skip-manifest", action="store_true")
    a = ap.parse_args()
    if a.rounds:
        CFG["design"]["rounds"] = a.rounds
    if a.preflight or not a.go:
        return preflight(not a.skip_manifest)
    if not a.out:
        print("--out required with --go")
        return 2
    if preflight(not a.skip_manifest):
        return 1
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for rnd in range(a.start_round, CFG["design"]["rounds"]):
        order = CFG["arms"] if rnd % 2 == 0 else CFG["arms"][::-1]
        for arm in order:
            run_launch(arm, rnd, out, out / "logs")
    print(json.dumps(summarize(out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
