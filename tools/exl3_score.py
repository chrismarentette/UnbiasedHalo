#!/usr/bin/env python3
"""ExLlamaV3-side scorer for the frozen LFM3 EXL3 ruler (runs inside the isolated node2 ROCm10 venv).

This file imports torch/exllamav3 lazily so `--help` works on node3 without the ML stack.  It is invoked by
tools/exl3_quant_pipeline.py score inside the approved node2 exclusive window.

Subcommands
-----------
  smoke   Verify torch ROCm10 + gfx1151 + exllamav3_ext import + a tiny device matmul; print JSON.
  score   Teacher-forced next-token logits for every segment of the frozen ruler, writing TSV rows in the
          tools/quant_quality.py STRATA_LOGPOS format (pos, target, logp(target), argmax, logp(argmax),
          argmax==target, nan, nan, 64 id:logp fields) plus a .seg.json metadata file.  Optionally runs the
          three fixed greedy prompts and records token ids, eos_reason, top-2 margins and repetition checks.

Scoring convention
------------------
Default (`--no-bos`): input = ids[:-1], targets = ids[1:] -> 999 next-token positions per segment (4,995 total),
the same convention as tools/quant_quality.py and the bootstrap ruler.
`--bos`: input = [bos_token_id] + ids[:-1], targets = ids -> 1,000 positions per segment (5,000 total).
Every run uses the same ruler ids and the same convention; the gate rejects mixed rulers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

GREEDY_PROMPTS = [
    "The capital of France is",
    "def add(a, b):\n    return",
    "Q: What is 2 + 2?\nA:",
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: pathlib.Path, obj: Any) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _env_info(torch, exllamav3) -> dict:
    info: dict[str, Any] = {
        "torch_version": getattr(torch, "__version__", None),
        "torch_hip": getattr(getattr(torch, "version", None), "hip", None),
        "torch_cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "exllamav3_version": getattr(getattr(exllamav3, "version", None), "__version__", None),
    }
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_count"] = int(torch.cuda.device_count())
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gcn_arch"] = getattr(props, "gcnArchName", None)
            info["total_memory_gib"] = round(props.total_memory / (1024 ** 3), 3)
    except Exception as e:  # noqa: BLE001
        info["cuda_error"] = str(e)
    return info


def cmd_smoke(_a) -> int:
    import torch
    import exllamav3
    info = _env_info(torch, exllamav3)
    issues: list[str] = []
    if not info.get("cuda_available"):
        issues.append("torch.cuda.is_available() is false")
    if not info.get("torch_hip"):
        issues.append("torch is not a ROCm/HIP build")
    if info.get("gcn_arch") and "gfx1151" not in str(info["gcn_arch"]):
        issues.append(f"device gcnArchName={info.get('gcn_arch')!r} is not gfx1151")
    if info.get("exllamav3_version") != "1.7.6":
        issues.append(f"exllamav3 version={info.get('exllamav3_version')!r} != '1.7.6'")
    try:
        from exllamav3.ext import exllamav3_ext as ext  # noqa: F401
        info["ext_import"] = True
    except Exception as e:  # noqa: BLE001
        info["ext_import"] = False
        issues.append(f"exllamav3_ext import failed: {e}")
    if not issues:
        try:
            dev = torch.device("cuda:0")
            x = torch.randn((128, 128), device=dev, dtype=torch.float16)
            y = x @ x
            torch.cuda.synchronize()
            info["matmul_finite"] = bool(torch.isfinite(y).all().item())
            if not info["matmul_finite"]:
                issues.append("tiny matmul produced non-finite values")
        except Exception as e:  # noqa: BLE001
            issues.append(f"tiny matmul failed: {e}")
    info["ok"] = not issues
    info["issues"] = issues
    print(json.dumps(info, sort_keys=True))
    return 0 if info["ok"] else 1


def _load_ruler(path: pathlib.Path) -> dict:
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    segs = d.get("segments") or []
    if [s.get("name") for s in segs] != ["code", "docs", "english", "multilingual", "agent"]:
        raise SystemExit("ruler segments are not the frozen v1_lfm3 set")
    return d


def _model_manifest(model_dir: pathlib.Path) -> dict:
    model_dir = pathlib.Path(model_dir)
    cfg = model_dir / "config.json"
    st = []
    for p in sorted(model_dir.glob("*.safetensors")):
        st.append({"name": p.name, "size": p.stat().st_size, "sha256": sha256_file(p)})
    return {
        "config_sha256": sha256_file(cfg) if cfg.is_file() else None,
        "safetensors": st,
    }


def _score_model(model, torch, ids: list[int], bos_id: int | None, bos: bool, limit: int | None,
                 topk: int, out_path: pathlib.Path) -> tuple[list[dict], dict]:
    """Teacher-forced scoring for one segment list; returns (segment line ranges, stats)."""
    segs = []
    all_finite = True
    total_positions = 0
    lines_written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for seg in ids:
            name = seg["name"]
            raw_ids = seg["ids"]
            if bos:
                n = min(limit or len(raw_ids), len(raw_ids))
                if bos_id is None:
                    raise SystemExit("--bos requested but model config has no bos_token_id")
                inp = [bos_id] + raw_ids[:n - 1]
                targets = raw_ids[:n]
            else:
                n = min(limit or (len(raw_ids) - 1), len(raw_ids) - 1)
                inp = raw_ids[:n]
                targets = raw_ids[1:n + 1]
            if n <= 0:
                raise SystemExit(f"{name}: no positions to score")
            first_line = lines_written
            input_ids = torch.tensor([inp], dtype=torch.long)
            logits = model.forward(input_ids, {"attn_mode": "flash_attn_nc"})[0].float().cpu()
            if logits.shape[0] != n:
                raise SystemExit(f"{name}: logits rows {logits.shape[0]} != {n}")
            if not bool(torch.isfinite(logits).all().item()):
                all_finite = False
                raise SystemExit(f"{name}: non-finite logits")
            chunk = 64
            for t0 in range(0, n, chunk):
                t1 = min(t0 + chunk, n)
                block = logits[t0:t1].double()
                lse = torch.logsumexp(block, dim=-1, keepdim=True)
                logp = block - lse
                argmax = block.argmax(dim=-1)
                topv, topi = torch.topk(block, k=topk, dim=-1)
                top_logp = topv - lse
                for r in range(t1 - t0):
                    pos = t0 + r
                    tgt = int(targets[pos])
                    am = int(argmax[r].item())
                    lp_tgt = float(logp[r, tgt].item())
                    lp_am = float(logp[r, am].item())
                    fields = [
                        str(pos), str(tgt), f"{lp_tgt:.9f}", str(am), f"{lp_am:.9f}",
                        "1" if am == tgt else "0", "nan", "nan",
                    ]
                    for j in range(topk):
                        fields.append(f"{int(topi[r, j].item())}:{float(top_logp[r, j].item()):.6f}")
                    out.write("\t".join(fields) + "\n")
                    lines_written += 1
            segs.append({"name": name, "first_line": first_line, "end_line": lines_written,
                         "positions": n})
            total_positions += n
            print(f"scored {name}: {n} positions, lines {first_line}..{lines_written}", flush=True)
    return segs, {"all_finite": all_finite, "positions_total": total_positions}


def _repetition(token_ids: list[int]) -> dict:
    max_run = 0
    cur = 0
    prev = None
    for t in token_ids:
        if t == prev:
            cur += 1
        else:
            cur = 1
            prev = t
        max_run = max(max_run, cur)
    max_pattern = 1
    for p in range(2, 9):
        i = 0
        while i + p <= len(token_ids):
            pat = token_ids[i:i + p]
            reps = 1
            j = i + p
            while j + p <= len(token_ids) and token_ids[j:j + p] == pat:
                reps += 1
                j += p
            max_pattern = max(max_pattern, reps)
            i = j if reps > 1 else i + 1
    return {"loop_detected": max_run >= 32 or max_pattern >= 16,
            "max_token_run": max_run, "max_pattern_repeat": max_pattern}


def _run_greedy(model, config, torch, device, tokenizer, prompts: list[str], max_new_tokens: int,
                repeats: int = 2) -> dict:
    """Bounded greedy generation with actual-vocab logit checks and repeat determinism.

    Root cause fixed from W1: ExLlamaV3's Argmax/GreedySampler intentionally writes -inf into the padded
    vocabulary tail (tokenizer.actual_vocab_size .. padded_vocab_size) in-place before returning logits.
    Checking finiteness/argmax/margins over the whole padded tensor therefore flags every greedy run as
    non-finite even when every real token logit is finite.  We slice to actual_vocab_size first and keep the
    -inf masked-tail behavior out of the finite/argmax checks.
    """
    from exllamav3 import Cache, Generator, Job, GreedySampler

    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    eos = config.eos_token_id
    stop = [int(x) for x in eos] if isinstance(eos, (list, tuple)) else ([int(eos)] if eos is not None else [])
    actual_vocab = int(getattr(tokenizer, "actual_vocab_size", None) or getattr(config, "vocab_size", 0) or 0)
    run_rows: list[list[dict]] = []
    for rep in range(repeats):
        cache = Cache(model, max_num_tokens=4096, max_batch_size=1)
        model.load(device)
        try:
            generator = Generator(model=model, cache=cache, tokenizer=tokenizer,
                                  max_batch_size=1, max_chunk_size=2048)
            rows = []
            for idx, prompt in enumerate(prompts):
                enc = tokenizer.encode(prompt, add_bos=False)
                if not torch.is_tensor(enc):
                    enc = torch.tensor([enc], dtype=torch.long)
                if enc.dim() == 1:
                    enc = enc.unsqueeze(0)
                job = Job(input_ids=enc.cpu(), max_new_tokens=max_new_tokens, sampler=GreedySampler(),
                          stop_conditions=stop, return_logits=True, identifier=idx)
                generator.enqueue(job)
                token_ids: list[int] = []
                margins: list[float] = []
                argmaxes: list[int] = []
                logits_finite = True
                final = None
                while generator.num_remaining_jobs():
                    results = generator.iterate()
                    for r in results:
                        if r.get("stage") == "error":
                            raise RuntimeError(f"greedy job error: {r.get('error')}")
                        if r.get("stage") != "streaming":
                            continue
                        for src in (r, r.get("held") or {}):
                            if src.get("token_ids") is not None:
                                token_ids.extend(int(x) for x in src["token_ids"].reshape(-1).tolist())
                            if src.get("logits") is not None:
                                raw = src["logits"].float()
                                if actual_vocab > 0 and raw.shape[-1] > actual_vocab:
                                    lg = raw[..., :actual_vocab]
                                else:
                                    lg = raw
                                if not bool(torch.isfinite(lg).all().item()):
                                    logits_finite = False
                                flat = lg.reshape(-1, lg.shape[-1])
                                if flat.shape[0] > 0:
                                    if flat.shape[-1] >= 2:
                                        top2 = flat.topk(2, dim=-1).values
                                        margins.extend(float(x) for x in (top2[:, 0] - top2[:, 1]).tolist())
                                    argmaxes.extend(int(x) for x in flat.argmax(dim=-1).tolist())
                        if r.get("eos"):
                            final = r
                final = final or {}
                rep = _repetition(token_ids)
                rows.append({
                    "prompt": prompt,
                    "prompt_ids": [int(x) for x in enc.reshape(-1).tolist()],
                    "token_ids": token_ids,
                    "text": final.get("full_completion", ""),
                    "eos_reason": final.get("eos_reason"),
                    "new_tokens": final.get("new_tokens", len(token_ids)),
                    "logits_finite": logits_finite,
                    "margins": margins,
                    "argmaxes": argmaxes,
                    "argmax_matches_tokens": argmaxes == token_ids if len(argmaxes) == len(token_ids) else None,
                    "repetition": rep,
                })
            run_rows.append(rows)
        finally:
            try:
                del generator
            except Exception:
                pass
            model.unload()
            try:
                del cache
            except Exception:
                pass
    first = run_rows[0]
    for i, p in enumerate(first):
        p["repeat_token_ids"] = [[int(x) for x in rows[i]["token_ids"]] for rows in run_rows]
        p["repeat_eos_reasons"] = [rows[i].get("eos_reason") for rows in run_rows]
        p["repeat_matches"] = all(rows[i]["token_ids"] == p["token_ids"] and
                                  rows[i].get("eos_reason") == p.get("eos_reason") for rows in run_rows)
        print(f"greedy prompt {i}: {len(p['token_ids'])} tokens eos={p.get('eos_reason')} "
              f"finite={p['logits_finite']} repeats_match={p['repeat_matches']}", flush=True)
    doc = {
        "prompts": first,
        "max_new_tokens": max_new_tokens,
        "sampler": "GreedySampler(argmax)",
        "stop_conditions": stop,
        "stop_on_loop": False,
        "decode_special_tokens": False,
        "greedy_repeats": repeats,
        "actual_vocab_size": actual_vocab,
        "padded_logits_vocab_size": None,
    }
    # record the padded width seen (for diagnostics) without retaining tensors
    try:
        doc["padded_logits_vocab_size"] = ((int(getattr(config, "vocab_size", 0)) + 31) // 32) * 32
    except Exception:
        pass
    return doc

def cmd_score(a) -> int:
    import torch
    import exllamav3
    from exllamav3 import Config, Model, Tokenizer

    model_dir = pathlib.Path(a.model_dir)
    ids_path = pathlib.Path(a.ids)
    out_path = pathlib.Path(a.out)
    seg_path = pathlib.Path(a.seg_json) if a.seg_json else pathlib.Path(str(out_path) + ".seg.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seg_path.parent.mkdir(parents=True, exist_ok=True)

    ruler = _load_ruler(ids_path)
    cfg = Config.from_directory(str(model_dir))
    model = Model.from_config(cfg)
    device = torch.device(a.device)
    t0 = time.time()
    model.load(device)
    try:
        segs, stats = _score_model(model, torch, ruler["segments"], cfg.bos_token_id, not a.no_bos,
                                   a.limit_positions, a.topk, out_path)
    finally:
        model.unload()
    metadata = {
        "model_dir": str(model_dir),
        "model_manifest": _model_manifest(model_dir),
        "ruler": str(ids_path),
        "ruler_sha256": sha256_file(ids_path),
        "ruler_version": ruler.get("version"),
        "bos": not a.no_bos,
        "bos_token_id": cfg.bos_token_id,
        "topk": a.topk,
        "limit_positions": a.limit_positions,
        "all_finite": stats["all_finite"],
        "positions_total": stats["positions_total"],
        "scoring_convention": "teacher-forced next-token logits; ids[:-1] -> ids[1:] (999/segment)"
                              if a.no_bos else "teacher-forced next-token logits; bos prepends bos_token_id so all 1,000 ids/segment are targets",
        "env": _env_info(torch, exllamav3),
        "duration_s": round(time.time() - t0, 3),
    }
    seg_doc = {"segments": segs, "metadata": metadata}
    write_json(seg_path, seg_doc)

    if a.greedy_out:
        greedy_path = pathlib.Path(a.greedy_out)
        prompts = list(GREEDY_PROMPTS)
        if a.greedy_prompts:
            prompts = json.loads(pathlib.Path(a.greedy_prompts).read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_config(cfg)
        greedy = _run_greedy(model, cfg, torch, device, tokenizer, prompts, a.max_new_tokens,
                             repeats=a.greedy_repeat)
        greedy["model_dir"] = str(model_dir)
        greedy["ruler_sha256"] = metadata["ruler_sha256"]
        greedy["env"] = metadata["env"]
        write_json(greedy_path, greedy)
    print(f"SCORE DONE positions={stats['positions_total']} finite={stats['all_finite']} "
          f"duration={time.time() - t0:.1f}s")
    return 0


def cmd_greedy(a) -> int:
    import torch
    import exllamav3
    from exllamav3 import Config, Model, Tokenizer

    model_dir = pathlib.Path(a.model_dir)
    greedy_path = pathlib.Path(a.greedy_out)
    greedy_path.parent.mkdir(parents=True, exist_ok=True)
    prompts = list(GREEDY_PROMPTS)
    if a.greedy_prompts:
        prompts = json.loads(pathlib.Path(a.greedy_prompts).read_text(encoding="utf-8"))
    cfg = Config.from_directory(str(model_dir))
    model = Model.from_config(cfg)
    tokenizer = Tokenizer.from_config(cfg)
    device = torch.device(a.device)
    t0 = time.time()
    greedy = _run_greedy(model, cfg, torch, device, tokenizer, prompts, a.max_new_tokens,
                         repeats=a.greedy_repeat)
    greedy["model_dir"] = str(model_dir)
    greedy["ruler_sha256"] = sha256_file(pathlib.Path(a.ids)) if a.ids else None
    greedy["env"] = _env_info(torch, exllamav3)
    write_json(greedy_path, greedy)
    print(f"GREEDY DONE prompts={len(prompts)} repeats={a.greedy_repeat} duration={time.time() - t0:.1f}s")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("smoke")
    sm.set_defaults(fn=cmd_smoke)
    sc = sub.add_parser("score")
    sc.add_argument("--model-dir", required=True)
    sc.add_argument("--ids", required=True)
    sc.add_argument("--out", required=True)
    sc.add_argument("--seg-json")
    sc.add_argument("--device", default="cuda:0")
    sc.add_argument("--topk", type=int, default=64)
    bos = sc.add_mutually_exclusive_group()
    bos.add_argument("--bos", dest="no_bos", action="store_false")
    bos.add_argument("--no-bos", dest="no_bos", action="store_true")
    sc.set_defaults(no_bos=True)
    sc.add_argument("--limit-positions", type=int)
    sc.add_argument("--greedy-out")
    sc.add_argument("--greedy-prompts")
    sc.add_argument("--max-new-tokens", type=int, default=128)
    sc.add_argument("--greedy-repeat", type=int, default=2)
    sc.set_defaults(fn=cmd_score)
    gr = sub.add_parser("greedy")
    gr.add_argument("--model-dir", required=True)
    gr.add_argument("--ids")
    gr.add_argument("--greedy-out", required=True)
    gr.add_argument("--greedy-prompts")
    gr.add_argument("--device", default="cuda:0")
    gr.add_argument("--max-new-tokens", type=int, default=128)
    gr.add_argument("--greedy-repeat", type=int, default=2)
    gr.set_defaults(fn=cmd_greedy)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
