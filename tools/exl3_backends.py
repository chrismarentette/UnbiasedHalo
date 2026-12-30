#!/usr/bin/env python3
"""Scoring backends for the frozen LFM3 EXL3 ruler (tools/exl3_ruler.py).

Only imported when actually scoring a model; node3 prep/tests do not import torch or exllamav3. The ExLlamaV3 backend
uses the same `Model.from_config(config); model.load(device); model.forward(ids, {"attn_mode": ...})` path for BOTH
the BF16 reference HF directory and the EXL3-quantized directory (single implementation, no mixed rulers), matching
exllamav3's own tests/testlib/parity.py `exl3_logits` and v1.7.6 source (tests/parity/test_lfm3_parity.py).

Post-G1 verification item: run `--dry-run`/`score --limit` once in the G1 venv to confirm exact torch/exllamav3
versions and that `attn_mode="flash_attn_nc"` is accepted for LFM3 (fallback `flash_attn`); any API change in the
pinned commit is a one-line adapter edit here (source pinned v1.7.6 ae65478 checked 2026-12-30).
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Callable, Iterable

import numpy as np


class BackendError(Exception):
    pass


class ExlamaV3Backend:
    """Teacher-forced next-token log-prob collector through ExLlamaV3 (BF16 or EXL3 directory)."""

    name = "exllamav3"

    def __init__(self, model_dir: str, device: str = "cuda:0", attn_mode: str = "flash_attn_nc",
                 chunk_rows: int = 8):
        self.model_dir = str(model_dir)
        self.device = device
        self.attn_mode = attn_mode
        self.chunk_rows = chunk_rows
        try:
            import torch
            from exllamav3 import Config, Model
        except Exception as e:  # pragma: no cover - node3 has no torch/exllamav3
            raise BackendError(f"ExLlamaV3 backend unavailable (needs G1 venv): {e}") from None
        self.torch = torch
        self.config = Config.from_directory(self.model_dir)
        self.model = Model.from_config(self.config)
        self.model.load(torch.device(device))
        self.vocab_size = int(getattr(self.config, "vocab_size", 0) or 0)

    def info(self) -> dict:
        import importlib.metadata as md
        vers = {}
        for pkg in ("torch", "exllamav3", "transformers", "tokenizers", "safetensors"):
            try:
                vers[pkg] = md.version(pkg)
            except Exception:
                vers[pkg] = None
        return {"backend": self.name, "model_dir": self.model_dir, "device": self.device,
                "attn_mode": self.attn_mode, "versions": vers,
                "vocab_size": self.vocab_size}

    def score_segment(self, segment: str, ids: list[int], topk: int = 64) -> Iterable[dict]:
        torch = self.torch
        if len(ids) < 2:
            return
        with torch.inference_mode():
            inp = torch.tensor([ids], dtype=torch.long)
            out = self.model.forward(inp, {"attn_mode": self.attn_mode})
            logits = out[0] if isinstance(out, (list, tuple)) else out[0]
            # exl3_logits: model.forward(...)[0].float().cpu() -> (seq, vocab)
            if logits.dim() == 3:
                logits = logits[0]
            if logits.shape[0] != len(ids):
                raise BackendError(f"logits seq {logits.shape[0]} != input {len(ids)}")
            if self.vocab_size and logits.shape[-1] > self.vocab_size:
                logits = logits[:, :self.vocab_size]
            seq = len(ids)
            c = self.chunk_rows
            for p0 in range(0, seq - 1, c):
                p1 = min(p0 + c, seq - 1)
                block = logits[p0:p1].float()
                finite_all = bool(torch.isfinite(block).all().item())
                if not finite_all:
                    for pos in range(p0, p1):
                        row = logits[pos].float()
                        if not bool(torch.isfinite(row).all().item()):
                            yield {"seg": segment, "i": pos, "pos": pos, "target": int(ids[pos + 1]),
                                   "finite": False, "target_logp": None, "argmax": None,
                                   "argmax_logp": None, "topk": []}
                            continue
                        yield self._row(segment, ids, pos, row, topk)
                    continue
                lp = torch.log_softmax(block, dim=-1)
                vals, idx = torch.topk(lp, k=topk, dim=-1)
                # forward() returns GPU logits (exl3_logits calls .cpu() afterwards); gather indices must be on lp's device
                target_t = torch.tensor([ids[p + 1] for p in range(p0, p1)], dtype=torch.long, device=lp.device)
                tlp = lp.gather(1, target_t[:, None])[:, 0]
                for j, pos in enumerate(range(p0, p1)):
                    tv = vals[j].cpu().tolist()
                    ti = idx[j].cpu().tolist()
                    yield {
                        "seg": segment, "i": pos, "pos": pos, "target": int(ids[pos + 1]), "finite": True,
                        "target_logp": float(tlp[j].item()),
                        "argmax": int(ti[0]), "argmax_logp": float(tv[0]),
                        "topk": [[int(a), float(b)] for a, b in zip(ti, tv)],
                    }

    def _row(self, segment, ids, pos, row, topk):
        torch = self.torch
        lp = torch.log_softmax(row, dim=-1)
        vals, idx = torch.topk(lp, k=topk, dim=-1)
        return {"seg": segment, "i": pos, "pos": pos, "target": int(ids[pos + 1]), "finite": True,
                "target_logp": float(lp[int(ids[pos + 1])].item()),
                "argmax": int(idx[0].item()), "argmax_logp": float(vals[0].item()),
                "topk": [[int(a), float(b)] for a, b in zip(idx.cpu().tolist(), vals.cpu().tolist())]}

    def unload(self):
        try:
            self.model.unload()
        finally:
            if hasattr(self, "torch"):
                try:
                    self.torch.cuda.empty_cache()
                except Exception:
                    pass


class NumpyForwardBackend:
    """Test/offline backend: forward_fn(ids: list[int]) -> np.ndarray [seq, vocab] float logits."""

    name = "numpy-test"

    def __init__(self, forward_fn: Callable[[list[int]], np.ndarray]):
        self.forward_fn = forward_fn

    def info(self) -> dict:
        return {"backend": self.name}

    def score_segment(self, segment: str, ids: list[int], topk: int = 64) -> Iterable[dict]:
        logits = np.asarray(self.forward_fn(ids), dtype=np.float64)
        if logits.ndim != 2 or logits.shape[0] != len(ids):
            raise BackendError(f"bad logits shape {logits.shape} for seq {len(ids)}")
        for pos in range(len(ids) - 1):
            row = logits[pos]
            if not np.isfinite(row).all():
                yield {"seg": segment, "i": pos, "pos": pos, "target": int(ids[pos + 1]),
                       "finite": False, "target_logp": None, "argmax": None,
                       "argmax_logp": None, "topk": []}
                continue
            m = row.max()
            lse = m + math.log(float(np.exp(row - m).sum()))
            lp = row - lse
            order = np.argsort(-lp)[:topk]
            tlp = float(lp[ids[pos + 1]])
            yield {
                "seg": segment, "i": pos, "pos": pos, "target": int(ids[pos + 1]), "finite": True,
                "target_logp": tlp, "argmax": int(order[0]), "argmax_logp": float(lp[order[0]]),
                "topk": [[int(i), float(lp[i])] for i in order],
            }

    def unload(self):
        pass


def create_backend(args) -> object:
    if getattr(args, "backend", "exllamav3") == "exllamav3":
        return ExlamaV3Backend(args.model, device=getattr(args, "device", "cuda:0"),
                              attn_mode=getattr(args, "attn_mode", "flash_attn_nc"),
                              chunk_rows=getattr(args, "chunk_rows", 8))
    raise BackendError(f"unknown backend {getattr(args, 'backend', None)!r}")
