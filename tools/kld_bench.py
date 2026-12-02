#!/usr/bin/env python3
"""STPK v1 sparse logit traces and the bucketed KLD / PPL / Top-1 score between two arms of the same run.

Mined from VecSzn/PolyStrata `release/poly9-rc` (tag `v0.2.20-poly.9`, head `b9eced7b`), which carries it as
`terminal/tools/kld_bench.py` next to a `poly_logits_dump` binary and an `Engine::eval_all_logits()` this fork does
not have (docs/POLY-POLY9-SYNC.md 3).  The container, the sparse-KLD formula and the bucket accounting are
unchanged; what changed is where the records come from:

    poly_logits_dump --format bin         ->  top_k_lines_to_stpk()   strata-poly --top-probs K, "top id:p ..."
                                              llama_completion_to_stpk()  llama-server /completion "n_probs": K

Both engines are asked for the K most likely tokens and their probabilities at every scored position of the same
teacher-forced token sequence, so the two traces line up token for token and `score_pair()` compares them.

Commands (offline: a trace, a GPU and a model are never needed together):

    score      <ref.stpk> <cand.stpk> [--buckets 0-4K:0:4096,...] [--json out.json] [--md out.md]
    top-k      --top-lines FILE --answer ANSWER.ids --n-vocab N --out trace.stpk [--top-k K] [--pos0 0]
    dense-check <ref.full> <cand.full> --n-vocab N [--limit S]   # float32 rows, the sparse KLD against the dense one

The sparse KLD is KL(P_ref || Q_cand) over the union of the two Top-K supports with a coarse-grained residual tail;
it is a *lower bound* on the full-vocab divergence and `dense-check` is the check of how loose that bound is.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import pathlib
import struct
import sys
from typing import Iterator

import numpy as np

STPK_MAGIC = b"STPK"
STPK_VERSION = 1
STPK_HEADER_BYTES = 64
STPK_HEADER_STRUCT = struct.Struct("<4sIIIIIIIQ24s")
STPK_REC_PREFIX = struct.Struct("<Iiifff")

FLAG_SORTED_LOGPS = 1 << 0
FLAG_TARGET_STATS = 1 << 1

# A log-probability this low is what an answer token outside the recorded Top-K gets: the tail of a K=128 record
# cannot hold less than this, so the number means "not in the top K", not "improbable by this much".
NLL_FLOOR = 50.0

DEFAULT_BUCKETS = (
    ("0-4K", 0, 4096),
    ("4-16K", 4096, 16384),
    ("16-32K", 16384, 32768),
)


@dataclasses.dataclass(frozen=True)
class StpkHeader:
    version: int
    header_bytes: int
    top_k: int
    n_vocab: int
    n_records: int
    flags: int
    record_bytes: int
    eval_start_pos: int


@dataclasses.dataclass
class StpkRecord:
    pos: int
    token_id: int
    target_token_id: int
    target_logp: float
    logsumexp: float
    tail_mass: float
    topk_ids: np.ndarray
    topk_logps: np.ndarray


def read_stpk_header(f) -> StpkHeader:
    head = f.read(STPK_HEADER_BYTES)
    if len(head) < STPK_HEADER_BYTES:
        raise ValueError("truncated STPK header")
    magic, version, hbytes, top_k, n_vocab, n_records, flags, rec_bytes, start_pos, _ = STPK_HEADER_STRUCT.unpack(head)
    if magic != STPK_MAGIC:
        raise ValueError(f"invalid STPK magic {magic!r}")
    if version != STPK_VERSION or hbytes < STPK_HEADER_BYTES or top_k <= 0 or n_vocab <= 0:
        raise ValueError(f"invalid STPK header: version={version}, hbytes={hbytes}, top_k={top_k}, n_vocab={n_vocab}")
    if rec_bytes != 24 + 8 * top_k:
        raise ValueError(f"record_bytes mismatch: got {rec_bytes}, expected {24 + 8 * top_k}")
    if hbytes > STPK_HEADER_BYTES:
        f.seek(hbytes)
    return StpkHeader(version, hbytes, top_k, n_vocab, n_records, flags, rec_bytes, start_pos)


class _StpkStream:
    def __init__(self, path, hdr: StpkHeader, f) -> None:
        self._path = path
        self._hdr = hdr
        self._f = f
        self._count = 0
        self._done = False

    def __iter__(self) -> "_StpkStream":
        return self

    def __next__(self) -> StpkRecord:
        if self._f is None or self._done:
            raise StopIteration
        rec_bytes = self._hdr.record_bytes
        k = self._hdr.top_k
        try:
            buf = self._f.read(rec_bytes)
            if not buf:
                self._done = True
                if self._hdr.n_records != self._count:
                    raise ValueError(
                        f"{self._path}: STPK header n_records={self._hdr.n_records} does not match actual "
                        f"records={self._count}"
                    )
                raise StopIteration
            if len(buf) < rec_bytes:
                raise ValueError(f"{self._path}: truncated STPK record ({len(buf)} < {rec_bytes} bytes)")
            pos, tok_id, tgt_id, tgt_lp, lse, tail = STPK_REC_PREFIX.unpack_from(buf, 0)
            ids = np.frombuffer(buf, dtype="<i4", count=k, offset=24).astype(np.int64, copy=True)
            lps = np.frombuffer(buf, dtype="<f4", count=k, offset=24 + 4 * k).astype(np.float64, copy=True)
            self._count += 1
            return StpkRecord(pos, tok_id, tgt_id, float(tgt_lp), float(lse), float(tail), ids, lps)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._f is not None:
            try:
                self._f.close()
            finally:
                self._f = None


def iter_stpk(path) -> tuple[StpkHeader, Iterator[StpkRecord]]:
    """Open an STPK v1 file and stream its records in O(K) memory."""
    f = open(path, "rb")
    try:
        hdr = read_stpk_header(f)
    except Exception:
        f.close()
        raise
    return hdr, _StpkStream(path, hdr, f)


def write_stpk(path, records: list[StpkRecord], n_vocab: int, top_k: int, eval_start_pos: int = 0,
               flags: int = FLAG_SORTED_LOGPS | FLAG_TARGET_STATS) -> None:
    """Write STPK v1, byte for byte the layout src/poly/sparse_logits.hpp reads (and its test pins)."""
    with open(path, "wb") as f:
        f.write(
            STPK_HEADER_STRUCT.pack(
                STPK_MAGIC, STPK_VERSION, STPK_HEADER_BYTES, top_k, n_vocab, len(records), flags,
                24 + 8 * top_k, eval_start_pos, b"\x00" * 24,
            )
        )
        for rec in records:
            if len(rec.topk_ids) != top_k or len(rec.topk_logps) != top_k:
                raise ValueError(f"record at pos {rec.pos} does not hold top_k={top_k} entries")
            f.write(
                STPK_REC_PREFIX.pack(
                    int(rec.pos), int(rec.token_id), int(rec.target_token_id),
                    float(rec.target_logp), float(rec.logsumexp), float(rec.tail_mass),
                )
            )
            f.write(np.asarray(rec.topk_ids, dtype="<i4").tobytes())
            f.write(np.asarray(rec.topk_logps, dtype="<f4").tobytes())


# ---------------------------------------------------------------- the two arms' record shapes -> StpkRecord


def _pad(ids: np.ndarray, logps: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """STPK keeps exactly K slots: the ones past the arm's K are (-1, -inf), as src/poly/sparse_logits.hpp writes."""
    out_ids = np.full(top_k, -1, dtype=np.int64)
    out_lps = np.full(top_k, -np.inf, dtype=np.float64)
    n = min(len(ids), top_k)
    out_ids[:n] = ids[:n]
    out_lps[:n] = logps[:n]
    return out_ids, out_lps


def record_from_probs(pos: int, token_id: int, target_id: int, pairs, n_vocab: int,
                      top_k: int) -> StpkRecord:
    """One position's K (id, probability) pairs - what both arms report - into an STPK record.

    The arms give probabilities, not logits, so the record's `logsumexp` is the log of the probabilities actually
    seen (0 when the Top-K covers the row, negative when it does not) and `tail_mass` is the probability the Top-K
    left out, which is what sparse_kld_pos() folds into its residual bucket.
    """
    pairs = sorted(pairs, key=lambda p: -p[1])[:top_k]
    ids = np.array([int(p[0]) for p in pairs], dtype=np.int64)
    ps = np.array([max(float(p[1]), 1e-30) for p in pairs], dtype=np.float64)
    logps = np.log(ps)
    seen = float(ps.sum())
    tail = max(0.0, 1.0 - seen)
    tgt_p = next((float(p[1]) for p in pairs if int(p[0]) == int(target_id)), None) if target_id >= 0 else None
    ids_p, lps_p = _pad(ids, logps, top_k)
    return StpkRecord(
        pos=pos, token_id=token_id, target_token_id=int(target_id),
        target_logp=(math.log(max(tgt_p, 1e-30)) if tgt_p is not None else -math.inf),
        logsumexp=math.log(seen) if seen > 0 else -math.inf,
        tail_mass=tail, topk_ids=ids_p, topk_logps=lps_p,
    )


def top_lines_to_records(lines, targets, n_vocab: int, top_k: int, pos0: int = 0) -> list[StpkRecord]:
    """`strata-poly --top-probs K` stderr: one `top id:p id:p ...` line per scored step (src/poly/main.cpp:927).

    `targets` are the teacher-forced ids the run followed (--follow): the token the NEXT line predicts, which is
    what the engine's own answer file holds.  The line before the first scored step is the prompt's own token.
    """
    out = []
    pos = pos0
    for line in lines:
        line = line.strip()
        if not line.startswith("top "):
            continue
        pairs = []
        for field in line[4:].split():
            tok, _, prob = field.rpartition(":")
            pairs.append((int(tok), float(prob)))
        if len(pairs) < 2:
            raise ValueError(f"step {len(out)}: a 'top' line carries fewer than two probabilities: {line[:80]}")
        # step i follows answer[i]: that is the token the printed distribution had to pick, and the token fed into
        # the position it was printed for is answer[i-1] (the prompt's own last token at i = 0, which this file
        # does not carry and no metric uses).
        step = len(out)
        target = int(targets[step]) if step < len(targets) else -1
        fed = int(targets[step - 1]) if 0 < step <= len(targets) else -1
        out.append(record_from_probs(pos, fed, target, pairs, n_vocab, top_k))
        pos += 1
    return out


def llama_completion_to_records(completion_details, n_vocab: int, top_k: int, pos0: int = 0) -> list[StpkRecord]:
    """llama-server's `/completion` with `"n_probs": K`: completion_details[].probs[].

    llama.cpp reports the sampled token first (`id`, `prob`) and the K alternatives in `probs` - the same shape as
    our engine's `top` line, with the sampled token doubling as this position's target.
    """
    out = []
    for i, step in enumerate(completion_details):
        sampled = step.get("id", step.get("token"))
        pairs = [(int(p["id"]), float(p["prob"])) for p in step.get("probs", [])]
        if not pairs:
            raise ValueError(f"step {i}: completion_details without probs (ask for \"n_probs\": K)")
        out.append(record_from_probs(pos0 + i, int(sampled), int(sampled), pairs, n_vocab, top_k))
    return out


# ---------------------------------------------------------------------------------- the score, unchanged math


def sparse_kld_pos(ref: StpkRecord, cand: StpkRecord, n_vocab: int) -> float:
    """Gibbs-safe float64 KL(P_ref || Q_cand) on Top-K support + coarse-grained residual tail."""
    eps = 1e-15

    r_mask = (ref.topk_ids >= 0) & np.isfinite(ref.topk_logps)
    r_ids = ref.topk_ids[r_mask]
    r_lps = ref.topk_logps[r_mask]
    if len(r_ids) == 0:
        return 0.0

    c_mask = (cand.topk_ids >= 0) & np.isfinite(cand.topk_logps)
    c_ids = cand.topk_ids[c_mask]
    c_lps = cand.topk_logps[c_mask]
    if len(c_ids) == 0:
        return float("inf")

    p_top = np.exp(r_lps)
    r_p = max(0.0, 1.0 - float(p_top.sum()))

    q_top = np.exp(c_lps)
    r_q = max(0.0, 1.0 - float(q_top.sum()))
    q_min = float(np.exp(np.min(c_lps)))
    rem_vocab = max(1, int(n_vocab) - len(c_ids))
    q_miss = max(eps, min(q_min, max(r_q, 0.0) / rem_vocab))
    log_q_miss = math.log(q_miss)

    # Fast exact check when ref and cand share identical Top-K IDs in the same order
    if len(r_ids) == len(c_ids) and np.array_equal(r_ids, c_ids):
        lq_on_sp = c_lps
        q_on_sp = q_top
    else:
        cand_map = {int(tid): float(lp) for tid, lp in zip(c_ids.tolist(), c_lps.tolist())}
        lq_on_sp = np.empty_like(r_lps)
        q_on_sp = np.empty_like(r_lps)
        for idx, tid in enumerate(r_ids.tolist()):
            lp = cand_map.get(tid)
            if lp is not None:
                lq_on_sp[idx] = lp
                q_on_sp[idx] = math.exp(lp)
            else:
                lq_on_sp[idx] = log_q_miss
                q_on_sp[idx] = q_miss

    dkl = float(np.sum(p_top * (r_lps - lq_on_sp)))
    if r_p > 1e-12:
        q_tail = max(eps, 1.0 - float(q_on_sp.sum()))
        dkl += r_p * math.log(r_p / q_tail)
    return max(0.0, dkl)


@dataclasses.dataclass
class BucketAcc:
    name: str
    lo: int
    hi: int
    n: int = 0
    sum_kld: float = 0.0
    max_kld: float = 0.0
    max_kld_pos: int = -1
    top1_same: int = 0
    ref_nll_sum: float = 0.0
    ref_nll_n: int = 0
    cand_nll_sum: float = 0.0
    cand_nll_n: int = 0

    def add(self, pos: int, kld: float, top1_eq: bool, r_tgt_lp: float, c_tgt_lp: float, has_target: bool) -> None:
        self.n += 1
        self.sum_kld += kld
        if self.n == 1 or kld > self.max_kld:
            self.max_kld = kld
            self.max_kld_pos = pos
        if top1_eq:
            self.top1_same += 1
        if has_target:
            self.ref_nll_sum += -r_tgt_lp if math.isfinite(r_tgt_lp) else NLL_FLOOR
            self.ref_nll_n += 1
            self.cand_nll_sum += -c_tgt_lp if math.isfinite(c_tgt_lp) else NLL_FLOOR
            self.cand_nll_n += 1

    def summary(self) -> dict:
        if self.n == 0:
            return {"bucket": self.name, "count": 0, "mean_kld": None, "max_kld": None, "max_kld_pos": None,
                    "top1_agree_pct": None, "ref_ppl": None, "ppl": None, "delta_ppl": None, "rel_ppl_pct": None}
        ref_ppl = math.exp(self.ref_nll_sum / self.ref_nll_n) if self.ref_nll_n > 0 else None
        cand_ppl = math.exp(self.cand_nll_sum / self.cand_nll_n) if self.cand_nll_n > 0 else None
        delta_ppl = (cand_ppl - ref_ppl) if (cand_ppl is not None and ref_ppl is not None) else None
        rel = (100.0 * delta_ppl / ref_ppl) if (delta_ppl is not None and ref_ppl and ref_ppl > 0.0) else None
        return {"bucket": self.name, "count": self.n, "mean_kld": self.sum_kld / self.n, "max_kld": self.max_kld,
                "max_kld_pos": self.max_kld_pos, "top1_agree_pct": 100.0 * self.top1_same / self.n,
                "ref_ppl": ref_ppl, "ppl": cand_ppl, "delta_ppl": delta_ppl, "rel_ppl_pct": rel}


def parse_buckets(spec: str | None) -> list[tuple[str, int, int]]:
    if not spec:
        return list(DEFAULT_BUCKETS)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, lo_s, hi_s = part.split(":")
        out.append((name.strip(), int(lo_s), int(hi_s)))
    return out


def score_pair(ref_path, cand_path, buckets: list[tuple[str, int, int]] | None = None) -> dict:
    """Stream the two traces and compute the bucketed KLD / PPL / Top-1 numbers between them."""
    b_defs = buckets if buckets is not None else list(DEFAULT_BUCKETS)
    accs = [BucketAcc(name, lo, hi) for name, lo, hi in b_defs]
    overall = BucketAcc("overall", 0, 1 << 60)

    r_hdr, r_iter = iter_stpk(ref_path)
    c_hdr, c_iter = iter_stpk(cand_path)
    try:
        if r_hdr.n_vocab != c_hdr.n_vocab:
            raise ValueError(f"n_vocab mismatch: ref={r_hdr.n_vocab} vs cand={c_hdr.n_vocab} ({cand_path})")
        if r_hdr.n_records != c_hdr.n_records:
            raise ValueError(f"n_records mismatch: ref={r_hdr.n_records} ({ref_path}) vs "
                             f"cand={c_hdr.n_records} ({cand_path})")
        n_seen = 0
        for r_rec, c_rec in itertools.zip_longest(r_iter, c_iter, fillvalue=None):
            if r_rec is None:
                raise ValueError(f"cand ({cand_path}) has more records than ref ({ref_path}) at index {n_seen}")
            if c_rec is None:
                raise ValueError(f"ref ({ref_path}) has more records than cand ({cand_path}) at index {n_seen}")
            if r_rec.pos != c_rec.pos:
                raise ValueError(f"position mismatch at index {n_seen}: ref={r_rec.pos} vs cand={c_rec.pos}")
            if r_rec.target_token_id != c_rec.target_token_id:
                raise ValueError(f"target_token_id mismatch at pos {r_rec.pos}: ref={r_rec.target_token_id} "
                                 f"vs cand={c_rec.target_token_id}")
            kld = sparse_kld_pos(r_rec, c_rec, r_hdr.n_vocab)
            r_top1 = int(r_rec.topk_ids[0]) if len(r_rec.topk_ids) > 0 else -1
            c_top1 = int(c_rec.topk_ids[0]) if len(c_rec.topk_ids) > 0 else -1
            has_tgt = r_rec.target_token_id >= 0
            overall.add(r_rec.pos, kld, r_top1 == c_top1, r_rec.target_logp, c_rec.target_logp, has_tgt)
            for acc in accs:
                if acc.lo <= r_rec.pos < acc.hi:
                    acc.add(r_rec.pos, kld, r_top1 == c_top1, r_rec.target_logp, c_rec.target_logp, has_tgt)
            n_seen += 1
    finally:
        r_iter.close()
        c_iter.close()

    return {"ref": str(ref_path), "cand": str(cand_path), "n_vocab": r_hdr.n_vocab, "top_k_ref": r_hdr.top_k,
            "top_k_cand": c_hdr.top_k, "n_records": n_seen,
            "buckets": {acc.name: acc.summary() for acc in (*accs, overall)}}


def format_score_markdown(results: list[tuple[str, dict]], bucket_names: list[str]) -> str:
    def num(v, fmt: str = "{:.3f}") -> str:
        return "-" if v is None else fmt.format(v)

    lines = ["| pair | bucket | n | mean KLD | max KLD (pos) | Top-1 agree | ref PPL | PPL | rel |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, res in results:
        for b in bucket_names:
            s = res["buckets"].get(b)
            if not s or s["count"] == 0:
                continue
            mk = "-" if s["max_kld"] is None else f"{s['max_kld']:.5f} ({s['max_kld_pos']})"
            agree = "-" if s["top1_agree_pct"] is None else f"{s['top1_agree_pct']:.1f}%"
            lines.append(f"| {name} | {b} | {s['count']} | {num(s['mean_kld'], '{:.5f}')} | {mk} | {agree} | "
                         f"{num(s['ref_ppl'])} | {num(s['ppl'])} | {num(s['rel_ppl_pct'], '{:+.2f}%')} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- dense check (float32 rows)


def dense_kl_rows(ref_raw: pathlib.Path, cand_raw: pathlib.Path, n_vocab: int, limit: int = 0):
    """Per-row float64 KL of two dense f32 dumps (bench/correctness' `.full` shape), the sparse bound's oracle."""
    ref = np.fromfile(ref_raw, dtype=np.float32)
    cand = np.fromfile(cand_raw, dtype=np.float32)
    if ref.size % n_vocab or cand.size % n_vocab:
        raise ValueError("a dense dump is not a whole number of vocab rows")
    a = ref.reshape(-1, n_vocab).astype(np.float64)
    b = cand.reshape(-1, n_vocab).astype(np.float64)
    if a.shape != b.shape:
        raise ValueError(f"dense dumps disagree: {a.shape} vs {b.shape}")
    if limit:
        a, b = a[:limit], b[:limit]
    out = []
    for s in range(len(a)):
        ra, rb = a[s], b[s]
        la = ra - (ra.max() + np.log(np.exp(ra - ra.max()).sum()))
        lb = rb - (rb.max() + np.log(np.exp(rb - rb.max()).sum()))
        p = np.exp(la)
        out.append(float(np.sum(p * (la - lb))))
    return out


# ------------------------------------------------------------------------------------------------- commands


def cmd_top_k(args) -> int:
    lines = pathlib.Path(args.top_lines).read_text(encoding="utf-8", errors="replace").splitlines()
    targets = [int(t) for t in pathlib.Path(args.answer).read_text(encoding="utf-8").replace("\n", ",").split(",")
               if t.strip()]
    recs = top_lines_to_records(lines, targets, args.n_vocab, args.top_k, args.pos0)
    write_stpk(args.out, recs, args.n_vocab, args.top_k, args.pos0)
    print(f"{args.out}: {len(recs)} records, top_k={args.top_k}, n_vocab={args.n_vocab}")
    return 0


def cmd_score(args) -> int:
    buckets = parse_buckets(args.buckets)
    results = [("ref vs cand", score_pair(args.ref, args.cand, buckets))]
    names = [b[0] for b in buckets] + ["overall"]
    md = format_score_markdown(results, names)
    print(md, end="")
    out = pathlib.Path(args.json) if args.json else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results[0][1], indent=1) + "\n", encoding="utf-8")
    if args.md:
        pathlib.Path(args.md).write_text(md, encoding="utf-8")
    overall = results[0][1]["buckets"]["overall"]
    if overall["count"] < args.min_records:
        print(f"FAIL: {overall['count']} positions scored, {args.min_records} were required", file=sys.stderr)
        return 1
    return 0 if overall["mean_kld"] is not None else 1


def cmd_dense_check(args) -> int:
    kl = dense_kl_rows(pathlib.Path(args.ref), pathlib.Path(args.cand), args.n_vocab, args.limit)
    print(f"{len(kl)} rows: mean dense KLD {sum(kl) / len(kl):.6f}, max {max(kl):.6f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("top-k", help="an arm's top-K probability lines into an STPK v1 trace")
    t.add_argument("--top-lines", required=True, help="a file of strata-poly 'top id:p ...' stderr lines")
    t.add_argument("--answer", required=True, help="the teacher-forced ids the run followed, comma separated")
    t.add_argument("--n-vocab", type=int, required=True)
    t.add_argument("--top-k", type=int, default=128)
    t.add_argument("--pos0", type=int, default=0)
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_top_k)

    s = sub.add_parser("score", help="bucketed KLD / PPL / Top-1 between two traces")
    s.add_argument("ref")
    s.add_argument("cand")
    s.add_argument("--buckets")
    s.add_argument("--json")
    s.add_argument("--md")
    s.add_argument("--min-records", type=int, default=0, help="exit non-zero when fewer positions were scored")
    s.set_defaults(fn=cmd_score)

    d = sub.add_parser("dense-check", help="dense float32 KLD, the oracle for the sparse bound")
    d.add_argument("ref")
    d.add_argument("cand")
    d.add_argument("--n-vocab", type=int, required=True)
    d.add_argument("--limit", type=int, default=0)
    d.set_defaults(fn=cmd_dense_check)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
