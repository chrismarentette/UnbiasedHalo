#!/usr/bin/env python3
"""Jig verifier: do src/poly/sparse_logits.hpp (C++) and tools/kld_bench.py (Python) write the SAME STPK bytes?

    run_jig.py --verifier tools/check_stpk_parity.py --target <repo> --neg-control <mirrored repo>

This container is the instrument the A/B comparison is scored with, so a silent layout drift is the worst failure
it could carry: KL divergence is a ratio of two distributions read out of two files, and if one side's `pos` were
read as 64 bits where the other wrote 32, every record would still "parse" - it would just score a different row,
and the number that came out would be wrong in a way nothing downstream can see.

So the check is byte equality, not value equality.  It writes three fixed records with the C++ SparseWriter,
writes the same three logical records with the Python write_stpk(), and requires the files to be identical.  Then
it reads each file with the *other* implementation and requires the parsed header and records to agree - which is
the direction the harness actually uses: a trace produced by one engine, scored by code descended from the other.

`FAIL: <invariant>` is a real drift.  `SETUP ERROR:` (exit 3) is a tree that will not compile or a file that is
missing, which the jig must never accept as a kill.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

TOP_K = 4
N_VOCAB = 1024
POS0 = 7
N_RECORDS = 3
IDS = [1001, 42, 999999, -1]                    # not round numbers: a field-order swap has to change the bytes
LOGPS = [-0.5, -1.25, -3.0, None]               # None = -inf, the padding slot both sides write

CPP = r"""
#include "poly/sparse_logits.hpp"
#include <cstdio>
#include <limits>
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    try {
        strata::poly::SparseWriter w;
        w.open(argv[1], %d, %d, %dULL);
        const int ids[%d] = {%s};
        for (uint32_t r = 0; r < %d; ++r) {
            strata::poly::SparseRecord rec;
            rec.pos = %d + r;
            rec.token_id = 70 + (int) r;
            rec.target_token_id = 71 + (int) r;
            rec.target_logp = -0.5f - (float) r;
            rec.logsumexp = -0.25f;
            rec.tail_mass = 0.125f;
            rec.topk_ids.assign(ids, ids + %d);
            rec.topk_logps = {-0.5f, -1.25f, -3.0f, -std::numeric_limits<float>::infinity()};
            w.write(rec);
        }
        w.close();
        strata::poly::SparseReader rd;
        rd.open(argv[1]);
        strata::poly::SparseRecord rec;
        unsigned long long n = 0;
        while (rd.read_next(rec)) ++n;
        std::printf("cpp n=%%llu top_k=%%u header_bytes=%%u record_bytes=%%u\n", n,
                    rd.header().top_k, rd.header().header_bytes, rd.header().record_bytes);
    } catch (const std::exception& e) {
        std::printf("CPP ERROR: %%s\n", e.what());
        return 1;
    }
    return 0;
}
"""


def fail(msg: str) -> int:
    print(f"FAIL: {msg}")
    return 1


def setup(msg: str) -> int:
    print(f"SETUP ERROR: {msg}")
    return 3


def load_python(root: pathlib.Path):
    tools = root / "tools/kld_bench.py"
    if not tools.is_file():
        raise FileNotFoundError(f"no {tools}")
    spec = importlib.util.spec_from_file_location("kb_under_test", tools)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot build an import spec for {tools}")
    kb = importlib.util.module_from_spec(spec)
    # register before exec: a @dataclass resolves its own module out of sys.modules while the class is built
    sys.modules[spec.name] = kb
    spec.loader.exec_module(kb)
    return kb


def py_records(kb):
    out = []
    ids = np.array(IDS, dtype=np.int64)
    lps = np.array([v if v is not None else -np.inf for v in LOGPS], dtype=np.float64)
    ids_p, lps_p = kb._pad(ids, lps, TOP_K)
    for r in range(N_RECORDS):
        out.append(kb.StpkRecord(pos=POS0 + r, token_id=70 + r, target_token_id=71 + r,
                                 target_logp=-0.5 - r, logsumexp=-0.25, tail_mass=0.125,
                                 topk_ids=ids_p, topk_logps=lps_p))
    return out


def main(argv) -> int:
    if len(argv) != 2:
        return setup("usage: check_stpk_parity.py <repo-root>")
    root = pathlib.Path(argv[1]).resolve()
    hdr = root / "src/poly/sparse_logits.hpp"
    if not hdr.is_file():
        return setup(f"{root} has no src/poly/sparse_logits.hpp")
    cpp = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cpp:
        return setup("no C++ compiler on PATH")
    try:
        kb = load_python(root)
    except (OSError, FileNotFoundError, ImportError) as e:
        return setup(f"cannot load the Python side of the container ({e})")

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        src = d / "w.cpp"
        # the template's own printf specifiers are escaped as %%; these eight slots are filled in order
        src.write_text(CPP % (TOP_K, N_VOCAB, POS0, TOP_K, ", ".join(str(i) for i in IDS), N_RECORDS, POS0, TOP_K),
                       encoding="utf-8")
        exe = d / "w"
        c = subprocess.run([cpp, "-std=c++20", f"-I{root / 'src'}", str(src), "-o", str(exe)],
                           capture_output=True, text=True)
        if c.returncode != 0:
            return setup(f"the tree's sparse_logits.hpp does not compile: {c.stderr.strip()[:400]}")

        cpp_file, py_file = d / "cpp.stpk", d / "py.stpk"
        r = subprocess.run([str(exe), str(cpp_file)], capture_output=True, text=True)
        if r.returncode != 0 or "CPP ERROR" in r.stdout:
            return setup(f"the C++ writer/reader failed: {(r.stdout + r.stderr).strip()[:400]}")
        try:
            kb.write_stpk(py_file, py_records(kb), n_vocab=N_VOCAB, top_k=TOP_K, eval_start_pos=POS0)
        except (ValueError, OSError) as e:
            return setup(f"the Python writer failed ({e})")

        cb, pb = cpp_file.read_bytes(), py_file.read_bytes()
        if cb != pb:
            at = next((i for i in range(min(len(cb), len(pb))) if cb[i] != pb[i]), min(len(cb), len(pb)))
            return fail("the C++ and Python STPK encodings are not the same bytes: they first differ at offset "
                        f"{at} of {len(cb)} vs {len(pb)} ({cb[max(0, at - 4):at + 4].hex()} vs "
                        f"{pb[max(0, at - 4):at + 4].hex()}); {r.stdout.strip()}")

        hdr_c, it_c = kb.iter_stpk(cpp_file)
        got = [(x.pos, x.token_id, x.target_token_id, x.target_logp, list(x.topk_ids)) for x in it_c]
        it_c.close()
        hdr_p, it_p = kb.iter_stpk(py_file)
        want = [(x.pos, x.token_id, x.target_token_id, x.target_logp, list(x.topk_ids)) for x in it_p]
        it_p.close()
        if got != want:
            return fail(f"the Python reader does not reproduce the C++ writer's records: {got} != {want}")
        if [g[0] for g in got] != [POS0 + i for i in range(N_RECORDS)]:
            return fail(f"the positions read back are not the positions written: {[g[0] for g in got]}")
        if (hdr_c.top_k, hdr_c.n_vocab, hdr_c.n_records) != (hdr_p.top_k, hdr_p.n_vocab, hdr_p.n_records):
            return fail(f"the two writers disagree on the header: {hdr_c} != {hdr_p}")
        if f"n={N_RECORDS}" not in r.stdout:
            return fail(f"the C++ reader did not count what the C++ writer wrote: {r.stdout.strip()}")
        print(f"PASS: {len(cb)} identical bytes both ways ({N_RECORDS} records, top_k={TOP_K}, header "
              f"{hdr_c.header_bytes} B, record {hdr_c.record_bytes} B, read back by the other implementation)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
