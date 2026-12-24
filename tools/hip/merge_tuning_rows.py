#!/usr/bin/env python3
"""tools/hip/merge_tuning_rows.py - merge freshly tuned hipBLASLt rows (tune_hipblaslt --tuning-out) into a
shipped calibration table.  The key is (dtype, n, k, ldy, t_bucket) - the TuningTable loader rejects
duplicates, so an existing key keeps its existing row (idempotent re-merges).  Usage:
    merge_tuning_rows.py <table.txt> <new-rows.txt> [<new-rows.txt> ...]"""
import sys

def rows(path):
    out = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("STRATA_HIPBLASLT_TUNING_V1"):
                continue
            out.append(s.split())
    return out

def main():
    table_path, new_paths = sys.argv[1], sys.argv[2:]
    with open(table_path) as f:
        text = f.read()
    if not text.endswith("\n"):
        text += "\n"
    header, _ = text.split("\n", 1)[0], None
    magic_line = next(l for l in text.splitlines() if l.startswith("STRATA_HIPBLASLT_TUNING_V1"))
    seen = {" ".join(r) for r in rows(table_path)}
    keys = {tuple(r[:5]) for r in rows(table_path)}
    added = 0
    chunk = []
    for p in new_paths:
        arch, version = None, None
        with open(p) as f:
            for l in f:
                if l.startswith("STRATA_HIPBLASLT_TUNING_V1"):
                    _, arch, version = l.split()
        if arch != magic_line.split()[1] or version != magic_line.split()[2]:
            sys.exit(f"{p}: header {arch}/{version} != table {magic_line.split()[1]}/{magic_line.split()[2]}")
        for r in rows(p):
            if len(r) != 6:
                sys.exit(f"{p}: bad row: {r}")
            key = tuple(r[:5])
            row = " ".join(r)
            if row in seen or key in keys:
                continue
            seen.add(row)
            keys.add(key)
            chunk.append(row)
            added += 1
    if chunk:
        text += "# halo-opt-6a (merge_tuning_rows.py): dense prefill shapes tuned at T=128..16384\n"
        text += "\n".join(chunk) + "\n"
        with open(table_path, "w") as f:
            f.write(text)
    print(f"merged: {added} new rows into {table_path} ({len(seen)} total)")

if __name__ == "__main__":
    main()
