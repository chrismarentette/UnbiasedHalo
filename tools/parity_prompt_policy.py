#!/usr/bin/env python3
"""Prompt-alignment policy for raw-text parity between `strata-poly` and `llama-server`.

Measured on Gemma-4-26B-A4B (2026-12-30 diagnostics): `llama-server`'s raw `/completion` path prepends the BOS token
(id 100 for Gemma-4) to a text prompt, while the `strata-poly` raw-text frontend starts at the first content token.
Comparing generated tokens from those two runs compares different prompt sequences, not two engines.

Preferred policies, in order:

1. Chat-template prompts: POST `/v1/chat/completions` on both sides with the same template arguments
   (`chat_template_kwargs: {"enable_thinking": false}` for Gemma-4), as the vision gate does.
2. Explicit prompt token ids: tokenize once and pass identical ids to both engines with the same BOS policy.  Check
   `compare_prompt_tokens(poly_ids, llama_ids)` before comparing any output; a BOS-prefix difference is a harness
   failure, never an engine difference.

CLI: parity_prompt_policy.py A.ids B.ids
     parity_prompt_policy.py --selftest
Ids are whitespace- or comma-separated integers (files or literal strings).
"""
from __future__ import annotations

import argparse
import json
import sys

GEMMA4_BOS_ID = 100

PREFERRED_POLICIES = (
    "chat-template: /v1/chat/completions on both engines with identical chat_template_kwargs "
    "(Gemma-4: enable_thinking=false)",
    "explicit-ids: identical prompt token ids and BOS policy on both engines; verify compare_prompt_tokens() ok first",
)


def parse_ids(text: str) -> list[int]:
    text = text.strip()
    if not text:
        return []
    return [int(x) for x in text.replace(",", " ").split()]


def read_ids(arg: str) -> list[int]:
    """A file when the argument names one, otherwise a comma/space-separated literal id list."""
    try:
        with open(arg, encoding="utf-8") as f:
            return parse_ids(f.read())
    except OSError:
        return parse_ids(arg)


def compare_prompt_tokens(poly_ids: list[int], llama_ids: list[int], bos_id: int = GEMMA4_BOS_ID) -> dict:
    """Compare the prompt token sequences actually fed to the two engines.

    `ok` is True only for an exact id match.  `bos_mismatch` identifies the llama-server BOS-prefix artefact so a
    caller can fail loudly instead of scoring outputs from different prompts.
    """
    poly_ids, llama_ids = list(poly_ids), list(llama_ids)
    n = min(len(poly_ids), len(llama_ids))
    first_diff = next((i for i in range(n) if poly_ids[i] != llama_ids[i]), n)
    same_prefix = first_diff == n
    llama_has_extra_bos = len(llama_ids) == len(poly_ids) + 1 and llama_ids[:1] == [bos_id] and \
        llama_ids[1:] == poly_ids
    poly_has_extra_bos = len(poly_ids) == len(llama_ids) + 1 and poly_ids[:1] == [bos_id] and \
        poly_ids[1:] == llama_ids
    ok = poly_ids == llama_ids
    if ok:
        diagnosis = "identical prompt token ids"
    elif llama_has_extra_bos:
        diagnosis = (f"llama prompt prepends BOS {bos_id}; poly prompt equals llama prompt without it "
                     "(raw /completion BOS policy mismatch)")
    elif poly_has_extra_bos:
        diagnosis = f"poly prompt prepends BOS {bos_id}; llama prompt equals poly prompt without it"
    else:
        diagnosis = "prompt token ids differ"
    return {
        "ok": ok,
        "bos_mismatch": llama_has_extra_bos or poly_has_extra_bos,
        "poly_len": len(poly_ids),
        "llama_len": len(llama_ids),
        "first_diff": None if ok else first_diff,
        "diagnosis": diagnosis,
    }


def selftest() -> int:
    checks = 0

    def check(cond: bool, what: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(what)

    ids = [45518, 107, 101, 50429, 106]
    r = compare_prompt_tokens(ids, ids)
    check(r["ok"] and not r["bos_mismatch"], "identical ids pass")
    r = compare_prompt_tokens(ids, [GEMMA4_BOS_ID] + ids)
    check(not r["ok"] and r["bos_mismatch"], "llama BOS prefix detected")
    check("BOS 100" in r["diagnosis"], "BOS diagnosis names the token")
    r = compare_prompt_tokens([GEMMA4_BOS_ID] + ids, ids)
    check(not r["ok"] and r["bos_mismatch"], "poly BOS prefix detected")
    r = compare_prompt_tokens([1, 2, 3], [1, 9, 3])
    check(not r["ok"] and not r["bos_mismatch"] and r["first_diff"] == 1, "content mismatch reported")
    r = compare_prompt_tokens([1, 2], [1, 2, 3])
    check(not r["ok"] and not r["bos_mismatch"] and r["poly_len"] == 2 and r["llama_len"] == 3, "length mismatch")
    print(f"parity_prompt_policy selftest: {checks} checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("poly", nargs="?", help="poly prompt ids (file or literal list)")
    ap.add_argument("llama", nargs="?", help="llama prompt ids (file or literal list)")
    ap.add_argument("--selftest", action="store_true", help="run built-in checks and exit")
    ap.add_argument("--bos-id", type=int, default=GEMMA4_BOS_ID)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.poly is None or args.llama is None:
        ap.error("give two id lists or --selftest")
    result = compare_prompt_tokens(read_ids(args.poly), read_ids(args.llama), bos_id=args.bos_id)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
