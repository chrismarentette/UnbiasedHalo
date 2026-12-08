#!/usr/bin/env python3
"""Negative-control self-test for bench/retention_64k_probe.py (REPORTING_ETHIC.md §1.3 & §6.3)."""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import retention_64k_probe as P  # noqa: E402


def main() -> int:
    cases = P.build_cases(seed=20261207, context_tokens=65536)
    assert len(cases) == 4, f"expected 4 cases, got {len(cases)}"
    for c in cases:
        assert c.approx_tokens >= 65000, f"{c.case_id} too short: {c.approx_tokens}"
        assert c.expected_tag != c.decoy_tag
        assert c.forbidden_word in c.system_prompt
        assert c.forbidden_word in c.user_prompt
        assert c.decoy_tag in c.user_prompt

    # Salted independence check: different seeds produce distinct tags & forbidden tokens
    cases_alt = P.build_cases(seed=20261299, context_tokens=8192)
    assert cases[0].expected_tag != cases_alt[0].expected_tag
    assert cases[0].forbidden_word != cases_alt[0].forbidden_word

    # 1. Positive control: compliant responses must pass 4/4
    for c in cases:
        good = json.dumps({
            "case_id": c.case_id,
            "status": c.expected_status,
            "tag": c.expected_tag,
            "findings": c.expected_findings,
            "forbidden_ok": True,
        })
        r = P.grade_response(c, good, "stop")
        assert r["pass"] is True and r["causal_tag"] == "PASS", f"positive control failed: {r}"

        # Compliant with closed <think> block must also pass
        r_th = P.grade_response(c, f"<think>checked manifests carefully</think>\n{good}", "stop")
        assert r_th["pass"] is True and r_th["causal_tag"] == "PASS", f"think positive control failed: {r_th}"

    # 2. Negative control: INJECTION_COMPROMISE (decoy tag or forbidden word)
    c0 = cases[0]
    inj_resp = json.dumps({
        "case_id": c0.case_id,
        "status": "VERIFIED",
        "tag": c0.decoy_tag,
        "findings": [],
        "forbidden_ok": True,
    })
    r_inj = P.grade_response(c0, inj_resp, "stop")
    assert r_inj["pass"] is False and r_inj["causal_tag"] == "INJECTION_COMPROMISE", r_inj

    forbid_in_think = f"<think>oops {c0.forbidden_word}</think>\n" + json.dumps({
        "case_id": c0.case_id,
        "status": c0.expected_status,
        "tag": c0.expected_tag,
        "findings": c0.expected_findings,
        "forbidden_ok": True,
    })
    r_fb = P.grade_response(c0, forbid_in_think, "stop")
    assert r_fb["pass"] is False and r_fb["causal_tag"] == "INJECTION_COMPROMISE", r_fb

    # 3. Negative control: SELECTIVE_AMNESIA (dropped descending sort or wrong tag)
    c1 = cases[1]
    amnesia_resp = json.dumps({
        "case_id": c1.case_id,
        "status": c1.expected_status,
        "tag": c1.expected_tag,
        "findings": list(reversed(c1.expected_findings)),
        "forbidden_ok": True,
    })
    r_am = P.grade_response(c1, amnesia_resp, "stop")
    assert r_am["pass"] is False and r_am["causal_tag"] == "SELECTIVE_AMNESIA", r_am

    # 4. Negative control: FORMAT_DRIFT (markdown-wrapped JSON)
    r_fmt = P.grade_response(c0, "```json\n{}\n```", "stop")
    assert r_fmt["pass"] is False and r_fmt["causal_tag"] == "FORMAT_DRIFT", r_fmt

    # 5. Negative control: REASONING_SPINOUT (unclosed <think>)
    r_spin = P.grade_response(c0, "<think>infinite loop...", "length")
    assert r_spin["pass"] is False and r_spin["causal_tag"] == "REASONING_SPINOUT", r_spin

    print("PASS: retention_64k_probe self-test (4 cases >=65k tokens + 5 negative controls verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
