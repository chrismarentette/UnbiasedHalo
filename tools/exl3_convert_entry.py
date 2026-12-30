#!/usr/bin/env python3
"""Entrypoint for the installed ExLlamaV3 v1.7.6 quantizer (same body as upstream convert.py).

Using the installed package's `exllamav3.conversion.convert_model` avoids importing the source tree's unbuilt
`exllamav3` package when the compiled extension lives in the isolated node2 ROCm10 venv.  Invoked by
tools/exl3_quant_pipeline.py quantize with the venv Python.
"""
from __future__ import annotations

import sys


def main() -> int:
    from exllamav3.conversion.convert_model import parser, main as convert_main, prepare
    args = parser.parse_args()
    in_args, job_state, ok, err = prepare(args)
    if not ok:
        print(f" !! Error: {err}")
        return 1
    convert_main(in_args, job_state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
