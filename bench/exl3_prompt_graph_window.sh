#!/usr/bin/env bash
# bench/exl3_prompt_graph_window.sh - node2 window script for card 0405f2 (workstream e):
# EXL3 prompt/fp16-dequant path + graph capture/node guard + v8 placement/peer-refusal policy.
#
# Phase A (host-only; runnable in any scheduled node2 window): compiles/runs the host unit tests, the
# planted negative controls (each MUST exit non-zero), and the synthetic plan/preflight benchmark.  No
# model/weights, no GPU kernels, no installs, no downloads.
# Phase B (device): gated on the kernel/loader workstreams having landed their Exl3PromptHooks and v8
# loader integration; this script refuses to pretend a device bench happened (--require-device fails closed
# with BLOCK until those symbols exist).  Scheduled Phase B wrapper (per PREREG):
#   python3 ~/house/jigs/node2-run.py --mode bench --max-jobs 4 --timeout 1800 -- \
#     python3 ~/house/jigs/gpu_gate.py --gate 0405f2 --phase prompt-graph-e \
#       --out ~/scratch/house/node2-gpu-gates -- \
#       bash ~/work/wt/unbiased-halo/0405f2-exl3-prompt/bench/exl3_prompt_graph_window.sh \
#         --go --require-device --out ~/scratch/unbiased-halo/0405f2-exl3-prompt/window-<utc>
set -euo pipefail

GO=0
DRY=0
REQUIRE_DEVICE=0
OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --go) GO=1; shift;;
    --dry-run) DRY=1; shift;;
    --require-device) REQUIRE_DEVICE=1; shift;;
    --out) OUT="${2:-}"; shift 2;;
    -h|--help) sed -n '2,15p' "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-g++}"
CXXFLAGS=(-std=c++17 -O2 -Wall -Wextra -I"$ROOT/include")
NEGCTLS=(
  STRATA_NEGCTL_EXL3_LAYOUT_IGNORE_UNIFORM
  STRATA_NEGCTL_EXL3_PEER_ALLOW_V8
  STRATA_NEGCTL_EXL3_PLACEMENT_SLOT_OVERLAP
  STRATA_NEGCTL_EXL3_PLACEMENT_HOOK_SKIP
  STRATA_NEGCTL_EXL3_PROMPT_BAD_LAYOUT
  STRATA_NEGCTL_EXL3_PROMPT_DEQUANT_PER_ROW
  STRATA_NEGCTL_EXL3_GRAPH_ALLOW_HOST_PREP
  STRATA_NEGCTL_EXL3_GRAPH_NODE_CAP=1
)

if [[ -z "$OUT" ]]; then
  OUT="$HOME/scratch/unbiased-halo/0405f2-exl3-prompt/window-$(date -u +%Y%m%dT%H%M%SZ)"
fi

if [[ $DRY -eq 1 ]]; then
  echo "out=$OUT"
  echo "compile: $CXX ${CXXFLAGS[*]} tests/prefill/exl3_prompt_graph_test.cpp src/prefill/exl3_prompt.cpp"
  for n in "${NEGCTLS[@]}"; do echo "negctl: -D$n (expect rc != 0)"; done
  echo "bench: $CXX ${CXXFLAGS[*]} bench/exl3_prompt_plan_bench.cpp | timeout 60 ..."
  exit 0
fi
if [[ $GO -ne 1 ]]; then
  echo "refuse: pass --go (or --dry-run) so this never runs by accident" >&2
  exit 2
fi

mkdir -p "$OUT"
exec > >(tee -a "$OUT/window.log") 2>&1
echo "card=0405f2-exl3-prompt phase=A host-only"
echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) git=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ -r /proc/pressure/memory ]]; then echo "memory_pressure:"; cat /proc/pressure/memory; fi

timeout --kill-after=5 120 "$CXX" "${CXXFLAGS[@]}" \
  "$ROOT/tests/prefill/exl3_prompt_graph_test.cpp" "$ROOT/src/prefill/exl3_prompt.cpp" \
  -o "$OUT/exl3_prompt_graph_test"
timeout --kill-after=5 60 "$OUT/exl3_prompt_graph_test" | tee "$OUT/unit_normal.txt"
test "${PIPESTATUS[0]}" -eq 0

for neg in "${NEGCTLS[@]}"; do
  bin="$OUT/exl3_neg_${neg//[^A-Za-z0-9]/_}"
  timeout --kill-after=5 120 "$CXX" "${CXXFLAGS[@]}" "-D$neg" \
    "$ROOT/tests/prefill/exl3_prompt_graph_test.cpp" "$ROOT/src/prefill/exl3_prompt.cpp" \
    -o "$bin"
  set +e
  timeout --kill-after=5 60 "$bin" >"$bin.out" 2>"$bin.err"
  rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    echo "NEGCTL FAIL: -D$neg exited 0 (must fail closed)" >&2
    exit 1
  fi
  echo "negctl ok: -D$neg rc=$rc first=$(head -1 "$bin.err" 2>/dev/null || true)"
done

timeout --kill-after=5 120 "$CXX" "${CXXFLAGS[@]}" \
  "$ROOT/bench/exl3_prompt_plan_bench.cpp" -o "$OUT/exl3_prompt_plan_bench"
timeout --kill-after=5 60 "$OUT/exl3_prompt_plan_bench" | tee "$OUT/plan_bench.jsonl"

if [[ $REQUIRE_DEVICE -eq 1 ]]; then
  echo "BLOCK: device phase requires merged kernel/loader hooks (dequant_expert_f16, v8 resolve_expert, prefill call site); no device claim made" >&2
  echo "BLOCK wrapper: python3 ~/house/jigs/node2-run.py --mode bench --max-jobs 4 --timeout 1800 -- python3 ~/house/jigs/gpu_gate.py --gate 0405f2 --phase prompt-graph-e --out ~/scratch/house/node2-gpu-gates -- bash $0 --go --require-device --out $OUT" >&2
  exit 3
else
  echo "device_phase=BLOCKED(needs kernel/loader workstreams merged; no device build/bench run)"
fi
sha256sum "$OUT/unit_normal.txt" "$OUT/plan_bench.jsonl" | tee "$OUT/receipt.sha256"
echo "phase_a=OK out=$OUT"
