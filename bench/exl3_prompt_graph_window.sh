#!/usr/bin/env bash
# bench/exl3_prompt_graph_window.sh - node2 window script for EXL3 prompt/graph/placement (card 0405f2) and the
# W3 integration device gate (card 6f3272).
#
# Phase A (host-only; runnable in any scheduled node2 window): compiles/runs the host unit tests, the 8 planted
# negative controls (each MUST exit non-zero), the synthetic plan/preflight benchmark, and the W3 host
# integration test (canonical tiny pack -> loader -> v8 resolve -> CPU prompt path vs reference; no GPU/weights).
# Phase B (device; --require-device): compiles and runs the bounded synthetic HIP integration gate
# (tests/hip/exl3_w3_integration_gate.cu --stage all) on gfx1151: tiny 128x128 canonical pack + mixed-rate v8
# 2-expert subset through loader -> resolve -> Wave32 dequant-once FP16 -> GEMM/swiglu -> HIP graph capture ->
# Wave32 gemv parity -> fail-closed refusals.  Fails closed (non-zero) if hipcc/device is unavailable or any gate
# fails; never claims a device pass without running the binary.
#
# Scheduled wrapper (per PREREG docs/EXL3_W3_INTEGRATION.md; node2 execution ONLY after orchestrator GO):
#   python3 ~/house/jigs/node2-run.py --mode bench --max-jobs 4 --timeout 1800 -- \
#     python3 ~/house/jigs/gpu_gate.py --gate exl3-w3 --phase gate --out ~/scratch/house/node2-gpu-gates -- \
#       bash <worktree>/bench/exl3_prompt_graph_window.sh --go --require-device --out <receipt-dir>
# The phaserunner tools/exl3_w3_integration_prereg.py wraps build / tiny-parity / subset / gate individually.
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
    -h|--help) sed -n '2,22p' "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-g++}"
CXXFLAGS=(-std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I"$ROOT/include")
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
  OUT="$HOME/scratch/unbiased-halo/w3-integration-gate/window-$(date -u +%Y%m%dT%H%M%SZ)"
fi

if [[ $DRY -eq 1 ]]; then
  echo "out=$OUT"
  echo "phaseA compile: $CXX ${CXXFLAGS[*]} tests/prefill/exl3_prompt_graph_test.cpp src/prefill/exl3_prompt.cpp"
  echo "phaseA integration: $CXX ${CXXFLAGS[*]} -Itests/prefill tests/prefill/exl3_w3_integration_test.cpp src/prefill/exl3_integration.cpp src/prefill/exl3_prompt.cpp src/core/exl3_loader.cpp src/core/exl3_pack.cpp"
  for n in "${NEGCTLS[@]}"; do echo "negctl: -D$n (expect rc != 0)"; done
  echo "bench: $CXX ${CXXFLAGS[*]} bench/exl3_prompt_plan_bench.cpp | timeout 60 ..."
  if [[ $REQUIRE_DEVICE -eq 1 ]]; then
    echo "phaseB device: hipcc --offload-arch=gfx1151 -O3 ... tests/hip/exl3_w3_integration_gate.cu src/kernels/exl3_wave32.cu src/kernels/exl3_dequant_f16.cu src/prefill/exl3_integration.cpp src/prefill/exl3_prompt.cpp src/core/exl3_loader.cpp src/core/exl3_pack.cpp -- --stage all"
  else
    echo "phaseB device: skipped (pass --require-device to run; fail-closed if toolchain/device unavailable)"
  fi
  exit 0
fi
if [[ $GO -ne 1 ]]; then
  echo "refuse: pass --go (or --dry-run) so this never runs by accident" >&2
  exit 2
fi

mkdir -p "$OUT"
exec > >(tee -a "$OUT/window.log") 2>&1
echo "card=0405f2+6f3272 phase=A host-only"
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

timeout --kill-after=5 180 "$CXX" "${CXXFLAGS[@]}" -I"$ROOT/tests/prefill" \
  "$ROOT/tests/prefill/exl3_w3_integration_test.cpp" "$ROOT/src/prefill/exl3_integration.cpp" \
  "$ROOT/src/prefill/exl3_prompt.cpp" "$ROOT/src/core/exl3_loader.cpp" "$ROOT/src/core/exl3_pack.cpp" \
  -o "$OUT/exl3_w3_integration_test"
timeout --kill-after=5 120 "$OUT/exl3_w3_integration_test" | tee "$OUT/w3_host_integration.txt"
test "${PIPESTATUS[0]}" -eq 0

if [[ $REQUIRE_DEVICE -eq 1 ]]; then
  ROCM="${ROCM_PATH:-$HOME/rocm/install}"
  HIPCC="${HIPCC:-}"
  if [[ -z "$HIPCC" ]]; then
    for cand in "$ROCM/bin/hipcc" /opt/rocm/bin/hipcc "$(command -v hipcc 2>/dev/null || true)"; do
      if [[ -n "$cand" && -x "$cand" ]]; then HIPCC="$cand"; break; fi
    done
  fi
  if [[ -z "$HIPCC" || ! -x "$HIPCC" ]]; then
    echo "DEVICE FAIL: hipcc unavailable (set HIPCC/ROCM_PATH); no device claim made" >&2
    exit 3
  fi
  echo "phase=B device host=$(hostname) hipcc=$HIPCC"
  DEV="$OUT/exl3_w3_integration_gate"
  timeout --kill-after=5 600 "$HIPCC" --offload-arch=gfx1151 -O3 -std=c++17 -ffp-contract=off \
    -Wno-unknown-pragmas -I"$ROOT/include" -I"$ROOT/include/strata/hip_compat" \
    -I"$ROOT/tests/prefill" -I"$ROOT/tests/kernels" \
    "$ROOT/tests/hip/exl3_w3_integration_gate.cu" \
    "$ROOT/src/kernels/exl3_wave32.cu" "$ROOT/src/kernels/exl3_dequant_f16.cu" \
    "$ROOT/src/prefill/exl3_integration.cpp" "$ROOT/src/prefill/exl3_prompt.cpp" \
    "$ROOT/src/core/exl3_loader.cpp" "$ROOT/src/core/exl3_pack.cpp" \
    -o "$DEV"
  timeout --kill-after=5 300 "$DEV" --stage tiny --work-dir "$OUT" --receipt "$OUT/w3_device_tiny.json" \
    | tee "$OUT/w3_device_tiny.log"
  test "${PIPESTATUS[0]}" -eq 0
  timeout --kill-after=5 300 "$DEV" --stage subset --work-dir "$OUT" --receipt "$OUT/w3_device_subset.json" \
    | tee "$OUT/w3_device_subset.log"
  test "${PIPESTATUS[0]}" -eq 0
  echo "device_phase=OK"
else
  echo "device_phase=SKIPPED(no --require-device; no device claim made)"
fi
sha256sum "$OUT/unit_normal.txt" "$OUT/plan_bench.jsonl" "$OUT/w3_host_integration.txt" | tee "$OUT/receipt.sha256"
if [[ $REQUIRE_DEVICE -eq 1 ]]; then
  sha256sum "$OUT/w3_device_tiny.json" "$OUT/w3_device_subset.json" | tee -a "$OUT/receipt.sha256"
fi
echo "phase_a=OK out=$OUT"
