#!/usr/bin/env bash
# run_exl3_w1.sh — W1 node2 exclusive-window driver for LFM3 EXL3 bootstrap (card dc1438).
#
# Runs ONLY inside an approved node2-exclusive-window.py window. Every phase is
# wrapped as: node2-run.py --mode bench --allow-loaded ... -- gpu_gate.py
# --gate exl3-m1 --phase <phase> --out ~/scratch/house/node2-gpu-gates -- <cmd>.
# Phases: install-smoke, preflight, quant-k4, quant-k3-optional, score-ref,
#         score-exl3-4, score-exl3-3, score-reload, gate.
#
# Usage:
#   bash scripts/run_exl3_w1.sh --dry-run   # print resolved phase commands; no node2 contact
#   bash scripts/run_exl3_w1.sh             # execute on node2 inside exclusive window
#
# Paths default to the staged node2 layout; override with EXL3_* env vars.
set -euo pipefail

EXL3_SCRATCH="${EXL3_SCRATCH:-/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant}"
EXL3_CODE="${EXL3_CODE:-$EXL3_SCRATCH/code}"
EXL3_PY="${EXL3_PY:-/home/ctmar/venvs/exl3-rocm10/bin/python}"
EXL3_RECEIPTS="${EXL3_RECEIPTS:-$EXL3_SCRATCH/receipts}"
EXL3_VERIFY="${EXL3_VERIFY:-/home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/verify_exl3_env.py}"
EXL3_VERIFY_OUT="${EXL3_VERIFY_OUT:-/home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/W1_VERIFY_SMOKE.json}"
EXL3_HF_DIR="${EXL3_HF_DIR:-$EXL3_SCRATCH/hf_lfm3_bf16}"
EXL3_GGUF="${EXL3_GGUF:-/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf}"
EXL3_EXL_SRC="${EXL3_EXL_SRC:-$EXL3_SCRATCH/exllamav3-src}"
EXL3_RULER="${EXL3_RULER:-$EXL3_CODE/data/quant_quality/v1_lfm3/set.ids.json}"
EXL3_SOURCE_SET="${EXL3_SOURCE_SET:-$EXL3_CODE/data/quant_quality/v1}"
EXL3_PROBE="${EXL3_PROBE:-$EXL3_SCRATCH/probe.json}"
EXL3_HF_VALIDATE="${EXL3_HF_VALIDATE:-$EXL3_SCRATCH/hf_validate.json}"
EXL3_G0C="${EXL3_G0C:-$EXL3_SCRATCH/g0c.json}"
NODE2_RUN="${EXL3_NODE2_RUN:-/home/ctmar/house/jigs/node2-run.py}"
GPU_GATE="${EXL3_GPU_GATE:-/home/ctmar/house/jigs/gpu_gate.py}"
GATE="${EXL3_GATE:-exl3-m1}"
GATE_OUT="${EXL3_GATE_OUT:-/home/ctmar/scratch/house/node2-gpu-gates}"
MIN_AVAIL_GIB="${EXL3_MIN_AVAIL_GIB:-80}"
MAX_JOBS="${EXL3_MAX_JOBS:-4}"
STEP_TIMEOUT_S="${EXL3_STEP_TIMEOUT_S:-900}"
WITH_LADDER="${EXL3_WITH_LADDER:-1}"
DRY_RUN=0

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

check_pressure() {
  local avg10
  avg10=$(awk '/^some /{for(i=1;i<=NF;i++) if($i ~ /^avg10=/){sub("avg10=","",$i); print $i}}' /proc/pressure/memory 2>/dev/null || echo 0)
  if awk -v v="$avg10" 'BEGIN{exit !(v > 5.0)}'; then
    echo "ABORT: /proc/pressure/memory avg10=$avg10 > 5" >&2
    exit 97
  fi
}

# run_phase <phase> <command...>
run_phase() {
  local phase="$1"; shift
  local cmd=(
    python3 "$NODE2_RUN" --mode bench --allow-loaded --min-avail-gib "$MIN_AVAIL_GIB"
    --max-jobs "$MAX_JOBS" --timeout "$STEP_TIMEOUT_S" --
    python3 "$GPU_GATE" --gate "$GATE" --phase "$phase" --out "$GATE_OUT" --
    env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM
        -u PYTHONPATH -u PYTHONHOME "$@"
  )
  if [ "$DRY_RUN" -eq 1 ]; then
    printf 'DRY-RUN phase=%s cmd=' "$phase"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi
  check_pressure
  "${cmd[@]}"
}

if [ "$DRY_RUN" -ne 1 ]; then
  for p in "$NODE2_RUN" "$GPU_GATE" "$EXL3_VERIFY" "$EXL3_CODE/tools/exl3_quant_pipeline.py" "$EXL3_CODE/tools/exl3_score.py" "$EXL3_CODE/tools/exl3_convert_entry.py"; do
    [ -f "$p" ] || { echo "ERROR: required staged file missing: $p" >&2; exit 1; }
  done
  [ -x "$EXL3_PY" ] || { echo "ERROR: venv python missing/not executable: $EXL3_PY" >&2; exit 1; }
  mkdir -p "$EXL3_RECEIPTS" "$EXL3_SCRATCH/scores" "$(dirname "$EXL3_VERIFY_OUT")"
  echo "== W1 EXL3 driver: scratch=$EXL3_SCRATCH gate=$GATE out=$GATE_OUT"
fi

PIPELINE="$EXL3_CODE/tools/exl3_quant_pipeline.py"
SCORE="$EXL3_CODE/tools/exl3_score.py"
CONVERT="$EXL3_CODE/tools/exl3_convert_entry.py"
OUT4="$EXL3_SCRATCH/exl3_4.0bpw"
WORK4="$EXL3_SCRATCH/work_exl3_4.0bpw"
OUT3="$EXL3_SCRATCH/exl3_3.0bpw"
WORK3="$EXL3_SCRATCH/work_exl3_3.0bpw"
SCORES="$EXL3_SCRATCH/scores"

# 0) install-smoke: fail-closed isolated ROCm10 venv smoke (clean env; gfx1151 wave32 + exllamav3 precompiled ext + :8086 guard)
run_phase install-smoke "$EXL3_PY" "$EXL3_VERIFY" \
  --expected-gfx gfx1151 --expected-torch 2.13.0+rocm10.0.0 --expected-rocm 10.0.0 \
  --check-8086 --json-out "$EXL3_VERIFY_OUT"

# 1) preflight: G0/G0b/G0c + pinned venv smoke + host guards
run_phase preflight "$EXL3_PY" "$PIPELINE" preflight \
  --gguf "$EXL3_GGUF" --hf-dir "$EXL3_HF_DIR" --ruler "$EXL3_RULER" \
  --source-set "$EXL3_SOURCE_SET" --exllamav3-dir "$EXL3_EXL_SRC" \
  --venv-python "$EXL3_PY" --host-guard --min-avail-gib "$MIN_AVAIL_GIB" \
  --scratch-dir "$EXL3_SCRATCH" --out "$EXL3_RECEIPTS/preflight.json" \
  --probe-json "$EXL3_PROBE" --hf-validate-json "$EXL3_HF_VALIDATE" --g0c-report "$EXL3_G0C"

# 2) quantize 4.0 bpw primary (K=4, mul1, head_bits=6, embed_bits=16)
run_phase quant-k4 "$EXL3_PY" "$PIPELINE" quantize \
  --python "$EXL3_PY" --convert-py "$CONVERT" \
  --hf-dir "$EXL3_HF_DIR" --out-dir "$OUT4" --work-dir "$WORK4" \
  --bits 4.0 --head-bits 6 --embed-bits 16 --codebook mul1 \
  --receipt "$EXL3_RECEIPTS/quant4.json"

if [ "$WITH_LADDER" = "1" ]; then
  # 2b) optional 3.0 bpw ladder (K=3, same flags)
  run_phase quant-k3-optional "$EXL3_PY" "$PIPELINE" quantize \
    --python "$EXL3_PY" --convert-py "$CONVERT" \
    --hf-dir "$EXL3_HF_DIR" --out-dir "$OUT3" --work-dir "$WORK3" \
    --bits 3.0 --head-bits 6 --embed-bits 16 --codebook mul1 \
    --receipt "$EXL3_RECEIPTS/quant3.json"
fi

# 3) score frozen ruler: ref (BF16 HF), exl3_4, optional exl3_3, exl3_4 reload probe subset
run_phase score-ref "$EXL3_PY" "$PIPELINE" score \
  --python "$EXL3_PY" --scorer "$SCORE" \
  --model-dir "$EXL3_HF_DIR" --ids "$EXL3_RULER" \
  --out "$SCORES/ref.tsv" --greedy-out "$SCORES/greedy_ref.json" \
  --receipt "$EXL3_RECEIPTS/score_ref.json"

run_phase score-exl3-4 "$EXL3_PY" "$PIPELINE" score \
  --python "$EXL3_PY" --scorer "$SCORE" \
  --model-dir "$OUT4" --ids "$EXL3_RULER" \
  --out "$SCORES/exl3_4.tsv" --greedy-out "$SCORES/greedy_exl3_4.json" \
  --receipt "$EXL3_RECEIPTS/score_exl3_4.json"

if [ "$WITH_LADDER" = "1" ]; then
  run_phase score-exl3-3 "$EXL3_PY" "$PIPELINE" score \
    --python "$EXL3_PY" --scorer "$SCORE" \
    --model-dir "$OUT3" --ids "$EXL3_RULER" \
    --out "$SCORES/exl3_3.tsv" --receipt "$EXL3_RECEIPTS/score_exl3_3.json"
fi

run_phase score-reload "$EXL3_PY" "$PIPELINE" score \
  --python "$EXL3_PY" --scorer "$SCORE" \
  --model-dir "$OUT4" --ids "$EXL3_RULER" --limit-positions 100 \
  --out "$SCORES/exl3_4_reload.tsv" --receipt "$EXL3_RECEIPTS/score_reload.json"

# 4) gate
GATE_ARGS=(
  --preflight "$EXL3_RECEIPTS/preflight.json" --quant4 "$EXL3_RECEIPTS/quant4.json"
  --score-ref "$EXL3_RECEIPTS/score_ref.json" --score-exl3-4 "$EXL3_RECEIPTS/score_exl3_4.json"
  --score-reload "$EXL3_RECEIPTS/score_reload.json"
  --ref-tsv "$SCORES/ref.tsv" --run4-tsv "$SCORES/exl3_4.tsv"
  --reload-tsv "$SCORES/exl3_4_reload.tsv"
  --greedy-ref "$SCORES/greedy_ref.json" --greedy-exl3-4 "$SCORES/greedy_exl3_4.json"
  --out "$EXL3_RECEIPTS/gate.json"
)
if [ "$WITH_LADDER" = "1" ]; then
  GATE_ARGS+=(
    --quant3 "$EXL3_RECEIPTS/quant3.json" --score-exl3-3 "$EXL3_RECEIPTS/score_exl3_3.json"
    --run3-tsv "$SCORES/exl3_3.tsv"
  )
fi
run_phase gate "$EXL3_PY" "$PIPELINE" gate "${GATE_ARGS[@]}"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY-RUN OK: 9 phases (install-smoke, preflight, quant-k4, quant-k3-optional, score-ref, score-exl3-4, score-exl3-3, score-reload, gate)"
else
  echo "EXL3 WINDOW DRIVER DONE gate=$EXL3_RECEIPTS/gate.json"
  echo "GPU_GATE_REPORT: python3 $GPU_GATE --report $GATE_OUT"
fi
