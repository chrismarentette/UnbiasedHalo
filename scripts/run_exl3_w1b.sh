#!/usr/bin/env bash
# run_exl3_w1b.sh — bounded W1b re-gate driver for the LFM3 EXL3 harness fixes (card 527855).
#
# Runs ONLY inside an approved node2-exclusive-window.py window.  No requantization, no model
# download, no full-prod DSV, no live/:8086 mutation; reuses the existing W1 exl3_4 (sha
# 90846e3bf847e578ac02e3c89bbec2d1910855719b3179957b35f17806f91d91) and exl3_3 (sha
# 0bb04b71ad2b95a55daf79e521129e9385381b2222820d869224fd8262983b2f) artifacts and base TSVs.
#
# Phases (each wrapped by node2-run.py + gpu_gate.py --gate exl3-w1b --phase <phase>):
#   load   — preflight G0/G0b/G0c/env/host guard + artifact sha/base-score integrity checks
#   greedy — scorer `greedy` on BF16 ref + exl3_4 (3 fixed prompts, 128 tokens, 2 repeats each)
#   reload — full same-policy fresh-process rescore: BF16 ref baseline first, then exl3_4
#   gate   — pure-Python gate over W1 base receipts/TSVs + new greedy/reload receipts
#
# Usage:
#   bash scripts/run_exl3_w1b.sh --dry-run   # print resolved phase commands; no node2 contact
#   bash scripts/run_exl3_w1b.sh             # execute on node2 inside exclusive window
set -euo pipefail
umask 077

EXL3_SCRATCH="${EXL3_SCRATCH:-/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant}"
EXL3_CODE="${EXL3_CODE:-$EXL3_SCRATCH/code_w1b}"
EXL3_BASE_CODE="${EXL3_BASE_CODE:-$EXL3_SCRATCH/code}"
EXL3_PY="${EXL3_PY:-/home/ctmar/venvs/exl3-rocm10/bin/python}"
EXL3_RESULTS="${EXL3_RESULTS:-$EXL3_SCRATCH/w1b-results}"
EXL3_RECEIPTS="${EXL3_RECEIPTS:-$EXL3_RESULTS/receipts}"
EXL3_SCORES="${EXL3_SCORES:-$EXL3_RESULTS/scores}"
EXL3_BASE_RECEIPTS="${EXL3_BASE_RECEIPTS:-$EXL3_SCRATCH/receipts}"
EXL3_BASE_SCORES="${EXL3_BASE_SCORES:-$EXL3_SCRATCH/scores}"
EXL3_HF_DIR="${EXL3_HF_DIR:-$EXL3_SCRATCH/hf_lfm3_bf16}"
EXL3_GGUF="${EXL3_GGUF:-/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf}"
EXL3_EXL_SRC="${EXL3_EXL_SRC:-$EXL3_SCRATCH/exllamav3-src}"
EXL3_RULER="${EXL3_RULER:-$EXL3_BASE_CODE/data/quant_quality/v1_lfm3/set.ids.json}"
EXL3_SOURCE_SET="${EXL3_SOURCE_SET:-$EXL3_BASE_CODE/data/quant_quality/v1}"
EXL3_PROBE="${EXL3_PROBE:-$EXL3_SCRATCH/probe.json}"
EXL3_HF_VALIDATE="${EXL3_HF_VALIDATE:-$EXL3_SCRATCH/hf_validate.json}"
EXL3_G0C="${EXL3_G0C:-$EXL3_SCRATCH/g0c.json}"
EXL3_OUT4="${EXL3_OUT4:-$EXL3_SCRATCH/exl3_4.0bpw}"
EXL3_OUT3="${EXL3_OUT3:-$EXL3_SCRATCH/exl3_3.0bpw}"
NODE2_RUN="${EXL3_NODE2_RUN:-/home/ctmar/house/jigs/node2-run.py}"
GPU_GATE="${EXL3_GPU_GATE:-/home/ctmar/house/jigs/gpu_gate.py}"
GATE="${EXL3_GATE:-exl3-w1b}"
GATE_OUT="${EXL3_GATE_OUT:-/home/ctmar/scratch/house/node2-gpu-gates}"
MIN_AVAIL_GIB="${EXL3_MIN_AVAIL_GIB:-80}"
MAX_JOBS="${EXL3_MAX_JOBS:-4}"
DRY_RUN=0

PIPELINE="$EXL3_CODE/tools/exl3_quant_pipeline.py"
SCORE="$EXL3_CODE/tools/exl3_score.py"
export EXL3_SCRATCH EXL3_CODE EXL3_BASE_CODE EXL3_PY EXL3_RESULTS EXL3_RECEIPTS EXL3_SCORES
export EXL3_BASE_RECEIPTS EXL3_BASE_SCORES EXL3_HF_DIR EXL3_GGUF EXL3_EXL_SRC EXL3_RULER
export EXL3_SOURCE_SET EXL3_PROBE EXL3_HF_VALIDATE EXL3_G0C EXL3_OUT4 EXL3_OUT3
export PIPELINE SCORE NODE2_RUN GPU_GATE GATE GATE_OUT MIN_AVAIL_GIB MAX_JOBS

usage() {
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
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

# run_phase <phase> <step-timeout-s> <command...>
run_phase() {
  local phase="$1"; local step_timeout="$2"; shift 2
  local cmd=(
    python3 "$NODE2_RUN" --mode bench --allow-loaded --min-avail-gib "$MIN_AVAIL_GIB"
    --max-jobs "$MAX_JOBS" --timeout "$step_timeout" --
    python3 "$GPU_GATE" --gate "$GATE" --phase "$phase" --out "$GATE_OUT" --
    env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM
        -u PYTHONPATH -u PYTHONHOME "$@"
  )
  if [ "$DRY_RUN" -eq 1 ]; then
    printf 'DRY-RUN phase=%s timeout_s=%s cmd=' "$phase" "$step_timeout"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi
  check_pressure
  "${cmd[@]}"
}

if [ "$DRY_RUN" -ne 1 ]; then
  for p in "$NODE2_RUN" "$GPU_GATE" "$PIPELINE" "$SCORE" \
           "$EXL3_OUT4/model.safetensors" "$EXL3_OUT3/model.safetensors" \
           "$EXL3_HF_DIR/model.safetensors" "$EXL3_RULER" \
           "$EXL3_BASE_SCORES/ref.tsv" "$EXL3_BASE_SCORES/exl3_4.tsv" "$EXL3_BASE_SCORES/exl3_3.tsv"; do
    [ -e "$p" ] || { echo "ERROR: required staged path missing: $p" >&2; exit 1; }
  done
  [ -x "$EXL3_PY" ] || { echo "ERROR: venv python missing/not executable: $EXL3_PY" >&2; exit 1; }
  mkdir -p "$EXL3_RECEIPTS" "$EXL3_SCORES" "$GATE_OUT"
  echo "== W1b EXL3 re-gate driver: scratch=$EXL3_SCRATCH results=$EXL3_RESULTS gate=$GATE out=$GATE_OUT"
fi

# 1) load: env/G0/G0b/G0c preflight + pinned artifact hashes + W1 base score integrity (no model weight load)
LOAD_CMD='
set -euo pipefail
"$EXL3_PY" "$PIPELINE" preflight \
  --gguf "$EXL3_GGUF" --hf-dir "$EXL3_HF_DIR" --ruler "$EXL3_RULER" \
  --source-set "$EXL3_SOURCE_SET" --exllamav3-dir "$EXL3_EXL_SRC" \
  --venv-python "$EXL3_PY" --host-guard --min-avail-gib "$MIN_AVAIL_GIB" \
  --scratch-dir "$EXL3_SCRATCH" --out "$EXL3_RECEIPTS/preflight_w1b.json" \
  --probe-json "$EXL3_PROBE" --hf-validate-json "$EXL3_HF_VALIDATE" --g0c-report "$EXL3_G0C"
python3 - <<"PY"
import hashlib, json, os, pathlib
S = pathlib.Path(os.environ["EXL3_SCRATCH"])
base = pathlib.Path(os.environ["EXL3_BASE_SCORES"])
rec = pathlib.Path(os.environ["EXL3_BASE_RECEIPTS"])
ruler = pathlib.Path(os.environ["EXL3_RULER"])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()
want = {
    S / "exl3_4.0bpw/model.safetensors": "90846e3bf847e578ac02e3c89bbec2d1910855719b3179957b35f17806f91d91",
    S / "exl3_3.0bpw/model.safetensors": "0bb04b71ad2b95a55daf79e521129e9385381b2222820d869224fd8262983b2f",
    S / "hf_lfm3_bf16/model.safetensors": "e7dfaca71cdeaf5496e372be69e94ddaa5b3ffda2933c866210090028d4189c4",
    ruler: "0bad68ad9d77c8edf19d46b4cdc6bd4d57ea12ff875473388cf5c1d3a2df40c8",
}
issues = []
for p, w in want.items():
    if not p.is_file():
        issues.append(f"missing {p}")
    else:
        g = sha(p)
        if g != w:
            issues.append(f"sha256 mismatch {p}: {g} != {w}")
for name in ("ref", "exl3_4", "exl3_3"):
    tsv = base / f"{name}.tsv"
    seg = base / f"{name}.tsv.seg.json"
    if not tsv.is_file() or not seg.is_file():
        issues.append(f"missing base score {tsv} / {seg}")
        continue
    meta = json.loads(seg.read_text())["metadata"]
    if meta.get("ruler_sha256") != want[ruler]:
        issues.append(f"{name}: base ruler_sha mismatch")
    if meta.get("limit_positions") is not None or meta.get("positions_total") != 4995 or meta.get("bos") is not False:
        issues.append(f"{name}: base score is not full no-bos 4995 policy: limit={meta.get("limit_positions")} pos={meta.get("positions_total")} bos={meta.get("bos")}")
    receipt_path = rec / f"score_{name}.json"
    if receipt_path.is_file():
        rr = json.loads(receipt_path.read_text())
        ro = (rr.get("outputs") or {}).get(str(tsv))
        if not ro or ro.get("sha256") != sha(tsv):
            issues.append(f"{name}: base receipt output hash mismatch/missing for {tsv}")
    else:
        issues.append(f"missing base receipt {receipt_path}")
if issues:
    print("W1B_LOAD_CHECK FAIL: " + json.dumps(issues), flush=True)
    raise SystemExit(1)
print("W1B_LOAD_CHECK PASS: quant/ref/ruler hashes + full default-policy base scores verified", flush=True)
PY
'
run_phase load 180 bash -c "$LOAD_CMD"

# 2) greedy: fixed 3 prompts, 128 max new tokens, 2 fresh-load repeats each (ref then exl3_4)
GREEDY_CMD='
set -euo pipefail
"$EXL3_PY" "$PIPELINE" greedy \
  --python "$EXL3_PY" --scorer "$SCORE" \
  --model-dir "$EXL3_HF_DIR" --ids "$EXL3_RULER" \
  --greedy-out "$EXL3_SCORES/greedy_ref.json" \
  --max-new-tokens 128 --greedy-repeat 2 \
  --receipt "$EXL3_RECEIPTS/score_greedy_ref.json"
"$EXL3_PY" "$PIPELINE" greedy \
  --python "$EXL3_PY" --scorer "$SCORE" \
  --model-dir "$EXL3_OUT4" --ids "$EXL3_RULER" \
  --greedy-out "$EXL3_SCORES/greedy_exl3_4.json" \
  --max-new-tokens 128 --greedy-repeat 2 \
  --receipt "$EXL3_RECEIPTS/score_greedy_exl3_4.json"
'
run_phase greedy 420 bash -c "$GREEDY_CMD"

# 3) reload: full same-policy fresh-process rescore, BF16 baseline first, then exl3_4
RELOAD_CMD='
set -euo pipefail
"$EXL3_PY" "$PIPELINE" score \
  --python "$EXL3_PY" --scorer "$SCORE" \
  --model-dir "$EXL3_HF_DIR" --ids "$EXL3_RULER" \
  --out "$EXL3_SCORES/ref_reload.tsv" \
  --receipt "$EXL3_RECEIPTS/score_ref_reload.json" --timeout 600
"$EXL3_PY" "$PIPELINE" score \
  --python "$EXL3_PY" --scorer "$SCORE" \
  --model-dir "$EXL3_OUT4" --ids "$EXL3_RULER" \
  --out "$EXL3_SCORES/exl3_4_reload.tsv" \
  --receipt "$EXL3_RECEIPTS/score_reload.json" --timeout 600
'
run_phase reload 900 bash -c "$RELOAD_CMD"

# 4) gate: pure-Python evaluator over W1 base artifacts + new greedy/reload receipts (no GPU/model load)
GATE_CMD='
set -euo pipefail
"$EXL3_PY" "$PIPELINE" gate \
  --preflight "$EXL3_RECEIPTS/preflight_w1b.json" \
  --quant4 "$EXL3_BASE_RECEIPTS/quant4.json" \
  --quant3 "$EXL3_BASE_RECEIPTS/quant3.json" \
  --score-ref "$EXL3_BASE_RECEIPTS/score_ref.json" \
  --score-exl3-4 "$EXL3_BASE_RECEIPTS/score_exl3_4.json" \
  --score-exl3-3 "$EXL3_BASE_RECEIPTS/score_exl3_3.json" \
  --score-reload "$EXL3_RECEIPTS/score_reload.json" \
  --score-reload-baseline "$EXL3_RECEIPTS/score_ref_reload.json" \
  --ref-tsv "$EXL3_BASE_SCORES/ref.tsv" \
  --run4-tsv "$EXL3_BASE_SCORES/exl3_4.tsv" \
  --run3-tsv "$EXL3_BASE_SCORES/exl3_3.tsv" \
  --reload-tsv "$EXL3_SCORES/exl3_4_reload.tsv" \
  --reload-baseline-tsv "$EXL3_SCORES/ref_reload.tsv" \
  --greedy-ref "$EXL3_SCORES/greedy_ref.json" \
  --greedy-exl3-4 "$EXL3_SCORES/greedy_exl3_4.json" \
  --greedy-ref-receipt "$EXL3_RECEIPTS/score_greedy_ref.json" \
  --greedy-exl3-4-receipt "$EXL3_RECEIPTS/score_greedy_exl3_4.json" \
  --out "$EXL3_RECEIPTS/gate.json"
'
run_phase gate 120 bash -c "$GATE_CMD"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY-RUN OK: 4 phases (load, greedy, reload, gate); no requant, no node2 contact"
else
  echo "EXL3 W1B REGATE DONE gate=$EXL3_RECEIPTS/gate.json"
  echo "GPU_GATE_REPORT: python3 $GPU_GATE --report $GATE_OUT"
fi
