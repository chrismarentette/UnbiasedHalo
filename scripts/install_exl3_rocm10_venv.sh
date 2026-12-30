#!/usr/bin/env bash
# install_exl3_rocm10_venv.sh — idempotent offline install of the pinned ExLlamaV3
# ROCm 10.0.0 isolated venv for node2 gfx1151 (card dc1438).
#
# Defaults match the staged node3 bundle; copy that directory to node2 scratch and run:
#   bash scripts/install_exl3_rocm10_venv.sh \
#     --wheelhouse /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/wheelhouse \
#     --source-dir /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/source \
#     --venv /home/ctmar/venvs/exl3-rocm10
#
# No sudo/system installs; no network used (PIP_NO_INDEX=1). Verifies wheelhouse
# SHA256SUMS, installs the full pinned lock offline, runs a fail-closed GPU/import
# smoke (verify_exl3_env.py), and rolls back the venv on failure. Existing managed
# venv is a no-op if its smoke passes; --replace rebuilds it (with backup/restore).
set -euo pipefail

WHEELHOUSE="${EXL3_WHEELHOUSE:-$HOME/scratch/unbiased-halo/exl3-node2-rocm10-plan/wheelhouse}"
SOURCE_DIR="${EXL3_SOURCE_DIR:-$HOME/scratch/unbiased-halo/exl3-node2-rocm10-plan/source}"
VENV="${EXL3_VENV:-$HOME/venvs/exl3-rocm10}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EXPECTED_GFX="gfx1151"
EXPECTED_TORCH="2.13.0+rocm10.0.0"
EXPECTED_ROCM="10.0.0"
REQUIREMENTS_LOCK=""
VERIFY_SCRIPT=""
MIN_FREE_GIB="${MIN_FREE_GIB:-12}"
REPLACE=0
BUILD_FROM_SOURCE="${EXL3_BUILD_FROM_SOURCE:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
Usage: install_exl3_rocm10_venv.sh [options]
  --wheelhouse DIR       offline wheelhouse (default ~/scratch/unbiased-halo/exl3-node2-rocm10-plan/wheelhouse)
  --source-dir DIR       dir with exllamav3-v1.7.6.tar.gz + SHA256SUMS
  --venv DIR             isolated venv path (default ~/venvs/exl3-rocm10; never system Python)
  --python BIN           Python 3.14.x interpreter to create the venv (default python3)
  --required-lock FILE   requirements lock (default <wheelhouse>/requirements.lock)
  --verify-script FILE   smoke script (default <script dir>/verify_exl3_env.py)
  --expected-gfx ARCH    expected gfx arch (default gfx1151)
  --expected-torch VER   expected torch version (default 2.13.0+rocm10.0.0)
  --expected-rocm VER    expected torch ROCm version (default 10.0.0)
  --min-free-gib N       required free disk on venv parent before install (default 12)
  --replace              rebuild an existing managed venv (backed up; restored on failure)
  --build-from-source    compile/install exllamav3 from pinned source tarball instead of prebuilt wheel
  -h, --help             show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --wheelhouse) WHEELHOUSE="$2"; shift 2 ;;
        --source-dir) SOURCE_DIR="$2"; shift 2 ;;
        --venv) VENV="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --required-lock) REQUIREMENTS_LOCK="$2"; shift 2 ;;
        --verify-script) VERIFY_SCRIPT="$2"; shift 2 ;;
        --expected-gfx) EXPECTED_GFX="$2"; shift 2 ;;
        --expected-torch) EXPECTED_TORCH="$2"; shift 2 ;;
        --expected-rocm) EXPECTED_ROCM="$2"; shift 2 ;;
        --min-free-gib) MIN_FREE_GIB="$2"; shift 2 ;;
        --replace) REPLACE=1; shift ;;
        --build-from-source) BUILD_FROM_SOURCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ] || { echo "ERROR: wheelhouse missing: $WHEELHOUSE" >&2; exit 1; }
[ -n "$SOURCE_DIR" ] && [ -d "$SOURCE_DIR" ] || { echo "ERROR: source dir missing: $SOURCE_DIR" >&2; exit 1; }
[ -n "$REQUIREMENTS_LOCK" ] || REQUIREMENTS_LOCK="$WHEELHOUSE/requirements.lock"
[ -n "$VERIFY_SCRIPT" ] || VERIFY_SCRIPT="$SCRIPT_DIR/verify_exl3_env.py"
[ -f "$REQUIREMENTS_LOCK" ] || { echo "ERROR: requirements lock missing: $REQUIREMENTS_LOCK" >&2; exit 1; }
[ -f "$VERIFY_SCRIPT" ] || { echo "ERROR: verify script missing: $VERIFY_SCRIPT" >&2; exit 1; }
[ -f "$WHEELHOUSE/SHA256SUMS" ] || { echo "ERROR: wheelhouse/SHA256SUMS missing" >&2; exit 1; }
[ -f "$SOURCE_DIR/SHA256SUMS" ] || { echo "ERROR: source/SHA256SUMS missing" >&2; exit 1; }
COMMITTED_LOCK="$SCRIPT_DIR/exl3_rocm10_requirements.lock"
[ -f "$COMMITTED_LOCK" ] || { echo "ERROR: committed lock reference missing: $COMMITTED_LOCK" >&2; exit 1; }
cmp -s "$REQUIREMENTS_LOCK" "$COMMITTED_LOCK" || {
    echo "ERROR: $REQUIREMENTS_LOCK differs from committed $COMMITTED_LOCK" >&2; exit 1;
}

# Safety: non-root, Linux x86_64, never system Python / system paths.
[ "$(id -u)" -ne 0 ] || { echo "ERROR: refusing to run as root; use an unprivileged user and an isolated venv" >&2; exit 1; }
[ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] || { echo "ERROR: expected Linux x86_64" >&2; exit 1; }
case "$VENV" in
    /|/usr|/usr/*|/opt|/opt/*|/etc|/etc/*|/bin|/bin/*|/sbin|/sbin/*)
        echo "ERROR: refusing venv path under system prefix: $VENV" >&2; exit 1 ;;
    /*) ;;
    *) echo "ERROR: --venv must be an absolute path" >&2; exit 1 ;;
esac
[ "$VENV" != "/home/ctmar" ] || { echo "ERROR: refusing home dir as venv" >&2; exit 1; }
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: python not found: $PYTHON_BIN" >&2; exit 1; }
PY_VER="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[ "$PY_VER" = "3.14" ] || { echo "ERROR: wheelhouse is cp314; need Python 3.14, got $PY_VER ($PYTHON_BIN)" >&2; exit 1; }
[ -z "${PYTHONPATH:-}" ] || { echo "ERROR: PYTHONPATH is set; run with a clean env" >&2; exit 1; }
[ -z "${PYTHONHOME:-}" ] || { echo "ERROR: PYTHONHOME is set; run with a clean env" >&2; exit 1; }

# Collision guard: refuse if node2 :8086 reports active jobs (legal refusal = exclusive window hard-stop).
if [ "${EXL3_SKIP_8086_CHECK:-0}" != "1" ]; then
    python3 - <<'PY8086' || { echo "ERROR: node2 :8086 collision guard failed (running jobs or unexpected payload); use an exclusive window or EXL3_SKIP_8086_CHECK=1 only when intentional" >&2; exit 1; }
import json, urllib.request
try:
    with urllib.request.urlopen("http://10.42.0.2:8086/running", timeout=1.5) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
except Exception:
    raise SystemExit(0)  # connection refused expected inside exclusive window
running = d if isinstance(d, list) else d.get("running") if isinstance(d, dict) else None
if not isinstance(running, list):
    raise SystemExit(1)
if running:
    print(f"node2 :8086 is loaded ({len(running)} running job(s)); refusing to install/run beside inference", flush=True)
    raise SystemExit(1)
PY8086
fi

# Clean ROCm env so the pip SDK is used, never node2's TheRock 7.14.1 / system 6.2.
unset LD_LIBRARY_PATH ROCM_PATH ROCM_HOME HIP_PATH HIP_PLATFORM PYTHONHOME PYTHONPATH || true
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export PYTHONDONTWRITEBYTECODE=1

echo "== Verifying offline wheelhouse/source checksums"
( cd "$WHEELHOUSE" && sha256sum -c --quiet SHA256SUMS )
( cd "$SOURCE_DIR" && sha256sum -c --quiet SHA256SUMS )
echo "   checksums OK ($(find "$WHEELHOUSE" -maxdepth 1 -name '*.whl' | wc -l) wheels, source tarball present)"

run_smoke() {
    env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM -u PYTHONPATH -u PYTHONHOME \
        "$VENV/bin/python" "$VERIFY_SCRIPT" \
        --expected-gfx "$EXPECTED_GFX" \
        --expected-torch "$EXPECTED_TORCH" \
        --expected-rocm "$EXPECTED_ROCM"
}

MANAGED_MARKER="$VENV/.exl3-rocm10-managed"
OK_MARKER="$VENV/.exl3-rocm10-ok"

if [ -e "$VENV" ]; then
    if [ ! -d "$VENV" ] || [ ! -f "$MANAGED_MARKER" ]; then
        echo "ERROR: $VENV exists but is not a managed ExLlamaV3 ROCm10 venv; refusing to touch it" >&2
        exit 1
    fi
    if [ -f "$OK_MARKER" ]; then
        echo "== Existing managed venv found: $VENV — running smoke to confirm idempotent no-op"
        if run_smoke; then
            echo "== Already installed and verified; no-op."
            exit 0
        fi
        if [ "$REPLACE" -ne 1 ]; then
            echo "ERROR: existing venv failed smoke; leaving it intact. Re-run with --replace to rebuild." >&2
            exit 1
        fi
        echo "== Smoke failed and --replace set: rebuilding managed venv"
    else
        echo "== Existing managed venv is incomplete (no ok marker): rebuilding from scratch"
    fi
fi

# Free-space check on nearest existing parent.
CHECK_DIR="$VENV"
while [ ! -d "$CHECK_DIR" ]; do CHECK_DIR="$(dirname "$CHECK_DIR")"; done
AVAIL_KIB="$(df -Pk "$CHECK_DIR" | awk 'NR==2 {print $4}')"
NEED_KIB=$(( MIN_FREE_GIB * 1024 * 1024 ))
if [ "${AVAIL_KIB:-0}" -lt "$NEED_KIB" ]; then
    echo "ERROR: need >= ${MIN_FREE_GIB} GiB free on $CHECK_DIR, have $(( AVAIL_KIB / 1024 / 1024 )) GiB" >&2
    exit 1
fi

mkdir -p "$(dirname "$VENV")"
BACKUP=""
CREATED=0
SUCCESS=0
SRC_TMP=""
cleanup() {
    rc=$?
    if [ "$SUCCESS" -ne 1 ]; then
        echo "!! Install/verify failed (rc=$rc); rolling back $VENV" >&2
        if [ "$CREATED" -eq 1 ] && [ -d "$VENV" ]; then rm -rf "$VENV"; fi
        if [ -n "$BACKUP" ] && [ -d "$BACKUP" ]; then
            mv "$BACKUP" "$VENV"
            echo "!! Restored previous managed venv from $BACKUP" >&2
        fi
    fi
    if [ -n "$SRC_TMP" ] && [ -d "$SRC_TMP" ]; then rm -rf "$SRC_TMP"; fi
    exit "$rc"
}
trap cleanup EXIT

if [ -d "$VENV" ]; then
    BACKUP="${VENV}.bak.$$"
    mv "$VENV" "$BACKUP"
    echo "== Backed up existing managed venv to $BACKUP"
fi

echo "== Creating isolated venv: $VENV (Python $("$PYTHON_BIN" -V 2>&1))"
"$PYTHON_BIN" -m venv "$VENV"
CREATED=1
printf 'managed-by=install_exl3_rocm10_venv.sh\ncreated_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$MANAGED_MARKER"

INSTALL_LOG="$VENV/.exl3-rocm10-install.log"
echo "== Offline install from wheelhouse (log: $INSTALL_LOG)"
"$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE" --no-cache-dir -r "$REQUIREMENTS_LOCK" 2>&1 | tee "$INSTALL_LOG" | tail -25
echo "== Expanding ROCm SDK devel tree"
"$VENV/bin/python" -m rocm_sdk init 2>&1 | tee -a "$INSTALL_LOG" | tail -5
"$VENV/bin/python" -m rocm_sdk version 2>&1 | tee -a "$INSTALL_LOG"

if [ "$BUILD_FROM_SOURCE" = "1" ]; then
    echo "== Building exllamav3 from pinned source v1.7.6 (tarball) against installed torch/ROCm10"
    SRC_TMP="$(mktemp -d "$(dirname "$VENV")/.exllamav3-src.XXXXXX")"
    tar -xzf "$SOURCE_DIR/exllamav3-v1.7.6.tar.gz" -C "$SRC_TMP"
    (
        cd "$SRC_TMP/exllamav3-1.7.6"
        env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM -u PYTHONPATH -u PYTHONHOME \
            PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1151}" MAX_JOBS="${MAX_JOBS:-4}" \
            "$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE" \
                --no-build-isolation --no-deps . 2>&1 | tee -a "$INSTALL_LOG" | tail -30
    )
fi

echo "== Running fail-closed GPU/import smoke"
SMOKE_OUT="$(run_smoke)"
printf '%s\n' "$SMOKE_OUT"
printf '%s\n' "$SMOKE_OUT" > "$VENV/.exl3-rocm10-smoke.json"
printf 'ok_utc=%s\ntorch=%s\ngfx=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$EXPECTED_TORCH" "$EXPECTED_GFX" > "$OK_MARKER"
if [ -n "$BACKUP" ] && [ -d "$BACKUP" ]; then rm -rf "$BACKUP"; fi
SUCCESS=1
echo "== PASS: isolated ExLlamaV3 ROCm10 venv ready at $VENV"
echo "   activate with: source $VENV/bin/activate"
echo "   rollback: rm -rf $VENV"
