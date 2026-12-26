#!/usr/bin/env bash
# CPU-only prep builds for card 5d0269 (v0.6.0 bench prep). No GPU use: compile only.
# Runs five isolated detached worktrees (zero commits). q4-hip = engine (build-hip-q4/bin/strata),
# frontend = CPU server (build-frontend/bin/unbiased-strata).
# Invoke under: systemd-run --user --scope -p MemoryMax=16G nice -n 19 bash build_all.sh
set -uo pipefail
export ROCM_PATH=$HOME/rocm/install
export PATH=$HOME/rocm/install/bin:$HOME/rocm/install/lib/llvm/bin:$PATH
export LD_LIBRARY_PATH=$HOME/rocm/install/lib:$HOME/rocm/install/lib/rocm_sysdeps/lib:$HOME/rocm/install/lib/llvm/lib
WT=$HOME/work/wt/UnbiasedHalo
FAIL=0
for t in HEAD v0.5.1 v0.4.10 v0.4.8 v0.4.6; do
  d=$WT/bench-5d0269-$t
  echo "== $t q4-hip start $(date -u +%FT%TZ)"
  if make -C "$d" q4-hip JOBS=16 > "$d/build-q4.log" 2>&1; then echo "== $t q4-hip PASS"; else echo "== $t q4-hip FAIL"; FAIL=1; tail -5 "$d/build-q4.log"; fi
  echo "== $t frontend start $(date -u +%FT%TZ)"
  if make -C "$d" frontend JOBS=16 > "$d/build-frontend.log" 2>&1; then echo "== $t frontend PASS"; else echo "== $t frontend FAIL"; FAIL=1; tail -5 "$d/build-frontend.log"; fi
  ls -l "$d/build-hip-q4/bin/strata" "$d/build-frontend/bin/unbiased-strata" 2>&1
done
echo "BUILD-ALL-DONE FAIL=$FAIL $(date -u +%FT%TZ)"
