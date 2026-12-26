#!/usr/bin/env bash
# Pre-baked burst driver for the future node2 exclusive GPU window (card c8f071, prep 5d0269).
# Fire with:
#   python3 ~/house/jigs/node2-exclusive-window.py run --tag v060-abba -- \
#     /home/ctmar/scratch/halo-mining/5d0269-v060-prep/burst_driver.sh [OUT_DIR]
# Runs ONLY the staged back-to-back burst: 5 arms x 4 rounds ABBA, one sequential runner.
set -uo pipefail
KIT=/home/ctmar/scratch/halo-mining/5d0269-v060-prep
OUT=${1:-/home/ctmar/scratch/halo-mining/5d0269-burst-out}
cd "$KIT"
python3 run_burst.py --go --out "$OUT"
