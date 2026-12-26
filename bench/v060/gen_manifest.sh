#!/usr/bin/env bash
# Regenerate manifest.sha256 for the frozen v0.6.0 bench kit (card 5d0269).
# Pins: harness + runner + driver, all 10 arm binaries, model inputs the burst opens.
set -uo pipefail
KIT=/home/ctmar/scratch/halo-mining/5d0269-v060-prep
WT=$HOME/work/wt/UnbiasedHalo
MD=/home/ctmar/models/Qwen4-35B-GGUF
out=$KIT/manifest.sha256
: > "$out"
sha() { sha256sum "$1" >> "$out"; }
for f in harness.json run_burst.py burst_driver.sh; do sha "$KIT/$f"; done
for t in v0.4.6 v0.4.8 v0.4.10 v0.5.1 HEAD; do
  sha "$WT/bench-5d0269-$t/build-hip-q4/bin/strata"
  sha "$WT/bench-5d0269-$t/build-frontend/bin/unbiased-strata"
done
sha "$MD/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-trunk40.gguf"
sha "$MD/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
sha "$MD/UD-Q4_K_XL/pack-trunk40/dense.bin"
sha "$MD/UD-Q4_K_XL/pack-trunk40/index.txt"
sha "$MD/UD-Q4_K_XL/q4-mtp-rt/dense.bin"
sha "$MD/UD-Q4_K_XL/q4-mtp-rt/experts.bin"
sha "$MD/UD-IQ3_XXS/expert-profile-40x256.bin"
echo "MANIFEST-WROTE $(wc -l < "$out") entries"
