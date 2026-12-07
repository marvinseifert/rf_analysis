#!/usr/bin/env bash
# overnight_colour_pool.sh - 03/12/2026 colour noise (7 Dec 2026): wait until the colour STA sets C and D are finished
# (rf_torch writes spike_counts.npy in each LED folder when that colour is done), then for each LED
#   1. pool sets A+B+C+D with combined_analysis/pool_sta_channels.py -> <A folder stem>_A_B_C_D_combined
#   2. sum the per-set spike_counts.npy into the pooled folder (used by plot_chromatic_rfs.py)
# and finally run rf_pipeline_colour_pooled_03_12.py (one heavy step at a time).
# Start detached:  setsid nohup bash laura_scripts/recording_03_12_2026/overnight_colour_pool.sh > ~/overnight_colour_pool.log 2>&1 &
set -u
REPO=/home/laura/PycharmProjects/rf_analysis
ROOT=/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00
PY=$(cd "$REPO" && poetry env info -p)/bin/python
LEDS="610 500 420 365"
cd "$REPO"
export PYTHONPATH="$REPO"

log() { echo "[$(date '+%F %T')] $*"; }

# 1. wait for C (idx 14) and D (idx 15)
while true; do
  missing=0
  for led in $LEDS; do
    for s in C_32px_15Hz_20mins_shuffle_x4_colour_led_${led}_idx_14 D_32px_15Hz_20mins_shuffle_x4_colour_led_${led}_idx_15; do
      [ -f "$ROOT/$s/spike_counts.npy" ] || missing=$((missing + 1))
    done
  done
  c=$(ls "$ROOT/C_32px_15Hz_20mins_shuffle_x4_colour_led_365_idx_14" | grep -c cell_)
  d=$(ls "$ROOT/D_32px_15Hz_20mins_shuffle_x4_colour_led_365_idx_15" | grep -c cell_)
  log "waiting: $missing of 8 LED folders not finished (C 365 nm: $c cells, D 365 nm: $d cells)"
  [ "$missing" -eq 0 ] && break
  sleep 900
done
sleep 600   # let the last files finish writing

# 2. pool per LED and sum spike counts
for led in $LEDS; do
  out=32px_15Hz_20mins_shuffle_x4_colour_led_${led}_A_B_C_D_combined
  sets=A_32px_15Hz_20mins_shuffle_x4_colour_led_${led}_idx_12,B_32px_15Hz_20mins_shuffle_x4_colour_led_${led}_idx_13,C_32px_15Hz_20mins_shuffle_x4_colour_led_${led}_idx_14,D_32px_15Hz_20mins_shuffle_x4_colour_led_${led}_idx_15
  log "pooling $led nm -> $out"
  "$PY" combined_analysis/pool_sta_channels.py "$ROOT" "$sets" "$out" --run || { log "POOLING FAILED for $led"; exit 1; }
  "$PY" - "$ROOT" "$led" "$out" <<'EOF'
import sys, numpy as np
from pathlib import Path
root, led, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
tot = {}
for s, i in zip("ABCD", (12, 13, 14, 15)):
    for c, n in np.load(root / f"{s}_32px_15Hz_20mins_shuffle_x4_colour_led_{led}_idx_{i}" / "spike_counts.npy"):
        tot[int(c)] = tot.get(int(c), 0) + int(n)
np.save(root / out / "spike_counts.npy", np.array(sorted(tot.items()), dtype=np.int32))
print("spike_counts summed:", len(tot), "cells")
EOF
done

# 3. RF pipeline on the pooled colour channels
log "RF pipeline (colour A+B+C+D pooled)"
"$PY" laura_scripts/recording_03_12_2026/rf_pipeline_colour_pooled_03_12.py || { log "PIPELINE FAILED"; exit 1; }
log "ALL DONE: $ROOT/noise_analysis_colour_ABCD_QI10/noise_data_v2.nc"
