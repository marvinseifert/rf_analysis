#!/bin/bash
# Waits until the MCS extraction has released the trigger (aux) file, i.e. it can be opened.
F=/mnt/mea_nas/Laura/zebrafish_02_12_2026/Phase_00/ks_sorted/analog/2026-12-02T12-00-00McsRecording_aux.dat
until head -c 1 "$F" >/dev/null 2>&1; do sleep 120; done
echo "TRIGGER FILE READABLE $(date '+%F %T') size $(stat -c %s "$F")"
