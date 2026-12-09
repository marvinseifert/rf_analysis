#!/bin/bash
# Waits until spyking-circus has finished on 02/12/2026 (sorted on another PC, results on the NAS).
# Done = alldata.log has the merging summary ("templates out of") and alldata.result.hdf5 has not
# changed for 10 min; fallback: result.hdf5 exists and no file in Phase_00 changed for 45 min.
# Also exits if the log reports an ERROR.
D=/mnt/mea_nas/Laura/zebrafish_02_12_2026/Phase_00
while true; do
  now=$(date +%s)
  if [ -f "$D/alldata.log" ] && grep -q " ERROR " "$D/alldata.log" 2>/dev/null; then
    echo "SORTING ERROR in log $(date '+%F %T')"; grep " ERROR " "$D/alldata.log" | tail -5; exit 1; fi
  if [ -f "$D/alldata.result.hdf5" ]; then
    rage=$(( now - $(stat -c %Y "$D/alldata.result.hdf5") ))
    newest=$(find "$D" -maxdepth 1 -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
    qage=$(( now - newest ))
    if grep -q "templates out of" "$D/alldata.log" 2>/dev/null && [ $rage -gt 600 ]; then
      echo "SORTING DONE (merging line found) $(date '+%F %T')"; grep "templates out of" "$D/alldata.log" | tail -1; exit 0; fi
    if [ $qage -gt 2700 ]; then
      echo "SORTING PROBABLY DONE (result.hdf5 present, folder quiet 45 min, no merging line) $(date '+%F %T')"; exit 0; fi
  fi
  sleep 300
done
