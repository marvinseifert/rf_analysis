"""
Response timing per repeat (9 Dec 2026, Laura): does the full-field stimulus itself adapt the retina (smaller AND faster
OFF responses over the repeats)? Light / contrast adaptation shortens response latency.

03/12/2026, the four presentations of scf (0, 7, 16, 26) and csteps (1, 8, 17, 27).
Cells: responsive at the start presentation (fff_repeats.pkl resp, same as fig_recovery_and_drift).
Per cell x presentation x repeat x step group, spike times 0-0.6 s after the step (s):
  scf  OFF = light off for 535-365 nm (the 5 steps with the big OFF responses); ON = light on, all 8 LEDs
  csteps OFF = decrements of >= 50% contrast; ON = increments of >= 50%
Also per cell x repeat: first-spike latency per step (first spike 0.02-0.3 s after the step; median over steps with one)
and the spike count 0-0.5 s.
Output: /mnt/mea_nas/Laura/adaptation_protocol_checks/response_timing.pkl
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

FS = 20000
ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
OUT = Path("/mnt/mea_nas/Laura/adaptation_protocol_checks")
WL = [660, 610, 560, 535, 500, 460, 420, 365]
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
PRES = {"scf": {0: "start", 7: "after white noise", 16: "after colour noise", 26: "after 660 nm 4px noise + bar"},
        "csteps": {1: "start", 8: "after white noise", 17: "after colour noise", 27: "after 660 nm 4px noise + bar"}}
FAM = {"scf": (32.0, 8), "csteps": (40.0, 10)}
# step onsets (s within a repeat) per group
STEPS = {("scf", "OFF"): [4 * i + 2 for i, w in enumerate(WL) if w <= 535],
         ("scf", "ON"): [4 * i for i in range(8)],
         ("csteps", "OFF"): [2 * i for i, c in enumerate(CON) if c <= -50],
         ("csteps", "ON"): [2 * i for i, c in enumerate(CON) if c >= 50]}


def main():
    rep = pd.read_pickle(OUT / "fff_repeats.pkl")
    rep = rep[rep.rec == "03/12"]
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    rows = []
    for fam, pres in PRES.items():
        dur, tpr = FAM[fam]
        cells = sorted(rep[(rep.fam == fam) & (rep.cond == "start") & rep.resp].cell.unique())
        for si, cond in pres.items():
            r = st.query(f"stimulus_index=={si}").iloc[0]
            starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::tpr][:int(r.nr_repeats)]
            sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0])),
                                                                  ("times", "<", int(starts[-1] + dur * FS))]).to_pandas()
            sp = sp[sp.cell_index.isin(cells)]
            for c, g in sp.groupby("cell_index"):
                t = g.times.values / FS
                for k, s0 in enumerate(starts / FS):
                    for sign in ("OFF", "ON"):
                        rel, lat, n05 = [], [], 0
                        for on in STEPS[(fam, sign)]:
                            x = t[(t >= s0 + on) & (t < s0 + on + 0.6)] - (s0 + on)
                            rel.append(x)
                            f = x[(x >= 0.02) & (x < 0.3)]
                            if len(f):
                                lat.append(f[0])
                            n05 += (x < 0.5).sum()
                        rows.append(dict(fam=fam, cond=cond, cell=c, rep=k, sign=sign, spikes=np.concatenate(rel),
                                         n_steps=len(STEPS[(fam, sign)]), first_lat=np.median(lat) if lat else np.nan,
                                         n_lat=len(lat), count05=n05))
            print(fam, si, cond, flush=True)
    pd.DataFrame(rows).to_pickle(OUT / "response_timing.pkl")
    print("saved")


if __name__ == "__main__":
    main()
