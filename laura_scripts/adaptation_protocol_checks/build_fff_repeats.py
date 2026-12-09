"""
Adaptation recovery time and within-stimulus drift (9 Dec 2026, Laura) - to decide the grey duration and number of repeats
in the probe block of the Dec 2026 protocol.

Per cell x full-field block x repeat, from alldata.parquet + overview triggers:
  scf     on_<nm>, off_<nm>  = Hz change 0-0.5 s after light on / off vs the 0.5 s before (as 03/12 build_01)
  csteps  step_<contrast>     = Hz change 0-0.5 s after each step vs the 0.5 s before
  t_min   time of the repeat's middle (min from recording start)
  resp    repeat-reliable in that block (mean pairwise r of 100 ms PSTHs vs 200 circular shifts, p < 0.01, >= 20 spikes)
Blocks (minutes = previous adapting stimulus and when it ended):
  03/12: scf 0 / csteps 1 (start), scf 7 / csteps 8 (after 32px WHITE noise, ended 91.69 min), scf 16 / csteps 17 (after
         colour noise, ended 227.32), scf 26 / csteps 27 (after 660 nm 4px noise + 4px bar, ended 401.52)
  02/12: scf 0 / csteps 1 (start), scf 7 / csteps 8 (after 32px WHITE noise, ended 64.06 min)
Output: /mnt/mea_nas/Laura/adaptation_protocol_checks/fff_repeats.pkl
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

FS = 20000
WL = [660, 610, 560, 535, 500, 460, 420, 365]
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
OUT = Path("/mnt/mea_nas/Laura/adaptation_protocol_checks")
REC = {
    "03/12": (Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00"),
              {("scf", 0): ("start", None), ("csteps", 1): ("start", None),
               ("scf", 7): ("after white noise", 91.69), ("csteps", 8): ("after white noise", 91.69),
               ("scf", 16): ("after colour noise", 227.32), ("csteps", 17): ("after colour noise", 227.32),
               ("scf", 26): ("after 660 nm 4px noise + bar", 401.52), ("csteps", 27): ("after 660 nm 4px noise + bar", 401.52)}),
    "02/12": (Path("/mnt/mea_nas/Laura/zebrafish_02_12_2026/Phase_00"),
              {("scf", 0): ("start", None), ("csteps", 1): ("start", None),
               ("scf", 7): ("after white noise", 64.06), ("csteps", 8): ("after white noise", 64.06)}),
}
FAM = {"scf": (32.0, 8), "csteps": (40.0, 10)}
# known artefacts (set to NaN): a population-wide burst at 25.5 s of 03/12 csteps stim 27 repeat 1 (100 ms, ~100 Hz in the
# population PSTH) falls in the 0.5 s baseline of the -40% step -> 46 cells below -40 Hz. (9 Dec 2026)
ARTEFACTS = [("03/12", 27, 0, "step_-40")]
rng = np.random.default_rng(0)


def cnt(x, a, b):
    return ((x >= a) & (x < b)).sum()


def mean_pair_r(m):
    m = m - m.mean(1, keepdims=True)
    s = np.linalg.norm(m, axis=1)
    if (s == 0).any():
        return np.nan
    c = (m @ m.T) / np.outer(s, s)
    return c[np.triu_indices(len(m), 1)].mean()


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for rec, (root, blocks) in REC.items():
        st = Overview.Recording.load(root / "overview").stimulus_df
        for (fam, si), (cond, noise_end) in blocks.items():
            dur, tpr = FAM[fam]
            r = st.query(f"stimulus_index=={si}").iloc[0]
            starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::tpr][:int(r.nr_repeats)]
            sp = pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                                  ("times", "<", int(starts[-1] + dur * FS))]).to_pandas()
            edges = np.arange(0, dur + 0.05, 0.1)
            for c, g in sp.groupby("cell_index"):
                rel = [(g.times.values - s) / FS for s in starts]
                m = np.array([np.histogram(x[(x >= 0) & (x < dur)], edges)[0] for x in rel], float)
                n = int(m.sum())
                rr = mean_pair_r(m) if n >= 20 else np.nan
                p = np.nan
                if np.isfinite(rr):
                    null = [mean_pair_r(np.array([np.roll(q, rng.integers(len(q))) for q in m])) for _ in range(200)]
                    p = (1 + np.sum(np.array(null) >= rr)) / 201
                for k, x in enumerate(rel):
                    t_mid = (starts[k] / FS + dur / 2) / 60
                    d = dict(rec=rec, fam=fam, stim=si, cond=cond, cell=c, rep=k, t_min=t_mid,
                             since_noise=(t_mid - noise_end) if noise_end else np.nan, resp=bool(p < 0.01 and n >= 20))
                    if fam == "scf":
                        for i, w in enumerate(WL):
                            t0, t1 = 4 * i, 4 * i + 2
                            d[f"on_{w}"] = (cnt(x, t0, t0 + .5) - cnt(x, t0 - .5, t0)) * 2
                            d[f"off_{w}"] = (cnt(x, t1, t1 + .5) - cnt(x, t1 - .5, t1)) * 2
                            # same steps timed separately (min since the noise ended) for the recovery curve
                            d[f"tsn_{w}"] = ((starts[k] / FS + t0) / 60 - noise_end) if noise_end else np.nan
                    else:
                        for i, cc in enumerate(CON):
                            d[f"step_{cc}"] = (cnt(x, 2 * i, 2 * i + .5) - cnt(x, 2 * i - .5, 2 * i)) * 2
                    rows.append(d)
            print(rec, fam, si, cond, flush=True)
    df = pd.DataFrame(rows)
    for rec, si, rp, col in ARTEFACTS:
        df.loc[(df.rec == rec) & (df.stim == si) & (df.rep == rp), col] = np.nan
    df.to_pickle(OUT / "fff_repeats.pkl")
    print("saved")


if __name__ == "__main__":
    main()
