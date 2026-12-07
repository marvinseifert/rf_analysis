"""
Full-field responses of every cell in the 4 scf / csteps blocks (0, 92, 230, 406 min) + firing rate per minute.

Outputs in CACHE:
  fff_features.pkl     one row per cell x block x repeat: scf on_/off_/sus_<nm> (Hz change 0-0.5 s after light on /
                       off minus the 0.5 s before), csteps step_<contrast>, base
  fff_consistency.pkl  one row per cell x stim: mean PSTH (100 ms bins), repeat reliability (mean pairwise r) and its
                       p value against circular shifts (200x); resp = p < 0.01 and >= 20 spikes
  rate_per_min.npz     Hz per cell per 1-min bin over the whole recording
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py in the parent folder

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

from config import CACHE, CON, CSTEPS, FS, ROOT, SCF, WL

FAMILIES = {"scf": (SCF, 32.0, 8), "csteps": (CSTEPS, 40.0, 10)}   # stim ids, repeat length (s), triggers per repeat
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
    CACHE.mkdir(exist_ok=True)
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    feats, cons = [], []
    for fam, (stims, dur, trig_per_rep) in FAMILIES.items():
        for block, si in enumerate(stims):
            r = st.query(f"stimulus_index=={si}").iloc[0]
            starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::trig_per_rep][:int(r.nr_repeats)]
            sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                                  ("times", "<", int(starts[-1] + dur * FS))]).to_pandas()
            edges = np.arange(0, dur + 0.05, 0.1)
            for c, g in sp.groupby("cell_index"):
                t = g.times.values
                rel = [(t - s) / FS for s in starts]
                # per-repeat features
                for k, x in enumerate(rel):
                    d = dict(fam=fam, block=block, stim=si, cell=c, rep=k)
                    if fam == "scf":
                        for i, w in enumerate(WL):
                            t0, t1 = 4 * i, 4 * i + 2
                            d[f"on_{w}"] = (cnt(x, t0, t0 + .5) - cnt(x, t0 - .5, t0)) * 2
                            d[f"off_{w}"] = (cnt(x, t1, t1 + .5) - cnt(x, t1 - .5, t1)) * 2
                            d[f"sus_{w}"] = cnt(x, t0 + .5, t1) / 1.5 - (cnt(x, t0 - 1.5, t0) if i else cnt(x, -1.5, 0)) / 1.5
                        d["base"] = np.mean([cnt(x, 4 * i + 3, 4 * i + 4) for i in range(8)])
                    else:
                        for i, cc in enumerate(CON):
                            d[f"step_{cc}"] = (cnt(x, 2 * i, 2 * i + .5) - cnt(x, 2 * i - .5, 2 * i)) * 2
                        d["base"] = np.mean([cnt(x, 2 * i + 1.5, 2 * i + 2) * 2 for i in range(20)])
                    feats.append(d)
                # reliability across repeats
                inside = [x[(x >= 0) & (x < dur)] for x in rel]
                m = np.array([np.histogram(x, edges)[0] for x in inside], float)
                n = int(m.sum())
                rr = mean_pair_r(m) if n >= 20 else np.nan
                p = np.nan
                if np.isfinite(rr):
                    null = [mean_pair_r(np.array([np.roll(q, rng.integers(len(q))) for q in m])) for _ in range(200)]
                    p = (1 + np.sum(np.array(null) >= rr)) / 201
                cons.append(dict(family=fam, stim=si, cell=c, spikes=n, rel=rr, p=p, psth=m.mean(0) / 0.1))
            print(fam, si, flush=True)
    pd.DataFrame(feats).to_pickle(CACHE / "fff_features.pkl")
    C = pd.DataFrame(cons)
    C["resp"] = (C.p < 0.01) & (C.spikes >= 20)
    C.to_pickle(CACHE / "fff_consistency.pkl")

    # firing rate per minute over the whole recording
    t = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"]).to_pandas()
    cells = np.sort(t.cell_index.unique())
    R = np.zeros((len(cells), int(np.ceil(t.times.max() / FS / 60))), np.float32)
    np.add.at(R, (np.searchsorted(cells, t.cell_index.values), (t.times.values / FS / 60).astype(int)), 1)
    np.savez(CACHE / "rate_per_min.npz", R=R / 60.0, cells=cells)
    print("done")


if __name__ == "__main__":
    main()
