"""
scf / csteps ON/OFF balance and colour balance for every standard scf / csteps block in every recording on the NAS.

Per block: cells responding reliably (repeat correlation beats 100 circular shifts, p < 0.01, >= 20 spikes);
oi_mean = mean ON/OFF index ((ON - OFF)/(ON + OFF), 0-0.5 s after light on / off minus the 0.5 s before),
oi_rep1 = same for the first repeat only, red_uv (scf only) = median over cells of (660+610 - 420+365)/(sum) of the
larger of the ON/OFF response per LED, plus the stimulus played before and the gap to it.
Recording notes (RPE, dark adaptation, exclusions) come from recording_meta.csv (hand-made, next to this script;
two groups used: not dark-adapted with RPE on = 03/12/2026, 02/12/2026, 07/08, 12/08, 14/08/2026; all others
dark-adapted, RPE off). Resumable: phases already in the output are skipped.

Output: CACHE/cross_recording.csv
"""
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

from config import CACHE, CON, FS, NAS_LAURA

RAW = CACHE / "cross_recording_raw.csv"
rng = np.random.default_rng(0)


def cnt(x, a, b):
    return ((x >= a) & (x < b)).sum()


def mean_pair_r(m):
    m = m - m.mean(1, keepdims=True)
    s = np.linalg.norm(m, axis=1)
    if (s == 0).any():
        return np.nan
    return ((m @ m.T) / np.outer(s, s))[np.triu_indices(len(m), 1)].mean()


def on_off(x, fam):
    if fam == "scf":
        on = sum(max(cnt(x, 4 * k, 4 * k + .5) - cnt(x, 4 * k - .5, 4 * k), 0) for k in range(8))
        off = sum(max(cnt(x, 4 * k + 2, 4 * k + 2.5) - cnt(x, 4 * k + 1.5, 4 * k + 2), 0) for k in range(8))
    else:
        on = sum(max(cnt(x, 2 * k, 2 * k + .5) - cnt(x, 2 * k - .5, 2 * k), 0) for k, c in enumerate(CON) if c > 0)
        off = sum(max(cnt(x, 2 * k, 2 * k + .5) - cnt(x, 2 * k - .5, 2 * k), 0) for k, c in enumerate(CON) if c < 0)
    return (on - off) / (on + off) if on + off else np.nan


def blocks_of(ph):
    rows = []
    st = Overview.Recording.load(ph + "/overview").stimulus_df
    for _, r in st.iterrows():
        name, tr = str(r.stimulus_name).strip(), np.asarray(r.trigger_fr_relative)
        ok = len(tr) > 9 and abs(np.median(np.diff(tr)) / FS - 4) < .2
        if name == "scf" and int(r.stimulus_repeat_logic) == 8 and ok:
            fam, dur, per = "scf", 32.0, 8
        elif name == "csteps" and int(r.stimulus_repeat_logic) == 10 and ok:
            fam, dur, per = "csteps", 40.0, 10
        else:
            continue
        starts = (r.begin_fr + tr)[::per][:int(r.nr_repeats)]
        if len(starts) < 2:
            continue
        before = st[st.end_fr <= r.begin_fr]
        prev = before.iloc[-1] if len(before) else None
        sp = pq.read_table(ph + "/alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                             ("times", "<", int(starts[-1] + dur * FS))]).to_pandas()
        edges = np.arange(0, dur + 1e-9, .1)
        ois, rep1, bal = [], [], []
        for c, g in sp.groupby("cell_index"):
            xs = [(g.times.values - s) / FS for s in starts]
            m = np.array([np.histogram(x, edges)[0] for x in xs], float)
            if m.sum() < 20:
                continue
            rel = mean_pair_r(m)
            if not np.isfinite(rel) or np.mean([mean_pair_r(np.array([np.roll(q, rng.integers(len(q))) for q in m])) >= rel for _ in range(100)]) >= .01:
                continue
            o = [on_off(x, fam) for x in xs]
            ois.append(np.nanmean(o))
            rep1.append(o[0])
            if fam == "scf":
                v = [max(abs(np.mean([cnt(x, 4 * k, 4 * k + .5) - cnt(x, 4 * k - .5, 4 * k) for x in xs])),
                         abs(np.mean([cnt(x, 4 * k + 2, 4 * k + 2.5) - cnt(x, 4 * k + 1.5, 4 * k + 2) for x in xs]))) for k in range(8)]
                L, S = v[0] + v[1], v[6] + v[7]
                bal.append((L - S) / (L + S) if L + S else np.nan)
        ois = np.array(ois)
        rows.append(dict(phase_dir=ph, recording=ph.split("zebrafish_")[1].split("/")[0], phase=ph.split("/")[-1], fam=fam,
                         stim=int(r.stimulus_index), t_min=r.begin_fr / FS / 60,
                         before=str(prev.stimulus_name).strip() if prev is not None else "start",
                         gap_min=(r.begin_fr - prev.end_fr) / FS / 60 if prev is not None else np.nan, n_resp=len(ois),
                         oi_mean=np.nanmean(ois) if len(ois) else np.nan, oi_rep1=np.nanmean(rep1) if rep1 else np.nan,
                         red_uv=np.nanmedian(bal) if bal else np.nan))
    return rows


def main():
    CACHE.mkdir(exist_ok=True)
    done = set(pd.read_csv(RAW).phase_dir) if RAW.exists() else set()
    phases = sorted(d for d in glob.glob(str(NAS_LAURA / "zebrafish_*/Phase_*"))
                    if os.path.exists(d + "/overview") and os.path.exists(d + "/alldata.parquet"))
    for ph in phases:
        if ph in done:
            continue
        try:
            rows = blocks_of(ph) or [dict(phase_dir=ph, fam="none")]
        except Exception as e:                      # unreadable overview / parquet: skip the phase
            print("skip", ph, repr(e)[:80], flush=True)
            continue
        pd.DataFrame(rows).to_csv(RAW, mode="a", header=not RAW.exists(), index=False)
        print(ph, len(rows), flush=True)
    meta = pd.read_csv(Path(__file__).with_name("recording_meta.csv"))
    D = pd.read_csv(RAW).merge(meta, on=["recording", "phase"], how="left")
    D = D[(D.fam != "none") & D.exclude.isna()]
    D.to_csv(CACHE / "cross_recording.csv", index=False)
    print(len(D), "blocks")


if __name__ == "__main__":
    main()
