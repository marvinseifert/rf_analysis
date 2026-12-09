"""
Transition test, 03/12/2026 white noise (9 Dec 2026, Laura): do cells fire after dark->bright (ON) transitions, after
bright->dark (OFF) transitions, or both, at their RF centre? A linear STA adds the two together (an ON-OFF cell with both
inputs in the centre can look OFF); here they are kept apart.

Stimulus: 32px white noise sets A, B, C (stim 4, 5, 6; 18000 frames each at 15 Hz; Nov 2026 files). RF centre = peak of
the cell's pooled A+B+C white kernel (bins -200..-20 ms, |deviation|); the 32 px checker there gives s(t) = +1 bright /
-1 dark per frame.
Per spike in frame f and lag k = 1..4 frames (67-267 ms): was there a dark->bright (ON) or bright->dark (OFF) transition
between frames f-k-1 and f-k? Expected rates come from the cell's own brightness preference at each lag
(spike-conditioned marginals, i.e. what its linear STA predicts); only an EXCESS over that counts. Per cell, at the lag with the largest excess:
  p_on, p_off (fraction of spikes), z_on / z_off = (p - 0.25) / binomial SE.
Classes: ON transitions only (z_on > 4, z_off <= 4), OFF only, both, neither.
Output: Box Figures/rf_analysis/regional_on_off/transition_test_03_12.csv + crosstab with csteps class and STA.
"""
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr
from polarspike import Overview

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
SETS = {4: "A", 5: "B", 6: "C"}
KDIR = ROOT / "32px_15Hz_20mins_shuffle_x4_A_B_C_combined"
LAGS = -800 + 10 * np.arange(100)
FS = 20000
Z = 4


def main():
    d = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    q = d.quality.isel(channel=0).values
    cells = [int(c) for c in d.cell_index.values[q > 10]]
    # RF centre of each cell from its pooled kernel
    centre = {}
    for c in cells:
        K = np.load(KDIR / f"cell_{c}" / "kernel.npy", mmap_mode="r")
        b0, b1 = np.searchsorted(LAGS, -200), np.searchsorted(LAGS, -20)
        A = np.asarray(K[b0:b1], np.float32); B = np.asarray(K[:20], np.float32).mean(0)
        m = np.abs(A - B).mean(0)
        centre[c] = np.unravel_index(np.argmax(m), m.shape)
    print(len(cells), "cells; centres found", flush=True)
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    acc = {c: dict(n=0, on=np.zeros(4), off=np.zeros(4), b=np.zeros(6)) for c in cells}   # b: bright count at lag 0..5
    for si, L in SETS.items():
        r = st.query(f"stimulus_index=={si}").iloc[0]
        trig = r.begin_fr + np.asarray(r.trigger_fr_relative)
        sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                           filters=[("times", ">=", int(trig[0])), ("times", "<", int(trig[-1]))]).to_pandas()
        with h5py.File(f"/mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026/{L}_32px_15Hz_20mins_shuffle_x4.h5", "r") as h:
            N = h["Noise"]
            for c in cells:
                y, x = centre[c]
                s = np.where(N[:, y, x] > 127, 1, -1)
                t = sp[sp.cell_index == c].times.values
                f = np.searchsorted(trig, t, side="right") - 1
                f = f[(f >= 6) & (f < len(s))]
                acc[c]["n"] += len(f)
                for k in range(0, 6):
                    acc[c]["b"][k] += np.sum(s[f - k] == 1)
                for k in range(1, 5):
                    a, b = s[f - k - 1], s[f - k]
                    acc[c]["on"][k - 1] += np.sum((a == -1) & (b == 1))
                    acc[c]["off"][k - 1] += np.sum((a == 1) & (b == -1))
        print("set", L, flush=True)
    rows = []
    for c in cells:
        n = acc[c]["n"]
        if n < 50:
            continue
        # expected transition rates from the cell's own brightness preference at each lag (spike-conditioned
        # marginals, as a linear STA would predict); an excess beyond that = a genuine response to the change
        pb = acc[c]["b"] / n
        exp_on = np.array([(1 - pb[k + 1]) * pb[k] for k in range(1, 5)])
        exp_off = np.array([pb[k + 1] * (1 - pb[k]) for k in range(1, 5)])
        se_on = np.sqrt(exp_on * (1 - exp_on) / n); se_off = np.sqrt(exp_off * (1 - exp_off) / n)
        zon = (acc[c]["on"] / n - exp_on) / se_on; zoff = (acc[c]["off"] / n - exp_off) / se_off
        ko, kf = int(np.argmax(zon)), int(np.argmax(zoff))
        rows.append(dict(cell=c, n_spikes=n, z_on=zon[ko], lag_on_ms=(ko + 1) * 1000 / 15, z_off=zoff[kf],
                         lag_off_ms=(kf + 1) * 1000 / 15))
    T = pd.DataFrame(rows)
    T["transitions"] = np.select([(T.z_on > Z) & (T.z_off > Z), T.z_on > Z, T.z_off > Z],
                                 ["both", "ON only", "OFF only"], "neither")
    S = pd.read_csv(OUT / "sta_vs_csteps_cells.csv")
    S = S[S.recording == "03_12_2026"][["cell", "sta", "csteps"]]
    T = T.merge(S, on="cell", how="left")
    T.to_csv(OUT / "transition_test_03_12.csv", index=False)
    print(T.transitions.value_counts().to_string())
    print(pd.crosstab(T.csteps.fillna("no csteps class"), T.transitions).to_string())
    print("saved")


if __name__ == "__main__":
    main()
