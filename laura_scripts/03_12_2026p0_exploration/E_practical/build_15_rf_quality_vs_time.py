"""
RF quality vs amount of 32px white noise shown (15 Dec 2026): is there any benefit to playing more than one 20-min file?

03/12/2026 Phase_00, white 32px sets A, B, C (stim 4, 5, 6; 18000 frames each at 15 Hz = 20 min; played 20-40, 49-69,
72-92 min). STAs are recomputed here from the spikes (alldata.parquet) and the stimulus files, NOT from the saved
kernels, so they can be added up minute by minute:
    stimulus reduced to 16x16-pixel blocks (32 um, half a check), contrast = mean/255 - 0.5
    spikes counted per frame (trigger to trigger), STA at lags -3..+6 frames (lag k = stimulus k frames BEFORE the spike;
    negative lags = stimulus after the spike = pure noise)
    cumulative over 1-min steps (900 frames), sets in played order A -> B -> C (60 steps)

Quality per cell and step:
    signal = largest |STA| over all blocks at lags 1..5 (67-333 ms before the spike)
    noise  = SD over all blocks at lags -3..-1 (each lag map minus its own spatial mean: removes the non-causal offset)
    snr    = signal / noise   (pure noise gives ~4.5: the maximum of ~15000 values)
qi_block = the pipeline QI formula (max over blocks of the variance over lags / median of it) on these block STAs;
    not the same numbers as the pipeline QI (resolution, smoothing, lags differ) -> fig_E2 matches thresholds by count.
Also the RF centre (block with the peak, at the peak lag) per step -> distance to the 60-min centre.

Output: CACHE/rf_quality_vs_time.pkl  (cell, step, minutes, frames, n_spikes, snr, peak_lag, cy, cx)
        CACHE/rf_quality_vs_time_sets.npz  (STA of each set alone: sta_A/B/C cells x lags x blocks, n_A/B/C spikes)
        CACHE/rf_quality_vs_time_stim/<set>.npy  (reduced stimulus, re-used if present)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import hdf5plugin  # noqa: F401  (needed to read the compressed stimulus files)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

from config import CACHE, ROOT, STIMULI

SETS = {"A": (4, "A_32px_15Hz_20mins_shuffle_x4.h5"), "B": (5, "B_32px_15Hz_20mins_shuffle_x4.h5"),
        "C": (6, "C_32px_15Hz_20mins_shuffle_x4.h5")}
NF = 18000
STEP = 900                     # frames per step (1 min)
B = 16                         # stimulus pixels per block
LAGS = np.arange(-3, 7)        # frames
CAUSAL = (LAGS >= 1) & (LAGS <= 5)
ACAUSAL = LAGS < 0


def reduced_stimulus(name):
    out = CACHE / "rf_quality_vs_time_stim" / f"{name}.npy"
    if out.exists():
        return np.load(out)
    out.parent.mkdir(exist_ok=True)
    f = h5py.File(STIMULI / SETS[name][1], "r")
    d = f["Noise"]
    _, H, W = d.shape
    S = np.zeros((NF, H // B, W // B), np.float32)
    for i in range(0, NF, 282):
        a = d[i:i + 282, :H // B * B, :W // B * B].astype(np.float32)   # drops the last 8 px columns
        S[i:i + len(a)] = a.reshape(len(a), H // B, B, W // B, B).mean((2, 4)) / 255 - 0.5
        print(name, i, end="\r", flush=True)
    np.save(out, S)
    print(name, "stimulus reduced", S.shape, flush=True)
    return S


def main():
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    acc, rows = None, []
    step = 0
    per_set, per_set_n = {}, {}
    prev, prev_n = 0.0, 0.0
    for name, (idx, _) in SETS.items():
        S = reduced_stimulus(name)
        GY, GX = S.shape[1:]
        Sf = S.reshape(NF, -1)
        r = st.query(f"stimulus_index=={idx}").iloc[0]
        edges = r.begin_fr + np.asarray(r.trigger_fr_relative)[:NF + 1]
        sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                           filters=[("times", ">=", int(edges[0])), ("times", "<", int(edges[-1]))]).to_pandas()
        if acc is None:
            cells = np.sort(pq.read_table(ROOT / "alldata.parquet", columns=["cell_index"]).to_pandas().cell_index.unique())
            acc = np.zeros((len(cells), len(LAGS), Sf.shape[1]), np.float64)
            nsp = np.zeros(len(cells))
        ci = np.searchsorted(cells, sp.cell_index.values)
        fi = np.searchsorted(edges, sp.times.values, side="right") - 1
        counts = np.zeros((len(cells), NF), np.float32)
        np.add.at(counts, (ci, fi), 1)
        for s0 in range(0, NF, STEP):
            fr = np.arange(s0, s0 + STEP)                       # spike frames in this step
            nsp += counts[:, fr].sum(1)
            for j, L in enumerate(LAGS):
                sf = fr - L                                     # stimulus frame L frames before the spike
                ok = (sf >= 0) & (sf < NF)
                acc[:, j] += counts[:, fr[ok]] @ Sf[sf[ok]]
            step += 1
            sta = acc / np.maximum(nsp, 1)[:, None, None]
            noise = (sta[:, ACAUSAL] - sta[:, ACAUSAL].mean(2, keepdims=True)).std((1, 2))
            c = sta[:, CAUSAL]
            flat = np.abs(c).reshape(len(cells), -1).argmax(1)
            lag_i, pix = np.unravel_index(flat, c.shape[1:])
            sig = np.abs(c).reshape(len(cells), -1).max(1)
            tv = sta.var(1)                                     # pipeline QI formula: max / median temporal variance
            qi = tv.max(1) / np.maximum(np.median(tv, 1), 1e-20)
            for k, cell in enumerate(cells):
                rows.append(dict(cell=cell, step=step, minutes=step * STEP / 900, frames=step * STEP, n_spikes=nsp[k],
                                 snr=sig[k] / noise[k] if noise[k] > 0 else np.nan, qi_block=qi[k], noise=noise[k], peak=sig[k],
                                 sign=np.sign(c[k, lag_i[k], pix[k]]), peak_lag=LAGS[CAUSAL][lag_i[k]],
                                 cy=pix[k] // GX, cx=pix[k] % GX))
            print(name, step, "median snr", round(float(np.nanmedian(sig / noise)), 2), flush=True)
        per_set[name] = (acc - prev).astype(np.float32)          # summed STA of this set alone
        per_set_n[name] = nsp - prev_n
        prev, prev_n = acc.copy(), nsp.copy()
    np.savez(CACHE / "rf_quality_vs_time_sets.npz", cells=cells, lags=LAGS, grid=np.array([GY, GX]),
             **{f"sta_{k}": v / np.maximum(per_set_n[k], 1)[:, None, None] for k, v in per_set.items()},
             **{f"n_{k}": v for k, v in per_set_n.items()})
    df = pd.DataFrame(rows)
    df.to_pickle(CACHE / "rf_quality_vs_time.pkl")
    print("saved", CACHE / "rf_quality_vs_time.pkl", len(df))


if __name__ == "__main__":
    main()
