"""
4px 660 nm noise, shuffle vs no-shuffle (15 Dec 2026), 03/12/2026 Phase_00:
    stim 20 A shuffle (264.7 min), 21 A no-shuffle (288.5), 22 B shuffle (311.3), 23 C shuffle (332.6); 20 min each.
    No-shuffle = fixed 4px grid (8 um checks); shuffle = 4px checks with the grid shifted by 0-3 px every frame.
    The chip was re-seated just before stim 20 (unit identity vs earlier stimuli not guaranteed); firing rises
    from 20 to 23 (cell 58: 311, 2751, 6126, 6767 spikes).

STAs from spikes (alldata.parquet) + stimulus files (stimuli_Nov_2026), as build_15: stimulus averaged in 4x4-pixel
blocks (8 um = one no-shuffle check), lags -3..+6 frames (67 ms); then scored on 2x2 blocks of those (16 um):
    snr = peak |STA| at lags 1-5 / SD at lags -3..-1 (each lag map minus its spatial mean)
    chance: the same with the cell's spike counts shifted in time by half the stimulus (keeps bursts)
    matched: B and C with each cell's spikes randomly thinned to its no-shuffle count (binomial, 5 draws, median snr)
Output: CACHE/4px_shuffle_vs_no_shuffle.pkl (cell, stim, n_spikes, snr, snr_chance, peak_lag, cy, cx, sign)
        CACHE/4px_shuffle_vs_no_shuffle_matched.pkl (cell, stim, snr_matched)
        CACHE/4px_sta/<stim>.npz (STAs of selected cells, 8 um blocks, for figures)
        CACHE/rf_quality_vs_time_stim/<name>_8um.npy (reduced stimuli)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

from config import CACHE, ROOT, STIMULI

STIMS = {20: ("A_shuffle", "A_4px_15Hz_20mins_shuffle_x4.h5"), 21: ("A_no_shuffle", "A_4px_15Hz_20mins_no_shuffle.h5"),
         22: ("B_shuffle", "B_4px_15Hz_20mins_shuffle_x4.h5"), 23: ("C_shuffle", "C_4px_15Hz_20mins_shuffle_x4.h5")}
NF, B = 18000, 4
LAGS = np.arange(-3, 7)
CAUSAL, ACAUSAL = (LAGS >= 1) & (LAGS <= 5), LAGS < 0
KEEP = [58, 282, 14, 135]
N_DRAW = 5
rng = np.random.default_rng(0)


def reduced(name, fname):
    out = CACHE / "rf_quality_vs_time_stim" / f"{name}_8um.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    out.parent.mkdir(exist_ok=True)
    d = h5py.File(STIMULI / fname, "r")["Noise"]
    _, H, W = d.shape
    S = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(NF, H // B, W // B))
    for i in range(0, NF, 282):
        a = d[i:i + 282].astype(np.float32)
        S[i:i + len(a)] = a.reshape(len(a), H // B, B, W // B, B).mean((2, 4)) / 255 - 0.5
    S.flush()
    print(name, "stimulus reduced", S.shape, flush=True)
    return np.load(out, mmap_mode="r")


def sta(counts, Sf):
    """counts: cells x NF -> STA cells x lags x pixels (divided by spikes)."""
    acc = np.zeros((counts.shape[0], len(LAGS), Sf.shape[1]), np.float32)
    for j, L in enumerate(LAGS):
        fr = np.arange(max(L, 0), NF + min(L, 0))                # spike frame fr, stimulus frame fr - L
        acc[:, j] = counts[:, fr] @ Sf[fr - L]
    return acc / np.maximum(counts.sum(1), 1)[:, None, None]


def score(a, gy, gx):
    """snr on 16 um blocks (2x2 of the 8 um blocks)."""
    n, T, _ = a.shape
    a = a.reshape(n, T, gy, gx)[:, :, :gy // 2 * 2, :gx // 2 * 2]
    a = a.reshape(n, T, gy // 2, 2, gx // 2, 2).mean((3, 5)).reshape(n, T, -1)
    noise = (a[:, ACAUSAL] - a[:, ACAUSAL].mean(2, keepdims=True)).std((1, 2))
    c = a[:, CAUSAL]
    flat = np.abs(c).reshape(n, -1)
    arg = flat.argmax(1)
    lag_i, pix = np.unravel_index(arg, c.shape[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = flat.max(1) / noise
    return snr, LAGS[CAUSAL][lag_i], pix // (gx // 2), pix % (gx // 2), np.sign(c.reshape(n, -1)[np.arange(n), arg])


def main():
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    cells = np.sort(pq.read_table(ROOT / "alldata.parquet", columns=["cell_index"]).to_pandas().cell_index.unique())
    rows, mrows, counts_all = [], [], {}
    for idx, (name, fname) in STIMS.items():
        S = reduced(name, fname)
        gy, gx = S.shape[1:]
        Sf = np.asarray(S).reshape(NF, -1)
        r = st.query(f"stimulus_index=={idx}").iloc[0]
        edges = r.begin_fr + np.asarray(r.trigger_fr_relative)[:NF + 1]
        sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                           filters=[("times", ">=", int(edges[0])), ("times", "<", int(edges[-1]))]).to_pandas()
        counts = np.zeros((len(cells), NF), np.float32)
        np.add.at(counts, (np.searchsorted(cells, sp.cell_index.values),
                           np.searchsorted(edges, sp.times.values, side="right") - 1), 1)
        counts_all[idx] = counts
        a = sta(counts, Sf)
        snr, lag, cy, cx, sign = score(a, gy, gx)
        snr_c = score(sta(np.roll(counts, NF // 2, axis=1), Sf), gy, gx)[0]
        keep = np.searchsorted(cells, KEEP)
        (CACHE / "4px_sta").mkdir(exist_ok=True)
        np.savez(CACHE / "4px_sta" / f"{name}.npz", cells=cells[keep], sta=a[keep], lags=LAGS, grid=np.array([gy, gx]),
                 n=counts[keep].sum(1))
        rows.append(pd.DataFrame(dict(cell=cells, stim=name, n_spikes=counts.sum(1), snr=snr, snr_chance=snr_c,
                                      peak_lag=lag, cy=cy, cx=cx, sign=sign)))
        print(name, "median snr", round(float(np.nanmedian(snr)), 2), "chance", round(float(np.nanmedian(snr_c)), 2),
              "cell 58:", round(float(snr[keep[0]]), 1), flush=True)
        if idx in (22, 23):                                     # spike-matched to the no-shuffle count
            target = counts_all[21].sum(1)
            p = np.clip(target / np.maximum(counts.sum(1), 1), 0, 1)
            draws = []
            for _ in range(N_DRAW):
                thin = rng.binomial(counts.astype(np.int64), p[:, None]).astype(np.float32)
                draws.append(score(sta(thin, Sf), gy, gx)[0])
            mrows.append(pd.DataFrame(dict(cell=cells, stim=name, snr_matched=np.nanmedian(draws, 0))))
        del Sf, S
    pd.concat(rows, ignore_index=True).to_pickle(CACHE / "4px_shuffle_vs_no_shuffle.pkl")
    pd.concat(mrows, ignore_index=True).to_pickle(CACHE / "4px_shuffle_vs_no_shuffle_matched.pkl")
    print("saved")


if __name__ == "__main__":
    main()
