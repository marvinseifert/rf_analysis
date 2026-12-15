"""
RF quality vs minutes of 32px white noise in other recordings (15 Dec 2026): the 03/12 analysis (build_15) for
comparison. In all of these ONE 20-min file is played 3x IDENTICALLY (repeats add spikes but no new frames).

    python build_17_rf_quality_vs_time_14_08.py [TAG ...]      (no TAG = all recordings in RECS)

Same method as build_15: 16x16-pixel blocks (32 um), lags -3..+6 frames, cumulative in 1-min steps;
snr = peak |STA| lags 1-5 / SD at lags -3..-1, qi_block = pipeline QI formula; STA of each repeat alone saved.
At 20 Hz a frame is 50 ms (lags 1-5 = 50-250 ms), at 15 Hz 67 ms (67-333 ms).
Spikes and triggers are both in samples of the recording's own rate (22/07 = 10 kHz), so no conversion is needed.

Output per TAG: CACHE/rf_quality_vs_time_<TAG>.pkl, CACHE/rf_quality_vs_time_<TAG>_sets.npz
                CACHE/rf_quality_vs_time_stim/<stimulus file stem>_<folder>.npy (reduced stimulus)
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

from build_15_rf_quality_vs_time import ACAUSAL, B, CAUSAL, LAGS
from config import CACHE

NAS = Path("/mnt/mea_nas/Laura")
JULY, OCT = NAS / "stimuli/stimuli_July_2026", NAS / "stimuli/stimuli_Oct_2026"
# tag: (phase, stimulus index, stimulus file, frames per repeat, frame rate, repeats, start min, note)
RECS = {
    "14_08_2026": ("Phase_00", 6, JULY / "32px_15Hz_20mins_shuffle_x4.h5", 18000, 15, 3, 124, "not dark-adapted, RPE off; after 105 min 8px noise"),
    "07_08_2026": ("Phase_00", 3, JULY / "32px_15Hz_20mins_shuffle_x4.h5", 18000, 15, 3, 12, "not dark-adapted, RPE on"),
    "12_08_2026": ("Phase_00", 3, JULY / "32px_15Hz_20mins_shuffle_x4.h5", 18000, 15, 3, 8, "not dark-adapted, RPE on"),
    "22_07_2026": ("Phase_01", 14, JULY / "32px_15Hz_20mins_shuffle_x4.h5", 18000, 15, 3, 294, "10 kHz, Phase_01 sort"),
    "22_10_2026": ("Phase_00", 4, OCT / "32px_15Hz_20mins_shuffle_x4.h5", 18000, 15, 3, 18, "Oct file 800x1024"),
    "13_08_2026": ("Phase_02", 4, JULY / "32px_20Hz_20mins_shuffle_x4.h5", 24000, 20, 3, 18, "20 Hz"),
    "01_10_2026": ("Phase_00", 4, JULY / "32px_20Hz_20mins_shuffle_x4.h5", 24000, 20, 3, 18, "20 Hz"),
}


def reduced_stimulus(stim_file, nf):
    out = CACHE / "rf_quality_vs_time_stim" / f"{stim_file.stem}_{stim_file.parent.name}.npy"
    if out.exists():
        return np.load(out)
    out.parent.mkdir(exist_ok=True)
    d = h5py.File(stim_file, "r")["Noise"]
    n, H, W = d.shape
    assert n == nf, (n, nf)
    S = np.zeros((nf, H // B, W // B), np.float32)
    for i in range(0, nf, 500):
        a = d[i:i + 500, :H // B * B, :W // B * B].astype(np.float32)
        S[i:i + len(a)] = a.reshape(len(a), H // B, B, W // B, B).mean((2, 4)) / 255 - 0.5
    np.save(out, S)
    print("stimulus reduced", out.name, S.shape, flush=True)
    return S


def run(tag):
    phase, stim_idx, stim_file, nf, fps, n_rep, _, _ = RECS[tag]
    root = NAS / f"zebrafish_{tag}" / phase
    step_f = 60 * fps                                           # frames per 1-min step
    S = reduced_stimulus(stim_file, nf)
    GY, GX = S.shape[1:]
    Sf = S.reshape(nf, -1)
    r = Overview.Recording.load(root / "overview").stimulus_df.query(f"stimulus_index=={stim_idx}").iloc[0]
    edges = r.begin_fr + np.asarray(r.trigger_fr_relative)[:n_rep * nf + 1]
    assert len(edges) == n_rep * nf + 1, len(edges)
    cells = np.sort(pq.read_table(root / "alldata.parquet", columns=["cell_index"]).to_pandas().cell_index.unique())
    sp = pq.read_table(root / "alldata.parquet", columns=["cell_index", "times"],
                       filters=[("times", ">=", int(edges[0])), ("times", "<", int(edges[-1]))]).to_pandas()
    counts = np.zeros((len(cells), n_rep * nf), np.float32)
    np.add.at(counts, (np.searchsorted(cells, sp.cell_index.values),
                       np.searchsorted(edges, sp.times.values, side="right") - 1), 1)

    acc = np.zeros((len(cells), len(LAGS), Sf.shape[1]), np.float64)
    nsp = np.zeros(len(cells))
    prev, prev_n, per = 0.0, 0.0, {}
    rows, step = [], 0
    for rep in range(n_rep):
        for s0 in range(0, nf, step_f):
            fr = np.arange(s0, min(s0 + step_f, nf))            # frame within the noise file
            c = counts[:, rep * nf + fr]
            nsp += c.sum(1)
            for j, L in enumerate(LAGS):
                sf = fr - L
                ok = (sf >= 0) & (sf < nf)
                acc[:, j] += c[:, ok] @ Sf[sf[ok]]
            step += 1
            sta = acc / np.maximum(nsp, 1)[:, None, None]
            noise = (sta[:, ACAUSAL] - sta[:, ACAUSAL].mean(2, keepdims=True)).std((1, 2))
            cs = sta[:, CAUSAL]
            flat = np.abs(cs).reshape(len(cells), -1)
            arg = flat.argmax(1)
            lag_i, pix = np.unravel_index(arg, cs.shape[1:])
            tv = sta.var(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                snr = flat.max(1) / noise
                qi = tv.max(1) / np.median(tv, 1)
            rows.append(pd.DataFrame(dict(cell=cells, step=step, minutes=step, n_spikes=nsp.copy(), snr=snr, noise=noise, peak=flat.max(1),
                                          qi_block=qi, sign=np.sign(cs.reshape(len(cells), -1)[np.arange(len(cells)), arg]),
                                          peak_lag=LAGS[CAUSAL][lag_i], cy=pix // GX, cx=pix % GX)))
        per[f"R{rep + 1}"] = (acc - prev).astype(np.float32)
        per[f"nR{rep + 1}"] = nsp - prev_n
        prev, prev_n = acc.copy(), nsp.copy()
        print(tag, "repeat", rep + 1, "median snr", round(float(np.nanmedian(snr)), 2), flush=True)
    np.savez(CACHE / f"rf_quality_vs_time_{tag}_sets.npz", cells=cells, lags=LAGS, grid=np.array([GY, GX]),
             **{f"sta_R{k}": per[f"R{k}"] / np.maximum(per[f"nR{k}"], 1)[:, None, None] for k in range(1, n_rep + 1)},
             **{f"n_R{k}": per[f"nR{k}"] for k in range(1, n_rep + 1)})
    df = pd.concat(rows, ignore_index=True)
    df.to_pickle(CACHE / f"rf_quality_vs_time_{tag}.pkl")
    print("saved", CACHE / f"rf_quality_vs_time_{tag}.pkl", len(df), flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:] or list(RECS):
        run(t)
