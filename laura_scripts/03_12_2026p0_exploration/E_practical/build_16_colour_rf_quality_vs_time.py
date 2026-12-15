"""
RF quality vs amount of colour noise shown (15 Dec 2026), the colour version of build_15 (white).

03/12/2026 Phase_00 colour noise, stim 12-15 = files A-D (the same 32px spatial noise movies as the white sets,
18000 frames each, 133-230 min). The LED switches every 900 frames (1 min) in the order
610, 500, 420, 365, 365, 413, 500, 610 (looped, restarting with every file; 413 = the 420 LED) -> 20 blocks per
file, 5 per LED -> each LED gets 5 min per file, 20 min in total.

Spikes used as in rf_torch (colour_sequence.split_spikes_by_colour): the whole STA window (12 frames = 800 ms before
to 3 frames = 200 ms after the spike) must lie inside one run of the same LED (adjacent blocks of the same LED, e.g.
365 365, form one run). STA as build_15: 16x16-pixel blocks, lags -3..+6 frames, cumulative after every block.
Metrics per LED, cell and block step: snr (peak |STA| lags 1-5 / SD at lags -3..-1) and qi_block (pipeline QI formula).

Output: CACHE/colour_rf_quality_vs_time.pkl  (led, cell, step = minutes of that LED, file, n_spikes, snr, qi_block, sign)
        CACHE/colour_rf_quality_vs_time_sets.npz  (STA of each file alone per LED: sta_<led>_<file>, n_<led>_<file>)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

from build_15_rf_quality_vs_time import ACAUSAL, CAUSAL, LAGS, NF, SETS, reduced_stimulus
from config import CACHE, ROOT

FILES = {"A": 12, "B": 13, "C": 14, "D": 15}
SETS.setdefault("D", (None, "D_32px_15Hz_20mins_shuffle_x4.h5"))       # stimulus file for set D
PATTERN = ["610", "500", "420", "365", "365", "420", "500", "610"]   # 413 written as 420 (same LED)
LEDS = ["610", "500", "420", "365"]
BLOCK = 900
PRE, POST = 12, 3            # frames of the STA window before / after the spike (800 / 200 ms)


def metrics(acc, nsp):
    sta = acc / np.maximum(nsp, 1)[:, None, None]
    noise = (sta[:, ACAUSAL] - sta[:, ACAUSAL].mean(2, keepdims=True)).std((1, 2))
    c = sta[:, CAUSAL]
    flat = np.abs(c).reshape(len(c), -1)
    sig = flat.max(1)
    sign = np.sign(c.reshape(len(c), -1)[np.arange(len(c)), flat.argmax(1)])
    tv = sta.var(1)
    qi = tv.max(1) / np.maximum(np.median(tv, 1), 1e-20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sig / noise, qi, sign


def main():
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    cells = np.sort(pq.read_table(ROOT / "alldata.parquet", columns=["cell_index"]).to_pandas().cell_index.unique())
    colours = np.array([PATTERN[b % len(PATTERN)] for b in range(NF // BLOCK)])
    run_id = np.concatenate([[0], np.cumsum(colours[1:] != colours[:-1])])
    acc = {led: None for led in LEDS}
    nsp = {led: np.zeros(len(cells)) for led in LEDS}
    step = {led: 0 for led in LEDS}
    per_file = {}
    rows = []
    for fname, idx in FILES.items():
        S = reduced_stimulus(fname)
        Sf = S.reshape(NF, -1)
        GY, GX = S.shape[1:]
        r = st.query(f"stimulus_index=={idx}").iloc[0]
        edges = r.begin_fr + np.asarray(r.trigger_fr_relative)[:NF + 1]
        sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                           filters=[("times", ">=", int(edges[0])), ("times", "<", int(edges[-1]))]).to_pandas()
        ci = np.searchsorted(cells, sp.cell_index.values)
        fi = np.searchsorted(edges, sp.times.values, side="right") - 1
        counts = np.zeros((len(cells), NF), np.float32)
        np.add.at(counts, (ci, fi), 1)
        start = {led: (None if acc[led] is None else acc[led].copy(), nsp[led].copy()) for led in LEDS}
        for b, led in enumerate(colours):
            runs = np.flatnonzero(run_id == run_id[b])
            r0, r1 = runs[0] * BLOCK, (runs[-1] + 1) * BLOCK
            fr = np.arange(b * BLOCK, (b + 1) * BLOCK)
            fr = fr[(fr - PRE >= r0) & (fr + POST < r1)]                  # whole window inside the run
            if acc[led] is None:
                acc[led] = np.zeros((len(cells), len(LAGS), Sf.shape[1]), np.float64)
            nsp[led] += counts[:, fr].sum(1)
            for j, L in enumerate(LAGS):
                acc[led][:, j] += counts[:, fr] @ Sf[fr - L]
            step[led] += 1
            snr, qi, sign = metrics(acc[led], nsp[led])
            rows.append(pd.DataFrame(dict(led=led, cell=cells, step=step[led], file=fname, n_spikes=nsp[led].copy(),
                                          snr=snr, qi_block=qi, sign=sign)))
            print(fname, b, led, step[led], "median snr", round(float(np.nanmedian(snr)), 2), flush=True)
        for led in LEDS:
            a0, n0 = start[led]
            n = nsp[led] - n0
            per_file[f"sta_{led}_{fname}"] = ((acc[led] - (0 if a0 is None else a0)) / np.maximum(n, 1)[:, None, None]
                                              ).astype(np.float32)
            per_file[f"n_{led}_{fname}"] = n
    np.savez(CACHE / "colour_rf_quality_vs_time_sets.npz", cells=cells, lags=LAGS, grid=np.array([GY, GX]), **per_file)
    df = pd.concat(rows, ignore_index=True)
    df.to_pickle(CACHE / "colour_rf_quality_vs_time.pkl")
    print("saved", CACHE / "colour_rf_quality_vs_time.pkl", len(df))


if __name__ == "__main__":
    main()
