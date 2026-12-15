"""
Figure E2 (15 Dec 2026): RF quality vs amount of 32px white noise shown, 03/12/2026 (sets A, B, C = 3 x 20 min).
Reads CACHE/rf_quality_vs_time.pkl and rf_quality_vs_time_sets.npz (build_15_rf_quality_vs_time.py).

RF cells = SNR > 8 after all 60 min (cells without an RF reach at most ~9, median 4.1).
Panel A: median SNR vs minutes shown (band = middle half of the cells); dashed = growth expected from the extra spikes if
         the RF stayed the same (SNR x sqrt(spikes so far / spikes at 20 min), per cell, median).
Panel B: number of cells passing QI 10 / 20: pipeline QI formula (max / median temporal variance) on the block STAs,
         threshold matched by count to the pipeline QI at 60 min (QI_EQ).
Panel C: how similar the RF is between files, after removing the part of the difference that noise alone explains
         (1 = identical apart from noise): space + time course (lags 67-200 ms) and space only (lags summed); 160 um
         around the 60-min peak. Text: OFF peak time per file (build_07, white_sets.pkl).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CACHE, GREY, INK, clean, save

THR = 8
QI_EQ = {10: 11.14, 20: 21.51}   # block-QI giving the same cell count as pipeline QI >10 / >20 at 60 min (105/107, 98/100 same cells)
C_MAIN, C_EXP, C_2 = "#1b64be", "#999999", "#2e9e6a"


def similarity(z, rf_cells, f60):
    L = z["lags"]
    GY, GX = z["grid"]
    cells = z["cells"]
    idx = np.searchsorted(cells, rf_cells)
    keep = np.all([z[f"n_{k}"][idx] > 500 for k in "ABC"], 0)
    idx = idx[keep]
    yy, xx = np.mgrid[:GY, :GX]
    caus, acaus = (L >= 1) & (L <= 3), L < 0
    out = {}
    for space_only in (False, True):
        for a, b in ("AB", "BC", "AC"):
            vals = []
            for i in idx:
                r60 = f60.loc[cells[i]]
                m = (np.hypot(yy - r60.cy, xx - r60.cx) <= 5).ravel()

                def prep(k):
                    s = z[f"sta_{k}"][i]
                    if space_only:
                        x, nz = s[caus].sum(0)[m], s[acaus].sum(0)[m]
                    else:
                        x, nz = s[caus][:, m].ravel(), s[acaus][:, m]
                    x = x - x.mean()
                    return x, max(1 - (nz - nz.mean()).var() / x.var(), 1e-3)

                xa, ra = prep(a)
                xb, rb = prep(b)
                vals.append((xa @ xb) / np.sqrt((xa @ xa) * (xb @ xb)) / np.sqrt(ra * rb))
            out[(space_only, a + b)] = np.array(vals)
    return out, len(idx)


def main():
    df = pd.read_pickle(CACHE / "rf_quality_vs_time.pkl")
    snr = df.pivot(index="cell", columns="step", values="snr")
    nsp = df.pivot(index="cell", columns="step", values="n_spikes")
    rf = snr.index[snr[60] > THR]
    s, n = snr.loc[rf], nsp.loc[rf]
    t = s.columns.values.astype(float)                      # minutes of noise shown
    exp = s[20].values[:, None] * np.sqrt(n.values / n[20].values[:, None])
    exp[:, :20] = np.nan

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    a = ax[0]
    a.fill_between(t, s.quantile(0.25), s.quantile(0.75), color=C_MAIN, alpha=0.15, lw=0)
    a.plot(t, s.median(), color=C_MAIN, lw=2, label=f"measured (median of {len(rf)} RF cells)")
    a.plot(t, np.nanmedian(exp, 0), "--", color=C_EXP, lw=1.5, label="expected from the extra spikes\nif the RF stayed the same")
    a.axhline(snr.loc[snr.index.difference(rf), 60].median(), color=GREY, lw=0.8, ls=":")
    a.text(1, 3.6, "cells without an RF", ha="left", va="top", color=GREY, fontsize=8)
    for x0, lab in ((0, "file A\n20-40 min"), (20, "file B\n49-69 min"), (40, "file C\n72-92 min")):
        if x0:
            a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
        a.text(x0 + 10, 0.97, lab, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=INK)
    for x0 in (20, 40, 60):
        v = s[x0].median()
        a.plot(x0, v, "o", color=C_MAIN, ms=4)
        a.annotate(f"{v:.1f}", (x0, v), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=8, color=C_MAIN)
    a.set(xlabel="minutes of 32px white noise shown", ylabel="RF quality (peak / noise SD)", xlim=(0, 61), ylim=(0, None))
    top = a.secondary_xaxis("top", functions=(lambda m: m * 0.9, lambda f: f / 0.9))
    top.set_xlabel("frames shown (x1000, 15 Hz)")
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.0), fontsize=8)
    a.set_title("A   quality grows with time, but less than expected after file A")
    clean(a)

    a = ax[1]
    qib = df.pivot(index="cell", columns="step", values="qi_block")
    late = (qib[60] > QI_EQ[20]) & (qib[20] <= QI_EQ[20])   # pass QI 20 only after file A
    a1 = late & (nsp[20] < 100)                              # ... and nearly silent during file A
    for qthr, c in ((10, C_2), (20, C_MAIN)):
        k = (qib > QI_EQ[qthr]).sum(0)
        a.plot(t, k.values, color=c, lw=2, label=f"QI > {qthr}")
        for x0 in (20, 40, 60):
            a.annotate(str(k[x0]), (x0, k[x0]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8, color=c)
    for x0 in (20, 40):
        a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
    a.set(xlabel="minutes of 32px white noise shown", ylabel="cells with an RF", xlim=(0, 61), ylim=(0, 120))
    a.legend(frameon=False, loc="lower right", fontsize=8)
    a.text(0.97, 0.2, f"pipeline QI formula on 32 um blocks,\nthreshold matched to pipeline QI\n{late.sum()} cells pass QI 20 only after 20 min;\n{a1.sum()} of them fired <100 spikes in file A",
           transform=a.transAxes, ha="right", fontsize=8, color=GREY)
    a.set_title("B   cells with an RF (QI)")
    clean(a)

    a = ax[2]
    sim, ncell = similarity(np.load(CACHE / "rf_quality_vs_time_sets.npz"), rf, df[df.step == 60].set_index("cell"))
    pairs = ["AB", "BC", "AC"]
    lab = ["A and B\n(29 min apart)", "B and C\n(23 min apart)", "A and C\n(52 min apart)"]
    for j, (so, c, name) in enumerate(((False, C_MAIN, "space + time course"), (True, C_2, "space only"))):
        v = [sim[(so, p)] for p in pairs]
        x = np.arange(3) + (j - 0.5) * 0.3
        a.bar(x, [np.median(q) for q in v], 0.28, color=c, alpha=0.8, label=name)
        a.errorbar(x, [np.median(q) for q in v], yerr=np.array([[np.median(q) - np.percentile(q, 25),
                                                                   np.percentile(q, 75) - np.median(q)] for q in v]).T,
                   fmt="none", ecolor=INK, lw=0.8, capsize=2)
    a.axhline(1, color=GREY, lw=0.8, ls=":")
    a.set_xticks(range(3), lab, fontsize=8)
    a.set(ylabel="similarity of RF between files\n(1 = same apart from noise)", ylim=(0, 1.45))
    w = pd.read_pickle(CACHE / "white_sets.pkl").groupby("set").peak_ms.median()
    a.text(0.02, 0.98, "OFF peak before the spike: " + ", ".join(f"{k} {-v:.0f} ms" for k, v in w.items())
           + "\n-> the RF gets slower and shifts a little over the hour", transform=a.transAxes, fontsize=8, color=INK, va="top")
    a.legend(frameon=False, loc="upper right", fontsize=8, ncol=2, bbox_to_anchor=(1, 0.86))
    a.set_title(f"C   the RF changes between files ({ncell} cells)")
    clean(a)

    fig.tight_layout()
    save(fig, "E2_rf_quality_vs_time", "E_practical")


if __name__ == "__main__":
    main()
