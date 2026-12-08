"""
Figure F3 (8 Dec 2026): the white STA over the 70 min of white noise (sets A 20-40, B 49-69, C 72-92 min; dark gaps of
~9 and ~3 min in between, probably). Reads CACHE/white_sets.pkl (build_07). Cells with a clear RF in all 3 sets
(|z| > 5 at the centre).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import CACHE, GREY, INK, clean, save

LAGS = -400 + 10 * np.arange(46)
SET_C = {"A": "#9dc8f7", "B": "#257de0", "C": "#0b2f5e"}
SET_LAB = {"A": "A 20-40 min", "B": "B 49-69 min", "C": "C 72-92 min"}


def main():
    d = pd.read_pickle(CACHE / "white_sets.pkl")
    d = d.groupby("cell").filter(lambda g: len(g) == 3 and (g.snr > 5).all())
    n = d.cell.nunique()

    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.82, bottom=0.27, wspace=0.38)

    ax = axs[0]
    ref = d[d.set == "A"].set_index("cell").amp.abs()
    for s in "ABC":
        x = d[d.set == s]
        tc = np.stack([t / ref[c] for t, c in zip(x.tc, x.cell)])
        ax.plot(LAGS, np.median(tc, 0), color=SET_C[s], lw=1.8, label=SET_LAB[s])
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("time before spike (ms)"); ax.set_ylabel("centre STA (median, set A peak = 1)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("a  White STA at the RF centre", loc="left")
    clean(ax)

    for ax, (m, lab, scale) in zip(axs[1:], [("peak_ms", "peak time (ms before spike)", 1),
                                             ("amp", "STA per spike (% of set A)", None),
                                             ("n_spikes", "spikes (% of set A)", None)]):
        w = d.pivot(index="cell", columns="set", values=m)
        if m == "amp":
            w = w.abs()
        if scale is None:
            w = 100 * w.div(w.A, axis=0)
        for _, r in w.iterrows():
            ax.plot([0, 1, 2], r[list("ABC")], color="#cccccc", lw=0.5, zorder=1)
        med = w.median()
        ax.plot([0, 1, 2], med[list("ABC")], color=INK, lw=2, marker="o", zorder=3)
        p = stats.wilcoxon(w.C - w.A)[1]
        ax.set_xticks([0, 1, 2], list("ABC")); ax.set_ylabel(lab)
        lo, hi = np.nanpercentile(w.to_numpy(), [3, 97]); ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        diff = med.C - med.A
        unit = "ms" if m == "peak_ms" else "%"
        ax.set_title(f"{'bcd'[['peak_ms', 'amp', 'n_spikes'].index(m)]}  A → C: {diff:+.0f} {unit} (p = {p:.0g})", loc="left")
        clean(ax)
    axs[1].text(0, -0.2, "grey: single cells; black: median.\np: Wilcoxon signed-rank, C vs A.", transform=axs[1].transAxes,
                fontsize=7.5, va="top", color=INK)
    axs[0].text(0, -0.2, f"{n} cells with a clear white RF in all 3 sets.\nSTA summed within 64 µm of the RF centre.",
                transform=axs[0].transAxes, fontsize=7.5, va="top", color=INK)
    axs[2].text(0, -0.2, "Light adaptation would make the STA faster\n(earlier peak). It gets slower instead, with\nless signal per spike and more spikes.",
                transform=axs[2].transAxes, fontsize=7.5, va="top", color=INK)
    fig.suptitle("03/12/2026: the white STA changes over the 70 min of white noise (sets A, B, C)", x=0.05, ha="left", fontsize=11)
    save(fig, "fig_F3_white_sets", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
