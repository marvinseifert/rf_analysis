"""
Figure F4 (8 Dec 2026): csteps (white, same 8 LEDs as the white noise) are not linear: many cells fire to increments
AND decrements; cells that fire only to increments have ON inputs in their colour STAs. Reads
CACHE/prediction_tests.pkl (build_08: csteps_class).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import CACHE, GREY, INK, OFF_C, ON_C, ONOFF_C, clean, save

CLS_C = {"ON only": ON_C, "OFF only": OFF_C, "ON-OFF": ONOFF_C, "none": "#cccccc"}
BLOCKS = {1: "0 min", 8: "95 min", 17: "232 min"}


def main():
    cc = pd.read_pickle(CACHE / "prediction_tests.pkl")["csteps_class"]
    pred = pd.read_pickle(CACHE / "scf_pred.pkl")
    white_cells = pred[(pred.channel == "white") & (pred.qi > 10)].cell.unique()
    cc = cc[cc.cell.isin(white_cells)]                             # cells with a white RF (QI > 10)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.2]))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.83, bottom=0.27, wspace=0.32)

    for ax, stim in zip(axs[:2], [1, 8]):
        x = cc[cc.stim == stim]
        for k, col in CLS_C.items():
            y = x[x.cls == k]
            ax.scatter(y.dec, y.inc, s=14, color=col, label=f"{k} ({len(y)})", edgecolor="none")
        lim = np.nanpercentile(np.abs(np.r_[x.inc, x.dec]), 99) * 1.1
        ax.plot([-lim, lim], [lim, -lim], color=GREY, lw=0.8, ls="--")
        ax.axhline(0, color=GREY, lw=0.5); ax.axvline(0, color=GREY, lw=0.5)
        ax.set_xlim(-lim / 3, lim); ax.set_ylim(-lim / 3, lim)
        ax.set_xlabel("response to decrements (Hz)"); ax.set_ylabel("response to increments (Hz)")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right", title="csteps class", title_fontsize=7.5)
        ax.set_title(f"{'ab'[stim == 8]}  csteps {BLOCKS[stim]}: increments vs decrements", loc="left")
        clean(ax)
    axs[0].text(0, -0.2, "Each dot = one cell (white RF cells), steps of ±50-100% contrast.\nA linear cell would sit on the dashed line "
                "(response to +c = minus response to -c).\nMost cells sit above it: they fire to both directions (rectified).",
                transform=axs[0].transAxes, fontsize=7.5, va="top", color=INK)

    ax = axs[2]
    order = ["ON only", "ON-OFF", "OFF only"]
    for b, (stim, lab) in enumerate(BLOCKS.items()):
        x = cc[cc.stim == stim]
        for k, cl in enumerate(order):
            y = x[x.cls == cl].colour_on_lobe.dropna()
            pos = b * 4 + k
            v = y.mean() if len(y) else np.nan
            ax.bar(pos, 100 * v, color=CLS_C[cl])
            ax.text(pos, 100 * v + 2, f"{int(y.sum())}/{len(y)}", ha="center", fontsize=7)
        a = x[x.cls == "ON only"].colour_on_lobe.dropna(); o = x[x.cls == "OFF only"].colour_on_lobe.dropna()
        p = stats.fisher_exact([[a.sum(), len(a) - a.sum()], [o.sum(), len(o) - o.sum()]])[1]
        ax.text(b * 4 + 1, 108, f"ON only vs OFF only\np = {p:.2g}", ha="center", fontsize=7)
    ax.set_xticks([b * 4 + 1 for b in range(3)], [f"csteps {l}" for l in BLOCKS.values()])
    ax.set_ylim(0, 122); ax.set_ylabel("% of cells with an ON lobe in a colour STA")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CLS_C[c]) for c in order], labels=order, frameon=False,
              fontsize=7.5, loc="upper right", bbox_to_anchor=(1, 0.9))
    ax.set_title("c  Cells firing only to increments tend to have\n    ON colour inputs (not significant)", loc="left")
    ax.text(0, -0.2, "ON lobe: any LED (610/500/420/365), centre or 256 µm sum, z > 3.\nColour noise = 133-230 min, "
            "so the 0 min block is > 2 h earlier.\nFisher's exact test, ON only vs OFF only.",
            transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    clean(ax)
    fig.suptitle("03/12/2026: csteps responses are rectified, so the linear white STA cannot predict them",
                 x=0.05, ha="left", fontsize=11)
    save(fig, "fig_F4_csteps_rectification", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
