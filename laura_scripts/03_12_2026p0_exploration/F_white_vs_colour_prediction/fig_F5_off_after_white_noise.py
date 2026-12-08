"""
Figure F5 (8 Dec 2026): scf ON and OFF responses separately, per repeat, in the blocks at 0, 92 and 230 min, for the
SAME cells (scf-responsive in all three blocks; fff_consistency resp). Shows (1) OFF responses reduced through the whole
92 min block (right after the white noise), (2) a short ON boost in the first repeat after either noise.
Reads CACHE/fff_features.pkl, fff_consistency.pkl (B_fullfield_changes/build_01).
ON / OFF = Hz change 0-0.5 s after light on / off vs the 0.5 s before, mean of the 8 LEDs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import BLOCK_C, CACHE, GREY, INK, OFF_C, ON_C, clean, save

W8 = ["660", "610", "560", "535", "500", "460", "420", "365"]
BLOCKS = {0: "0 min (start)", 7: "92 min (0.7 min after white noise)", 16: "230 min (2.2 min after colour noise)"}


def main():
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    sets = [set(cons[(cons.family == "scf") & (cons.stim == s) & cons.resp].cell) for s in BLOCKS]
    cells = sorted(set.intersection(*sets))
    d = f[(f.fam == "scf") & f.stim.isin(BLOCKS) & f.cell.isin(cells)].copy()
    d["on"] = d[[f"on_{w}" for w in W8]].mean(1)
    d["off"] = d[[f"off_{w}" for w in W8]].mean(1)
    per = d.groupby(["stim", "cell", "rep"])[["on", "off", "base"]].mean()
    cell_mean = d.groupby(["stim", "cell"])[["on", "off", "base"]].mean()

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.27, wspace=0.32)
    for ax, what, lab in [(axs[0], "off", "OFF response (Hz)"), (axs[1], "on", "ON response (Hz)")]:
        for k, (stim, name) in enumerate(BLOCKS.items()):
            g = per.loc[stim].groupby("rep")[what]
            ax.errorbar(g.mean().index + 1 + (k - 1) * 0.07, g.mean(), g.sem(), color=BLOCK_C[k], marker="o", ms=4,
                        lw=1.6, capsize=2, label=name)
        ax.set_xticks(range(1, 6)); ax.set_xlabel("scf repeat (32 s each)"); ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
        clean(ax)
    axs[0].set_title("a  OFF responses: reduced through the whole block\n    after the white noise", loc="left")
    axs[1].set_title("b  ON responses: short boost in the first repeat\n    after either noise", loc="left")
    axs[1].legend(frameon=False, fontsize=7.5, loc="upper right")

    ax = axs[2]
    off = cell_mean.off.unstack(0)
    for _, r in off.iterrows():
        ax.plot([0, 1, 2], r[list(BLOCKS)], color="#cccccc", lw=0.6, zorder=1)
    ax.plot([0, 1, 2], off.median()[list(BLOCKS)], color=OFF_C, lw=2.2, marker="o", zorder=3)
    p1 = stats.wilcoxon(off[7] - off[0])[1]; p2 = stats.wilcoxon(off[16] - off[7])[1]
    ax.set_xticks([0, 1, 2], ["0 min", "92 min", "230 min"]); ax.set_ylabel("OFF response per cell (Hz, mean of 5 repeats)")
    lo, hi = np.nanpercentile(off.to_numpy(), [2, 98]); ax.set_ylim(min(0, lo), hi * 1.1)
    ax.set_title(f"c  Same cells: OFF down after white noise\n    (p = {p1:.1g}), back up by 230 min (p = {p2:.1g})", loc="left")
    clean(ax)

    base = cell_mean.base.unstack(0).median()
    axs[0].text(0, -0.2, f"{len(cells)} cells that respond to the scf (repeat reliability p < 0.01) in all three blocks; "
                "mean ± SEM.\nON / OFF = change in firing 0-0.5 s after light on / off (vs the 0.5 s before), mean of the 8 LEDs.\n"
                f"Baseline firing (median): {base[0]:.1f} / {base[7]:.1f} / {base[16]:.1f} Hz at 0 / 92 / 230 min.",
                transform=axs[0].transAxes, fontsize=7.5, va="top", color=INK)
    axs[2].text(0, -0.2, "grey: single cells; blue: median.\np: Wilcoxon signed-rank.", transform=axs[2].transAxes,
                fontsize=7.5, va="top", color=INK)
    fig.suptitle("03/12/2026: OFF responses are reduced after 70 min of white noise; ON is boosted briefly after any noise",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_F5_off_after_white_noise", "F_white_vs_colour_prediction")
    print(len(cells), "cells; OFF median", off.median().round(2).to_dict(), "p", p1, p2)


if __name__ == "__main__":
    main()
