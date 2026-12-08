"""
Figure F2 (8 Dec 2026): how well white vs colour STAs rank the full-field responses, how reliable and how stable the
full-field responses are, and the after-effect right after the noise. Reads CACHE/prediction_tests.pkl (build_08).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from config import BLOCK_C, CACHE, GREY, INK, clean, save

COLOUR = "#2e9e6a"


def main():
    d = pd.read_pickle(CACHE / "prediction_tests.pkl")
    g, ceil, btw, rep = d["grid"], d["ceiling"].set_index("block"), d["between"], d["repeats"]

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.83, bottom=0.27, wspace=0.3)

    # a: rho per block
    ax = axs[0]
    blocks = ["scf 92", "scf 230", "csteps 95", "csteps 232"]
    w = g[g.scale == "wide"].set_index(["block", "predictor"]).rho
    c = g[g.scale == "centre"].set_index(["block", "predictor"]).rho
    for k, b in enumerate(blocks):
        for j, (who, colr) in enumerate([("white", GREY), ("colour", COLOUR)]):
            x = k + (j - 0.5) * 0.36
            ax.bar(x, w[(b, who)], width=0.34, color=colr)
            ax.plot(x, c[(b, who)], "o", ms=4, mfc="white", mec=INK, mew=0.8)
            ax.text(x, max(w[(b, who)], c[(b, who)]) + 0.02, f"{w[(b, who)]:.2f}", ha="center", fontsize=7)
        ax.plot([k - 0.4, k + 0.4], [ceil.loc[b, "ceiling"]] * 2, color=INK, lw=1, ls=":")
    ax.set_xticks(range(4), [b.replace(" ", "\n") + " min" for b in blocks])
    ax.set_ylim(0, 1.02); ax.set_ylabel("Spearman rho, measured vs predicted")
    ax.legend(handles=[Patch(color=GREY, label="white STA"), Patch(color=COLOUR, label="colour STA(s)"),
                       plt.Line2D([], [], color=INK, ls=":", label="ceiling (repeat reliability)"),
                       plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="centre only (64 µm)")],
              frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 0.72), ncol=2)
    ax.set_title("a  How well each STA ranks the full-field responses", loc="left")
    ax.text(0, -0.2, "Bars: STA summed within 256 µm. scf: each LED's own colour STA;\ncsteps (white steps): sum of the 4 colour STAs. "
            "rho over every cell × LED (scf) or cell\n(csteps); 1 = perfect ranking, 0 = no relation. Ceiling = how well the block's\nown repeats agree with each other: nothing can do better.",
            transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    clean(ax)

    # b: stability between blocks
    ax = axs[1]
    pairs = [("scf", 0, 7, "0↔92"), ("scf", 7, 16, "92↔230"), ("scf", 16, 26, "230↔406"),
             ("csteps", 1, 8, "0↔95"), ("csteps", 8, 17, "95↔232"), ("csteps", 17, 27, "232↔408")]
    for k, (fam, a, b, lab) in enumerate(pairs):
        r = btw[(btw.fam == fam) & (btw.stim_a == a) & (btw.stim_b == b)].rho.iloc[0]
        ax.bar(k + (k >= 3) * 0.6, r, color="#9dc8f7" if fam == "scf" else "#1b64be")
        ax.text(k + (k >= 3) * 0.6, r + 0.015, f"{r:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks([k + (k >= 3) * 0.6 for k in range(6)], [p[3] for p in pairs], fontsize=8)
    ax.axhline(w[("scf 230", "colour")], color=COLOUR, ls="--", lw=1)
    ax.text(-0.4, w[("scf 230", "colour")] + 0.015, "colour STA → scf 230 (panel a)", color=COLOUR, fontsize=7.5, ha="left")
    ax.set_ylim(0, 0.75); ax.set_ylabel("Spearman rho between blocks")
    ax.text(1, 0.71, "scf (per LED)", fontsize=8, ha="center")
    ax.text(4.6, 0.71, "csteps", fontsize=8, ha="center")
    ax.set_title("b  Same cells, different blocks (min)", loc="left")
    ax.text(0, -0.2, "Same measure (ON minus OFF) for the same cell (× LED) in two blocks.\n"
            "The scf changes a lot over the recording: the colour STA predicts\nthe 230 min scf better than the 92 min scf does.",
            transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    clean(ax)

    # c: after-effect over repeats
    ax = axs[2]
    labs = {0: "0 min (start)", 7: "92 min (0.7 min after white noise)", 16: "230 min (2.2 min after colour noise)", 26: "406 min"}
    for k, (stim, lab) in enumerate(labs.items()):
        r = rep[rep.stim == stim].groupby("rep").on_minus_off
        m, se = r.mean(), r.sem()
        ax.errorbar(m.index + 1 + (k - 1.5) * 0.06, m, se, color=BLOCK_C[k], marker="o", ms=4, lw=1.5, capsize=2, label=lab)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(range(1, 6)); ax.set_xlabel("scf repeat (32 s each)")
    ax.set_ylabel("ON minus OFF (Hz, mean of 8 LEDs)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("c  After-effect right after the noise", loc="left")
    ax.text(0, -0.2, "Responsive cells (mean ± SEM). Right after the white noise the\nfirst repeat is "
            "ON-shifted; by repeat 3\n(~1.8 min after the noise) it has settled. A smaller shift\nfollows the colour noise.",
            transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    clean(ax)

    fig.suptitle("03/12/2026: predicting scf and csteps from the STAs: ranking, reliability, stability, after-effect",
                 x=0.05, ha="left", fontsize=11)
    save(fig, "fig_F2_prediction_grid", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
