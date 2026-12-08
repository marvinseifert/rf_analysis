"""
Figure F12 (8 Dec 2026): wavelength-dependent changes of the scf across the recording, separated into the short-term
white-noise effect (92 vs 0 min) and the slow change (230 vs 0 min).
Same cells in all blocks (scf-responsive at 0, 92 and 230 min; fff_consistency resp), repeats 2-5 (repeat 1 left out:
first-flash artefact at 660 nm after the noise). Response size per LED = the larger of |ON| and |OFF| (Hz, 0-0.5 s after
light on / off vs the 0.5 s before), mean over repeats.
a  response size per LED in each block (median over cells, with 25-75th percentile)
b  change in response size 92 - 0 min per LED (median of per-cell differences, IQR); * Wilcoxon p < 0.05
c  change 230 - 0 min, same
Reads CACHE/fff_features.pkl, fff_consistency.pkl (build_01).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import BLOCK_C, CACHE, GREY, INK, OFF_C, ON_C, WL, WL_COLOUR, clean, save

W8 = [str(w) for w in WL]
BLOCKS = {0: "0 min", 7: "92 min", 16: "230 min"}


def main():
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    cells = sorted(set.intersection(*[set(cons[(cons.family == "scf") & (cons.stim == s) & cons.resp].cell) for s in BLOCKS]))
    d = f[(f.fam == "scf") & f.stim.isin(BLOCKS) & f.cell.isin(cells) & (f.rep >= 1)]
    m = d.groupby(["stim", "cell"]).mean(numeric_only=True)
    size = {s: pd.DataFrame({w: np.maximum(m.loc[s][f"on_{w}"].abs(), m.loc[s][f"off_{w}"].abs()) for w in W8}) for s in BLOCKS}

    fig, AX = plt.subplots(2, 3, figsize=(17, 10.2), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.09, wspace=0.28, hspace=0.45)
    axs = AX[0]
    x = np.arange(8)

    ax = axs[0]
    for k, (s, lab) in enumerate(BLOCKS.items()):
        v = size[s]
        ax.fill_between(x, v.quantile(0.25), v.quantile(0.75), color=BLOCK_C[k], alpha=0.15, lw=0)
        ax.plot(x, v.median(), "o-", color=BLOCK_C[k], lw=2, ms=5, label=lab)
    ax.set_xticks(x, W8)
    for t, c in zip(ax.get_xticklabels(), WL_COLOUR):
        t.set_color(c)
    ax.set_xlabel("LED (nm)"); ax.set_ylabel("response size (Hz; larger of ON / OFF)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("a  Response size per LED (median, 25-75th percentile)", loc="left", fontsize=10.5)
    clean(ax)

    sig = {}
    for ax, s, lab in zip(axs[1:], (7, 16), ("b", "c")):
        ymin, ymax, sig[s] = 0, 0, []
        for i, w in enumerate(W8):
            diff = (size[s][w] - size[0][w]).dropna()
            med, q1, q3 = diff.median(), diff.quantile(0.25), diff.quantile(0.75)
            p = stats.wilcoxon(diff)[1] if (diff != 0).any() else 1
            ax.bar(i, med, 0.7, color=WL_COLOUR[i], alpha=0.8)
            ax.plot([i, i], [q1, q3], color=INK, lw=0.8)
            if p < 0.05:
                sig[s].append(w)
                ax.text(i, (q3 + 0.4) if med >= 0 else (q1 - 0.4), "*", ha="center", va="bottom" if med >= 0 else "top",
                        fontsize=14)
            ymin, ymax = min(ymin, q1), max(ymax, q3)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xticks(x, W8)
        for t, c in zip(ax.get_xticklabels(), WL_COLOUR):
            t.set_color(c)
        ax.set_xlabel("LED (nm)"); ax.set_ylabel("change in response size from 0 min\n(Hz, median per cell; line = IQR)")
        ax.set_ylim(ymin - 2, ymax + 2)
        clean(ax)
    axs[1].set_title("b  92 minus 0 min (after the white noise):\n    smaller at " + ", ".join(
        w for w in sig[7] if (size[7][w] - size[0][w]).median() < 0) + " nm", loc="left", fontsize=10.5)
    axs[2].set_title("c  230 minus 0 min (the slow change):\n    larger at " + ", ".join(
        w for w in sig[16] if (size[16][w] - size[0][w]).median() > 0) + " nm", loc="left", fontsize=10.5)
    print({s: sig[s] for s in sig})
    ylo = min(axs[1].get_ylim()[0], axs[2].get_ylim()[0]); yhi = max(axs[1].get_ylim()[1], axs[2].get_ylim()[1])
    for ax in axs[1:]:
        ax.set_ylim(ylo, yhi)

    # second row: red (660+610) vs UV (365), ON and OFF separately, across the blocks
    AX[1, 0].axis("off")
    AX[1, 0].text(0, 0.95, "d, e: red LEDs (660 + 610 nm, mean of the two) vs\nthe UV LED (365 nm), ON and OFF separately.\n"
                  "Median over the same cells, line = IQR;\n* = differs from 0 min (Wilcoxon, p < 0.05).\n\n"
                  "The LEDs map onto the cones only roughly:\n660/610 nm mostly drive the red cones (610 also\n"
                  "some green); 365 nm mostly the UV cones.",
                  transform=AX[1, 0].transAxes, fontsize=10, va="top", color=INK)
    tx = np.array([0, 92, 230])
    for ax, kind, lab in ((AX[1, 1], "on", "d  ON responses: red vs UV"), (AX[1, 2], "off", "e  OFF responses: red vs UV")):
        for name, ws, col, dx in (("red (660 + 610)", ["660", "610"], "#c0392b", -4), ("UV (365)", ["365"], "#5b2c83", 4)):
            v = {st: m.loc[st][[f"{kind}_{w}" for w in ws]].mean(1) for st in BLOCKS}
            med = [v[st].median() for st in BLOCKS]
            q1 = [v[st].quantile(0.25) for st in BLOCKS]; q3 = [v[st].quantile(0.75) for st in BLOCKS]
            ax.errorbar(tx + dx, med, [np.array(med) - q1, np.array(q3) - med], color=col, marker="o", ms=6, lw=2,
                        capsize=3, label=name)
            for k, st in enumerate(list(BLOCKS)[1:], start=1):
                diff = (v[st] - v[0]).dropna()
                if (diff != 0).any() and stats.wilcoxon(diff)[1] < 0.05:
                    ax.text(tx[k] + dx, q3[k] + 0.5, "*", ha="center", va="bottom", fontsize=14, color=col)
            print(kind, name, [round(x, 1) for x in med])
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(tx, ["0 min", "92 min\n(after white)", "230 min\n(after colour)"])
        ax.set_ylabel(f"{kind.upper()} response (Hz, median per cell)")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        ax.set_title(lab, loc="left", fontsize=10.5)
        clean(ax)
    ylo = min(a.get_ylim()[0] for a in AX[1, 1:]); yhi = max(a.get_ylim()[1] for a in AX[1, 1:])
    for a in AX[1, 1:]:
        a.set_ylim(ylo, yhi)

    fig.text(0.05, 0.015, f"Same {len(cells)} cells in every block (reliable scf responses at 0, 92 and 230 min); repeats 2-5 "
             "(repeat 1 left out: first-flash artefact at 660 nm after each noise). * = change differs from 0 (Wilcoxon, p < 0.05).",
             fontsize=8.5, color=INK)
    fig.suptitle("03/12/2026: two wavelength-dependent changes in the scf - a temporary drop at middle/short wavelengths "
                 "after the white noise (OFF), and slow growth at the long end", x=0.05, ha="left", fontsize=12)
    save(fig, "fig_F12_wavelength_changes", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
