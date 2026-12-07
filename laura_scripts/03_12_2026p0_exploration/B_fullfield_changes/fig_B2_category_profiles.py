"""
Figure B2 - what each of the 6 categories does across the recording (03/12/2026 Phase_00). One row per category:

1-2  scf ON and OFF tuning curves (Hz above the 0.5 s before, LEDs long -> short) at 0 / 92 / 230 / 406 min
3    scf and csteps ON/OFF index per block (both stimuli change the same way)
4    firing rate across the recording, each cell divided by its own mean (median of the category); shaded = chip out
5-7  mean scf, csteps and chirp responses per block (each cell scaled to its max over the 4 blocks; top to bottom
     0 / 92 / 230 / 406 min)
406 min comes after the chip was re-seated: unit identity is not guaranteed there.
Reads CACHE: categories.pkl (build_02), fff_consistency.pkl and rate_per_min.npz (build_01).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

from config import (BLOCK_C, BLOCK_LABEL, BLOCK_MIN, CACHE, CON, CSTEPS, EMPTY_HEADSTAGE_MIN, GREY, GRID, INK, OFF_C, ON_C, SCF,
                    WL, WL_COLOUR, clean, save)

SUB = "B_fullfield_changes"


def stacked(a, traces, dur, shade):
    """Mean of per-cell traces (each cell scaled to its max over the blocks), blocks stacked top (0 min) to bottom (406)."""
    shade(a)
    for o, b in enumerate((3, 2, 1, 0)):
        tr = []
        for cell_traces in traces:
            if any(t is None for t in cell_traces):
                continue
            mx = max(np.max(gaussian_filter1d(t, 1)) for t in cell_traces) + 1e-9
            tr.append(gaussian_filter1d(cell_traces[b], 1) / mx)
        if tr:
            m = np.mean(tr, 0)
            a.plot(np.arange(len(m)) * .1, m * .9 + o * .75, color=BLOCK_C[b], lw=1.1)
    a.set_xlim(0, dur); a.set_ylim(-.05, 3.05); a.set_yticks([])
    clean(a, left=False)


def main():
    D = pd.read_pickle(CACHE / "categories.pkl")
    C = pd.read_pickle(CACHE / "fff_consistency.pkl")
    P = C.set_index(["family", "stim", "cell"]).psth
    r = np.load(CACHE / "rate_per_min.npz")
    R, rcells = r["R"], r["cells"]
    cats = sorted(D.cat.unique())
    fig, axs = plt.subplots(len(cats), 7, figsize=(26, 3.3 * len(cats) + 1.6),
                            gridspec_kw={"width_ratios": [1, 1, .8, 1.6, 1.4, 1.6, 1.4], "wspace": .3, "hspace": .55})

    def scf_shade(a):
        for k, col in enumerate(WL_COLOUR):
            a.axvspan(4 * k, 4 * k + 2, color=col, alpha=.12, lw=0)

    def cst_shade(a):
        for k, cc in enumerate(CON):
            a.axvspan(2 * k, 2 * k + 2, color="#fff2cc" if cc > 0 else "#e6eefb", lw=0)

    def chirp_shade(a):
        a.axvspan(0, 3.01, color="#eeeeee", lw=0)

    for i, cat in enumerate(cats):
        g = D[D.cat == cat]
        # 1-2 tuning
        for j, k in enumerate(("on", "off")):
            a = axs[i, j]
            for b in range(4):
                v = g[[f"{k}{w}_{b}" for w in WL]]
                a.errorbar(range(8), v.mean(), v.sem(), color=BLOCK_C[b], marker="o", ms=3, lw=1.6 if b < 3 else 1, capsize=1.5,
                           ls="-" if b < 3 else "--")
            a.axhline(0, color=GREY, lw=.8); a.grid(axis="y", color=GRID, lw=.5)
            a.set_xticks(range(8)); a.set_xticklabels(WL, fontsize=6.5, rotation=90)
            clean(a)
            a.set_title(("light-ON" if k == "on" else "light-OFF") + " tuning (Hz)", fontsize=9)
            if j == 0:
                a.set_ylabel(f"{cat}\n(n = {len(g)})", fontsize=10.5, fontweight="bold", color=INK)
        lo = min(axs[i, 0].get_ylim()[0], axs[i, 1].get_ylim()[0]); hi = max(axs[i, 0].get_ylim()[1], axs[i, 1].get_ylim()[1])
        axs[i, 0].set_ylim(lo, hi); axs[i, 1].set_ylim(lo, hi)
        # 3 scf vs csteps ON/OFF index
        a = axs[i, 2]
        for col, lab, cc in (("oi", "scf", "#1b64be"), ("cs_oi", "csteps", "#2e9e6a")):
            v = g[[f"{col}_{b}" for b in range(4)]]
            a.errorbar(np.arange(4) + (.06 if lab == "csteps" else -.06), v.mean(), v.sem(), color=cc, marker="o", ms=4, lw=1.8, capsize=2, label=lab)
        a.axhline(0, color=GREY, lw=.8); a.set_ylim(-1, 1); a.set_xticks(range(4)); a.set_xticklabels(BLOCK_MIN, fontsize=8)
        clean(a); a.set_title("ON/OFF index\n(+1 ON, -1 OFF)", fontsize=9)
        if i == 0:
            a.legend(frameon=False, fontsize=7.5, loc="lower left")
        # 4 firing across the recording
        a = axs[i, 3]
        idx = np.searchsorted(rcells, g.index.values)
        rel = R[idx] / (R[idx].mean(1, keepdims=True) + 1e-9)
        x = np.arange(R.shape[1]) + .5
        a.plot(x, gaussian_filter1d(np.median(rel, 0), 1.5), color=INK, lw=1.2)
        a.fill_between(x, gaussian_filter1d(np.percentile(rel, 25, 0), 1.5), gaussian_filter1d(np.percentile(rel, 75, 0), 1.5), color=GREY, alpha=.3, lw=0)
        for t0, t1 in EMPTY_HEADSTAGE_MIN:
            a.axvspan(t0, t1, color=OFF_C, alpha=.25, lw=0)
        for b, m in enumerate(BLOCK_MIN):
            a.axvline(m, color=BLOCK_C[b], lw=1.2, ls=":")
        a.axhline(1, color=GREY, lw=.6); a.set_xlim(0, R.shape[1]); a.set_ylim(0, 3)
        clean(a); a.set_title("firing rate / cell's mean (median, IQR)", fontsize=9)
        if i == len(cats) - 1:
            a.set_xlabel("time in recording (min)")
        # 5-7 responses
        stacked(axs[i, 4], [[P.get(("scf", s, c)) for s in SCF] for c in g.index], 32, scf_shade)
        stacked(axs[i, 5], [[P.get(("csteps", s, c)) for s in CSTEPS] for c in g.index], 40, cst_shade)
        stacked(axs[i, 6], [[g.loc[c, f"chirp_psth_{b}"] for b in range(4)] for c in g.index], 33, chirp_shade)
        for a, t in zip(axs[i, 4:], ("scf (660 -> 365 nm)", "csteps (yellow = brighter)", "chirp (grey = 3 s step)")):
            a.set_title(t + "; top 0 -> bottom 406 min", fontsize=8.5)
            if i == len(cats) - 1:
                a.set_xlabel("time (s)")
    fig.legend(handles=[Line2D([], [], color=BLOCK_C[b], lw=2, marker="o", ls="-" if b < 3 else "--", label=BLOCK_LABEL[b]) for b in range(4)],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, .985), fontsize=10)
    fig.suptitle("Figure B2  03/12/2026: how each category of cells changes - tuning, scf vs csteps ON/OFF, firing and responses "
                 "(406 min after the chip re-seat: dashed, unit identity not guaranteed)", fontsize=12.5, x=.01, ha="left", y=.997)
    fig.subplots_adjust(left=.07, right=.99, top=.93, bottom=.04)
    save(fig, "fig_B2_category_profiles", SUB)


if __name__ == "__main__":
    main()
