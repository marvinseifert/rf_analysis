"""
Figure B6 (8 Dec 2026): one example cell per category - scf, csteps and chirp responses averaged across repeats (PSTH,
100 ms bins, Gaussian smoothing sigma = 1 bin) at 0, 92 and 230 min, the three blocks stacked top to bottom on one Hz
scale per panel. scf: repeats 2-5 (repeat 1 left out: first-flash artefact after the noise); csteps and chirp: all 3.
(8 Dec: first version showed rasters of every repeat; Laura asked for repeat averages.)
Example = the cell whose max-normalised change profile (the clustering features of build_02 --no-rep1) is closest to its
category's mean profile, among cells with reliable scf responses in all three blocks.
Reads CACHE/categories_reps2to5.pkl, fff_consistency.pkl; spikes from the overview.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polarspike import Overview
from scipy.ndimage import gaussian_filter1d

from config import BLOCK_C, CACHE, CHIRP, CON, CSTEPS, GREY, INK, ROOT, SCF, WL, WL_COLOUR, save

GR = ["long", "medium", "short"]
BL = ["0 min", "92 min", "230 min"]
STIMS = [("scf", SCF[:3], 32, 5), ("csteps", CSTEPS[:3], 40, 3), ("chirp", CHIRP[:3], 33, 3)]


def pick_examples(D, cons):
    feat = [f"{k}_{g}_{b}" for b in (0, 1, 2) for k in ("on", "off") for g in GR] + \
           [f"cs_{k}_{b}" for b in (0, 1, 2) for k in ("on", "off")]
    X = D[feat].fillna(0)
    X = X.div(X.abs().max(1) + 1e-9, axis=0)
    ok = set.intersection(*[set(cons[(cons.family == "scf") & (cons.stim == s) & cons.resp].cell) for s in SCF[:3]])
    out = {}
    for cat, g in D.groupby("cat"):
        cand = [c for c in g.index if c in ok] or list(g.index)
        centre = X.loc[g.index].mean()
        out[cat] = min(cand, key=lambda c: np.linalg.norm(X.loc[c] - centre))
    return out


def shade(ax, fam, dur, nrows):
    if fam == "scf":
        for k, col in enumerate(WL_COLOUR):
            ax.axvspan(4 * k, 4 * k + 2, color=col, alpha=0.15, lw=0)
    elif fam == "csteps":
        for k, cc in enumerate(CON):
            ax.axvspan(2 * k, 2 * k + 2, color=str(0.5 + 0.5 * cc / 100), alpha=0.3, lw=0)
    else:
        ax.axvspan(0, 3.01, color="#dddddd", lw=0)


def main():
    D = pd.read_pickle(CACHE / "categories_reps2to5.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    ex = pick_examples(D, cons)
    rec = Overview.Recording.load(ROOT / "overview")
    cats = sorted(ex)

    fig, axs = plt.subplots(len(cats), 3, figsize=(19, 3.1 * len(cats) + 1.4),
                            gridspec_kw=dict(width_ratios=[32, 40, 33], wspace=0.1, hspace=0.62))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.04)
    for i, cat in enumerate(cats):
        c = ex[cat]
        for j, (fam, stims, dur, nrep) in enumerate(STIMS):
            ax = axs[i, j]
            shade(ax, fam, dur, 0)
            edges = np.arange(0, dur + 0.05, 0.1)
            reps = list(range(1, nrep)) if fam == "scf" else list(range(nrep))
            traces = []
            for b, st in enumerate(stims):
                x = rec.get_spikes_triggered([{"stimulus_index": st, "cell_index": int(c)}])
                x = x.to_pandas() if hasattr(x, "to_pandas") else x
                h = np.mean([np.histogram(x[x.repeat == r].times_triggered, edges)[0] for r in reps], 0) / 0.1
                traces.append(gaussian_filter1d(h, 1))
            step = max(t.max() for t in traces) * 1.05 + 1e-9          # one Hz scale per panel, blocks stacked
            tt = edges[:-1] + 0.05
            for b, tr in enumerate(traces):
                off = (2 - b) * step
                ax.plot(tt, tr + off, color=BLOCK_C[b], lw=1.1)
                ax.axhline(off, color="#bbbbbb", lw=0.5)
            ax.set_xlim(0, dur); ax.set_ylim(0, 3 * step)
            ax.set_yticks([(2 - b) * step + step / 2 for b in range(3)], BL if j == 0 else [""] * 3, fontsize=7.5)
            ax.text(dur, 3 * step, f"block height = {step:.0f} Hz", ha="right", va="top", fontsize=7, color=GREY)
            nrows = 3 * step
            ax.tick_params(axis="x", labelsize=7.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ttl = {"scf": "scf (660 → 365 nm; coloured = LED on), mean of repeats 2-5",
                       "csteps": "csteps (grey level = contrast, ±100 → ±10%), mean of 3 repeats",
                       "chirp": "chirp (grey = 3 s step, then frequency and amplitude chirps), mean of 3 repeats"}[fam]
                ax.set_title(ttl, fontsize=9.5, loc="left", pad=30)
                if fam == "scf":
                    for k, w in enumerate(WL):
                        ax.text(4 * k + 1, nrows * 1.13, str(w), ha="center", va="bottom", fontsize=6.5, color=WL_COLOUR[k],
                                clip_on=False)
            if i == len(cats) - 1:
                ax.set_xlabel("time in repeat (s)", fontsize=8.5)
        axs[i, 0].text(0, 1.03 if i else 1.06, f"{cat}  (example: cell {c})", transform=axs[i, 0].transAxes, ha="left",
                       va="bottom", fontsize=10, fontweight="bold", color=INK)
        print(cat, "->", c)
    fig.suptitle("03/12/2026: one typical cell per category - scf, csteps and chirp responses (mean across repeats) at 0, 92 "
                 "and 230 min (blocks top to bottom)", x=0.01, ha="left", fontsize=12)
    save(fig, "fig_B6_example_cells", "B_fullfield_changes")


if __name__ == "__main__":
    main()
