"""
16/12/2026 (17 Dec 2026, Laura): how does the SHAPE of the OFF tuning change after white noise and colour noise,
compared with grey-adapted and dark-adapted responses? (csteps and scf)

Shape: per cell, OFF tuning (response to each OFF step) divided by its own mean over the steps, so only the pattern
across steps is left (1 = the cell's average OFF response). Then mean ± SEM over cells. Same cells in every condition:
csteps- (or scf-) responsive, spike amplitude stable (fig_unit_stability.py), mean OFF >= 1 Hz in EVERY condition (so no
cell is divided by ~0). Dots = steps where the condition differs from grey start (paired Wilcoxon over cells, p < 0.01).
Conditions (overview stimulus index; what came just before):
  csteps  grey start #0 (30 min grey) | right after white noise #7 | grey after white noise #11-13 (5 min grey) |
          right after colour noise #22 | grey after colour noise #23-25 (5 min grey) | dark #29 (25 min dark)
  scf     grey start #1 | after white noise #8 | grey after white noise #14 | grey after colour noise #26 | dark #30
          (scf always follows a csteps x2, ~1.4 min; there is no scf right after the colour noise)
Response = Hz change 0-0.5 s after the step vs 0.5 s before (cache of fig_fff_tuning_all_blocks.py).
csteps: OFF step to -X % comes from +X % (levels follow each other, no grey).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_off_shape_by_condition.png
"""
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from fig_tuning_shape_similarity_on_off import stable_cells  # noqa: E402

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_16_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
CACHE = ROOT / "fff_tuning_all_blocks_cache.pkl"
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
LEV = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
COLS = {"csteps": [f"step_{-l}" for l in LEV], "scf": [f"off_{w}" for w in WL]}
COND = {"csteps": {"grey start (#0)": [0], "right after white noise (#7)": [7],
                   "grey after white noise (#11-13)": [11, 12, 13], "right after colour noise (#22)": [22],
                   "grey after colour noise (#23-25)": [23, 24, 25], "dark (#29)": [29]},
        "scf": {"grey start (#1)": [1], "after white noise (#8)": [8], "grey after white noise (#14)": [14],
                "grey after colour noise (#26)": [26], "dark (#30)": [30]}}
COL = {"grey start": "#888888", "right after white noise": "#2580e0", "after white noise": "#2580e0",
       "grey after white noise": "#7fb3e6", "right after colour noise": "#d95f02", "grey after colour noise": "#f4a259",
       "dark": "black"}
MIN_HZ = 1.0


def colour(name):
    return COL[name.split(" (")[0]]


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def shapes(d, fam, cells):
    """dict condition -> DataFrame (cells x steps) of per-cell normalised OFF tuning."""
    out = {}
    for name, bs in COND[fam].items():
        t = d[d.stim.isin(bs)].groupby("cell")[COLS[fam]].mean().reindex(cells)
        out[name] = t.div(t.mean(1), axis=0)
    return out


def main():
    D = pd.read_pickle(CACHE)
    stable = stable_cells()
    fig = plt.figure(figsize=(21, 11.5))
    for row, fam in enumerate(("csteps", "scf")):
        d = D[D.fam == fam]
        resp = set(d[d.resp].cell.unique())
        means = pd.DataFrame({name: d[d.stim.isin(bs)].groupby("cell")[COLS[fam]].mean().mean(1)
                              for name, bs in COND[fam].items()})
        cells = sorted(resp & stable & set(means.index[(means >= MIN_HZ).all(1)]))
        S = shapes(d, fam, cells)
        names = list(COND[fam])
        ref_grey, ref_dark = names[0], names[-1]
        xs = np.arange(len(COLS[fam]))
        xl = [str(v) for v in (LEV if fam == "csteps" else WL)]
        panels = names[1:-1] + [ref_dark]
        y0 = 0.56 - row * 0.47
        w = 0.86 / len(panels)
        axs = []
        for k, name in enumerate(panels):
            ax = fig.add_axes([0.05 + k * w, y0, w * 0.82, 0.32])
            refs = [(ref_grey, "--")] + ([(ref_dark, ":")] if name != ref_dark else [])
            for rn, ls in refs:
                m, se = S[rn].mean(), S[rn].sem()
                ax.plot(xs, m, color=colour(rn), ls=ls, lw=1.6, label=rn)
                ax.fill_between(xs, m - se, m + se, color=colour(rn), alpha=0.12, lw=0)
            m, se = S[name].mean(), S[name].sem()
            ax.plot(xs, m, color=colour(name), marker="o", ms=4, lw=2.2, label=name)
            ax.fill_between(xs, m - se, m + se, color=colour(name), alpha=0.2, lw=0)
            # steps that differ from grey start (paired over cells)
            diff = S[name] - S[ref_grey]
            ps = np.array([wilcoxon(diff[c].dropna()).pvalue for c in diff.columns])
            top = max(m.max(), S[ref_grey].mean().max()) + 0.12
            for x, p in zip(xs, ps):
                if p < 0.01:
                    ax.plot(x, top, marker="*", color=colour(name), ms=8)
            ax.axhline(1, color="#dddddd", lw=0.6)
            ax.set_xticks(xs, xl, fontsize=7.5)
            if fam == "scf":
                for tl, cc in zip(ax.get_xticklabels(), WL_COLOUR):
                    tl.set_color(cc)
            ax.set_xlabel("OFF step to -level (%)" if fam == "csteps" else "LED (nm)", fontsize=8.5)
            if k == 0:
                ax.set_ylabel("OFF response / cell's own mean\n(shape; 1 = cell's average)", fontsize=9)
            ax.legend(frameon=False, fontsize=7.3, loc="upper right" if fam == "csteps" else "upper left")
            ax.set_title(f"{'abcdefghij'[row * 5 + k]}  {name}", loc="left", fontsize=9.5, color=colour(name))
            ax.tick_params(labelsize=7.5)
            clean(ax)
            axs.append(ax)
        lo = min(a.get_ylim()[0] for a in axs)
        hi = max(a.get_ylim()[1] for a in axs)
        for a in axs:
            a.set_ylim(lo, hi + 0.15)
        fig.text(0.05, y0 + 0.36, f"{fam} OFF tuning shape (n = {len(cells)} cells, same cells in every panel)",
                 fontsize=11.5, fontweight="bold")
        # print a simple summary: ratio of the response to the largest vs smallest steps
        for name in names:
            v = S[name]
            if fam == "csteps":
                r = (v[COLS[fam][:3]].mean(1) / v[COLS[fam][-3:]].mean(1)).median()
                print(f"{fam:6s} {name:34s} median ratio big steps (100-80) / small steps (30-10): {r:.2f}")
            else:
                peak = v.mean().idxmax().replace("off_", "")
                print(f"{fam:6s} {name:34s} population peak {peak} nm, mean shape "
                      + " ".join(f"{x:.2f}" for x in v.mean()))
    fig.text(0.05, 0.01, textwrap.fill(
        "Shape = each cell's OFF responses divided by its own mean over the OFF steps (size taken out), then mean ± SEM "
        "over cells. Grey dashed = grey-adapted start; black dotted = dark-adapted (end, after 25 min dark). Stars = steps "
        "where the condition differs from grey start (paired Wilcoxon over cells, p < 0.01). Cells: responsive, spike "
        "amplitude stable within 20 %, mean OFF >= 1 Hz in every condition. csteps: OFF step to -X % comes from +X % "
        "(levels follow each other). scf conditions = what came before the csteps x2 that ran just before the scf.",
        230), fontsize=8.5)
    fig.suptitle("16/12/2026: OFF tuning shape after white noise and colour noise vs grey- and dark-adapted",
                 x=0.05, ha="left", fontsize=13)
    out = OUT / "fig_off_shape_by_condition.png"
    fig.savefig(out, dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
