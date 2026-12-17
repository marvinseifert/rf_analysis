"""
16/12/2026 (17 Dec 2026, Laura): easier-to-read version of panels a / d of fig_conditions_per_cell.png
(tuning shape match between blocks).

Per cell: correlation between single-repeat tuning curves (OFF and ON steps together; csteps 18 steps = levels
10-90 %, the 100 % steps left out (17 Dec); scf 16), averaged
over repeat pairs, then over cells -> R[block A, block B]. Same-block value R[A, A] = repeats of one block = the best
match possible given repeat noise. Similarity shown = R[A, B] / sqrt(R[A, A] * R[B, B]) in %:
100 % = two blocks are as similar as two repeats of the same block; lower = the tuning shape changed.
Cells: responsive in >= 1 block (cache of fig_fff_tuning_all_blocks.py).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_tuning_shape_similarity.png
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_16_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
CACHE = ROOT / "fff_tuning_all_blocks_cache.pkl"
WL = [660, 610, 560, 535, 500, 460, 420, 365]
LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90]  # 100 % left out (Laura, 17 Dec): +100 % ON comes from before the stimulus
COLS = {"csteps": [f"step_{-l}" for l in LEV] + [f"step_{l}" for l in LEV],
        "scf": [f"off_{w}" for w in WL] + [f"on_{w}" for w in WL]}
COND = {"csteps": {0: "grey", 2: "after scf", 4: "after chirp", 7: "noise", 9: "after scf", 11: "grey", 12: "grey",
                   13: "grey", 15: "after scf", 22: "noise", 23: "grey", 24: "grey", 25: "grey", 27: "after scf",
                   29: "dark"},
        "scf": {1: "grey", 8: "noise", 14: "grey", 26: "grey", 30: "dark"}}
COND_C = {"grey": "#888888", "after scf": "#2ca25f", "after chirp": "#8c6d31", "noise": "#2580e0", "dark": "black"}
# what came just before each presentation (protocol csv + overview timings), for the heatmap axes
DESC = {"csteps": {0: "after 30 min grey + 2 s black", 2: "after scf", 4: "after chirp", 7: "after white noise",
                   9: "after scf", 11: "after 5 min grey", 12: "after 5 min grey", 13: "after 5 min grey + 2 s black",
                   15: "after scf", 22: "after colour noise", 23: "after 5 min grey", 24: "after 5 min grey",
                   25: "after 5 min grey + 2 s black", 27: "after scf", 29: "after 25 min dark"},
        "scf": {1: "after csteps (start)", 8: "after csteps (post white noise)", 14: "after csteps (post 5 min grey)",
                26: "after csteps (post colour noise, grey)", 30: "after csteps (post 25 min dark)"}}


def block_label(fam, b, t):
    return f"#{b} {t:.0f} min - {DESC[fam][b]}"


# periods in the recording (min), from the overview: white noise, colour noises A-E, 25 min dark
EPOCHS = [(48.7, 88.7, "white noise", "#dbe9f6"), (122.5, 324.5, "colour noise (5 x 40 min)", "#dbe9f6"),
          (351.5, 378.5, "dark", "#d9d9d9")]


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def similarity(d, fam, norm="block"):
    """norm="block": divide by sqrt(R_AA R_BB) of the two blocks; "global": by the mean same-block R over all blocks
    (stable when single blocks have tiny repeat reliability, e.g. small ON responses)."""
    blocks = list(COND[fam])
    d = d[d.stim.isin(blocks)]
    acc = {}
    for _, g in d.groupby("cell"):
        V = g[COLS[fam]].to_numpy(float)
        s = g.stim.to_numpy()
        ok = V.std(1) > 0
        V, s = V[ok], s[ok]
        if len(V) < 4:
            continue
        R = np.corrcoef(V)
        tmp = {}
        for i in range(len(V)):
            for j in range(i + 1, len(V)):
                tmp.setdefault(tuple(sorted((s[i], s[j]))), []).append(R[i, j])
        for k, v in tmp.items():
            acc.setdefault(k, []).append(np.mean(v))
    n = len(blocks)
    R = np.full((n, n), np.nan)
    for (a, b), v in acc.items():
        i, j = blocks.index(a), blocks.index(b)
        R[i, j] = R[j, i] = np.mean(v)
    if norm == "raw":
        S = R.copy()
    elif norm == "global":
        S = 100 * R / np.nanmean(np.diag(R))
    else:
        dg = np.sqrt(np.diag(R))
        S = 100 * R / np.outer(dg, dg)
    t = d.groupby("stim")["min"].first().reindex(blocks).to_numpy()
    return blocks, t, S


def main():
    D = pd.read_pickle(CACHE)
    fig = plt.figure(figsize=(19, 17))
    for row, fam in enumerate(("csteps", "scf")):
        d0 = D[D.fam == fam]
        d = d0[d0.cell.isin(d0[d0.resp].cell.unique())]
        blocks, t, S = similarity(d, fam)
        n = len(blocks)
        y0 = 0.62 - row * 0.50
        # a / c: heatmap
        ax = fig.add_axes([0.16, y0, 0.27, 0.30] if fam == "csteps" else [0.22, y0 + 0.08, 0.18, 0.20])
        im = ax.imshow(S, cmap="Blues", vmin=40, vmax=100)
        for i in range(n):
            for j in range(n):
                if i != j:
                    ax.text(j, i, f"{S[i, j]:.0f}", ha="center", va="center", fontsize=7 if n > 6 else 10,
                            color="white" if S[i, j] > 80 else "black")
        labs = [block_label(fam, b, tt) for b, tt in zip(blocks, t)]
        ax.set_xticks(range(n), [f"#{b} {tt:.0f} min" for b, tt in zip(blocks, t)], rotation=90, fontsize=7.5 if n > 6 else 9)
        ax.set_yticks(range(n), labs, fontsize=7.5 if n > 6 else 9)
        for lab_set in (ax.get_xticklabels(), ax.get_yticklabels()):
            for tl, b in zip(lab_set, blocks):
                tl.set_color(COND_C[COND[fam][b]])
                tl.set_fontweight("bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("similarity (%)", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)
        ax.set_title(f"{'ac'[row]}  {fam}: tuning shape similarity between every pair of blocks\n"
                     f"(100 % = as similar as two repeats of the same block)", loc="left", fontsize=10)
        # b / d: similarity to the first block along the recording
        ax = fig.add_axes([0.56, y0 + 0.03, 0.40, 0.27])
        for a, b, lab, col in EPOCHS:
            ax.axvspan(a, b, color=col, lw=0, zorder=0)
            ax.text((a + b) / 2, 104, lab, ha="center", fontsize=8.5, color="#555555")
        ax.axhline(100, color="#bbbbbb", lw=0.8, ls="--")
        ax.plot(t[1:], S[0, 1:], color="#bbbbbb", lw=1, zorder=1)
        for k in range(1, n):
            c = COND[fam][blocks[k]]
            ax.scatter(t[k], S[0, k], s=55, color=COND_C[c], zorder=3, edgecolor="white", lw=0.6)
        for c in dict.fromkeys(COND[fam][b] for b in blocks[1:]):
            ax.scatter([], [], s=55, color=COND_C[c], label=c)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left", title="block came after", title_fontsize=8.5)
        ax.set_xlim(0, 400)
        ax.set_ylim(min(40, np.nanmin(S[0, 1:]) - 5), 110)
        ax.set_xlabel("time in the recording (min)")
        ax.set_ylabel(f"similarity to the first block\n(#{blocks[0]}, {t[0]:.0f} min) (%)")
        ax.set_title(f"{'bd'[row]}  {fam}: how similar each block is to the first one", loc="left", fontsize=10)
        clean(ax)
        print(fam, "similarity to first:", dict(zip(blocks[1:], np.round(S[0, 1:]).astype(int))))
    fig.text(0.06, 0.012, textwrap.fill(
        "Tuning shape = a cell's response to each step (OFF and ON steps together), in one repeat; similarity = correlation "
        "between two blocks' single-repeat tuning curves, averaged over cells, divided by the correlation between repeats "
        "of the same block (so repeat-to-repeat noise is taken out: 100 % = no change beyond noise). Only shape counts, not "
        "response size. Tick label colour = what came before the block. Shading in b/d: noise and dark periods. Single "
        "values are noisy (2-5 repeats per block; values above 100 % are noise), so look at the pattern. Row labels say what "
        "came just before each presentation.", 200), fontsize=8.5)
    fig.suptitle("16/12/2026: do single cells keep their tuning shape across the recording?", x=0.06, ha="left",
                 fontsize=13)
    out = OUT / "fig_tuning_shape_similarity.png"
    fig.savefig(out, dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
