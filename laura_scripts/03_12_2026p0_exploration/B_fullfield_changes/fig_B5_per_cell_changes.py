"""
Figure B5 (8 Dec 2026): how every cell's full-field responses change at 0 / 92 / 230 min - one row per cell, not grouped
by the clustering (the category is shown only as a colour strip). Reads CACHE/categories_reps2to5.pkl
(build_02 --no-rep1: scf from repeats 2-5, 81 cells with reliable scf responses in >= 2 of the 3 blocks).

Left (heatmaps, rows sorted by the change in scf ON/OFF index from 0 to 230 min):
  scf OFF, scf ON      mean over the 3 wavelength groups, each cell scaled to its largest scf ON or OFF value
                       over the 3 blocks (so ON and OFF of one cell are on the same scale)
  csteps OFF, ON       same, scaled to the cell's largest csteps value
  scf / csteps ON/OFF index (ON - OFF)/(ON + OFF), -1 OFF only, +1 ON only
Right: a  how many cells changed their scf ON/OFF index by more than 0.3 (towards ON / towards OFF / stable)
       b  per cell: change in scf vs csteps ON/OFF index (0 -> 92 and 0 -> 230 min); Spearman rho
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from config import CACHE, GREY, INK, OFF_C, ON_C, clean, save

B = [0, 1, 2]
BL = ["0", "92", "230"]
GR = ["long", "medium", "short"]
THR = 0.3
CAT_C = ["#1b64be", "#9dc8f7", "#7a7a7a", "#f2a600", "#2e9e6a", "#0b2f5e"]
DIV = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])


def main():
    D = pd.read_pickle(CACHE / "categories_reps2to5.pkl")
    cats = sorted(D.cat.unique())
    on = np.stack([D[[f"on_{g}_{b}" for g in GR]].mean(1).clip(lower=0).to_numpy() for b in B], 1)
    off = np.stack([D[[f"off_{g}_{b}" for g in GR]].mean(1).clip(lower=0).to_numpy() for b in B], 1)
    m = np.maximum(on.max(1), off.max(1))[:, None] + 1e-9
    cs_on = np.stack([D[f"cs_on_{b}"].clip(lower=0).to_numpy() for b in B], 1)
    cs_off = np.stack([D[f"cs_off_{b}"].clip(lower=0).to_numpy() for b in B], 1)
    cm = np.nanmax(np.concatenate([cs_on, cs_off], 1), 1)[:, None] + 1e-9
    oi = D[[f"oi_{b}" for b in B]].to_numpy()
    cs_oi = D[[f"cs_oi_{b}" for b in B]].to_numpy()
    order = np.argsort(oi[:, 2] - oi[:, 0])            # most towards OFF at top, most towards ON at bottom
    n = len(D)

    fig = plt.figure(figsize=(17, 12))
    gl = fig.add_gridspec(1, 7, left=0.04, right=0.56, top=0.88, bottom=0.1, wspace=0.12,
                          width_ratios=[0.25, 1, 1, 1, 1, 1, 1])
    ax = fig.add_subplot(gl[0, 0])
    cidx = np.array([cats.index(c) for c in D.cat])[order]
    ax.imshow(cidx[:, None], cmap=LinearSegmentedColormap.from_list("cat", CAT_C, N=6),
              aspect="auto", vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([0, n - 1], ["1", str(n)])
    ax.set_ylabel(f"cells (n = {n}), sorted by the change in scf ON/OFF index 0 → 230 min\n"
                  "top: became more OFF ... bottom: became more ON", fontsize=9)
    ax.set_title("cat.", fontsize=8)
    panels = [(off / m, "scf OFF", "Blues", (0, 1)), (on / m, "scf ON", "YlOrBr", (0, 1)),
              (cs_off / cm, "csteps OFF", "Blues", (0, 1)), (cs_on / cm, "csteps ON", "YlOrBr", (0, 1)),
              (oi, "scf ON/OFF\nindex", DIV, (-1, 1)), (cs_oi, "csteps ON/OFF\nindex", DIV, (-1, 1))]
    ims = []
    for k, (v, title, cmap, lim) in enumerate(panels):
        ax = fig.add_subplot(gl[0, k + 1])
        ims.append(ax.imshow(v[order], cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto", interpolation="nearest"))
        ax.set_xticks(range(3), BL, fontsize=8); ax.set_yticks([])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("min", fontsize=8)
    for k, (im, lab) in enumerate([(ims[0], "OFF, scaled to the cell's max"), (ims[1], "ON, scaled to the cell's max"),
                                   (ims[4], "ON/OFF index")]):
        cax = fig.add_axes([0.06 + k * 0.17, 0.045, 0.12, 0.012])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7); cb.set_label(lab, fontsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT_C[i]) for i in range(len(cats))]
    fig.legend(handles, [c for c in cats], loc="upper left", bbox_to_anchor=(0.04, 0.955), ncol=3, fontsize=7.5, frameon=False,
               title="category strip (clustering, for reference only)", title_fontsize=7.5)

    # a: how many cells change
    ax = fig.add_axes([0.63, 0.57, 0.34, 0.3])
    pairs = [((0, 1), "0 → 92 min"), ((1, 2), "92 → 230 min"), ((0, 2), "0 → 230 min")]
    for k, ((a, b), lab) in enumerate(pairs):
        for j, (val, name) in enumerate([(oi, "scf"), (cs_oi, "csteps")]):
            d = val[:, b] - val[:, a]
            d = d[np.isfinite(d)]
            to_on, to_off = (d > THR).sum(), (d < -THR).sum()
            same = len(d) - to_on - to_off
            x = k * 2.6 + j
            bottom = 0
            for v, c in ((to_off, OFF_C), (same, "#dddddd"), (to_on, ON_C)):
                ax.bar(x, 100 * v / len(d), bottom=bottom, color=c, width=0.8)
                if v:
                    ax.text(x, bottom + 50 * v / len(d), str(v), ha="center", va="center", fontsize=8,
                            color="white" if c != "#dddddd" else INK)
                bottom += 100 * v / len(d)
            ax.text(x, -9, name, ha="center", fontsize=8)
        ax.text(k * 2.6 + 0.5, -18, lab, ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks([]); ax.set_ylim(0, 100); ax.set_ylabel("% of cells")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (OFF_C, "#dddddd", ON_C)],
              labels=["more OFF", f"stable (change ≤ {THR})", "more ON"], frameon=False, fontsize=8,
              loc="lower left", bbox_to_anchor=(0.0, 1.07), ncol=3)
    ax.set_title(f"a  Cells whose ON/OFF index changed by more than {THR}", loc="left", fontsize=10, pad=24)
    clean(ax)

    # b: scf vs csteps change per cell
    ax = fig.add_axes([0.63, 0.12, 0.25, 0.32])
    for (a, b), col, lab in (((0, 1), GREY, "0 → 92 min"), ((0, 2), "#1b64be", "0 → 230 min")):
        x, y = oi[:, b] - oi[:, a], cs_oi[:, b] - cs_oi[:, a]
        ok = np.isfinite(x) & np.isfinite(y)
        r = stats.spearmanr(x[ok], y[ok])[0]
        ax.scatter(x[ok], y[ok], s=14, color=col, alpha=0.7, edgecolor="none", label=f"{lab} (rho = {r:.2f}, n = {ok.sum()})")
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
    ax.plot([-2, 2], [-2, 2], color=GREY, lw=0.6, ls="--")
    ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
    ax.set_xlabel("change in scf ON/OFF index"); ax.set_ylabel("change in csteps ON/OFF index")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("b  The same cell changes the same way in scf and csteps", loc="left", fontsize=10)
    clean(ax)

    fig.suptitle("03/12/2026: how each cell's full-field responses change (0, 92, 230 min; scf repeats 2-5)", x=0.04, ha="left",
                 fontsize=12)
    save(fig, "fig_B5_per_cell_changes", "B_fullfield_changes")
    for (a, b), lab in pairs:
        d = oi[:, b] - oi[:, a]; d = d[np.isfinite(d)]
        print(lab, "scf: more ON", (d > THR).sum(), "more OFF", (d < -THR).sum(), "of", len(d))


if __name__ == "__main__":
    main()
