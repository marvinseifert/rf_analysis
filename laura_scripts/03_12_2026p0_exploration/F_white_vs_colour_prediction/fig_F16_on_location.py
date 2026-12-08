"""
Figure F16 (8 Dec 2026): where the UV (365) and red (610) ON inputs sit relative to the 500 nm OFF centre.
Cells: an ON lobe at that LED (pooled colour STA, centre 64 um or wide 256 um sum, z > 3); filled = chromatically opponent
cell (ON and OFF at the RF centre in different LEDs, QI > 10), open = other cells (often ON only beside the centre).
a  ON blob position relative to the OFF centre (um; kernel frame, +y down), 64 um circle = the centre
b  distance from the OFF centre: opponent vs other cells
c  average maps around the OFF centre, each cell's map at its ON peak, scaled to its own max, rotated so its ON blob points
   right (so a one-sided blob adds up instead of cancelling); 500 nm OFF map (at its own peak, same rotation) as contour
Reads CACHE/uv_red_on_location.pkl (build_10), kernel_stack.npz (build_05), scf_pred.pkl (build_06).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from scipy.ndimage import rotate, uniform_filter

from config import CACHE, GREY, INK, OFF_C, ON_C, clean, save

COL = {"365": "#5b2c83", "610": "red"}
NAME = {"365": "UV (365 nm) ON", "610": "red (610 nm) ON"}
LAGS = -400 + 10 * np.arange(46)
HALF = 10                                   # blocks (32 um) -> +-320 um


def opponent_cells(pc):
    z = pc.pivot(index="cell", columns="channel", values="lobe_z")
    q = pc.pivot(index="cell", columns="channel", values="qi")
    out = set()
    for c in z.index:
        s = {l: ("ON" if z.loc[c, l] > 3 else "OFF" if z.loc[c, l] < -3 else None) for l in ["610", "500", "420", "365"]
             if q.loc[c, l] > 10}
        if "ON" in s.values() and "OFF" in s.values():
            out.add(c)
    return out


def main():
    d = pd.read_pickle(CACHE / "uv_red_on_location.pkl")
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pc = p[p.scale == "centre"]
    opp = opponent_cells(pc)
    d["opponent"] = d.cell.isin(opp)
    ks = np.load(CACHE / "kernel_stack.npz")
    cells = list(ks["cells"]); leds = [str(l) for l in ks["leds"]]

    fig = plt.figure(figsize=(17, 10))
    # a: positions
    ax = fig.add_axes([0.05, 0.55, 0.26, 0.36])
    for led in ["610", "365"]:
        g = d[d.led == led]
        for o, mk in ((True, "o"), (False, "o")):
            gg = g[g.opponent == o]
            ax.scatter(gg.dx_um, gg.dy_um, s=30, marker=mk, facecolors=COL[led] if o else "none", edgecolors=COL[led],
                       lw=1.1, label=f"{NAME[led]}, {'opponent' if o else 'other'} cells (n = {len(gg)})")
    ax.add_patch(plt.Circle((0, 0), 64, fill=False, color=GREY, ls="--"))
    ax.plot(0, 0, "+", color=INK, ms=10, mew=1.5)
    ax.set_xlim(-260, 260); ax.set_ylim(260, -260); ax.set_aspect("equal")
    ax.set_xlabel("x from the 500 nm OFF centre (µm)"); ax.set_ylabel("y (µm)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.set_title("a  Where the ON blob sits (+ = 500 nm OFF centre; circle = 64 µm)", loc="left", fontsize=10.5)
    clean(ax)

    # b: distance by group
    ax = fig.add_axes([0.62, 0.55, 0.33, 0.36])
    xs = 0
    ticks, labels = [], []
    for led in ["610", "365"]:
        for o in (True, False):
            v = d[(d.led == led) & (d.opponent == o)].dist_um.to_numpy()
            ax.scatter(np.full(len(v), xs) + np.random.default_rng(int(xs * 10)).uniform(-0.15, 0.15, len(v)), v, s=18,
                       facecolors=COL[led] if o else "none", edgecolors=COL[led], lw=1, zorder=3)
            ax.plot([xs - 0.25, xs + 0.25], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
            ax.text(xs, 262, f"{np.median(v):.0f} µm\n{int((v <= 64).sum())}/{len(v)} central", ha="center", va="bottom",
                    fontsize=8, color=COL[led])
            ticks.append(xs); labels.append(f"{'red' if led == '610' else 'UV'} ON\n{'opponent' if o else 'other'}")
            xs += 1
        xs += 0.5
    ax.axhspan(0, 64, color="#eeeeee", lw=0, zorder=0)
    ax.set_xticks(ticks, labels, fontsize=9); ax.set_ylim(0, 300)
    ax.set_ylabel("ON blob distance from the OFF centre (µm)")
    pu = stats.mannwhitneyu(d[d.led == "365"].dist_um, d[d.led == "610"].dist_um)[1]
    po = stats.mannwhitneyu(d[(d.led == "365") & d.opponent].dist_um, d[(d.led == "365") & ~d.opponent].dist_um)[1]
    ax.set_title(f"b  Red ON is central; UV ON is mostly beside the centre\n    (UV vs red p = {pu:.1g}; UV opponent vs "
                 f"other p = {po:.2f}; grey = centre)", loc="left", fontsize=10.5)
    clean(ax)

    # c: aligned average maps
    cm = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])
    for k, led in enumerate(["610", "365"]):
        for j, subset in enumerate([("all", d.led == led), ("other cells only", (d.led == led) & ~d.opponent)]):
            g = d[subset[1]]
            acc, acc5 = [], []
            for _, r in g.iterrows():
                S = ks["sta"][cells.index(r.cell)]
                lag = int(np.argmin(np.abs(LAGS - r.on_lag)))
                m = np.pad(uniform_filter(S[leds.index(led)], size=(1, 2, 2))[lag], HALF, constant_values=0)
                m = m[int(r.y5):int(r.y5) + 2 * HALF + 1, int(r.x5):int(r.x5) + 2 * HALF + 1]
                lag5 = int(np.argmin(np.abs(LAGS - r.off500_lag)))
                m5 = np.pad(uniform_filter(S[leds.index("500")], size=(1, 2, 2))[lag5], HALF, constant_values=0)
                m5 = m5[int(r.y5):int(r.y5) + 2 * HALF + 1, int(r.x5):int(r.x5) + 2 * HALF + 1]
                ang = np.degrees(np.arctan2(r.dy_um, r.dx_um))           # rotate the blob direction onto +x
                m = rotate(np.nan_to_num(m), ang, reshape=False, order=1)
                m5 = rotate(np.nan_to_num(m5), ang, reshape=False, order=1)
                acc.append(m / (np.abs(m).max() + 1e-12)); acc5.append(m5 / (np.abs(m5).max() + 1e-12))
            M, M5 = np.mean(acc, 0), np.mean(acc5, 0)
            ax = fig.add_axes([0.05 + (2 * k + j) * 0.235, 0.07, 0.19, 0.34])
            v = np.abs(M).max()
            ext = [-HALF * 32 - 16, HALF * 32 + 16, HALF * 32 + 16, -HALF * 32 - 16]
            ax.imshow(M, cmap=cm, vmin=-v, vmax=v, extent=ext, interpolation="bilinear")
            xs_ = (np.arange(M5.shape[1]) - HALF) * 32
            ax.contour(xs_, xs_, M5, levels=[-0.5 * np.abs(M5).max()], colors=["#1b64be"], linewidths=1.5, linestyles="--")
            ax.plot(0, 0, "+", color=INK, ms=8)
            ax.set_xticks([-300, 0, 300]); ax.set_yticks([-300, 0, 300]); ax.tick_params(labelsize=7)
            ax.set_title(f"{'c  ' if (k, j) == (0, 0) else ''}{NAME[led]}: mean map, {subset[0]} (n = {len(g)})",
                         loc="left", fontsize=9.5, color=COL[led])
            if (k, j) == (0, 0):
                ax.set_ylabel("µm (rotated: ON blob to the right)", fontsize=8)
    fig.text(0.05, 0.008, "c: each cell's map at its ON peak, scaled to its own maximum and rotated so its ON blob points right "
             "(a one-sided blob then adds up instead of cancelling);\namber = ON, blue = OFF; dashed blue = 50% contour of "
             "the mean 500 nm OFF map (same rotation); + = 500 nm OFF centre. Note: the rotation always puts the blob on the "
             "right; one-sidedness is shown by the empty rest of the ring (quadrant measure in F13 f).", fontsize=8.5, color=INK)
    fig.suptitle("03/12/2026: red ON sits on the OFF centre; UV ON mostly sits beside it, on one side (not a ring)",
                 x=0.05, ha="left", fontsize=12.5)
    save(fig, "fig_F16_on_location", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
