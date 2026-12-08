"""
Figure F17 (8 Dec 2026): where every channel's ON and OFF input sits relative to the white-noise RF centre (build_11).
a  distance of the ON / OFF blob from the white RF centre, per channel (dots = cells, line = median; grey = within 64 um)
b  concentration on the centre: mean signal per block inside 64 um / in the ring 64-256 um (log scale; > 1 = central)
c  average maps per channel and sign: each cell's map at its lobe peak, scaled to its own max, rotated so the blob points
   right, averaged; dashed circle = 64 um. (The rotation always puts the blob on the right; what matters is how far out it
   sits and whether the centre is filled.)
Reads CACHE/lobe_location.pkl (build_11), kernel_stack.npz (build_05).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import rotate, uniform_filter

from config import CACHE, GREY, INK, OFF_C, ON_C, clean, save

CH = ["610", "500", "420", "365", "white"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
LAGS = -400 + 10 * np.arange(46)
HALF = 10
MIN_N = 5


def main():
    d = pd.read_pickle(CACHE / "lobe_location.pkl")
    ks = np.load(CACHE / "kernel_stack.npz")
    cells = list(ks["cells"]); leds = [str(l) for l in ks["leds"]]

    fig = plt.figure(figsize=(19, 12))
    # a: distances
    ax = fig.add_axes([0.05, 0.6, 0.55, 0.32])
    xt, xl = [], []
    for k, ch in enumerate(CH):
        for j, sg in enumerate(["OFF", "ON"]):
            v = d[(d.channel == ch) & (d.sign == sg)].dist_um.to_numpy()
            x = k * 2.6 + j
            xt.append(x); xl.append(f"{ch}\n{sg}" + ("\n(surround)" if (ch, sg) == ("white", "ON") else ""))
            if len(v) == 0:
                continue
            ax.scatter(np.full(len(v), x) + np.random.default_rng(int(x * 10)).uniform(-0.18, 0.18, len(v)), v, s=9,
                       facecolors=CH_C[ch] if sg == "OFF" else "none", edgecolors=CH_C[ch], lw=0.8, alpha=0.7, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
            ax.text(x, 262, f"{np.median(v):.0f}\n{int((v <= 64).sum())}/{len(v)}", ha="center", va="bottom", fontsize=7.5,
                    color=ON_C if sg == "ON" else OFF_C, fontweight="bold")
    ax.axhspan(0, 64, color="#eeeeee", lw=0, zorder=0)
    ax.set_xticks(xt, xl, fontsize=8.5)
    for t, ch in zip(ax.get_xticklabels(), [c for c in CH for _ in range(2)]):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 300); ax.set_ylabel("blob distance from the white RF centre (µm)")
    ax.set_title("a  Distance from the RF centre (top: median µm, cells within 64 µm / all; filled OFF, open ON; "
                 "grey = centre)", loc="left", fontsize=10.5, pad=28)
    clean(ax)

    # b: concentration on the centre
    ax = fig.add_axes([0.67, 0.6, 0.3, 0.32])
    for k, ch in enumerate(CH):
        for j, (sg, col) in enumerate([("OFF", OFF_C), ("ON", ON_C)]):
            v = d[(d.channel == ch) & (d.sign == sg)].density_ratio.to_numpy()
            if len(v) < MIN_N:
                continue
            ax.bar(k + (j - 0.5) * 0.38, np.median(np.clip(v, 0.05, None)), 0.36, color=col)
    ax.axhline(1, color=GREY, lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.05, 20)
    ax.set_xticks(range(5), CH)
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylabel("centre / ring signal density (median)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (OFF_C, ON_C)], labels=["OFF", "ON"],
              frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"b  Concentrated on the centre (> 1) or beside it (< 1)\n    (groups with >= {MIN_N} cells)", loc="left",
                 fontsize=10.5)
    clean(ax)

    # c: rotated mean maps
    cm = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])
    for i, sg in enumerate(["OFF", "ON"]):
        for k, ch in enumerate(CH):
            ax = fig.add_axes([0.05 + k * 0.185, 0.07 + (1 - i) * 0.245, 0.15, 0.2])
            g = d[(d.channel == ch) & (d.sign == sg)]
            ax.set_xticks([]); ax.set_yticks([])
            if len(g) < MIN_N:
                ax.text(0.5, 0.5, f"{ch} {sg}: n = {len(g)}\n(too few)", transform=ax.transAxes, ha="center", va="center",
                        fontsize=8, color=GREY)
                for sp in ax.spines.values():
                    sp.set_color("#dddddd")
                continue
            acc = []
            for _, r in g.iterrows():
                S = ks["sta"][cells.index(r.cell)][leds.index(ch)]
                lag = int(np.argmin(np.abs(LAGS - r.lag)))
                m = np.pad(uniform_filter(S, size=(1, 2, 2))[lag], HALF, constant_values=0)
                m = m[int(r.y0):int(r.y0) + 2 * HALF + 1, int(r.x0):int(r.x0) + 2 * HALF + 1]
                ang = np.degrees(np.arctan2(r.dy_um, r.dx_um)) if r.dist_um > 0 else 0
                m = rotate(np.nan_to_num(m), ang, reshape=False, order=1)
                acc.append(m / (np.abs(m).max() + 1e-12))
            M = np.mean(acc, 0)
            v = np.abs(M).max()
            ext = [-HALF * 32 - 16, HALF * 32 + 16, HALF * 32 + 16, -HALF * 32 - 16]
            ax.imshow(M, cmap=cm, vmin=-v, vmax=v, extent=ext, interpolation="bilinear")
            ax.add_patch(plt.Circle((0, 0), 64, fill=False, color=GREY, ls="--", lw=0.8))
            ax.plot(0, 0, "+", color=INK, ms=6)
            for sp in ax.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.4)
            lab = f"{ch} {sg}" + (" (surround; centre OFF)" if (ch, sg) == ("white", "ON") else "")
            ax.set_title(f"{lab} (n = {len(g)}, median {g.dist_um.median():.0f} µm)", fontsize=9 if ch != "white" else 8,
                         color=CH_C[ch], pad=3)
            if k == 0:
                ax.set_ylabel(f"{sg}", fontsize=11, fontweight="bold", color=OFF_C if sg == "OFF" else "#b07800")
    fig.text(0.05, 0.548, "c  Average maps (each cell rotated so its blob points right; dashed circle = 64 µm; + = white RF "
             "centre; ±320 µm)", fontsize=10.5, color=INK)
    fig.text(0.05, 0.012, "Cells: a lobe of that sign at that channel (pooled STA within 64 or 256 µm, |z| > 3). Reference = RF "
             "centre from the white noise, so even central inputs sit ~30-50 µm off (one 32 µm block + white-to-colour "
             "registration). The rotation always puts the blob on the right.", fontsize=8.5, color=INK)
    fig.suptitle("03/12/2026: OFF inputs (every colour) and red ON sit on the RF centre; violet / UV ON beside it; white ON only as a surround",
                 x=0.05, ha="left", fontsize=12.5)
    save(fig, "fig_F17_lobe_location_all", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
