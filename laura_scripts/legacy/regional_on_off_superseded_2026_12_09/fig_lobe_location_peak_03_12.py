"""
03/12/2026 (9 Dec 2026, Laura): where every channel's ON and OFF input sits, measured from the PEAK of the white centre -
presented as yesterday's F17 (fig_F17_lobe_location_all.py), which Laura liked.

Cells: the 84 cells with a white RF and >= 1 colour RF (colour_vs_white_03_12.csv, colour_vs_white_rf_03_12.py).
Inputs: per cell x channel x sign, the strongest signal of that sign within r_c + 160 um of the white RF, z > 5 (kernel_stack,
32 um blocks, 3 x 3 smoothing); blob = values beyond 50 % of that peak; position = blob centre of mass.
Reference: the white centre PEAK = block with the strongest white signal within 250 um (as own_rf_03_12.py).
a  distance of each ON / OFF blob from the white centre peak (dots = cells, filled OFF / open ON; line = median;
   top = median um and cells within 64 um / all; grey = 64 um)
b  how often: % of the 84 cells with an OFF / ON input at each channel
c  average maps per channel and sign: each cell's map at the blob's peak time, centred on the white peak, scaled to its own
   max, rotated so the blob points right, averaged; dashed circle = 64 um; + = white centre peak
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/lobe_location_from_white_peak.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import rotate, shift, uniform_filter

from pipeline_centre import pipeline_centres

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, GREY, INK, OFF_C, ON_C, clean  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
CH = ["white", "610", "500", "420", "365"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
CH_L = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -30)
HALF = 10
MIN_N = 5
CENTRE = 64


def main():
    T = pd.read_csv(OUT / "colour_vs_white_03_12.csv")
    cells = list(dict.fromkeys(T.cell))
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    H, W = STK.shape[-2:]
    yy, xx = np.mgrid[:H, :W]
    # white centre = RF pipeline position (database, 2 um resolution) in block units; if it is > 2 blocks from the centre
    # of the white OFF blob (pipeline picked something else: cells 53, 75, 209), use the white blob centre instead
    pcen = pipeline_centres()
    peak, fallback = {}, []
    for c in cells:
        y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
        w = T[(T.cell == c) & (T.channel == "white") & (T.polarity == "OFF")].iloc[0]
        by, bx = y0 + w.dy_um / 32, x0 + w.dx_um / 32
        py, px = pcen.get(c, (by, bx))
        if np.hypot(py - by, px - bx) > 2:
            py, px = by, bx
            fallback.append(c)
        peak[c] = (py, px, y0, x0)
    print("pipeline centre replaced by the white blob centre (pipeline position > 2 blocks off):", fallback)
    d = T[T.present].copy()
    d["py"] = d.cell.map(lambda c: peak[c][0]); d["px"] = d.cell.map(lambda c: peak[c][1])
    # blob position relative to the white centre (dy/dx in the csv are relative to block y0, x0)
    d["dy_um"] = d.dy_um - (d.py - d.cell.map(lambda c: peak[c][2])) * 32
    d["dx_um"] = d.dx_um - (d.px - d.cell.map(lambda c: peak[c][3])) * 32
    d["dist_um"] = np.hypot(d.dy_um, d.dx_um)
    # biphasic part: a lobe that is WEAKER than an opposite-sign lobe of the same channel at the same place (blobs within
    # 64 um) - the kernel's polarity is its stronger lobe, the weaker one (before or after it) is its biphasic part. Not
    # counted as an input of its own sign.
    d["early_half"] = False
    for i, r in d.iterrows():
        o = d[(d.cell == r.cell) & (d.channel == r.channel) & (d.polarity != r.polarity)]
        if len(o):
            o = o.iloc[0]
            same_place = np.hypot(r.dy_um - o.dy_um, r.dx_um - o.dx_um) <= 64
            d.loc[i, "early_half"] = bool(same_place and r.z < o.z)
    d.to_csv(OUT / "lobe_location_from_white_peak.csv", index=False)
    E = d[d.early_half]
    d = d[~d.early_half]
    N = len(cells)

    fig = plt.figure(figsize=(19, 12))
    # a: distances
    ax = fig.add_axes([0.05, 0.6, 0.55, 0.32])
    xt, xl = [], []
    for k, ch in enumerate(CH):
        for j, sg in enumerate(["OFF", "ON"]):
            v = d[(d.channel == ch) & (d.polarity == sg)].dist_um.to_numpy()
            x = k * 2.6 + j
            xt.append(x); xl.append(f"{CH_L[ch]}\n{sg}" )
            if len(v) == 0:
                continue
            ax.scatter(np.full(len(v), x) + np.random.default_rng(int(x * 10)).uniform(-0.18, 0.18, len(v)), v, s=9,
                       facecolors=CH_C[ch] if sg == "OFF" else "none", edgecolors=CH_C[ch], lw=0.8, alpha=0.7, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
            ax.text(x, 262, f"{np.median(v):.0f} µm\nn = {len(v)}", ha="center", va="bottom",
                    fontsize=7.5, color=ON_C if sg == "ON" else OFF_C, fontweight="bold")
    ax.set_xticks(xt, xl, fontsize=8.5)
    for t, ch in zip(ax.get_xticklabels(), [c for c in CH for _ in range(2)]):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 300); ax.set_ylabel("lobe distance from the white RF centre (µm)")
    ax.set_title("a  Distance of each lobe from the white RF centre (top: median distance, number of cells; filled OFF, "
                 "open ON; bar = median)", loc="left", fontsize=10.5, pad=28)
    clean(ax)

    # b: how often
    ax = fig.add_axes([0.67, 0.6, 0.3, 0.32])
    for k, ch in enumerate(CH):
        for j, (sg, col) in enumerate([("OFF", OFF_C), ("ON", ON_C)]):
            n = d[(d.channel == ch) & (d.polarity == sg)].cell.nunique()
            x = k + (j - 0.5) * 0.38
            ax.bar(x, 100 * n / N, 0.36, color=col)
            ax.text(x, 100 * n / N + 1.5, str(n), ha="center", fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_xticks(range(5), [CH_L[c] for c in CH])
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylabel(f"% of the {N} cells")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (OFF_C, ON_C)], labels=["OFF", "ON"],
              frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.set_title("b  How often each input is found (number = cells)", loc="left", fontsize=10.5)
    clean(ax)

    # c: rotated mean maps, centred on the white peak
    cm = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])
    for i, sg in enumerate(["OFF", "ON"]):
        for k, ch in enumerate(CH):
            ax = fig.add_axes([0.05 + k * 0.185, 0.07 + (1 - i) * 0.245, 0.15, 0.2])
            g = d[(d.channel == ch) & (d.polarity == sg)]
            ax.set_xticks([]); ax.set_yticks([])
            if len(g) < MIN_N:
                ax.text(0.5, 0.5, f"{CH_L[ch]} {sg}: n = {len(g)}\n(too few)", transform=ax.transAxes, ha="center",
                        va="center", fontsize=8, color=GREY)
                for sp in ax.spines.values():
                    sp.set_color("#dddddd")
                continue
            acc = []
            for _, r in g.iterrows():
                S = STK[kcells.index(r.cell)][leds.index(ch)]
                lag = int(np.argmin(np.abs(LAGS - r.lag_ms)))
                m = np.pad(uniform_filter(S, size=(1, 2, 2))[lag], HALF + 1, constant_values=0)
                iy, ix = int(round(r.py)), int(round(r.px))
                m = m[iy:iy + 2 * HALF + 3, ix:ix + 2 * HALF + 3]
                m = shift(m, (iy - r.py, ix - r.px), order=1)[1:-1, 1:-1]       # pipeline centre exactly in the middle
                ang = np.degrees(np.arctan2(r.dy_um, r.dx_um)) if r.dist_um > 0 else 0
                m = rotate(np.nan_to_num(m), ang, reshape=False, order=1)
                acc.append(m / (np.abs(m).max() + 1e-12))
            M = np.mean(acc, 0)
            v = np.abs(M).max()
            ext = [-HALF * 32 - 16, HALF * 32 + 16, HALF * 32 + 16, -HALF * 32 - 16]
            ax.imshow(M, cmap=cm, vmin=-v, vmax=v, extent=ext, interpolation="bilinear")
            ax.plot(0, 0, "+", color=INK, ms=6)
            for sp in ax.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.4)
            lab = f"{CH_L[ch]} {sg}"
            ax.set_title(f"{lab} (n = {len(g)}, median {g.dist_um.median():.0f} µm)",
                         fontsize=9 if ch != "white" else 8, color=CH_C[ch], pad=3)
            if k == 0:
                ax.set_ylabel(f"{sg}", fontsize=11, fontweight="bold", color=OFF_C if sg == "OFF" else "#b07800")
    fig.text(0.05, 0.548, "c  Average maps (each cell centred on its white RF centre and rotated so its lobe points right; "
             "+ = white RF centre; ±320 µm)", fontsize=10.5, color=INK)
    fig.text(0.05, 0.012, f"Cells: the {N} cells with a white RF and >= 1 colour RF. Input = strongest blob of that sign "
             "within the white centre radius + 160 µm, z > 5 (32 µm blocks). White RF centre = RF pipeline position "
             f"(database), except cells {fallback} where it is > 2 blocks from the white OFF lobe (white lobe centre used). "
             "The rotation always puts the lobe on the right.\nA lobe WEAKER than an opposite lobe of the same colour at the "
             "same place (within 64 µm) is the biphasic part of that kernel and is not counted; white ON is then only the ON "
             f"surround. Not counted: {len(E)} lobes.", fontsize=8.5, color=INK)
    fig.suptitle("03/12/2026: where each colour's ON and OFF lobes sit, measured from the white RF centre (RF pipeline position)",
                 x=0.05, y=1.0, ha="left", fontsize=12.5)
    fig.savefig(OUT / "lobe_location_from_white_peak.png", dpi=110, bbox_inches="tight")
    print(d.groupby(["channel", "polarity"]).agg(n=("cell", "size"), median_um=("dist_um", "median"),
                                                  ).to_string())


if __name__ == "__main__":
    main()
