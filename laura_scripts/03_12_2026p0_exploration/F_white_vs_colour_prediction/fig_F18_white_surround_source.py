"""
Figure F18 (8 Dec 2026): where does the white ON surround come from? (Laura)
Groups: the 9 'white ON' cells of build_11 (white ON blob beside the centre = strong ON ring) vs all other cells with a white
OFF RF. Reference = white RF centre (scf_pred.pkl location). kernel_stack.npz (32 um blocks).
Ring = 96-256 um from the centre; ring z = ring mean at its strongest lag (-300..-50 ms) / noise, noise = SD over lags of the
mean of the blocks > 480 um away, scaled to the ring size. Sign of the ring z = ON (+) or OFF (-).
a  mean maps per channel at each cell's ring-peak lag, each map scaled to its own max (colour scale +-0.4, so the centre
   saturates and the ring is visible); circles at 96 and 256 um
b  radial profiles at the ring-peak lag, each scaled to its own largest |value|
c  % of cells with an ON ring (z > 3) per channel, and median ring z
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from config import CACHE, GREY, INK, OFF_C, ON_C, clean, save

CH = ["white", "610", "500", "420", "365"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
LAGS = -400 + 10 * np.arange(46)
W = (LAGS >= -300) & (LAGS <= -50)
HALF = 10
RB = np.arange(0, 352, 32)          # radial bins (um)


def cell_stats(S, y0, x0, leds):
    H, Wd = S.shape[2:]
    yy, xx = np.mgrid[:H, :Wd]
    r = np.hypot(yy - y0, xx - x0) * 32
    cen, ring, far = r <= 64, (r > 96) & (r <= 256), r > 480
    out = {}
    for ch in CH:
        k = S[leds.index(ch)]
        tr = k[:, ring].mean(1)
        sd = k[:, far].mean(1)[W].std() * np.sqrt(far.sum() / ring.sum()) + 1e-12
        i = np.flatnonzero(W)[np.argmax(np.abs(tr[W]))]
        m = k[i]
        prof = np.array([m[(r >= a) & (r < a + 32)].mean() if ((r >= a) & (r < a + 32)).any() else np.nan for a in RB])
        mp = np.pad(m, HALF, constant_values=0)[y0:y0 + 2 * HALF + 1, x0:x0 + 2 * HALF + 1]
        out[ch] = dict(z=tr[i] / sd, lag=LAGS[i], prof=prof / (np.nanmax(np.abs(prof)) + 1e-12), map=mp / (np.abs(mp).max() + 1e-12))
    return out


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    STA = ks["sta"]
    cells = list(ks["cells"]); leds = [str(l) for l in ks["leds"]]
    d = pd.read_pickle(CACHE / "lobe_location.pkl")
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    loc = p[p.scale == "centre"].groupby("cell")[["y", "x"]].first()
    won = set(d[(d.channel == "white") & (d.sign == "ON")].cell)
    woff = set(d[(d.channel == "white") & (d.sign == "OFF")].cell)
    groups = {"white ON-surround cells": sorted(won), "other cells (white OFF RF)": sorted(woff - won)}
    res = {g: [cell_stats(STA[cells.index(c)], int(loc.loc[c, "y"]), int(loc.loc[c, "x"]), leds) for c in cs
               if np.isfinite(STA[cells.index(c)]).all()] for g, cs in groups.items()}

    fig = plt.figure(figsize=(19, 13))
    cm = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])
    ext = [-HALF * 32 - 16, HALF * 32 + 16, HALF * 32 + 16, -HALF * 32 - 16]
    for gi, (g, R) in enumerate(res.items()):
        for k, ch in enumerate(CH):
            ax = fig.add_axes([0.05 + k * 0.125, 0.70 - gi * 0.22, 0.11, 0.18])
            M = np.mean([x[ch]["map"] for x in R], 0)
            M = M / (np.abs(M).max() + 1e-12)
            ax.imshow(M, cmap=cm, vmin=-0.4, vmax=0.4, extent=ext, interpolation="bilinear")
            for rad in (96, 256):
                ax.add_patch(plt.Circle((0, 0), rad, fill=False, color=GREY, ls="--", lw=0.7))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.4)
            if gi == 0:
                ax.set_title(ch if ch == "white" else f"{ch} nm", color=CH_C[ch], fontsize=11)
            if k == 0:
                ax.set_ylabel(f"{g}\n(n = {len(R)})", fontsize=9.5)
    fig.text(0.05, 0.905, "a  Mean maps at each cell's ring-peak time (each scaled to its own max; colour scale ±0.4 so the "
             "centre saturates and the ring shows; circles 96 and 256 µm; ±320 µm)", fontsize=10.5)

    # b radial profiles
    ax = fig.add_axes([0.72, 0.5, 0.26, 0.38])
    for ch in CH:
        for gi, (g, R) in enumerate(res.items()):
            P = np.array([x[ch]["prof"] for x in R])
            mu = np.nanmedian(P, 0)
            ax.plot(RB + 16, mu, color=CH_C[ch], lw=2 if gi == 0 else 1, ls="-" if gi == 0 else ":")
    ax.axhline(0, color=GREY, lw=0.6); ax.axvspan(96, 256, color="#eeeeee", lw=0, zorder=0)
    ax.set_ylim(-1.05, 0.6); ax.set_xlim(0, 340)
    ax.set_xlabel("distance from the RF centre (µm)"); ax.set_ylabel("signal / its largest value (median)")
    ax.plot([], [], color=INK, lw=2, label="white ON-surround cells"); ax.plot([], [], color=INK, lw=1, ls=":",
                                                                              label="other cells")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("b  Radial profile (grey = ring; above 0 = ON)", loc="left", fontsize=10.5)
    clean(ax)

    # c bars
    for j, (what, ylab) in enumerate([("pct", "% of cells with an ON ring (z > 3)"), ("med", "median ring z (+ = ON)")]):
        ax = fig.add_axes([0.05 + j * 0.47, 0.07, 0.42, 0.26])
        for k, ch in enumerate(CH):
            for gi, (g, R) in enumerate(res.items()):
                zs = np.array([x[ch]["z"] for x in R])
                v = 100 * (zs > 3).mean() if what == "pct" else np.median(zs)
                ax.bar(k + (gi - 0.5) * 0.38, v, 0.36, color=CH_C[ch], alpha=1 if gi == 0 else 0.35,
                       edgecolor=CH_C[ch])
                ax.text(k + (gi - 0.5) * 0.38, v + (2 if what == "pct" else 0.3) * (1 if v >= 0 else -1),
                        f"{v:.0f}" if what == "pct" else f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=8)
        ax.axhline(0, color=GREY, lw=0.6)
        if what == "med":
            ax.axhline(3, color=GREY, lw=0.6, ls=":"); ax.axhline(-3, color=GREY, lw=0.6, ls=":")
        ax.set_xticks(range(5), CH)
        for t, ch in zip(ax.get_xticklabels(), CH):
            t.set_color(CH_C[ch])
        ax.set_ylabel(ylab)
        if j == 0:
            ax.set_ylim(0, 112)
            ax.bar([0], [0], color=GREY, label="white ON-surround cells"); ax.bar([0], [0], color=GREY, alpha=0.35,
                                                                                 label="other cells")
            ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.set_title(["c  How often each channel has an ON ring", "d  Ring strength and sign (dotted = |z| 3)"][j],
                     loc="left", fontsize=10.5)
        clean(ax)
    fig.text(0.05, 0.012, "Ring = 96-256 µm; ring z = ring mean at its strongest time / noise from blocks > 480 µm away. "
             "White noise ran at 20-90 min, colour noise at 133-230 min (UV ON fades across the colour sets).",
             fontsize=8.5)
    fig.suptitle("03/12/2026: the white ON surround comes mainly from violet (420) and UV (365) ON around the RF; "
                 "500 nm stays OFF in the ring", x=0.05, ha="left", fontsize=12.5)
    save(fig, "fig_F18_white_surround_source", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
