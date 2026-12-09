"""
03/12/2026 (9 Dec 2026, Laura): what do RFs with an ON and an OFF lobe at DIFFERENT places (> 64 um apart) look like?
All colour examples (610 / 500 / 420 / 365) and 4 white examples (strongest ON lobe). Per example: the map at the OFF
lobe's peak time, the map at the ON lobe's peak time (kernel_stack, 32 um blocks, 3 x 3 smoothing, coolwarm: red = ON,
blue = OFF, scaled to the larger lobe), and the time courses at the two lobe positions (3 x 3 blocks, z units).
+ = white RF centre (RF pipeline position); o = OFF lobe centre, x = ON lobe centre.
Reads lobe_location_from_white_peak.csv (fig_lobe_location_peak_03_12.py).
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/on_off_different_places.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, INK  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
CH_L = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
CW = plt.get_cmap("coolwarm")
LAGS = -400 + 10 * np.arange(46)
HALF = 10


def main():
    d = pd.read_csv(OUT / "lobe_location_from_white_peak.csv")
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    ex = []
    for (c, ch), g in d.groupby(["cell", "channel"]):
        on, off = g[g.polarity == "ON"], g[g.polarity == "OFF"]
        if len(on) and len(off):
            on, off = on.iloc[0], off.iloc[0]
            sep = np.hypot(on.dy_um - off.dy_um, on.dx_um - off.dx_um)
            if sep > 64:
                ex.append(dict(cell=c, channel=ch, on=on, off=off, sep=sep, zon=on.z))
    E = pd.DataFrame(ex)
    sel = pd.concat([E[E.channel != "white"].sort_values(["channel", "zon"], ascending=[True, False]),
                     E[E.channel == "white"].sort_values("zon", ascending=False).head(4)])
    n = len(sel)
    per_row = 2
    nrow = int(np.ceil(n / per_row))
    fig, axs = plt.subplots(nrow, 3 * per_row, figsize=(19, 2.9 * nrow + 1),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.6] * per_row), squeeze=False)
    for a in axs.flat:
        a.axis("off")
    for k, (_, r) in enumerate(sel.iterrows()):
        row, col = divmod(k, per_row)
        a1, a2, a3 = axs[row, 3 * col], axs[row, 3 * col + 1], axs[row, 3 * col + 2]
        c, ch, on, off = int(r.cell), r.channel, r.on, r.off
        K = STK[kcells.index(c)][leds.index(ch)]
        y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
        yy, xx = np.mgrid[:K.shape[1], :K.shape[2]]
        Kz = K / (K[:, np.hypot(yy - y0, xx - x0) * 32 > 450].std() + 1e-12)
        Ks = uniform_filter(Kz, size=(1, 3, 3))
        py, px = off.py, off.px                                   # white RF centre (blocks)
        iy, ix = int(round(py)), int(round(px))
        e = (HALF + .5) * 32
        ext = [(ix - px - HALF - .5) * 32, (ix - px + HALF + .5) * 32, (iy - py + HALF + .5) * 32, (iy - py - HALF - .5) * 32]
        maps = []
        for lobe in (off, on):
            li = int(np.argmin(np.abs(LAGS - lobe.lag_ms)))
            maps.append(np.pad(Ks[li], HALF, constant_values=np.nan)[iy:iy + 2 * HALF + 1, ix:ix + 2 * HALF + 1])
        v = max(np.nanmax(np.abs(m)) for m in maps)
        for a, m, lobe, nm in ((a1, maps[0], off, "OFF"), (a2, maps[1], on, "ON")):
            a.axis("on"); a.set_xticks([]); a.set_yticks([])
            a.imshow(m, cmap="coolwarm", vmin=-v, vmax=v, extent=ext, interpolation="nearest")
            a.plot(0, 0, "+", color="black", ms=9, mew=1.4)
            a.plot(off.dx_um, off.dy_um, "o", mfc="none", mec="black", ms=7, mew=1.1)
            a.plot(on.dx_um, on.dy_um, "x", color="black", ms=7, mew=1.3)
            a.set_xlim(-e, e); a.set_ylim(e, -e)
            a.set_title(f"at {nm} peak, {lobe.lag_ms:.0f} ms", fontsize=8)
            for sp in a.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.4)
        a1.set_ylabel(f"cell {c}\n{CH_L[ch]}", fontsize=9, color=CH_C[ch], fontweight="bold")
        a3.axis("on")
        for lobe, colr, nm in ((off, CW(0.0), "at OFF lobe"), (on, CW(1.0), "at ON lobe")):
            by = int(round(lobe.py + lobe.dy_um / 32)); bx = int(round(lobe.px + lobe.dx_um / 32))
            near = (np.abs(yy - by) <= 1) & (np.abs(xx - bx) <= 1)
            a3.plot(LAGS, Kz[:, near].mean(1), color=colr, lw=1.6,
                    label=f"{nm}: {np.hypot(lobe.dy_um, lobe.dx_um):.0f} µm from +")
        a3.axhline(0, color="#999999", lw=0.5); a3.axvline(0, color=INK, lw=0.8, ls=":")
        a3.set_xlim(-400, 50); a3.tick_params(labelsize=7)
        a3.spines[["top", "right"]].set_visible(False)
        a3.legend(frameon=False, fontsize=6.8, loc="lower left")
        a3.set_title(f"time courses (z); lobes {r.sep:.0f} µm apart", fontsize=8)
    fig.suptitle(f"03/12/2026: RFs with an ON and an OFF lobe at DIFFERENT places (> 64 µm apart): all {len(E[E.channel != 'white'])} "
                 "colour cases + 4 white examples (of 34)\nMaps at each lobe's peak time (red = ON, blue = OFF, 640 µm wide); "
                 "+ = white RF centre (pipeline), o = OFF lobe centre, x = ON lobe centre; right: STA at the two lobes "
                 "(dotted = spike)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "on_off_different_places.png", dpi=95)
    print(E.groupby("channel").size().to_dict(), "| shown", n)


if __name__ == "__main__":
    main()
