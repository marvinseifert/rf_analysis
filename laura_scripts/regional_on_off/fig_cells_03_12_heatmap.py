"""
03/12/2026 per-cell heatmap (9 Dec 2026, Laura): every cell with a csteps class (first csteps, 0 min, QI > 0.5) and a
white RF. Columns: csteps response | white STA | white centre | white surround | then for 610 / 500 / 420 / 365 nm:
centre and surround. Coolwarm: ON = red end, OFF = blue end. Centre = full colour (polarity; pale grey = no clear centre,
|z| <= 3). Surround = genuine opposite-sign surround only (z > 3, not spillover of the centre's own lobe); shade =
area-weighted surround / centre on a log scale (0.25x pale, 1x mid, 4x full); white = none.
Rows: ON-OFF, OFF only, ON only; within each, by white surround strength. Reads cells_03_12.csv (cells_03_12.py).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
CW = plt.get_cmap("coolwarm")
ON, OFF, OO, NOC = np.array(CW(1.0)[:3]), np.array(CW(0.0)[:3]), np.array(to_rgb("#8c8c8c")), np.array(to_rgb("#ececec"))
CH = ["white", "610", "500", "420", "365"]
CH_LAB = {"white": "white", "610": "610 nm", "500": "500 nm", "420": "420 nm", "365": "365 nm"}


def shade(pol, f):
    f = float(np.clip(f, 0, 1))
    return np.array(CW(0.5 + 0.5 * f)[:3]) if pol == "ON" else np.array(CW(0.5 - 0.5 * f)[:3])


def lvl(v):
    return 0.12 + 0.88 * (np.log(np.clip(v, 0.25, 4)) - np.log(0.25)) / (np.log(4) - np.log(0.25))


def main():
    R = pd.read_csv(OUT / "cells_03_12.csv")
    X = R[R.csteps.isin(["ON", "ON-OFF", "OFF"]) & R.white_sta.isin(["ON", "OFF"])].copy()
    X["t_rank"] = X.csteps.map({"ON-OFF": 0, "OFF": 1, "ON": 2})
    X["ws"] = np.where(X.white_surround, X.white_ratio, -1)
    X = X.sort_values(["t_rank", "ws"], ascending=[True, False]).reset_index(drop=True)
    n = len(X)
    ncol = 2 + 2 * len(CH)
    img = np.ones((n, ncol, 3))
    for i, r in X.iterrows():
        img[i, 0] = {"ON": ON, "OFF": OFF, "ON-OFF": OO}[r.csteps]
        img[i, 1] = ON if r.white_sta == "ON" else OFF
        for j, ch in enumerate(CH):
            cz = r[f"{ch}_cz"]
            if not np.isfinite(cz) or abs(cz) <= 3:
                img[i, 2 + 2 * j] = NOC
                continue
            pol = "ON" if cz > 0 else "OFF"
            img[i, 2 + 2 * j] = ON if pol == "ON" else OFF
            if r[f"{ch}_surround"]:
                img[i, 3 + 2 * j] = shade("OFF" if pol == "ON" else "ON", lvl(r[f"{ch}_ratio"]))
    h = max(6, n * 0.09)
    fig = plt.figure(figsize=(12, h + 3))
    ax = fig.add_axes([0.2, 1.4 / (h + 3), 0.72, h / (h + 3)])
    ax.imshow(img, aspect="auto", interpolation="nearest")
    labels = ["csteps\n(0 min)", "white\nSTA"] + [f"{CH_LAB[c]}\n{w}" for c in CH for w in ("centre", "surround")]
    ax.set_xticks(range(ncol), labels, fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks([])
    for x in range(ncol - 1):
        ax.axvline(x + 0.5, color="white", lw=1.5)
    for x in (1.5, 3.5):
        ax.axvline(x, color="black", lw=2)
    grp = X.groupby("t_rank").size().cumsum()
    start = 0
    for tr, end in grp.items():
        ax.axhline(end - 0.5, color="black", lw=1.2)
        ax.text(-0.7, (start + end) / 2 - 0.5, f"{['ON-OFF', 'OFF only', 'ON only'][tr]}\n(n = {end - start})",
                ha="right", va="center", fontsize=10, fontweight="bold")
        start = end
    leg = [Patch(color=ON, label="ON"), Patch(color=OFF, label="OFF"), Patch(color=OO, label="ON-OFF (csteps)"),
           Patch(color=NOC, label="no clear centre in that colour"),
           Patch(facecolor="white", edgecolor="#999999", label="no surround"),
           Patch(color=shade("OFF", lvl(0.25)), label="surround 0.25x centre"),
           Patch(color=shade("OFF", lvl(1)), label="surround = centre"),
           Patch(color=shade("OFF", lvl(4)), label="surround >= 4x centre")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.2, 1.3 / (h + 3)), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"03/12/2026: every cell with a csteps response and a white RF (n = {n}) - white and colour centre "
                 "and surround\n(each cell's own pipeline centre size; surround = genuine opposite-sign ring, "
                 "spillover of the centre's own lobe excluded)", x=0.02, ha="left", fontsize=11)
    fig.savefig(OUT / "cells_03_12_heatmap.png", dpi=110, bbox_inches="tight", pad_inches=0.3)
    print("saved", n)


if __name__ == "__main__":
    main()
