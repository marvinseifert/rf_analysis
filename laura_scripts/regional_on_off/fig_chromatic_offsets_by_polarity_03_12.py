"""
03/12/2026 (10 Dec 2026, Laura): are colour RFs offset differently depending on whether their centre is ON or OFF?
(e.g. is UV ON always offset relative to green while UV OFF is not?)
RFs: colour RF and reference RF both pipeline QI > QMIN (argument; default 20, also run with 10 for more ON RFs).
Positions: chromatic_offsets.py (centroid of |cm_most_important| > 50 %, projected frame), relative to the cell's WHITE RF
(row 1; chromatic_offsets_03_12_2026_whiteref) or GREEN RF (row 2; chromatic_offsets_03_12_2026).
Polarity of each colour RF: peak_location_cm.csv (fig_peak_location_cm_03_12.py: sign of the pipeline sta_single_pixel at
the RF centre).
One polar plot per colour x polarity: dots = RFs (direction, distance um; +y down); inset = average shift (arrow, 95 % CI;
dashed circle = 16 um resolution). Text: n, average shift, p (t tests on x and y, smaller p x 2), and how tightly the
directions cluster (R = mean resultant length, Rayleigh p; offsets >= 16 um only).
Output: Box Figures/rf_analysis/regional_on_off/chromatic_offsets_by_polarity_03_12_QI<QMIN>.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BOX = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
COL = {"610": "red", "500": "green", "420": "blue", "365": "purple"}
NAME = {"610": "red", "500": "green", "420": "blue", "365": "UV"}
import sys
QMIN = int(sys.argv[1]) if len(sys.argv) > 1 else 20      # python fig_chromatic_offsets_by_polarity_03_12.py [20 | 10]
RMAX = 150


def rayleigh(ang):
    n = len(ang)
    if n < 3:
        return np.nan, np.nan
    R = np.hypot(np.cos(ang).mean(), np.sin(ang).mean())
    z = n * R ** 2
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n))     # Zar's approximation
    return R, min(p, 1.0)


def main():
    pol = pd.read_csv(BOX / "colour_vs_white_03_12" / "peak_location_cm.csv", dtype={"channel": str})
    pol = pol.set_index(["cell", "channel"]).polarity
    rows = [("white", BOX / "chromatic_offsets_03_12_2026_whiteref" / "chromatic_offsets.csv"),
            ("500", BOX / "chromatic_offsets_03_12_2026" / "chromatic_offsets.csv")]
    cols = [(l, p) for l in ["610", "500", "420", "365"] for p in ("ON", "OFF")]
    fig = plt.figure(figsize=(30, 12.5))
    gs = fig.add_gridspec(2, len(cols), hspace=0.75, wspace=0.75, left=0.03, right=0.965, top=0.86, bottom=0.12)
    out = []
    for i, (ref, f) in enumerate(rows):
        T = pd.read_csv(f, dtype={"channel": str})
        rq = T[T.channel == ref].set_index("cell").qi
        T["pol"] = [pol.get((c, ch), "?") for c, ch in zip(T.cell, T.channel)]
        for j, (l, p) in enumerate(cols):
            if l == ref:
                a = fig.add_subplot(gs[i, j]); a.axis("off")
                a.text(0.5, 0.5, "reference\n(green)", transform=a.transAxes, ha="center", color="#999999")
                continue
            g = T[(T.channel == l) & (T.pol == p) & (T.qi > QMIN) & (T.cell.map(rq) > QMIN)]
            a = fig.add_subplot(gs[i, j], projection="polar")
            a.set_theta_zero_location("E"); a.set_theta_direction(-1)          # +y down, as the RF maps
            a.set_rmax(RMAX); a.set_rticks([16, 50, 100, 150]); a.tick_params(labelsize=6)
            a.set_thetagrids([0, 90, 180, 270], ["right", "down", "left", "up"], fontsize=6.5)
            th = np.linspace(0, 2 * np.pi, 100)
            a.plot(th, np.full_like(th, 16), ls="--", color="#999999", lw=0.8)
            a.set_title(f"{NAME[l]} {p}", fontsize=11, color=COL[l], fontweight="bold", pad=10)
            if not len(g):
                a.text(0.5, 0.5, "n = 0", transform=a.transAxes, ha="center", color="#999999")
                continue
            ang = np.arctan2(g.gy_um, g.gx_um)
            a.scatter(ang, np.minimum(g.gdist_um, RMAX), s=14 if p == "ON" else 10,
                      color=COL[l], alpha=0.7 if p == "ON" else 0.45, lw=0, marker="o" if p == "OFF" else "D")
            mx, my = g.gx_um.mean(), g.gy_um.mean()
            pv = (min(stats.ttest_1samp(g.gx_um, 0)[1], stats.ttest_1samp(g.gy_um, 0)[1]) * 2) if len(g) > 2 else np.nan
            big = g.gdist_um >= 16
            R, pr = rayleigh(ang[big].to_numpy())
            out.append(dict(ref=ref, colour=NAME[l], pol=p, n=len(g), shift=np.hypot(mx, my), dx=mx, dy=my, p=pv,
                            median_dist=g.gdist_um.median(), R=R, rayleigh_p=pr, n16=int(big.sum())))
            txt = (f"n = {len(g)}, median distance {g.gdist_um.median():.0f} µm\naverage shift {np.hypot(mx, my):.0f} µm"
                   + (f", p = {min(pv, 1):.2g}" if np.isfinite(pv) else "")
                   + (f"\ndirections (>= 16 µm, n = {int(big.sum())}): R = {R:.2f}, p = {pr:.2g}" if np.isfinite(R) else ""))
            a.text(0.5, -0.12, txt, transform=a.transAxes, ha="center", va="top", fontsize=7.5)
            ins = a.inset_axes([0.92, 0.72, 0.42, 0.42], transform=a.transAxes)
            ci = [1.96 * g[c].std(ddof=1) / np.sqrt(len(g)) if len(g) > 2 else 0 for c in ("gx_um", "gy_um")]
            lim = max(30, 1.3 * np.hypot(mx, my))
            ins.annotate("", xy=(mx, my), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=COL[l], lw=2,
                                                                          mutation_scale=10, shrinkA=0, shrinkB=0))
            ins.errorbar(mx, my, xerr=ci[0], yerr=ci[1], fmt="none", ecolor=COL[l], elinewidth=0.8, alpha=0.6, capsize=1.5)
            ins.plot(0, 0, "+", color="black", ms=8, mew=1.4)
            ins.add_patch(plt.Circle((0, 0), 16, fill=False, ls="--", color="#999999", lw=0.7))
            ins.set_xlim(-lim, lim); ins.set_ylim(lim, -lim); ins.set_aspect("equal"); ins.tick_params(labelsize=5)
        fig.text(0.005, 0.69 - 0.43 * i, f"relative to\n{'WHITE' if ref == 'white' else 'GREEN (500 nm)'}",
                 fontsize=13, fontweight="bold", va="center")
    fig.suptitle(f"03/12/2026: colour RF offsets split by the polarity of the RF centre (ON vs OFF), both RFs QI > {QMIN}. "
                 "Dots = RFs (direction, distance µm; ON = diamonds); inset = average shift (arrow, 95 % CI; dashed = 16 µm "
                 "resolution);\nR = how tightly the directions of offsets >= 16 µm cluster (0 = random, 1 = all the same "
                 "way; Rayleigh p). Polarity = sign of the pipeline sta_single_pixel at the RF centre.", x=0.01, ha="left",
                 fontsize=11.5)
    fig.savefig(BOX / f"chromatic_offsets_by_polarity_03_12_QI{QMIN}.png", dpi=90)
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
