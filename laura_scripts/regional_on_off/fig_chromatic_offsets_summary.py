"""
FINAL summary of chromatic RF offsets (10 Dec 2026, Laura). One row per recording (03/12, 22/10, 15/10), four columns:
  1 relative to the cell's WHITE RF, QI > 10      2 relative to WHITE, QI > 20
  3 relative to the cell's GREEN (500 nm) RF, QI > 10      4 relative to GREEN, QI > 20
An RF is used only if it AND the reference RF have pipeline QI above the threshold.
Each panel: polar plot of every colour RF's offset from the reference (angle = direction, radius = distance, um; +y down
as in the maps), coloured by wavelength; inset (zoomed) = average shift per colour as an arrow (mean x, mean y over
cells; 95 % CI bars) - short arrows cannot be drawn reliably in the 150 um polar plot; dashed circle = 16 um resolution
(32 px checks shuffled in quarters). Text: per colour n, average shift and p (t tests on x and y,
smaller p x 2).
White reference only where the white RF comes from the SAME recording / sort: 03/12 (separate 32px white block, 20-90
min) and 15/10 (white interleaved in the colour noise); 22/10 has no such white RF (white only in Phase_00).
Reads chromatic_offsets_<rec>[_whiteref]/chromatic_offsets.csv (chromatic_offsets.py).
Output: Box Figures/rf_analysis/regional_on_off/chromatic_offsets_summary.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BOX = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
RECS = ["03_12_2026", "22_10_2026", "15_10_2026"]
COL = {"610": "red", "500": "green", "420": "blue", "365": "purple"}
NAME = {"610": "red", "500": "green", "420": "blue", "365": "UV"}
RMAX = 150


def panel(a, T, ref, qmin):
    rq = T[T.channel == ref].set_index("cell").qi
    lines, means = [], []
    for l in ["610", "500", "420", "365"]:
        if l == ref or l not in set(T.channel):
            continue
        g = T[(T.channel == l) & (T.qi > qmin) & (T.cell.map(rq) > qmin)]
        if not len(g):
            continue
        a.scatter(np.arctan2(g.gy_um, g.gx_um), np.minimum(g.gdist_um, RMAX), s=9, color=COL[l], alpha=0.45, lw=0)
        mx, my = g.gx_um.mean(), g.gy_um.mean()
        ci = [1.96 * g[c].std(ddof=1) / np.sqrt(len(g)) if len(g) > 2 else 0 for c in ("gx_um", "gy_um")]
        means.append((l, mx, my, ci))
        p = (min(stats.ttest_1samp(g.gx_um, 0)[1], stats.ttest_1samp(g.gy_um, 0)[1]) * 2) if len(g) > 2 else np.nan
        lines.append((COL[l], f"{NAME[l]}: n = {len(g)}, shift {np.hypot(mx, my):.0f} µm"
                               + (f", p = {min(p, 1):.2g}" if np.isfinite(p) else "")))
    th = np.linspace(0, 2 * np.pi, 100)
    a.plot(th, np.full_like(th, 16), ls="--", color="#999999", lw=0.8)
    a.set_theta_zero_location("E"); a.set_theta_direction(-1)          # +y down, as the RF maps
    a.set_rmax(RMAX); a.set_rticks([16, 50, 100, 150]); a.tick_params(labelsize=6.5)
    a.set_thetagrids([0, 90, 180, 270], ["right", "down", "left", "up"], fontsize=7)
    for k, (c, t) in enumerate(lines):
        a.text(0.5, -0.1 - 0.075 * k, t, transform=a.transAxes, ha="center", va="top", fontsize=7.5, color=c)
    if not lines:
        a.text(0.5, 0.5, "no RFs", transform=a.transAxes, ha="center", color="#999999")
        return
    # inset (zoomed, cartesian, +y down): average shift per colour as an arrow from the reference (+), 95 % CI bars
    ins = a.inset_axes([0.98, 0.6, 0.42, 0.42], transform=a.transAxes)
    lim = max(30, 1.25 * max(np.hypot(mx, my) for _, mx, my, _ in means))
    for l, mx, my, ci in means:
        ins.annotate("", xy=(mx, my), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=COL[l], lw=2,
                                                                      mutation_scale=11, shrinkA=0, shrinkB=0))
        ins.errorbar(mx, my, xerr=ci[0], yerr=ci[1], fmt="none", ecolor=COL[l], elinewidth=0.8, alpha=0.6, capsize=1.5)
    ins.plot(0, 0, "+", color="black", ms=10, mew=1.6)
    ins.add_patch(plt.Circle((0, 0), 16, fill=False, ls="--", color="#999999", lw=0.8))
    ins.set_xlim(-lim, lim); ins.set_ylim(lim, -lim); ins.set_aspect("equal")
    ins.tick_params(labelsize=6); ins.set_title("average shift (µm)", fontsize=7, pad=2)


def main():
    cols = [("white", 10), ("white", 20), ("500", 10), ("500", 20)]
    fig = plt.figure(figsize=(21, 5.6 * len(RECS) + 1.0))
    gs = fig.add_gridspec(len(RECS), 4, hspace=0.62, wspace=0.62, left=0.06, right=0.9,
                          top=1 - 1.4 / (5.6 * len(RECS) + 1.0), bottom=0.07)
    for i, r in enumerate(RECS):
        for j, (ref, qmin) in enumerate(cols):
            f = BOX / f"chromatic_offsets_{r}{'_whiteref' if ref == 'white' else ''}" / "chromatic_offsets.csv"
            if ref == "white" and not f.exists():
                a = fig.add_subplot(gs[i, j]); a.axis("off")
                a.text(0.5, 0.5, f"{r}: no white RF from the same\nrecording / spike sort\n(white noise only in Phase_00)",
                       transform=a.transAxes, ha="center", va="center", fontsize=9, color="#777777")
                continue
            T = pd.read_csv(f, dtype={"channel": str})
            a = fig.add_subplot(gs[i, j], projection="polar")
            panel(a, T, ref, qmin)
            a.set_title(f"relative to {'WHITE' if ref == 'white' else 'GREEN (500 nm)'}, QI > {qmin}", fontsize=10,
                        pad=12)
            if j == 0 or (j == 2 and ref == "500" and i == 1):
                pass
        fig.text(0.01, 1 - (i + 0.5) / len(RECS) * (1 - 1.4 / (5.6 * len(RECS) + 1.0) - 0.07) - 1.4 / (5.6 * len(RECS) + 1.0),
                 r.replace("_", "/")[:5] + "/" + r[-4:], rotation=90, va="center", fontsize=13, fontweight="bold")
    fig.suptitle("Chromatic RF offsets: each colour RF's position relative to the same cell's WHITE RF (left) or GREEN RF "
                 "(right)\ndots = RFs (direction and distance, µm; beyond 150 µm drawn at the edge); inset = average shift per "
                 "colour (arrow, 95 % CI) zoomed; dashed circle = 16 µm resolution; RF and reference must both pass the QI "
                 "threshold",
                 x=0.01, ha="left", fontsize=11.5)
    fig.savefig(BOX / "chromatic_offsets_summary.png", dpi=100)
    print("saved")


if __name__ == "__main__":
    main()
