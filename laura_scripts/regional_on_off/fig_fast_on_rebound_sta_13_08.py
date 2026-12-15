"""
Blue-cone ablation 13/08/2026: the fast ON rebound shown directly in the STAs (15 Dec 2026, Laura: "where am I seeing
the fast rebound comparison? can I see it in the STA?").

Same cells and measures as fig_rf_structure_blue_ablation_13_08.py (OFF-centre, QI > 20, centre SNR >= 20).
  Row 1  A: mean centre (0-48 um) STA time course, zoomed to -250..+50 ms (each cell scaled to its OFF peak = -1);
         B-D: every cell's centre time course as one line of a heat map, sorted by rebound size (top = largest),
         same colour scale in all three, so the red band just after the blue OFF peak is the rebound.
  Rows 2-4  example cells: one column per group, the cells with the largest, median and 25th-percentile rebound:
         centre time course (left) with the OFF peak and rebound times marked, and the STA map at each of those times.
Rebound = largest positive 0-48 um value after the OFF peak (peak..0 ms), / OFF peak.

Run:  python fig_fast_on_rebound_sta_13_08.py
Figure: Box Figures/cone_ablation_exploration/blue_cone_ablation/fast_on_rebound_sta_examples.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_ring_structure_03_12 import CMAP, LAGS, NB, ring_courses  # noqa: E402
from fig_rf_structure_blue_ablation_13_08 import COL, GROUPS, LABEL, OUT, RR, SNR_MIN, features, load  # noqa: E402

ZOOM = (LAGS >= -250) & (LAGS <= 50)
EXT = 16 * NB / 2
MAP_HALF = 240                                    # um shown in the example maps


def cells():
    out = {g: [] for g in GROUPS}
    for grp, cell, qi, z in load():
        f = features(z)
        if f["polarity"] != "OFF" or f["snr"] < SNR_MIN:
            continue
        c = ring_courses(z, RR, [(0, 48)])[0]
        peak = abs(c[np.argmin(np.abs(LAGS - f["peak_ms"]))])
        post = (LAGS > f["peak_ms"]) & (LAGS <= 0)
        k_reb = np.flatnonzero(post)[np.nanargmax(c[post])]
        out[grp].append(dict(cell=cell, qi=qi, z=z, c=c / peak, reb=f["late_opp"], snr=f["snr"],
                             t_off=f["peak_ms"], t_reb=LAGS[k_reb]))
    for g in out:
        out[g].sort(key=lambda d: -d["reb"])
    return out


def avg_map(z, t):
    k = int(np.argmin(np.abs(LAGS - t)))
    return np.nanmean(z[max(k - 1, 0):k + 2], axis=0)


def main():
    data = cells()
    t = LAGS[ZOOM]
    n = len(GROUPS)
    fig = plt.figure(figsize=(6 * n, 17))
    gs = fig.add_gridspec(4, 3 * n, height_ratios=[1.25, 1, 1, 1], hspace=0.55, wspace=0.35)
    # A: zoomed mean
    a = fig.add_subplot(gs[0, 0:n])
    for g in GROUPS:
        Y = np.array([d["c"] for d in data[g]])[:, ZOOM]
        m, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(len(Y))
        a.plot(t, m, color=COL[g], lw=2, label=f"{g} (n={len(Y)})")
        a.fill_between(t, m - se, m + se, color=COL[g], alpha=0.25, lw=0)
    a.axhline(0, color="k", lw=0.6)
    a.axvspan(-70, 0, color="#f2e6c9", zorder=0)
    a.text(-35, -0.55, "rebound\nwindow", ha="center", fontsize=9)
    a.set_ylim(-1.0, 0.25)
    a.set_xlabel("time rel. spike (ms)")
    a.set_ylabel("centre STA / OFF peak")
    a.set_title("A  mean centre STA (0-48 um), OFF-centre cells\nshaded = s.e.m.", fontsize=10)
    a.legend(fontsize=8, loc="lower left")
    # B-D: heat maps, one row per cell
    for j, g in enumerate(GROUPS):
        a = fig.add_subplot(gs[0, n + 2 * j:n + 2 + 2 * j])
        Y = np.array([d["c"] for d in data[g]])[:, ZOOM]
        im = a.imshow(Y, cmap=CMAP, vmin=-0.4, vmax=0.4, aspect="auto",
                      extent=[t[0] - 5, t[-1] + 5, len(Y), 0], interpolation="nearest")
        a.set_title(f"{'BCDEFG'[j]}  {LABEL[g]}\neach row = one cell, sorted by rebound", fontsize=9)
        a.set_xlabel("time rel. spike (ms)")
        if j == 0:
            a.set_ylabel("cell")
    cb = fig.colorbar(im, ax=fig.axes[-1], fraction=0.06, pad=0.02, extend="both")
    cb.set_label("centre STA / OFF peak\n(blue OFF, red ON; clipped at +-0.4)", fontsize=8)
    # examples: largest, median, 25th percentile rebound per group
    for j, g in enumerate(GROUPS):
        ds = data[g]
        picks = [("largest", ds[0]), ("median", ds[len(ds) // 2]), ("25th pct", ds[int(len(ds) * 0.75)])]
        for i, (what, d) in enumerate(picks):
            row = i + 1
            a = fig.add_subplot(gs[row, 3 * j])
            a.plot(t, d["c"][ZOOM], color=COL[g], lw=1.8)
            a.axhline(0, color="k", lw=0.6)
            a.axvline(d["t_off"], color="#08306b", ls=":", lw=1.2)
            a.axvline(d["t_reb"], color="#99000d", ls=":", lw=1.2)
            a.set_ylim(-1.1, 0.75)
            a.set_title(f"{g} cell {d['cell']}\n{what} rebound: {d['reb']:.2f} x OFF", fontsize=8.5, color=COL[g])
            a.tick_params(labelsize=7)
            if row == 3:
                a.set_xlabel("time (ms)", fontsize=8)
            for k, (tt, name) in enumerate(((d["t_off"], "OFF"), (d["t_reb"], "rebound"))):
                m = avg_map(d["z"], tt)
                b = fig.add_subplot(gs[row, 3 * j + 1 + k])
                v = np.nanmax(np.abs(avg_map(d["z"], d["t_off"])))       # both maps on the OFF-peak scale
                b.imshow(m, cmap=CMAP, vmin=-v, vmax=v, extent=[-EXT, EXT, EXT, -EXT], interpolation="nearest")
                b.add_patch(plt.Circle((0, 0), 48, fill=False, color="k", lw=0.8))
                b.set_xlim(-MAP_HALF, MAP_HALF); b.set_ylim(MAP_HALF, -MAP_HALF)
                b.set_xticks([]); b.set_yticks([])
                b.set_title(f"{name} {tt:.0f} ms", fontsize=8)
    fig.text(0.5, 0.005, "Examples: centre STA (dotted blue = OFF peak, dotted red = rebound time) and the STA map at each time "
             f"(+-{MAP_HALF} um, circle = 48 um centre, both maps on the OFF-peak colour scale, so a faint red centre at the "
             "rebound time = a small rebound). OFF-centre cells, QI > 20, SNR >= 20.", ha="center", fontsize=9)
    fig.savefig(OUT / "fast_on_rebound_sta_examples.png", dpi=100, bbox_inches="tight")
    print("saved", OUT / "fast_on_rebound_sta_examples.png")


if __name__ == "__main__":
    main()
