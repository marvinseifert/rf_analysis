"""
03/12/2026 (9 Dec 2026, Laura): the nuances the peak figure (peak_location.png) hides - draft for Laura to judge.
Reads peak_opposite.csv + peak_tc.npy (fig_peak_location_03_12.py): per cell x channel the RF peak (strongest point within
320 um of the white peak, |z| > 5) and its OPPOSITE-polarity lobe (strongest opposite-sign point within 320 um, z units,
present if z > 3), and the STA time course at the peak (3 x 3 blocks, scaled so + = the peak's polarity, ~1 at the peak).

a  SHAPE IN TIME: time course at each RF's peak (thin = cells, thick = mean); a dip below 0 = the opposite lobe at the same
   place (biphasic). Dotted = median time of the white peak.
b  HOW BIPHASIC (shown as panel c): opposite lobe at the same place (within the cell's white centre radius, ~72 um) as a fraction of the peak (0 if none there); % >= 0.5.
c  WHERE the opposite lobes are: position relative to the RF's own peak (not rotated: stimulus orientation kept),
   dot size = its size relative to the peak; orange = ON lobe, blue = OFF lobe. (Shown as panel b.)
d  WHEN: time of the opposite lobe minus time of the peak (negative = further before the spike = comes first).
e  WHEN: time of each RF's peak (ms before the spike).
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/rf_nuances.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import INK, OFF_C, ON_C, clean  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
CH = ["white", "610", "500", "420", "365"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
CH_L = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
LAGS = -400 + 10 * np.arange(46)
LIM = 330


def strip(ax, vals, k, col, rng):
    v = np.asarray(vals, float)
    ax.scatter(k + rng.uniform(-0.2, 0.2, len(v)), v, s=10, color=col, alpha=0.7, lw=0, zorder=3)
    if len(v):
        ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=INK, lw=2, zorder=4)


def main():
    P = pd.read_csv(OUT / "peak_opposite.csv")
    TC = np.load(OUT / "peak_tc.npy")
    P["bi"] = np.where(P.opp_present & P.opp_same, P.opp_ratio, 0.0)
    wlag = P[P.channel == "white"].lag_ms.median()
    rng = np.random.default_rng(1)

    fig = plt.figure(figsize=(19, 15))
    # a: time courses
    for k, ch in enumerate(CH):
        ax = fig.add_axes([0.05 + k * 0.19, 0.71, 0.155, 0.2])
        idx = np.flatnonzero(P.channel.values == ch)
        for i in idx:
            ax.plot(LAGS, TC[i], color=CH_C[ch], lw=0.4, alpha=0.18)
        ax.plot(LAGS, TC[idx].mean(0), color=CH_C[ch], lw=2.4)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(wlag, color=INK, lw=0.8, ls=":")
        ax.set_xlim(-400, 50); ax.set_ylim(-1.0, 1.3)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{CH_L[ch]} (n = {len(idx)})", color=CH_C[ch], fontsize=10)
        ax.set_xlabel("ms before spike", fontsize=8)
        if k == 0:
            ax.set_ylabel("STA at the peak\n(1 = peak; below 0 =\nopposite polarity)", fontsize=8.5)
        clean(ax)
    fig.text(0.05, 0.945, "a  SHAPE IN TIME: STA at each RF's peak, flipped so the peak points up (thin = cells, thick = mean). "
             "A dip below 0 = a lobe of the opposite polarity at the same place (biphasic). Dotted = white peak time.",
             fontsize=10.5, color=INK)

    # c: where the opposite lobes are
    for k, ch in enumerate(CH):
        ax = fig.add_axes([0.05 + k * 0.19, 0.39, 0.155, 0.24])
        q = P[(P.channel == ch) & P.opp_present]
        polo = np.where(q.polarity == "ON", "OFF", "ON")
        jit = rng.uniform(-6, 6, (len(q), 2))
        ax.scatter(q.opp_dx_um + jit[:, 0], q.opp_dy_um + jit[:, 1], s=8 + 120 * np.clip(q.opp_ratio, 0, 1.2),
                   c=[ON_C if p == "ON" else OFF_C for p in polo], alpha=0.6, lw=0)
        ax.plot(0, 0, "+", color=INK, ms=11, mew=1.5)
        ax.set_xlim(-LIM, LIM); ax.set_ylim(LIM, -LIM); ax.set_aspect("equal")
        ax.set_xticks([-300, 0, 300]); ax.set_yticks([-300, 0, 300]); ax.tick_params(labelsize=7)
        for sp in ax.spines.values():
            sp.set_color(CH_C[ch]); sp.set_linewidth(1.4)
        same = (q.opp_same).sum()
        ax.set_title(f"{CH_L[ch]}: {len(q)} opposite lobes\n({same} at the peak, {len(q) - same} elsewhere)",
                     color=CH_C[ch], fontsize=9)
        if k == 0:
            ax.set_ylabel("µm from the RF's own peak", fontsize=8.5)
    fig.text(0.05, 0.655, "b  WHERE: position of each opposite-polarity lobe relative to the RF's own peak (+), not rotated "
             "(stimulus orientation kept); dot size = its size relative to the peak; orange = ON lobe, blue = OFF lobe",
             fontsize=10.5, color=INK)

    # b: how biphasic
    ax = fig.add_axes([0.05, 0.06, 0.25, 0.25])
    for k, ch in enumerate(CH):
        v = P[P.channel == ch].bi
        strip(ax, v, k, CH_C[ch], rng)
        ax.text(k, 1.32, f"{100 * (v >= 0.5).mean():.0f}%", ha="center", fontsize=9, color=CH_C[ch], fontweight="bold")
    ax.axhline(0.5, color="#999999", lw=0.8, ls=":")
    ax.set_xticks(range(5), [CH_L[c] for c in CH], fontsize=8.5)
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylim(-0.03, 1.4); ax.set_ylabel("opposite lobe at the peak / peak")
    ax.set_title("c  HOW BIPHASIC (top: % with an opposite lobe at\n    the same place at least half the peak)",
                 loc="left", fontsize=10.5)
    clean(ax)

    # d: timing of the opposite lobe relative to the peak
    ax = fig.add_axes([0.37, 0.06, 0.28, 0.25])
    xt, xl = [], []
    for k, ch in enumerate(CH):
        for j, (lab, m) in enumerate((("same\nplace", True), ("else-\nwhere", False))):
            q = P[(P.channel == ch) & P.opp_present & (P.opp_same == m)]
            x = k * 2.5 + j
            strip(ax, q.opp_lag_ms - q.lag_ms, x, CH_C[ch], rng)
            xt.append(x); xl.append(f"{ch}\n{lab}")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(xt, xl, fontsize=7.5)
    for t, ch in zip(ax.get_xticklabels(), [c for c in CH for _ in range(2)]):
        t.set_color(CH_C[ch])
    ax.set_ylabel("opposite lobe time - peak time (ms)\n<- comes first | comes after ->")
    ax.set_title("d  WHEN is the opposite lobe, relative to the peak?", loc="left", fontsize=10.5)
    clean(ax)

    # e: time of the peak
    ax = fig.add_axes([0.72, 0.06, 0.25, 0.25])
    for k, ch in enumerate(CH):
        for pol, mk in (("OFF", "o"), ("ON", "s")):
            q = P[(P.channel == ch) & (P.polarity == pol)]
            if len(q):
                ax.scatter(k + (0.18 if pol == "ON" else -0.06) + rng.uniform(-0.1, 0.1, len(q)), q.lag_ms, s=10,
                           marker=mk, color=OFF_C if pol == "OFF" else ON_C, alpha=0.7, lw=0)
        v = P[P.channel == ch].lag_ms
        ax.plot([k - 0.3, k + 0.3], [v.median()] * 2, color=INK, lw=2)
        ax.text(k, -20, f"{v.median():.0f}", ha="center", fontsize=9, color=CH_C[ch], fontweight="bold")
    ax.set_xticks(range(5), [CH_L[c] for c in CH], fontsize=8.5)
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylim(-310, -10); ax.set_ylabel("time of the peak (ms before spike)")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=OFF_C), plt.Line2D([], [], marker="s", ls="", color=ON_C)],
              labels=["OFF peak", "ON peak"], frameon=False, fontsize=8, loc="lower right")
    ax.set_title("e  WHEN is each RF's peak? (number = median ms)", loc="left", fontsize=10.5)
    clean(ax)

    fig.suptitle("03/12/2026: what the peak figure hides - biphasic shape, opposite-polarity lobes (where and when) and "
                 "timing per colour (84 cells; RFs with peak |z| > 5; opposite lobe z > 3)", x=0.05, y=0.985, ha="left",
                 fontsize=12.5)
    fig.savefig(OUT / "rf_nuances.png", dpi=100, bbox_inches="tight")
    g = P.groupby("channel")
    print(pd.DataFrame({"peak lag": g.lag_ms.median(), "biphasic>=0.5 %": g.bi.apply(lambda v: 100 * (v >= .5).mean()).round(0),
                        "dt same (median)": P[P.opp_present & P.opp_same].groupby("channel").apply(
                            lambda d: (d.opp_lag_ms - d.lag_ms).median()),
                        "dt elsewhere": P[P.opp_present & ~P.opp_same].groupby("channel").apply(
                            lambda d: (d.opp_lag_ms - d.lag_ms).median())}).reindex(CH).to_string())


if __name__ == "__main__":
    main()
