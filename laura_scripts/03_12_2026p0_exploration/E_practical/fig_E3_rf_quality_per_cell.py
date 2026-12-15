"""
Figure E3 (15 Dec 2026): how the quality of EVERY white 32px RF rises with minutes of noise shown, 03/12/2026
(files A, B, C = 3 x 20 min). Reads CACHE/rf_quality_vs_time.pkl (build_15_rf_quality_vs_time.py).

Cells: QI > 10 after 60 min (QI = pipeline QI formula on 32 um blocks, thresholds matched to the pipeline QI, see
fig_E2 QI_EQ).
Panel A: QI of every cell vs minutes (log scale), coloured by the minute the cell first passes QI 20 and stays above.
Panel B: the same as a heat map, one row per cell, QI as a fraction of the cell's own 60-min QI, rows sorted by the
         minute the cell passes QI 20; white dots = that minute.
Panel C: per cell, how much the quality grew from 20 to 60 min (peak / noise SD, which should grow as the square root
         of the number of spikes) vs the growth its extra spikes predict. On the line = the RF stayed the same and all
         spikes added signal; below = the extra data added less (RF changed, or the cell's response weakened).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

from config import CACHE, GREY, INK, clean, save
from fig_E2_rf_quality_vs_time import QI_EQ

CMAP_T = LinearSegmentedColormap.from_list("t", ["#0b2f5e", "#1b64be", "#2e9e6a", "#a8d08d"])   # early -> late
CMAP_H = LinearSegmentedColormap.from_list("h", ["#f7f7f7", "#9dc8f7", "#1b64be", "#0b2f5e"])


def first_stable(row, thr):
    """First minute from which the value stays above thr until 60 min (NaN if never)."""
    above = row.values > thr
    if not above[-1]:
        return np.nan
    below = np.flatnonzero(~above)
    return float(row.index[below[-1] + 1] if len(below) else row.index[0])


def main():
    df = pd.read_pickle(CACHE / "rf_quality_vs_time.pkl")
    qi = df.pivot(index="cell", columns="step", values="qi_block")
    snr = df.pivot(index="cell", columns="step", values="snr")
    nsp = df.pivot(index="cell", columns="step", values="n_spikes")
    cells = qi.index[qi[60] > QI_EQ[10]]
    q = qi.loc[cells]
    t20 = q.apply(lambda r: first_stable(r, QI_EQ[20]), axis=1)
    t = q.columns.values.astype(float)
    norm = Normalize(1, 60)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    a = ax[0]
    for c in t20.sort_values(ascending=False, na_position="first").index:
        col = GREY if np.isnan(t20[c]) else CMAP_T(norm(t20[c]))
        a.plot(t, q.loc[c], color=col, lw=0.7, alpha=0.8)
    a.plot(t, q.median(), color=INK, lw=2.2, label="median")
    a.axhline(QI_EQ[20], color=INK, lw=0.8, ls="--")
    a.text(60.5, QI_EQ[20], "QI 20", va="center", fontsize=8, color=INK)
    for x0 in (20, 40):
        a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
    for x0, lab in ((0, "file A"), (20, "file B"), (40, "file C")):
        a.text(x0 + 10, 0.99, lab, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    a.set(yscale="log", xlabel="minutes of 32px white noise shown", ylabel="QI", xlim=(0, 61), ylim=(2, None))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP_T)
    cb = fig.colorbar(sm, ax=a, fraction=0.04, pad=0.08)
    cb.set_label("minute the cell passes QI 20\n(grey: never)", fontsize=8)
    a.legend(frameon=False, loc="lower right", fontsize=8)
    a.set_title(f"A   every RF ({len(cells)} cells, QI > 10 at 60 min)")
    clean(a)

    a = ax[1]
    order = t20.fillna(99).sort_values(kind="stable").index
    rel = q.loc[order].div(q.loc[order, 60], axis=0).clip(0, 1.2)
    im = a.imshow(rel.values, aspect="auto", cmap=CMAP_H, vmin=0, vmax=1, extent=(0.5, 60.5, len(order), 0),
                  interpolation="nearest")
    ys = np.arange(len(order)) + 0.5
    a.scatter(t20.loc[order], ys, s=5, color="white", edgecolor=INK, lw=0.3)
    for x0 in (20, 40):
        a.axvline(x0 + 0.5, color=INK, lw=0.6, ls=":")
    a.set(xlabel="minutes of 32px white noise shown", ylabel="cells (sorted by the minute they pass QI 20)", yticks=[])
    cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.03)
    cb.set_label("QI / QI at 60 min", fontsize=8)
    a.set_title("B   QI relative to each cell's 60-min QI")

    a = ax[2]
    ok = cells[snr.loc[cells, 20] > 0]
    exp = np.sqrt(nsp.loc[ok, 60] / nsp.loc[ok, 20])
    got = snr.loc[ok, 60] / snr.loc[ok, 20]
    low_a = nsp.loc[ok, 20] < 100
    a.scatter(exp[~low_a], got[~low_a], s=12, color="#1b64be", alpha=0.75, lw=0)
    lim = (0.5, 5.5)
    a.plot(lim, lim, color=GREY, lw=1, ls="--")
    a.text(lim[1], lim[1], " RF unchanged", ha="right", va="top", fontsize=8, color=GREY)
    a.axhline(1, color="#e3e3e3", lw=1, zorder=0)
    frac = (got[~low_a] < 0.8 * exp[~low_a]).mean()
    a.text(0.03, 0.97, f"median: measured {got[~low_a].median():.2f}x, expected {exp[~low_a].median():.2f}x\n"
                       f"{frac:.0%} of cells gained < 80% of the expected growth\n"
                       f"not shown: {low_a.sum()} cells with < 100 spikes in file A",
           transform=a.transAxes, va="top", fontsize=8, color=INK)
    a.set(xlim=lim, ylim=(0.5, lim[1]), xlabel="expected growth from 20 to 60 min\n(square root of spikes at 60 / at 20 min)",
          ylabel="measured growth from 20 to 60 min\n(peak / noise SD at 60 / at 20 min)")
    a.set_title("C   growth after file A, per cell")
    clean(a)

    fig.tight_layout()
    save(fig, "E3_rf_quality_per_cell", "E_practical")
    print("cells", len(cells), "pass QI20 by 20 min:", int((t20 <= 20).sum()), "by 40:", int((t20 <= 40).sum()),
          "by 60:", int(t20.notna().sum()))
    print("t20 quantiles", t20.quantile([0.25, 0.5, 0.75]).to_dict())
    print("fraction of 60-min QI reached at 20 min: median", float((q[20] / q[60]).median().round(2)),
          "at 40:", float((q[40] / q[60]).median().round(2)))


if __name__ == "__main__":
    main()
