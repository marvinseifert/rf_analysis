"""
Figure E6 (15 Dec 2026): quality of EVERY white 32px RF over time, 03/12/2026 (3 different 20-min files) and
22/07/2026 Phase_01 (one 20-min file played 3x). Same panels as fig_E3, one row per recording.
Reads CACHE/rf_quality_vs_time.pkl (build_15) and rf_quality_vs_time_22_07_2026.pkl (build_17).

QI = pipeline QI formula on 32 um blocks; thresholds QI 10 / QI 20 matched by count to each recording's own pipeline
QI at 60 min (fig_E5 pipeline_qi). Cells = QI > 10 at 60 min.
Left: QI of every cell vs minutes (log), coloured by the minute it first passes QI 20 and stays above.
Right: QI as a fraction of the cell's own 60-min QI, rows sorted by that minute (white dots).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from config import GREY, INK, save
from fig_E3_rf_quality_per_cell import CMAP_H, CMAP_T, first_stable
from fig_E5_quality_vs_time_two_recordings import load, pipeline_qi

RECS = {"03_12_2026": "03/12/2026 - 3 different 20-min files (20-92 min into the recording)",
        "22_07_2026": "22/07/2026 - one 20-min file played 3x (294-354 min)"}


def matched(q60, pq, thr_pipe):
    k = int((pq.reindex(q60.index) > thr_pipe).sum())
    return np.sort(q60.dropna().values)[::-1][k - 1]


def main():
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    norm = Normalize(1, 60)
    for row, (tag, title) in enumerate(RECS.items()):
        s, n, q, thr20, _, _ = load(tag)
        thr10 = matched(q[60], pipeline_qi(tag), 10)
        cells = q.index[q[60] > thr10]
        qq = q.loc[cells]
        t20 = qq.apply(lambda r: first_stable(r, thr20), axis=1)
        t = qq.columns.values.astype(float)

        a = ax[row, 0]
        for c in t20.sort_values(ascending=False, na_position="first").index:
            col = GREY if np.isnan(t20[c]) else CMAP_T(norm(t20[c]))
            a.plot(t, qq.loc[c], color=col, lw=0.7, alpha=0.8)
        a.plot(t, qq.median(), color=INK, lw=2.2, label="median")
        a.axhline(thr20, color=INK, lw=0.8, ls="--")
        a.text(60.5, thr20, "QI 20", va="center", fontsize=8)
        for x0 in (20, 40):
            a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
        labs = ("file A", "file B", "file C") if tag == "03_12_2026" else ("repeat 1", "repeat 2", "repeat 3")
        for x0, lab in zip((0, 20, 40), labs):
            a.text(x0 + 10, 0.99, lab, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        a.set(yscale="log", xlabel="minutes of 32px white noise shown", ylabel="QI", xlim=(0, 61), ylim=(2, None))
        a.legend(frameon=False, loc="lower right", fontsize=8)
        a.set_title(f"{'AB'[row]}   {title}\n{len(cells)} cells with QI > 10 at 60 min; pass QI 20 by 20 / 40 / 60 min: "
                    f"{int((t20 <= 20).sum())} / {int((t20 <= 40).sum())} / {int(t20.notna().sum())}", fontsize=9)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP_T), ax=a, fraction=0.04, pad=0.08)
        cb.set_label("minute the cell passes QI 20 (grey: never)", fontsize=8)

        a = ax[row, 1]
        order = t20.fillna(99).sort_values(kind="stable").index
        rel = qq.loc[order].div(qq.loc[order, 60], axis=0).clip(0, 1.2)
        im = a.imshow(rel.values, aspect="auto", cmap=CMAP_H, vmin=0, vmax=1, extent=(0.5, 60.5, len(order), 0),
                      interpolation="nearest")
        a.scatter(t20.loc[order], np.arange(len(order)) + 0.5, s=5, color="white", edgecolor=INK, lw=0.3)
        for x0 in (20, 40):
            a.axvline(x0 + 0.5, color=INK, lw=0.6, ls=":")
        a.set(xlabel="minutes of 32px white noise shown", ylabel="cells (sorted by the minute they pass QI 20)", yticks=[])
        cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.03)
        cb.set_label("QI / QI at 60 min", fontsize=8)
        a.set_title(f"QI relative to each cell's 60-min QI (median at 20 / 40 min: "
                    f"{(qq[20] / qq[60]).median():.0%} / {(qq[40] / qq[60]).median():.0%})", fontsize=9)
        print(tag, "cells", len(cells), "thr10", round(float(thr10), 1), "thr20", round(float(thr20), 1),
              "t20 quartiles", t20.quantile([0.25, 0.5, 0.75]).round(0).tolist(),
              "lost >20% from own peak:", int((qq[60] < 0.8 * qq.max(1)).sum()))
    fig.tight_layout()
    save(fig, "E6_quality_per_cell_03_12_vs_22_07", "E_practical")


if __name__ == "__main__":
    main()
