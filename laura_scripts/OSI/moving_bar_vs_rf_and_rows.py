"""Moving-bar preferred motion axis vs RF long axis and cone-row axis (2 Dec 2026).

Joins results/moving_bar_dsi_osi_<rec>_<idx>.csv (moving_bar_dsi_osi.py) with the per-cell table
of the cone-row analysis (rf_vs_cone_row_angle_all_recordings_cells.csv, RF_cone_row_angle_prediction/
rf_cone_row_angle.py): RF long axis and local radiating cone-row axis (towards the optic nerve head).

Angles: all converted to the moving-bar polar frame (0 deg = up, clockwise). The cone-row table uses
the same projected frame with 0 deg = right, so axis_polar = (axis_projected + 90) % 180.
Differences between axes are 0-90 deg (chance for random axes: 45 deg).

Cells shown: respond to the moving bar (see moving_bar_dsi_osi.py) and have an RF in the cone-row table.
Chance: the cone-row (or RF) axes are shuffled between cells (5000 shuffles); p = how often the
shuffled mean difference is as small (rows) / as large (RF) as the real one.

Usage: python moving_bar_vs_rf_and_rows.py --rec 22_07_2026 --idx 3 [--cells 132 211 7 72 87]
Writes results/moving_bar_dsi_osi_<rec>_<idx>_with_rf_rows.csv and
Box Figures/rf_analysis/OSI/moving_bar_vs_rf_and_cone_rows_<rec>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/OSI")
ROWS_CSV = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/Elongated receptive fields/"
                "RF_cone_row_angle_prediction/rf_vs_cone_row_angle_all_recordings_cells.csv")
SEL, NONSEL = "#1f4e79", "#b0b0b0"
C_MOTION, C_RF, C_ROW = "black", "#1f4e79", "#d98c00"
N_SHUFFLE = 5000


def axis_diff(a, b):
    return np.abs(((np.asarray(a) - np.asarray(b)) + 90) % 180 - 90)


def shuffle_test(a, b, rng, smaller=True):
    real = axis_diff(a, b).mean()
    null = np.array([axis_diff(a, rng.permutation(b)).mean() for _ in range(N_SHUFFLE)])
    hits = np.sum(null <= real) if smaller else np.sum(null >= real)
    return real, null.mean(), (1 + hits) / (1 + N_SHUFFLE)


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--idx", type=int, required=True)
    ap.add_argument("--cells", type=int, nargs="*", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    bar = pd.read_csv(RES / f"moving_bar_dsi_osi_{args.rec}_{args.idx}.csv")
    rows = pd.read_csv(ROWS_CSV)
    rows = rows[rows.recording.astype(str) == args.rec]
    m = bar.merge(rows, left_on="cell", right_on="cell_index", how="left")
    m["rf_axis_polar"] = (m.rf_axis_projected_deg + 90) % 180
    m["row_axis_polar"] = (m.cone_row_axis_projected_deg + 90) % 180
    m["motion_vs_row_deg"] = axis_diff(m.preferred_motion_axis_deg, m.row_axis_polar)
    m["motion_vs_rf_deg"] = axis_diff(m.preferred_motion_axis_deg, m.rf_axis_polar)
    m.to_csv(RES / f"moving_bar_dsi_osi_{args.rec}_{args.idx}_with_rf_rows.csv", index=False)

    r = m[m.responds & m.rf_axis_polar.notna()].copy()
    os_ = r[r.OS]
    t_row_all = shuffle_test(r.preferred_motion_axis_deg.values, r.row_axis_polar.values, rng, smaller=True)
    t_row_os = shuffle_test(os_.preferred_motion_axis_deg.values, os_.row_axis_polar.values, rng, smaller=True)
    t_rf_all = shuffle_test(r.preferred_motion_axis_deg.values, r.rf_axis_polar.values, rng, smaller=False)
    t_rf_os = shuffle_test(os_.preferred_motion_axis_deg.values, os_.rf_axis_polar.values, rng, smaller=False)
    print(f"{len(r)} responding cells with an RF ({len(os_)} orientation selective)")
    for lab, t in [("motion vs rows, all", t_row_all), ("motion vs rows, OS", t_row_os),
                   ("motion vs RF, all", t_rf_all), ("motion vs RF, OS", t_rf_os)]:
        print(f"  {lab}: mean {t[0]:.1f} deg, chance {t[1]:.1f} deg, {pfmt(t[2])}")

    if args.cells is None:
        cand = r[r.OS | r.DS].sort_values("OSI", ascending=False)
        args.cells = list(cand.cell[:5])
    ex = m.set_index("cell").loc[args.cells]

    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, max(len(ex), 4), height_ratios=[1, 1.05], hspace=0.55, wspace=0.45)
    bins = np.arange(0, 91, 10)
    top = gs[0, :].subgridspec(1, 2, wspace=0.25)
    for k, (col, test_all, test_os, title, note) in enumerate([
        ("motion_vs_row_deg", t_row_all, t_row_os, "Difference between preferred motion and cone rows",
         "0° = moves along the rows"),
        ("motion_vs_rf_deg", t_rf_all, t_rf_os, "Difference between preferred motion and RF long axis",
         "90° = moves across the RF"),
    ]):
        ax = fig.add_subplot(top[0, k])
        ax.hist([r.loc[r.OS, col], r.loc[~r.OS, col]], bins=bins, stacked=True, color=[SEL, NONSEL],
                label=[f"orientation selective ({len(os_)})", f"other responding cells ({len(r) - len(os_)})"])
        ax.axvline(test_all[0], color="k", lw=1.5)
        ax.axvline(45, color="k", lw=1, ls=":")
        ax.set_xlim(0, 90)
        ax.set_xticks([0, 30, 60, 90])
        ax.set_xlabel(f"difference (°)   [{note}]")
        ax.set_ylabel("cells")
        ax.set_title(f"{title}\nall: mean {test_all[0]:.0f}° vs chance {test_all[1]:.0f}° ({pfmt(test_all[2])});  "
                     f"selective: {test_os[0]:.0f}° vs {test_os[1]:.0f}° ({pfmt(test_os[2])})", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(46, ax.get_ylim()[1] * 0.99, "random", fontsize=7, va="top", ha="left")
        if k == 1:
            ax.legend(frameon=False, fontsize=8, loc="upper left")

    names = ["up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left"]
    th = np.deg2rad(np.arange(0, 360, 45))
    for j, (c, row) in enumerate(ex.iterrows()):
        ax = fig.add_subplot(gs[1, j], projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        rate = np.array([row[f"rate_{n}"] for n in names])
        rate = rate / rate.max()
        ax.plot(np.append(th, th[0]), np.append(rate, rate[0]), color="k", lw=1.2)
        ax.fill(np.append(th, th[0]), np.append(rate, rate[0]), color=NONSEL, alpha=0.3)
        for ang, colr, ls, lab in [(row.preferred_motion_axis_deg, C_MOTION, "-", "preferred motion"),
                                   (row.rf_axis_polar, C_RF, "--", "RF long axis"),
                                   (row.row_axis_polar, C_ROW, "-", "cone rows")]:
            if np.isfinite(ang):
                a = np.deg2rad(ang)
                ax.plot([a, a + np.pi], [1.1, 1.1], color=colr, ls=ls, lw=2.2, label=lab)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([])
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]), ["up", "right", "down", "left"], fontsize=7)
        kind = "direction + orientation" if row.DS and row.OS else ("direction" if row.DS else
                                                                     ("orientation" if row.OS else "not"))
        ax.set_title(f"cell {c} ({kind} selective)\nDSI {row.DSI:.2f}, OSI {row.OSI:.2f}\n"
                     f"motion vs rows {row.motion_vs_row_deg:.0f}°, vs RF {row.motion_vs_rf_deg:.0f}°",
                     fontsize=8, pad=12)
        if j == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=9, frameon=False)
    fig.suptitle(f"{args.rec}: moving bar preferred motion vs RF and cone rows "
                 f"({len(r)} responding cells with a good RF on the cone mosaic)", fontsize=11)
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"moving_bar_vs_rf_and_cone_rows_{args.rec}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
