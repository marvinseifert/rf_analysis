"""Moving bar and moving edges split by the cone mosaic under the RF: crystalline vs disrupted vs
larval patch (2 Dec 2026).

Question: the RF long axis lies across the cone rows over CRYSTALLINE mosaic but not over disrupted
mosaic (rf_row_bias_by_mosaic_regularity.py). If the mosaic also shapes moving-stimulus tuning, the
link between preferred motion and the rows should be there over crystalline mosaic and absent over
disrupted mosaic. If it is the same in both, it more likely comes from position (the predicted row
axis depends only on where the cell is relative to the optic nerve head).

Regions: EXACTLY as rf_row_bias_by_mosaic_regularity.py Part A, computed on all cells of the
cone-row table (not only responding ones):
  cells: quality >= 10, RF inside the displayed stimulus, not near its edge
  larval patch: RF centre < 200 um from the ONH
  otherwise, if cone_regularity_index exists and cone_crop_valid_fraction > 0.8: split at the
  recording's median cone_regularity_index -> crystalline (above) / disrupted (below)
Cone-row axis = predicted radial axis ONH -> RF centre (rf_cone_row_angle.py).

Inputs (run first): moving_bar_dsi_osi.py + moving_bar_vs_rf_and_rows.py per recording (bar),
edge_tuning_population.py (edges). Bar and edges are analysed SEPARATELY.
Tests: mean difference (0-90 deg) vs chance from shuffling axes between cells WITHIN each recording
(bar) or each recording x edge condition (edges; the same cell can appear in several edge
conditions, so edge groups are not fully independent). Responding / selective proportions:
Fisher's exact test crystalline vs disrupted; OSI: Mann-Whitney.

Usage: python moving_stim_by_mosaic_region.py
Writes results/moving_stim_by_mosaic_region_summary.csv and
Box Figures/rf_analysis/OSI/moving_stim_by_mosaic_region.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/OSI")
ROWS_CSV = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/Elongated receptive fields/"
                "RF_cone_row_angle_prediction/rf_vs_cone_row_angle_all_recordings_cells.csv")
PHASE = {"22_07_2026": "Phase_01"}
BAR = [("14_05_2026", 3), ("15_05_2026", 4), ("22_07_2026", 3), ("14_08_2026", 3), ("15_10_2026", 3)]
LARVAL_UM = 200.0
N_SHUFFLE = 5000
REGIONS = ["crystalline", "disrupted", "larval patch"]
COL = {"crystalline": "#1e6fd9", "disrupted": "0.55", "larval patch": "#d98c3a"}


def axis_diff(a, b):
    return np.abs(((np.asarray(a) - np.asarray(b)) + 90) % 180 - 90)


def grouped_test(df, col_b, groupcol, rng, smaller=True):
    groups = [(g.preferred_motion_axis_deg.values, g[col_b].values) for _, g in df.groupby(groupcol) if len(g) >= 3]
    n = sum(len(a) for a, _ in groups)
    if n < 5:
        return np.nan, np.nan, np.nan, n
    real = sum(axis_diff(a, b).sum() for a, b in groups) / n
    null = np.array([sum(axis_diff(a, rng.permutation(b)).sum() for a, b in groups) / n for _ in range(N_SHUFFLE)])
    hits = np.sum(null <= real) if smaller else np.sum(null >= real)
    return real, null.mean(), (1 + hits) / (1 + N_SHUFFLE), n


def regions():
    df = pd.read_csv(ROWS_CSV)
    df["recording"] = df.recording.astype(str)
    ok = df[(df.quality >= 10) & df.inside_displayed_stimulus.astype(bool) & ~df.near_edge.astype(bool)].copy()
    feat = []
    for rec in ok.recording.unique():
        f = Path(f"/mnt/mea_nas/Laura/zebrafish_{rec}/{PHASE.get(rec, 'Phase_00')}/fff_analysis/fff_features_v2.csv")
        if f.exists():
            x = pd.read_csv(f)
            if "cone_regularity_index" in x:
                x = x[["cell_index", "cone_regularity_index", "cone_crop_valid_fraction"]]
                x["recording"] = rec
                feat.append(x)
    d = ok.merge(pd.concat(feat), on=["recording", "cell_index"], how="left")
    d["region"] = None
    d.loc[d.distance_to_onh_um < LARVAL_UM, "region"] = "larval patch"
    out = (d.distance_to_onh_um >= LARVAL_UM) & d.cone_regularity_index.notna() & (d.cone_crop_valid_fraction > 0.8)
    med = d[out].groupby("recording").cone_regularity_index.median()
    d.loc[out, "region"] = np.where(d.loc[out, "cone_regularity_index"] > d.loc[out, "recording"].map(med),
                                    "crystalline", "disrupted")
    print("cells per region and recording (all cells on the mosaic):")
    print(d.groupby(["recording", "region"]).size().unstack(fill_value=0))
    return d[["recording", "cell_index", "region", "cone_regularity_index"]]


def summarise(name, data, groupcol, rng):
    rows = []
    for reg in REGIONS:
        d = data[data.region == reg]
        r = d[d.responds]
        o = r[r.OS]
        t_row = grouped_test(r, "row_axis_polar", groupcol, rng, True)
        t_row_os = grouped_test(o, "row_axis_polar", groupcol, rng, True)
        t_rf = grouped_test(r, "rf_axis_polar", groupcol, rng, False)
        rows.append(dict(stimulus=name, region=reg, cells=len(d), responding=len(r),
                         pct_responding=100 * len(r) / max(len(d), 1), OS=len(o), DS=int(r.DS.sum()),
                         pct_OS_of_responding=100 * len(o) / max(len(r), 1),
                         OSI_median=r.OSI.median(), DSI_median=r.DSI.median(),
                         motion_vs_row=t_row[0], row_chance=t_row[1], row_p=t_row[2],
                         OS_motion_vs_row=t_row_os[0], OS_row_chance=t_row_os[1], OS_row_p=t_row_os[2],
                         motion_vs_rf=t_rf[0], rf_chance=t_rf[1], rf_p=t_rf[2]))
    S = pd.DataFrame(rows)
    c, dd = data[data.region == "crystalline"], data[data.region == "disrupted"]
    cr, dr = c[c.responds], dd[dd.responds]
    p_resp = fisher_exact([[len(cr), len(c) - len(cr)], [len(dr), len(dd) - len(dr)]])[1]
    p_os = fisher_exact([[cr.OS.sum(), len(cr) - cr.OS.sum()], [dr.OS.sum(), len(dr) - dr.OS.sum()]])[1] \
        if len(cr) and len(dr) else np.nan
    p_osi = mannwhitneyu(cr.OSI.dropna(), dr.OSI.dropna())[1] if len(cr) > 2 and len(dr) > 2 else np.nan
    print(f"\n{name}: crystalline vs disrupted: responding p = {p_resp:.3f}, OS fraction p = {p_os:.3f}, "
          f"OSI p = {p_osi:.3f}")
    return S, dict(p_resp=p_resp, p_os=p_os, p_osi=p_osi)


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    rng = np.random.default_rng(0)
    reg = regions()

    bar = pd.concat([pd.read_csv(RES / f"moving_bar_dsi_osi_{rec}_{idx}_with_rf_rows.csv").assign(recording=rec)
                     for rec, idx in BAR], ignore_index=True)
    bar["recording"] = bar.recording.astype(str)
    bar = bar.merge(reg, left_on=["recording", "cell"], right_on=["recording", "cell_index"], how="inner",
                    suffixes=("", "_r"))
    bar["group"] = bar.recording

    edge = pd.read_csv(RES / "edge_tuning_population_cells.csv")
    edge["recording"] = edge.recording.astype(str)
    edge = edge.merge(reg, left_on=["recording", "cell"], right_on=["recording", "cell_index"], how="inner",
                      suffixes=("", "_r"))
    edge["group"] = edge.recording + " " + edge.condition

    Sb, tb = summarise("big moving bar", bar, "group", rng)
    Se, te = summarise("moving edges (7 conditions)", edge, "group", rng)
    S = pd.concat([Sb, Se], ignore_index=True)
    RES.mkdir(exist_ok=True)
    S.to_csv(RES / "moving_stim_by_mosaic_region_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(S.round(3).to_string(index=False))

    # ---------------- figure ----------------
    fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
    for i, (name, data, Sx, tx) in enumerate([("Big moving bar (5 recordings)", bar, Sb, tb),
                                              ("Moving edges (7 conditions, 3 recordings)", edge, Se, te)]):
        x = np.arange(len(REGIONS))
        a = ax[i, 0]
        a.bar(x - 0.2, Sx.pct_responding, 0.4, color=[COL[r] for r in REGIONS], label="responding (% of cells)")
        a.bar(x + 0.2, Sx.pct_OS_of_responding, 0.4, color=[COL[r] for r in REGIONS], alpha=0.45,
              hatch="//", label="orientation selective (% of responding)")
        for xi, r in zip(x, Sx.itertuples()):
            a.text(xi - 0.2, r.pct_responding + 1, f"{r.responding}/{r.cells}", ha="center", fontsize=7)
            a.text(xi + 0.2, r.pct_OS_of_responding + 1, f"{r.OS}", ha="center", fontsize=7)
        a.set_xticks(x, REGIONS)
        a.set_ylabel("%")
        a.legend(frameon=False, fontsize=7, loc="upper right")
        a.set_title(f"{name}\ncrystalline vs disrupted: responding {pfmt(tx['p_resp'])}, "
                    f"selective {pfmt(tx['p_os'])}", fontsize=9)
        a = ax[i, 1]
        for xi, rg in zip(x, REGIONS):
            d = data[(data.region == rg) & data.responds]
            a.scatter(xi + rng.uniform(-0.2, 0.2, len(d)), d.OSI, s=8, color=COL[rg], lw=0)
            if len(d):
                a.plot([xi - 0.3, xi + 0.3], [d.OSI.median()] * 2, color="k", lw=2)
        a.set_xticks(x, REGIONS)
        a.set_ylim(0, 1)
        a.set_ylabel("OSI (responding cells)")
        a.set_title(f"OSI (black = median); crystalline vs disrupted {pfmt(tx['p_osi'])}", fontsize=9)
        for j, (col, mcol, ccol, pcol, title, note) in [
            (2, ("motion_vs_row_deg", "motion_vs_row", "row_chance", "row_p",
                 "Difference between preferred motion and cone rows", "0 = moves along the rows")),
            (3, ("motion_vs_rf_deg", "motion_vs_rf", "rf_chance", "rf_p",
                 "Difference between preferred motion and RF long axis", "90 = moves across the RF"))]:
            a = ax[i, j]
            for xi, rg, r in zip(x, REGIONS, Sx.itertuples()):
                d = data[(data.region == rg) & data.responds]
                a.scatter(xi + rng.uniform(-0.2, 0.2, len(d)), d[col], s=8, color=COL[rg], lw=0)
                if len(d):
                    a.plot([xi - 0.3, xi + 0.3], [d[col].mean()] * 2, color="k", lw=2)
                if np.isfinite(getattr(r, mcol)):
                    a.plot([xi - 0.3, xi + 0.3], [getattr(r, ccol)] * 2, color="k", lw=1, ls=":")
                    a.text(xi, 93, f"{getattr(r, mcol):.0f}° vs {getattr(r, ccol):.0f}°\n{pfmt(getattr(r, pcol))}",
                           ha="center", fontsize=7)
                elif len(d):
                    a.text(xi, 93, f"too few cells\n(n={len(d)})", ha="center", fontsize=7)
            a.set_xticks(x, REGIONS)
            a.set_ylim(0, 102)
            a.set_yticks([0, 45, 90])
            a.set_ylabel(f"difference (°)  [{note}]")
            a.set_title(title + "\n(black = mean, dotted = chance from shuffles)", fontsize=9, pad=22)
        for a in ax[i]:
            a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Moving-stimulus tuning by cone mosaic under the RF (regions as in rf_row_bias_by_mosaic_regularity; "
                 "responding cells; cone rows = predicted ONH-radial axis)", fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "moving_stim_by_mosaic_region.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
