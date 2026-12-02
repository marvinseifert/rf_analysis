"""Big moving bar, all aligned recordings together: responding cells, DSI / OSI, and preferred motion
axis vs cone-row axis and RF long axis (2 Dec 2026).

Reads results/moving_bar_dsi_osi_<rec>_<idx>_with_rf_rows.csv, made by
  python moving_bar_dsi_osi.py --rec <rec> --idx <idx> [--phase ...]
  python moving_bar_vs_rf_and_rows.py --rec <rec> --idx <idx>
(see those scripts for the measures; cone-row axis = predicted radial axis ONH -> RF centre).

Per recording: mean difference (0-90 deg) vs chance from shuffling the axes between that recording's
cells. Pooled: the sum over recordings, with the shuffles done WITHIN each recording (each recording
keeps its own row geometry and tuning distribution), 5000 shuffles.

Usage: python moving_bar_rows_pooled.py
Writes results/moving_bar_rows_pooled_summary.csv and Box Figures/rf_analysis/OSI/moving_bar_rows_pooled.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/OSI")
RECORDINGS = [("14_05_2026", 3), ("15_05_2026", 4), ("22_07_2026", 3), ("14_08_2026", 3), ("15_10_2026", 3)]
N_SHUFFLE = 5000
SEL, NONSEL = "#1f4e79", "#b0b0b0"


def axis_diff(a, b):
    return np.abs(((np.asarray(a) - np.asarray(b)) + 90) % 180 - 90)


def pooled_test(groups, rng, smaller=True):
    """groups: list of (motion axes, other axes) per recording. Mean over all cells; shuffles within recording."""
    groups = [(a, b) for a, b in groups if len(a) >= 3]
    n = sum(len(a) for a, _ in groups)
    real = sum(axis_diff(a, b).sum() for a, b in groups) / n
    null = np.array([sum(axis_diff(a, rng.permutation(b)).sum() for a, b in groups) / n
                     for _ in range(N_SHUFFLE)])
    hits = np.sum(null <= real) if smaller else np.sum(null >= real)
    return real, null.mean(), (1 + hits) / (1 + N_SHUFFLE), n


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    rng = np.random.default_rng(0)
    data = {rec: pd.read_csv(RES / f"moving_bar_dsi_osi_{rec}_{idx}_with_rf_rows.csv") for rec, idx in RECORDINGS}

    summ = []
    for sel_name, sel in [("all responding", lambda d: d), ("orientation selective", lambda d: d[d.OS])]:
        for rec, _ in RECORDINGS:
            d = data[rec]
            r = sel(d[d.responds & d.rf_axis_polar.notna()])
            row_t = pooled_test([(r.preferred_motion_axis_deg.values, r.row_axis_polar.values)], rng, True) \
                if len(r) >= 3 else (np.nan,) * 4
            rf_t = pooled_test([(r.preferred_motion_axis_deg.values, r.rf_axis_polar.values)], rng, False) \
                if len(r) >= 3 else (np.nan,) * 4
            summ.append(dict(cells=sel_name, recording=rec, n=len(r), cells_total=len(d),
                             responding=int(d.responds.sum()), OS=int(d.OS.sum()), DS=int(d.DS.sum()),
                             motion_vs_row=row_t[0], row_chance=row_t[1], row_p=row_t[2],
                             motion_vs_rf=rf_t[0], rf_chance=rf_t[1], rf_p=rf_t[2]))
        groups = [sel(d[d.responds & d.rf_axis_polar.notna()]) for d in data.values()]
        row_t = pooled_test([(g.preferred_motion_axis_deg.values, g.row_axis_polar.values) for g in groups], rng, True)
        rf_t = pooled_test([(g.preferred_motion_axis_deg.values, g.rf_axis_polar.values) for g in groups], rng, False)
        summ.append(dict(cells=sel_name, recording="pooled", n=row_t[3],
                         cells_total=sum(len(d) for d in data.values()),
                         responding=sum(int(d.responds.sum()) for d in data.values()),
                         OS=sum(int(d.OS.sum()) for d in data.values()), DS=sum(int(d.DS.sum()) for d in data.values()),
                         motion_vs_row=row_t[0], row_chance=row_t[1], row_p=row_t[2],
                         motion_vs_rf=rf_t[0], rf_chance=rf_t[1], rf_p=rf_t[2]))
    S = pd.DataFrame(summ)
    RES.mkdir(exist_ok=True)
    S.to_csv(RES / "moving_bar_rows_pooled_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(S.round(3).to_string(index=False))

    # ---------------- figure ----------------
    A = S[S.cells == "all responding"].reset_index(drop=True)
    O = S[S.cells == "orientation selective"].reset_index(drop=True)
    labels = [r.replace("_2026", "").replace("_", "/") for r in A.recording]
    y = np.arange(len(A))[::-1]
    fig, ax = plt.subplots(1, 4, figsize=(19, 0.75 * len(A) + 2.6), sharey=True,
                           gridspec_kw=dict(width_ratios=[1, 1, 1.25, 1.25]))
    pct = 100 * A.responding / A.cells_total
    ax[0].barh(y, pct, color=NONSEL)
    ax[0].barh(y, 100 * A.OS / A.cells_total, color=SEL, height=0.4)
    ax[0].barh(y, 100 * A.DS / A.cells_total, color="k", height=0.18)
    for yi, r, p in zip(y, A.itertuples(), pct):
        ax[0].text(p + 1, yi, f"{r.responding}/{r.cells_total}\nOS {r.OS}, DS {r.DS}", va="center", fontsize=7)
    ax[0].set_yticks(y, labels)
    ax[0].set_xlim(0, 55)
    ax[0].set_xlabel("% of cells")
    ax[0].set_title("Respond to the bar (grey)\norientation (blue) / direction (black) selective", fontsize=9)

    for yi, rec in zip(y, A.recording):
        if rec == "pooled":
            d = pd.concat([v for v in data.values()])
        else:
            d = data[rec]
        d = d[d.responds]
        ax[1].scatter(d.OSI, yi + rng.uniform(-0.25, 0.25, len(d)), s=8, lw=0, c=np.where(d.OS, SEL, NONSEL))
        ax[1].plot([d.OSI.median()] * 2, [yi - 0.35, yi + 0.35], color="k", lw=2)
        da = d[d.rf_axis_polar.notna()]
        for j, col in [(2, "motion_vs_row_deg"), (3, "motion_vs_rf_deg")]:
            ax[j].scatter(da[col], yi + rng.uniform(-0.25, 0.25, len(da)), s=8, lw=0, c=np.where(da.OS, SEL, NONSEL))
            ax[j].plot([da[col].mean()] * 2, [yi - 0.35, yi + 0.35], color="k", lw=2)
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("OSI (blue: orientation selective, p < 0.01)")
    ax[1].set_title("OSI of responding cells (black = median)", fontsize=9)
    for j, (mcol, ccol, pcol, title, note) in [
        (2, ("motion_vs_row", "row_chance", "row_p", "Difference between preferred motion and cone rows",
             "0 = moves along the rows")),
        (3, ("motion_vs_rf", "rf_chance", "rf_p", "Difference between preferred motion and RF long axis",
             "90 = moves across the RF"))]:
        for yi, ra, ro in zip(y, A.itertuples(), O.itertuples()):
            txt = (f"all: {getattr(ra, mcol):.0f}° vs {getattr(ra, ccol):.0f}°, {pfmt(getattr(ra, pcol))} (n={ra.n})")
            if np.isfinite(getattr(ro, mcol)):
                txt += f"\nOS: {getattr(ro, mcol):.0f}° vs {getattr(ro, ccol):.0f}°, {pfmt(getattr(ro, pcol))} (n={ro.n})"
            ax[j].text(92, yi, txt, va="center", fontsize=7)
        ax[j].axvline(45, color="k", ls=":", lw=1)
        ax[j].set_xlim(0, 90)
        ax[j].set_xticks([0, 45, 90])
        ax[j].set_xlabel(f"difference (°)   [{note}]")
        ax[j].set_title(title + "\n(black = mean; text = mean vs chance from shuffles)", fontsize=9)
    ax[0].axhline(0.5, color="k", lw=0.6)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Big moving bar in the aligned recordings: responding cells with an RF on the cone mosaic "
                 "(pooled test shuffles within each recording)", fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "moving_bar_rows_pooled.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
