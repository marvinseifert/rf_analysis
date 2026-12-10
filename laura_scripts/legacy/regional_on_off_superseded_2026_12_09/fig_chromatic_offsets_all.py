"""
Chromatic RF offsets, all three colour-noise recordings on one figure (10 Dec 2026, Laura).
Reads chromatic_offsets_<rec>/chromatic_offsets.csv (chromatic_offsets.py --recording <rec>): per cell x colour channel
the RF centre (centroid of |cm_most_important| > 50 % of max, projected frame) and its offset from the cell's GREEN
(500 nm) RF. Colour channels only. RF = pipeline QI > 10.
One row per recording:
  a  average shift of each colour RF from the reference RF (+): arrow = mean over cells, bars = 95 % CI, dashed circle
     = 16 um resolution (individual cells are in b and c)
  b  spread (largest distance between two colour RFs) vs the weakest RF's QI: big offsets in weak RFs = noise
  c  direction of each colour from the reference (offsets >= 32 um; radius = distance); c2 = the same for RFs with
     QI > 20 (colour RF and reference RF)
Right column: 420 nm minus 500 nm mean shift per recording (all cells and cells with both QI > 20), 95 % CI.
Output: Box Figures/rf_analysis/regional_on_off/chromatic_offsets_all_recordings.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BOX = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
_ap = argparse.ArgumentParser()
_ap.add_argument("--ref", default="500", choices=["500", "white"])
ARGS = _ap.parse_args()
REF = ARGS.ref
SUF = "_whiteref" if REF == "white" else ""
RN = "white" if REF == "white" else "green"
# white reference only where the white RF comes from the SAME recording / sort (22/10: white only in Phase_00)
RECS = ["03_12_2026", "15_10_2026"] if REF == "white" else ["03_12_2026", "22_10_2026", "15_10_2026"]
NOTE = {"03_12_2026": "610 / 500 / 420 / 365 nm, sets A-D pooled",
        "22_10_2026": "420 / 500 / 610 nm (610: 6 cells)",
        "15_10_2026": "500 / 420 nm; 420 odd sign this day"}
if REF == "white":
    NOTE = {"03_12_2026": "white block 20-90 min, colours later",
            "15_10_2026": "white interleaved in the colour sequence"}
COL = {"610": "red", "500": "green", "420": "blue", "365": "purple"}
NAME = {"610": "red", "500": "green", "420": "blue", "365": "UV"}
SPREAD_MIN = 32.0


def main():
    D = {r: pd.read_csv(BOX / f"chromatic_offsets_{r}{SUF}" / "chromatic_offsets.csv", dtype={"channel": str}) for r in RECS}
    fig = plt.figure(figsize=(26, 5.3 * len(RECS) + 1.2))
    gs = fig.add_gridspec(len(RECS), 5, width_ratios=[1, 1.15, 1, 1, 1], wspace=0.32, hspace=0.42, left=0.05, right=0.98,
                          top=1 - 1.3 / (5.3 * len(RECS) + 0.8), bottom=0.04)
    shifts = []
    for i, r in enumerate(RECS):
        T = D[r]
        oth = [l for l in ["610", "500", "420", "365"] if l in set(T.channel) and l != REF]
        Tc = T[T.channel != "white"]
        C = Tc.groupby("cell").agg(spread=("spread_um", "first"), qmin=("qi", "min"))
        far = Tc[Tc.channel != REF].sort_values("gdist_um").groupby("cell").last().channel
        # a
        a = fig.add_subplot(gs[i, 0])
        for k, l in enumerate(oth):
            q = T[T.channel == l]
            ciy = 1.96 * q.gy_um.std(ddof=1) / np.sqrt(len(q)) if len(q) > 2 else 0
            cix = 1.96 * q.gx_um.std(ddof=1) / np.sqrt(len(q)) if len(q) > 2 else 0
            mx, my = q.gx_um.mean(), q.gy_um.mean()
            p = (min(stats.ttest_1samp(q.gx_um, 0)[1], stats.ttest_1samp(q.gy_um, 0)[1]) * 2) if len(q) > 2 else np.nan
            # mean shift of this colour = arrow from the reference (+) to the mean position
            a.annotate("", xy=(mx, my), xytext=(0, 0),
                       arrowprops=dict(arrowstyle="-|>", color=COL[l], lw=2.4, mutation_scale=16), zorder=5)
            a.errorbar(mx, my, xerr=cix, yerr=ciy, fmt="none", ecolor=COL[l], elinewidth=1, alpha=0.6, capsize=2)
            a.annotate(f"{NAME[l]}: average shift {np.hypot(mx, my):.0f} µm ({mx:+.0f}, {my:+.0f}), n = {len(q)}, "
                       f"p = {min(p, 1):.2g}",
                       (0.02, 0.03 + 0.065 * k), xycoords="axes fraction", fontsize=8, color=COL[l], va="bottom")
        a.plot(0, 0, "+", color="black", ms=16, mew=2.2, zorder=6)
        a.add_patch(plt.Circle((0, 0), 16, fill=False, ls="--", color="#999999", lw=0.9))
        a.text(11.5, 13.5, "16 µm\n(resolution)", fontsize=7, color="#888888")
        a.axhline(0, color="#bbbbbb", lw=0.6); a.axvline(0, color="#bbbbbb", lw=0.6)
        a.set_xlim(-40, 40); a.set_ylim(40, -40); a.set_aspect("equal")
        a.set_xlabel(f"x offset from {RN} (µm)", fontsize=8); a.set_ylabel("y offset (µm, +y down)", fontsize=8)
        a.tick_params(labelsize=7)
        a.set_title(f"{r}  ({NOTE[r]})\na  average shift of each colour RF from the {RN} RF (+)\n"
                    "   (arrow = mean over cells, bars = 95 % CI)", loc="left", fontsize=9.5,
                    fontweight="bold" if True else None)
        # b
        a = fig.add_subplot(gs[i, 1])
        a.scatter(C.qmin, C.spread, s=14, c=[COL[far.get(c, "500")] for c in C.index], alpha=0.7, lw=0)
        for k in (16, 32, 48, 64):
            a.axhline(k, color="#eeeeee", lw=0.6, zorder=0)
        a.axhline(SPREAD_MIN, color="#999999", ls="--", lw=0.8)
        rho, p = stats.spearmanr(C.qmin, C.spread)
        a.set_xscale("log"); a.set_xlabel("QI of the cell's weakest colour RF (log)", fontsize=8)
        a.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"]); a.minorticks_off()
        a.set_ylim(0, 250)
        a.set_ylabel("spread (µm)", fontsize=8); a.tick_params(labelsize=7)
        a.set_title(f"b  spread vs RF quality (n = {len(C)} cells; rho = {rho:.2f}, p = {p:.2g})\n   colour = channel "
                    f"farthest from {RN}; grey lines = 16 µm steps", loc="left", fontsize=9.5)
        a.spines[["top", "right"]].set_visible(False)
        # c
        # c: all colour RFs ; c2: only colour RFs with QI > 20 whose reference RF also has QI > 20
        refq = T[T.channel == REF].set_index("cell").qi
        for col_i, (qmin, tag) in enumerate(((0, "c  all RFs"), (20, "c2  QI > 20 (colour and reference)"))):
            a = fig.add_subplot(gs[i, 2 + col_i], projection="polar")
            for l in oth:
                g = T[(T.channel == l) & (T.gdist_um >= SPREAD_MIN) & (T.qi > qmin) & (T.cell.map(refq) > qmin)]
                if len(g):
                    a.scatter(np.arctan2(g.gy_um, g.gx_um), g.gdist_um, s=20, color=COL[l], alpha=0.8,
                              label=f"{NAME[l]} (n = {len(g)})")
            a.set_theta_zero_location("E"); a.set_theta_direction(-1)            # +y down, as the maps
            a.set_rmax(200)
            a.tick_params(labelsize=7)
            if a.get_legend_handles_labels()[0]:
                a.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(-0.3, -0.18))
            else:
                a.text(0.5, 0.5, "none", transform=a.transAxes, ha="center", color="#999999")
            a.set_title(f"{tag}\ndirection from {RN} (offsets >= {SPREAD_MIN:.0f} µm)", fontsize=9.5, pad=14)
        # shift 420 - 500
        for l in (oth if REF == "white" else ["420"]):
            q = T[T.channel == l].merge(T[T.channel == REF][["cell", "qi"]], on="cell", suffixes=("", "_ref"))
            sub = q if REF == "white" else q[(q.qi > 20) & (q.qi_ref > 20)]
            lab = f"{NAME[l]} - {RN}" + ("" if REF == "white" else " (QI > 20)")
            if len(sub) >= 3:
                for ax_, col in (("x", "gx_um"), ("y", "gy_um")):
                    m = sub[col].mean(); se = sub[col].std(ddof=1) / np.sqrt(len(sub))
                    shifts.append(dict(rec=r, sub=lab, ch=l, axis=ax_, mean=m, ci=1.96 * se, n=len(sub),
                                       p=stats.ttest_1samp(sub[col], 0)[1]))
    S = pd.DataFrame(shifts)
    a = fig.add_subplot(gs[:, 4])
    yk = 0
    labels = []
    for r in RECS:
        for lab in S[S.rec == r]["sub"].unique():
            s = S[(S.rec == r) & (S["sub"] == lab)]
            if not len(s):
                continue
            for ax_, off, mk in (("x", -0.12, "o"), ("y", 0.12, "s")):
                v = s[s.axis == ax_].iloc[0]
                a.errorbar(v["mean"], yk + off, xerr=v.ci, fmt=mk, color="blue" if ax_ == "x" else "#555555", ms=6,
                           capsize=3)
                a.text(60, yk + off, f"{v['mean']:+.0f} µm, p = {v.p:.2g}", fontsize=7.5, va="center",
                       color="blue" if ax_ == "x" else "#555555")
            labels.append(f"{r}\n{lab} (n = {int(s.n.iloc[0])})")
            yk += 1
    a.axvline(0, color="black", lw=0.6)
    a.set_yticks(range(len(labels)), labels, fontsize=8); a.set_ylim(len(labels) - 0.5, -0.5)
    a.set_xlim(-60, 110)
    a.set_xlabel(("colour minus white" if REF == "white" else "420 nm minus 500 nm") + " position (µm; mean, 95 % CI)")
    a.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="blue"), plt.Line2D([], [], marker="s", ls="", color="#555555")],
             labels=["x (+ = right)", "y (+ = down)"], frameon=False, fontsize=8, loc="lower right")
    a.set_title(("d  Is each colour shifted relative to white?" if REF == "white" else
                 "d  Is blue (420) shifted relative to green (500)?") + "\n   same cells, per recording", loc="left",
                fontsize=10)
    a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Chromatic RF offsets relative to each cell's {RN.upper()} RF ({len(RECS)} recordings; RF pipeline covariance "
                 "maps, 2 µm; RF = QI > 10; resolution 16 µm = shuffle step)",
                 x=0.01, ha="left", fontsize=12)
    fig.savefig(BOX / f"chromatic_offsets_all_recordings{SUF}.png", dpi=95)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
