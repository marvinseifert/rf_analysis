"""
22/04/2026 ND experiment (9 Dec 2026, Laura): scf and csteps population responses and ON / OFF tuning curves at ND3, ND2,
ND1 and ND0 (dim -> bright, played in that order after 30 min dark adaptation; RPE removed).
stimulus.txt: ND3 0 scf, 1 csteps | ND2 4 scf, 5 csteps | ND1 9 scf, 10 csteps | ND0 14 scf, 15 csteps.
Response = change in firing 0-0.5 s after the step vs the 0.5 s before (Hz), same as the 03/12 analysis (build_01):
  scf  ON = light on (per LED), OFF = light off;  csteps  ON = increment steps (+10..+100%), OFF = decrements (-10..-100%).
Cells: responsive (repeat reliability p < 0.01 against circular shifts, >= 20 spikes) at ND0 or ND1 - the same cells are
plotted at every ND. Repeats: all (no noise block right before the scf here, so no first-flash artefact expected);
also shown without repeat 1 (dashed) as a check.
Output: Box Figures/rf_analysis/ND_22_04_2026/fig_ND_tuning_curves.png and a cache in the recording's Phase_00.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_22_04_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/ND_22_04_2026")
CACHE = ROOT / "nd_tuning_cache.pkl"
FS = 20000
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
ND = {"ND3": (0, 1), "ND2": (4, 5), "ND1": (9, 10), "ND0": (14, 15)}
ND_C = {"ND3": "#c6dbef", "ND2": "#6baed6", "ND1": "#2171b5", "ND0": "#08306b"}
FAM = {"scf": (32.0, 8), "csteps": (40.0, 10)}
ON_C, OFF_C, GREY, INK = "#f2a900", "#2580e0", "#999999", "#333333"
rng = np.random.default_rng(0)


def cnt(x, a, b):
    return ((x >= a) & (x < b)).sum()


def mean_pair_r(m):
    m = m - m.mean(1, keepdims=True)
    s = np.linalg.norm(m, axis=1)
    if (s == 0).any():
        return np.nan
    c = (m @ m.T) / np.outer(s, s)
    return c[np.triu_indices(len(m), 1)].mean()


def build():
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    rows = []
    for nd, sids in ND.items():
        for fam, si in zip(("scf", "csteps"), sids):
            dur, tpr = FAM[fam]
            r = st.query(f"stimulus_index=={si}").iloc[0]
            starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::tpr][:int(r.nr_repeats)]
            sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                                  ("times", "<", int(starts[-1] + dur * FS))]).to_pandas()
            edges = np.arange(0, dur + 0.05, 0.1)
            for c, g in sp.groupby("cell_index"):
                rel = [(g.times.values - s) / FS for s in starts]
                inside = [x[(x >= 0) & (x < dur)] for x in rel]
                m = np.array([np.histogram(x, edges)[0] for x in inside], float)
                n = int(m.sum())
                rr = mean_pair_r(m) if n >= 20 else np.nan
                p = np.nan
                if np.isfinite(rr):
                    null = [mean_pair_r(np.array([np.roll(q, rng.integers(len(q))) for q in m])) for _ in range(200)]
                    p = (1 + np.sum(np.array(null) >= rr)) / 201
                for k, x in enumerate(rel):
                    d = dict(nd=nd, fam=fam, stim=si, cell=c, rep=k, resp=bool(p < 0.01 and n >= 20), min=r.begin_fr / FS / 60,
                             psth=m[k] / 0.1)
                    if fam == "scf":
                        for i, w in enumerate(WL):
                            t0, t1 = 4 * i, 4 * i + 2
                            d[f"on_{w}"] = (cnt(x, t0, t0 + .5) - cnt(x, t0 - .5, t0)) * 2
                            d[f"off_{w}"] = (cnt(x, t1, t1 + .5) - cnt(x, t1 - .5, t1)) * 2
                    else:
                        for i, cc in enumerate(CON):
                            d[f"step_{cc}"] = (cnt(x, 2 * i, 2 * i + .5) - cnt(x, 2 * i - .5, 2 * i)) * 2
                    rows.append(d)
            print(nd, fam, flush=True)
    D = pd.DataFrame(rows)
    D.to_pickle(CACHE)
    return D


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def main():
    D = pd.read_pickle(CACHE) if CACHE.exists() else build()
    cells = {}
    for fam in ("scf", "csteps"):
        x = D[(D.fam == fam) & D.nd.isin(["ND0", "ND1"]) & D.resp]
        cells[fam] = sorted(x.cell.unique())
    fig = plt.figure(figsize=(19, 10.5))
    specs = {"scf": ([f"off_{w}" for w in WL], [f"on_{w}" for w in WL], np.arange(8), [str(w) for w in WL], "LED (nm)", 32),
             "csteps": ([f"step_{-l}" for l in LEV], [f"step_{l}" for l in LEV], np.array(LEV), [str(l) for l in LEV],
                        "contrast (%)", 40)}
    for row, fam in enumerate(("scf", "csteps")):
        off_cols, on_cols, xs, xl, xlab, dur = specs[fam]
        cs = cells[fam]
        d = D[(D.fam == fam) & D.cell.isin(cs)]
        # population PSTH per ND: one row per ND (dim at the top), shared y axis
        tt = np.arange(0, dur, 0.1) + 0.05
        top, h_all = 0.90 - row * 0.47, 0.34
        hh = h_all / 4
        pax = []
        for k, nd in enumerate(ND):
            ax = fig.add_axes([0.05, top - (k + 1) * hh + 0.006, 0.36, hh - 0.012])
            P = np.mean(np.stack(d[d.nd == nd].psth.to_numpy()), 0)
            if fam == "scf":
                for i, col in enumerate(WL_COLOUR):
                    ax.axvspan(4 * i, 4 * i + 2, color=col, alpha=0.12, lw=0)
            else:
                for i, cc in enumerate(CON):
                    ax.axvspan(2 * i, 2 * i + 2, color="#bbbbbb" if cc > 0 else "#eeeeee", alpha=0.5, lw=0)
            ax.plot(tt, P, color=ND_C[nd] if nd != "ND3" else "#7fa7c9", lw=1.2)
            ax.text(1.005, 0.5, f"{nd}\n{d[d.nd == nd]['min'].iloc[0]:.0f} min", transform=ax.transAxes, fontsize=8.5,
                    va="center", color=ND_C[nd] if nd != "ND3" else "#7fa7c9", fontweight="bold")
            ax.set_xlim(0, dur); ax.tick_params(labelsize=7.5)
            if k < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (s)")
            if k == 0:
                ax.set_title(f"{'a' if row == 0 else 'd'}  {fam}: population PSTH per ND (all repeats; n = {len(cs)} cells "
                             f"responsive at ND1 or ND0)", loc="left", fontsize=10.5)
            if k == 1:
                ax.set_ylabel("mean firing (Hz)", fontsize=9, y=0)
            clean(ax)
            pax.append(ax)
        ymax = max(a.get_ylim()[1] for a in pax)
        for a in pax:
            a.set_ylim(0, ymax)
        # tuning curves, shared y axis
        lims = []
        axs = []
        for j, (cols, lab, col) in enumerate(((off_cols, "OFF", OFF_C), (on_cols, "ON", ON_C))):
            ax = fig.add_axes([0.47 + j * 0.27, 0.56 - row * 0.47, 0.22, 0.34])
            for nd in ND:
                for drop1, ls in ((False, "-"), (True, ":")):
                    x = d[(d.nd == nd) & ((d.rep > 0) if drop1 else True)]
                    pc = x.groupby("cell")[cols].mean()
                    m, se = pc.mean().to_numpy(), pc.sem().to_numpy()
                    if drop1:
                        ax.plot(xs, m, color=ND_C[nd], ls=ls, lw=1)
                    else:
                        ax.errorbar(xs, m, se, color=ND_C[nd], marker="o", ms=3.5, lw=1.7, capsize=2, label=nd)
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set_xticks(xs, xl, fontsize=8.5)
            if fam == "scf":
                for t, c_ in zip(ax.get_xticklabels(), WL_COLOUR):
                    t.set_color(c_)
            ax.set_xlabel(xlab); ax.set_ylabel(f"{lab} response (Hz)")
            ax.set_title(f"{'bc'[j] if row == 0 else 'ef'[j]}  {fam} {lab} tuning (mean ± SEM; dotted = without repeat 1)",
                         loc="left", fontsize=10, color=col if lab == "OFF" else "#b07800")
            if j == 0:
                ax.legend(frameon=False, fontsize=8.5)
            clean(ax)
            lims.append(ax.get_ylim()); axs.append(ax)
        lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
        for ax in axs:
            ax.set_ylim(lo, hi)
    fig.text(0.05, 0.01, "Played dim to bright (ND3 -> ND0) after 30 min dark adaptation, so light level and time are "
             "confounded. Before 02/12/2026 the 365, 560 and 610 nm LEDs were weak, so the spectral shape is not comparable "
             "with 03/12. Response = Hz change 0-0.5 s after the step vs 0.5 s before.", fontsize=8.5)
    fig.suptitle("22/04/2026 ND experiment: scf and csteps ON / OFF tuning at ND3, ND2, ND1, ND0", x=0.05, ha="left",
                 fontsize=12.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_ND_tuning_curves.png", dpi=110)
    for fam in ("scf", "csteps"):
        r = D[D.fam == fam].groupby("nd").apply(lambda g: g.groupby("cell").resp.first().sum())
        print(fam, "responsive cells per ND:", r.to_dict(), "| plotted:", len(cells[fam]))
    print("saved")


if __name__ == "__main__":
    main()
