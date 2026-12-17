"""
16/12/2026 adaptation-protocol recording (17 Dec 2026, Laura): ON and OFF tuning curves and population PSTH for EVERY
csteps and scf block, to see how the full-field responses change across the protocol.
Protocol: Phase_00/stimulus_protocol_16_12_2026.csv + (not in the csv) 25 min dark at the end, then csteps x3, scf x5,
chirp x3 (overview stimuli 29, 30, 31).
Response = change in firing 0-0.5 s after the step vs the 0.5 s before (Hz), as in ND_22_04_2026/fig_ND_tuning_curves.py:
  scf     ON = light on (per LED), OFF = light off;
  csteps  ON = increment steps (+10..+100%), OFF = decrements (-10..-100%).
Cells: responsive (repeat reliability p < 0.01 against circular shifts, >= 20 spikes) in at least one block of that
stimulus; the same cells are used for every block. Tuning = mean ± SEM over cells (each cell averaged over repeats).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_<csteps|scf>_tuning_all_blocks.png;
cache Phase_00/fff_tuning_all_blocks_cache.pkl.
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_16_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
CACHE = ROOT / "fff_tuning_all_blocks_cache.pkl"
FS = 20000
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
FAM = {"scf": (32.0, 8), "csteps": (40.0, 10)}  # repeat duration (s), triggers per repeat
OFF_C, ON_C, GREY = "#2580e0", "#b07800", "#999999"

# overview stimulus index -> what came just before (from the protocol csv + stimuli.txt)
BLOCKS = {
    "csteps": {0: "30 min grey + 2 s black (start)", 2: "after scf", 4: "after chirp",
               7: "after 40 min white noise, grey + 2 s black", 9: "after scf", 11: "after 5 min grey",
               12: "after 5 min grey", 13: "after 5 min grey + 2 s black", 15: "after scf",
               22: "after 200 min colour noise, grey", 23: "after 5 min grey", 24: "after 5 min grey",
               25: "after 5 min grey + 2 s black", 27: "after scf", 29: "after 25 min dark"},
    "scf": {1: "after csteps", 8: "after csteps (post white noise)", 14: "after csteps (post grey)",
            26: "after csteps (post colour noise)", 30: "after csteps (post 25 min dark)"},
}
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
    for fam, blocks in BLOCKS.items():
        dur, tpr = FAM[fam]
        edges = np.arange(0, dur + 0.05, 0.1)
        for si in blocks:
            r = st.query(f"stimulus_index=={si}").iloc[0]
            assert r.stimulus_name == fam, (si, r.stimulus_name)
            starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::tpr][:int(r.nr_repeats)]
            sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                                  ("times", "<", int(starts[-1] + dur * FS))]).to_pandas()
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
                    d = dict(fam=fam, stim=si, cell=c, rep=k, resp=bool(p < 0.01 and n >= 20),
                             min=r.begin_fr / FS / 60, psth=m[k] / 0.1)
                    if fam == "scf":
                        for i, w in enumerate(WL):
                            t0, t1 = 4 * i, 4 * i + 2
                            d[f"on_{w}"] = (cnt(x, t0, t0 + .5) - cnt(x, t0 - .5, t0)) * 2
                            d[f"off_{w}"] = (cnt(x, t1, t1 + .5) - cnt(x, t1 - .5, t1)) * 2
                    else:
                        for i, cc in enumerate(CON):
                            d[f"step_{cc}"] = (cnt(x, 2 * i, 2 * i + .5) - cnt(x, 2 * i - .5, 2 * i)) * 2
                    rows.append(d)
            print(fam, si, flush=True)
    D = pd.DataFrame(rows)
    D.to_pickle(CACHE)
    return D


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def block_colours(blocks):
    # time order light -> dark blue/green; the after-dark block in black so it stands out
    cm = plt.get_cmap("viridis")
    ids = list(blocks)
    cols = {si: cm(0.92 * k / max(len(ids) - 2, 1)) for k, si in enumerate(ids[:-1])}
    cols[ids[-1]] = "black"
    return cols


def figure(D, fam):
    blocks = BLOCKS[fam]
    dur = FAM[fam][0]
    d0 = D[D.fam == fam]
    cells = sorted(d0[d0.resp].cell.unique())
    d = d0[d0.cell.isin(cells)]
    cols = block_colours(blocks)
    nb = len(blocks)
    fig = plt.figure(figsize=(19, 3.2 + 0.62 * nb if fam == "csteps" else 8.5))
    # population PSTHs, one row per block, shared y axis
    top, bottom = 0.92, (0.07 if fam == "csteps" else 0.11)
    hh = (top - bottom) / nb
    pax = []
    tt = np.arange(0, dur, 0.1) + 0.05
    for k, (si, lab) in enumerate(blocks.items()):
        ax = fig.add_axes([0.04, top - (k + 1) * hh + 0.004, 0.40, hh - 0.008])
        x = d[d.stim == si]
        P = np.mean(np.stack(x.psth.to_numpy()), 0)
        if fam == "scf":
            for i, col in enumerate(WL_COLOUR):
                ax.axvspan(4 * i, 4 * i + 2, color=col, alpha=0.12, lw=0)
        else:
            for i, cc in enumerate(CON):
                if cc < 0:  # OFF (decrement) steps grey, ON (increment) steps left white
                    ax.axvspan(2 * i, 2 * i + 2, color="#d0d0d0", alpha=0.6, lw=0)
        ax.plot(tt, P, color=cols[si], lw=1.1)
        nresp = x.groupby("cell").resp.first().sum()
        ax.text(1.005, 0.5, f"#{si}  {x['min'].iloc[0]:.0f} min  ({x.rep.nunique()} rep, {nresp} resp.)\n{lab}",
                transform=ax.transAxes, fontsize=7.5, va="center", color=cols[si])
        ax.set_xlim(0, dur)
        ax.tick_params(labelsize=7)
        if k < nb - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time (s)")
        if k == 0:
            ax.set_title(f"a  {fam}: population PSTH per block (mean of {len(cells)} cells, all repeats)",
                         loc="left", fontsize=10.5)
        if k == nb // 2:
            ax.set_ylabel("mean firing (Hz)", fontsize=9)
        clean(ax)
        pax.append(ax)
    ymax = max(a.get_ylim()[1] for a in pax)
    for a in pax:
        a.set_ylim(0, ymax)

    if fam == "scf":
        off_cols, on_cols = [f"off_{w}" for w in WL], [f"on_{w}" for w in WL]
        xs, xl, xlab = np.arange(8), [str(w) for w in WL], "LED (nm)"
    else:
        off_cols, on_cols = [f"step_{-l}" for l in LEV], [f"step_{l}" for l in LEV]
        xs, xl, xlab = np.array(LEV), [str(l) for l in LEV], "step size (% contrast)"
    axs, lims = [], []
    for j, (cl, lab, c_) in enumerate(((off_cols, "OFF", OFF_C), (on_cols, "ON", ON_C))):
        ax = fig.add_axes([0.62, 0.55 - j * 0.47, 0.25, 0.37])
        for si in blocks:
            pc = d[d.stim == si].groupby("cell")[cl].mean()
            m, se = pc.mean().to_numpy(), pc.sem().to_numpy()
            ax.plot(xs, m, color=cols[si], marker="o", ms=3, lw=1.8 if si == list(blocks)[-1] else 1.3,
                    ls="--" if si == list(blocks)[-1] else "-", label=f"#{si} {d[d.stim == si]['min'].iloc[0]:.0f} min")
            ax.fill_between(xs, m - se, m + se, color=cols[si], alpha=0.08, lw=0)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(xs, xl, fontsize=8.5)
        if fam == "scf":
            for t, cc in zip(ax.get_xticklabels(), WL_COLOUR):
                t.set_color(cc)
        if fam == "csteps":
            ax.invert_xaxis()  # 100 -> 10 % contrast (Laura, 17 Dec)
        ax.set_xlabel(xlab)
        ax.set_ylabel(f"{lab} response (Hz)")
        ax.set_title(f"{'bc'[j]}  {fam} {lab} tuning (mean ± SEM over cells)", loc="left", fontsize=10.5, color=c_)
        if j == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        clean(ax)
        axs.append(ax)
        if lab == "ON":
            ax.set_ylim(top=10)  # ON axis fixed to 10 Hz (Laura, 17 Dec)
        lims.append(ax.get_ylim())
    # OFF and ON panels each keep their own y scale (Laura, 17 Dec)
    fig.text(0.04, 0.008, textwrap.fill("Response = change in firing 0-0.5 s after the step vs 0.5 s before. Cells = responsive "
             "(repeats reliable, p < 0.01) in at least one block; same cells in every block. Colour = time in the "
             "recording (light -> dark green/blue); black dashed = after 25 min dark (end)."
             + (" PSTH shading: grey = OFF (decrement) steps, white = ON (increment) steps." if fam == "csteps" else ""), 230), fontsize=8.5)
    fig.suptitle(f"16/12/2026: {fam} ON / OFF tuning and population PSTH for every block", x=0.04, ha="left",
                 fontsize=12.5)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"fig_{fam}_tuning_all_blocks.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(fam, "cells plotted:", len(cells), "->", out)
    return out


def main():
    D = pd.read_pickle(CACHE) if CACHE.exists() else build()
    for fam in BLOCKS:
        figure(D, fam)


if __name__ == "__main__":
    main()
