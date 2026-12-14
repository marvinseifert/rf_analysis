"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): single-cell view of the fast (~35 ms) csteps burst in OFF-centre RFs.

Same cells / block / trials as fig_csteps_linear_test_03_12.py (white csteps, block 95 min = stim 8; 0 min with --block 1).
csteps go straight from level to level (100, -100, 90, -90 ... %, no grey in between), so:
  increments  = steps to +90/+80/+70/+60 % from -100/-90/-80/-70 % (swings +190..+130 %)
  decrements  = steps to -90/-80/-70/-60 % from +90/+80/+70/+60 % (swings -180..-120 %)
  12 trials each (3 repeats x 4 steps); rasters sorted by step size (largest swing on top).
Example cells: OFF-centre RFs with a decrement response, 2 per STA group (strongest early increment response, by z),
  topped up from other groups if a group has fewer than 2.
Per cell: increment raster, decrement raster, PSTH (10 ms bins, smoothed 20 ms; change from the 0.5 s before) with the
  one-linear-filter prediction for an increment (white-noise STA drive, scaled to the PSTH range, thin line).
Output: Box .../colour_vs_white_03_12/csteps_burst_rasters_03_12[_0min].png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_csteps_linear_test_03_12 import BLOCKS, DEC, INC, csteps_psths, table  # noqa: E402
from fig_scf_linear_test_03_12 import GROUP_C, OUT, radius  # noqa: E402
sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, FS, ROOT  # noqa: E402

T0, T1 = -0.3, 0.6
INC_COL, DEC_COL = "#d98a00", "#1f5fa8"
LEVELS = {2: "+90 from -100", 4: "+80 from -90", 6: "+70 from -80", 8: "+60 from -70",
          3: "-90 from +90", 5: "-80 from +80", 7: "-70 from +70", 9: "-60 from +60"}


def spike_trials(stim, cells):
    """{cell: {'inc': [(step, rep, times_s)], 'dec': [...]}} times relative to the step."""
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    r = st.query(f"stimulus_index=={stim}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
    sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                          ("times", "<", int(starts[-1] + 41 * FS)),
                                                          ("cell_index", "in", list(cells))]).to_pandas()
    out = {}
    for c, g in sp.groupby("cell_index"):
        t = g.times.values
        d = {}
        for name, steps in (("inc", INC), ("dec", DEC)):
            tr = []
            for i in steps:                                   # largest swing first
                for k, s in enumerate(starts):
                    x = (t - s) / FS - 2 * i
                    tr.append((i, k, x[(x >= T0) & (x < T1)]))
            d[name] = tr
        out[int(c)] = d
    return out


def pick_cells(D, n_per=2, n_tot=6):
    x = D[D.off_resp].sort_values("on_early_z", ascending=False)
    pick = []
    for g in GROUP_C:
        pick += list(x[x.group == g].cell.head(n_per))
    for c in x.cell:
        if len(pick) >= n_tot:
            break
        if c not in pick:
            pick.append(c)
    return pick[:n_tot]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=8, choices=list(BLOCKS))
    a = ap.parse_args()
    store = np.load(CACHE / "ring_structure_blocks.npz", allow_pickle=True)
    P, tt = csteps_psths(a.block)
    D, drives = table(store, radius(), P)
    cells = pick_cells(D)
    print("cells:", cells)
    S = spike_trials(a.block, cells)

    n = len(cells)
    fig, axs = plt.subplots(3, n, figsize=(2.9 * n, 9.5), sharex=True,
                            gridspec_kw=dict(height_ratios=[1, 1, 1.1], hspace=0.12, wspace=0.3))
    fig.suptitle(f"03/12/2026 white csteps, {BLOCKS[a.block]}: single OFF-centre cells around the step "
                 "(levels follow each other directly, no grey)\n"
                 "top: increments (to +90..+60 % from -100..-70 %), middle: decrements (to -90..-60 % from +90..+60 %), "
                 "rows sorted largest swing first, 3 repeats each; bottom: PSTH + one-linear-filter increment prediction",
                 x=0.02, ha="left", fontsize=10)
    tm = tt * 1000
    for j, c in enumerate(cells):
        row = D[D.cell == c].iloc[0]
        for r_i, (name, col) in enumerate((("inc", INC_COL), ("dec", DEC_COL))):
            ax = axs[r_i, j]
            for y, (step, rep, x) in enumerate(S.get(c, {}).get(name, [])):
                ax.vlines(x * 1000, y + 0.1, y + 0.9, color=col, lw=0.7)
            for b in (3, 6, 9):
                ax.axhline(b, color="0.85", lw=0.5)
            ax.set_ylim(12, 0)
            ax.set_yticks([1.5, 4.5, 7.5, 10.5])
            steps = INC if name == "inc" else DEC
            ax.set_yticklabels([LEVELS[s] for s in steps] if j == 0 else [], fontsize=7)
            ax.axvline(0, color="k", lw=0.6)
            ax.axvspan(30, 100, color="0.93", zorder=-1)
        axs[0, j].set_title(f"cell {c}\n{row.group}\nearly inc {row.on_early:.0f} Hz", fontsize=9,
                            color=GROUP_C[row.group])
        ax = axs[2, j]
        (m_on, _), (m_off, _) = P[c]
        ax.plot(tm, m_on, color=INC_COL, lw=1.6, label="increment")
        ax.plot(tm, m_off, color=DEC_COL, lw=1.6, label="decrement")
        dr = drives.get(c)
        if dr is not None:
            sc = max(np.abs(m_on).max(), np.abs(m_off).max()) / (np.abs(dr[:41]).max() + 1e-9)
            ax.plot(np.arange(len(dr[:61])) * 10, dr[:61] * sc, color=INC_COL, lw=0.8, ls="--",
                    label="linear prediction (increment)")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.6)
        ax.axvspan(30, 100, color="0.93", zorder=-1)
        ax.set_xlabel("time from step (ms)")
        if j == 0:
            ax.set_ylabel("change in rate (Hz)")
            ax.legend(fontsize=7, frameon=False, loc="upper right")
    axs[0, 0].set_xlim(T0 * 1000, T1 * 1000)
    fig.text(0.02, 0.01, "grey band = early window 30-100 ms", fontsize=8)
    suffix = "" if a.block == 8 else "_0min"
    fig.savefig(OUT / f"csteps_burst_rasters_03_12{suffix}.png", dpi=110, bbox_inches="tight")
    print("saved", OUT / f"csteps_burst_rasters_03_12{suffix}.png")


if __name__ == "__main__":
    main()
