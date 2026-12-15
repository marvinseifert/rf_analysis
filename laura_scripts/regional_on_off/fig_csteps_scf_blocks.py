"""
csteps (every step size) and scf (every LED) responses in each presentation block of a recording (15 Dec 2026, Laura:
03/12 first, then 14/08 and 13/08 Phase_00 / Phase_02, with scf added to all).

Rows: csteps increments, csteps decrements (one line per level stepped to; levels follow each other every 2 s:
100, -100, 90, -90 ... 10, -10 %; +100 % comes from grey), scf light ON (from dark) and light OFF (to dark), one line per
LED (8 LEDs, 2 s on / 2 s off; LED order assumed the same as the Nov protocol: 660 ... 365 nm).
Columns: the blocks, labelled with the time since the start of the first stimulus.
Population mean over cells, all repeats: 5 ms bins (csteps) / 10 ms (scf), 10 ms Gaussian smoothing, rate change vs the
200 ms (csteps) / 500 ms (scf) before the step.
Cells: white OFF-centre RFs, QI > 20, centre SNR >= 20 (fig_rf_structure_blue_ablation_13_08.py table); '_all_cells'
version: every sorted cell.
Run:  python fig_csteps_scf_blocks.py [03_12 14_08 13_08_P00 13_08_P02 22_04_ND]
Figures: Box Figures/cone_ablation_exploration/blue_cone_ablation/csteps_scf_blocks_<rec>[_all_cells].png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/cone_ablation_exploration/blue_cone_ablation")
NAS = Path("/mnt/mea_nas/Laura")
# tag -> (phase folder, group name in the RF table, csteps stims, scf stims, sampling rate)
RECS = {"03_12": (NAS / "zebrafish_03_12_2026/Phase_00", "03/12", [1, 8, 17, 27], [0, 7, 16, 26], 20000),
        "14_08": (NAS / "zebrafish_14_08_2026/Phase_00", "14/08", [1, 8, 12], [0, 9], 20000),
        "13_08_P00": (NAS / "zebrafish_13_08_2026/Phase_00", "13/08 Phase_00", [1, 6], [0, 5], 20000),
        "13_08_P02": (NAS / "zebrafish_13_08_2026/Phase_02", "13/08 Phase_02", [1, 6], [0, 5], 20000),
        "22_04_ND": (NAS / "zebrafish_22_04_2026/Phase_00", "22/04 ND", [1, 5, 10, 15], [0, 4, 9, 14], 20000),
        "22_07": (NAS / "zebrafish_22_07_2026/Phase_01", "22/07", [1, 5, 10, 13, 15, 19], [0, 9, 16], 10000),   # 10 kHz re-sort
        "15_01": (NAS / "zebrafish_15_01_2026/Phase_00", "15/01", [1, 6, 10, 14, 18], [0, 5, 9, 13, 17], 20000)}
# extra column labels (22/04: neutral-density filters, dim -> bright after 30 min dark adaptation)
BLOCK_LABEL = {"22_04_ND": ["ND3", "ND2", "ND1", "ND0"]}
NOTE = {"03_12": "wild type", "14_08": "wild type, Aug protocol", "13_08_P00": "blue-cone ablation, first fish",
        "13_08_P02": "blue-cone ablation (incomplete), second fish",
        "22_04_ND": "ND series ND3 -> ND0, dim to bright, after 30 min dark adaptation; RPE removed",
        "22_07": "wild type; csteps 1-10 before any noise (moving bars between), 8px noise after stim 12, 32px after 13",
        "15_01": "wild type; 4px UV/blue noise after stim 4, 4px blue/green after 8, 4px white after 12, 12px white after 16"}
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COL = ["#7f0000", "#d62728", "#e0a800", "#2ca02c", "#17becf", "#1f3fbf", "#4b0082", "#7a5aa8"]
C_EDGES = np.arange(-0.2, 0.8 + 0.005 / 2, 0.005)
C_T = (C_EDGES[:-1] + 0.0025) * 1000
S_EDGES = np.arange(-0.5, 1.5 + 0.01 / 2, 0.01)
S_T = (S_EDGES[:-1] + 0.005) * 1000
RF_TABLE = ["rf_structure_ablation_ko_vs_wt.csv", "rf_structure_phase00_vs_phase02_vs_03_12.csv"]


def block_info(st, stim, per_repeat):
    r = st.query(f"stimulus_index=={stim}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::per_repeat][:int(r.nr_repeats)]
    return starts, int(r.nr_repeats)


def read(root, starts, span_s, cells, fs):
    filt = [("times", ">=", int(starts[0]) - 2 * fs), ("times", "<", int(starts[-1] + span_s * fs))]
    if cells is not None:
        filt.append(("cell_index", "in", list(cells)))
    return pq.read_table(root / "alldata.parquet", filters=filt).to_pandas()


def psths(sp, starts, events, edges, t, base_ms, fs):
    """events: list of times (s) from each repeat start -> array (events x bins), mean over cells of the rate change."""
    out = np.zeros((len(events), len(t)))
    n = 0
    for _, g in sp.groupby("cell_index"):
        x = g.times.values
        for k, ev in enumerate(events):
            H = np.array([np.histogram((x - s) / fs - ev, edges)[0] for s in starts], float).mean(0) / (edges[1] - edges[0])
            m = gaussian_filter1d(H, 2 if edges[1] - edges[0] < 0.01 else 1)
            out[k] += m - m[t < 0][-int(base_ms / ((edges[1] - edges[0]) * 1000)):].mean()
        n += 1
    return out / max(n, 1), n


def figure(tag, cells, suffix, cell_text):
    root, _, cst, scf, fs = RECS[tag]
    st = Overview.Recording.load(root / "overview").stimulus_df
    t0 = st.begin_fr.min()
    ncol = max(len(cst), len(scf))
    fig, ax = plt.subplots(4, ncol, figsize=(5.6 * ncol, 15), sharex="row", squeeze=False)
    lims = {r: [0, 0] for r in range(4)}
    n_cells = 0
    for j, stim in enumerate(cst):
        starts, nrep = block_info(st, stim, 10)
        sp = read(root, starts, 41, cells, fs)
        P, n_cells = psths(sp, starts, [2 * i for i in range(len(CON))], C_EDGES, C_T, 200, fs)
        for i, c in enumerate(CON):
            row = 0 if c > 0 else 1
            col = plt.get_cmap("Oranges" if c > 0 else "Blues")(0.25 + 0.75 * abs(c) / 100)
            ax[row, j].plot(C_T, P[i], color=col, lw=1.4 if abs(c) in (100, 50, 10) else 0.9,
                            label=f"{c:+d} %" + (" (from grey)" if i == 0 else ""))
            lims[row] = [min(lims[row][0], P[i].min()), max(lims[row][1], P[i].max())]
        mins = (starts[0] - t0) / fs / 60
        lab = f"{BLOCK_LABEL[tag][j]}: " if tag in BLOCK_LABEL else ""
        ax[0, j].set_title(f"{lab}csteps {mins:.0f} min (stim {stim}, {nrep} rep)", fontsize=11)
    for j, stim in enumerate(scf):
        starts, nrep = block_info(st, stim, 8)
        sp = read(root, starts, 33, cells, fs)
        P, _ = psths(sp, starts, [e for i in range(8) for e in (4 * i, 4 * i + 2)], S_EDGES, S_T, 500, fs)
        for i, wl in enumerate(WL):
            for row, k in ((2, 2 * i), (3, 2 * i + 1)):
                ax[row, j].plot(S_T, P[k], color=WL_COL[i], lw=1.2, label=f"{wl} nm")
                lims[row] = [min(lims[row][0], P[k].min()), max(lims[row][1], P[k].max())]
        mins = (starts[0] - t0) / fs / 60
        lab = f"{BLOCK_LABEL[tag][j]}: " if tag in BLOCK_LABEL else ""
        ax[2, j].set_title(f"{lab}scf {mins:.0f} min (stim {stim}, {nrep} rep)", fontsize=11)
    for r in range(4):
        for j in range(ncol):
            a = ax[r, j]
            if not a.lines:
                a.axis("off")
                continue
            a.axhline(0, color="k", lw=0.6)
            a.axvline(0, color="k", lw=0.6, ls=":")
            a.set_ylim(lims[r][0] * 1.08, lims[r][1] * 1.08)
            a.set_xlabel("time after step (ms)" if r < 2 else "time after light on / off (ms)", fontsize=9)
    for r, lab in enumerate(["csteps INCREMENTS", "csteps DECREMENTS", "scf light ON (from dark)", "scf light OFF (to dark)"]):
        ax[r, 0].set_ylabel(f"{lab}\nrate change (Hz)")
    for r in range(4):
        last = max(j for j in range(ncol) if ax[r, j].lines)
        ax[r, last].legend(fontsize=7, ncol=2, loc="upper right")
    _, grp, *_ = RECS[tag]
    fig.suptitle(f"{grp} ({NOTE[tag]}): csteps every step size and scf every LED, per block\n"
                 f"{cell_text}, n = {n_cells}; population mean. LED order assumed = Nov protocol.", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = OUT / f"csteps_scf_blocks_{tag}{suffix}.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    print("saved", out)
    return out


def main(tags):
    f = next(OUT / n for n in RF_TABLE if (OUT / n).exists())
    df = pd.read_csv(f)
    outs = []
    for tag in tags:
        if tag == "22_04_ND":       # no RF table: cells responsive at ND1 or ND0 (fig_ND_tuning_curves.py cache)
            D = pd.read_pickle(RECS[tag][0] / "nd_tuning_cache.pkl")
            cells = sorted(D[D.nd.isin(["ND0", "ND1"]) & D.resp].cell.astype(int).unique())
            outs.append(figure(tag, cells, "", "cells responsive to scf or csteps at ND1 or ND0"))
            outs.append(figure(tag, None, "_all_cells", "all sorted cells"))
            continue
        grp = RECS[tag][1]
        cells = df[(df.group == grp) & (df.polarity == "OFF") & (df.snr >= 20)].cell.astype(int).tolist()
        outs.append(figure(tag, cells, "", "white OFF-centre RF cells (QI > 20, SNR >= 20)"))
        outs.append(figure(tag, None, "_all_cells", "all sorted cells"))
    return outs


if __name__ == "__main__":
    main(sys.argv[1:] or list(RECS))
