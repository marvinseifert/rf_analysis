"""
16/12/2026 (17 Dec 2026): are the jumps in single-cell csteps responses at the noise stimuli real, or spike sorting /
tissue drift (a unit gaining or losing spikes when the tissue moves on the electrodes)?
Spike amplitudes from spyking-circus alldata.result.hdf5 (UNMERGED; parquet cell_index = position of the template in
alphabetical temp_ key order - checked: spike counts match for all 267 units). Amplitude = circus template scaling
(1 = template amplitude). Per cell: median amplitude and firing rate in 2-min bins over the whole recording.
A real change in the cell's light response should leave the amplitude unchanged; a sorting / drift change usually shows
as a step in amplitude (or a sudden change in firing) at the same time.
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_unit_stability.png
"""
import sys
import textwrap
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_16_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
FS = 20000
BIN_MIN = 2
EXAMPLES = [150, 98, 21, 255, 186, 239]  # fig_csteps_example_cells.py
EPOCHS = [(48.7, 88.7, "white noise", "#dbe9f6"), (122.5, 324.5, "colour noise", "#dbe9f6"),
          (351.5, 378.5, "dark", "#d9d9d9")]
GROUP_T = {"start": (30, 40), "after white noise": (88, 120), "after colour noise": (324, 381)}
GROUP_C = {"start": "#333333", "after white noise": "#2580e0", "after colour noise": "#e08214"}


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def load():
    with h5py.File(ROOT / "alldata.result.hdf5", "r") as f:
        keys = sorted(f["spiketimes"].keys())
        st = {i: f["spiketimes"][k][()].ravel() for i, k in enumerate(keys)}
        amp = {i: f["amplitudes"][k][()][:, 0] if f["amplitudes"][k].ndim == 2 else f["amplitudes"][k][()].ravel()
               for i, k in enumerate(keys)}
    cnt = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index"]).to_pandas().cell_index.value_counts()
    bad = [c for c in cnt.index if len(st[c]) != cnt[c]]
    assert not bad, f"spike counts differ for {bad[:5]}"
    return st, amp, cnt.index


def binned(t, a, edges):
    i = np.digitize(t / FS / 60, edges) - 1
    med = np.full(len(edges) - 1, np.nan)
    rate = np.bincount(i[(i >= 0) & (i < len(med))], minlength=len(med)) / (BIN_MIN * 60)
    for k in np.unique(i[(i >= 0) & (i < len(med))]):
        sel = a[i == k]
        if len(sel) >= 20:
            med[k] = np.median(sel)
    return med, rate


def shade(ax):
    for a, b, lab, col in EPOCHS:
        ax.axvspan(a, b, color=col, lw=0, zorder=0)


def main():
    st, amp, cells = load()
    T = max(t.max() for t in st.values() if len(t)) / FS / 60
    edges = np.arange(0, T + BIN_MIN, BIN_MIN)
    mid = edges[:-1] + BIN_MIN / 2
    # population: amplitude in each group's time window relative to the start window
    rows = []
    for c in cells:
        t, a = st[c], amp[c]
        r = {"cell": c}
        for g, (t0, t1) in GROUP_T.items():
            sel = (t / FS / 60 >= t0) & (t / FS / 60 < t1)
            r[f"amp_{g}"] = np.median(a[sel]) if sel.sum() >= 50 else np.nan
            r[f"rate_{g}"] = sel.sum() / ((t1 - t0) * 60)
        rows.append(r)
    P = pd.DataFrame(rows).set_index("cell")
    tun = pd.read_pickle(ROOT / "fff_tuning_all_blocks_cache.pkl")
    tun = tun[tun.fam == "csteps"]
    csteps_cells = tun[tun.resp].cell.unique()
    Pc = P.loc[P.index.intersection(csteps_cells)]

    n = len(EXAMPLES)
    fig = plt.figure(figsize=(18, 2.3 * n + 5.5))
    H = (1 - 0.36) / n
    for r, c in enumerate(EXAMPLES):
        med, rate = binned(st[c], amp[c], edges)
        y0 = 1 - 0.06 - (r + 1) * H
        ax = fig.add_axes([0.07, y0 + 0.01, 0.40, H * 0.75])
        shade(ax)
        ax.plot(mid, med, color="black", lw=1.2)
        ax.set_ylim(0, max(1.6, np.nanmax(med) * 1.1))
        ax.set_xlim(0, T)
        ax.set_ylabel("spike amplitude\n(median, template = 1)", fontsize=8)
        ax.set_title(f"cell {c}", loc="left", fontsize=10)
        ax.tick_params(labelsize=7.5)
        if r == 0:
            for a, b, lab, col in EPOCHS:
                ax.text((a + b) / 2, ax.get_ylim()[1] * 1.02, lab, ha="center", fontsize=8.5, color="#555555")
        clean(ax)
        ax = fig.add_axes([0.53, y0 + 0.01, 0.40, H * 0.75])
        shade(ax)
        ax.plot(mid, rate, color="#555555", lw=1.2)
        ax.set_xlim(0, T)
        ax.set_ylabel("firing rate (Hz)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        clean(ax)
        if r == n - 1:
            for a_ in fig.axes[-2:]:
                a_.set_xlabel("time in the recording (min)")
    # population panels
    ybot = 0.05
    for j, (kind, lab) in enumerate((("amp", "spike amplitude"), ("rate", "firing rate"))):
        ax = fig.add_axes([0.07 + j * 0.46, ybot, 0.38, 0.22])
        bins = np.linspace(-1.5, 1.5, 61)
        for g in ("after white noise", "after colour noise"):
            v = np.log2(Pc[f"{kind}_{g}"] / Pc[f"{kind}_start"]).replace([np.inf, -np.inf], np.nan).dropna()
            ax.hist(v.clip(-1.5, 1.5), bins, color=GROUP_C[g], alpha=0.55,
                    label=f"{g}: {np.mean(np.abs(v) > np.log2(1.2)) * 100:.0f} % of cells changed > 20 %")
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["½", "0.7", "1", "1.4", "2"])
        ax.set_xlabel(f"{lab}: ratio to the start (31-38 min)")
        ax.set_ylabel("cells")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.set_title(f"{'ab'[j]}  all {len(Pc)} csteps cells: {lab} in each group vs the start", loc="left",
                     fontsize=10)
        clean(ax)
    fig.text(0.07, 0.008, textwrap.fill(
        "Spike amplitude = spyking-circus amplitude (how much the template is scaled for each spike; 1 = template). "
        "A unit that drifts on the electrodes, or loses / gains spikes from a neighbour, usually changes amplitude; a real "
        "change in the cell's light response does not. Time windows for a/b: start 30-40 min, after white noise "
        "88-120 min, after colour noise 324-381 min (all including fff stimuli and grey).", 220), fontsize=8.5)
    fig.suptitle("16/12/2026: unit stability - spike amplitude and firing across the recording (example cells from "
                 "the csteps figure)", x=0.07, ha="left", fontsize=12.5)
    out = OUT / "fig_unit_stability.png"
    fig.savefig(out, dpi=110)
    for g in ("after white noise", "after colour noise"):
        v = np.log2(Pc[f"amp_{g}"] / Pc["amp_start"]).dropna()
        print(g, "amplitude ratio median %.2f, changed >20%%: %.0f%%, >50%%: %.0f%%" % (
            2 ** v.median(), np.mean(np.abs(v) > np.log2(1.2)) * 100, np.mean(np.abs(v) > np.log2(1.5)) * 100))
    print(P.loc[EXAMPLES].round(2).to_string())
    print("->", out)


if __name__ == "__main__":
    main()
