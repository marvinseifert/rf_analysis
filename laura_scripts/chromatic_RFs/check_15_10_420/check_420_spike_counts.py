"""
15/10/2026: is the 420 nm "opponency" (420 opposite to 500 and to white) real or an inverted 420 channel? (9 Dec 2026)

1. Colour sequence (stim 5: white, 610, 500, 420 switching every 900 frames = 1 min at 15 Hz; 20 min x 4 = 80 blocks):
   population firing rate per block and the response to each colour switch (PSTH -5..+20 s around block start).
2. scf neighbour test (15/10 stims 0, 6, 13; controls 22/10 P1 and 03/12 first scf): per cell net response
   (ON - OFF, Hz, 0-0.5 s after light on / off) to 500, 460, 420 and 365 nm. The 420 nm LED shares most of its cone drive
   with 460 and 365 nm, so across cells 420 should correlate POSITIVELY with both. Cells: responsive to the scf (summed
   |ON|+|OFF| > 3 Hz over the 8 LEDs).
Output: figure + printed numbers, Box Figures/rf_analysis/chromatic_RFs/check_15_10_420/
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview
from scipy import stats
from scipy.ndimage import gaussian_filter1d

FS = 20000
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/chromatic_RFs/check_15_10_420")
R15 = Path("/mnt/mea_nas/Laura/zebrafish_15_10_2026/Phase_00")
WL = [660, 610, 560, 535, 500, 460, 420, 365]
SEQ = ["white", "610", "500", "420"]
SEQ_C = {"white": "black", "610": "red", "500": "green", "420": "blue"}
SCF = {"15/10 (0 min)": (R15, 0), "15/10 (121 min)": (R15, 6), "15/10 (225 min)": (R15, 13),
       "22/10 P1": (Path("/mnt/mea_nas/Laura/zebrafish_22_10_2026/Phase_01"), 0),
       "03/12 (0 min)": (Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00"), 0)}


def spikes(root, a, b):
    return pq.read_table(root / "alldata.parquet", columns=["cell_index", "times"],
                         filters=[("times", ">=", int(a)), ("times", "<", int(b))]).to_pandas()


def scf_net(root, si):
    st = Overview.Recording.load(root / "overview").stimulus_df
    r = st.query(f"stimulus_index=={si}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::8][:int(r.nr_repeats)]
    sp = spikes(root, starts[0] - FS, starts[-1] + 32 * FS)
    rows = []
    for c, g in sp.groupby("cell_index"):
        t = g.times.values
        d = {"cell": c}
        for i, w in enumerate(WL):
            on = off = 0.0
            for s in starts[1:] if len(starts) > 1 else starts:          # repeats 2-5
                x = (t - s) / FS
                cnt = lambda a, b: ((x >= a) & (x < b)).sum()
                on += (cnt(4 * i, 4 * i + .5) - cnt(4 * i - .5, 4 * i)) * 2
                off += (cnt(4 * i + 2, 4 * i + 2.5) - cnt(4 * i + 1.5, 4 * i + 2)) * 2
            n = max(len(starts) - 1, 1)
            d[f"on_{w}"], d[f"off_{w}"], d[f"net_{w}"] = on / n, off / n, (on - off) / n
        rows.append(d)
    D = pd.DataFrame(rows).set_index("cell")
    resp = (D[[f"on_{w}" for w in WL]].abs().values + D[[f"off_{w}" for w in WL]].abs().values).sum(1) > 3 * 8 / 8 * 8
    return D[resp]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = Overview.Recording.load(R15 / "overview").stimulus_df
    r = st.query("stimulus_index==5").iloc[0]
    trig = r.begin_fr + np.asarray(r.trigger_fr_relative)
    block_start = trig[:-1:900]
    n_blocks = len(block_start)
    sp = spikes(R15, trig[0] - 10 * FS, trig[-1])
    n_cells = sp.cell_index.nunique()
    t = sp.times.values
    rate = np.array([((t >= block_start[k]) & (t < block_start[k] + 60 * FS)).sum() / 60 / n_cells for k in range(n_blocks)])
    col = [SEQ[k % 4] for k in range(n_blocks)]

    fig = plt.figure(figsize=(19, 11))
    ax = fig.add_axes([0.05, 0.6, 0.42, 0.3])
    for k in range(n_blocks):
        ax.bar(k, rate[k], color=SEQ_C[col[k]], width=0.85)
    ax.set_xlabel("colour block (1 min each; 20 per 20-min repeat)"); ax.set_ylabel("population mean firing (Hz)")
    ax.set_title("a  15/10 colour sequence: firing in every 1-min block", loc="left", fontsize=10.5)
    ax.set_ylim(rate.min() * 0.9, rate.max() * 1.05)
    for c_, cc in SEQ_C.items():
        ax.bar([], [], color=cc, label=c_)
    ax.legend(frameon=False, ncol=4, fontsize=9)
    mean_by = {c_: rate[np.array(col) == c_].mean() for c_ in SEQ}
    print("population rate by colour block:", {k: round(v, 2) for k, v in mean_by.items()})

    # switch responses
    ax = fig.add_axes([0.55, 0.6, 0.42, 0.3])
    edges = np.arange(-5, 20.01, 0.1)
    for c_ in SEQ:
        ks = [k for k in range(1, n_blocks) if col[k] == c_]
        h = np.zeros(len(edges) - 1)
        for k in ks:
            h += np.histogram((t - block_start[k]) / FS, edges)[0]
        h = gaussian_filter1d(h / len(ks) / n_cells / 0.1, 1)
        prev = SEQ[(SEQ.index(c_) - 1) % 4]
        ax.plot(edges[:-1] + 0.05, h, color=SEQ_C[c_], lw=1.6, label=f"{prev} -> {c_}")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("time from colour switch (s)"); ax.set_ylabel("population mean firing (Hz)")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("b  Response to each colour switch (noise continues; only the LED changes)", loc="left", fontsize=10.5)

    # scf neighbour test
    txt = []
    for k, (lab, (root, si)) in enumerate(SCF.items()):
        D = scf_net(root, si)
        ax = fig.add_axes([0.05 + k * 0.19, 0.1, 0.15, 0.3])
        a, b, c = D["net_460"], D["net_420"], D["net_365"]
        r46_42 = stats.spearmanr(a, b)[0]; r42_36 = stats.spearmanr(b, c)[0]; r46_36 = stats.spearmanr(a, c)[0]
        r50_42 = stats.spearmanr(D["net_500"], b)[0]
        ax.scatter(a, b, s=10, color="blue", alpha=0.6, label="420 vs 460")
        ax.scatter(c, b, s=10, color="#5b2c83", alpha=0.6, marker="^", label="420 vs 365")
        lim = np.nanpercentile(np.abs(np.r_[a, b, c]), 98)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.axhline(0, color="#ccc"); ax.axvline(0, color="#ccc")
        ax.set_xlabel("net response to 460 or 365 (Hz)"); ax.set_ylabel("net response to 420 (Hz)")
        ax.set_title(f"{'cdefg'[k]}  {lab} (n = {len(D)})\n   r(420,460) {r46_42:+.2f}  r(420,365) {r42_36:+.2f}\n"
                     f"   r(460,365) {r46_36:+.2f}  r(500,420) {r50_42:+.2f}", loc="left", fontsize=9)
        if k == 0:
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        txt.append(f"{lab:16s} n={len(D):3d} r(420,460)={r46_42:+.2f} r(420,365)={r42_36:+.2f} r(460,365)={r46_36:+.2f} r(500,420)={r50_42:+.2f}")
    print("\n".join(txt))
    fig.text(0.05, 0.47, "scf neighbour test: net = ON - OFF response per cell (repeats 2-5). 420 nm drives mostly the same "
             "cones as 460 and 365 nm, so 420 should agree (positive r) with both.", fontsize=10)
    fig.suptitle("15/10/2026: is the 420 nm channel inverted? Colour-block firing and the scf neighbour test", x=0.05,
                 ha="left", fontsize=12.5)
    fig.savefig(OUT / "check_420_spike_counts.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
