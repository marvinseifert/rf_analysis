"""
15/10/2026: the cells classed "ON only" in the csteps (on_off_by_region.py; QI > 0.5, significant to increments but not
decrements on the 50-100 % steps) - are they really not ON-OFF? (9 Dec 2026, Laura)
Per cell: left = repeat-averaged csteps PSTH (50 ms bins; grey = increment); right = step-triggered average over the
50-100 % steps: increments (amber) and decrements (blue), -0.5..2 s around the step (same y scale), with p values.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/laura/PycharmProjects/polarspike/polarspike/Laura_scripts")
import clustering_data_extraction_all_functions as st  # noqa: E402

DB = "/mnt/mea_nas/Laura/RGC_clustering/master_data_extraction/retina_master.sqlite"
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
REC, SI = "15_10_2026", 1


def main():
    D = pd.read_csv(OUT / "on_off_by_region_cells.csv")
    # the 9 cells first classed ON only (p < 0.01, 0-500 ms window), with their current class
    first_on = [242, 10, 7, 193, 271, 168, 235, 192, 51]
    cells = D[(D.recording == REC) & D.cell.isin(first_on)].sort_values("on", ascending=False)
    db = st.MasterDataset(DB)
    md = db.stimulus_metadata(REC, SI)
    trig = np.array([int(v) for v in str(md["trigger_fr_relative"]).strip("[]").split()])
    fs = float(md["sampling_freq"])
    starts = int(md["begin_fr"]) + trig[::10][:int(md["nr_repeats"])]
    n = len(cells)
    fig, axs = plt.subplots(n, 2, figsize=(17, 2.2 * n), gridspec_kw=dict(width_ratios=[3.2, 1]))
    e = np.arange(0, 40.025, 0.05)
    se = np.arange(-0.5, 2.025, 0.05)
    for k, (_, r) in enumerate(cells.iterrows()):
        sp = db.spikes(REC, int(r.cell), SI)
        reps = [(sp - s) / fs for s in starts]
        ax = axs[k, 0]
        for i, c in enumerate(CON):
            if c > 0:
                ax.axvspan(2 * i, 2 * i + 2, color="#dddddd", lw=0)
        ax.plot(e[:-1] + 0.025, np.mean([np.histogram(x, e)[0] for x in reps], 0) / 0.05, color="black", lw=0.8)
        ax.set_xlim(0, 40); ax.set_ylabel("Hz")
        ax.set_title(f"cell {int(r.cell)} - now {r.type}: ON {r.on:+.1f} Hz (p {r.p_on:.1g}), OFF {r.off:+.1f} Hz "
                     f"(p {r.p_off:.1g}; transient test, 50-100 % steps)",
                     loc="left", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax2 = axs[k, 1]
        for sign, col, lab in ((1, "#f2a900", "increments"), (-1, "#2580e0", "decrements")):
            h = []
            for x in reps:
                for i, c in enumerate(CON):
                    if sign * c >= 50:
                        h.append(np.histogram(x - 2 * i, se)[0])
            ax2.plot(se[:-1] + 0.025, np.mean(h, 0) / 0.05, color=col, lw=1.4, label=lab)
        ax2.axvline(0, color="#999", lw=0.6)
        ax2.set_xlim(-0.5, 2)
        ax2.spines[["top", "right"]].set_visible(False)
        if k == 0:
            ax2.legend(frameon=False, fontsize=8)
            ax2.set_title("step-triggered, 50-100 % steps", fontsize=9, loc="left")
    axs[-1, 0].set_xlabel("time in csteps (s); grey = increment (100, -100, 90 ... 10, -10 %)")
    axs[-1, 1].set_xlabel("time from step (s)")
    fig.suptitle(f"15/10/2026: the {n} cells first classed ON only in the csteps (QI > 0.5), with their class after the "
                 f"transient test at p < 0.05", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "csteps_15_10_on_cells.png", dpi=100)
    print("saved", n)


if __name__ == "__main__":
    main()
