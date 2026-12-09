"""
Example cells for the csteps ON / ON-OFF / OFF classification (on_off_by_region.py), 9 Dec 2026.
Per type: the cells with the largest response relative to their background noise (top 60 by response), one per
recording, the best 15/10 cell first. Repeat-averaged csteps PSTH (100 ms bins), grey = increment (+), white = decrement (-),
steps 100, -100, 90, -90 ... 10, -10 %. Title: recording, cell, ON / OFF response (Hz), polarity index.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "/home/laura/PycharmProjects/polarspike/polarspike/Laura_scripts")
import clustering_data_extraction_all_functions as st  # noqa: E402
from polarspike import Overview  # noqa: E402

DB = "/mnt/mea_nas/Laura/RGC_clustering/master_data_extraction/retina_master.sqlite"
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
ROOTS = {"22_10_2026": Path("/mnt/mea_nas/Laura/zebrafish_22_10_2026/Phase_00"),
         "03_12_2026": Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")}
TYPE_C = {"ON": "#b07800", "ON-OFF": "#555555", "OFF": "#2580e0"}


def psth(rec, cell, db, stim):
    edges = np.arange(0, 40.05, 0.1)
    if rec in ROOTS:
        o = Overview.Recording.load(ROOTS[rec] / "overview").stimulus_df
        si = int(o[o.stimulus_name.str.startswith("csteps")].stimulus_index.min())
        r = o.query(f"stimulus_index=={si}").iloc[0]
        starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
        sp = pq.read_table(ROOTS[rec] / "alldata.parquet", columns=["cell_index", "times"],
                           filters=[("cell_index", "==", int(cell)), ("times", ">=", int(starts[0])),
                                    ("times", "<", int(starts[-1]) + 41 * 20000)]).to_pandas().times.values
        fs = 20000.0
    else:
        cs = stim[(stim.recording == rec) & (stim.role == "csteps") & (stim.selected == 1)].sort_values("group_number")
        si = int(cs.iloc[0].stimulus_index)
        md = db.stimulus_metadata(rec, si)
        trig = np.array([int(v) for v in str(md["trigger_fr_relative"]).strip("[]").split()])
        fs = float(md["sampling_freq"])
        starts = int(md["begin_fr"]) + trig[::10][:int(md["nr_repeats"])]
        sp = db.spikes(rec, int(cell), si)
    h = np.mean([np.histogram((sp - s) / fs, edges)[0] for s in starts], 0) / 0.1
    return edges[:-1] + 0.05, h


def main():
    import sqlite3
    D = pd.read_csv(OUT / "on_off_by_region_cells.csv")
    db = st.MasterDataset(DB)
    stim = pd.read_sql("select recording, stimulus_index, role, group_number, selected from stimuli", sqlite3.connect(DB))
    D["resp"] = D.on.clip(lower=0) + D.off.clip(lower=0)
    picks = []
    for ty in ("ON", "ON-OFF", "OFF"):
        x = D[D.type == ty].sort_values("resp", ascending=False).head(60)
        scored = []
        for _, r in x.iterrows():
            t, h = psth(r.recording, int(r.cell), db, stim)
            late = np.concatenate([h[(t >= 2 * i + 1.0) & (t < 2 * i + 2)] for i in range(20)])     # last second of each step
            scored.append((r.resp / (late.std() + 1), r))
        scored.sort(key=lambda z: -z[0])
        chosen, used = [], set()
        for sc, r in scored:                       # best 15/10 cell first, then other recordings
            if r.recording == "15_10_2026":
                chosen.append(r); used.add(r.recording); break
        for sc, r in scored:
            if len(chosen) == 4:
                break
            if r.recording not in used:
                chosen.append(r); used.add(r.recording)
        picks.append((ty, chosen))
    fig, axs = plt.subplots(3, 4, figsize=(20, 10), sharex=True)
    for row, (ty, rows) in enumerate(picks):
        for j, r in enumerate(rows):
            ax = axs[row, j]
            for i, c in enumerate(CON):
                if c > 0:
                    ax.axvspan(2 * i, 2 * i + 2, color="#dddddd", lw=0)
            t, h = psth(r.recording, int(r.cell), db, stim)
            ax.plot(t, h, color=TYPE_C[ty], lw=1.1)
            ax.set_xlim(0, 40); ax.set_ylim(bottom=0)
            ax.set_title(f"{ty}: {r.recording} ({r.region}), cell {int(r.cell)}\nON {r.on:+.1f} Hz, OFF {r.off:+.1f} Hz, "
                         f"p(ON) {r.p_on:.1g}, p(OFF) {r.p_off:.1g}", fontsize=9, loc="left", color=TYPE_C[ty])
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("firing (Hz)")
            print(ty, r.recording, int(r.cell), flush=True)
    fig.supxlabel("time in csteps (s); grey = increment, white = decrement (100, -100, 90, -90 ... 10, -10 %)", fontsize=10)
    fig.suptitle("Example cells (first csteps, mean of repeats, csteps QI > 0.5): ON only (top), ON-OFF = significant "
                 "response to both increments and decrements (middle), OFF only (bottom)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "csteps_type_examples.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
