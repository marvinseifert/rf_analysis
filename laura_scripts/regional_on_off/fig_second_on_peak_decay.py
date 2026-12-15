"""
How fast does the second (slow) ON peak after a light increase fade? Repeat-by-repeat, over the whole recording,
in 03/12 and 22/07 (15 Dec 2026, Laura). Compared with the fast ON burst, which stays.

Per repeat of every csteps and scf block (each repeat placed at its own time in the recording):
  csteps: increments to +50..+100 % (6 steps per repeat), rate change vs the 200 ms before the step;
  scf: light on (from dark) at 460, 500 and 535 nm (the LEDs with the second peak), vs the 500 ms before.
  fast ON = 20-80 ms; second peak = mean over a window around the recording's own second peak in its first block
  (03/12 150-260 ms, 22/07 230-350 ms; scf 03/12 150-260, 22/07 200-330 ms).
Cells: white OFF-centre RFs, QI > 20, centre SNR >= 20 (fig_rf_structure_blue_ablation_13_08.py table).
Points = mean over cells +- s.e.m.; shaded = noise stimuli (the bright 0/255 white or colour noise).
Figure: Box Figures/cone_ablation_exploration/blue_cone_ablation/second_on_peak_decay.png (+ .csv)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/cone_ablation_exploration/blue_cone_ablation")
NAS = Path("/mnt/mea_nas/Laura")
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
INC = [i for i, c in enumerate(CON) if c >= 50]
SCF_LED = {"460": 5, "500": 4, "535": 3}          # position in the scf (light on at 4i s)
RECS = {
    "03/12": dict(root=NAS / "zebrafish_03_12_2026/Phase_00", fs=20000, cst=[1, 8, 17, 27], scf=[0, 7, 16, 26],
                  win_c=(150, 260), win_s=(150, 260)),
    "22/07": dict(root=NAS / "zebrafish_22_07_2026/Phase_01", fs=10000, cst=[1, 5, 10, 13, 15, 19], scf=[0, 9, 16],
                  win_c=(230, 350), win_s=(200, 330)),
}
COL = {"03/12": "#444444", "22/07": "#9a9a9a"}
FAST = (20, 80)


def measure(rec, cells, kind):
    R = RECS[rec]
    st = Overview.Recording.load(R["root"] / "overview").stimulus_df
    t0, fs = st.begin_fr.min(), R["fs"]
    rows = []
    stims = R["cst"] if kind == "csteps" else R["scf"]
    per_rep = 10 if kind == "csteps" else 8
    events = [2 * i for i in INC] if kind == "csteps" else [4 * i for i in SCF_LED.values()]
    base = 0.2 if kind == "csteps" else 0.5
    win = R["win_c"] if kind == "csteps" else R["win_s"]
    for stim in stims:
        r = st.query(f"stimulus_index=={stim}").iloc[0]
        starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::per_rep][:int(r.nr_repeats)]
        span = 41 if kind == "csteps" else 33
        sp = pq.read_table(R["root"] / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * fs),
                                                                  ("times", "<", int(starts[-1] + span * fs)),
                                                                  ("cell_index", "in", list(cells))]).to_pandas()
        by_cell = {c: g.times.values for c, g in sp.groupby("cell_index")}
        for k, s in enumerate(starts):
            for c in cells:
                x = (by_cell.get(c, np.empty(0)) - s) / fs

                def change(a_ms, b_ms):
                    v = []
                    for ev in events:
                        n_win = ((x >= ev + a_ms / 1000) & (x < ev + b_ms / 1000)).sum() / ((b_ms - a_ms) / 1000)
                        n_base = ((x >= ev - base) & (x < ev)).sum() / base
                        v.append(n_win - n_base)
                    return np.mean(v)
                rows.append(dict(rec=rec, kind=kind, stim=stim, rep=k + 1, min=(s - t0) / fs / 60, cell=c,
                                 fast=change(*FAST), late=change(*win)))
    return pd.DataFrame(rows)


def noise_spans(rec):
    st = Overview.Recording.load(RECS[rec]["root"] / "overview").stimulus_df
    t0, fs = st.begin_fr.min(), RECS[rec]["fs"]
    sel = st[st.stimulus_name.str.contains("px", na=False)]
    return [((r.begin_fr - t0) / fs / 60, (r.end_fr - t0) / fs / 60) for r in sel.itertuples()]


def main():
    df = pd.read_csv(OUT / "rf_structure_ablation_ko_vs_wt.csv")
    D = []
    for rec in RECS:
        cells = df[(df.group == rec) & (df.polarity == "OFF") & (df.snr >= 20)].cell.astype(int).tolist()
        for kind in ("csteps", "scf"):
            D.append(measure(rec, cells, kind))
            print(rec, kind, "done")
    D = pd.concat(D)
    D.to_csv(OUT / "second_on_peak_decay.csv", index=False)
    fig, ax = plt.subplots(2, 3, figsize=(21, 9.5), gridspec_kw=dict(width_ratios=[1.6, 1.6, 1]))
    for i, rec in enumerate(RECS):
        R = RECS[rec]
        for j, kind in enumerate(("csteps", "scf")):
            a = ax[i, j]
            sub = D[(D.rec == rec) & (D.kind == kind)]
            g = sub.groupby(["stim", "rep"]).agg(min=("min", "first"), fast=("fast", "mean"), late=("late", "mean"),
                                                 fast_se=("fast", "sem"), late_se=("late", "sem")).reset_index()
            for (lo, hi) in noise_spans(rec):
                a.axvspan(lo, hi, color="#e8e8e8", zorder=0)
            a.errorbar(g["min"], g.fast, g.fast_se, fmt="o", color="#f2a900", ms=4, capsize=2,
                       label=f"fast ON ({FAST[0]}-{FAST[1]} ms)")
            win = R["win_c"] if kind == "csteps" else R["win_s"]
            a.errorbar(g["min"], g.late, g.late_se, fmt="s", color="#1f4e9c", ms=4, capsize=2,
                       label=f"second ON peak ({win[0]}-{win[1]} ms)")
            for stim, gg in g.groupby("stim"):
                a.plot(gg["min"], gg.fast, color="#f2a900", lw=1)
                a.plot(gg["min"], gg.late, color="#1f4e9c", lw=1)
            a.axhline(0, color="k", lw=0.6)
            a.set_xlabel("time in the recording (min)")
            a.set_ylabel("rate change (Hz)")
            what = "csteps +50..+100 %" if kind == "csteps" else "scf light on, 460 / 500 / 535 nm"
            a.set_title(f"{rec}: {what}, every repeat (n = {sub.cell.nunique()} cells)", fontsize=10.5, loc="left")
            a.legend(fontsize=8, loc="upper right")
        # right: zoom on the first two blocks, second peak as a fraction of fast ON
        a = ax[i, 2]
        for kind, mk, col in (("csteps", "s-", "#1f4e9c"), ("scf", "o-", "#2a9d8f")):
            sub = D[(D.rec == rec) & (D.kind == kind)]
            stims = (R["cst"] if kind == "csteps" else R["scf"])[:2]
            g = sub[sub.stim.isin(stims)].groupby(["stim", "rep"]).agg(min=("min", "first"), fast=("fast", "mean"),
                                                                     late=("late", "mean")).reset_index()
            for stim, gg in g.groupby("stim"):
                a.plot(gg["min"], gg.late / gg.fast, mk, color=col, ms=5, lw=1.2,
                       label=f"{kind}" if stim == stims[0] else None)
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("time in the recording (min)")
        a.set_ylabel("second peak / fast ON")
        a.set_title(f"{rec}: first two blocks, ratio per repeat", fontsize=10.5, loc="left")
        a.legend(fontsize=8)
    fig.text(0.01, 0.005, "Grey bands = noise stimuli. Each point = one repeat, mean over the same cells (white OFF-centre "
             "RFs, QI > 20, SNR >= 20) +- s.e.m.; lines join repeats of one block. 22/07: csteps at 4, 70 and 147 min come "
             "before any noise (scf, chirp and moving bars in between).", fontsize=9)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(OUT / "second_on_peak_decay.png", dpi=100)
    print("saved", OUT / "second_on_peak_decay.png")
    print(D.groupby(["rec", "kind", "stim", "rep"])[["min", "fast", "late"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
