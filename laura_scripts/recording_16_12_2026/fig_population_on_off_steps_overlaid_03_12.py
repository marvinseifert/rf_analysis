"""
03/12/2026 version of fig_population_on_off_steps_overlaid.png (16/12 recording), for comparison of the second ON peak
(17 Dec 2026, Laura).
Column 1 csteps, column 2 scf; rows = every presentation in recording-time order (blank where the other stimulus ran);
each panel = every step overlaid (csteps: one trace per level, ON step to +X % at 0 s, OFF step to -X % at 2 s;
scf: one trace per LED, light on from dark at 0 s, off at 2 s); population mean firing rate (Hz) = spikes of all
selected cells summed / (cells x repeats x bin), 10 ms bins, Gaussian smoothing sd 20 ms; same y axis down a column.
03/12 presentations (overview index; what came before, from stimuli.txt):
  scf #0 / csteps #1 (0 / 4 min): start, after 30 min settling
  scf #7 / csteps #8 (92 / 95 min): after 60 min 32px white noise (A, B, C)
  scf #16 / csteps #17 (230 / 232 min): after 30 min ternary noise + 80 min colour noise (A-D)
  scf #26 / csteps #27 (406 / 409 min): after 4px 660 nm noise + 660 nm bars (+ csteps 500 nm, #24, left out)
In 03/12 the scf comes FIRST in each block (in 16/12 the csteps came first).
Cells: same selection as 16/12 - responsive (repeat reliability p < 0.01 vs circular shifts, >= 20 spikes) in >= 1
presentation of that stimulus, and spike amplitude stable (spyking-circus alldata.result.hdf5, unmerged, alphabetical
temp_ keys = parquet cell_index; median amplitude within 20 % of the start window in every later window).
Cache (responsiveness): Phase_00/fff_resp_cache_17dec.pkl (new file).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_population_on_off_steps_overlaid_03_12.png
"""
import textwrap
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview
from scipy.ndimage import gaussian_filter1d

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
RESP_CACHE = ROOT / "fff_resp_cache_17dec.pkl"
FS = 20000
BIN, SMOOTH_SD, PRE, POST = 0.01, 0.02, 0.3, 4.0
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
LEV = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
STIM = {"csteps": dict(blocks=[1, 8, 17, 27], dur=40.0, tpr=10, steps=[(f"{l} %", 2 * CON.index(l)) for l in LEV]),
        "scf": dict(blocks=[0, 7, 16, 26], dur=32.0, tpr=8, steps=[(f"{w} nm", 4 * i) for i, w in enumerate(WL)])}
DESC = {0: "start (after 30 min settling)", 1: "after scf (start)",
        7: "after 60 min white noise", 8: "after scf (post white noise)",
        16: "after ternary + 80 min colour noise", 17: "after scf (post colour noise)",
        26: "after 660 nm noise + 660 nm bars", 27: "after scf (post 660 nm noise)"}
GROUP_C = {0: "#555555", 1: "#555555", 7: "#2580e0", 8: "#2580e0", 16: "#e08214", 17: "#e08214",
           26: "#8c6d31", 27: "#8c6d31"}
AMP_WINDOWS = [(0, 9), (92, 99), (229, 237), (406, 414)]  # min; first = start reference
rng = np.random.default_rng(0)


def mean_pair_r(m):
    m = m - m.mean(1, keepdims=True)
    s = np.linalg.norm(m, axis=1)
    if (s == 0).any():
        return np.nan
    c = (m @ m.T) / np.outer(s, s)
    return c[np.triu_indices(len(m), 1)].mean()


def starts_of(st, b, tpr):
    r = st.query(f"stimulus_index=={b}").iloc[0]
    return (r.begin_fr + np.asarray(r.trigger_fr_relative))[::tpr][:int(r.nr_repeats)]


def responsive(st):
    """Same test as fig_fff_tuning_all_blocks.py: per cell and presentation, repeat reliability vs circular shifts."""
    if RESP_CACHE.exists():
        return pd.read_pickle(RESP_CACHE)
    rows = []
    for fam, cfg in STIM.items():
        edges = np.arange(0, cfg["dur"] + 0.05, 0.1)
        for b in cfg["blocks"]:
            starts = starts_of(st, b, cfg["tpr"])
            sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0])),
                                                                 ("times", "<", int(starts[-1] + cfg["dur"] * FS))]
                               ).to_pandas()
            for c, g in sp.groupby("cell_index"):
                m = np.array([np.histogram((g.times.values - s) / FS, edges)[0] for s in starts], float)
                n = int(m.sum())
                rr = mean_pair_r(m) if n >= 20 else np.nan
                p = np.nan
                if np.isfinite(rr):
                    null = [mean_pair_r(np.array([np.roll(q, rng.integers(len(q))) for q in m])) for _ in range(200)]
                    p = (1 + np.sum(np.array(null) >= rr)) / 201
                rows.append(dict(fam=fam, stim=b, cell=c, resp=bool(p < 0.01 and n >= 20)))
            print("responsiveness", fam, b, flush=True)
    R = pd.DataFrame(rows)
    R.to_pickle(RESP_CACHE)
    return R


def stable_cells():
    with h5py.File(ROOT / "alldata.result.hdf5", "r") as f:
        keys = sorted(f["spiketimes"].keys())
        ok = set()
        for i, k in enumerate(keys):
            t = f["spiketimes"][k][()].ravel() / FS / 60
            a = f["amplitudes"][k][()]
            a = a[:, 0] if a.ndim == 2 else a.ravel()
            meds = []
            for t0, t1 in AMP_WINDOWS:
                sel = (t >= t0) & (t < t1)
                meds.append(np.median(a[sel]) if sel.sum() >= 50 else np.nan)
            if np.all(np.isfinite(meds)) and all(abs(m / meds[0] - 1) <= 0.2 for m in meds[1:]):
                ok.add(i)
    return ok


def population_cuts(st, fam, cells):
    cfg = STIM[fam]
    seg = int(round((PRE + POST) / BIN))
    out = {}
    for b in cfg["blocks"]:
        starts = starts_of(st, b, cfg["tpr"])
        sp = pq.read_table(ROOT / "alldata.parquet",
                           filters=[("times", ">=", int(starts[0]) - FS),
                                    ("times", "<", int(starts[-1] + (cfg["dur"] + 1) * FS)),
                                    ("cell_index", "in", [int(c) for c in cells])]).to_pandas()
        edges = np.arange(-PRE, cfg["dur"] + BIN / 2, BIN)
        h = np.zeros(len(edges) - 1)
        for s in starts:
            h += np.histogram((sp.times.values - s) / FS, edges)[0]
        y = gaussian_filter1d(h / (len(cells) * len(starts) * BIN), SMOOTH_SD / BIN)
        out[b] = {name: y[int(round(t_on / BIN)):int(round(t_on / BIN)) + seg] for name, t_on in cfg["steps"]}
        print(fam, "block", b, flush=True)
    return out


def main():
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    tmin = st.set_index("stimulus_index").begin_fr / FS / 60
    R = responsive(st)
    stable = stable_cells()
    cuts, ncell = {}, {}
    for fam in STIM:
        cells = sorted(set(R[(R.fam == fam) & R.resp].cell) & stable)
        ncell[fam] = len(cells)
        cuts[fam] = population_cuts(st, fam, cells)
    print("cells:", ncell, "| amplitude-stable:", len(stable))
    rows = sorted([(tmin[b], f, b) for f in STIM for b in STIM[f]["blocks"]])
    ymax = {f: max(v.max() for c in cuts[f].values() for v in c.values()) * 1.05 for f in cuts}
    lev_cols = {f"{l} %": plt.get_cmap("Greys")(0.3 + 0.7 * (l - 10) / 90) for l in LEV}
    led_cols = {f"{w} nm": c for w, c in zip(WL, WL_COLOUR)}
    seg = int(round((PRE + POST) / BIN))
    tt = np.arange(seg) * BIN - PRE + BIN / 2
    nr = len(rows)
    fig = plt.figure(figsize=(17, 1.7 * nr + 3.5))
    T, B = 0.88, 0.06
    h = (T - B) / nr
    X = {"csteps": 0.24, "scf": 0.62}
    W = 0.33
    axes = {}
    for i, (tm, fam, b) in enumerate(rows):
        ax = fig.add_axes([X[fam], T - (i + 1) * h + 0.004, W, h - 0.012])
        axes.setdefault(fam, ax)
        if fam == "csteps":
            ax.axvspan(2, POST, color="#d0d0d0", alpha=0.6, lw=0)
            for name, v in cuts[fam][b].items():
                ax.plot(tt, v, color=lev_cols[name], lw=1.1, label=name)
        else:
            ax.axvspan(0, 2, color="#fff3c4", alpha=0.7, lw=0)
            for name, v in cuts[fam][b].items():
                ax.plot(tt, v, color=led_cols[name], lw=1.1, label=name)
        ax.set_xlim(-PRE, POST)
        ax.set_ylim(0, ymax[fam])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.set_xticks(np.arange(0, 4.1, 0.5))
        ax.text(-0.07, 0.5, f"#{b} {tm:.0f} min - {DESC[b]}", transform=ax.transAxes, ha="right", va="center",
                fontsize=8, color=GROUP_C[b])
        if not any(r[1] == fam for r in rows[i + 1:]):
            ax.set_xlabel("time from ON step (s)", fontsize=7.5)
    for fam, ax in axes.items():
        ax.legend(frameon=False, fontsize=6.8, ncol=5 if fam == "csteps" else 4, loc="lower left",
                  bbox_to_anchor=(0, 1.02), title=("csteps: level (ON step to +X %, then OFF step to -X % at 2 s)"
                                                    if fam == "csteps" else "scf: LED (light on at 0 s, off at 2 s)"),
                  title_fontsize=8)
        fig.text(X[fam], T + 0.065, f"{fam}\npopulation mean firing rate (Hz), n = {ncell[fam]} cells, same y axis "
                 "down the column", fontsize=10)
    fig.text(0.02, 0.008, textwrap.fill(
        "Rows = every csteps and scf presentation in time order (blank panel = the other stimulus was running); label = "
        "time and what came just before. Each panel = population mean firing rate around each step, all steps overlaid "
        "(not averaged): csteps - one trace per level, ON step to +X % at 0 s (from -(X+10) %; 100 %: from before the "
        "stimulus), OFF step to -X % at 2 s (grey = OFF period); scf - one trace per LED, light on from dark at 0 s "
        "(yellow), off at 2 s. Cells: responsive and spike amplitude stable (same selection as the 16/12 figure). In "
        "03/12 the scf came first in each block; 16/12 had csteps first. LED powers 5 nW each (stimuli.txt).", 210),
        fontsize=8.5)
    fig.suptitle("03/12/2026: csteps and scf population ON and OFF responses, every step overlaid, every presentation "
                 "(compare 16/12)", x=0.02, y=0.995, ha="left", fontsize=13)
    out = OUT / "fig_population_on_off_steps_overlaid_03_12.png"
    fig.savefig(out, dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
