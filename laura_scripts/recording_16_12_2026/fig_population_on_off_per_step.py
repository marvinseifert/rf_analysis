"""
16/12/2026 (17 Dec 2026, Laura): population average response to the ON and OFF step at every step, for every
presentation - one figure for csteps, one for scf.
Rows = presentations (time order; label = what came just before), columns = steps:
  csteps: level X = ON step to +X % (from -(X+10) %; 100 %: from before the stimulus) then 2 s later OFF step to -X %
          (from +X %). Shading: grey = OFF (light down) period, white = ON period.
  scf:    LED = light on from dark (0-2 s, shaded in the LED colour) then light off (2-4 s).
Each panel = population mean firing rate (Hz), -0.3 .. 4 s from the ON step: spikes of all cells summed, / (cells x
repeats x bin); 10 ms bins, Gaussian smoothing sd 20 ms. Same y scale in a whole figure.
Cells: responsive to that stimulus in >= 1 presentation and spike amplitude stable (fig_unit_stability.py).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_population_on_off_per_step_<csteps|scf>.png
"""
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent))
import fig_tuning_shape_similarity as F  # noqa: E402
from fig_tuning_shape_similarity_on_off import stable_cells  # noqa: E402

FS = 20000
BIN, SMOOTH_SD, PRE, POST = 0.01, 0.02, 0.3, 4.0
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
LEV = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
STIM = {"csteps": dict(blocks=[0, 2, 4, 7, 9, 11, 12, 13, 15, 22, 23, 24, 25, 27, 29], dur=40.0, tpr=10,
                       steps=[(f"{l} %", 2 * CON.index(l)) for l in LEV]),
        "scf": dict(blocks=[1, 8, 14, 26, 30], dur=32.0, tpr=8, steps=[(f"{w} nm", 4 * i) for i, w in enumerate(WL)])}
GROUP_C = {**{b: "#555555" for b in (0, 2, 4, 1)}, **{b: "#2580e0" for b in (7, 9, 11, 12, 13, 15, 8, 14)},
           **{b: "#e08214" for b in (22, 23, 24, 25, 27, 26)}, 29: "black", 30: "black"}


def population_psth(st, b, cells, dur, tpr):
    r = st.query(f"stimulus_index=={b}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::tpr][:int(r.nr_repeats)]
    sp = pq.read_table(F.ROOT / "alldata.parquet",
                       filters=[("times", ">=", int(starts[0]) - FS), ("times", "<", int(starts[-1] + (dur + 1) * FS)),
                                ("cell_index", "in", [int(c) for c in cells])]).to_pandas()
    edges = np.arange(-PRE, dur + BIN / 2, BIN)
    h = np.zeros(len(edges) - 1)
    for s in starts:
        h += np.histogram((sp.times.values - s) / FS, edges)[0]
    return edges[:-1] + BIN / 2, gaussian_filter1d(h / (len(cells) * len(starts) * BIN), SMOOTH_SD / BIN)


def figure(fam, st, D, stable):
    cfg = STIM[fam]
    d = D[(D.fam == fam) & D.stim.isin(cfg["blocks"])]
    cells = sorted(set(d[d.resp].cell.unique()) & stable)
    tmin = d.groupby("stim")["min"].first()
    traces = {}
    for b in cfg["blocks"]:
        t, y = population_psth(st, b, cells, cfg["dur"], cfg["tpr"])
        traces[b] = (t, y)
        print(fam, "block", b, flush=True)
    seg = int(round((PRE + POST) / BIN))
    ymax = 0
    cut = {}
    for b, (t, y) in traces.items():
        for name, t_on in cfg["steps"]:
            a = int(round((t_on - (-PRE) - PRE) / BIN))  # index of t_on - PRE
            v = y[a:a + seg]
            cut[(b, name)] = v
            ymax = max(ymax, v.max())
    tt = np.arange(seg) * BIN - PRE + BIN / 2
    nr, nc = len(cfg["blocks"]), len(cfg["steps"])
    fig = plt.figure(figsize=(2.05 * nc + 4, 1.25 * nr + 2.6))
    L, R, B, T = 0.2 if fam == "csteps" else 0.16, 0.985, 0.08, 0.9
    w, h = (R - L) / nc, (T - B) / nr
    for i, b in enumerate(cfg["blocks"]):
        for j, (name, _) in enumerate(cfg["steps"]):
            ax = fig.add_axes([L + j * w + 0.004, T - (i + 1) * h + 0.006, w - 0.008, h - 0.012])
            if fam == "csteps":
                ax.axvspan(2, POST, color="#d0d0d0", alpha=0.6, lw=0)
            else:
                ax.axvspan(0, 2, color=WL_COLOUR[j], alpha=0.15, lw=0)
            ax.plot(tt, cut[(b, name)], color=GROUP_C[b], lw=1)
            ax.set_xlim(-PRE, POST)
            ax.set_ylim(0, ymax * 1.05)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=6.5)
            if i < nr - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time from ON step (s)", fontsize=7.5)
            if j > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(F.block_label(fam, b, tmin[b]), fontsize=7.5, rotation=0, ha="right", va="center",
                              color=GROUP_C[b])
            if i == 0:
                title = (f"+{name} then -{name}" if fam == "csteps" else name)
                ax.set_title(title, fontsize=9.5, color=WL_COLOUR[j] if fam == "scf" else "black")
    fig.text(L, T + 0.035 if fam == "scf" else T + 0.025,
             f"population mean firing rate (Hz), n = {len(cells)} cells; same y axis in all panels (0-{ymax * 1.05:.0f} Hz)",
             fontsize=10)
    foot = ("csteps: each panel = ON step to +X % (from -(X+10) %; the 100 % ON step comes from before the stimulus) at 0 s, "
            "then OFF step to -X % (from +X %) at 2 s; grey = OFF period, white = ON period." if fam == "csteps" else
            "scf: each panel = light on from dark at 0 s (shaded in the LED colour) then light off at 2 s.")
    fig.text(0.02, 0.012, textwrap.fill(
        foot + " Population mean = spikes of all responsive, amplitude-stable cells summed / (cells x repeats x bin), "
        "10 ms bins, 20 ms smoothing. Colour: grey = start, blue = after white noise, orange = after colour noise, "
        "black = after 25 min dark; row label = what came just before.", 200), fontsize=8.5)
    fig.suptitle(f"16/12/2026: {fam} - population ON and OFF response at every step, every presentation", x=0.02,
                 ha="left", fontsize=13)
    out = F.OUT / f"fig_population_on_off_per_step_{fam}.png"
    fig.savefig(out, dpi=110)
    print(fam, len(cells), "cells ->", out)


def step_cuts(fam, st, D, stable):
    """dict block -> dict step name -> population mean trace (-PRE .. POST from the ON step); plus n cells, tmin."""
    cfg = STIM[fam]
    d = D[(D.fam == fam) & D.stim.isin(cfg["blocks"])]
    cells = sorted(set(d[d.resp].cell.unique()) & stable)
    seg = int(round((PRE + POST) / BIN))
    out = {}
    for b in cfg["blocks"]:
        _, y = population_psth(st, b, cells, cfg["dur"], cfg["tpr"])
        out[b] = {name: y[int(round(t_on / BIN)):int(round(t_on / BIN)) + seg] for name, t_on in cfg["steps"]}
        print(fam, "block", b, flush=True)
    return out, len(cells), d.groupby("stim")["min"].first()


def figure_combined(st, D, stable):
    """Laura 17 Dec: column 1 csteps, column 2 scf; rows = presentations in time order (blank where the other stimulus
    ran); each panel = every step's ON-then-OFF response (mean over cells) overlaid."""
    cuts, ncell, tmin = {}, {}, {}
    for fam in ("csteps", "scf"):
        cuts[fam], ncell[fam], tmin[fam] = step_cuts(fam, st, D, stable)
    rows = sorted([(tmin[f][b], f, b) for f in ("csteps", "scf") for b in STIM[f]["blocks"]])
    ymax = {f: max(v.max() for c in cuts[f].values() for v in c.values()) * 1.05 for f in cuts}
    lev_cols = {f"{l} %": plt.get_cmap("Greys")(0.3 + 0.7 * (l - 10) / 90) for l in LEV}
    led_cols = {f"{w} nm": c for w, c in zip(WL, WL_COLOUR)}
    seg = int(round((PRE + POST) / BIN))
    tt = np.arange(seg) * BIN - PRE + BIN / 2
    nr = len(rows)
    fig = plt.figure(figsize=(17, 1.55 * nr + 3))
    T, B = 0.925, 0.035
    h = (T - B) / nr
    X = {"csteps": 0.24, "scf": 0.62}
    W = 0.33
    for i, (tm, fam, b) in enumerate(rows):
        ax = fig.add_axes([X[fam], T - (i + 1) * h + 0.003, W, h - 0.008])
        if fam == "csteps":
            ax.axvspan(2, POST, color="#d0d0d0", alpha=0.6, lw=0)
            for name, v in cuts[fam][b].items():
                ax.plot(tt, v, color=lev_cols[name], lw=1.1, label=f"{name.split()[0]} %")
        else:
            ax.axvspan(0, 2, color="#fff3c4", alpha=0.7, lw=0)
            for name, v in cuts[fam][b].items():
                ax.plot(tt, v, color=led_cols[name], lw=1.1, label=name)
        ax.set_xlim(-PRE, POST)
        ax.set_ylim(0, ymax[fam])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.text(-0.07, 0.5, F.block_label(fam, b, tmin[fam][b]) if fam == "scf" else F.block_label(fam, b, tmin[fam][b]),
                transform=ax.transAxes, ha="right", va="center", fontsize=8, color=GROUP_C[b])
        ax.set_xticks(np.arange(0, 4.1, 0.5))
        ax.set_xlabel("time from ON step (s)" if i == nr - 1 or not any(r[1] == fam for r in rows[i + 1:]) else "",
                      fontsize=7.5)
    for fam in ("csteps", "scf"):
        first = next(i for i, r in enumerate(rows) if r[1] == fam)
        ax = fig.axes[first]
        ax.legend(frameon=False, fontsize=6.8, ncol=5 if fam == "csteps" else 4, loc="lower left",
                  bbox_to_anchor=(0, 1.02), title=("csteps: level (ON step to +X %, then OFF step to -X % at 2 s)"
                                                    if fam == "csteps" else "scf: LED (light on at 0 s, off at 2 s)"),
                  title_fontsize=8)
        fig.text(X[fam], T + 0.028, f"{fam}\npopulation mean firing rate (Hz), n = {ncell[fam]} cells, same y axis "
                 "down the column",
                 fontsize=10)
    fig.text(0.02, 0.006, textwrap.fill(
        "Rows = every csteps and scf presentation in time order (blank panel = the other stimulus was running); label = "
        "time and what came just before. Each panel = population mean firing rate around each step, all steps overlaid "
        "(not averaged): csteps - one trace per level, ON step to +X % at 0 s (from -(X+10) %; 100 %: from before the "
        "stimulus), OFF step to -X % at 2 s (grey = OFF period); scf - one trace per LED, light on from dark at 0 s "
        "(yellow shading), off at 2 s. Spikes of all responsive, amplitude-stable cells summed / (cells x repeats x bin), "
        "10 ms bins, 20 ms smoothing.", 210), fontsize=8.5)
    fig.suptitle("16/12/2026: csteps and scf population ON and OFF responses, every step overlaid, every presentation",
                 x=0.02, y=0.995, ha="left", fontsize=13)
    out = F.OUT / "fig_population_on_off_steps_overlaid.png"
    fig.savefig(out, dpi=110)
    print("->", out)


def main():
    D = pd.read_pickle(F.CACHE)
    st = Overview.Recording.load(F.ROOT / "overview").stimulus_df
    stable = stable_cells()
    if len(sys.argv) > 1 and sys.argv[1] == "grid":
        for fam in ("csteps", "scf"):
            figure(fam, st, D, stable)
    else:
        figure_combined(st, D, stable)


if __name__ == "__main__":
    main()
