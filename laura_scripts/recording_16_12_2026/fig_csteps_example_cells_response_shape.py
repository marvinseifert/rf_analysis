"""
16/12/2026 (17 Dec 2026, Laura): example cells - the SHAPE (time course) of the csteps OFF and ON response in every
presentation.
Per cell: OFF panel and ON panel; one trace per csteps presentation (time order, top = first), = firing rate around the
step averaged over the 9 OFF (or ON) steps 10-90 % (100 % left out) and the presentation's repeats; 10 ms bins, smoothed (Gaussian, sd 20 ms),
-0.3 .. 1.8 s from the step. Each trace divided by its own peak (shape only); number at the right = that peak (Hz).
Colour = group: start / after white noise / after colour noise (dark = black). Spikes from alldata.parquet; csteps
repeat starts = every 10th trigger (as fig_fff_tuning_all_blocks.py). Steps: level i starts at 2*i s; OFF = steps to
-X % (from +X %), ON = steps to +X % (from -(X+10) %; the +100 % step comes from before the stimulus).
Cells: spike amplitude stable (fig_unit_stability.py), csteps-responsive in >= 8 of 15 presentations, mean OFF and mean
|ON| response >= 2 Hz; earlier examples 219, 153, 21 kept if they qualify, the rest = strongest.
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_csteps_example_cells_response_shape.png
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
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
LEV = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
OFF_COLS = [f"step_{-l}" for l in LEV]
ON_COLS = [f"step_{l}" for l in LEV]
BLOCKS = [0, 2, 4, 7, 9, 11, 12, 13, 15, 22, 23, 24, 25, 27, 29]
GROUP = {**{b: "start" for b in (0, 2, 4)}, **{b: "after white noise" for b in (7, 9, 11, 12, 13, 15)},
         **{b: "after colour noise" for b in (22, 23, 24, 25, 27)}, 29: "dark"}
GROUP_C = {"start": "#555555", "after white noise": "#2580e0", "after colour noise": "#e08214", "dark": "black"}
EARLIER = [219, 153, 21]
N_CELLS = 6
BIN = 0.01
T0, T1 = -0.3, 1.8
SMOOTH_SD = 0.02
OVERLAY = False  # all-presentations overlay under each stack (added by mistake 17 Dec; Laura meant the 90 % figure)


def pick(d, stable):
    g = d.groupby("cell")
    nresp = d.groupby(["cell", "stim"]).resp.first().groupby("cell").sum()
    off = g[OFF_COLS].mean().mean(1)
    on = g[ON_COLS].mean().abs().mean(1)
    ok = [c for c in nresp.index if c in stable and nresp[c] >= 8 and off[c] >= 2 and on[c] >= 2]
    chosen = [c for c in EARLIER if c in ok]
    rest = pd.Series({c: min(off[c], on[c]) for c in ok if c not in chosen}).sort_values(ascending=False)
    chosen += list(rest.index[:N_CELLS - len(chosen)])
    print(f"{len(ok)} cells qualify; earlier examples kept: {[c for c in EARLIER if c in ok]}")
    return chosen


def step_psths(cells):
    """dict (cell, block, 'OFF'/'ON') -> smoothed rate (Hz) around the step, mean over steps and repeats."""
    st = Overview.Recording.load(F.ROOT / "overview").stimulus_df
    edges = np.arange(T0, T1 + BIN / 2, BIN)
    out = {}
    for b in BLOCKS:
        r = st.query(f"stimulus_index=={b}").iloc[0]
        starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
        sp = pq.read_table(F.ROOT / "alldata.parquet",
                           filters=[("times", ">=", int(starts[0]) - FS), ("times", "<", int(starts[-1] + 42 * FS)),
                                    ("cell_index", "in", [int(c) for c in cells])]).to_pandas()
        for c in cells:
            tt = sp.times.values[sp.cell_index.values == c]
            for pol, sign in (("OFF", -1), ("ON", 1)):
                h = np.zeros(len(edges) - 1)
                n = 0
                for s in starts:
                    rel = (tt - s) / FS
                    for i, cc in enumerate(CON):
                        if np.sign(cc) == sign and abs(cc) != 100:  # 100 % steps left out (Laura, 17 Dec)
                            h += np.histogram(rel - 2 * i, edges)[0]
                            n += 1
                out[(c, b, pol)] = gaussian_filter1d(h / n / BIN, SMOOTH_SD / BIN)
        print("block", b, flush=True)
    return edges[:-1] + BIN / 2, out


def main(scale="trace"):
    """scale "trace": each trace / its own peak (shape only). "cell": all traces of a cell (OFF and ON, every
    presentation) / the cell's single largest peak, so sizes are comparable within a cell (Laura, 17 Dec)."""
    D = pd.read_pickle(F.CACHE)
    d = D[(D.fam == "csteps") & D.stim.isin(BLOCKS)]
    cells = pick(d, stable_cells())
    tc, P = step_psths(cells)
    tmin = d.groupby("stim")["min"].first()
    fig = plt.figure(figsize=(20, 33 if OVERLAY else 25))
    tcm = plt.get_cmap("viridis")
    tnorm = plt.Normalize(tmin[BLOCKS].min(), tmin[BLOCKS].max())
    for k, c in enumerate(cells):
        r, q = divmod(k, 2)
        x0 = 0.13 + q * 0.46
        y0 = (0.73 - r * 0.31) if OVERLAY else (0.67 - r * 0.315)
        cell_max = max(P[(c, b, p_)].max() for b in BLOCKS for p_ in ("OFF", "ON"))
        for j, pol in enumerate(("OFF", "ON")):
            ax = fig.add_axes([x0 + j * 0.175, y0, 0.15, 0.20 if OVERLAY else 0.27])
            for i, b in enumerate(BLOCKS):
                y = P[(c, b, pol)]
                pk = y.max()
                off = len(BLOCKS) - 1 - i
                div = cell_max if scale == "cell" else (pk if pk > 0 else 1)
                ax.plot(tc, off + 0.9 * y / div, color=GROUP_C[GROUP[b]], lw=1.1)
                ax.text(T1 + 0.03, off + 0.3, f"{pk:.0f}", fontsize=6.5, color="#666666")
            ax.axvline(0, color="#999999", lw=0.8, ls="--")
            ax.set_xlim(T0, T1)
            ax.set_ylim(-0.2, len(BLOCKS))
            if OVERLAY:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(f"time from {pol} step (s)", fontsize=8)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_yticks(np.arange(len(BLOCKS))[::-1] + 0.3,
                              [F.block_label("csteps", b, tmin[b]) for b in BLOCKS], fontsize=6.8)
                for tl, b in zip(ax.get_yticklabels(), BLOCKS):
                    tl.set_color(GROUP_C[GROUP[b]])
            else:
                ax.set_yticks([])
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_title(f"{pol} steps", fontsize=9.5, color="#2580e0" if pol == "OFF" else "#b07800")
            # all presentations overlaid (each / own peak), colour = time in the recording (Laura, 17 Dec)
            if not OVERLAY:
                continue
            ax3 = fig.add_axes([x0 + j * 0.175, y0 - 0.075, 0.15, 0.065])
            for b in BLOCKS:
                y = P[(c, b, pol)]
                pk = y.max()
                ax3.plot(tc, y / (pk if pk > 0 else 1), color=tcm(tnorm(tmin[b])), lw=0.9, alpha=0.85)
            ax3.axvline(0, color="#999999", lw=0.8, ls="--")
            ax3.set_xlim(T0, T1)
            ax3.set_ylim(0, 1.05)
            ax3.set_xlabel(f"time from {pol} step (s)", fontsize=8)
            ax3.tick_params(labelsize=7)
            if j == 0:
                ax3.set_ylabel("all overlaid\n(/ own peak)", fontsize=7.5)
            ax3.spines[["top", "right"]].set_visible(False)
        fig.text(x0, y0 + (0.215 if OVERLAY else 0.285), f"cell {c}", fontsize=11.5, fontweight="bold")
        if scale == "cell":
            fig.text(x0 + 0.06, y0 + (0.215 if OVERLAY else 0.285),
                     f"same scale for OFF and ON: one row height = {cell_max:.0f} Hz", fontsize=8.5, color="#555555",
                     va="bottom")
    if OVERLAY:
        cax = fig.add_axes([0.55, 0.962, 0.2, 0.005])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=tcm, norm=tnorm), cax=cax, orientation="horizontal")
        cb.set_label("bottom panels: time of the presentation in the recording (min)", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)
    fig.text(0.05, 0.006, textwrap.fill(
        "Each trace = firing rate around the step, averaged over the 9 OFF (or ON) steps 10-90 % (100 % left out) and the presentation's repeats "
        "(10 ms bins, smoothed with a 20 ms Gaussian), " + ("all traces of a cell (OFF and ON, every presentation) on the "
        "SAME scale (divided by the cell's largest peak, given next to the cell name); number at the " if scale == "cell"
        else "divided by its own peak so only the shape is shown; number at the ") +
        "right = the peak in Hz. Top = first presentation. Colour: grey = start, blue = after white noise, orange = "
        "after colour noise, black = after 25 min dark; row label = what came just before. Dashed line = the step. OFF "
        "step to -X % comes from +X %; ON step to +X % from -(X+10) %." + (" Panel below each stack: all presentations "
        "overlaid (same traces, each / own peak), coloured by time (dark purple = first, yellow = last)." if OVERLAY else ""),
        230), fontsize=8.5)
    fig.suptitle("16/12/2026: example cells - time course of the csteps OFF and ON response in every presentation",
                 x=0.05, ha="left", fontsize=13)
    out = F.OUT / ("fig_csteps_example_cells_response_shape.png" if scale == "trace" else
                   "fig_csteps_example_cells_response_same_scale.png")
    fig.savefig(out, dpi=110)
    print(cells, "->", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "trace")
