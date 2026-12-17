"""
16/12/2026 (17 Dec 2026, Laura): scf response time course per colour, across presentations - where does a second ON
peak occur, and in which colours?
scf presentations: #1 start | #8, #14 after white noise | #26 after colour noise (+ grey) | #30 after 25 min dark;
5 repeats each, one repeat = 8 LEDs (660 ... 365 nm), each ON 2 s (light on from dark) then OFF 2 s.
Firing rate: 10 ms bins, Gaussian smoothing sd 20 ms. Spikes from alldata.parquet; repeat starts = every 8th trigger.

Figure 1 (fig_scf_example_cells_same_scale.png): example cells, full scf repeat (0-32 s) per presentation (mean over
  repeats); all traces of a cell on the SAME scale (divided by the cell's largest peak). LED ON periods shaded in the
  LED's colour. Cells: spike amplitude stable, scf-responsive in >= 3 of 5 presentations, mean OFF and |ON| >= 2 Hz;
  csteps example cells (219, 153, 181, 45, 269, 266) kept if they qualify, the rest = strongest.
Figure 2 (fig_scf_per_led_response_shape.png): per LED and polarity, time course 0-1.9 s after the step;
  heatmap = correlation between single-repeat traces of two presentations, mean over cells (boxed diagonal = repeats of
  the same presentation = best possible); below: mean trace per presentation (each cell / own peak). Cells per panel:
  stable, scf-responsive, mean response at that LED and polarity >= 2 Hz. Bottom row: ON response over time for every
  LED (rows) in each presentation (same cells as the ON panels) - a second ON peak shows as a second band.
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
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
BLOCKS = [1, 8, 14, 26, 30]
GROUP_C = {1: "#555555", 8: "#2580e0", 14: "#7fb3e6", 26: "#e08214", 30: "black"}
CSTEPS_EXAMPLES = [219, 153, 181, 45, 269, 266]
N_CELLS = 6
BIN, SMOOTH_SD, REP_S, STEP_T = 0.01, 0.02, 32.0, 1.9
NB = int(round(REP_S / BIN))
NS = int(round(STEP_T / BIN))
MIN_HZ = 2.0
SUMMARY_T = 1.0  # s shown in the bottom-row LED x time images


def load_psths(cells):
    """dict (cell, block) -> array repeats x NB (Hz, smoothed)."""
    st = Overview.Recording.load(F.ROOT / "overview").stimulus_df
    edges = np.arange(NB + 1) * BIN
    out = {}
    for b in BLOCKS:
        r = st.query(f"stimulus_index=={b}").iloc[0]
        starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::8][:int(r.nr_repeats)]
        sp = pq.read_table(F.ROOT / "alldata.parquet",
                           filters=[("times", ">=", int(starts[0])), ("times", "<", int(starts[-1] + REP_S * FS)),
                                    ("cell_index", "in", [int(c) for c in cells])]).to_pandas()
        for c in cells:
            tt = sp.times.values[sp.cell_index.values == c]
            out[(c, b)] = np.array([gaussian_filter1d(np.histogram((tt - s) / FS, edges)[0] / BIN, SMOOTH_SD / BIN)
                                    for s in starts], dtype=np.float32)
        print("block", b, flush=True)
    return out


def step_slice(i, pol):
    t0 = 4 * i + (0 if pol == "ON" else 2)
    a = int(round(t0 / BIN))
    return slice(a, a + NS)


def similarity(P, cells, i, pol):
    n = len(BLOCKS)
    acc, cnt = np.zeros((n, n)), np.zeros((n, n))
    sl = step_slice(i, pol)
    for c in cells:
        X, lab = [], []
        for k, b in enumerate(BLOCKS):
            for row in P[(c, b)][:, sl]:
                if row.std() > 0:
                    X.append(row)
                    lab.append(k)
        if len(X) < 4:
            continue
        R = np.corrcoef(np.array(X))
        lab = np.array(lab)
        for a in range(n):
            for b in range(a, n):
                v = [R[x, y] for x in np.where(lab == a)[0] for y in np.where(lab == b)[0] if x != y]
                if v:
                    acc[a, b] += np.mean(v)
                    cnt[a, b] += 1
                    if a != b:
                        acc[b, a] += np.mean(v)
                        cnt[b, a] += 1
    return acc / np.where(cnt > 0, cnt, np.nan)


def mean_norm_trace(P, cells, b, sl):
    rows = []
    for c in cells:
        m = P[(c, b)][:, sl].mean(0)
        if m.max() > 0:
            rows.append(m / m.max())
    return np.mean(rows, 0) if rows else np.full(sl.stop - sl.start, np.nan)


def pick_examples(d, stable):
    on_cols, off_cols = [f"on_{w}" for w in WL], [f"off_{w}" for w in WL]
    nresp = d.groupby(["cell", "stim"]).resp.first().groupby("cell").sum()
    off = d.groupby("cell")[off_cols].mean().mean(1)
    on = d.groupby("cell")[on_cols].mean().abs().mean(1)
    ok = [c for c in nresp.index if c in stable and nresp[c] >= 3 and off[c] >= MIN_HZ and on[c] >= MIN_HZ]
    chosen = [c for c in CSTEPS_EXAMPLES if c in ok]
    rest = pd.Series({c: min(off[c], on[c]) for c in ok if c not in chosen}).sort_values(ascending=False)
    chosen += list(rest.index[:N_CELLS - len(chosen)])
    print(f"{len(ok)} cells qualify; csteps examples kept: {[c for c in CSTEPS_EXAMPLES if c in ok]}")
    return chosen


def fig_examples(P, cells, tmin):
    fig = plt.figure(figsize=(20, 34))
    tt = np.arange(NB) * BIN + BIN / 2
    for k, c in enumerate(cells):
        x0, y0 = 0.17, 0.82 - k * 0.153
        ax = fig.add_axes([x0, y0, 0.76, 0.12])
        mx = max(P[(c, b)].mean(0).max() for b in BLOCKS)
        for i, col in enumerate(WL_COLOUR):
            ax.axvspan(4 * i, 4 * i + 2, color=col, alpha=0.13, lw=0)
            ax.text(4 * i + 1, len(BLOCKS) + 0.05, f"{WL[i]}", ha="center", fontsize=7.5, color=col)
        for j, b in enumerate(BLOCKS):
            y = P[(c, b)].mean(0)
            off = len(BLOCKS) - 1 - j
            ax.plot(tt, off + 0.92 * y / mx, color=GROUP_C[b], lw=0.9)
            ax.text(REP_S + 0.2, off + 0.3, f"{y.max():.0f}", fontsize=7, color="#666666")
        ax.set_xlim(0, REP_S)
        ax.set_ylim(-0.1, len(BLOCKS) + 0.3)
        ax.set_yticks(np.arange(len(BLOCKS))[::-1] + 0.3, [F.block_label("scf", b, tmin[b]) for b in BLOCKS],
                      fontsize=7)
        for tl, b in zip(ax.get_yticklabels(), BLOCKS):
            tl.set_color(GROUP_C[b])
        ax.set_xticks(np.arange(0, 33, 2))
        ax.tick_params(labelsize=7)
        ax.set_xlabel("time in scf repeat (s); shaded = LED on, white = LED off", fontsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(f"cell {c}   (same scale for all traces: one row height = {mx:.0f} Hz)", loc="left",
                     fontsize=10.5, pad=14)
    fig.text(0.05, 0.004, textwrap.fill(
        "Each trace = firing rate over one scf repeat (8 LEDs in order, each 2 s on then 2 s off), mean over the "
        "presentation's 5 repeats (10 ms bins, 20 ms smoothing); all traces of a cell on the SAME scale (its largest "
        "peak = one row height, given in the title); number at the right = the trace's own peak (Hz). Colour: grey = "
        "start, blue = after white noise, light blue = after 5 min grey, orange = after colour noise, black = after 25 "
        "min dark; row label = what came just before (scf always follows a csteps x2).", 220), fontsize=8.5)
    fig.suptitle("16/12/2026: example cells - scf responses per colour across presentations (same scale within a cell)",
                 x=0.05, ha="left", fontsize=13)
    out = F.OUT / "fig_scf_example_cells_same_scale.png"
    fig.savefig(out, dpi=110)
    print("->", out)


def fig_per_led(P, d, stable, tmin):
    resp = set(d[d.resp].cell.unique())
    fig = plt.figure(figsize=(27, 26))
    ts = np.arange(NS) * BIN + BIN / 2
    on_cells = {}
    rows_y = {"OFF": (0.775, 0.655), "ON": (0.505, 0.385)}
    for pol in ("OFF", "ON"):
        hy, ty = rows_y[pol]
        for i, w in enumerate(WL):
            strength = d.groupby("cell")[f"{pol.lower()}_{w}"].mean()
            cells = sorted(resp & stable & set(strength.index[strength >= MIN_HZ]))
            if pol == "ON":
                on_cells[w] = cells
            x0 = 0.11 + i * 0.111
            ax = fig.add_axes([x0, hy, 0.088, 0.095])
            if len(cells) >= 5:
                S = similarity(P, cells, i, pol)
                vmax = 0.45
                ax.imshow(S, cmap="Blues", vmin=0, vmax=vmax)
                for a in range(len(BLOCKS)):
                    for b in range(len(BLOCKS)):
                        if np.isfinite(S[a, b]):
                            ax.text(b, a, f"{S[a, b]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=7,
                                    color="white" if S[a, b] > 0.7 * vmax else "black",
                                    fontweight="bold" if a == b else None)
                    ax.add_patch(plt.Rectangle((a - 0.5, a - 0.5), 1, 1, fill=False, ec="black", lw=1))
            labs = [f"#{b}" for b in BLOCKS]
            ax.set_xticks(range(len(BLOCKS)), labs, fontsize=7)
            ax.set_yticks(range(len(BLOCKS)), [F.block_label("scf", b, tmin[b]) for b in BLOCKS] if i == 0 else labs,
                          fontsize=6.5 if i == 0 else 7)
            for lab_set in (ax.get_xticklabels(), ax.get_yticklabels()):
                for tl, b in zip(lab_set, BLOCKS):
                    tl.set_color(GROUP_C[b])
            ax.set_title(f"{w} nm {pol} (n = {len(cells)})", fontsize=9.5, color=WL_COLOUR[i])
            # mean trace per presentation
            ax2 = fig.add_axes([x0, ty, 0.088, 0.085])
            if len(cells) >= 5:
                for b in BLOCKS:
                    ax2.plot(ts, mean_norm_trace(P, cells, b, step_slice(i, pol)), color=GROUP_C[b], lw=1.1,
                             label=f"#{b} {tmin[b]:.0f} min")
            ax2.set_xlim(0, STEP_T)
            ax2.set_ylim(0, 1)
            ax2.tick_params(labelsize=7)
            ax2.set_xlabel(f"time from {pol} step (s)", fontsize=7.5)
            if i == 0:
                ax2.set_ylabel("firing / cell's peak\n(mean over cells)", fontsize=7.5)
                if pol == "OFF":
                    ax2.legend(frameon=False, fontsize=6.5, loc="upper right")
            ax2.spines[["top", "right"]].set_visible(False)
        fig.text(0.005, hy + 0.05, pol, fontsize=14, fontweight="bold", rotation=90, va="center",
                 color="#2580e0" if pol == "OFF" else "#b07800")
    # bottom row: ON response over time for every LED, one image per presentation
    ns = int(round(SUMMARY_T / BIN))
    for k, b in enumerate(BLOCKS):
        ax = fig.add_axes([0.11 + k * 0.178, 0.08, 0.14, 0.21])
        img = np.array([mean_norm_trace(P, on_cells[w], b, slice(step_slice(i, "ON").start,
                                                                  step_slice(i, "ON").start + ns))
                        if len(on_cells[w]) >= 5 else np.full(ns, np.nan) for i, w in enumerate(WL)])
        ax.imshow(img, aspect="auto", cmap="viridis", vmin=0, vmax=0.8, extent=(0, SUMMARY_T, len(WL) - 0.5, -0.5),
                  interpolation="nearest")
        ax.set_yticks(range(len(WL)), [f"{w}" for w in WL], fontsize=8)
        for tl, col in zip(ax.get_yticklabels(), WL_COLOUR):
            tl.set_color(col)
        ax.set_xlabel("time from ON step (s)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.set_title(f"{'#'}{b} {tmin[b]:.0f} min\n{F.DESC['scf'][b]}", fontsize=9, color=GROUP_C[b])
        if k == 0:
            ax.set_ylabel("LED (nm)", fontsize=9)
    fig.text(0.05, 0.315, "ON response over time for every LED in each presentation (mean over cells of firing / cell's "
             "peak; same cells as the ON panels above): a second ON peak shows as a second bright band",
             fontsize=11, fontweight="bold")
    fig.text(0.05, 0.008, textwrap.fill(
        "Heatmaps: correlation between the firing-rate time course after that LED's step (0-1.9 s, 10 ms bins, 20 ms "
        "smoothing) in single repeats of two presentations, mean over cells (shape only, not size); boxed diagonal = "
        "repeats of the same presentation = best possible match. Traces below: mean over cells of each cell's trace / "
        "its own peak, per presentation. Cells per panel: spike amplitude stable, scf-responsive, mean response at that "
        "LED and polarity >= 2 Hz (n in the title). ON = light on from dark; OFF = light off after 2 s on.", 260),
        fontsize=8.5)
    fig.suptitle("16/12/2026: scf response time course per colour across presentations (#1 start, #8/#14 after white "
                 "noise, #26 after colour noise, #30 after 25 min dark)", x=0.05, ha="left", fontsize=13)
    out = F.OUT / "fig_scf_per_led_response_shape.png"
    fig.savefig(out, dpi=110)
    print("->", out)


def main():
    D = pd.read_pickle(F.CACHE)
    d = D[(D.fam == "scf") & D.stim.isin(BLOCKS)]
    stable = stable_cells()
    tmin = d.groupby("stim")["min"].first()
    examples = pick_examples(d, stable)
    resp = set(d[d.resp].cell.unique())
    need = set(examples) | (resp & stable)
    P = load_psths(sorted(need))
    fig_examples(P, examples, tmin)
    fig_per_led(P, d, stable, tmin)


if __name__ == "__main__":
    main()
