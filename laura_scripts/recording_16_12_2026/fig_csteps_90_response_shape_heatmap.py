"""
16/12/2026 (17 Dec 2026, Laura): does the TIME COURSE (shape) of the response to one csteps step change between
presentations? Step: 90 % (OFF = step to -90 % from +90 %; ON = step to +90 % from -100 %).
Per cell and repeat: firing rate 0-1.9 s after the step (10 ms bins, Gaussian smoothing sd 20 ms). Similarity of two
presentations = correlation between single-repeat traces (shape only: size and baseline do not count), averaged over
repeat pairs, then over cells. Boxed diagonal = two repeats of the SAME presentation = best match possible given noise.
Below each heatmap: mean trace per group (each cell's trace divided by its peak, then averaged).
Cells: spike amplitude stable (fig_unit_stability.py), csteps-responsive, mean response to that 90 % step >= 2 Hz
(cache of fig_fff_tuning_all_blocks.py, all presentations).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_csteps_90_response_shape_heatmap.png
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
LEVEL = 90
BLOCKS = [0, 2, 4, 7, 9, 11, 12, 13, 15, 22, 23, 24, 25, 27, 29]
GROUPS = {"start": [0, 2, 4], "after white noise": [7, 9, 11, 12, 13, 15],
          "after colour noise": [22, 23, 24, 25, 27], "dark": [29]}
GROUP_C = {"start": "#555555", "after white noise": "#2580e0", "after colour noise": "#e08214", "dark": "black"}
BIN, T1, SMOOTH_SD = 0.01, 1.9, 0.02
MIN_HZ = 2.0


def traces(cells):
    """dict (pol) -> dict (cell, block) -> array repeats x time (Hz)."""
    st = Overview.Recording.load(F.ROOT / "overview").stimulus_df
    edges = np.arange(0, T1 + BIN / 2, BIN)
    out = {"OFF": {}, "ON": {}}
    for b in BLOCKS:
        r = st.query(f"stimulus_index=={b}").iloc[0]
        starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
        sp = pq.read_table(F.ROOT / "alldata.parquet",
                           filters=[("times", ">=", int(starts[0])), ("times", "<", int(starts[-1] + 42 * FS)),
                                    ("cell_index", "in", [int(c) for c in cells])]).to_pandas()
        for c in cells:
            tt = sp.times.values[sp.cell_index.values == c]
            for pol, lev in (("OFF", -LEVEL), ("ON", LEVEL)):
                t0 = 2 * CON.index(lev)
                rows = [gaussian_filter1d(np.histogram((tt - s) / FS - t0, edges)[0] / BIN, SMOOTH_SD / BIN)
                        for s in starts]
                out[pol][(c, b)] = np.array(rows)
    return edges[:-1] + BIN / 2, out


def similarity(T, cells):
    n = len(BLOCKS)
    acc = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for c in cells:
        X, lab = [], []
        for i, b in enumerate(BLOCKS):
            for row in T[(c, b)]:
                if row.std() > 0:
                    X.append(row)
                    lab.append(i)
        if len(X) < 4:
            continue
        R = np.corrcoef(np.array(X))
        lab = np.array(lab)
        for i in range(n):
            for j in range(i, n):
                vals = [R[a, b] for a in np.where(lab == i)[0] for b in np.where(lab == j)[0] if a != b]
                if vals:
                    m = np.mean(vals)
                    acc[i, j] += m
                    cnt[i, j] += 1
                    if i != j:
                        acc[j, i] += m
                        cnt[j, i] += 1
    return acc / np.where(cnt > 0, cnt, np.nan)


def main():
    D = pd.read_pickle(F.CACHE)
    d = D[(D.fam == "csteps") & D.stim.isin(BLOCKS)]
    resp = set(d[d.resp].cell.unique())
    stable = stable_cells()
    strength = {pol: d.groupby("cell")[f"step_{sgn * LEVEL}"].mean() for pol, sgn in (("OFF", -1), ("ON", 1))}
    cells = {pol: sorted(resp & stable & set(s.index[s >= MIN_HZ])) for pol, s in strength.items()}
    tc, T = traces(sorted(set(cells["OFF"]) | set(cells["ON"])))
    tmin = d.groupby("stim")["min"].first()
    fig = plt.figure(figsize=(22, 22))
    tcm = plt.get_cmap("viridis")
    tnorm = plt.Normalize(tmin[BLOCKS].min(), tmin[BLOCKS].max())
    for j, pol in enumerate(("OFF", "ON")):
        S = similarity(T[pol], cells[pol])
        n = len(BLOCKS)
        ax = fig.add_axes([0.15 + j * 0.49, 0.50, 0.31, 0.40])
        vmax = np.nanpercentile(S, 98)
        im = ax.imshow(S, cmap="Blues", vmin=0, vmax=vmax)
        for a in range(n):
            for b in range(n):
                if np.isfinite(S[a, b]):
                    ax.text(b, a, f"{S[a, b]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=6.5,
                            color="white" if S[a, b] > 0.7 * vmax else "black", fontweight="bold" if a == b else None)
            ax.add_patch(plt.Rectangle((a - 0.5, a - 0.5), 1, 1, fill=False, ec="black", lw=1.2))
        ax.set_xticks(range(n), [f"#{b} {tmin[b]:.0f} min" for b in BLOCKS], rotation=90, fontsize=7.5)
        ax.set_yticks(range(n), [F.block_label("csteps", b, tmin[b]) for b in BLOCKS], fontsize=7.5)
        for lab_set in (ax.get_xticklabels(), ax.get_yticklabels()):
            for tl, b in zip(lab_set, BLOCKS):
                tl.set_color(F.COND_C[F.COND["csteps"][b]])
                tl.set_fontweight("bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("match between single-repeat response time courses (r)", fontsize=8.5)
        idx = {b: i for i, b in enumerate(BLOCKS)}
        dg = {g: np.nanmean([S[idx[b], idx[b]] for b in bs]) for g, bs in GROUPS.items()}
        g3 = list(GROUPS)[:3]
        btw = {(a, b): np.nanmean([S[idx[x], idx[y]] for x in GROUPS[a] for y in GROUPS[b] if x != y])
               for k_, a in enumerate(g3) for b in g3[k_:]}
        ax.set_title(f"{'ab'[j]}  {pol} step to {'-' if pol == 'OFF' else '+'}{LEVEL} % (n = {len(cells[pol])} cells)\n"
                     f"repeat match (boxed): start {dg['start']:.2f}, after white noise {dg['after white noise']:.2f}, "
                     f"after colour noise {dg['after colour noise']:.2f}, dark {dg['dark']:.2f}\n"
                     f"start vs after white noise {btw[('start', 'after white noise')]:.2f}, start vs after colour "
                     f"noise {btw[('start', 'after colour noise')]:.2f}, white vs colour "
                     f"{btw[('after white noise', 'after colour noise')]:.2f}",
                     loc="left", fontsize=9.5, color="#2580e0" if pol == "OFF" else "#b07800")
        print(pol, len(cells[pol]), "repeat match", {k: round(v, 2) for k, v in dg.items()},
              "between", {k: round(v, 2) for k, v in btw.items()})
        # mean trace per group
        ax2 = fig.add_axes([0.15 + j * 0.49, 0.265, 0.31, 0.14])
        for g, bs in GROUPS.items():
            per_cell = []
            for c in cells[pol]:
                m = np.mean(np.vstack([T[pol][(c, b)] for b in bs]), 0)
                if m.max() > 0:
                    per_cell.append(m / m.max())
            P = np.array(per_cell)
            mu, se = P.mean(0), P.std(0) / np.sqrt(len(P))
            ax2.plot(tc, mu, color=GROUP_C[g], lw=1.6, label=g)
            ax2.fill_between(tc, mu - se, mu + se, color=GROUP_C[g], alpha=0.15, lw=0)
        ax2.set_xlim(0, T1)
        ax2.set_xlabel(f"time from the {pol} step (s)", fontsize=9)
        ax2.set_ylabel("firing / cell's peak\n(mean ± SEM over cells)", fontsize=8.5)
        ax2.legend(frameon=False, fontsize=8.5)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.set_title(f"{'cd'[j]}  mean {pol} response time course per group", loc="left", fontsize=9.5)
        # every presentation's mean trace, coloured by time (Laura, 17 Dec)
        ax4 = fig.add_axes([0.15 + j * 0.49, 0.06, 0.31, 0.14])
        for b in BLOCKS:
            per_cell = []
            for c in cells[pol]:
                m = T[pol][(c, b)].mean(0)
                if m.max() > 0:
                    per_cell.append(m / m.max())
            ax4.plot(tc, np.mean(per_cell, 0), color=tcm(tnorm(tmin[b])), lw=1.3, label=f"#{b} {tmin[b]:.0f} min")
        ax4.set_xlim(0, T1)
        ax4.set_xlabel(f"time from the {pol} step (s)", fontsize=9)
        ax4.set_ylabel("firing / cell's peak\n(mean over cells)", fontsize=8.5)
        ax4.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
        ax4.spines[["top", "right"]].set_visible(False)
        ax4.set_title(f"{'ef'[j]}  every presentation (colour = time in the recording: dark purple = first, yellow = "
                      f"last)", loc="left", fontsize=9.5)
    fig.text(0.05, 0.008, textwrap.fill(
        "Each square = correlation between the firing-rate time course after the 90 % step (0-1.9 s, 10 ms bins, 20 ms "
        "smoothing) in single repeats of two presentations, averaged over cells: only the shape of the response counts "
        "(not its size or baseline). Boxed diagonal = repeats of the same presentation = best match possible. Row label = "
        "what came just before. OFF step to -90 % comes from +90 %; ON step to +90 % from -100 %. Cells: spike amplitude "
        "stable, mean response to that step >= 2 Hz. e, f: the same mean trace for every presentation, coloured by time "
        "(no presentations between 118 and 325 min, during the colour noise).", 230), fontsize=8.5)
    fig.suptitle(f"16/12/2026: time course of the csteps {LEVEL} % step response - match between presentations",
                 x=0.05, ha="left", fontsize=13)
    out = F.OUT / "fig_csteps_90_response_shape_heatmap.png"
    fig.savefig(out, dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
