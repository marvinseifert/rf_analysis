"""
16/12/2026 (17 Dec 2026, Laura): how similar are single cells' csteps and scf responses when the retina is grey-,
noise- or dark-adapted, and do csteps right after grey differ from csteps right after an scf?
Uses the cache of fig_fff_tuning_all_blocks.py (same response measure: Hz change 0-0.5 s after each step vs 0.5 s before;
same cells: repeat-reliable in at least one block of that stimulus).

Conditions (what came just before, from stimulus_protocol_16_12_2026.csv and the overview timings):
  csteps  grey = 0 (30 min grey), 11, 12, 13, 23, 24, 25 (5 min grey) | noise = 7 (white noise), 22 (colour noise)
          dark = 29 (25 min dark) | after scf = 2, 9, 15, 27 | (4, after chirp, left out)
  scf     (always after a csteps x2) grey = 1, 14, 26 | noise = 8 | dark = 30
Tuning shape: correlation between single-repeat tuning curves (OFF and ON steps together) of a cell, averaged over cells,
  for every pair of blocks, plotted against the time between the blocks (0 = two repeats of the same block = the best
  possible match given repeat noise). A first version showed a condition x condition matrix, but its diagonal mixed
  same-block pairs (dark, noise: one block) with different-block pairs (grey), which made dark look more consistent.
Grey vs after scf: pairs grey block -> csteps after the next scf (0->2, 13->15, 25->27), first 2 repeats of each so the
  repeat number is equal; control = two grey blocks in a row (11->12, 23->24).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_conditions_per_cell.png, fig_grey_vs_after_scf_per_cell.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import textwrap
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_16_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
CACHE = ROOT / "fff_tuning_all_blocks_cache.pkl"
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
COLS = {"csteps": ([f"step_{-l}" for l in LEV], [f"step_{l}" for l in LEV]),
        "scf": ([f"off_{w}" for w in WL], [f"on_{w}" for w in WL])}
COND = {"csteps": {"grey": [0, 11, 12, 13, 23, 24, 25], "after scf": [2, 9, 15, 27], "noise": [7, 22], "dark": [29]},
        "scf": {"grey": [1, 14, 26], "noise": [8], "dark": [30]}}
COND_C = {"grey": "#777777", "after scf": "#2ca25f", "noise": "#2580e0", "dark": "black"}
PAIRS = {"grey -> after scf": [(0, 2), (13, 15), (25, 27)], "grey -> grey (control)": [(11, 12), (23, 24)],
         "noise -> after scf": [(7, 9)]}
OFF_C, ON_C, GREY = "#2580e0", "#b07800", "#999999"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def p_words(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def shape_vs_gap(d, fam):
    """Per block pair: mean over cells of the r between single-repeat tuning curves; gap = minutes between blocks."""
    off, on = COLS[fam]
    blk2c = {b: c for c, bs in COND[fam].items() for b in bs}
    d = d[d.stim.isin(blk2c)]
    t = d.groupby("stim")["min"].first()
    acc = {}
    for cell, g in d.groupby("cell"):
        V = g[off + on].to_numpy(float)
        s = g.stim.to_numpy()
        ok = V.std(1) > 0
        V, s = V[ok], s[ok]
        if len(V) < 4:
            continue
        R = np.corrcoef(V)
        tmp = {}
        for i in range(len(V)):
            for j in range(i + 1, len(V)):
                tmp.setdefault(tuple(sorted((s[i], s[j]))), []).append(R[i, j])
        for k, v in tmp.items():
            acc.setdefault(k, []).append(np.mean(v))
    rows = []
    for (a, b), v in acc.items():
        ca, cb = blk2c[a], blk2c[b]
        kind = "same block" if a == b else ("dark" if "dark" in (ca, cb) else "noise" if "noise" in (ca, cb)
                                             else "grey / after scf")
        rows.append(dict(a=a, b=b, gap=abs(t[a] - t[b]), r=np.mean(v), kind=kind))
    return pd.DataFrame(rows)


def amp(d, fam, blocks, reps=None):
    off, on = COLS[fam]
    x = d[d.stim.isin(blocks)]
    if reps is not None:
        x = x[x.rep.isin(reps)]
    g = x.groupby("cell")
    return g[off].mean().mean(1), g[on].mean().mean(1)  # per cell: mean over steps (and repeats, blocks)


def grey_ref_r(d, fam, k, j):
    """r you get between two sets of GREY blocks: k blocks vs the other grey blocks (all splits; median, range).
    Fair reference for 'cells keep their size', because r drops when one side has few blocks (noisier per cell)."""
    grey = COND[fam]["grey"]
    rs = []
    for sub in combinations(grey, k):
        rest = [g for g in grey if g not in sub]
        a, b = amp(d, fam, list(sub))[j].align(amp(d, fam, rest)[j], join="inner")
        rs.append(np.corrcoef(a, b)[0, 1])
    return np.median(rs), np.min(rs), np.max(rs)


def scatter(ax, a, b, col, xl, yl, lim, ref=None):
    a, b = a.align(b, join="inner")
    ax.scatter(a, b, s=9, color=col, alpha=0.55, lw=0)
    ax.plot(lim, lim, color=GREY, lw=0.8)
    ax.axhline(0, color="#dddddd", lw=0.5); ax.axvline(0, color="#dddddd", lw=0.5)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel(xl, fontsize=8.5); ax.set_ylabel(yl, fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    diff = (b - a)
    p = wilcoxon(diff).pvalue
    r = np.corrcoef(a, b)[0, 1]
    ax.text(0.03, 0.97, f"median difference {np.median(diff):+.1f} Hz ({p_words(p)})\n"
            f"cells keep their size: r = {r:.2f}"
            + (f"\n(grey vs grey, same nr of blocks: r = {ref[0]:.2f}, {ref[1]:.2f}-{ref[2]:.2f})" if ref else "")
            + f"\nn = {len(a)}", transform=ax.transAxes, va="top", fontsize=6.6)
    clean(ax)
    return np.median(diff), p, r


def fig_conditions(D):
    fig = plt.figure(figsize=(21, 14))
    for row, fam in enumerate(("csteps", "scf")):
        d0 = D[D.fam == fam]
        cells = d0[d0.resp].cell.unique()
        d = d0[d0.cell.isin(cells)]
        y0 = 0.56 - row * 0.45
        # a: tuning shape match vs time between blocks
        P = shape_vs_gap(d, fam)
        ax = fig.add_axes([0.04, y0 + 0.02, 0.15, 0.32])
        for kind, col, mk, lab in (("same block", "white", "o", "same block (repeat noise only)"),
                                   ("grey / after scf", "#777777", "o", "grey / after scf blocks"),
                                   ("noise", "#2580e0", "s", "pair includes a noise block"),
                                   ("dark", "black", "D", "pair includes the dark block")):
            x = P[P.kind == kind]
            ax.scatter(x.gap, x.r, s=22, facecolor=col, edgecolor="black" if kind == "same block" else col,
                       marker=mk, lw=0.8, label=lab, zorder=3)
        ax.set_xlabel("time between the two blocks (min)", fontsize=8.5)
        ax.set_ylabel("tuning shape match (r)", fontsize=8.5)
        ax.set_ylim(0, None)
        ax.tick_params(labelsize=7.5)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax.set_title(f"{'ad'[row]}  {fam}: tuning shape match between\nsingle repeats (each dot = 1 pair of blocks,\n"
                     f"mean over cells)", loc="left", fontsize=9.5)
        clean(ax)
        print(fam, P.groupby("kind").r.agg(["mean", "count"]).round(3).to_dict())
        # b: population tuning curves per condition
        off, on = COLS[fam]
        xs = np.array(LEV) if fam == "csteps" else np.arange(8)
        for j, (cl, lab, c_) in enumerate(((off, "OFF", OFF_C), (on, "ON", ON_C))):
            ax = fig.add_axes([0.235, y0 + 0.19 - j * 0.19, 0.15, 0.16])
            for c, bs in COND[fam].items():
                pc = d[d.stim.isin(bs)].groupby("cell")[cl].mean()
                m, se = pc.mean().to_numpy(), pc.sem().to_numpy()
                ax.plot(xs, m, color=COND_C[c], marker="o", ms=2.5, lw=1.4, label=c)
                ax.fill_between(xs, m - se, m + se, color=COND_C[c], alpha=0.12, lw=0)
            ax.axhline(0, color=GREY, lw=0.5)
            if fam == "csteps":
                ax.set_xticks(xs[::3], [str(v) for v in LEV[::3]], fontsize=7.5)
                ax.invert_xaxis()  # 100 -> 10 % contrast
            else:
                ax.set_xticks(xs, [str(w) for w in WL], fontsize=6.5)
            ax.tick_params(labelsize=7.5)
            ax.set_ylabel(f"{lab} (Hz)", fontsize=8.5, color=c_)
            if j == 0:
                ax.set_title(f"{'be'[row]}  population tuning per condition", loc="left", fontsize=9.5)
                ax.legend(frameon=False, fontsize=7.5, loc="upper left")
            else:
                ax.set_xlabel("step size (% contrast)" if fam == "csteps" else "LED (nm)", fontsize=8.5)
            clean(ax)
        # c: per-cell response size, each condition vs grey (OFF top, ON bottom)
        others = [c for c in COND[fam] if c != "grey"]
        A = {c: amp(d, fam, bs) for c, bs in COND[fam].items()}
        for j, lab in enumerate(("OFF", "ON")):
            vals = pd.concat([A[c][j] for c in A])
            lim = (min(-2, vals.min() - 1), vals.max() + 1)
            for k, c in enumerate(others):
                ax = fig.add_axes([0.44 + k * 0.145, y0 + 0.19 - j * 0.20, 0.12, 0.17])
                k_ = min(len(COND[fam][c]), len(COND[fam]["grey"]) - 1)
                scatter(ax, A["grey"][j], A[c][j], COND_C[c] if c != "dark" else "#333333",
                        f"{lab} after grey (Hz)", f"{lab} {c} (Hz)", lim, ref=grey_ref_r(d, fam, k_, j))
                if j == 0 and k == 0:
                    ax.set_title(f"{'cf'[row]}  {fam}: each dot = one cell, mean response over all steps "
                                 f"(line = same in both)", loc="left", fontsize=9.5)
    fig.text(0.035, 0.008, textwrap.fill(
             "Response = change in firing 0-0.5 s after each step vs 0.5 s before, averaged over the OFF (or ON) steps and "
             "over repeats/blocks of the condition. 'r' (scatters) = how well a cell's size after grey predicts its size in "
             "the other condition (1 = cells keep their rank and spacing). Median difference: Wilcoxon signed-rank test "
             "(is the typical cell bigger or smaller?). Grey, noise and dark blocks also differ in time in the recording "
             "(noise 89 / 325 min, dark 378 min). scf 'condition' = what came before the csteps x2 that preceded it "
             "(~1.4 min earlier). The reference r in brackets = the same comparison between two sets of grey blocks with the "
             "same numbers of blocks: if the condition's r is inside that range, cells keep their size as well as from one "
             "grey block to the next.", 230), fontsize=8.3)
    fig.suptitle("16/12/2026: single-cell csteps and scf responses after grey, noise and dark adaptation (and csteps after "
                 "scf)", x=0.035, ha="left", fontsize=12.5)
    out = OUT / "fig_conditions_per_cell.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("->", out)


def fig_grey_vs_scf(D):
    fam = "csteps"
    d0 = D[D.fam == fam]
    cells = d0[d0.resp].cell.unique()
    d = d0[d0.cell.isin(cells)]
    off, on = COLS[fam]
    fig = plt.figure(figsize=(17, 9.5))
    stats = []
    for k, (name, pairs) in enumerate(PAIRS.items()):
        first = [a for a, _ in pairs]
        second = [b for _, b in pairs]
        A1 = amp(d, fam, first, reps=[0, 1])
        A2 = amp(d, fam, second, reps=[0, 1])
        for j, lab in enumerate(("OFF", "ON")):
            vals = pd.concat([A1[j], A2[j]])
            lim = (min(-2, vals.min() - 1), vals.max() + 1)
            ax = fig.add_axes([0.05 + k * 0.205, 0.54 - j * 0.45, 0.17, 0.34])
            lab1, lab2 = name.split(" -> ")
            res = scatter(ax, A1[j], A2[j], "#2ca25f" if "scf" in lab2 else "#777777",
                          f"{lab} {lab1} (Hz)", f"{lab} {lab2.replace(' (control)', '')} (Hz)", lim)
            stats.append((name, lab) + res)
            if j == 0:
                ax.set_title(f"{'abc'[k]}  {name}\nblocks {', '.join(f'#{a}->#{b}' for a, b in pairs)}",
                             loc="left", fontsize=10)
    # d: mean OFF / ON tuning, grey vs after scf (paired blocks only, first 2 repeats)
    xs = np.array(LEV)
    for j, (cl, lab, c_) in enumerate(((off, "OFF", OFF_C), (on, "ON", ON_C))):
        ax = fig.add_axes([0.68, 0.54 - j * 0.45, 0.25, 0.34])
        for blocks, nm, col in (([0, 13, 25], "after grey (#0, #13, #25)", "#777777"),
                                ([2, 15, 27], "after scf (#2, #15, #27)", "#2ca25f")):
            x = d[d.stim.isin(blocks) & d.rep.isin([0, 1])]
            pc = x.groupby("cell")[cl].mean()
            m, se = pc.mean().to_numpy(), pc.sem().to_numpy()
            ax.errorbar(xs, m, se, color=col, marker="o", ms=3.5, lw=1.6, capsize=2, label=nm)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(xs, [str(v) for v in LEV], fontsize=8)
        ax.invert_xaxis()  # 100 -> 10 % contrast
        ax.set_xlabel("step size (% contrast)")
        ax.set_ylabel(f"{lab} response (Hz)")
        if j == 0:
            ax.set_title("d  population tuning (mean ± SEM over cells)", loc="left", fontsize=10)
            ax.legend(frameon=False, fontsize=8.5)
        clean(ax)
    fig.text(0.05, 0.012, textwrap.fill("Each dot = one cell: mean response over the OFF (or ON) steps, first 2 repeats of each block, "
             "averaged over the block pairs. The scf block sits between the two csteps of a pair (~4 min apart); the control "
             "pairs are two csteps x2 blocks ~6 min apart with 5 min grey in between. Median difference: Wilcoxon "
             "signed-rank test.", 200), fontsize=8.5)
    fig.suptitle("16/12/2026: csteps right after grey vs right after scf (same cells, paired blocks)", x=0.05, ha="left",
                 fontsize=12.5)
    out = OUT / "fig_grey_vs_after_scf_per_cell.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    for s in stats:
        print(f"{s[0]:24s} {s[1]}: median diff {s[2]:+.2f} Hz, p={s[3]:.2g}, r={s[4]:.2f}")
    print("->", out)


def main():
    D = pd.read_pickle(CACHE)
    fig_conditions(D)
    fig_grey_vs_scf(D)


if __name__ == "__main__":
    main()
