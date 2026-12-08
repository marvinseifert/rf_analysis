"""
Figure F7 (8 Dec 2026): csteps (white contrast steps, 20 steps of 2 s, 3 repeats of 40 s) across the population at
0, 95 and 230 min, the same cells in each block (csteps-responsive at 0, 95 and 232 min; fff_consistency resp:
repeat correlation beats circular shifts, p < 0.01). Population PSTH per repeat, ON (increment) and OFF (decrement)
amplitudes, ON/OFF index, time since the last noise ended, and repeat reliability.
Reads CACHE/fff_features.pkl, fff_consistency.pkl (build_01) and spikes from the overview (for the per-repeat PSTHs).
ON / OFF amplitude = change in firing 0-0.5 s after a +50..+100% / -50..-100% step vs the 0.5 s before (Hz).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polarspike import Overview
from scipy import stats

from config import BLOCK_C, CACHE, CON, GREY, INK, OFF_C, ON_C, ROOT, clean, save

BLOCKS = {1: "0 min", 8: "95 min", 17: "232 min"}
NOISE_END = {8: (91.69, "white noise"), 17: (227.32, "colour noise")}    # min (stimulus_df)
POS = [f"step_{c}" for c in [100, 90, 80, 70, 60, 50]]
NEG = [f"step_{-c}" for c in [100, 90, 80, 70, 60, 50]]
BIN = 0.1
REP_C = ["#9dc8f7", "#257de0", "#0b2f5e"]


def main():
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    cs = cons[cons.family == "csteps"]
    cells = sorted(set.intersection(*[set(cs[(cs.stim == s) & cs.resp].cell) for s in BLOCKS]))
    rec = Overview.Recording.load(ROOT / "overview")
    sdf = rec.dataframes["stimulus_df"].set_index("stimulus_index")
    start = {s: sdf.loc[s, "begin_fr"] / sdf.loc[s, "sampling_freq"] / 60 for s in BLOCKS}

    def label(s):
        if s in NOISE_END:
            t, name = NOISE_END[s]
            return f"{BLOCKS[s]}: {start[s] - t:.1f} min after the {name} ended"
        return f"{BLOCKS[s]}: start (no noise before)"

    # per-repeat population PSTH
    bins = np.arange(0, 40 + BIN / 2, BIN)
    pst = {}
    for s in BLOCKS:
        x = rec.get_spikes_triggered([{"stimulus_index": s, "cell_index": int(c)} for c in cells])
        x = x.to_pandas() if hasattr(x, "to_pandas") else x
        per = np.zeros((3, len(cells), len(bins) - 1))
        for i, c in enumerate(cells):
            y = x[x.cell_index == c]
            for r in range(3):
                per[r, i] = np.histogram(y[y.repeat == r].times_triggered, bins)[0] / BIN
        pst[s] = per

    d = f[(f.fam == "csteps") & f.stim.isin(BLOCKS) & f.cell.isin(cells)].copy()
    d["on"], d["off"] = d[POS].mean(1), d[NEG].mean(1)
    cell_m = d.groupby(["stim", "cell"])[["on", "off"]].mean()

    fig = plt.figure(figsize=(16, 11.5))
    gtop = fig.add_gridspec(2, 3, height_ratios=[0.25, 1], left=0.05, right=0.98, top=0.9, bottom=0.56, hspace=0.05, wspace=0.15)
    t = bins[:-1] + BIN / 2
    ymax = max(p.mean(1).max() for p in pst.values()) * 1.08
    stim_t = np.repeat(np.arange(21) * 2, 2)[1:-1]
    stim_v = np.repeat(CON, 2)
    for j, s in enumerate(BLOCKS):
        a0 = fig.add_subplot(gtop[0, j])
        a0.plot(stim_t, stim_v, color=GREY, lw=1)
        a0.axhline(0, color=GREY, lw=0.4)
        a0.set_xlim(0, 40); a0.set_ylim(-110, 110); a0.set_xticks([])
        a0.set_yticks([-100, 0, 100] if j == 0 else [])
        if j == 0:
            a0.set_ylabel("contrast (%)", fontsize=7)
        a0.set_title(f"{'a' if j == 0 else ''}  {label(s)}", loc="left", fontsize=9.5)
        clean(a0)
        ax = fig.add_subplot(gtop[1, j])
        per = pst[s].mean(1)                    # (repeat, bin), mean over cells
        for r in range(3):
            ax.plot(t, per[r], color=REP_C[r], lw=0.8, label=f"repeat {r + 1}")
        rr = [stats.pearsonr(per[a], per[b])[0] for a, b in ((0, 1), (0, 2), (1, 2))]
        rtxt = f"{min(rr):.2f}" if round(min(rr), 2) == round(max(rr), 2) else f"{min(rr):.2f}-{max(rr):.2f}"
        ax.text(0.99, 0.97, f"population PSTH, repeat vs repeat r = {rtxt}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=INK)
        ax.set_ylim(0, ymax); ax.set_xlim(0, 40); ax.set_xlabel("time in csteps repeat (s)")
        if j == 0:
            ax.set_ylabel(f"firing rate (Hz, mean of {len(cells)} cells)")
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        clean(ax)

    gb = fig.add_gridspec(1, 5, left=0.05, right=0.98, top=0.44, bottom=0.1, wspace=0.42,
                          width_ratios=[0.9, 0.9, 1, 0.8, 1.6])
    xb = np.arange(3)
    # b: ON / OFF amplitudes
    ax = fig.add_subplot(gb[0, 0])
    for k, (what, col, lab) in enumerate([("on", ON_C, "ON (increments)"), ("off", OFF_C, "OFF (decrements)")]):
        m = [cell_m.loc[s][what].mean() for s in BLOCKS]
        se = [cell_m.loc[s][what].sem() for s in BLOCKS]
        ax.bar(xb + (k - 0.5) * 0.38, m, 0.36, yerr=se, color=col, capsize=2, label=lab)
    p_off = stats.wilcoxon(cell_m.loc[8].off - cell_m.loc[1].off)[1]
    p_on = stats.wilcoxon(cell_m.loc[8].on - cell_m.loc[1].on)[1]
    ax.set_xticks(xb, list(BLOCKS.values())); ax.set_ylabel("response amplitude (Hz, mean ± SEM)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title(f"b  ON and OFF amplitudes\n    95 vs 0 min: OFF p = {p_off:.1g}, ON p = {p_on:.2f}", loc="left", fontsize=9.5)
    clean(ax)

    # c: ON/OFF index per cell
    ax = fig.add_subplot(gb[0, 1])
    idx = {}
    for k, s in enumerate(BLOCKS):
        m = cell_m.loc[s]
        on, off = m.on.clip(lower=0), m.off.clip(lower=0)
        ok = (on + off) > 0
        idx[s] = ((on - off) / (on + off))[ok]
        jit = np.random.default_rng(k).uniform(-0.15, 0.15, ok.sum())
        ax.scatter(k + jit, idx[s], s=8, color=BLOCK_C[k], alpha=0.6, edgecolor="none")
        ax.plot([k - 0.25, k + 0.25], [idx[s].median()] * 2, color=INK, lw=2)
        ax.text(k, 1.08, f"{idx[s].median():+.2f}", ha="center", fontsize=8)
    ax.axhline(0, color=GREY, lw=0.6)
    p = stats.wilcoxon(idx[8].reindex(idx[1].index).dropna() - idx[1].reindex(idx[8].index).dropna())[1]
    ax.set_xticks(xb, list(BLOCKS.values())); ax.set_ylim(-1.1, 1.18)
    ax.set_ylabel("ON/OFF index per cell\n(+1 ON only, −1 OFF only)")
    ax.set_title(f"c  ON/OFF balance (median line)\n    95 vs 0 min p = {p:.1g}", loc="left", fontsize=9.5)
    clean(ax)

    # d: amplitudes per repeat
    ax = fig.add_subplot(gb[0, 2])
    for k, s in enumerate(BLOCKS):
        g = d[d.stim == s].groupby("rep")
        ax.errorbar(np.arange(3) + 1 + (k - 1) * 0.06, g.off.mean(), g.off.sem(), color=BLOCK_C[k], marker="o", ms=4, lw=1.4,
                    capsize=2, label=f"{BLOCKS[s]} OFF")
        ax.errorbar(np.arange(3) + 1 + (k - 1) * 0.06, g.on.mean(), g.on.sem(), color=BLOCK_C[k], marker="s", ms=4, lw=1.2,
                    ls="--", capsize=2, label=f"{BLOCKS[s]} ON")
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("repeat"); ax.set_ylabel("amplitude (Hz, mean ± SEM)")
    ax.set_ylim(bottom=0); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center")
    ax.set_title("d  Amplitudes are stable over the 3 repeats\n    (solid OFF, dashed ON)", loc="left", fontsize=9.5)
    clean(ax)

    # e: reliability
    ax = fig.add_subplot(gb[0, 3])
    for k, s in enumerate(BLOCKS):
        x = cs[cs.stim == s]
        r_sel = x[x.cell.isin(cells)].rel
        ax.boxplot(r_sel.dropna(), positions=[k], widths=0.5, showfliers=False,
                   medianprops=dict(color=INK), boxprops=dict(color=BLOCK_C[k]), whiskerprops=dict(color=BLOCK_C[k]),
                   capprops=dict(color=BLOCK_C[k]))
        ax.text(k, 0.97, f"{int(x.resp.sum())}/{len(x)}\nreliable", ha="center", va="top", fontsize=7.5,
                transform=ax.get_xaxis_transform())
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(xb, list(BLOCKS.values())); ax.set_ylabel("per-cell repeat reliability\n(mean correlation between repeats)")
    ax.set_title("e  Repeats are reliable", loc="left", fontsize=9.5)
    clean(ax)

    # f: contrast-response curves per block (same cells), decrements (OFF) and increments (ON)
    sub = gb[0, 4].subgridspec(2, 1, hspace=0.45)
    lev = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    for i, (sign, lab) in enumerate([(-1, "OFF: response to decrements (Hz)"), (1, "ON: response to increments (Hz)")]):
        ax = fig.add_subplot(sub[i, 0])
        cols = [f"step_{sign * c}" for c in lev]
        base = d[d.stim == 1].groupby("cell")[cols].mean()
        for k, s in enumerate(BLOCKS):
            per_cell = d[d.stim == s].groupby("cell")[cols].mean()
            m, se = per_cell.mean().to_numpy(), per_cell.sem().to_numpy()
            ax.errorbar(lev, m, se, color=BLOCK_C[k], marker="o", ms=3.5, lw=1.6, capsize=2, label=BLOCKS[s])
            if s == 8:                          # mark contrasts where 95 min differs from 0 min (paired, same cells)
                for j, c in enumerate(cols):
                    diff = (per_cell[c] - base[c]).dropna()
                    if (diff != 0).any() and stats.wilcoxon(diff)[1] < 0.05:
                        ax.text(lev[j], m[j] - se[j] - 0.8, "*", ha="center", va="top", fontsize=12, color=BLOCK_C[1])
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(lev, [str(v) for v in lev], fontsize=7)
        ax.set_ylabel(lab, fontsize=8)
        if i == 0:
            ax.legend(frameon=False, fontsize=7, loc="lower right", title="csteps block", title_fontsize=7, ncol=3)
            ax.set_title("f  Contrast-response curves (mean ± SEM)\n    * 95 min differs from 0 min (p < 0.05)", loc="left",
                         fontsize=9.5)
        else:
            ax.set_xlabel("step size (% contrast)")
        clean(ax)

    fig.text(0.05, 0.02,
             f"{len(cells)} cells that respond reliably in all three csteps blocks (repeat correlation better than circularly "
             "shifted spike trains, p < 0.01). e: box = these cells; text = reliable cells out of all recorded cells in each block.\n"
             "ON/OFF amplitude = change in firing 0-0.5 s after a +50..+100% / -50..-100% step vs the 0.5 s before. "
             "ON/OFF index = (ON - OFF) / (ON + OFF), negative amplitudes set to 0. Wilcoxon signed-rank, same cells.",
             fontsize=7.5, color=INK)
    fig.suptitle("03/12/2026: csteps across the population - OFF is reduced after the white noise and recovers by 232 min",
                 x=0.05, ha="left", fontsize=11.5)
    save(fig, "fig_F7_csteps_population", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
