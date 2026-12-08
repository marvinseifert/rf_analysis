"""
Figure F8 (8 Dec 2026): scf (8 LEDs, 2 s on / 2 s dark each, 5 repeats of 32 s) across the population at 0, 92 and
230 min, same cells in each block (scf-responsive at 0, 92 and 230 min; fff_consistency resp: repeat correlation beats
circular shifts, p < 0.01). Same layout as F7 (csteps) plus ON / OFF per LED.
Reads CACHE/fff_features.pkl, fff_consistency.pkl (build_01) and spikes from the overview (per-repeat PSTHs).
ON / OFF amplitude = change in firing 0-0.5 s after the LED goes on / off vs the 0.5 s before (Hz), mean of the 8 LEDs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polarspike import Overview
from scipy import stats

from config import BLOCK_C, CACHE, GREY, INK, OFF_C, ON_C, ROOT, WL, WL_COLOUR, clean, save

BLOCKS = {0: "0 min", 7: "92 min", 16: "230 min"}
NOISE_END = {7: (91.69, "white noise"), 16: (227.32, "colour noise")}    # min (stimulus_df)
W8 = [str(w) for w in WL]
BIN = 0.1
N_REP = 5
REP_C = ["#000000", "#9dc8f7", "#5fa3ee", "#257de0", "#0b2f5e"]          # repeat 1 black (first-flash effect)


def main():
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    cs = cons[cons.family == "scf"]
    cells = sorted(set.intersection(*[set(cs[(cs.stim == s) & cs.resp].cell) for s in BLOCKS]))
    rec = Overview.Recording.load(ROOT / "overview")
    sdf = rec.dataframes["stimulus_df"].set_index("stimulus_index")
    start = {s: sdf.loc[s, "begin_fr"] / sdf.loc[s, "sampling_freq"] / 60 for s in BLOCKS}

    def label(s):
        if s in NOISE_END:
            t, name = NOISE_END[s]
            return f"{BLOCKS[s]}: {start[s] - t:.1f} min after the {name} ended"
        return f"{BLOCKS[s]}: start (no noise before)"

    bins = np.arange(0, 32 + BIN / 2, BIN)
    pst = {}
    for s in BLOCKS:
        x = rec.get_spikes_triggered([{"stimulus_index": s, "cell_index": int(c)} for c in cells])
        x = x.to_pandas() if hasattr(x, "to_pandas") else x
        per = np.zeros((N_REP, len(cells), len(bins) - 1))
        for i, c in enumerate(cells):
            y = x[x.cell_index == c]
            for r in range(N_REP):
                per[r, i] = np.histogram(y[y.repeat == r].times_triggered, bins)[0] / BIN
        pst[s] = per

    d = f[(f.fam == "scf") & f.stim.isin(BLOCKS) & f.cell.isin(cells)].copy()
    d["on"] = d[[f"on_{w}" for w in W8]].mean(1)
    d["off"] = d[[f"off_{w}" for w in W8]].mean(1)
    cell_m = d.groupby(["stim", "cell"])[["on", "off"]].mean()

    fig = plt.figure(figsize=(17, 12))
    gtop = fig.add_gridspec(1, 3, left=0.05, right=0.98, top=0.9, bottom=0.6, wspace=0.15)
    t = bins[:-1] + BIN / 2
    ymax = max(p.mean(1).max() for p in pst.values()) * 1.12
    for j, s in enumerate(BLOCKS):
        ax = fig.add_subplot(gtop[0, j])
        for k, col in enumerate(WL_COLOUR):
            ax.axvspan(4 * k, 4 * k + 2, color=col, alpha=0.13, lw=0)
            ax.text(4 * k + 1, 1.0, W8[k], transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7,
                    color=col)
        per = pst[s].mean(1)
        for r in range(N_REP):
            ax.plot(t, per[r], color=REP_C[r], lw=0.8 if r else 1.0, label=f"repeat {r + 1}", zorder=3 if r == 0 else 2)
        rr = [stats.pearsonr(per[a], per[b])[0] for a in range(N_REP) for b in range(a + 1, N_REP)]
        ax.text(0.99, 0.9, f"population PSTH, repeat vs repeat\nr = {min(rr):.2f}-{max(rr):.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=INK)
        ax.set_ylim(0, ymax); ax.set_xlim(0, 32)
        ax.set_xlabel("time in scf repeat (s); coloured = LED on (2 s)")
        ax.set_title(f"{'a' if j == 0 else ''}  {label(s)}", loc="left", fontsize=9.5, pad=14)
        if j == 0:
            ax.set_ylabel(f"firing rate (Hz, mean of {len(cells)} cells)")
            ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=1, bbox_to_anchor=(0.2, 0.95))
        clean(ax)

    gb = fig.add_gridspec(1, 5, left=0.05, right=0.98, top=0.47, bottom=0.1, wspace=0.42,
                          width_ratios=[0.9, 0.9, 1, 0.8, 1.6])
    xb = np.arange(3)
    # b: ON / OFF amplitudes
    ax = fig.add_subplot(gb[0, 0])
    for k, (what, col, lab) in enumerate([("on", ON_C, "ON (light on)"), ("off", OFF_C, "OFF (light off)")]):
        m = [cell_m.loc[s][what].mean() for s in BLOCKS]
        se = [cell_m.loc[s][what].sem() for s in BLOCKS]
        ax.bar(xb + (k - 0.5) * 0.38, m, 0.36, yerr=se, color=col, capsize=2, label=lab)
    p_off = stats.wilcoxon(cell_m.loc[7].off - cell_m.loc[0].off)[1]
    p_on = stats.wilcoxon(cell_m.loc[7].on - cell_m.loc[0].on)[1]
    ax.set_xticks(xb, list(BLOCKS.values())); ax.set_ylabel("response amplitude (Hz, mean ± SEM)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title(f"b  ON and OFF (mean of 8 LEDs)\n    92 vs 0 min: OFF p = {p_off:.1g},\n    ON p = {p_on:.2f}", loc="left", fontsize=9.5)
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
    both = idx[7].index.intersection(idx[0].index)
    p = stats.wilcoxon(idx[7][both] - idx[0][both])[1]
    ax.set_xticks(xb, list(BLOCKS.values())); ax.set_ylim(-1.1, 1.18)
    ax.set_ylabel("ON/OFF index per cell\n(+1 ON only, −1 OFF only)")
    ax.set_title(f"c  ON/OFF balance (median line)\n    92 vs 0 min p = {p:.1g}", loc="left", fontsize=9.5)
    clean(ax)

    # d: amplitudes per repeat
    ax = fig.add_subplot(gb[0, 2])
    for k, s in enumerate(BLOCKS):
        g = d[d.stim == s].groupby("rep")
        xr = np.arange(N_REP) + 1 + (k - 1) * 0.06
        ax.errorbar(xr, g.off.mean(), g.off.sem(), color=BLOCK_C[k], marker="o", ms=4, lw=1.4, capsize=2, label=f"{BLOCKS[s]} OFF")
        ax.errorbar(xr, g.on.mean(), g.on.sem(), color=BLOCK_C[k], marker="s", ms=4, lw=1.2, ls="--", capsize=2,
                    label=f"{BLOCKS[s]} ON")
    ax.set_xticks(range(1, N_REP + 1)); ax.set_xlabel("repeat (32 s each)"); ax.set_ylabel("amplitude (Hz, mean ± SEM)")
    ax.set_ylim(bottom=0); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower center")
    ax.set_title("d  Amplitudes per repeat (solid OFF,\n    dashed ON); repeat 1 ON = first flash", loc="left", fontsize=9.5)
    clean(ax)

    # e: reliability
    ax = fig.add_subplot(gb[0, 3])
    for k, s in enumerate(BLOCKS):
        x = cs[cs.stim == s]
        r_sel = x[x.cell.isin(cells)].rel
        ax.boxplot(r_sel.dropna(), positions=[k], widths=0.5, showfliers=False,
                   medianprops=dict(color=INK), boxprops=dict(color=BLOCK_C[k]), whiskerprops=dict(color=BLOCK_C[k]),
                   capprops=dict(color=BLOCK_C[k]))
        ax.text(k, 0.98, f"{int(x.resp.sum())}/{len(x)}\nreliable", ha="center", va="top", fontsize=7.5,
                transform=ax.get_xaxis_transform())
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(xb, list(BLOCKS.values())); ax.set_ylabel("per-cell repeat reliability\n(mean correlation between repeats)")
    ax.set_title("e  Repeat reliability", loc="left", fontsize=9.5)
    clean(ax)

    # f: tuning curves per scf block (same cells), OFF and ON separately
    sub = gb[0, 4].subgridspec(2, 1, hspace=0.45)
    wl = np.array(WL, float)
    for i, (what, lab) in enumerate([("off", "OFF response (Hz)"), ("on", "ON response (Hz)")]):
        ax = fig.add_subplot(sub[i, 0])
        for k, s in enumerate(BLOCKS):
            per_cell = d[d.stim == s].groupby("cell")[[f"{what}_{w}" for w in W8]].mean()
            m, se = per_cell.mean().to_numpy(), per_cell.sem().to_numpy()
            ax.errorbar(wl, m, se, color=BLOCK_C[k], marker="o", ms=4, lw=1.6, capsize=2, label=BLOCKS[s])
            if what == "off" and s == 7:     # mark LEDs where OFF at 92 min differs from 0 min (paired, same cells)
                base = d[d.stim == 0].groupby("cell")[[f"off_{w}" for w in W8]].mean()
                for j, w in enumerate(W8):
                    diff = (per_cell[f"off_{w}"] - base[f"off_{w}"]).dropna()
                    if (diff != 0).any() and stats.wilcoxon(diff)[1] < 0.05:
                        ax.text(wl[j], m[j] - se[j] - 0.6, "*", ha="center", va="top", fontsize=12, color=BLOCK_C[1])
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xlim(wl.max() + 15, wl.min() - 15)            # long wavelengths left, as in the scf order
        ax.set_xticks(wl, W8, fontsize=7)
        for tl, c in zip(ax.get_xticklabels(), WL_COLOUR):
            tl.set_color(c)
        ax.set_ylabel(lab, fontsize=8)
        if i == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="upper left", title="scf block", title_fontsize=7.5)
            ax.set_title("f  Spectral tuning per scf block (mean ± SEM)\n    * OFF at 92 min differs from 0 min (p < 0.05)",
                         loc="left", fontsize=9.5)
        else:
            ax.set_xlabel("LED (nm)")
            ax.text(0.98, 0.95, "ON includes the first flash (660 nm, repeat 1)", transform=ax.transAxes, ha="right",
                    va="top", fontsize=7, color=GREY)
        clean(ax)

    fig.text(0.05, 0.02,
             f"{len(cells)} cells that respond reliably in all three scf blocks (repeat correlation better than circularly "
             "shifted spike trains, p < 0.01). e: box = these cells; text = reliable cells out of all recorded cells in each block.\n"
             "ON / OFF amplitude = change in firing 0-0.5 s after the LED goes on / off vs the 0.5 s before. "
             "ON/OFF index = (ON - OFF) / (ON + OFF), negative amplitudes set to 0. Wilcoxon signed-rank, same cells.",
             fontsize=7.5, color=INK)
    fig.suptitle("03/12/2026: scf across the population - OFF is reduced after the white noise (535-365 nm) and recovers by "
                 "230 min; the first flash after a noise gives a big ON response", x=0.05, ha="left", fontsize=11.5)
    save(fig, "fig_F8_scf_population", "F_white_vs_colour_prediction")
    for s in BLOCKS:
        print(s, cell_m.loc[s].mean().round(2).to_dict(), "idx median", round(idx[s].median(), 2),
              "rel median", round(cs[(cs.stim == s) & cs.cell.isin(cells)].rel.median(), 2), "resp", int(cs[cs.stim == s].resp.sum()))
    print("p off", p_off, "p on", p_on, "p idx", p)


if __name__ == "__main__":
    main()
