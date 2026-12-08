"""
Figure F9 (8 Dec 2026): scf and csteps population responses and tuning in one figure (combines F7 a/f and F8 a/f).
Row 1 scf (0 / 92 / 230 min; same cells responsive in all three): population PSTH per block (repeat 1 black, repeats 2-5
blue), OFF and ON spectral tuning curves. Row 2 csteps (0 / 95 / 232 min; same cells): population PSTH per block
(3 repeats), OFF and ON contrast-response curves. Reads CACHE/fff_features.pkl, fff_consistency.pkl (build_01) and
spikes from the overview. Amplitude = change in firing 0-0.5 s after the step vs the 0.5 s before (Hz).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polarspike import Overview
from scipy import stats

from config import BLOCK_C, CACHE, CON, GREY, INK, ROOT, WL, WL_COLOUR, clean, save

W8 = [str(w) for w in WL]
FAM = {"scf": dict(blocks={0: "0 min", 7: "92 min", 16: "230 min"}, n_rep=5, dur=32,
                   noise_end={7: (91.69, "white noise"), 16: (227.32, "colour noise")}),
       "csteps": dict(blocks={1: "0 min", 8: "95 min", 17: "232 min"}, n_rep=3, dur=40,
                      noise_end={8: (91.69, "white noise"), 17: (227.32, "colour noise")})}
LEV = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
BIN = 0.1
REP_C5 = ["#000000", "#9dc8f7", "#5fa3ee", "#257de0", "#0b2f5e"]
REP_C3 = ["#000000", "#5fa3ee", "#0b2f5e"]


def same_cells(cons, fam, blocks):
    c = cons[cons.family == fam]
    return sorted(set.intersection(*[set(c[(c.stim == s) & c.resp].cell) for s in blocks]))


def psths(rec, stim, cells, n_rep, dur):
    x = rec.get_spikes_triggered([{"stimulus_index": stim, "cell_index": int(c)} for c in cells])
    x = x.to_pandas() if hasattr(x, "to_pandas") else x
    bins = np.arange(0, dur + BIN / 2, BIN)
    out = np.zeros((n_rep, len(bins) - 1))
    for r in range(n_rep):
        out[r] = np.histogram(x[x.repeat == r].times_triggered, bins)[0] / BIN / len(cells)
    return bins[:-1] + BIN / 2, out


def tuning(ax, d, blocks, cols, xs, ref_stim, test_stim):
    base = d[d.stim == ref_stim].groupby("cell")[cols].mean()
    for k, s in enumerate(blocks):
        pc = d[d.stim == s].groupby("cell")[cols].mean()
        m, se = pc.mean().to_numpy(), pc.sem().to_numpy()
        ax.errorbar(xs, m, se, color=BLOCK_C[k], marker="o", ms=3.5, lw=1.6, capsize=2, label=blocks[s])
        if s != ref_stim:      # paired test vs the start block: 92/95 min star below (grey), 230/232 min star above (blue)
            for j, c in enumerate(cols):
                diff = (pc[c] - base[c]).dropna()
                if (diff != 0).any() and stats.wilcoxon(diff)[1] < 0.05:
                    if k == 1:
                        ax.text(xs[j], m[j] - se[j] - 0.5, "*", ha="center", va="top", fontsize=12, color=BLOCK_C[1])
                    else:
                        ax.text(xs[j], m[j] + se[j] + 0.2, "*", ha="center", va="bottom", fontsize=12, color=BLOCK_C[k],
                                fontweight="bold")
    ax.axhline(0, color=GREY, lw=0.6)


def main():
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    rec = Overview.Recording.load(ROOT / "overview")
    sdf = rec.dataframes["stimulus_df"].set_index("stimulus_index")

    fig = plt.figure(figsize=(19, 10))
    # scf row: 3 PSTHs + OFF all / OFF reps 2-5 / ON all / ON reps 2-5; csteps row: 3 PSTHs + OFF / ON
    G = [fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.75, 0.75], left=0.045, right=0.985, top=0.88,
                          bottom=0.57, wspace=0.24),
         fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.75, 0.75], left=0.045, right=0.985, top=0.46, bottom=0.1,
                          wspace=0.24)]
    for row, (fam, cfg) in enumerate(FAM.items()):
        blocks = cfg["blocks"]
        cells = same_cells(cons, fam, blocks)
        pst = {s: psths(rec, s, cells, cfg["n_rep"], cfg["dur"]) for s in blocks}
        ymax = max(p.max() for _, p in pst.values()) * 1.1
        for j, s in enumerate(blocks):
            ax = fig.add_subplot(G[row][0, j])
            if fam == "scf":
                for k, col in enumerate(WL_COLOUR):
                    ax.axvspan(4 * k, 4 * k + 2, color=col, alpha=0.13, lw=0)
                    ax.text(4 * k + 1, 1.0, W8[k], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=7, color=col)
            else:
                for k, c in enumerate(CON):
                    ax.axvspan(2 * k, 2 * k + 2, color=str(0.5 + 0.5 * c / 100),   # +100% white, -100% black
                               alpha=0.3, lw=0)
                    if k % 2 == 0:
                        ax.text(2 * k + 2, 1.0, f"±{c}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                                fontsize=6.5, color=INK)
            t, p = pst[s]
            cols = REP_C5 if cfg["n_rep"] == 5 else REP_C3
            for r in range(cfg["n_rep"]):
                ax.plot(t, p[r], color=cols[r], lw=0.9 if r == 0 else 0.7, zorder=3 if r == 0 else 2,
                        label=f"repeat {r + 1}" if r < 2 else ("repeats 3-5" if r == 2 and cfg["n_rep"] == 5 else
                                                               (f"repeat {r + 1}" if cfg["n_rep"] == 3 else None)))
            start = sdf.loc[s, "begin_fr"] / sdf.loc[s, "sampling_freq"] / 60
            if s in cfg["noise_end"]:
                te, name = cfg["noise_end"][s]
                ttl = f"{blocks[s]}: {start - te:.1f} min after the {name}"
            else:
                ttl = f"{blocks[s]}: start (no noise before)"
            ax.set_title(("a  scf  " if row == 0 else "d  csteps  ") * (j == 0) + ttl, loc="left", fontsize=9.5, pad=13)
            ax.set_xlim(0, cfg["dur"]); ax.set_ylim(0, ymax)
            ax.set_xlabel("time in repeat (s)" + ("; coloured = LED on" if fam == "scf" else "; grey level = contrast"),
                          fontsize=8)
            if j == 0:
                ax.set_ylabel(f"rate (Hz, mean of {len(cells)} cells)", fontsize=8.5)
                ax.legend(frameon=False, fontsize=7, loc="upper right")
            ax.tick_params(labelsize=7.5)
            clean(ax)

        d = f[(f.fam == fam) & f.stim.isin(blocks) & f.cell.isin(cells)]
        ref, test = list(blocks)[0], list(blocks)[1]
        if fam == "scf":
            wl = np.array(WL, float)
            panels = [("off", "2-5", "b"), ("on", "2-5", "c")]   # repeat 1 left out (first-flash artefact at 660 nm)
            tun_axes = []
            for i, (what, reps, letter) in enumerate(panels):
                ax = fig.add_subplot(G[row][0, 3 + i])
                tun_axes.append(ax)
                dd = d if reps == "all" else d[d.rep >= 1]
                tuning(ax, dd, blocks, [f"{what}_{w}" for w in W8], wl, ref, test)
                ax.set_xlim(wl.max() + 15, wl.min() - 15)
                ax.set_xticks(wl, W8, fontsize=6.5, rotation=90)
                for tl, c in zip(ax.get_xticklabels(), WL_COLOUR):
                    tl.set_color(c)
                ax.set_xlabel("LED (nm)", fontsize=8)
                ax.set_ylabel(f"{what.upper()} response (Hz)", fontsize=8)
                ax.set_title(f"{letter}  scf {what.upper()} spectral tuning (repeats 2-5)", loc="left", fontsize=9.5)
                if i == 0:
                    ax.legend(frameon=False, fontsize=7, loc="upper left")
                ax.tick_params(labelsize=7.5)
                clean(ax)
        else:
            tun_axes = []
            for i, (sign, lab) in enumerate([(-1, "OFF (decrements)"), (1, "ON (increments)")]):
                ax = fig.add_subplot(G[row][0, 3 + i])
                tun_axes.append(ax)
                tuning(ax, d, blocks, [f"step_{sign * c}" for c in LEV], LEV, ref, test)
                ax.set_xticks(LEV, [str(v) for v in LEV], fontsize=6.5)
                ax.set_xlabel("step size (% contrast)", fontsize=8); ax.set_ylabel(f"{'OFF' if sign < 0 else 'ON'} response (Hz)", fontsize=8)
                ax.set_title(f"{'ef'[i]}  csteps {'OFF' if sign < 0 else 'ON'} contrast tuning", loc="left", fontsize=9.5)
                if i == 0:
                    ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=1)
                ax.tick_params(labelsize=7.5)
                clean(ax)
        # OFF and ON tuning on the same scale (Laura 8 Dec: shows that ON responses are smaller)
        lo = min(t.get_ylim()[0] for t in tun_axes); hi = max(t.get_ylim()[1] for t in tun_axes)
        for t in tun_axes:
            t.set_ylim(lo, hi)

    fig.text(0.045, 0.012, "Same cells within each row (reliable in all three blocks of that stimulus: scf 53 cells, csteps "
             "71 cells). Tuning: mean ± SEM over cells; * differs from 0 min (Wilcoxon, p < 0.05): grey below = 92/95 min, blue above = 230/232 min. "
             "Response = change in firing 0-0.5 s after the step vs the 0.5 s before.\nscf tuning: repeats 2-5 (repeat 1 left out: "
             "first-flash artefact at 660 nm after each noise block).", fontsize=8, color=INK)
    fig.suptitle("03/12/2026: full-field responses before and after the noise, and ON/OFF tuning curves",
                 x=0.045, ha="left", fontsize=12)
    save(fig, "fig_F9_fff_population_combined", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
