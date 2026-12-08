"""
Figure F6 (8 Dec 2026): after the noise, is ON boosted or is OFF reduced? Per cell, against the start block (0 min, no
noise before it). Reads CACHE/fff_features.pkl, fff_consistency.pkl (build_01) and spikes from the overview for the
example cells.

a  scf OFF per LED: change vs the start block (92 and 230 min), same cells (scf-responsive at 0, 92 and 230 min)
b  scf ON per LED: repeat 1 minus repeats 3-5 of the same block (first-repeat effect), at 0, 92 and 230 min
c  csteps (white steps; 3 repeats): increments and decrements per repeat at 0, 95 and 232 min, same cells
d  example cells: scf PSTH, repeat 1 vs mean of repeats 3-5, at 0 / 92 / 230 min
Wilcoxon signed-rank per LED; * p < 0.05.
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

W8 = [str(w) for w in WL]
EXAMPLES = [67, 201, 83]          # big OFF drop at 92 min; big first-flash ON at 92 min; OFF drop without ON boost
SCF = {0: "0 min", 7: "92 min", 16: "230 min"}
CST = {1: "0 min", 8: "95 min", 17: "232 min"}
POS = [f"step_{c}" for c in [100, 90, 80, 70, 60, 50]]
NEG = [f"step_{-c}" for c in [100, 90, 80, 70, 60, 50]]


def same_cells(cons, fam, stims):
    return sorted(set.intersection(*[set(cons[(cons.family == fam) & (cons.stim == s) & cons.resp].cell) for s in stims]))


def star(p):
    return "*" if p < 0.05 else ""


def psth(rec, stim, cell, reps, bin_s=0.1):
    x = rec.get_spikes_triggered([{"stimulus_index": stim, "cell_index": int(cell)}])
    x = x.to_pandas() if hasattr(x, "to_pandas") else x
    bins = np.arange(0, 32 + bin_s / 2, bin_s)
    t = x[x.repeat.isin(reps)].times_triggered.to_numpy(float)
    return bins[:-1] + bin_s / 2, np.histogram(t, bins)[0] / (bin_s * len(reps))


def main():
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    cells = same_cells(cons, "scf", SCF)
    d = f[(f.fam == "scf") & f.stim.isin(SCF) & f.cell.isin(cells)]

    fig = plt.figure(figsize=(16, 12))
    top = fig.add_gridspec(1, 3, left=0.05, right=0.98, top=0.9, bottom=0.6, wspace=0.28)
    x = np.arange(8)

    # a: OFF change vs start
    ax = fig.add_subplot(top[0, 0])
    for k, (s, c) in enumerate([(7, BLOCK_C[1]), (16, BLOCK_C[2])]):
        vals, ps = [], []
        for w in W8:
            q = d.pivot_table(index="cell", columns="stim", values=f"off_{w}")
            diff = q[s] - q[0]
            vals.append(np.median(diff)); ps.append(stats.wilcoxon(diff)[1] if (diff != 0).any() else 1)
        ax.bar(x + (k - 0.5) * 0.4, vals, width=0.38, color=c, label=f"{SCF[s]} minus 0 min")
        for i, (v, p) in enumerate(zip(vals, ps)):
            ax.text(i + (k - 0.5) * 0.4, v - 0.3 if v < 0 else v + 0.1, star(p), ha="center", va="top" if v < 0 else "bottom", fontsize=11)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(x, W8); ax.set_xlabel("scf LED (nm)"); ax.set_ylabel("change in OFF response (Hz, median per cell)")
    for t, c in zip(ax.get_xticklabels(), WL_COLOUR):
        t.set_color(c)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("a  OFF is reduced after the white noise,\n    at 535-365 nm only", loc="left")
    clean(ax)

    # b: ON first-repeat effect
    ax = fig.add_subplot(top[0, 1])
    for k, (s, c) in enumerate([(0, BLOCK_C[0]), (7, BLOCK_C[1]), (16, BLOCK_C[2])]):
        vals, ps = [], []
        for w in W8:
            q = d.pivot_table(index="cell", columns=["stim", "rep"], values=f"on_{w}")
            diff = q[s][0] - q[s][[2, 3, 4]].mean(1)
            vals.append(np.median(diff)); ps.append(stats.wilcoxon(diff)[1] if (diff != 0).any() else 1)
        ax.bar(x + (k - 1) * 0.28, vals, width=0.27, color=c, label=SCF[s])
        for i, (v, p) in enumerate(zip(vals, ps)):
            ax.text(i + (k - 1) * 0.28, v + 0.2, star(p), ha="center", va="bottom", fontsize=11)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(x, W8); ax.set_xlabel("scf LED (nm)"); ax.set_ylabel("ON, repeat 1 minus repeats 3-5 (Hz)")
    for t, c in zip(ax.get_xticklabels(), WL_COLOUR):
        t.set_color(c)
    ax.legend(frameon=False, fontsize=8, loc="upper right", title="scf block", title_fontsize=8)
    ax.set_title("b  The 'ON boost' is only the first flash\n    (660 nm comes first in every repeat)", loc="left")
    clean(ax)

    # c: csteps per repeat
    ax = fig.add_subplot(top[0, 2])
    cc = same_cells(cons, "csteps", CST)
    e = f[(f.fam == "csteps") & f.stim.isin(CST) & f.cell.isin(cc)].copy()
    e["inc"], e["dec"] = e[POS].mean(1), e[NEG].mean(1)
    for k, (s, lab) in enumerate(CST.items()):
        for what, ls, mk in [("dec", "-", "o"), ("inc", "--", "s")]:
            m = e[e.stim == s].groupby(["cell", "rep"])[what].mean().groupby(level=1).median()
            ax.plot(m.index + 1 + k * 0.04, m.values, ls, marker=mk, color=BLOCK_C[k], ms=5,
                    label=f"{lab} {'decrements (OFF)' if what == 'dec' else 'increments (ON)'}")
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("csteps repeat (40 s each)"); ax.set_ylabel("response (Hz, median per cell)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", ncol=2)
    ax.set_title(f"c  csteps: OFF also reduced 3.6-5.6 min after\n    the white noise; no ON boost ({len(cc)} cells)", loc="left")
    clean(ax)

    fig.text(0.05, 0.52, f"a, b: same {len(cells)} cells (scf-responsive at 0, 92 and 230 min); * p < 0.05 (Wilcoxon). "
             "OFF / ON = change in firing 0-0.5 s after the light goes off / on vs the 0.5 s before.",
             fontsize=8, color=INK)

    # d: examples
    rec = Overview.Recording.load(ROOT / "overview")
    bot = fig.add_gridspec(3, len(EXAMPLES), left=0.05, right=0.98, top=0.47, bottom=0.05, hspace=0.45, wspace=0.18)
    for j, c in enumerate(EXAMPLES):
        ymax = 0
        axs = []
        for i, s in enumerate(SCF):
            ax = fig.add_subplot(bot[i, j])
            for k, col in enumerate(WL_COLOUR):
                ax.axvspan(4 * k, 4 * k + 2, color=col, alpha=0.13, lw=0)
            t, late = psth(rec, s, c, [2, 3, 4])
            _, first = psth(rec, s, c, [0])
            ax.plot(t, late, color=OFF_C, lw=0.9, label="repeats 3-5 (mean)")
            ax.plot(t, first, color="black", lw=0.9, label="repeat 1")
            ymax = max(ymax, first.max(), late.max())
            ax.set_xlim(0, 32)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(f"{SCF[s]}\nHz", fontsize=8)
            if i == 0:
                ax.set_title(f"d  Cell {c}" if j == 0 else f"Cell {c}", loc="left")
                for k, w in enumerate(W8):
                    ax.text(4 * k + 1, 1.0, w, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5,
                            color=WL_COLOUR[k])
            if i == 2:
                ax.set_xlabel("time in scf repeat (s); coloured = LED on (2 s)", fontsize=8)
            if i == 0 and j == len(EXAMPLES) - 1:
                ax.legend(frameon=False, fontsize=7, loc="upper right")
            clean(ax)
            axs.append(ax)
        for ax in axs:
            ax.set_ylim(0, ymax * 1.05)

    fig.suptitle("03/12/2026: after the noise, OFF responses are reduced (white noise only, mid/short wavelengths); "
                 "the 'ON boost' is a big response to the first flash", x=0.05, ha="left", fontsize=11.5)
    save(fig, "fig_F6_on_boost_vs_off_reduction", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
