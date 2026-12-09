"""
Figures (9 Dec 2026, Laura): one figure per presentation of the scf + csteps (03/12/2026: start 0/4 min, 92/95 min after the
white noise, 230/232 min after the colour noise, 406/409 min after the 660 nm 4px noise + bar), same cells and axes in all.
Each row: population PSTH of every repeat, stacked one under the other (shared y axis), then the OFF and ON tuning curves
of every repeat (mean ± SEM over cells; light -> dark blue = repeat 1 -> last; OFF and ON share a y axis).
Cells responsive at the start (fff_repeats.pkl): scf 108, csteps 114. Response = Hz change 0-0.5 s after the step vs the
0.5 s before. PSTH: 100 ms bins, light smoothing.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polarspike import Overview
from scipy.ndimage import gaussian_filter1d

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/adaptation_protocol_checks")
D = pd.read_pickle("/mnt/mea_nas/Laura/adaptation_protocol_checks/fff_repeats.pkl")
D = D[D.rec == "03/12"]
PRES = {"start": dict(scf=(0, "0 min"), csteps=(1, "4 min"), tag="start", title="start of the recording (before any noise)"),
        "after white noise": dict(scf=(7, "92 min, 0.7 min after the noise"), csteps=(8, "95 min, 3.6 min after the noise"),
                                  tag="92min", title="after the 32px white noise"),
        "after colour noise": dict(scf=(16, "230 min, 2.2 min after the noise"), csteps=(17, "232 min, 5.1 min after the noise"),
                                   tag="230min", title="after the colour noise"),
        "after 660 nm 4px noise + bar": dict(scf=(26, "406 min, 4.9 min after the noise"),
                                             csteps=(27, "409 min, 7.9 min after the noise"), tag="406min",
                                             title="after the 660 nm 4px noise + 4px bar")}
# fixed axes so the four presentations can be compared directly
YLIM = {"scf": dict(psth=30, tune=(-2.5, 16)), "csteps": dict(psth=35, tune=(-1.5, 19))}
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
GREY = "#999999"
BIN = 0.1
SPEC = {"scf": dict(stim=0, dur=32.0, when="0 min", off=[f"off_{w}" for w in WL], on=[f"on_{w}" for w in WL],
                    x=np.arange(8), xl=[str(w) for w in WL], xlab="LED (nm)"),
        "csteps": dict(stim=1, dur=40.0, when="4 min", off=[f"step_{-l}" for l in LEV], on=[f"step_{l}" for l in LEV],
                       x=np.array(LEV), xl=[str(l) for l in LEV], xlab="contrast (%)")}


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def main(cond="start"):
    pr = PRES[cond]
    rec = Overview.Recording.load(ROOT / "overview")
    fig = plt.figure(figsize=(20, 11))
    for row, (fam, sp) in enumerate(SPEC.items()):
        sp = dict(sp, stim=pr[fam][0], when=pr[fam][1])
        cells = sorted(D[(D.fam == fam) & (D.cond == "start") & D.resp].cell.unique())   # same cells in every figure
        d = D[(D.fam == fam) & (D.cond == cond) & D.cell.isin(cells)]
        reps = sorted(d.rep.unique())
        cols = plt.cm.Blues(np.linspace(0.35, 1, len(reps)))
        y0, h = 0.53 - row * 0.47, 0.36
        # stacked PSTHs
        x = rec.get_spikes_triggered([{"stimulus_index": sp["stim"], "cell_index": int(c)} for c in cells])
        x = x.to_pandas() if hasattr(x, "to_pandas") else x
        edges = np.arange(0, sp["dur"] + BIN / 2, BIN)
        hh = h / len(reps)
        axs = []
        for k, r in enumerate(reps):
            ax = fig.add_axes([0.05, y0 + h - (k + 1) * hh + 0.004, 0.4, hh - 0.008])
            if fam == "scf":
                for i, c_ in enumerate(WL_COLOUR):
                    ax.axvspan(4 * i, 4 * i + 2, color=c_, alpha=0.12, lw=0)
                    if k == 0:
                        ax.text(4 * i + 1, 1.02, str(WL[i]), transform=ax.get_xaxis_transform(), ha="center",
                                va="bottom", fontsize=7, color=c_)
            else:
                for i, cc in enumerate(CON):
                    ax.axvspan(2 * i, 2 * i + 2, color="#cccccc" if cc > 0 else "white", alpha=0.6, lw=0)
                    if k == 0 and cc > 0:
                        ax.text(2 * i + 1, 1.02, f"±{cc}", transform=ax.get_xaxis_transform(), ha="center",
                                va="bottom", fontsize=7, color="#555555")
            hist = np.histogram(x[x.repeat == r].times_triggered, edges)[0] / BIN / len(cells)
            ax.plot(edges[:-1] + BIN / 2, gaussian_filter1d(hist, 0.8), color=cols[k], lw=1.1)
            ax.text(1.005, 0.5, f"rep {r + 1}", transform=ax.transAxes, fontsize=8.5, va="center", color=cols[k],
                    fontweight="bold")
            ax.set_xlim(0, sp["dur"]); ax.tick_params(labelsize=7)
            if k < len(reps) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (s)")
            if k == len(reps) // 2:
                ax.set_ylabel("mean firing (Hz)")
            clean(ax)
            axs.append(ax)
        for a in axs:
            a.set_ylim(0, YLIM[fam]["psth"])
        axs[0].set_title(f"{'ad'[row]}  {fam}, {sp['when']}: population PSTH of each repeat (n = {len(cells)} cells)",
                         loc="left", fontsize=10.5, pad=16)
        # tuning curves
        taxs = []
        for j, (key, lab, lc) in enumerate((("off", "OFF", "#2580e0"), ("on", "ON", "#b07800"))):
            ax = fig.add_axes([0.52 + j * 0.245, y0, 0.2, h])
            for r, c in zip(reps, cols):
                v = d[d.rep == r][sp[key]]
                ax.errorbar(sp["x"] + (r - (len(reps) - 1) / 2) * (0.06 if fam == "scf" else 0.6), v.mean(), v.sem(),
                            color=c, marker="o", ms=4, lw=1.6, capsize=2, label=f"repeat {r + 1}")
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set_xticks(sp["x"], sp["xl"], fontsize=8.5)
            if fam == "scf":
                for t, c in zip(ax.get_xticklabels(), WL_COLOUR):
                    t.set_color(c)
            ax.set_xlabel(sp["xlab"]); ax.set_ylabel(f"{lab} response (Hz)")
            ax.set_title(f"{'bcef'[2 * row + j]}  {fam} {lab} tuning per repeat (mean ± SEM)", loc="left", fontsize=10.5,
                         color=lc)
            if j == 0:
                ax.legend(frameon=False, fontsize=8.5, loc="upper left" if fam == "csteps" else "upper right")
            clean(ax)
            taxs.append(ax)
        for a in taxs:
            a.set_ylim(*YLIM[fam]["tune"])
        print(fam, flush=True)
    fig.text(0.05, 0.005, "Same cells and axes in all four presentation figures (cells responsive at the start). scf: coloured = LED on (2 s), then 2 s dark. csteps: "
             "grey = increment, white = decrement (100, -100, 90, -90 ... 10, -10 %). Response = Hz change 0-0.5 s after "
             "the step vs the 0.5 s before.", fontsize=8.5)
    fig.suptitle(f"03/12/2026, {pr['title']}: scf and csteps repeat by repeat - traces and ON / OFF tuning",
                 x=0.05, ha="left", fontsize=13)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"fig_presentation_{pr['tag']}.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    for c in PRES:
        main(c)
