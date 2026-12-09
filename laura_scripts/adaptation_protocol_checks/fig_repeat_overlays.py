"""
Figure (9 Dec 2026, Laura): the repeats of each full-field presentation as population-average traces on top of each
other (light -> dark = repeat 1 -> last), 03/12/2026. Rows: scf, csteps. Columns: start; after white noise; after colour
noise; after 660 nm 4px noise + bar. Same cells in every panel (responsive at the start presentation; fff_repeats.pkl).
100 ms bins, light smoothing. Shared y axis per row.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polarspike import Overview
from scipy.ndimage import gaussian_filter1d

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/adaptation_protocol_checks")
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
WL = [660, 610, 560, 535, 500, 460, 420, 365]
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
PRES = {"scf": [(0, "start", "0 min"), (7, "after white noise", "92 min, 0.7 min after"),
                (16, "after colour noise", "230 min, 2.2 min after"), (26, "after 660 nm 4px noise + bar", "406 min, 4.9 min after")],
        "csteps": [(1, "start", "4 min"), (8, "after white noise", "95 min, 3.6 min after"),
                   (17, "after colour noise", "232 min, 5.1 min after"), (27, "after 660 nm 4px noise + bar", "409 min, 7.9 min after")]}
FAM = {"scf": (32.0, 5), "csteps": (40.0, 3)}
BIN = 0.1


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def main():
    rep = pd.read_pickle("/mnt/mea_nas/Laura/adaptation_protocol_checks/fff_repeats.pkl")
    rep = rep[rep.rec == "03/12"]
    rec = Overview.Recording.load(ROOT / "overview")
    fig = plt.figure(figsize=(22, 9.5))
    for row, (fam, pres) in enumerate(PRES.items()):
        dur, n_rep = FAM[fam]
        cells = sorted(rep[(rep.fam == fam) & (rep.cond == "start") & rep.resp].cell.unique())
        cols = plt.cm.Blues(np.linspace(0.3, 1, n_rep))
        axs = []
        for k, (si, cond, when) in enumerate(pres):
            ax = fig.add_axes([0.04 + k * 0.24, 0.55 - row * 0.47, 0.22, 0.33])
            x = rec.get_spikes_triggered([{"stimulus_index": si, "cell_index": int(c)} for c in cells])
            x = x.to_pandas() if hasattr(x, "to_pandas") else x
            edges = np.arange(0, dur + BIN / 2, BIN)
            if fam == "scf":
                for i, c_ in enumerate(WL_COLOUR):
                    ax.axvspan(4 * i, 4 * i + 2, color=c_, alpha=0.1, lw=0)
            else:
                for i, cc in enumerate(CON):
                    if cc > 0:
                        ax.axvspan(2 * i, 2 * i + 2, color="#dddddd", alpha=0.6, lw=0)
            for r in range(n_rep):
                h = np.histogram(x[x.repeat == r].times_triggered, edges)[0] / BIN / len(cells)
                ax.plot(edges[:-1] + BIN / 2, gaussian_filter1d(h, 0.8), color=cols[r], lw=1.1,
                        label=f"repeat {r + 1}" + (" (first flash)" if (fam == "scf" and r == 0) else ""))
            ax.set_xlim(0, dur)
            ax.set_title(f"{'abcd'[k]}{row + 1}  {fam}: {cond}\n     {when}", loc="left", fontsize=10, pad=14)
            ax.set_xlabel("time (s)")
            if k == 0:
                ax.set_ylabel(f"{fam}: mean firing (Hz)\n(n = {len(cells)} cells)")
                ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=1)
            if fam == "scf" and row == 0:
                for i, w in enumerate(WL):
                    ax.text(4 * i + 1, 1.0, str(w), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=6.5, color=WL_COLOUR[i])
            clean(ax)
            axs.append(ax)
            print(fam, si, flush=True)
        top = 1.1 * np.percentile(np.concatenate([l.get_ydata() for a in axs for l in a.get_lines()]), 99.8)
        for a in axs:
            a.set_ylim(0, top)
    fig.text(0.04, 0.005, "Same cells in every panel (responsive at the start). Light -> dark blue = repeat 1 -> last. csteps: "
             "grey = increments; steps go 100, -100, 90, -90 ... 10, -10 %. "
             "y axis capped: d2 repeat 1 has a single 100 ms spike to ~100 Hz at 25.5 s (probably an artefact).", fontsize=9)
    fig.suptitle("03/12/2026: every repeat of each full-field presentation, population average, on top of each other",
                 x=0.04, ha="left", fontsize=13)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_repeat_overlays.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
