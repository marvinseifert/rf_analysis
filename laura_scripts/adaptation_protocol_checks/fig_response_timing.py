"""
Figure (9 Dec 2026): does the full-field stimulus itself adapt the retina? Size AND speed of the responses over repeats.
03/12/2026; cells responsive at the start presentation (build_response_timing.py).
Row 1 (start presentation, before any noise; the only clean one):
  population PSTH after the step, one line per repeat (light -> dark = repeat 1 -> last): raw (Hz) and each repeat scaled to
  its own peak (shape / timing only). scf OFF = 535-365 nm offsets; csteps OFF = decrements >= 50%.
Row 2: per-cell first-spike latency (median over steps, 20-300 ms) per repeat, all four presentations; scf and csteps,
  OFF and ON. Line = median over cells, shading = IQR.
Note: weaker responses cross the spike threshold later, so a later first spike can come from a smaller response rather
than slower kinetics - compare with the peak-scaled PSTHs (shape) in row 1.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d

T = pd.read_pickle("/mnt/mea_nas/Laura/adaptation_protocol_checks/response_timing.pkl")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/adaptation_protocol_checks")
E = np.arange(0, 0.6001, 0.005)
TC = (E[:-1] + 0.0025) * 1000
COND = [("start", "start (0 / 4 min)", "#1b64be"), ("after white noise", "after white noise (92 / 95 min)", "black"),
        ("after colour noise", "after colour noise (230 / 232 min)", "#2e9e6a"),
        ("after 660 nm 4px noise + bar", "after 660 nm 4px noise (406 / 409 min)", "#c0392b")]
GREY, INK = "#999999", "#333333"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def pop_psth(g):
    h = sum(np.histogram(s, E)[0] for s in g.spikes) / len(g) / g.n_steps.iloc[0] / 0.005
    return gaussian_filter1d(h, 2)


def main():
    fig = plt.figure(figsize=(18, 10.5))
    # row 1: start presentation PSTHs per repeat
    for j, (fam, sign, lab) in enumerate((("scf", "OFF", "scf OFF (535-365 nm off)"),
                                          ("csteps", "OFF", "csteps OFF (decrements >= 50%)"))):
        g = T[(T.fam == fam) & (T.sign == sign) & (T.cond == "start")]
        reps = sorted(g.rep.unique())
        cols = plt.cm.Blues(np.linspace(0.35, 1, len(reps)))
        for k, scaled in enumerate((False, True)):
            ax = fig.add_axes([0.05 + (2 * j + k) * 0.235, 0.58, 0.19, 0.32])
            for r, col in zip(reps, cols):
                h = pop_psth(g[g.rep == r])
                if scaled:
                    h = (h - h[-20:].mean()) / (h[:80].max() - h[-20:].mean())
                ax.plot(TC, h, color=col, lw=1.6, label=f"repeat {r + 1}")
                if scaled:
                    ax.axvline(TC[np.argmax(h[:80])], color=col, lw=0.6, ls=":")
            ax.set_xlim(0, 400)
            ax.set_xlabel("time after the step (ms)")
            ax.set_ylabel("scaled to own peak" if scaled else "mean firing (Hz)")
            ax.set_title(f"{'abcd'[2 * j + k]}  {lab}, start:\n    {'shape (each repeat scaled to its peak)' if scaled else 'raw'}",
                         loc="left", fontsize=10)
            if not scaled:
                ax.legend(frameon=False, fontsize=8)
            clean(ax)
    # row 2: first-spike latency per repeat, all presentations
    for j, (fam, sign) in enumerate((("scf", "OFF"), ("scf", "ON"), ("csteps", "OFF"), ("csteps", "ON"))):
        ax = fig.add_axes([0.05 + j * 0.235, 0.08, 0.19, 0.34])
        txt = []
        for cond, lab, col in COND:
            g = T[(T.fam == fam) & (T.sign == sign) & (T.cond == cond)]
            pv = g.pivot(index="cell", columns="rep", values="first_lat").dropna() * 1000
            x = np.arange(1, pv.shape[1] + 1)
            med, q1, q3 = pv.median(), pv.quantile(0.25), pv.quantile(0.75)
            ax.plot(x, med, color=col, marker="o", lw=1.8, label=lab)
            ax.fill_between(x, q1, q3, color=col, alpha=0.08, lw=0)
            d = (pv.iloc[:, -1] - pv.iloc[:, 0])
            p = stats.wilcoxon(d)[1]
            txt.append(f"{lab.split(' (')[0]}: last - first {np.median(d):+.0f} ms (p = {p:.2g})")
        ax.set_xticks(x); ax.set_xlabel("repeat"); ax.set_ylabel("first-spike latency (ms)")
        ax.set_ylim(20, 130)
        ax.set_title(f"{'efgh'[j]}  {fam} {sign}: first-spike latency per repeat", loc="left", fontsize=10)
        ax.text(0.02, 0.98, "\n".join(txt), transform=ax.transAxes, fontsize=7, va="top")
        if j == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="lower left")
        clean(ax)
    fig.text(0.05, 0.005, "Cells responsive at the start (scf 108, csteps 114). First-spike latency = first spike 20-300 ms "
             "after the step, median over steps, per cell. Weaker responses cross threshold later, so latency also depends "
             "on response size.", fontsize=8.5)
    fig.suptitle("03/12/2026: within the start presentation OFF gets ~10% smaller over the repeats but not faster; after the "
                 "white noise OFF is smaller AND ~25 ms later", x=0.05, ha="left", fontsize=12.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_response_timing.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
