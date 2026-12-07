"""
Figure B3 - the 6 categories (made as explore_categories_0312 on 7 Dec 2026): per category, scf light-ON and light-OFF tuning at
0 / 92 / 230 min, csteps responses, and mean scf / csteps responses (each cell scaled to its max; top to bottom 0, 92, 230 min).
Reads CACHE: categories.pkl (build_02), fff_consistency.pkl (build_01).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

from config import CACHE, save

SUB = "B_fullfield_changes"
D = pd.read_pickle(CACHE / "categories.pkl"); C = pd.read_pickle(CACHE / "fff_consistency.pkl")
ORDER = sorted(D.cat.unique())
WL = [660, 610, 560, 535, 500, 460, 420, 365]; WC = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
BL = {0: ("0 min", "#9dc8f7", "--"), 1: ("92 min (after white noise)", "#7a7a7a", ":"), 2: ("230 min (after colour noise)", "#1b64be", "-")}
CSS = {0: 1, 1: 8, 2: 17}; SCS = {0: 0, 1: 7, 2: 16}
P = C.set_index(["family", "stim", "cell"]).psth
INK, GREY, GRID, ONC, OFFC = "#333333", "#999999", "#e3e3e3", "#f2a600", "#257de0"
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig = plt.figure(figsize=(24, 3.3 * len(ORDER) + 1.5)); gs = fig.add_gridspec(len(ORDER) + 1, 5, width_ratios=[1, 1, .75, 2.1, 2.3], height_ratios=[.35] + [1] * len(ORDER))
# stimulus strips
a = fig.add_subplot(gs[0, 3])
for k, col in enumerate(WC): a.axvspan(4 * k, 4 * k + 2, color=col, alpha=.6); a.text(4 * k + 1, .5, str(WL[k]), ha="center", va="center", fontsize=7, color="w")
a.set_xlim(0, 32); a.set_yticks([]); a.set_xticks([]); a.set_title("scf (2 s colour, 2 s dark)", fontsize=9)
a = fig.add_subplot(gs[0, 4]); tt = np.linspace(0, 40, 4001); a.plot(tt, [CON[min(int(x // 2), 19)] for x in tt], color=INK, lw=.8)
a.set_xlim(0, 40); a.set_yticks([]); a.set_xticks([]); a.set_title("csteps (contrast steps from grey)", fontsize=9)
for j in range(3): fig.add_subplot(gs[0, j]).axis("off")
for i, cat in enumerate(ORDER):
    g = D[D.cat == cat]; n = len(g)
    for j, kind in enumerate(["on", "off"]):
        a = fig.add_subplot(gs[i + 1, j])
        for b, (lab, col, ls) in BL.items():
            m = [g[f"{kind}{w}_{b}"].mean() for w in WL]; s = [g[f"{kind}{w}_{b}"].sem() for w in WL]
            a.errorbar(WL, m, s, color=col, ls=ls, marker="o", ms=4, lw=2, capsize=2)
        a.axhline(0, color=GREY, lw=.8); a.set_xlim(680, 345); a.set_xticks([660, 560, 460, 365]); a.grid(axis="y", color=GRID, lw=.6)
        for s_ in ("top", "right"): a.spines[s_].set_visible(False)
        a.set_title(f"scf {'light-on' if kind == 'on' else 'light-off'} (Hz)", fontsize=9, loc="left")
        if j == 0: a.set_ylabel(f"{cat}\nn = {n} cells", fontsize=10.5, color=INK, fontweight="bold")
        if i == len(ORDER) - 1: a.set_xlabel("LED (nm), long -> short")
    a = fig.add_subplot(gs[i + 1, 2]); x = np.arange(3)
    a.bar(x - .18, [g[f"cs_on_{b}"].mean() for b in range(3)], .34, color=ONC, yerr=[g[f"cs_on_{b}"].sem() for b in range(3)], label="brighter steps")
    a.bar(x + .18, [g[f"cs_off_{b}"].mean() for b in range(3)], .34, color=OFFC, yerr=[g[f"cs_off_{b}"].sem() for b in range(3)], label="darker steps")
    a.set_xticks(x); a.set_xticklabels(["0", "92", "230"]); a.axhline(0, color=GREY, lw=.8)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    a.set_title("csteps response (Hz)", fontsize=9, loc="left")
    if i == len(ORDER) - 1: a.set_xlabel("time in recording (min)")
    if i == 0: a.legend(fontsize=7, frameon=False)
    for j, (fam, SS, dur) in enumerate([("scf", SCS, 32), ("csteps", CSS, 40)]):
        a = fig.add_subplot(gs[i + 1, 3 + j]); off = 0
        for b in (2, 1, 0):
            tr = []
            for c in g.index:
                ps = [P.get((fam, SS[bb], c)) for bb in range(3)]
                if any(p is None for p in ps): continue
                mx = max(np.max(p) for p in ps) + 1e-9; tr.append(gaussian_filter1d(ps[b] / mx, 1))
            if tr:
                m = np.mean(tr, 0); t = np.arange(len(m)) * .1
                a.plot(t, m + off, color=BL[b][1], lw=1.3); a.text(dur * 1.005, off + .05, BL[b][0].split(" (")[0], fontsize=7, color=BL[b][1])
            off += .75
        if fam == "scf":
            for k, col in enumerate(WC): a.axvspan(4 * k, 4 * k + 2, color=col, alpha=.12, lw=0)
        else:
            for k, cc in enumerate(CON): a.axvspan(2 * k, 2 * k + 2, color="#fff2cc" if cc > 0 else "#e6eefb", lw=0, zorder=0)
        a.set_xlim(0, dur); a.set_yticks([]); a.set_title(f"mean {fam} response (each cell scaled to its max); top to bottom: 0, 92, 230 min", fontsize=8.5, loc="left")
        for s_ in ("top", "right", "left"): a.spines[s_].set_visible(False)
        if i == len(ORDER) - 1: a.set_xlabel("time (s)")
fig.legend(handles=[Line2D([], [], color=BL[b][1], ls=BL[b][2], lw=2, marker="o", label=BL[b][0]) for b in range(3)], loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(.01, .995))
fig.text(.5, .002, "03/12/2026, all LEDs 5 nW. 81 cells with reliable scf responses in >= 2 of the 0 / 92 / 230 min blocks, grouped by how their scf (long/medium/short ON and OFF) and csteps "
         "responses change (hierarchical clustering, 6 groups). 92 min = 44 s after 70 min of white noise; 230 min = 2 min after the colour noise. csteps shading: yellow = brighter, blue = darker step.",
         ha="center", fontsize=8, color="#666666")
fig.tight_layout(rect=[0, .01, 1, .985])
save(fig, "fig_B3_categories", SUB)
