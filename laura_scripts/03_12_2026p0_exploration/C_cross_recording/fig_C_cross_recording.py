"""
Figure C - full-field responses across recordings: colour balance and ON/OFF balance change with light history.

a  colour balance (660+610 vs 420+365 nm) of scf responses, first block vs later blocks, per recording
b  when the colour balance changes (difference from the first block over time)
c, d  ON/OFF balance (scf, csteps), first vs later
e  brief ON shift straight after long noise: first scf repeat vs the whole block, against the gap after the noise
f  notes
Two groups (Laura, 7 Dec 2026): not dark-adapted with RPE on (03/12, 02/12/2026, 07/08, 12/08, 14/08/2026) and
dark-adapted with RPE off (all others). Excluded: ablation / KO / special recordings (recording_meta.csv), 15/01/2026
(UV LED not working), 14/08 Phase_01, blocks with < 20 reliably responding cells.
Reads CACHE/cross_recording.csv (build_04).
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
from scipy.stats import wilcoxon

from config import CACHE, GREY, GRID, INK, save

SUB = "C_cross_recording"
D = pd.read_csv(CACHE / "cross_recording.csv")
BLUE, GREEN = "#257de0", "#008a17"
D = D[~((D.recording == "14_08_2026") & (D.phase == "Phase_01"))]; D = D[(D.n_resp >= 20) & (D.recording != "15_01_2026")]
NOT_DARK = {"03_12_2026", "07_08_2026", "12_08_2026", "14_08_2026", "02_12_2026"}   # not dark-adapted, RPE on
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
fig, axs = plt.subplots(2, 3, figsize=(18, 11.5))
def style(a):
    a.axhline(0, color=GREY, lw=1, zorder=1); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
def enc(r): return (GREEN if r in NOT_DARK else BLUE), "o"
def note(a, txt): a.text(.02, .02, txt, transform=a.transAxes, fontsize=9, color=INK, va="bottom", bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=.4"))
def slope(a, fam, col, ylabel, title):
    F = D[D.fam == fam]; ch = []
    for (r, p), g in F.groupby(["recording", "phase"]):
        g = g.sort_values("t_min")
        if len(g) < 2 or g.t_min.iloc[0] > 10 or g[col].isna().all(): continue
        c, m = enc(r); s, l = g[col].iloc[0], g[col].iloc[1:].mean(); ch.append(l - s)
        a.plot([0, 1], [s, l], color=c, lw=2, alpha=.8, zorder=2); a.plot([0, 1], [s, l], m, color=c, ms=8, mec="white", mew=2, zorder=3)
        if r in NOT_DARK: a.text(1.05, l, r.replace("_", "/"), fontsize=7.5, color=INK, va="center")
    style(a); a.set_xticks([0, 1]); a.set_xticklabels(["first block\n(start of recording)", "later blocks\n(mean)"]); a.set_xlim(-.2, 1.5)
    a.set_ylabel(ylabel); a.set_title(title, loc="left", color=INK); ch = np.array(ch)
    return ch
# A colour balance
ch = slope(axs[0, 0], "scf", "red_uv", "colour balance of scf responses\n+1 = red (660+610 nm) only, -1 = violet/UV (420+365 nm) only",
           "a  Colour balance: start vs later")
axs[0, 0].set_ylim(-0.85, 0.2)
note(axs[0, 0], f"Later blocks are more red-leaning in {np.sum(ch > .05)} of {len(ch)} recordings\n"
                f"(median difference +{np.median(ch):.2f}; this many by chance: p = {wilcoxon(ch).pvalue:.4f})")
# B colour balance difference from start over time
a = axs[0, 1]; pts = []
for (r, p), g in D[D.fam == "scf"].groupby(["recording", "phase"]):
    g = g.sort_values("t_min")
    if len(g) < 2 or g.t_min.iloc[0] > 10: continue
    c, m = enc(r); t = g.t_min.values / 60; d = g.red_uv.values - g.red_uv.values[0]
    a.plot(t, d, "-", color=c, lw=1.5, alpha=.45, zorder=2); a.plot(t[1:], d[1:], m, color=c, ms=7, mec="white", mew=1.5, zorder=3)
    if r not in NOT_DARK: pts += list(zip(t[1:], d[1:]))
P = np.array(pts); bins = [0, 1.5, 2.5, 4, 8]; mids, meds = [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    s = P[(P[:, 0] > lo) & (P[:, 0] <= hi), 1]
    if len(s): mids.append((lo + hi) / 2); meds.append(np.median(s))
a.plot(mids, meds, "-s", color=INK, lw=2.5, ms=8, zorder=4, label="median, dark-adapted")
style(a); a.set_xlabel("time in recording (h)"); a.set_ylabel("difference in colour balance from the first block\n(+ = more red-leaning)")
a.set_title("b  When the colour balance changes", loc="left", color=INK); a.legend(fontsize=8, frameon=False, loc="upper right")
a.set_ylim(-0.42, 0.6)
note(a, "Most of the shift happens in the first ~2-3 h, then it levels off.\nFew blocks fall in the first hour, so the exact timing is uncertain.")
# C, D ON/OFF
ch = slope(axs[0, 2], "scf", "oi_mean", "scf ON/OFF index\n+1 = ON only, -1 = OFF only", "c  ON/OFF balance (scf): start vs later")
axs[0, 2].set_ylim(-0.75, 0.65)
note(axs[0, 2], f"No common direction (less OFF later in {np.sum(ch > .05)}, more OFF in {np.sum(ch < -.05)}).\n"
                "Non-dark-adapted retinas (green) start ON-biased\nand settle to OFF-dominated levels.")
ch = slope(axs[1, 0], "csteps", "oi_mean", "csteps ON/OFF index\n+1 = ON only, -1 = OFF only", "d  ON/OFF balance (csteps): start vs later")
axs[1, 0].set_ylim(-0.9, 0.55)
note(axs[1, 0], "Each retina keeps its own ON/OFF level;\nonly the non-dark-adapted ones (green) shift clearly.")
# E after-effect
a = axs[1, 1]; S = D[(D.fam == "scf") & D.before.str.contains("shuffle|px_", na=False)].copy(); S["d"] = S.oi_rep1 - S.oi_mean
for _, r in S.iterrows():
    c, m = enc(r.recording); a.plot(r.gap_min, r.d, m, color=c, ms=8, mec="white", mew=1.5, zorder=3)
    if r.d > .15: a.text(r.gap_min * 1.15, r.d, r.recording.replace("_", "/"), fontsize=8, color=INK, va="center")
a.set_xscale("log"); style(a); a.set_xlabel("gap between the end of the noise and the scf (min, log scale)")
a.set_ylabel("difference in ON/OFF index between\nthe first scf repeat and the whole block (+ = first repeat more ON)")
a.set_title("e  Brief ON shift straight after long noise", loc="left", color=INK)
note(a, f"Clear only in 2 of {np.sum(S.gap_min < 1)} blocks that start < 1 min after noise.\nWith longer gaps it is absent.")
a = axs[1, 2]; a.axis("off")
a.text(0, .95, "f  What this shows", fontsize=11, color=INK, va="top")
a.text(0, .85, "- Recordings get more red-leaning over time (a, b): the\n  short-wavelength (UV/violet) share of responses falls,\n"
       "  mostly within the first 2-3 h.\n- ON/OFF balance has no common direction (c, d), except\n  retinas that were not dark-adapted (green), which\n"
       "  start ON-biased and settle.\n- Long noise just before the scf gives a short ON shift\n  in the good recordings only (e; 03/12, 05/03).\n"
       "- Most recordings deteriorate, so effects of light\n  history are clearest in the good ones (03/12, 05/11).", fontsize=9.5, color=INK, va="top", linespacing=1.5)
handles = [Line2D([], [], color=BLUE, marker="o", lw=2, mec="white", mew=2, ms=8, label="dark-adapted, RPE off"),
           Line2D([], [], color=GREEN, marker="o", lw=2, mec="white", mew=2, ms=8, label="not dark-adapted, RPE on")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, .995), title="Panels a-e: one line or point per recording")
fig.text(.5, .005, "20-21 recordings with >= 20 cells responding reliably to scf/csteps (ablation, KO and 15/01/2026 [UV LED not working] excluded). "
         "RPE and adaptation from stimuli.txt; two groups: not dark-adapted with RPE on (03/12, 07/08, 12/08, 14/08) / everything else dark-adapted with RPE off. Labelled: not dark-adapted, RPE on.", ha="center", fontsize=8, color="#666666")
fig.suptitle("Figure C  Across recordings: full-field responses depend on light history", fontsize=13, x=.01, ha="left", y=.995)
fig.tight_layout(rect=[0, .02, 1, .92])
save(fig, "fig_C_cross_recording", SUB)
