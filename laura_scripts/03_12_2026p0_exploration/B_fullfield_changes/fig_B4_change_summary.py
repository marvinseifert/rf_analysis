"""
Figure B4 - summary of how cells change (made as explore_summary_0312 on 7 Dec 2026): A/B cell-type transitions 0 -> 92 and
0 -> 230 min; C/D mean wavelength of OFF / ON responses per cell; E long vs short balance; F scf vs csteps change in ON/OFF
index; G overall responsiveness and H baseline firing per category.
Reads CACHE: categories.pkl (build_02).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from config import CACHE, save

SUB = "B_fullfield_changes"
D = pd.read_pickle(CACHE / "categories.pkl")
WL = [660, 610, 560, 535, 500, 460, 420, 365]; GRP = {"long": [660, 610], "medium": [560, 535, 500], "short": [460, 420, 365]}
INK, GREY, GRID = "#333333", "#999999", "#e3e3e3"
CATS = sorted(D.cat.unique()); CC = dict(zip(CATS, ["#257de0", "#00b894", "#7a7a7a", "#f2a600", "#f47230", "#0e3d7e"]))
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
TY = ["OFF", "ON-OFF", "ON", "opponent", "weak"]
fig = plt.figure(figsize=(21, 13)); gs = fig.add_gridspec(2, 4)
for j, (b0, b1, lab) in enumerate([(0, 1, "0 -> 92 min (after white noise)"), (0, 2, "0 -> 230 min (after colour noise)")]):
    a = fig.add_subplot(gs[0, j]); T = pd.crosstab(pd.Categorical(D[f"type_{b0}"], TY), pd.Categorical(D[f"type_{b1}"], TY), dropna=False)
    a.imshow(T.values, cmap="Blues"); a.set_xticks(range(5)); a.set_yticks(range(5)); a.set_xticklabels(TY, rotation=30); a.set_yticklabels(TY)
    for (y, x), v in np.ndenumerate(T.values): a.text(x, y, v, ha="center", va="center", color="white" if v > T.values.max() * .55 else INK, fontsize=10)
    a.set_xlabel(f"cell type at {lab.split('-> ')[1].split(' (')[0]}"); a.set_ylabel("cell type at 0 min")
    stay = np.trace(T.values) / T.values.sum() * 100
    a.set_title(f"{'AB'[j]}  How cell types change, {lab}\n(same type: {stay:.0f}% of {T.values.sum()} cells)", loc="left", fontsize=10.5, color=INK)
# C/D: spectral centroid per pathway
for j, kind in enumerate(["off", "on"]):
    a = fig.add_subplot(gs[0, 2 + j]); xs = np.array([0, 1, 2])
    for c, r in D.iterrows():
        v = [r[f"{kind}_centroid_{b}"] for b in range(3)]
        if np.isfinite(v).sum() >= 2: a.plot(xs, v, color=CC[r["cat"]], alpha=.3, lw=.8)
    med = [D[f"{kind}_centroid_{b}"].median() for b in range(3)]; a.plot(xs, med, "k-s", lw=2.5, ms=8, zorder=5)
    v0, v2 = D[f"{kind}_centroid_0"], D[f"{kind}_centroid_2"]; ok = v0.notna() & v2.notna()
    a.set_xticks(xs); a.set_xticklabels(["0 min", "92 min\n(white noise)", "230 min\n(colour noise)"]); a.set_ylabel("response-weighted mean wavelength (nm)")
    a.grid(axis="y", color=GRID, lw=.6)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    a.set_title(f"{'CD'[j]}  {kind.upper()} responses: mean wavelength\n{med[0]:.0f} -> {med[1]:.0f} -> {med[2]:.0f} nm (0 vs 230: p = {wilcoxon(v0[ok], v2[ok]).pvalue:.1g}, n = {ok.sum()})",
                loc="left", fontsize=10.5, color=INK)
# E: long vs short balance for ON and OFF per block (median + IQR)
a = fig.add_subplot(gs[1, 0])
for k_, (kind, col) in enumerate([("on", "#f2a600"), ("off", "#257de0")]):
    m = [D[f"{kind}_lvs_{b}"].median() for b in range(4)]; q1 = [D[f"{kind}_lvs_{b}"].quantile(.25) for b in range(4)]; q3 = [D[f"{kind}_lvs_{b}"].quantile(.75) for b in range(4)]
    x = np.arange(4) + (k_ - .5) * .12
    a.errorbar(x, m, [np.array(m) - q1, np.array(q3) - m], color=col, marker="o", ms=7, lw=2, capsize=3, label=f"{'light-on' if kind == 'on' else 'light-off'} responses")
a.axhline(0, color=GREY, lw=1); a.set_xticks(range(4)); a.set_xticklabels(["0", "92", "230", "406\n(re-seated)"]); a.set_xlabel("time in recording (min)")
a.set_ylabel("long vs short balance\n+1 = long (660/610) only, -1 = short (460-365) only"); a.legend(frameon=False, fontsize=8.5)
for s_ in ("top", "right"): a.spines[s_].set_visible(False)
a.set_title("E  Long vs short wavelength balance (median, quartiles)", loc="left", fontsize=10.5, color=INK)
# F: scf vs csteps ON/OFF change
a = fig.add_subplot(gs[1, 1]); dx = D.oi_2 - D.oi_0; dy = D.cs_oi_2 - D.cs_oi_0; ok = dx.notna() & dy.notna()
for cat in CATS:
    m = ok & (D.cat == cat); a.scatter(dx[m], dy[m], s=28, color=CC[cat], label=cat, edgecolor="white", lw=.6)
r = spearmanr(dx[ok], dy[ok]); a.axhline(0, color=GREY, lw=.8); a.axvline(0, color=GREY, lw=.8); a.plot([-2, 2], [-2, 2], ":", color=GREY)
a.set_xlim(-2, 2); a.set_ylim(-2, 2); a.set_xlabel("difference in scf ON/OFF index (230 - 0 min)"); a.set_ylabel("difference in csteps ON/OFF index (230 - 0 min)")
for s_ in ("top", "right"): a.spines[s_].set_visible(False)
a.set_title(f"F  Do scf and csteps change the same way?\nrho = {r.correlation:+.2f} (p = {r.pvalue:.1g}, n = {ok.sum()})", loc="left", fontsize=10.5, color=INK)
a.legend(fontsize=7.5, frameon=False, loc="lower right")
# G: overall response size per category over blocks (incl 406)
a = fig.add_subplot(gs[1, 2])
for cat in CATS:
    g = D[D.cat == cat]; v = [(g[[f"on{w}_{b}" for w in WL]].clip(lower=0).sum(1) + g[[f"off{w}_{b}" for w in WL]].clip(lower=0).sum(1)).mean() / 8 for b in range(4)]
    a.plot(range(4), v, "-o", color=CC[cat], lw=2, label=cat)
a.set_xticks(range(4)); a.set_xticklabels(["0", "92", "230", "406\n(re-seated)"]); a.set_xlabel("time in recording (min)"); a.set_ylabel("mean scf response per LED (Hz, ON + OFF)")
for s_ in ("top", "right"): a.spines[s_].set_visible(False)
a.set_title("G  Overall scf responsiveness per category", loc="left", fontsize=10.5, color=INK)
# H: baseline firing per category
a = fig.add_subplot(gs[1, 3])
for cat in CATS:
    g = D[D.cat == cat]; a.plot(range(4), [g[f"base_{b}"].mean() for b in range(4)], "-o", color=CC[cat], lw=2, label=cat)
a.set_xticks(range(4)); a.set_xticklabels(["0", "92", "230", "406\n(re-seated)"]); a.set_xlabel("time in recording (min)"); a.set_ylabel("baseline firing in scf dark periods (spikes/s)")
for s_ in ("top", "right"): a.spines[s_].set_visible(False)
a.set_title("H  Baseline firing per category", loc="left", fontsize=10.5, color=INK)
fig.text(.5, .003, "03/12/2026, 81 cells with reliable scf responses in >= 2 of the 0 / 92 / 230 min blocks. Cell type per block from repeat-level tests per wavelength group "
         "(long 660/610, medium 560-500, short 460-365): opponent = ON in one group and OFF in another. Category colours as in the category figure (A-F).", ha="center", fontsize=8, color="#666666")
fig.tight_layout(rect=[0, .01, 1, 1])
save(fig, "fig_B4_change_summary", SUB)
