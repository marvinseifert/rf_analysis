"""
Figures (9 Dec 2026, Laura): tuning curves of every repeat of the START presentation (03/12/2026, before any noise),
one figure for the scf (stim 0, 5 repeats: OFF and ON per LED) and one for the csteps (stim 1, 3 repeats: OFF and ON per
contrast). Cells responsive at the start (fff_repeats.pkl). Mean ± SEM over cells; light -> dark blue = repeat 1 -> last.
Shared y axis for OFF and ON. Response = Hz change 0-0.5 s after the step vs the 0.5 s before.
Right panel: last repeat minus first repeat per LED / contrast, OFF and ON.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

D = pd.read_pickle("/mnt/mea_nas/Laura/adaptation_protocol_checks/fff_repeats.pkl")
D = D[D.rec == "03/12"]
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/adaptation_protocol_checks")
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
GREY = "#999999"
SPEC = {"scf": dict(off=[f"off_{w}" for w in WL], on=[f"on_{w}" for w in WL], x=np.arange(8), xl=[str(w) for w in WL],
                    xlab="LED (nm)", title="scf"),
        "csteps": dict(off=[f"step_{-l}" for l in LEV], on=[f"step_{l}" for l in LEV], x=np.array(LEV),
                       xl=[str(l) for l in LEV], xlab="contrast (%)", title="csteps")}


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def one(fam):
    sp = SPEC[fam]
    d = D[(D.fam == fam) & (D.cond == "start")]
    cells = sorted(d[d.resp].cell.unique())
    d = d[d.cell.isin(cells)]
    reps = sorted(d.rep.unique())
    cols = plt.cm.Blues(np.linspace(0.3, 1, len(reps)))
    fig = plt.figure(figsize=(17, 5.6))
    axs = []
    for j, (key, lab, lc) in enumerate((("off", "OFF", "#2580e0"), ("on", "ON", "#b07800"))):
        ax = fig.add_axes([0.05 + j * 0.3, 0.13, 0.25, 0.7])
        for r, c in zip(reps, cols):
            x = d[d.rep == r][sp[key]]
            ax.errorbar(sp["x"] + (r - (len(reps) - 1) / 2) * (0.06 if fam == "scf" else 0.6), x.mean(), x.sem(),
                        color=c, marker="o", ms=4, lw=1.6, capsize=2,
                        label=f"repeat {r + 1}" + (" (first flash)" if fam == "scf" and r == 0 else ""))
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(sp["x"], sp["xl"])
        if fam == "scf":
            for t, c in zip(ax.get_xticklabels(), WL_COLOUR):
                t.set_color(c)
        ax.set_xlabel(sp["xlab"]); ax.set_ylabel(f"{lab} response (Hz)")
        ax.set_title(f"{'ab'[j]}  {lab} tuning per repeat (mean ± SEM, n = {len(cells)} cells)", loc="left", fontsize=10.5,
                     color=lc)
        if j == 0:
            ax.legend(frameon=False, fontsize=8.5)
        clean(ax)
        axs.append(ax)
    lo = min(a.get_ylim()[0] for a in axs); hi = max(a.get_ylim()[1] for a in axs)
    for a in axs:
        a.set_ylim(lo, hi)
    # c: last repeat minus first repeat, OFF and ON (mean ± SEM over cells), * Wilcoxon p < 0.05
    ax = fig.add_axes([0.7, 0.13, 0.27, 0.7])
    for key, col, off, lab in (("off", "#2580e0", -0.12, "OFF"), ("on", "#f2a900", 0.12, "ON")):
        first = d[d.rep == reps[0]].set_index("cell")[sp[key]]; last = d[d.rep == reps[-1]].set_index("cell")[sp[key]]
        diff = last - first
        xo = sp["x"] + off * (1 if fam == "scf" else 10)
        ax.errorbar(xo, diff.mean(), diff.sem(), color=col, marker="o", ms=5, lw=1.6, capsize=2, label=lab)
        for i, c_ in enumerate(sp[key]):
            if stats.wilcoxon(diff[c_].dropna())[1] < 0.05:
                ax.text(xo[i], diff[c_].mean() + diff[c_].sem() + 0.2, "*", ha="center", fontsize=13, color=col)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(sp["x"], sp["xl"])
    if fam == "scf":
        for t, c in zip(ax.get_xticklabels(), WL_COLOUR):
            t.set_color(c)
    ax.set_xlabel(sp["xlab"]); ax.set_ylabel(f"repeat {reps[-1] + 1} minus repeat 1 (Hz)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"c  Last minus first repeat (mean ± SEM;\n    * Wilcoxon p < 0.05; below 0 = smaller in the last repeat)",
                 loc="left", fontsize=10)
    clean(ax)
    fig.suptitle(f"03/12/2026: {sp['title']} at the start of the recording ({'0' if fam == 'scf' else '4'} min, before any "
                 f"noise) - tuning curve of every repeat", x=0.05, ha="left", fontsize=12.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"fig_start_tuning_per_repeat_{fam}.png", dpi=110)
    print("saved", fam)


if __name__ == "__main__":
    one("scf")
    one("csteps")
