"""
Figure (9 Dec 2026): how long the adaptation after noise lasts, how much responses drift within a full-field stimulus, and
how many repeats are needed - to design the probe block (Dec 2026 protocol).
Cells: responsive (repeat-reliable) in the START block of that stimulus (requiring responses after the noise would keep
only the cells that were not reduced). Population ratio = mean response of the repeat / mean of the start block
(scf repeats 2-5, csteps all), so 1 = as at the start. 95% CIs: bootstrap over cells.
Rows: scf (OFF = 535-365 nm, ON = all LEDs) and csteps (OFF = all decrements, ON = all increments).
Columns: the four presentations (start; after the 32px white noise; after the colour noise; after the 660 nm 4px noise +
bar). Each panel: OFF (blue) and ON (amber) per repeat, as a fraction of the start (dashed line = 1); scf repeat 1 = open
symbol (first-flash artefact). Start panels: per-cell trend over repeats (drift within the stimulus).
Bottom: d  how many repeats: split-half reliability of each cell's tuning curve (16 scf ON/OFF values, 20 csteps values),
   Spearman-Brown projected to n repeats
Reads /mnt/mea_nas/Laura/adaptation_protocol_checks/fff_repeats.pkl (build_fff_repeats.py); 03/12 only (02/12 left out, Laura 9 Dec).
"""
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

D = pd.read_pickle("/mnt/mea_nas/Laura/adaptation_protocol_checks/fff_repeats.pkl")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/adaptation_protocol_checks")
WL = [660, 610, 560, 535, 500, 460, 420, 365]
LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
COLS = {("scf", "OFF"): [f"off_{w}" for w in [535, 500, 460, 420, 365]], ("scf", "ON"): [f"on_{w}" for w in WL],
        ("csteps", "OFF"): [f"step_{-l}" for l in LEV], ("csteps", "ON"): [f"step_{l}" for l in LEV]}
TUNE = {"scf": [f"off_{w}" for w in WL] + [f"on_{w}" for w in WL],
        "csteps": [f"step_{-l}" for l in LEV] + [f"step_{l}" for l in LEV]}
COND_C = {("03/12", "after white noise"): "black",
          ("03/12", "after colour noise"): "#2e9e6a", ("03/12", "after 660 nm 4px noise + bar"): "#c0392b"}
ON_C, OFF_C, GREY, INK = "#f2a900", "#2580e0", "#999999", "#333333"
rng = np.random.default_rng(1)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def ratio_ci(x_rep, ref_cells, cols, n_boot=500):
    """population ratio (mean over cells of the repeat / mean over cells of the start reference) + bootstrap CI."""
    cells = ref_cells.index.to_numpy()
    num = x_rep.set_index("cell").reindex(cells)[cols].mean(1).to_numpy()
    den = ref_cells.to_numpy()
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    r = num.mean() / den.mean()
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(num), len(num))
        bs.append(num[i].mean() / den[i].mean())
    return r, np.percentile(bs, [2.5, 97.5])


def subset(rec, fam):
    d = D[(D.rec == rec) & (D.fam == fam)]
    ok = set(d[(d.cond == "start") & d.resp].cell)
    return d[d.cell.isin(ok)], len(ok)


PRES = [("start", "a", "start of recording", None),
        ("after white noise", "b", "after 32px white noise (60 min in 3 sets)", "black"),
        ("after colour noise", "c", "after colour noise (80 min)", "#2e9e6a"),
        ("after 660 nm 4px noise + bar", "d", "after 660 nm 4px noise + 4px bar", "#c0392b")]


def presentation_panel(ax, fam, cond, title, show_y):
    d, n = subset("03/12", fam)
    x = d[d.cond == cond]
    t0 = d[d.cond == cond].t_min.min() - (16 if fam == "scf" else 20) / 60
    for sign, col, off in (("OFF", OFF_C, -0.12), ("ON", ON_C, 0.12)):
        cols = COLS[(fam, sign)]
        st = d[(d.cond == "start") & ((d.rep > 0) if fam == "scf" else True)]
        ref = st.groupby("cell")[cols].mean().mean(1)
        reps = sorted(x.rep.unique())
        v = []
        for r in reps:
            rr, ci = ratio_ci(x[x.rep == r], ref, cols)
            first = fam == "scf" and r == 0
            ax.errorbar(r + 1 + off, rr, [[rr - ci[0]], [ci[1] - rr]], fmt="o", color=col, ms=6.5, capsize=2,
                        mfc="white" if first else col, lw=1.2)
            v.append(rr)
        ax.plot(np.array(reps) + 1 + off, v, color=col, lw=1.2)
        if cond == "start":
            per = x.assign(val=x[cols].mean(1)).pivot(index="cell", columns="rep", values="val").dropna()
            rhos = [stats.spearmanr(np.arange(per.shape[1]), row)[0] for row in per.to_numpy() if np.ptp(row) > 0]
            p = stats.wilcoxon(rhos)[1]
            trend = "declines" if (p < 0.05 and np.median(rhos) < 0) else "rises" if (p < 0.05) else "stable"
            ax.text(0.03, 0.04 + (0.08 if sign == "ON" else 0), f"{sign} {trend} over repeats (p = {p:.2g})",
                    transform=ax.transAxes, fontsize=8, color=col if sign == "OFF" else "#b07800")
    ax.axhline(1, color=GREY, lw=0.9, ls="--")
    ax.set_xticks(range(1, len(x.rep.unique()) + 1)); ax.set_xlim(0.5, len(x.rep.unique()) + 0.5)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("repeat")
    if show_y:
        ax.set_ylabel(f"{fam}: response / start\n(1 = as at the start)")
    noise_end = x.since_noise.min()
    when = f"{t0:.0f} min" + (f", starts {noise_end - (0.27 if fam == 'scf' else 0.33):.1f} min after the noise" if
                              np.isfinite(noise_end) else "")
    ax.set_title(f"{title}\n{when}", loc="left", fontsize=9.5)
    clean(ax)
    return n


def main():
    fig = plt.figure(figsize=(19, 13))
    for row, fam in enumerate(("scf", "csteps")):
        for k, (cond, letter, name, col) in enumerate(PRES):
            ax = fig.add_axes([0.06 + k * 0.235, 0.655 - row * 0.31, 0.2, 0.2])
            n = presentation_panel(ax, fam, cond, f"{letter}{row + 1}  {fam}: {name}", k == 0)
            if col:
                for sp in ("left", "bottom"):
                    ax.spines[sp].set_color(col)
        fig.text(0.06, 0.925 - row * 0.322, f"{fam.upper()}  (n = {n} cells that respond at the start; OFF = "
                 f"{'535-365 nm' if fam == 'scf' else 'all decrements'}, ON = {'all LEDs' if fam == 'scf' else 'all increments'})",
                 fontsize=11, fontweight="bold")
    fig.legend(handles=[plt.Line2D([], [], color=OFF_C, marker="o", label="OFF"),
                        plt.Line2D([], [], color=ON_C, marker="o", label="ON"),
                        plt.Line2D([], [], color=INK, marker="o", mfc="white", ls="", label="scf repeat 1 (first-flash artefact)"),
                        plt.Line2D([], [], color=GREY, ls="--", label="level at the start")],
               loc="upper right", bbox_to_anchor=(0.99, 0.965), ncol=4, frameon=False, fontsize=9.5)

    # e how many repeats
    ax = fig.add_axes([0.06, 0.06, 0.25, 0.24])
    summary = []
    for fam, col, reps in (("scf", "black", [1, 2, 3, 4]), ("csteps", "#2580e0", [0, 1, 2])):
        d, n = subset("03/12", fam)
        st = d[d.cond == "start"]
        cols = TUNE[fam]
        rs = []
        for c, g in st.groupby("cell"):
            g = g.set_index("rep")
            k = len(reps) // 2
            vals = []
            for a in combinations(reps, k):
                b = [r for r in reps if r not in a]
                ta = g.loc[list(a), cols].mean(0).to_numpy(); tb = g.loc[b, cols].mean(0).to_numpy()
                if np.ptp(ta) > 0 and np.ptp(tb) > 0:
                    vals.append(np.corrcoef(ta, tb)[0, 1])
            if vals:
                rs.append(np.mean(vals))
        r_half = np.median(rs)
        k_half = len(reps) / 2
        nn = np.arange(1, 13)
        r1 = r_half / (k_half - (k_half - 1) * r_half)
        proj = nn * r1 / (1 + (nn - 1) * r1)
        ax.plot(nn, proj, color=col, lw=2, label=fam)
        ax.plot(k_half, r_half, "o", color=col, ms=7)
        need = nn[np.argmax(proj >= 0.9)] if (proj >= 0.9).any() else None
        summary.append(f"{fam}: r = 0.9 at {need} repeats")
    ax.axhline(0.9, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("number of repeats averaged"); ax.set_ylabel("reliability of a cell's\ntuning curve (r)")
    ax.set_ylim(0, 1); ax.set_xticks(range(1, 13))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("e  How many repeats? (start presentation;\n    dot = measured, line = projected)", loc="left", fontsize=10)
    ax.text(0.03, 0.97, "\n".join(summary), transform=ax.transAxes, fontsize=8.5, va="top")
    clean(ax)

    # f per-cell OFF ratio after white noise
    ax = fig.add_axes([0.38, 0.06, 0.25, 0.24])
    for fam, col in (("scf", "black"), ("csteps", "#2580e0")):
        d, n = subset("03/12", fam)
        cols = COLS[(fam, "OFF")]
        sel = (d.rep > 0) if fam == "scf" else (d.rep >= 0)
        a = d[(d.cond == "start") & sel].groupby("cell")[cols].mean().mean(1)
        b = d[(d.cond == "after white noise") & sel].groupby("cell")[cols].mean().mean(1)
        ab = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        ab = ab[ab.a > 2]
        rr = (ab.b / ab.a).clip(-0.5, 2)
        ax.hist(rr, bins=np.linspace(-0.5, 2, 26), histtype="step", lw=2, color=col,
                label=f"{fam}: median {np.median(rr):.2f}; {int((rr < 0.7).sum())}/{len(rr)} cells < 0.7")
    ax.axvline(1, color=GREY, ls="--")
    ax.set_xlabel("OFF after white noise / OFF at the start (per cell)"); ax.set_ylabel("cells")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("f  The OFF drop after white noise is in most cells\n    (cells with start OFF > 2 Hz)", loc="left",
                 fontsize=10)
    clean(ax)

    fig.text(0.68, 0.30, "In short", fontsize=11, fontweight="bold", va="top")
    fig.text(0.68, 0.275,
             "1. Start (a): responses are stable; OFF falls ~10% over the\n"
             "   repeats - the stimulus itself adapts a little.\n"
             "2. After the white noise (b): OFF drops to ~25% (scf) and ~45%\n"
             "   (csteps) in most cells (f), and has not recovered 5 min later.\n"
             "   ON drops less. Repeat 1 of the scf has the ON artefact.\n"
             "3. After the colour noise (c) and the 660 nm 4px noise (d), OFF\n"
             "   is also below the start, but these came 2-7 h in, with no\n"
             "   probe just before: noise vs rundown cannot be separated.\n"
             "4. Repeats (e): 4 scf + 6 csteps give r ~0.8; r = 0.9 needs\n"
             "   ~8 scf / ~10 csteps repeats.\n"
             "-> next recording: probe right before each noise, and small\n"
             "   probes 0, 10, 20, 30 min after it.",
             fontsize=9.5, va="top", family="monospace")
    fig.suptitle("03/12/2026: full-field responses in each presentation, repeat by repeat, compared with the start",
                 x=0.06, ha="left", fontsize=13)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_recovery_and_drift.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
