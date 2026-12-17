"""
16/12/2026 (17 Dec 2026, Laura): is OFF better at encoding contrast than ON? (csteps)

csteps: a level every 2 s (100, -100, 90, -90 ... 10, -10 %), each level follows the previous one directly (no grey), so
  ON step to +X % comes from -(X+10) % (swing 2X+10), OFF step to -X % comes from +X % (swing 2X): swings are matched
  (ON slightly larger), but ON steps start from a dark level and OFF steps from a bright one. The first step (+100 %, from
  whatever was on before) is left out, so both use levels 10-90 % (9 levels). "Contrast" below = that level.
Response per trial = change in firing 0-0.5 s after the step vs 0.5 s before (Hz), cache of fig_fff_tuning_all_blocks.py.
Cells = the 185 csteps-responsive cells (reliable in >= 1 block). Steady blocks = grey + after scf (0, 2, 9, 11, 12, 13,
  15, 23, 24, 25, 27); 2-3 repeats each -> 26 trials per level.
Measures (noise counted, not just response size):
  per cell  eta^2 = fraction of the trial-to-trial variation explained by the level (0 = level makes no difference,
            1 = every trial is exactly predicted by the level); rho = Spearman correlation level vs single-trial response.
  population  decoder (LDA, shrinkage) reading the level from single-trial responses of all cells; trained on 10 steady
            blocks, tested on the left-out block (leave-one-block-out); also with random subsets of cells; and trained on
            all steady blocks, tested on the noise (7, 22) and dark (29) blocks.
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_csteps_on_vs_off_encoding.png
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_16_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
CACHE = ROOT / "fff_tuning_all_blocks_cache.pkl"
LEV = [90, 80, 70, 60, 50, 40, 30, 20, 10]
STEADY = [0, 2, 9, 11, 12, 13, 15, 23, 24, 25, 27]
TEST = {"noise (#7, #22)": [7, 22], "dark (#29)": [29]}
OFF_C, ON_C, GREY = "#2580e0", "#b07800", "#999999"
SIGN = {"OFF": -1, "ON": 1}
rng = np.random.default_rng(1)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def p_words(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def trials(d, pol, blocks):
    """Long table: one row per (cell, block, repeat, level) single-trial response."""
    cols = [f"step_{SIGN[pol] * l}" for l in LEV]
    x = d[d.stim.isin(blocks)][["cell", "stim", "rep"] + cols]
    x = x.melt(id_vars=["cell", "stim", "rep"], var_name="lev", value_name="resp")
    x["lev"] = x.lev.str.replace("step_", "").astype(int).abs()
    return x


def per_cell(t):
    out = {}
    for c, g in t.groupby("cell"):
        y, lv = g.resp.to_numpy(float), g.lev.to_numpy()
        ss_tot = ((y - y.mean()) ** 2).sum()
        means = g.groupby("lev").resp.transform("mean").to_numpy()
        eta2 = ((means - y.mean()) ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
        rho = spearmanr(lv, y).statistic if y.std() > 0 else 0.0
        out[c] = (eta2, rho)
    return pd.DataFrame(out, index=["eta2", "rho"]).T


def matrix(t, cells):
    """X: trials x cells, y: level, g: block."""
    w = t.pivot_table(index=["stim", "rep", "lev"], columns="cell", values="resp").reindex(columns=cells).fillna(0)
    idx = w.index.to_frame(index=False)
    return w.to_numpy(float), idx.lev.to_numpy(), idx.stim.to_numpy()


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def loo_block(X, y, g):
    pred = np.empty_like(y)
    for b in np.unique(g):
        tr, te = g != b, g == b
        pred[te] = lda().fit(X[tr], y[tr]).predict(X[te])
    return pred


def summary(y, pred):
    return dict(acc=np.mean(pred == y), err=np.mean(np.abs(pred - y)), within10=np.mean(np.abs(pred - y) <= 10))


CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]


def window_check(d, cells):
    """Decode the level from single windows (PSTH counts): is the info in the response or in firing before the step?
    Each level always follows the same previous level, so sustained firing before the step can carry the level too."""
    d = d[d.stim.isin(STEADY)]
    P = np.stack(d.psth.to_numpy()) * 0.1  # spike counts per 0.1 s bin
    W = {"after - before": "diff", "after only": (0, 5), "before only": (-5, 0)}
    out = {}
    for pol in ("OFF", "ON"):
        for win, ab in W.items():
            rows = []
            for l in LEV:
                i = CON.index(SIGN[pol] * l)
                v = (P[:, 20 * i:20 * i + 5].sum(1) - P[:, 20 * i - 5:20 * i].sum(1)) if ab == "diff" \
                    else P[:, 20 * i + ab[0]:20 * i + ab[1]].sum(1)
                t = d[["cell", "stim", "rep"]].copy()
                t["lev"], t["resp"] = l, v
                rows.append(t)
            X, y, g = matrix(pd.concat(rows), cells)
            out[(pol, win)] = np.mean(loo_block(X, y, g) == y) * 100
    return out


def main():
    D = pd.read_pickle(CACHE)
    d = D[D.fam == "csteps"]
    cells = sorted(d[d.resp].cell.unique())
    d = d[d.cell.isin(cells)]
    T = {pol: trials(d, pol, STEADY) for pol in ("OFF", "ON")}
    PC = {pol: per_cell(T[pol]) for pol in T}
    res, conf, sub = {}, {}, {}
    sizes = [5, 10, 20, 40, 80, len(cells)]
    for pol in T:
        X, y, g = matrix(T[pol], cells)
        pred = loo_block(X, y, g)
        res[pol] = {"steady (left-out block)": summary(y, pred)}
        conf[pol] = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred"), normalize="index") \
            .reindex(index=LEV[::-1], columns=LEV[::-1], fill_value=0)
        full = lda().fit(X, y)
        for name, bl in TEST.items():
            Xt, yt, _ = matrix(trials(d, pol, bl), cells)
            res[pol][name] = summary(yt, full.predict(Xt))
        sub[pol] = []
        for n in sizes:
            accs = []
            for _ in range(20 if n < len(cells) else 1):
                pick = rng.choice(len(cells), n, replace=False)
                accs.append(np.mean(loo_block(X[:, pick], y, g) == y))
            sub[pol].append((np.mean(accs), np.std(accs)))
        print(pol, res[pol], flush=True)

    fig = plt.figure(figsize=(19, 10.5))
    # a, b: population tuning with trial spread (for orientation)
    ax = fig.add_axes([0.05, 0.57, 0.2, 0.33])
    for pol, c_ in (("OFF", OFF_C), ("ON", ON_C)):
        pc = T[pol].groupby(["cell", "lev"]).resp.mean().unstack()
        m, se = pc.mean(), pc.sem()
        ax.errorbar(LEV, m[LEV], se[LEV], color=c_, marker="o", ms=4, lw=1.8, capsize=2, label=pol)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(LEV); ax.invert_xaxis()
    ax.set_xlabel("level stepped to (% contrast)"); ax.set_ylabel("response (Hz)")
    ax.legend(frameon=False)
    ax.set_title(f"a  mean tuning, steady blocks\n(n = {len(cells)} cells, mean ± SEM)", loc="left", fontsize=10)
    clean(ax)

    # b: per-cell eta2 ON vs OFF
    ax = fig.add_axes([0.32, 0.57, 0.2, 0.33])
    e = PC["OFF"].join(PC["ON"], lsuffix="_off", rsuffix="_on")
    ax.scatter(e.eta2_off, e.eta2_on, s=10, color="#555555", alpha=0.6, lw=0)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8)
    ax.set_xlim(0, max(e.eta2_off.max(), e.eta2_on.max()) * 1.05); ax.set_ylim(ax.get_xlim()); ax.set_aspect("equal")
    p = wilcoxon(e.eta2_off - e.eta2_on).pvalue
    ax.text(0.03, 0.97, f"OFF higher in {np.mean(e.eta2_off > e.eta2_on) * 100:.0f} % of cells\nmedian OFF "
            f"{e.eta2_off.median():.2f}, ON {e.eta2_on.median():.2f}\n({p_words(p)})", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5)
    ax.set_xlabel("OFF: variation explained by level", color=OFF_C)
    ax.set_ylabel("ON: variation explained by level", color=ON_C)
    ax.set_title("b  per cell: how much of the trial-to-trial\nvariation the level explains (each dot = 1 cell)",
                 loc="left", fontsize=10)
    clean(ax)

    # c: per-cell rho distributions
    ax = fig.add_axes([0.59, 0.57, 0.17, 0.33])
    bins = np.linspace(-1, 1, 41)
    for pol, c_ in (("OFF", OFF_C), ("ON", ON_C)):
        ax.hist(PC[pol].rho, bins, color=c_, alpha=0.5, label=f"{pol} (median {PC[pol].rho.median():.2f})")
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("rank correlation: level vs single-trial response")
    ax.set_ylabel("cells")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("c  per cell: does the response rise\nwith the level? (1 = always)", loc="left", fontsize=10)
    clean(ax)

    # d: decoding vs number of cells
    ax = fig.add_axes([0.81, 0.57, 0.16, 0.33])
    for pol, c_ in (("OFF", OFF_C), ("ON", ON_C)):
        m = np.array([s[0] for s in sub[pol]]); s = np.array([s[1] for s in sub[pol]])
        ax.errorbar(sizes, m * 100, s * 100, color=c_, marker="o", ms=4, lw=1.6, capsize=2, label=pol)
    ax.axhline(100 / len(LEV), color=GREY, ls="--", lw=0.8)
    ax.text(sizes[0], 100 / len(LEV) + 1, "chance", fontsize=8, color=GREY)
    ax.set_xscale("log"); ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("number of cells (random sets)"); ax.set_ylabel("level decoded exactly right (%)")
    ax.legend(frameon=False)
    ax.set_title("d  population decoder\n(single trials, left-out block)", loc="left", fontsize=10)
    clean(ax)

    # e, f: confusion matrices
    for j, (pol, c_) in enumerate((("OFF", OFF_C), ("ON", ON_C))):
        ax = fig.add_axes([0.05 + j * 0.22, 0.08, 0.17, 0.33])
        C = conf[pol].to_numpy()
        ax.imshow(C, cmap="Blues", vmin=0, vmax=0.8, origin="upper")
        ax.set_xticks(range(len(LEV)), conf[pol].columns, fontsize=8)
        ax.set_yticks(range(len(LEV)), conf[pol].index, fontsize=8)
        ax.invert_xaxis(); ax.invert_yaxis()
        ax.set_xlabel("decoded level (%)"); ax.set_ylabel("true level (%)")
        r = res[pol]["steady (left-out block)"]
        ax.set_title(f"{'ef'[j]}  {pol}: decoded vs true level (all cells)\nexactly right {r['acc'] * 100:.0f} %, "
                     f"within one level {r['within10'] * 100:.0f} %, mean error {r['err']:.0f} %", loc="left",
                     fontsize=9.5, color=c_)

    # g: decoder trained on steady blocks, tested on noise / dark
    ax = fig.add_axes([0.52, 0.08, 0.25, 0.33])
    names = list(res["OFF"])
    xs = np.arange(len(names))
    for k, (pol, c_) in enumerate((("OFF", OFF_C), ("ON", ON_C))):
        v = [res[pol][n]["acc"] * 100 for n in names]
        ax.bar(xs + (k - 0.5) * 0.36, v, 0.34, color=c_, label=pol)
        for x_, v_ in zip(xs + (k - 0.5) * 0.36, v):
            ax.text(x_, v_ + 1, f"{v_:.0f}", ha="center", fontsize=8.5)
    ax.axhline(100 / len(LEV), color=GREY, ls="--", lw=0.8)
    ax.set_xticks(xs, ["steady\n(left-out block)", "noise-adapted\n(#7, #22)", "dark-adapted\n(#29)"], fontsize=8.5)
    ax.set_ylabel("level decoded exactly right (%)")
    ax.legend(frameon=False)
    ax.set_title("g  decoder trained on steady blocks, tested on\nother adaptation states (does the code carry over?)",
                 loc="left", fontsize=10)
    clean(ax)

    wc = window_check(d, cells)
    print("window check", {k: round(v) for k, v in wc.items()})
    txt = "h  check: which part of the trial\n   carries the level? (decoded\n   exactly right %, all cells)\n\n" + \
          f"{'':16s}{'OFF':>6s}{'ON':>6s}\n" + "".join(
              f"{w + (' (= d-g)' if w == 'after - before' else ''):16s}{wc[('OFF', w)]:6.0f}{wc[('ON', w)]:6.0f}\n"
              for w in ("after - before", "after only", "before only"))
    fig.text(0.81, 0.27, txt, fontsize=8.5, family="monospace", va="bottom")
    fig.text(0.81, 0.08, textwrap.fill(
        "Steps: ON to +X % comes from -(X+10) %, OFF to -X % from +X % (levels follow each other, no grey), so step "
        "sizes are matched (ON slightly larger) but ON starts from a dark level and OFF from a bright one. First step "
        "(+100 %) left out; levels 10-90 %. Response = Hz change 0-0.5 s after the step vs 0.5 s before. Steady = grey + "
        "after-scf blocks (11 blocks, 26 trials per level). Chance = 11 %. g: few test trials (noise 36, dark 27 per polarity), so steps of 3-4 %. Wilcoxon signed-rank test in b.", 52),
        fontsize=8.3, va="bottom")
    fig.suptitle("16/12/2026: is OFF better at encoding contrast than ON? (csteps)", x=0.05, ha="left", fontsize=13)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "fig_csteps_on_vs_off_encoding.png"
    fig.savefig(out, dpi=110)
    print("eta2 median OFF/ON", e.eta2_off.median(), e.eta2_on.median(), "p", p,
          "| rho median", PC["OFF"].rho.median(), PC["ON"].rho.median())
    print("subsets", {k: [round(a * 100) for a, _ in v] for k, v in sub.items()})
    print("->", out)


if __name__ == "__main__":
    main()
