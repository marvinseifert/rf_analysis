"""
Blue-cone ablation 13/08/2026: is the white-noise RF structure of the Phase_00 fish (full-field ON responses strongly
reduced) different from the Phase_02 fish (ablation less complete, ON responses kept) and from wild type (14/08, same August protocol; 03/12)?
(15 Dec 2026, Laura.)

Cells: pipeline white QI > 20. Kernels read as in fig_ring_structure_03_12 / _13_08 (16 um blocks, z-scored by the SD
of all blocks at -800..-500 ms). Per cell, from the ring time courses around the pipeline centre:
  centre polarity     sign of the strongest 0-48 um value at -300..-30 ms (OFF / ON centre)
  peak time, SNR      time of that value; SNR = |peak| / SD of the 0-48 um course at -800..-500 ms
  early ON lobe       for OFF-centre cells: largest positive 0-48 um value BEFORE the OFF peak (-500 ms .. peak),
                      as a fraction of the OFF peak (= the 'slow ON' seen at -300..-200 ms in 03/12)
  late ON lobe        largest positive 0-48 um value AFTER the OFF peak (peak .. 0 ms) = fast ON rebound
  surround            112-240 um ring at the OFF-peak time (+-10 ms), opposite sign to the centre counted positive,
                      as a fraction of the centre peak
  ON anywhere         largest positive value of the 0-240 um disc mean at -500..0 ms, fraction of OFF peak
  centre radius       radius where the radial profile at the peak time falls to half its centre value
ON-lobe fractions are only compared in cells with SNR >= 20, where a lobe of 0.2 x OFF would be 4 x noise; below that
the 'largest value' is mostly noise and the fraction rises as SNR falls (shown in panel G).
Caveats: 13/08 noise ran at 20 Hz, 03/12 at 15 Hz (14/08 also 15 Hz; frames 50 vs 67 ms; changes timing a little, so latency
differences vs 03/12 are not clean); Phase_00 and Phase_02 are different fish (same stimulus, same day).

Run:  python fig_rf_structure_blue_ablation_13_08.py
Figure + table: Box Figures/cone_ablation_exploration/blue_cone_ablation/rf_structure_ablation_ko_vs_wt.png/.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, fisher_exact  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as r03  # noqa: E402
import fig_ring_structure_13_08 as r13  # noqa: E402
from fig_ring_structure_03_12 import LAGS, BASE, NB, radius_map, ring_courses  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/cone_ablation_exploration/blue_cone_ablation")
QI_MIN = 20
SNR_MIN = 20
# Laura 15 Dec: three wild types, the two blue-cone-ablation fish and the red-cone KO
GROUPS = ["03/12", "15/01", "22/07", "13/08 Phase_00", "13/08 Phase_02", "22/10 red KO"]
WT = ["03/12", "15/01", "22/07"]
SRC = {"15/01": "15_01_Phase_00", "22/07": "22_07_Phase_01", "13/08 Phase_00": "Phase_00", "13/08 Phase_02": "Phase_02",
       "22/10 red KO": "22_10_Phase_00", "14/08": "14_08_Phase_00"}          # ring caches of fig_ring_structure_13_08
LABEL = {"03/12": "03/12\nWT", "15/01": "15/01\nWT (12px)", "22/07": "22/07\nWT",
         "13/08 Phase_00": "13/08 P00\nblue abl.", "13/08 Phase_02": "13/08 P02\nblue abl.\n(incomplete)",
         "22/10 red KO": "22/10\nred-cone KO", "14/08": "14/08\nWT"}
COL = {"03/12": "#444444", "15/01": "#8c6d31", "22/07": "#9a9a9a", "13/08 Phase_00": "#1f4e9c",
       "13/08 Phase_02": "#2a9d8f", "22/10 red KO": "#c44e1a", "14/08": "#b07d2b"}
SEARCH = (LAGS >= -300) & (LAGS <= -30)
T_SHOW = (LAGS >= -500) & (LAGS <= 50)
RR = radius_map()
R_EDGES = np.arange(0, 481, 16)


def load():
    """[(group, cell, qi, z)] for QI > 20 cells."""
    rows = []
    for grp in GROUPS:
        if grp == "03/12":
            continue
        phase = SRC[grp]
        _, _, cache = r13.paths(phase)
        store = np.load(cache)
        for cell, info in r13.cell_table(phase).items():
            if info["qi"] > QI_MIN and str(cell) in store.files:
                rows.append((grp, cell, info["qi"], store[str(cell)]))
    store = np.load(r03.CACHE_FILE)
    for cell, info in r03.cell_table(r03.sources()).items():
        q = info["qi"]["white"]
        if q > QI_MIN and info["centre_from"] == "white" and f"{cell}_white" in store.files:
            rows.append(("03/12", cell, q, store[f"{cell}_white"]))
    return rows


def features(z):
    c, nr, sr = ring_courses(z, RR, [(0, 48), (48, 112), (112, 240)])
    disc = ring_courses(z, RR, [(0, 240)])[0]
    sd = np.nanstd(c[BASE])
    w = np.flatnonzero(SEARCH)
    k = w[np.nanargmax(np.abs(c[w]))]
    pol = np.sign(c[k])
    peak = abs(c[k])
    t_peak = LAGS[k]
    f = dict(polarity="OFF" if pol < 0 else "ON", peak_ms=t_peak, snr=peak / sd)
    f["norm_centre"] = c * (1 / peak)                        # signed, |peak| = 1
    f["norm_surround"] = sr * (1 / peak)
    f["norm_near"] = nr * (1 / peak)
    pre = (LAGS >= -500) & (LAGS < t_peak)
    post = (LAGS > t_peak) & (LAGS <= 0)
    opp = -pol * c / peak                                    # opposite-polarity lobe positive
    f["early_opp"] = np.nanmax(opp[pre]) if pre.any() else np.nan
    f["late_opp"] = np.nanmax(opp[post]) if post.any() else np.nan
    sl = slice(max(k - 1, 0), k + 2)
    f["surround"] = float(-pol * np.nanmean(sr[sl]) / peak)
    f["near"] = float(-pol * np.nanmean(nr[sl]) / peak)
    win = (LAGS >= -500) & (LAGS <= 0)
    f["on_anywhere"] = float(np.nanmax(disc[win]) / peak) if pol < 0 else np.nan
    prof = ring_courses(np.nanmean(z[sl], axis=0)[None], RR, list(zip(R_EDGES[:-1], R_EDGES[1:])))[:, 0] * pol
    below = np.flatnonzero(prof < prof[0] / 2)
    if below.size and below[0] > 0:
        i = below[0]
        x0, x1 = (R_EDGES[i - 1] + R_EDGES[i]) / 2, (R_EDGES[i] + R_EDGES[i + 1]) / 2
        f["centre_radius_um"] = x0 + (prof[i - 1] - prof[0] / 2) / (prof[i - 1] - prof[i]) * (x1 - x0)
    else:
        f["centre_radius_um"] = np.nan
    f["radial"] = prof / prof[0]
    return f


def p_text(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return "n/a"
    p = mannwhitneyu(a, b).pvalue
    return f"p = {p:.2g}" if p >= 1e-4 else "p < 0.0001"


def main():
    rows = load()
    recs, curves = [], []
    for grp, cell, qi, z in rows:
        f = features(z)
        curves.append(dict(group=grp, centre=f.pop("norm_centre"), surround=f.pop("norm_surround"), near=f.pop("norm_near"),
                           radial=f.pop("radial"), use=f["polarity"] == "OFF" and f["snr"] >= SNR_MIN))
        recs.append(dict(group=grp, cell=cell, qi=qi, **f))
    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "rf_structure_ablation_ko_vs_wt.csv", index=False)

    off = df[df.polarity == "OFF"]
    good = off[off.snr >= SNR_MIN]
    print(df.groupby("group").agg(n=("cell", "size"), n_off=("polarity", lambda s: (s == "OFF").sum()),
                                  snr_med=("snr", "median")))
    print(good.groupby("group")[["peak_ms", "early_opp", "late_opp", "surround", "near", "on_anywhere",
                                 "centre_radius_um"]].median().round(3))
    print(good.groupby("group").size())

    t = LAGS[T_SHOW]
    fig, ax = plt.subplots(2, 4, figsize=(26, 10.5))
    # A-B: mean normalised centre and surround courses (OFF-centre cells, SNR >= 20)
    for gi, g in enumerate(GROUPS):
        sel = [cv for cv in curves if cv["group"] == g and cv["use"]]
        C = np.array([cv["centre"] for cv in sel])[:, T_SHOW]
        S = np.array([cv["surround"] for cv in sel])[:, T_SHOW]
        for a, Y in ((ax[0, 0], C), (ax[0, 1], S)):
            m, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(len(Y))
            a.plot(t, m, color=COL[g], lw=1.8, label=f"{g} (n={len(Y)})")
            a.fill_between(t, m - se, m + se, color=COL[g], alpha=0.25, lw=0)
    ax[0, 0].set_title("A  centre (0-48 um), OFF-centre cells\nmean +- s.e.m., each cell scaled to its OFF peak = -1", fontsize=10)
    ax[0, 1].set_title("B  surround ring (112-240 um), same scaling\n(positive = ON = opposite to the centre)", fontsize=10)
    for a in ax[0, :2]:
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("time rel. spike (ms)")
        a.legend(fontsize=8, loc="lower left")
    ax[0, 0].set_ylabel("STA / OFF peak")
    ax[0, 1].set_ylim(-0.25, 0.25)
    # C: radial profile at the OFF peak
    rc = (R_EDGES[:-1] + R_EDGES[1:]) / 2
    for g in GROUPS:
        P = np.array([cv["radial"] for cv in curves if cv["group"] == g and cv["use"]])
        m, se = np.nanmean(P, 0), np.nanstd(P, 0) / np.sqrt(len(P))
        ax[0, 2].plot(rc, m, color=COL[g], lw=1.8, label=g)
        ax[0, 2].fill_between(rc, m - se, m + se, color=COL[g], alpha=0.25, lw=0)
    ax[0, 2].axhline(0, color="k", lw=0.6)
    ax[0, 2].set_xlim(0, 480)
    ax[0, 2].set_xlabel("distance from RF centre (um)")
    ax[0, 2].set_ylabel("STA at OFF peak time / centre")
    ax[0, 2].set_title("C  radial profile at the OFF peak time\n(below 0 = opposite sign to the centre)", fontsize=10)
    ax[0, 2].legend(fontsize=8)
    # D: polarity counts
    x = np.arange(len(GROUPS))
    n_all = df.groupby("group").size().reindex(GROUPS)
    n_on = df[df.polarity == "ON"].groupby("group").size().reindex(GROUPS).fillna(0)
    ax[0, 3].bar(x, 100 * n_on / n_all, color=[COL[g] for g in GROUPS])
    for i, g in enumerate(GROUPS):
        ax[0, 3].text(i, 100 * n_on[g] / n_all[g] + 0.5, f"{int(n_on[g])}/{n_all[g]}", ha="center", fontsize=9)
    ax[0, 3].set_xticks(x, [LABEL[g] for g in GROUPS], fontsize=8)
    ax[0, 3].set_ylabel("% ON-centre cells")
    ax[0, 3].set_ylim(0, 100 * (n_on / n_all).max() * 1.25)
    ax[0, 3].set_title(f"D  ON-centre RFs (QI > {QI_MIN})", fontsize=10)
    # E-H: per-cell measures (OFF-centre, SNR >= 20)
    meas = [("early_opp", "E  early ON lobe in the centre\n(before the OFF peak) / OFF peak"),
            ("late_opp", "F  fast ON rebound in the centre\n(after the OFF peak) / OFF peak"),
            ("surround", "G  surround (112-240 um) at OFF peak time\n/ centre (positive = antagonistic)"),
            ("peak_ms", "H  OFF peak time (ms)\n(noise 15 Hz; 13/08 and 15/01 20 Hz)")]
    rng = np.random.default_rng(0)
    for a, (col, title) in zip(ax[1], meas):
        data = [good[good.group == g][col].values for g in GROUPS]
        for i, (g, d) in enumerate(zip(GROUPS, data)):
            a.scatter(i + rng.uniform(-0.2, 0.2, len(d)), d, s=12, color=COL[g], alpha=0.6, lw=0)
            a.plot([i - 0.28, i + 0.28], [np.nanmedian(d)] * 2, color="k", lw=2)
        a.set_xticks(x, [LABEL[g] for g in GROUPS], fontsize=7)
        a.set_title(title, fontsize=10)
        ylo, yhi = a.get_ylim()
        wt = np.concatenate([d for g, d in zip(GROUPS, data) if g in WT])
        a.text(0.5, 0.98, "vs pooled wild type:\n" + "\n".join(f"{LABEL[g].split(chr(10))[0]} {p_text(d, wt)}"
                                                               for g, d in zip(GROUPS, data) if g not in WT),
               transform=a.transAxes, ha="center", va="top", fontsize=7.5)
        a.set_ylim(ylo, yhi + 0.32 * (yhi - ylo))
        if col == "late_opp":
            sig = [100 * np.mean(good[good.group == g].eval("late_opp * snr > 4")) for g in GROUPS]
            for i, v in enumerate(sig):
                a.text(i, -0.08 - 0.06 * (i % 2), f"{v:.0f}% > 4 x noise", ha="center", fontsize=7.5, color=COL[GROUPS[i]])
            yhi = a.get_ylim()[1]
            a.set_ylim(-0.17, yhi)
        if col != "peak_ms":
            a.axhline(0, color="k", lw=0.6)
    fig.text(0.5, 0.005, f"OFF-centre cells with QI > {QI_MIN} and centre SNR >= {SNR_MIN} in A-C and E-H (black bar = median). "
             "p = Mann-Whitney test: the chance of a difference between the groups at least this big if both came from the same "
             "population. Phase_00 and Phase_02 are different fish recorded on the same day with the same stimulus.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(OUT / "rf_structure_ablation_ko_vs_wt.png", dpi=110)
    print("saved", OUT / "rf_structure_ablation_ko_vs_wt.png")


if __name__ == "__main__":
    main()
