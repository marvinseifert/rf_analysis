"""
Does the slow ON SURROUND carry the second (late) ON peak in every csteps / scf presentation, and does it survive better
after stimuli that drive the surround less (fine-pixel noise, moving bars / edges) than after coarse 32 px noise?
(15 Dec 2026, Laura.)

Recordings with white RF ring caches: 03/12, 22/07 P01, 14/08, 15/01 (12px RF), 13/08 P00 / P02, 22/10 P00 (red-cone KO).
Cells: OFF-centre white RFs, QI > 20, centre SNR >= 20, < 5 % of the 240 um disk off the stimulus.
Surround ON (STA) = largest ON value of the 112-240 um ring at -300..-30 ms / |centre peak| (as in
  fig_surround_late_on_03_12.py, computed from the ring caches). NB the STA comes from the noise period, i.e. from the
  retina's state at that time, not from the state at each presentation.
Late ON = mean rate change 150-350 ms after the light increase vs the 200 ms (csteps) / 500 ms (scf) before;
  csteps: increments to +50..+90 % (step 0 left out); scf: light on at 460, 500, 535 nm.
Per presentation: Spearman rho (surround vs late ON) and the mean PSTH of the strongest vs the weakest surround third.
'Before' = the last stimulus that is not scf / csteps / chirp: start, coarse noise (>= 32 px), fine noise (<= 12 px),
  bars / edges.
Outputs: Box Figures/rf_analysis/regional_on_off/second_on_peak_survey/surround_split_all_presentations.png (+ summary
  panel, .csv)
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as r03  # noqa: E402
import fig_ring_structure_13_08 as r13  # noqa: E402
from fig_rf_structure_blue_ablation_13_08 import features  # noqa: E402
from fig_ring_structure_03_12 import LAGS, radius_map, ring_courses  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/second_on_peak_survey")
NAS = Path("/mnt/mea_nas/Laura")
RECS = {"03/12": ("03_12", NAS / "zebrafish_03_12_2026/Phase_00", 20000),
        "22/07": ("22_07_Phase_01", NAS / "zebrafish_22_07_2026/Phase_01", 10000),
        "14/08": ("14_08_Phase_00", NAS / "zebrafish_14_08_2026/Phase_00", 20000),
        "15/01": ("15_01_Phase_00", NAS / "zebrafish_15_01_2026/Phase_00", 20000),
        "13/08 P00": ("Phase_00", NAS / "zebrafish_13_08_2026/Phase_00", 20000),
        "13/08 P02": ("Phase_02", NAS / "zebrafish_13_08_2026/Phase_02", 20000),
        "22/10 red KO": ("22_10_Phase_00", NAS / "zebrafish_22_10_2026/Phase_00", 20000)}
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
INC = [i for i, c in enumerate(CON) if c >= 50 and i > 0]
SCF_POS = [3, 4, 5]
LATE = (150, 350)
BEFORE_COL = {"start": "#1f4e9c", "coarse noise": "#c44e1a", "fine noise": "#2a9d8f", "bars / edges": "#b07d2b"}
RR = radius_map()
SEARCH = (LAGS >= -300) & (LAGS <= -30)


def rf_cells(rec):
    """{cell: surround ON fraction} for OFF-centre RFs (QI > 20, SNR >= 20, not at the stimulus edge)."""
    key, *_ = RECS[rec]
    if key == "03_12":
        st = np.load(r03.CACHE_FILE)
        items = [(c, st[f"{c}_white"]) for c, info in r03.cell_table(r03.sources()).items()
                 if info["qi"]["white"] > 20 and info["centre_from"] == "white" and f"{c}_white" in st.files]
    else:
        st = np.load(r13.paths(key)[2])
        items = [(c, st[str(c)]) for c in r13.cell_table(key) if str(c) in st.files]
    out = {}
    disk = RR < 240
    for c, z in items:
        f = features(z)
        if f["polarity"] != "OFF" or f["snr"] < 20 or np.isnan(z[50][disk]).mean() > 0.05:
            continue
        centre, sur = ring_courses(z, RR, [(0, 48), (112, 240)])
        peak = np.nanmax(np.abs(centre[SEARCH]))
        out[int(c)] = float(np.nanmax(sur[SEARCH]) / peak)
    return out


def before(st, i):
    """category + name of the last stimulus before row i that is not scf / csteps / chirp."""
    for j in range(i - 1, -1, -1):
        n = str(st.loc[j, "stimulus_name"]).strip()
        if n.startswith(("scf", "csteps", "chirp")):
            continue
        if re.search(r"bar|edge", n):
            return "bars / edges", n
        m = re.search(r"(\d+)px", n)
        if m:
            return ("coarse noise" if int(m.group(1)) >= 32 else "fine noise"), n
        return "coarse noise", n                    # 'noise', 'ternary_noise': full-field-scale noise
    return "start", ""


def psths(root, fs, st, row, cells, kind):
    per, span, bin_, base = (10, 41, 0.005, 0.2) if kind == "csteps" else (8, 33, 0.01, 0.5)
    events = [2 * i for i in INC] if kind == "csteps" else [4 * i for i in SCF_POS]
    starts = (row.begin_fr + np.asarray(row.trigger_fr_relative))[::per][:int(row.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * fs),
                                                         ("times", "<", int(starts[-1] + span * fs)),
                                                         ("cell_index", "in", list(cells))]).to_pandas()
    by = {c: g.times.values for c, g in sp.groupby("cell_index")}
    edges = np.arange(-base, 0.6 + bin_ / 2, bin_)
    t = (edges[:-1] + bin_ / 2) * 1000
    P = {}
    for c in cells:
        x = by.get(c, np.empty(0))
        H = np.array([np.histogram((x - s) / fs - ev, edges)[0] for s in starts for ev in events], float).mean(0) / bin_
        m = gaussian_filter1d(H, 2 if kind == "csteps" else 1)
        P[c] = m - m[t < 0].mean()
    return P, t


def main():
    rows, panels = [], []
    for rec, (key, root, fs) in RECS.items():
        sur = rf_cells(rec)
        st = Overview.Recording.load(root / "overview").stimulus_df.sort_values("begin_fr").reset_index(drop=True)
        t0 = st.begin_fr.min()
        for kind in ("csteps", "scf"):
            for i in st.index[st.stimulus_name == kind]:
                row = st.loc[i]
                P, t = psths(root, fs, st, row, list(sur), kind)
                late = {c: P[c][(t >= LATE[0]) & (t <= LATE[1])].mean() for c in P}
                cells = sorted(late)
                s = np.array([sur[c] for c in cells])
                l = np.array([late[c] for c in cells])
                rho, p = stats.spearmanr(s, l)
                lo, hi = np.percentile(s, [100 / 3, 200 / 3])
                strong = [c for c in cells if sur[c] >= hi]
                weak = [c for c in cells if sur[c] <= lo]
                cat, name = before(st, i)
                d = dict(recording=rec, kind=kind, stim=int(row.stimulus_index), minutes=round((row.begin_fr - t0) / fs / 60, 1),
                         before=cat, before_name=name, n=len(cells), rho=rho, p=p,
                         late_strong=np.mean([late[c] for c in strong]), late_weak=np.mean([late[c] for c in weak]),
                         p_third=stats.mannwhitneyu([late[c] for c in strong], [late[c] for c in weak]).pvalue)
                rows.append(d)
                panels.append((d, t, np.mean([P[c] for c in strong], 0), np.mean([P[c] for c in weak], 0)))
                print(rec, kind, d["minutes"], cat, f"rho {rho:+.2f} p {p:.3f}")
    D = pd.DataFrame(rows)
    D.round(3).to_csv(OUT / "surround_split_all_presentations.csv", index=False)

    # grid of PSTHs: one row per recording x kind, columns = presentations
    keys = [(r, k) for r in RECS for k in ("csteps", "scf")]
    ncol = max(sum(1 for d, *_ in panels if (d["recording"], d["kind"]) == rk) for rk in keys)
    fig, ax = plt.subplots(len(keys), ncol + 1, figsize=(3.1 * (ncol + 1), 1.9 * len(keys)), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for ri, rk in enumerate(keys):
        ax[ri, 0].text(0.95, 0.5, f"{rk[0]}\n{rk[1]}", ha="right", va="center", fontsize=10, transform=ax[ri, 0].transAxes)
        for ci, (d, t, ps, pw) in enumerate([x for x in panels if (x[0]["recording"], x[0]["kind"]) == rk]):
            a = ax[ri, ci + 1]
            a.axis("on")
            a.axvspan(*LATE, color="#eeeeee", zorder=0)
            a.plot(t, ps, color=BEFORE_COL[d["before"]], lw=1.3)
            a.plot(t, pw, color="#888888", lw=1.1)
            a.axhline(0, color="k", lw=0.4)
            a.set_xlim(-100, 600)
            a.tick_params(labelsize=6)
            sig = "*" if d["p"] < 0.05 else ""
            a.set_title(f"{d['minutes']:.0f} min, after {d['before']}\nrho {d['rho']:+.2f}{sig}  (n {d['n']})", fontsize=7.5,
                        color=BEFORE_COL[d["before"]])
    fig.suptitle("Strongest (coloured) vs weakest (grey) STA-surround third: mean response after a light increase "
                 "(csteps +50..+90 %; scf 460/500/535 nm light on), every presentation. Colour = what came before: "
                 "blue start, red coarse noise (>= 32 px / full-field noise), teal fine noise (<= 12 px), brown bars / edges.\n"
                 "rho = Spearman, STA surround ON vs late ON (150-350 ms, grey band), * p < 0.05. OFF-centre RFs, QI > 20, "
                 "SNR >= 20. STA surround measured during the noise, not at each presentation.", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.7 / (1.9 * len(keys))])
    fig.savefig(OUT / "surround_split_all_presentations.png", dpi=85)
    plt.close(fig)

    # summary: rho and strong - weak late ON per presentation, by what came before
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    cats = list(BEFORE_COL)
    for a, col, lab in ((ax[0], "rho", "Spearman rho: STA surround ON vs late ON"),
                        (ax[1], "diff", "late ON: strongest - weakest surround third (Hz)")):
        D["diff"] = D.late_strong - D.late_weak
        for k, (kind, mk) in enumerate((("csteps", "o"), ("scf", "s"))):
            for j, c in enumerate(cats):
                v = D[(D.kind == kind) & (D.before == c)]
                x = j + (k - 0.5) * 0.3 + np.random.default_rng(j).uniform(-0.08, 0.08, len(v))
                a.scatter(x, v[col], marker=mk, s=36, color=BEFORE_COL[c], edgecolor="k" if kind == "csteps" else "none",
                          lw=0.5, alpha=0.85, label=kind if j == 0 else None)
                for xi, (_, r) in zip(x, v.iterrows()):
                    a.text(xi + 0.04, r[col], r.recording.split()[0], fontsize=6, va="center")
        a.axhline(0, color="k", lw=0.6)
        a.set_xticks(range(len(cats)), [f"after {c}\n(n {int((D.before == c).sum())})" for c in cats])
        a.set_ylabel(lab)
        a.legend(fontsize=8, title="circle csteps, square scf")
    ax[0].set_title("A  does the STA surround predict the late ON?", loc="left")
    ax[1].set_title("B  how much more late ON in strong-surround cells", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "surround_split_summary.png", dpi=100)
    print(D.groupby(["before", "kind"])[["rho", "diff"]].agg(["median", "count"]).round(2))


if __name__ == "__main__":
    main()
