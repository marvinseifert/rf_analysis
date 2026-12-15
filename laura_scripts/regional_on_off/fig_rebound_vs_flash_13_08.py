"""
Blue-cone ablation 13/08/2026 and red-cone KO 22/10 vs three wild types (03/12, 15/01, 22/07): do the cells with a fast ON rebound in their white STA carry the full-field ON responses,
and which wavelengths lost ON in Phase_00? (15 Dec 2026, Laura.)

Cells: OFF-centre white RFs, QI > 20, centre SNR >= 20 (rf_structure_ablation_ko_vs_wt.csv from
fig_rf_structure_blue_ablation_13_08.py). Rebound = largest 0-48 um STA value after the OFF peak / OFF peak;
'rebound' cells > 0.2, 'no rebound' < 0.1.
csteps (white, levels follow each other every 2 s: 100, -100, 90, -90 ... 10, -10 %): FIRST presentation only
  (stim 1 in every recording, before any noise; Laura 15 Dec), all 3 repeats. Large steps only (|contrast| >= 50 %).
  Rate change vs the 200 ms before the step, 5 ms bins, 10 ms Gaussian smoothing.
  fast ON = 20-80 ms after an increment, late ON = 150-350 ms, OFF = 20-150 ms after a decrement.
scf (8 LEDs, light on at 4i s from dark, off at 4i + 2 s): FIRST presentation only (stim 0 everywhere).
  LED order assumed the same as the Nov protocol (660, 610, 560, 535, 500, 460, 420, 365 nm).
  light-ON response = 30-400 ms after light on; light-OFF = 30-400 ms after light off (vs the 0.5 s before).
Run:  python fig_rebound_vs_flash_13_08.py   (cache: per-cell PSTHs in a pickle next to the figure)
Figure: Box Figures/cone_ablation_exploration/blue_cone_ablation/rebound_vs_flash_responses.png (+ .csv)
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_rf_structure_blue_ablation_13_08 import COL, GROUPS, OUT  # noqa: E402

NAS = Path("/mnt/mea_nas/Laura")
ROOTS = {"03/12": NAS / "zebrafish_03_12_2026/Phase_00", "15/01": NAS / "zebrafish_15_01_2026/Phase_00",
         "22/07": NAS / "zebrafish_22_07_2026/Phase_01", "13/08 Phase_00": NAS / "zebrafish_13_08_2026/Phase_00",
         "13/08 Phase_02": NAS / "zebrafish_13_08_2026/Phase_02", "22/10 red KO": NAS / "zebrafish_22_10_2026/Phase_00",
         "14/08": NAS / "zebrafish_14_08_2026/Phase_00"}
FS = {g: 20000 for g in ROOTS} | {"22/07": 10000}          # 22/07 Phase_01 was re-sorted at 10 kHz
# first presentation only (Laura, 15 Dec): the first csteps and the first scf of every recording, before any noise
CSTEPS = {g: [1] for g in ROOTS}
SCF = {g: [0] for g in ROOTS}
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COL = ["#7f0000", "#d62728", "#9acd32", "#2ca02c", "#17becf", "#1f3fbf", "#4b0082", "#6a3d9a"]
BIN = 0.005
EDGES = np.arange(-0.2, 0.6 + BIN / 2, BIN)
T = (EDGES[:-1] + BIN / 2) * 1000
SCF_EDGES = np.arange(-0.5, 0.6 + 0.01 / 2, 0.01)
SCF_T = (SCF_EDGES[:-1] + 0.005) * 1000
REB_HI, REB_LO = 0.2, 0.1
CACHE = OUT / "rebound_vs_flash_psths.pkl"


def spikes(root, starts, span_s, cells, fs):
    return pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts.min()) - 2 * fs),
                                                           ("times", "<", int(starts.max() + span_s * fs)),
                                                           ("cell_index", "in", list(cells))]).to_pandas()


def repeat_starts(root, stims, per_repeat):
    st = Overview.Recording.load(root / "overview").stimulus_df
    out = []
    for s in stims:
        r = st.query(f"stimulus_index=={s}").iloc[0]
        out.append((r.begin_fr + np.asarray(r.trigger_fr_relative))[::per_repeat][:int(r.nr_repeats)])
    return np.concatenate(out)


def csteps(root, stims, cells, fs):
    """{cell: (inc_psth, dec_psth)} mean over |contrast| >= 50 % steps and all repeats; Hz change."""
    starts = repeat_starts(root, stims, 10)
    sp = spikes(root, starts, 41, cells, fs)
    out = {}
    for c, g in sp.groupby("cell_index"):
        t = g.times.values
        inc, dec = [], []
        for i, con in enumerate(CON):
            if i == 0 or abs(con) < 50:
                continue
            H = np.array([np.histogram((t - s) / fs - 2 * i, EDGES)[0] for s in starts], float).mean(0) / BIN
            m = gaussian_filter1d(H, 2)
            (inc if con > 0 else dec).append(m - m[T < 0].mean())
        out[int(c)] = (np.mean(inc, 0), np.mean(dec, 0))
    return out


def scf(root, stims, cells, fs):
    """{cell: (8 x on_psth, 8 x off_psth)} Hz change, 10 ms bins."""
    starts = repeat_starts(root, stims, 8)
    sp = spikes(root, starts, 33, cells, fs)
    out = {}
    for c, g in sp.groupby("cell_index"):
        t = g.times.values
        on, off = [], []
        for i in range(8):
            for t_ev, lst in ((4 * i, on), (4 * i + 2, off)):
                H = np.array([np.histogram((t - s) / fs - t_ev, SCF_EDGES)[0] for s in starts], float).mean(0) / 0.01
                m = gaussian_filter1d(H, 2)
                lst.append(m - m[SCF_T < 0].mean())
        out[int(c)] = (np.array(on), np.array(off))
    return out


def build(df):
    res = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
    for g in GROUPS:
        if g in res:
            continue
        cells = df[df.group == g].cell.astype(int).tolist()
        res[g] = dict(csteps=csteps(ROOTS[g], CSTEPS[g], cells, FS[g]), scf=scf(ROOTS[g], SCF[g], cells, FS[g]))
        print(g, "done")
    pickle.dump(res, open(CACHE, "wb"))
    return res


def win(m, t, lo, hi):
    return m[(t >= lo) & (t <= hi)].mean()


def main():
    df = pd.read_csv(OUT / "rf_structure_ablation_ko_vs_wt.csv")
    df = df[(df.polarity == "OFF") & (df.snr >= 20)].copy()
    P = build(df)
    rows = []
    for _, r in df.iterrows():
        cs = P[r.group]["csteps"].get(int(r.cell))
        sc = P[r.group]["scf"].get(int(r.cell))
        d = dict(group=r.group, cell=int(r.cell), rebound=r.late_opp)
        if cs is not None:
            d.update(fast_on=win(cs[0], T, 20, 80), late_on=win(cs[0], T, 150, 350), off=win(cs[1], T, 20, 150))
        if sc is not None:
            for i, wl in enumerate(WL):
                d[f"scf_on_{wl}"] = win(sc[0][i], SCF_T, 30, 400)
                d[f"scf_off_{wl}"] = win(sc[1][i], SCF_T, 30, 400)
        rows.append(d)
    R = pd.DataFrame(rows)
    R["type"] = np.where(R.rebound > REB_HI, "rebound", np.where(R.rebound < REB_LO, "no rebound", "between"))
    R.to_csv(OUT / "rebound_vs_flash_responses.csv", index=False)
    print(R.groupby(["group", "type"])[["fast_on", "late_on", "off"]].median().round(1))
    print(R.groupby(["group", "type"]).size())

    fig, ax = plt.subplots(3, 7, figsize=(36, 14), gridspec_kw=dict(hspace=0.5, wspace=0.28))
    for a in ax[0, 4:]:
        a.axis("off")
    # row 1: population (all OFF-centre RF cells) per recording
    for g in GROUPS:
        cs = P[g]["csteps"]
        inc = np.array([v[0] for v in cs.values()])
        dec = np.array([v[1] for v in cs.values()])
        for a, Y in ((ax[0, 0], inc), (ax[0, 1], dec)):
            m, se = Y.mean(0), Y.std(0) / np.sqrt(len(Y))
            a.plot(T, m, color=COL[g], lw=1.8, label=f"{g} (n={len(Y)})")
            a.fill_between(T, m - se, m + se, color=COL[g], alpha=0.25, lw=0)
    for a, ttl in ((ax[0, 0], "A  csteps INCREMENTS (+50..+100 %)\nall OFF-centre RF cells"),
                   (ax[0, 1], "B  csteps DECREMENTS (-50..-100 %)\nsame cells")):
        a.axhline(0, color="k", lw=0.6); a.axvline(0, color="k", lw=0.6, ls=":")
        a.set_title(ttl, fontsize=10); a.set_xlabel("time after step (ms)"); a.set_ylabel("rate change (Hz)")
        a.legend(fontsize=8)
    x = np.arange(len(WL))
    for k, g in enumerate(GROUPS):
        sub = R[R.group == g]
        for a, key in ((ax[0, 2], "scf_on"), (ax[0, 3], "scf_off")):
            v = np.array([sub[f"{key}_{wl}"].values for wl in WL])
            m, se = np.nanmean(v, 1), np.nanstd(v, 1) / np.sqrt(v.shape[1])
            a.errorbar(x + (k - 2.5) * 0.12, m, se, fmt="o-", color=COL[g], ms=4, lw=1.4, capsize=2, label=g)
    for a, ttl in ((ax[0, 2], "C  scf light ON (from dark), 30-400 ms, per LED"),
                   (ax[0, 3], "D  scf light OFF (to dark), 30-400 ms, per LED")):
        a.axhline(0, color="k", lw=0.6)
        a.set_xticks(x, [str(w) for w in WL]); a.set_xlabel("LED (nm)"); a.set_ylabel("rate change (Hz), mean +- s.e.m.")
        a.set_title(ttl, fontsize=10); a.legend(fontsize=8)
    # row 2: csteps increments, rebound vs no rebound, per recording
    for j, g in enumerate(GROUPS):
        a = ax[1, j]
        sub = R[R.group == g]
        for typ, ls in (("rebound", "-"), ("no rebound", "--")):
            cells = sub[sub.type == typ].cell
            Y = np.array([P[g]["csteps"][c][0] for c in cells if c in P[g]["csteps"]])
            if len(Y) == 0:
                continue
            m, se = Y.mean(0), Y.std(0) / np.sqrt(len(Y))
            a.plot(T, m, color=COL[g], ls=ls, lw=1.8, label=f"{typ} (n={len(Y)})")
            a.fill_between(T, m - se, m + se, color=COL[g], alpha=0.18, lw=0)
        a.axhline(0, color="k", lw=0.6); a.axvline(0, color="k", lw=0.6, ls=":")
        a.axvspan(20, 80, color="#f2e6c9", zorder=0); a.axvspan(150, 350, color="#e3ecf5", zorder=0)
        a.set_title(f"{'EFGHIJ'[j]}  {g}: csteps increments\nSTA rebound > {REB_HI} vs < {REB_LO} x OFF", fontsize=10)
        a.set_xlabel("time after step (ms)"); a.set_ylabel("rate change (Hz)"); a.legend(fontsize=8, loc="upper right")
    # K: per-cell fast and late ON vs rebound
    a = ax[1, 6]
    for g in GROUPS:
        sub = R[R.group == g]
        a.scatter(sub.rebound, sub.fast_on, s=14, color=COL[g], alpha=0.7, lw=0, label=g)
    a.axhline(0, color="k", lw=0.6); a.axvline(REB_HI, color="k", lw=0.6, ls=":")
    a.set_xlabel("STA rebound (fraction of OFF peak)"); a.set_ylabel("csteps fast ON, 20-80 ms (Hz)")
    a.set_title("K  per cell: STA rebound vs fast step ON", fontsize=10); a.legend(fontsize=8)
    # row 3: scf light ON per LED, rebound vs no rebound
    for j, g in enumerate(GROUPS):
        a = ax[2, j]
        sub = R[R.group == g]
        txt = []
        for typ, mk, off in (("rebound", "o-", -0.12), ("no rebound", "s--", 0.12)):
            s2 = sub[sub.type == typ]
            if len(s2) == 0:
                continue
            v = np.array([s2[f"scf_on_{wl}"].values for wl in WL])
            a.errorbar(x + off, np.nanmean(v, 1), np.nanstd(v, 1) / np.sqrt(v.shape[1]), fmt=mk, color=COL[g], ms=4,
                       lw=1.3, capsize=2, label=f"{typ} (n={len(s2)})")
        for wl in WL:
            r1 = sub[sub.type == "rebound"][f"scf_on_{wl}"].dropna()
            r0 = sub[sub.type == "no rebound"][f"scf_on_{wl}"].dropna()
            txt.append(mannwhitneyu(r1, r0).pvalue if len(r1) >= 3 and len(r0) >= 3 else np.nan)
        for i, p in enumerate(txt):
            if np.isfinite(p) and p < 0.05:
                a.text(i, a.get_ylim()[1], "*", ha="center", va="top", fontsize=14)
        a.axhline(0, color="k", lw=0.6)
        a.set_xticks(x, [str(w) for w in WL]); a.set_xlabel("LED (nm)"); a.set_ylabel("light-ON rate change (Hz)")
        a.set_title(f"{'LMNOPQ'[j]}  {g}: scf light ON per LED\nrebound vs no-rebound cells (* p < 0.05)", fontsize=10)
        a.legend(fontsize=8)
    ax[2, 6].axis("off")
    ax[2, 6].text(0, 0.95, "Cells: OFF-centre white RFs, QI > 20, centre SNR >= 20.\n"
                  f"Rebound cells: fast ON lobe after the OFF peak in the\ncentre STA > {REB_HI} x OFF; no rebound: < {REB_LO}.\n\n"
                  "csteps: FIRST presentation only (before any noise),\nsteps of 50-100 % contrast; shaded windows =\n"
                  "fast ON (20-80 ms) and late ON (150-350 ms).\n\n"
                  "scf: FIRST presentation only, from dark, 2 s per LED;\nLED order assumed the same as in the Nov protocol.\n\n"
                  "p = Mann-Whitney: chance of a difference this big\nbetween the two cell groups if they responded the same.",
                  va="top", fontsize=9.5, transform=ax[2, 6].transAxes)
    fig.savefig(OUT / "rebound_vs_flash_responses.png", dpi=100, bbox_inches="tight")
    print("saved", OUT / "rebound_vs_flash_responses.png")


if __name__ == "__main__":
    main()
