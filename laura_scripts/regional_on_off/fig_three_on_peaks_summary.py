"""
Summary of the three ON responses after a light increase (16 Dec 2026, Laura):
  P1  fast ON       ~40-75 ms, every presentation
  P2a early second  sharp, after a dip: 03/12 ~200 ms, 22/07 ~265-290 ms; START of a recording, fades over ~1 h
  P2b late broad    after noise: 03/12 csteps ~280 ms (240-380), 22/07 ~360 ms (280-420); follows the STA surround
and how they link to the STA surround, the spectrum, and (new) whether P1 follows the fast ON lobe of the STA CENTRE.

Recordings: 03/12 (start vs 92-95 min, after 1 h of 32 px white noise) and 22/07 P01 (start vs 361-363 min, after 32 px
noise); csteps increments +50..+90 %, scf light on at 460 / 500 / 535 nm (rate change vs before).
RF cells: OFF-centre white RFs, QI > 20, SNR >= 20, < 5 % off the stimulus (as fig_surround_split_all_presentations.py).
STA measures (16 um ring method, centre 0-48 um, surround 112-240 um):
  surround ON = max of the surround ring at -300..-30 ms / |centre peak|;
  fast centre ON lobe = max of the centre ring (positive = ON) at lags SHORTER than the OFF peak (OFF peak+10 .. -10 ms)
     / |centre peak|: brightening that comes shortly before a spike -> predicts a fast ON response to a step.
Per cell: P1 = rate at the start population P1 peak +-15 ms; P2a = rate at the start P2a peak +-40 ms minus the dip
  (+-20 ms); P2b = mean rate in the after-noise broad window; P1 change = (after - start) / (after + start), cells with
  P1 > 2 Hz at the start. Same windows at the start and after noise. Spearman rank correlations.
Spectrum panel from second_peak_spectrum.csv (fig_second_peak_spectrum.py); timeline panel from
second_on_peak_survey.csv + surround_split_all_presentations.csv (all cells, population means).
Output: Box .../second_on_peak_survey/three_on_peaks_summary.png + three_on_peaks_cells.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as r03  # noqa: E402
import fig_ring_structure_13_08 as r13  # noqa: E402
from fig_ring_structure_03_12 import LAGS, radius_map, ring_courses  # noqa: E402
from fig_second_peak_cell_by_cell import BROAD, PICK, per_repeat, second, windows  # noqa: E402
from fig_second_peak_spectrum import PR, WL, catch  # noqa: E402
from fig_surround_split_all_presentations import OUT, RECS  # noqa: E402

RR = radius_map()
SEARCH = (LAGS >= -300) & (LAGS <= -30)
C1, C2A, C2B = "#555555", "#1f4e9c", "#c44e1a"
REC_C = {"03/12": "#1b7837", "22/07": "#762a83", "29/01": "#b35806", "05/03": "#2166ac", "14/08": "#8c510a", "15/01": "#01665e"}


def sta_cells(rec):
    """{cell: dict(surround, lobe, t_lobe, t_off, centre course / |peak|)} for OFF-centre RFs."""
    key = RECS[rec][0]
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
        if np.isnan(z[50][disk]).mean() > 0.05:
            continue
        cen, sur = ring_courses(z, RR, [(0, 48), (112, 240)])
        w = np.flatnonzero(SEARCH)
        k = w[np.nanargmax(np.abs(cen[w]))]
        peak = abs(cen[k])
        if cen[k] > 0 or peak / np.nanstd(cen[LAGS <= -500]) < 20:
            continue
        fast = (LAGS > LAGS[k] + 5) & (LAGS <= -10)
        j = np.flatnonzero(fast)[np.nanargmax(cen[fast])] if fast.any() else k
        out[int(c)] = dict(surround=float(np.nanmax(sur[SEARCH]) / peak), lobe=float(max(cen[j], 0) / peak),
                           t_lobe=float(LAGS[j]), t_off=float(LAGS[k]), course=cen / peak)
    return out


def p1_window(m, t):
    f = (t >= 20) & (t <= 120)
    return t[np.flatnonzero(f)[np.argmax(m[f])]]


def collect():
    rows, pops = [], {}
    for rec, kinds in PICK.items():
        key, root, fs = RECS[rec]
        sta = sta_cells(rec)
        st = Overview.Recording.load(root / "overview").stimulus_df
        t0 = st.begin_fr.min()
        for kind, (s0, s1) in kinds.items():
            A, t, ra = per_repeat(root, fs, st[st.stimulus_index == s0].iloc[0], kind)
            B, _, rb = per_repeat(root, fs, st[st.stimulus_index == s1].iloc[0], kind)
            firing = sorted(c for c in A if c in B and ra[c] >= 0.5 and rb[c] >= 0.5)
            mA = np.mean([A[c].mean(0) for c in firing], 0)
            mB = np.mean([B[c].mean(0) for c in firing], 0)
            t1 = p1_window(mA, t)
            td, ts = windows(mA, t)
            lo, hi = BROAD[rec]
            rf = [c for c in firing if c in sta]
            s = np.array([sta[c]["surround"] for c in rf])
            q1, q2 = np.percentile(s, [100 / 3, 200 / 3])
            strong = [c for c in rf if sta[c]["surround"] >= q2]
            weak = [c for c in rf if sta[c]["surround"] <= q1]
            mins = (st[st.stimulus_index == s1].iloc[0].begin_fr - t0) / fs / 60
            pops[(rec, kind)] = dict(t=t, start=mA, after=mB, strong=np.mean([B[c].mean(0) for c in strong], 0),
                                     weak=np.mean([B[c].mean(0) for c in weak], 0), t1=t1, td=td, ts=ts, b=(lo, hi), mins=mins,
                                     t1_after=p1_window(mB, t), tb=t[(t >= lo) & (t <= hi)][np.argmax(
                                         (np.mean([B[c].mean(0) for c in strong], 0) - np.mean([B[c].mean(0) for c in weak], 0))[(t >= lo) & (t <= hi)])],
                                     n=len(firing), n_rf=len(rf))
            for c in rf:
                a, b = A[c].mean(0), B[c].mean(0)
                p1a, p1b = a[np.abs(t - t1) <= 15].mean(), b[np.abs(t - t1) <= 15].mean()
                rows.append(dict(recording=rec, kind=kind, cell=c, P1_start=p1a, P1_after=p1b,
                                 P1_change=(p1b - p1a) / (abs(p1b) + abs(p1a)) if p1a > 2 else np.nan,
                                 P2a_start=second(a, t, td, ts), P2b_after=b[(t >= lo) & (t <= hi)].mean(),
                                 **{k: v for k, v in sta[c].items() if k != "course"}))
        pops[(rec, "sta")] = sta
    return pd.DataFrame(rows), pops


def label_peak(a, x, y, txt, col):
    a.annotate(txt, (x, y), (x + 40, y * 0.85), color=col, fontsize=9, fontweight="bold",
               arrowprops=dict(arrowstyle="-", color=col, lw=0.8))


def main():
    D, pops = collect()
    D.round(4).to_csv(OUT / "three_on_peaks_cells.csv", index=False)
    keys = [(r, k) for r in PICK for k in ("csteps", "scf")]
    fig = plt.figure(figsize=(24, 22))
    gs = fig.add_gridspec(4, 4, hspace=0.5, wspace=0.28, left=0.05, right=0.98, top=0.93, bottom=0.04)

    # A start, B after noise (all eight PSTH panels share one y scale)
    psth_axes = []
    for i, rk in enumerate(keys):
        p = pops[rk]
        t = p["t"]
        a = fig.add_subplot(gs[0, i]); psth_axes.append(a)
        a.plot(t, p["start"], color="k", lw=1.6)
        a.axvspan(p["t1"] - 15, p["t1"] + 15, color=C1, alpha=0.15)
        a.axvspan(p["ts"] - 40, p["ts"] + 40, color=C2A, alpha=0.15)
        i1, i2 = np.argmin(np.abs(t - p["t1"])), np.argmin(np.abs(t - p["ts"]))
        label_peak(a, p["t1"], p["start"][i1], f"P1 {p['t1']:.0f} ms", C1)
        label_peak(a, p["ts"], p["start"][i2], f"P2a {p['ts']:.0f} ms", C2A)
        a.axhline(0, color="k", lw=0.4); a.set_xlim(-100, 600)
        a.set_title(f"{'A' if i == 0 else ''}  {rk[0]} {rk[1]}: START (all {p['n']} firing cells)", loc="left", fontsize=10)
        a.set_ylabel("rate change (Hz)" if i == 0 else "")
        a = fig.add_subplot(gs[1, i]); psth_axes.append(a)
        a.plot(t, p["strong"], color=C2B, lw=1.6, label="strongest STA-surround third")
        a.plot(t, p["weak"], color="#999999", lw=1.3, label="weakest third")
        a.plot(t, p["after"], color="k", lw=0.8, ls=":", label="all firing cells")
        a.plot([], [], color=C2A, alpha=0.3, lw=6, label="blue band = P2a window at the start")
        a.axvspan(*p["b"], color=C2B, alpha=0.12)
        a.axvspan(p["ts"] - 40, p["ts"] + 40, color=C2A, alpha=0.10)          # where P2a was at the start
        i1 = np.argmin(np.abs(t - p["t1_after"]))
        label_peak(a, p["t1_after"], p["strong"][i1], f"P1 {p['t1_after']:.0f} ms", C1)
        ib = np.argmin(np.abs(t - p["tb"]))
        label_peak(a, p["tb"], p["strong"][ib], f"P2b {p['tb']:.0f} ms", C2B)
        a.axhline(0, color="k", lw=0.4); a.set_xlim(-100, 600)
        a.set_xlabel("time after light increase (ms)")
        a.set_title(f"{'B' if i == 0 else ''}  {rk[0]} {rk[1]}: AFTER NOISE ({p['mins']:.0f} min; {p['n_rf']} OFF-centre RFs)",
                    loc="left", fontsize=10)
        if i == 0:
            a.legend(fontsize=7.5, frameon=False); a.set_ylabel("rate change (Hz)")

    lims = np.array([a.get_ylim() for a in psth_axes])
    for a in psth_axes:
        a.set_ylim(lims[:, 0].min(), lims[:, 1].max())

    # C1 timing
    a = fig.add_subplot(gs[2, 0])
    for j, rk in enumerate(keys):
        p = pops[rk]
        a.plot([p["t1"]], [j], "o", color=C1, ms=9)
        a.plot([p["ts"] - 40, p["ts"] + 40], [j, j], color=C2A, lw=5, alpha=0.4); a.plot([p["ts"]], [j], "o", color=C2A, ms=9)
        a.plot(list(p["b"]), [j - 0.2, j - 0.2], color=C2B, lw=5, alpha=0.4); a.plot([p["tb"]], [j - 0.2], "o", color=C2B, ms=9)
    a.set_yticks(range(len(keys)), [f"{r} {k}" for r, k in keys]); a.set_ylim(len(keys) - 0.2, -0.6)
    a.set_xlim(0, 450); a.set_xlabel("peak time after light increase (ms)")
    for x, l, c in ((30, "P1", C1), (150, "P2a (start)", C2A), (330, "P2b (after noise)", C2B)):
        a.text(x, len(keys) - 0.45, l, color=c, fontsize=10, fontweight="bold")
    a.set_title("C  timing (dot = peak; bar = P2a window / P2b half-max span)", loc="left", fontsize=10)

    # C2 spectrum
    a = fig.add_subplot(gs[2, 1])
    S = pd.read_csv(OUT / "second_peak_spectrum.csv")
    R = catch()
    x = np.arange(8)
    for k, col in (("ROD 501", "k"), ("green MWS 480", "#2ca02c"), ("red LWS 570", "#d62728")):
        a.plot(x, R[list(PR).index(k)], color=col, lw=1, ls="--", alpha=0.7, label=f"{k} catch")
    starts = ["03/12 0 min", "22/07 0 min", "29/01 0 min", "05/03 0 min"]
    for lab in starts:
        s = S[S.presentation == lab].set_index("led").loc[WL]
        f, sec = s.fast_Hz.values, s.second_Hz.values
        a.plot(x, f / f.max(), color=C1, lw=1, alpha=0.6)
        a.plot(x, sec / sec.max(), color=C2A, lw=1, alpha=0.6)
    for lab, col, nm in (("fast_Hz", C1, "P1"), ("second_Hz", C2A, "P2a")):
        M = np.array([(lambda v: v / v.max())(S[S.presentation == l].set_index("led").loc[WL][lab].values) for l in starts])
        a.plot(x, M.mean(0), "o-", color=col, lw=3, label=f"{nm} (mean of 4 starts)")
    a.set_xticks(x, WL, fontsize=8); a.set_xlabel("LED (nm)"); a.set_ylabel("normalised"); a.axhline(0, color="k", lw=0.4)
    a.set_ylim(-0.3, 1.1); a.legend(fontsize=7, frameon=False, loc="upper left")
    a.set_title("D  spectrum (scf, start): P1 broad incl. red; P2a 460-535 nm only\n(thin = 03/12, 22/07, 29/01, 05/03)",
                loc="left", fontsize=10)

    # C3 correlations
    a = fig.add_subplot(gs[2, 2:])
    tests = [("P1_start", "lobe", "P1 ~ fast centre ON lobe", C1, None),
             ("P1_start", "surround", "P1 ~ surround", C1, "//"),
             ("P1_change", "lobe", "P1 change ~ centre lobe", "#aaaaaa", None),
             ("P1_change", "surround", "P1 change ~ surround", "#aaaaaa", "//"),
             ("P2a_start", "surround", "P2a ~ surround", C2A, "//"),
             ("P2b_after", "surround", "P2b ~ surround", C2B, "//"),
             ("P2b_after", "lobe", "P2b ~ centre lobe", C2B, None)]
    wd = 0.11
    for ti, (y, xv, lab, col, hatch) in enumerate(tests):
        for j, rk in enumerate(keys):
            d = D[(D.recording == rk[0]) & (D.kind == rk[1])].dropna(subset=[y, xv])
            r, p = stats.spearmanr(d[xv], d[y])
            xx = j + (ti - 3) * wd
            a.bar(xx, r, wd * 0.9, color=col, hatch=hatch, edgecolor="w" if hatch else col, label=lab if j == 0 else None)
            if p < 0.05:
                a.text(xx, r + (0.03 if r >= 0 else -0.07), "**" if p < 0.01 else "*", ha="center", fontsize=10)
    a.axhline(0, color="k", lw=0.5)
    a.set_xticks(range(len(keys)), [f"{r} {k}\n(n {len(D[(D.recording == r) & (D.kind == k)])} RF cells)" for r, k in keys])
    a.set_ylabel("Spearman rho (cells)"); a.set_ylim(-0.6, 0.8)
    a.legend(fontsize=8, ncol=4, frameon=False, loc="upper center")
    a.set_title("E  what each response follows in the STA (hatched = surround, plain = fast centre ON lobe); * p < 0.05, ** p < 0.01",
                loc="left", fontsize=10)

    # D1 P1 vs centre lobe scatter (csteps)
    a = fig.add_subplot(gs[3, 0])
    for rec in PICK:
        d = D[(D.recording == rec) & (D.kind == "csteps")]
        a.scatter(d.lobe, d.P1_start, s=22, color=REC_C[rec], label=rec, alpha=0.8, edgecolor="k", lw=0.3)
    a.set_xlabel("fast centre ON lobe in the STA (/ |OFF peak|)"); a.set_ylabel("P1 at the start, csteps (Hz)")
    a.legend(fontsize=8, frameon=False); a.axhline(0, color="k", lw=0.4)
    a.set_title("F  P1 vs the STA's fast centre ON lobe (csteps, start)", loc="left", fontsize=10)

    # D2 centre STA by P1 thirds
    a = fig.add_subplot(gs[3, 1])
    for rec, ls in (("03/12", "-"), ("22/07", "--")):
        sta = pops[(rec, "sta")]
        d = D[(D.recording == rec) & (D.kind == "csteps")]
        q1, q2 = np.percentile(d.P1_start, [100 / 3, 200 / 3])
        for sel, col, nm in ((d.P1_start >= q2, C2B, "strongest P1 third"), (d.P1_start <= q1, "#999999", "weakest P1 third")):
            m = np.nanmean([sta[c]["course"] for c in d.cell[sel]], 0)
            a.plot(LAGS, m, color=col, ls=ls, lw=1.6, label=f"{rec} {nm}")
    a.axhline(0, color="k", lw=0.4); a.set_xlim(-400, 50); a.set_ylim(-1.1, 0.6)
    a.set_xlabel("time before spike (ms)"); a.set_ylabel("centre 0-48 um STA / |peak|")
    a.legend(fontsize=7, frameon=False)
    a.set_title("G  mean centre STA, cells split by P1 (csteps start)\nfast ON lobe = positive part right of the OFF peak",
                loc="left", fontsize=10)

    # D3 timeline P1 and P2 (population)
    a = fig.add_subplot(gs[3, 2])
    sv = pd.read_csv(OUT / "second_on_peak_survey.csv")
    sp = pd.read_csv(OUT / "surround_split_all_presentations.csv")
    pairs = {"03/12": ("03_12_2026", "Phase_00"), "22/07": ("22_07_2026", "Phase_01"), "29/01": ("29_01_2026", "Phase_00"),
             "14/08": ("14_08_2026", "Phase_00"), "15/01": ("15_01_2026", "Phase_00")}
    mk = {"start": "o", "coarse noise": "s", "fine noise": "D", "bars / edges": "^"}
    for rec, (rr, ph) in pairs.items():
        v = sv[(sv.recording == rr) & (sv.phase == ph) & (sv.kind == "csteps")].sort_values("minutes")
        a.plot(v.minutes, v.fast / v.fast.iloc[0], "-", color=REC_C[rec], lw=1.4, label=rec)
        a.plot(v.minutes, v.second / v.fast.iloc[0], ":", color=REC_C[rec], lw=1.2)
        b = sp[(sp.recording == rec) & (sp.kind == "csteps")]
        for _, r in v.iterrows():
            m = b[np.isclose(b.minutes, r.minutes, atol=1)]
            cat = m.before.iloc[0] if len(m) else "start" if r.minutes < 10 else None
            if cat:
                a.plot(r.minutes, r.fast / v.fast.iloc[0], mk[cat], color=REC_C[rec], ms=7, mec="k", mew=0.4)
    for cat, m in mk.items():
        a.plot([], [], m, color="w", mec="k", label=f"after {cat}")
    a.axhline(0, color="k", lw=0.4)
    a.set_xlabel("minutes since first stimulus"); a.set_ylabel("rate / P1 at the start")
    a.legend(fontsize=7, frameon=False, ncol=2)
    a.set_title("H  population P1 (solid) and second-peak window (dotted) over the\nrecording, csteps; marker = what came before",
                loc="left", fontsize=10)

    # D4 summary text
    a = fig.add_subplot(gs[3, 3]); a.axis("off")
    def rho(y, xv, kind="csteps"):  # noqa: E306
        out = []
        for rec in PICK:
            d = D[(D.recording == rec) & (D.kind == kind)].dropna(subset=[y, xv])
            r, p = stats.spearmanr(d[xv], d[y]); out.append(f"{rec} {r:+.2f}{'*' if p < 0.05 else ''}")
        return ", ".join(out)
    txt = ("P1  fast ON, ~40-75 ms\n"
           "  every presentation, all cell groups; broad spectrum incl. red\n"
           f"  ~ fast centre ON lobe (csteps): {rho('P1_start', 'lobe')}\n"
           f"  ~ surround (csteps): {rho('P1_start', 'surround')}\n"
           "  falls after the start (also after bars only, 22/07)\n\n"
           "P2a  sharp second peak, ~200 ms (03/12) / ~270-290 ms (22/07)\n"
           "  start of a recording only, fades over ~1 h (more than P1)\n"
           "  460-535 nm only (rod 501 or green cone 480)\n"
           f"  ~ surround (csteps): {rho('P2a_start', 'surround')}\n\n"
           "P2b  broad late ON after noise, ~240-420 ms\n"
           f"  ~ surround (csteps): {rho('P2b_after', 'surround')}\n"
           f"  ~ centre lobe (csteps): {rho('P2b_after', 'lobe')}\n"
           "  cells with a big P2a are NOT the P2b cells\n\n"
           "* p < 0.05 (Spearman, OFF-centre RF cells)")
    a.text(0, 1, txt, va="top", fontsize=9.5, family="monospace")
    a.set_title("I  summary", loc="left", fontsize=10)

    fig.suptitle("Three ON responses after a light increase: P1 (fast ON), P2a (sharp second peak at the start), "
                 "P2b (broad late ON after noise, surround-linked).\n03/12 and 22/07; OFF-centre RFs QI > 20 for the STA links. "
                 "csteps increments +50..+90 %; scf light on at 460/500/535 nm.", fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / "three_on_peaks_summary.png", dpi=80)
    for (y, xv) in (("P1_start", "lobe"), ("P1_start", "surround"), ("P1_change", "lobe"), ("P1_change", "surround"),
                    ("P2a_start", "surround"), ("P2b_after", "surround"), ("P2b_after", "lobe")):
        print(y, xv, "csteps:", rho(y, xv), "| scf:", rho(y, xv, "scf"))
    print("saved")


if __name__ == "__main__":
    main()
