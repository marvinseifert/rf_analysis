"""
ONE overview figure of the ON and OFF response parts after full-field steps (16 Dec 2026, Laura):
  P1   fast transient ~35-50 ms after increments AND decrements (sign-independent; invisible to the linear STA)
  OFF  OFF response ~70-95 ms after decrements / light off
  P2a  sharp second ON peak at the START of a recording (03/12 ~200 ms; others ~270-345 ms), 460-535 nm only
  P2b  broad late ON after noise in strong-STA-surround cells (no red)
and their links to spectrum, noise and the STA; examples in other recordings; blue-cone ablation (13/08) and red-cone KO.

Rows
  1  03/12 responses: csteps start (increments / decrements, OFF-centre RFs), csteps after noise (strongest vs weakest
     STA-surround third), scf start light ON and light OFF per LED.
  2  03/12 links: spectra (scf; P1, OFF, P2a, P2b + colour-STA centre OFF + photoreceptor catch), STA centre / surround
     time courses (strong vs weak surround), what each response follows in the STA, what noise does (per-file STA and
     population responses over the recording).
  3  other wild-type recordings, first csteps (ALL cells firing >= 0.5 Hz: most have no RF analysis): 22/07, 29/01,
     05/03, 15/01; + first-presentation P2a survey of every recording.
  4  ablation / KO, first csteps (OFF-centre RFs): 14/08 WT, 13/08 P00 (blue-cone ablation), 13/08 P02 (partial),
     22/10 red-cone KO; + summary numbers.
  5  ablation / KO: mean STA centre (fast ON rebound) and scf light ON / light OFF bursts per LED.
Measures as in fig_p1_change_detector.py / fig_three_on_peaks_summary.py / fig_p2b_spectrum.py (csvs re-used from the
second_on_peak_survey folder). Responses: csteps increments / decrements of >= 150 % (steps 1-8), 5 ms bins; scf 10 ms.
Cache: second_on_peak_survey/on_off_peaks_overview.pkl.  Output: on_off_peaks_overview.png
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
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_p1_change_detector as P  # noqa: E402
import fig_ring_structure_03_12 as r03  # noqa: E402
import fig_ring_structure_13_08 as r13  # noqa: E402
from fig_rf_structure_blue_ablation_13_08 import features  # noqa: E402
from fig_ring_structure_03_12 import LAGS, radius_map, ring_courses  # noqa: E402
from fig_second_peak_spectrum import LED_C, PR, WL, catch  # noqa: E402
from fig_surround_split_all_presentations import OUT, RECS, rf_cells  # noqa: E402

NAS = Path("/mnt/mea_nas/Laura")
CACHE = OUT / "on_off_peaks_overview.pkl"
INC, DEC = [2, 4, 6, 8], [1, 3, 5, 7]
C_INC, C_DEC, C_P2A, C_P2B, C_P1 = "#c44e1a", "#1f4e9c", "#2a6fbb", "#b5541b", "#444444"
OTHER = {"22/07": ("22_07_2026", "Phase_01"), "29/01": ("29_01_2026", "Phase_00"), "05/03": ("05_03_2026", "Phase_00"),
         "15/01": ("15_01_2026", "Phase_00")}
ABL = ["14/08", "13/08 P00", "13/08 P02", "22/10 red KO"]
ABL_LAB = {"14/08": "14/08 WT", "13/08 P00": "13/08 P00 blue-cone ablated", "13/08 P02": "13/08 P02 partial ablation",
           "22/10 red KO": "22/10 red-cone KO"}
RR = radius_map()
SEARCH = (LAGS >= -300) & (LAGS <= -30)


def firing_cells(root, fs, row, per, span):
    starts = (row.begin_fr + np.asarray(row.trigger_fr_relative))[::per][:int(row.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", columns=["cell_index", "times"],
                       filters=[("times", ">=", int(starts[0])), ("times", "<", int(starts[-1] + span * fs))]).to_pandas()
    rate = sp.groupby("cell_index").size() / (len(starts) * span)
    return sorted(int(c) for c in rate.index[rate >= 0.5])


def first(st, name):
    return st[st.stimulus_name == name].sort_values("begin_fr").iloc[0]


def sta_courses(rec):
    """OFF-centre cells (SNR >= 20): centre and surround ring courses / |centre peak|, and feature dict."""
    key = RECS[rec][0]
    if key == "03_12":
        st = np.load(r03.CACHE_FILE)
        items = [(c, st[f"{c}_white"]) for c, info in r03.cell_table(r03.sources()).items()
                 if info["qi"]["white"] > 20 and info["centre_from"] == "white" and f"{c}_white" in st.files]
    else:
        st = np.load(r13.paths(key)[2])
        items = [(c, st[str(c)]) for c in r13.cell_table(key) if str(c) in st.files]
    out = {}
    for c, z in items:
        f = features(z)
        if f["polarity"] != "OFF" or f["snr"] < 20:
            continue
        cen, sur = ring_courses(z, RR, [(0, 48), (112, 240)])
        pk = np.nanmax(np.abs(cen[SEARCH]))
        out[int(c)] = dict(cen=cen / pk, sur=sur / pk, late_opp=f["late_opp"])
    return out


def build():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    R = {}
    # 03/12 + ablation / KO groups: OFF-centre RF cells
    for rec in ["03/12"] + ABL:
        key, root, fs = RECS[rec]
        cells = sorted(rf_cells(rec))
        st = Overview.Recording.load(root / "overview").stimulus_df
        whens = {"start": (first(st, "csteps"), first(st, "scf"))}
        if rec == "03/12":
            whens["after noise"] = (st[st.stimulus_index == 8].iloc[0], st[st.stimulus_index == 7].iloc[0])
        for when, (rc, rs) in whens.items():
            C, tc = P.csteps(root, fs, rc, cells)
            S, ts = P.scf(root, fs, rs, cells)
            R[(rec, when)] = dict(C=C, tc=tc, S=S, ts=ts, cells=cells)
            print(rec, when, "done", flush=True)
        R[(rec, "sta")] = sta_courses(rec)
    # other recordings: all firing cells, first csteps
    for rec, (folder, ph) in OTHER.items():
        root = NAS / f"zebrafish_{folder}" / ph
        ov = Overview.Recording.load(root / "overview")
        fs = int(ov.sampling_freq)
        rc = first(ov.stimulus_df, "csteps")
        cells = firing_cells(root, fs, rc, 10, 41)
        C, tc = P.csteps(root, fs, rc, cells)
        R[(rec, "all cells")] = dict(C=C, tc=tc, cells=cells)
        print(rec, "done", flush=True)
    pickle.dump(R, open(CACHE, "wb"))
    return R


def peaks(C, tc):
    mi, md = C[:, INC].mean((0, 1)), C[:, DEC].mean((0, 1))
    late = (tc >= 170) & (tc <= 450)
    return dict(mi=mi, md=md, ti=P.peak_t(mi, tc, 15, 60), te=P.peak_t(md, tc, 15, 60), tl=P.peak_t(md, tc, 60, 140),
                t2=tc[late][np.argmax(mi[late])], p2=mi[late].max())


def mark(a, x, y, txt, col, dy=0):
    a.annotate(txt, (x, y), xytext=(14, dy), textcoords="offset points", color=col, fontsize=8.5, fontweight="bold",
               arrowprops=dict(arrowstyle="-", color=col, lw=0.7), annotation_clip=True)


def inc_dec_panel(a, d, title, label_p2=True):
    C, tc = d["C"], d["tc"]
    k = peaks(C, tc)
    a.plot(tc, k["mi"], color=C_INC, lw=1.6, label="increments")
    a.plot(tc, k["md"], color=C_DEC, lw=1.6, label="decrements")
    a.axhline(0, color="k", lw=0.4); a.set_xlim(-60, 450)
    y = lambda m, t: m[np.argmin(np.abs(tc - t))]  # noqa: E731
    top = max(k["mi"].max(), k["md"].max())
    a.set_ylim(min(k["mi"].min(), k["md"].min(), 0) - 0.05 * top, top * 1.2)
    mark(a, k["ti"], y(k["mi"], k["ti"]), f"P1 {k['ti']:.0f}", C_INC, dy=-14)
    # early decrement peak only if it is a real local peak (a dip of >= 10 % follows before the OFF peak)
    seg = (tc > k["te"]) & (tc < k["tl"])
    if seg.any() and k["md"][seg].min() < 0.9 * y(k["md"], k["te"]) and k["te"] < 58:
        mark(a, k["te"], y(k["md"], k["te"]), f"P1 dec {k['te']:.0f}", C_DEC, dy=6)
    mark(a, k["tl"], y(k["md"], k["tl"]), f"OFF {k['tl']:.0f}", C_DEC, dy=-2)
    if label_p2 and k["p2"] > 4:
        mark(a, k["t2"], k["p2"], f"P2 {k['t2']:.0f}", C_P2A, dy=10)
    a.set_title(title, loc="left", fontsize=9)
    return k


def main():
    R = build()
    fig = plt.figure(figsize=(30, 33))
    gs = fig.add_gridspec(5, 5, hspace=0.62, wspace=0.3, left=0.04, right=0.985, top=0.92, bottom=0.03)
    fig.text(0.01, 0.985, "ON and OFF response parts after full-field light steps: 03/12, other recordings, blue-cone ablation",
             fontsize=17, fontweight="bold")
    fig.text(0.01, 0.962,
             "P1 = fast transient ~35-50 ms after increments AND decrements (cancels in the linear STA);  OFF = OFF response ~70-95 ms "
             "after decrements / light off;  P2a = sharp second ON peak at the START (03/12 ~200 ms, others ~270-345 ms), 460-535 nm only, "
             "in most cells;\nP2b = broad late ON after noise in strong-STA-surround cells, no red.  csteps = increments / decrements of "
             ">= 150 % (levels follow each other, no grey); scf = light on from dark / light off, 8 LEDs.", fontsize=11)
    row_lab = ["1  03/12: the responses", "2  03/12: links to spectrum, RF (STA) and noise",
               "3  other wild-type recordings (first csteps, all cells >= 0.5 Hz)", "4  cone ablation / KO (first csteps, OFF-centre RFs)",
               "5  cone ablation / KO: STA and scf spectra"]

    # ---------------- row 1: 03/12 responses
    d0, d1 = R[("03/12", "start")], R[("03/12", "after noise")]
    a = fig.add_subplot(gs[0, 0])
    inc_dec_panel(a, d0, f"A  csteps START (4 min), n {len(d0['cells'])} OFF-centre RFs")
    a.legend(fontsize=8, frameon=False, loc="upper right"); a.set_ylabel("rate change (Hz)"); a.set_xlabel("ms after step")
    a = fig.add_subplot(gs[0, 1])
    sta = R[("03/12", "sta")]
    sur = rf_cells("03/12")
    cells = d1["cells"]
    s = np.array([sur[c] for c in cells])
    q1, q2 = np.percentile(s, [100 / 3, 200 / 3])
    strong, weak = s >= q2, s <= q1
    tc = d1["tc"]
    for sel, col, nm in ((strong, C_P2B, "strongest surround third"), (weak, "#999999", "weakest third")):
        a.plot(tc, d1["C"][sel][:, INC].mean((0, 1)), color=col, lw=1.6, label=f"increments, {nm}")
    a.plot(tc, d1["C"][:, DEC].mean((0, 1)), color=C_DEC, lw=1, ls=":", label="decrements, all")
    a.axvspan(240, 380, color=C_P2B, alpha=0.1)
    a.text(250, a.get_ylim()[1] * 0.5 if a.get_ylim()[1] > 0 else 10, "P2b", color=C_P2B, fontweight="bold")
    a.axhline(0, color="k", lw=0.4); a.set_xlim(-60, 450); a.set_xlabel("ms after step")
    a.legend(fontsize=7.5, frameon=False)
    a.set_title("B  csteps AFTER 1 h white noise (95 min): P2a gone, P2b in strong-surround cells", loc="left", fontsize=9)
    for j, (o, nm, lt) in enumerate(((0, "ON (light on from dark)", "C"), (1, "OFF (light off)", "D"))):
        a = fig.add_subplot(gs[0, 2 + j])
        S, ts = d0["S"], d0["ts"]
        for l in range(8):
            a.plot(ts, S[:, l, o].mean(0), color=LED_C[l], lw=1.1, label=str(WL[l]))
        a.axhline(0, color="k", lw=0.4); a.set_xlim(-60, 400); a.set_xlabel(f"ms after light {'on' if o == 0 else 'off'}")
        if o == 0:
            a.text(30, a.get_ylim()[1] * 0.92, "P1", fontweight="bold", color=C_P1)
            a.text(195, a.get_ylim()[1] * 0.55, "P2a (460-535 nm)", fontweight="bold", color=C_P2A)
            a.legend(fontsize=7, ncol=2, frameon=False, title="LED nm", title_fontsize=7, loc="upper right")
        else:
            a.text(70, a.get_ylim()[1] * 0.92, "OFF", fontweight="bold", color=C_DEC)
        a.set_title(f"{lt}  scf START, light {nm}, per LED", loc="left", fontsize=9)
    a = fig.add_subplot(gs[0, 4]); a.axis("off")
    a.text(0, 1, "03/12 in one look\n\n"
           "P1   ~35 ms, increments AND decrements\n"
           "     (decrements: early peak at the same\n"
           "     latency, dip, then OFF at ~80 ms)\n"
           "     green-dominated, some red / blue\n"
           "     = colour-STA centre OFF mix\n"
           "     not predicted by any STA feature\n"
           "     falls after the start, more red\n"
           "     after noise\n\n"
           "OFF  ~80-90 ms, bluer / more UV\n\n"
           "P2a  ~200 ms, sharp, most cells,\n"
           "     460-535 nm only, not surround-\n"
           "     linked, gone by ~90 min\n\n"
           "P2b  ~200-380 ms after noise, strong-\n"
           "     surround cells (rho +0.4), no red;\n"
           "     kept by big-P2a + strong-surround\n"
           "     cells, lost by big-P2a + weak-\n"
           "     surround cells -> probably the P2a\n"
           "     channel surviving via the surround",
           va="top", fontsize=10, family="monospace")

    # ---------------- row 2: links
    a = fig.add_subplot(gs[1, 0])
    x = np.arange(8)
    Rc = catch()
    for kk, col in (("ROD 501", "k"), ("green MWS 480", "#2ca02c"), ("red LWS 570", "#d62728"), ("blue SWS2 415", "#1f50c8")):
        a.plot(x, Rc[list(PR).index(kk)], color=col, lw=0.9, ls="--", alpha=0.6, label=f"{kk} catch")
    S, ts = d0["S"], d0["ts"]
    ton = P.peak_t(S[:, :, 0].mean((0, 1)), ts, 15, 150); toff = P.peak_t(S[:, :, 1].mean((0, 1)), ts, 15, 150)
    on, off = P.win(S[:, :, 0], ts, ton).mean(0), P.win(S[:, :, 1], ts, toff).mean(0)
    sp = pd.read_csv(OUT / "p2b_spectrum.csv")
    sp = sp[(sp.recording == "03/12") & (sp.third == "strong")]
    p2a = sp[sp.when == "start"].set_index("led").loc[WL].late_Hz.values
    p2b = sp[sp.when == "after noise"].set_index("led").loc[WL].late_Hz.values
    for v, col, nm, lw in ((on, C_P1, "P1 (light on)", 2.5), (off, C_DEC, "OFF (light off)", 2), (p2a, C_P2A, "P2a (start)", 2.5),
                           (p2b, C_P2B, "P2b (92 min, strong third)", 2)):
        a.plot(x, v / np.nanmax(v), "o-", color=col, lw=lw, label=nm)
    cs = pd.read_csv(OUT / "colour_surround_03_12.csv").groupby("led").centre_off.median()
    xi = [WL.index(610), WL.index(500), WL.index(413), WL.index(365)]
    cv = cs.loc[[610, 500, 420, 365]].values
    a.plot(xi, cv / cv.max(), "s", color="k", ms=9, mfc="none", mew=2, label="colour-STA centre OFF")
    a.set_xticks(x, WL, fontsize=8); a.set_ylim(-0.5, 1.12); a.axhline(0, color="k", lw=0.4)
    a.legend(fontsize=6.8, frameon=False, loc="lower center", ncol=2)
    a.set_title("E  spectra (scf, normalised): P1 broad incl. red = STA centre;\nP2a / P2b no red; OFF bluer", loc="left", fontsize=9)
    a = fig.add_subplot(gs[1, 1])
    sta_c = [c for c in sta if c in sur]
    sur_s = np.array([sur[c] for c in sta_c])
    qq1, qq2 = np.percentile(sur_s, [100 / 3, 200 / 3])
    for sel, col, nm in ((sur_s >= qq2, C_P2B, "strongest surround third"), (sur_s <= qq1, "#999999", "weakest third")):
        cc = [c for c, ok in zip(sta_c, sel) if ok]
        a.plot(LAGS, np.nanmean([sta[c]["cen"] for c in cc], 0), color=col, lw=1.8, label=f"centre 0-48 um, {nm}")
        a.plot(LAGS, 5 * np.nanmean([sta[c]["sur"] for c in cc], 0), color=col, lw=1.5, ls="--", label=f"surround 112-240 um x5, {nm}")
    a.axhline(0, color="k", lw=0.4); a.set_xlim(-450, 50); a.set_ylim(-1.1, 0.6)
    a.annotate("fast ON lobe\n(23 % of cells > 0.2)", (-55, 0.08), (-30, 0.42), fontsize=8, arrowprops=dict(arrowstyle="->"))
    a.annotate("slow ON surround", (-230, 0.25), (-430, 0.45), fontsize=8, color=C_P2B, arrowprops=dict(arrowstyle="->", color=C_P2B))
    a.set_xlabel("time before spike (ms)"); a.set_ylabel("STA / |centre peak|")
    a.legend(fontsize=6.8, frameon=False, loc="lower left")
    a.set_title("F  white STA (20-90 min): OFF centre, fast ON lobe, slow ON surround", loc="left", fontsize=9)
    a = fig.add_subplot(gs[1, 2])
    T = pd.read_csv(OUT / "three_on_peaks_cells.csv")
    T = T[T.recording == "03/12"]
    tests = [("P1_start", "lobe", "P1 ~ STA fast\ncentre ON lobe", C_P1), ("P1_start", "surround", "P1 ~ STA\nsurround", C_P1),
             ("P2a_start", "surround", "P2a ~ STA\nsurround", C_P2A), ("P2b_after", "surround", "P2b ~ STA\nsurround", C_P2B)]
    for j, (yv, xv, lab, col) in enumerate(tests):
        for k, (kind, off_) in enumerate((("csteps", -0.18), ("scf", 0.18))):
            d = T[T.kind == kind].dropna(subset=[yv, xv])
            r, p = stats.spearmanr(d[xv], d[yv])
            a.bar(j + off_, r, 0.34, color=col, alpha=1 if kind == "csteps" else 0.5, edgecolor="k", lw=0.4)
            a.text(j + off_, r + (0.03 if r >= 0 else -0.08), ("*" if p < 0.05 else "") + kind[:2], ha="center", fontsize=7)
    a.axhline(0, color="k", lw=0.5); a.set_ylim(-0.5, 0.6)
    a.set_xticks(range(4), [t[2] for t in tests], fontsize=8); a.set_ylabel("Spearman rho over cells")
    a.set_title("G  what each response follows in the STA (cs = csteps, sc = scf; * p < 0.05)\nonly P2b follows the surround",
                loc="left", fontsize=9)
    a = fig.add_subplot(gs[1, 3])
    nf = pd.read_csv(OUT / "surround_across_noise_files_03_12.csv")
    mid = {"A 20-40 min": 30, "B 49-69 min": 59, "C 72-92 min": 82}
    for v, col, nm in (("centre", "k", "STA centre (per spike)"), ("surround", C_P2B, "STA surround ON"), ("ratio", "#e08a00", "surround / centre")):
        w = nf.pivot(index="cell", columns="file", values=v)
        rel = (w.div(w["A 20-40 min"], axis=0) if v != "centre" else w.div(w["A 20-40 min"], axis=0)).median()
        a.plot([mid[f] for f in rel.index], rel.values, "o-", color=col, lw=2, label=nm)
    sv = pd.read_csv(OUT / "second_on_peak_survey.csv")
    sv = sv[(sv.recording == "03_12_2026") & (sv.kind == "csteps")].sort_values("minutes")
    a.plot(sv.minutes, sv.fast / sv.fast.iloc[0], "s--", color=C_P1, lw=1.5, label="P1 (all cells, csteps)")
    a.plot(sv.minutes, sv.second / sv.second.iloc[0], "s--", color=C_P2A, lw=1.5, label="late peak window (all cells)")
    for x0, x1, c in ((19.5, 91.5, "#dddddd"), (99.6, 130, "#eeeeee"), (132.9, 227.2, "#e5ecf5"), (238.3, 253.3, "#eeeeee"),
                      (264.6, 352.4, "#f3e6dc")):
        a.axvspan(x0, x1, color=c, zorder=0)
    a.text(25, 1.45, "white\nnoise", fontsize=7); a.text(140, 1.45, "colour noise", fontsize=7); a.text(270, 1.45, "4px 660 nm", fontsize=7)
    a.axhline(1, color="k", lw=0.4); a.set_ylim(0, 1.6); a.set_xlabel("minutes since first stimulus"); a.set_ylabel("relative to first")
    a.legend(fontsize=6.8, frameon=False, loc="lower right")
    a.set_title("H  noise: STA centre weakens (-30 %), surround stays -> relatively\nstronger surround; P2a gone after the first hour",
                loc="left", fontsize=9)
    a = fig.add_subplot(gs[1, 4])
    sc = pd.read_csv(OUT / "single_cells.csv")
    # P2a x surround split (03/12 csteps), after noise, from the single-cell analysis: mean late peak (cross-validated)
    d0c = R[("03/12", "start")]
    k0 = peaks(d0c["C"], d0c["tc"])
    tcc = d0c["tc"]
    w2 = np.abs(tcc - k0["t2"]) <= 40
    p2a_c = d0c["C"][:, INC][:, :, w2].mean((1, 2))
    s_c = np.array([sur[c] for c in d0c["cells"]])
    big, strg = p2a_c >= np.median(p2a_c), s_c >= np.median(s_c)
    C1 = d1["C"][:, INC].mean(1)
    for sel, col, ls, nm in ((big & strg, C_P2B, "-", "big P2a + strong surround"), (big & ~strg, C_DEC, "-", "big P2a + weak surround"),
                             (~big & strg, C_P2B, ":", "small P2a + strong surround"), (~big & ~strg, C_DEC, ":", "small P2a + weak surround")):
        a.plot(tcc, C1[sel].mean(0), color=col, ls=ls, lw=1.6, label=f"{nm} (n {int(sel.sum())})")
    a.axvspan(k0["t2"] - 40, k0["t2"] + 40, color="#eeeeee", zorder=0)
    a.axhline(0, color="k", lw=0.4); a.set_xlim(-60, 450); a.set_xlabel("ms after step (csteps 95 min, increments)")
    a.legend(fontsize=7, frameon=False)
    a.set_title("I  after noise, who keeps a late ON? cells split by START P2a\nand STA surround (grey = P2a window at the start)",
                loc="left", fontsize=9)

    # ---------------- row 3: other recordings
    sv_all = pd.read_csv(OUT / "second_on_peak_survey.csv")
    for j, rec in enumerate(OTHER):
        a = fig.add_subplot(gs[2, j])
        d = R[(rec, "all cells")]
        fr = sv_all[(sv_all.recording == OTHER[rec][0]) & (sv_all.phase == OTHER[rec][1]) & (sv_all.kind == "csteps") & (sv_all.order == 1)]
        call = fr.call.iloc[0] if len(fr) else "?"
        inc_dec_panel(a, d, f"{'J' if j == 0 else ''}  {rec} first csteps, n {len(d['cells'])} cells; P2a survey: {call}")
        a.set_xlabel("ms after step")
        if j == 0:
            a.set_ylabel("rate change (Hz)"); a.legend(fontsize=8, frameon=False, loc="upper right")
    a = fig.add_subplot(gs[2, 4])
    f1 = sv_all[sv_all.order == 1].copy()
    f1["date"] = pd.to_datetime(f1.recording, format="%d_%m_%Y")
    f1 = f1.sort_values("date")
    recs = f1[["recording", "phase"]].drop_duplicates().apply(tuple, axis=1).tolist()
    colmap = {"YES": "#1f4e9c", "weak": "#e08a00", "no": "#bbbbbb", "no ON": "#eeeeee"}
    for i, rp in enumerate(recs):
        for k, kind in enumerate(("csteps", "scf")):
            r = f1[(f1.recording == rp[0]) & (f1.phase == rp[1]) & (f1.kind == kind)]
            if not len(r):
                continue
            r = r.iloc[0]
            a.scatter(k, i, s=90, color=colmap[r.call], edgecolor="k", lw=0.4)
            if r.call in ("YES", "weak"):
                a.text(k + 0.12, i, f"{r.t_second:.0f} ms", fontsize=6.5, va="center")
    a.set_yticks(range(len(recs)), [f"{r[0][:5].replace('_', '/')}/{r[0][8:]} {r[1][-2:]}" for r in recs], fontsize=6.5)
    a.set_xticks([0, 1], ["csteps", "scf"]); a.set_xlim(-0.5, 1.9); a.invert_yaxis()
    for c, l in colmap.items():
        a.scatter([], [], s=40, color=l, edgecolor="k", lw=0.4, label=c)
    a.legend(fontsize=7, frameon=False, loc="lower right", title="P2a at the 1st presentation", title_fontsize=7)
    a.set_title("K  P2a in every recording (first presentation, all cells)", loc="left", fontsize=9)

    # ---------------- row 4: ablation csteps
    nums = {}
    for j, rec in enumerate(ABL):
        a = fig.add_subplot(gs[3, j])
        d = R[(rec, "start")]
        k = inc_dec_panel(a, d, f"{'L' if j == 0 else ''}  {ABL_LAB[rec]}: first csteps, n {len(d['cells'])} OFF-centre RFs")
        a.set_xlabel("ms after step")
        if j == 0:
            a.set_ylabel("rate change (Hz)"); a.legend(fontsize=8, frameon=False, loc="upper right")
        nums[rec] = dict(P1=k["mi"][k["tc"] == k["ti"]][0] if "tc" in k else k["mi"][np.argmin(np.abs(d["tc"] - k["ti"]))],
                         OFF=k["md"][np.argmin(np.abs(d["tc"] - k["tl"]))])
    # ablation summary bars
    a = fig.add_subplot(gs[3, 4])
    sp_split = pd.read_csv(OUT / "surround_split_all_presentations.csv")
    reb = {}
    for rec in ABL + ["03/12"]:
        st_ = R[(rec, "sta")]
        reb[rec] = 100 * np.mean([v["late_opp"] > 0.2 for v in st_.values()])
    metrics = [("STA fast ON\nrebound (% cells)", {r: reb[r] for r in ABL}),
               ("P1 increments\n(Hz)", {r: nums[r]["P1"] for r in ABL}),
               ("OFF response\n(Hz)", {r: nums[r]["OFF"] for r in ABL}),
               ("surround -> late ON\nat the start (rho x 100)",
                {r: 100 * sp_split[(sp_split.recording == r) & (sp_split.kind == "csteps") & (sp_split.minutes < 10)].rho.iloc[0] for r in ABL})]
    gcol = {"14/08": "#555555", "13/08 P00": "#1f4e9c", "13/08 P02": "#8fb3e0", "22/10 red KO": "#d62728"}
    for m, (nm, vals) in enumerate(metrics):
        for g, rec in enumerate(ABL):
            a.bar(m + (g - 1.5) * 0.2, vals[rec], 0.19, color=gcol[rec], label=ABL_LAB[rec] if m == 0 else None)
            a.text(m + (g - 1.5) * 0.2, vals[rec] + 2, f"{vals[rec]:.0f}", ha="center", fontsize=6.5)
    a.set_xticks(range(len(metrics)), [m[0] for m in metrics], fontsize=8); a.axhline(0, color="k", lw=0.4)
    a.legend(fontsize=7, frameon=False, loc="upper left")
    a.set_title(f"M  summary (03/12 WT for reference: rebound {reb['03/12']:.0f} %, P1 "
                f"{peaks(R[('03/12', 'start')]['C'], R[('03/12', 'start')]['tc'])['mi'].max():.0f} Hz)", loc="left", fontsize=9)

    # ---------------- row 5: ablation STA and scf spectra
    a = fig.add_subplot(gs[4, 0])
    for rec in ["03/12"] + ABL:
        st_ = R[(rec, "sta")]
        m = np.nanmean([v["cen"] for v in st_.values()], 0)
        a.plot(LAGS, m, color=gcol.get(rec, "#2ca02c"), lw=2 if rec != "03/12" else 1.2, ls="-" if rec != "03/12" else ":",
               label=f"{ABL_LAB.get(rec, '03/12 WT')} (n {len(st_)}; rebound {reb[rec]:.0f} %)")
    a.axhline(0, color="k", lw=0.4); a.set_xlim(-400, 50); a.set_ylim(-1.05, 0.35)
    a.annotate("fast ON lobe", (-40, 0.05), (-20, 0.25), fontsize=8, arrowprops=dict(arrowstyle="->"))
    a.set_xlabel("time before spike (ms)"); a.set_ylabel("centre 0-48 um STA / |peak|"); a.legend(fontsize=7, frameon=False, loc="lower left")
    a.set_title("N  mean white STA centre, OFF-centre RFs: P00 loses the fast ON lobe", loc="left", fontsize=9)
    for j, rec in enumerate(ABL):
        a = fig.add_subplot(gs[4, j + 1])
        S, ts = R[(rec, "start")]["S"], R[(rec, "start")]["ts"]
        ton = P.peak_t(S[:, :, 0].mean((0, 1)), ts, 15, 150); toff = P.peak_t(S[:, :, 1].mean((0, 1)), ts, 15, 150)
        on, off = P.win(S[:, :, 0], ts, ton).mean(0), P.win(S[:, :, 1], ts, toff).mean(0)
        a.bar(x - 0.2, on, 0.4, color=LED_C, label=f"light ON burst ({ton:.0f} ms)")
        a.bar(x + 0.2, off, 0.4, color=LED_C, alpha=0.4, hatch="//", edgecolor="k", lw=0.3, label=f"light OFF burst ({toff:.0f} ms)")
        a.set_xticks(x, WL, fontsize=7); a.axhline(0, color="k", lw=0.4); a.legend(fontsize=7, frameon=False, loc="upper left")
        a.set_title(f"{'O' if j == 0 else ''}  {ABL_LAB[rec]}: first scf, per LED (Hz)", loc="left", fontsize=9)
    fig.text(0.01, 0.006, "Caveats: 13/08 is one fish per phase; P00 nearly stops responding after its noise (~80 min). P2a is also absent "
             "in the 14/08 WT, so its absence in 13/08 is not attributable to the ablation. Colour-STA spectra come from separate LED blocks "
             "(z only roughly comparable). LED powers measured (5 nW each) on 03/12 only.", fontsize=10)
    for r, l in enumerate(row_lab):
        a0 = [ax for ax in fig.axes if ax.get_subplotspec() is not None and ax.get_subplotspec().rowspan.start == r
              and ax.get_subplotspec().colspan.start == 0][0]
        fig.text(0.005, a0.get_position().y1 + 0.022, l, fontsize=13, fontweight="bold", color="#333333")
    fig.savefig(OUT / "on_off_peaks_overview.png", dpi=70)
    print("saved", OUT / "on_off_peaks_overview.png")


if __name__ == "__main__":
    main()
