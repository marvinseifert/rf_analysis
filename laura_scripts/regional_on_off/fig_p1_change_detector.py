"""
Is P1 (fast ON, ~35-65 ms) a sign-independent CHANGE response that a linear STA cannot see? (16 Dec 2026, Laura.)

Test 1  csteps: levels follow each other without grey (CON = +100, -100, +90, -90 ... +10, -10, 2 s each), so even
        steps are increments (+190 % ... +30 %, step 0 from the previous repeat's -10 %) and odd steps decrements.
        Per OFF-centre cell and step: fast burst = rate at the population fast peak (15-120 ms, found separately for
        increments and decrements) +-15 ms minus the 100 ms before the step; latency = per-cell peak 15-120 ms (cells
        with a burst >= 5 Hz). Compared per cell: increment vs decrement burst (size, latency), and vs step size.
Test 2  scf: light on (4j s) and light off (4j + 2 s) for each of the 8 LEDs: per cell, fast burst after on and after
        off (population peak 15-150 ms +-15 ms, minus the 300 ms before); spectra of the on- and the off-burst.
Test 3  03/12: each cell's own P1 spectrum (scf, light on; also the off-burst) vs its own colour-STA centre OFF
        spectrum (colour noise 133-230 min; fig_colour_surround_03_12 cache; 610 / 500 / 420~413 / 365 nm), per-cell
        Pearson r over the 4 LEDs; null = the same with another cell's STA spectrum (all pairs).
Cells: OFF-centre white RFs (QI > 20, SNR >= 20; fig_surround_split_all_presentations.rf_cells).
Presentations: 03/12 start (csteps 4 min / scf 0 min), after noise (95 / 92 min), after colour noise (232 / 229 min);
22/07 start and after noise (361 / 363 min).
Outputs: Box .../second_on_peak_survey/p1_change_detector.png + p1_change_detector_cells.csv
"""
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
from fig_ring_structure_03_12 import LAGS  # noqa: E402
from fig_second_peak_spectrum import LED_C, WL  # noqa: E402
from fig_surround_split_all_presentations import OUT, RECS, rf_cells  # noqa: E402

CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
JUMP = [CON[i] - CON[i - 1] for i in range(len(CON))]            # step 0: -10 -> +100 = +110
PRES = {"03/12": {"start": (1, 0), "after noise": (8, 7), "after colour noise": (17, 16)},
        "22/07": {"start": (1, 0), "after noise": (15, 16)}}
SEARCH = (LAGS >= -300) & (LAGS <= -30)
COL_INC, COL_DEC = "#c44e1a", "#1f4e9c"


def spikes(root, fs, row, per, span, cells):
    starts = (row.begin_fr + np.asarray(row.trigger_fr_relative))[::per][:int(row.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * fs),
                                                         ("times", "<", int(starts[-1] + span * fs)),
                                                         ("cell_index", "in", list(cells))]).to_pandas()
    return starts, {c: g.times.values for c, g in sp.groupby("cell_index")}


def event_psth(x, starts, fs, ev, edges, bin_):
    H = np.array([np.histogram((x - s) / fs - ev, edges)[0] for s in starts], float).mean(0) / bin_
    return gaussian_filter1d(H, 1)


def csteps(root, fs, row, cells):
    """cells x 20 steps x time (Hz), t."""
    starts, by = spikes(root, fs, row, 10, 41, cells)
    edges = np.arange(-0.2, 0.4 + 0.0025, 0.005)
    t = (edges[:-1] + 0.0025) * 1000
    A = np.array([[event_psth(by.get(c, np.empty(0)), starts, fs, 2 * i, edges, 0.005) for i in range(20)] for c in cells])
    return A - A[..., (t >= -100) & (t < 0)].mean(-1, keepdims=True), t


def scf(root, fs, row, cells):
    """cells x 8 LEDs x (on, off) x time (Hz), t."""
    starts, by = spikes(root, fs, row, 8, 33, cells)
    edges = np.arange(-0.3, 0.4 + 0.005, 0.01)
    t = (edges[:-1] + 0.005) * 1000
    A = np.array([[[event_psth(by.get(c, np.empty(0)), starts, fs, 4 * j + o, edges, 0.01) for o in (0, 2)]
                   for j in range(8)] for c in cells])
    return A - A[..., t < 0].mean(-1, keepdims=True), t


def peak_t(m, t, lo=15, hi=120):
    w = (t >= lo) & (t <= hi)
    return t[np.flatnonzero(w)[np.argmax(m[w])]]


def win(A, t, tp, h=15):
    return A[..., np.abs(t - tp) <= h].mean(-1)


def cell_latency(A, t, lo=15, hi=120):
    w = (t >= lo) & (t <= hi)
    return t[np.flatnonzero(w)[np.argmax(A[..., w], -1)]]


def colour_centre(cells):
    st = np.load(r03.CACHE / "colour_surround_all.npz")
    out = {}
    for c in cells:
        v = []
        for led in ("610", "500", "420", "365"):
            k = f"{c}_{led}"
            if k not in st.files or np.isnan(st[k][0][SEARCH]).all():
                v = None; break
            v.append(-np.nanmin(st[k][0][SEARCH]))
        if v is not None:
            out[c] = np.array(v)
    return out


def main():
    rows, res = [], {}
    for rec, pres in PRES.items():
        key, root, fs = RECS[rec]
        cells = sorted(rf_cells(rec))
        st = Overview.Recording.load(root / "overview").stimulus_df
        t0 = st.begin_fr.min()
        for when, (s_cst, s_scf) in pres.items():
            r_c = st[st.stimulus_index == s_cst].iloc[0]
            r_s = st[st.stimulus_index == s_scf].iloc[0]
            C, tc = csteps(root, fs, r_c, cells)
            S, ts = scf(root, fs, r_s, cells)
            inc, dec = list(range(2, 20, 2)), list(range(1, 20, 2))
            mi, md = C[:, inc].mean((0, 1)), C[:, dec].mean((0, 1))
            ti, td = peak_t(mi, tc), peak_t(md, tc)
            amp_step = np.stack([win(C[:, i], tc, ti if i % 2 == 0 else td) for i in range(20)], 1)   # cells x steps
            big_inc, big_dec = [2, 4, 6, 8], [1, 3, 5, 7]                                               # |jump| >= 150 %
            ai, ad = amp_step[:, big_inc].mean(1), amp_step[:, big_dec].mean(1)
            li = cell_latency(C[:, big_inc].mean(1), tc); ld = cell_latency(C[:, big_dec].mean(1), tc)
            s_on, s_off = S[:, :, 0].mean((0, 1)), S[:, :, 1].mean((0, 1))
            ton, toff = peak_t(s_on, ts, 15, 150), peak_t(s_off, ts, 15, 150)
            spec_on = win(S[:, :, 0], ts, ton); spec_off = win(S[:, :, 1], ts, toff)                   # cells x LED
            res[(rec, when)] = dict(C=C, tc=tc, S=S, ts=ts, ti=ti, td=td, ton=ton, toff=toff, amp_step=amp_step, ai=ai, ad=ad,
                                    li=li, ld=ld, spec_on=spec_on, spec_off=spec_off, cells=cells,
                                    mins=((r_c.begin_fr - t0) / fs / 60, (r_s.begin_fr - t0) / fs / 60))
            for k, c in enumerate(cells):
                rows.append(dict(recording=rec, when=when, cell=c, inc_burst=ai[k], dec_burst=ad[k], inc_latency=li[k],
                                 dec_latency=ld[k], **{f"scf_on_{w}": spec_on[k, j] for j, w in enumerate(WL)},
                                 **{f"scf_off_{w}": spec_off[k, j] for j, w in enumerate(WL)}))
            r, p = stats.spearmanr(ai, ad)
            both = (ai >= 5) & (ad >= 5)
            print(f"{rec} {when}: pop peak inc {ti:.0f} / dec {td:.0f} ms; scf on {ton:.0f} / off {toff:.0f} ms | "
                  f"per cell inc vs dec rho {r:+.2f} (p {p:.3g}); inc>=5 Hz {int((ai >= 5).sum())}, dec>=5 Hz {int((ad >= 5).sum())}, "
                  f"both {int(both.sum())}/{len(cells)}; median latency (both) inc {np.median(li[both]):.0f} dec {np.median(ld[both]):.0f} ms")
            so, sf = spec_on.mean(0), spec_off.mean(0)
            print("   scf on-burst spectrum  ", np.round(so / so.max(), 2))
            print("   scf off-burst spectrum ", np.round(sf / sf.max(), 2))
    D = pd.DataFrame(rows)
    D.round(3).to_csv(OUT / "p1_change_detector_cells.csv", index=False)

    # test 3: per-cell spectra vs colour STA centre OFF (03/12)
    cc = colour_centre(res[("03/12", "start")]["cells"])
    idx4 = [WL.index(610), WL.index(500), WL.index(413), WL.index(365)]
    t3 = {}
    for when in PRES["03/12"]:
        r_ = res[("03/12", when)]
        ok = [k for k, c in enumerate(r_["cells"]) if c in cc]
        Sx = np.array([cc[r_["cells"][k]] for k in ok])
        for nm in ("spec_on", "spec_off"):
            Y = r_[nm][ok][:, idx4]
            own = np.array([np.corrcoef(Y[i], Sx[i])[0, 1] for i in range(len(ok)) if Y[i].std() > 0])
            other = np.array([np.corrcoef(Y[i], Sx[j])[0, 1] for i in range(len(ok)) for j in range(len(ok))
                              if i != j and Y[i].std() > 0])
            pm = stats.mannwhitneyu(own, other).pvalue
            t3[(when, nm)] = (own, other, pm)
            print(f"test 3 03/12 {when} {nm}: own-cell r median {np.nanmedian(own):+.2f} vs other cells {np.nanmedian(other):+.2f} "
                  f"(p {pm:.3g}, n {len(own)})")

    # ---- figure
    fig = plt.figure(figsize=(26, 24))
    gs = fig.add_gridspec(4, 5, hspace=0.45, wspace=0.3, left=0.05, right=0.98, top=0.93, bottom=0.04)
    order = [("03/12", "start"), ("03/12", "after noise"), ("22/07", "start"), ("22/07", "after noise")]
    for i, k in enumerate(order):
        r_ = res[k]
        tc = r_["tc"]
        # A population PSTH, all increments vs all decrements by size
        a = fig.add_subplot(gs[0, i])
        cm_i, cm_d = plt.get_cmap("Oranges"), plt.get_cmap("Blues")
        for s in range(20):
            j = JUMP[s]
            col = cm_i(0.3 + 0.7 * abs(j) / 200) if j > 0 else cm_d(0.3 + 0.7 * abs(j) / 200)
            a.plot(tc, r_["C"][:, s].mean(0), color=col, lw=0.9)
        a.axvline(r_["ti"], color=COL_INC, ls=":", lw=0.8); a.axvline(r_["td"], color=COL_DEC, ls=":", lw=0.8)
        a.axhline(0, color="k", lw=0.4); a.set_xlim(-100, 400)
        a.set_title(f"{'A' if i == 0 else ''}  {k[0]} csteps {k[1]} ({r_['mins'][0]:.0f} min), n {len(r_['cells'])} OFF-centre\n"
                    f"orange = increments, blue = decrements (darker = bigger jump); peaks {r_['ti']:.0f} / {r_['td']:.0f} ms",
                    loc="left", fontsize=9)
        a.set_xlabel("ms after step"); a.set_ylabel("Hz" if i == 0 else "")
        # B per-cell increment vs decrement burst
        a = fig.add_subplot(gs[1, i])
        r, p = stats.spearmanr(r_["ai"], r_["ad"])
        a.scatter(r_["ad"], r_["ai"], s=18, color="#555555", edgecolor="k", lw=0.3)
        m = max(r_["ai"].max(), r_["ad"].max()) + 5
        a.plot([0, m], [0, m], color="#999999", ls="--", lw=0.6)
        a.axhline(0, color="k", lw=0.4); a.axvline(0, color="k", lw=0.4)
        a.set_xlabel("fast burst after DECREMENTS >= 150 % (Hz)"); a.set_ylabel("fast burst after INCREMENTS >= 150 % (Hz)")
        a.set_title(f"{'B' if i == 0 else ''}  per cell: rho {r:+.2f} (p {p:.2g})", loc="left", fontsize=9)
    # A5 amplitude vs jump size (population)
    a = fig.add_subplot(gs[0, 4])
    for k, ls in zip(order, ["-", "--", "-", "--"]):
        r_ = res[k]
        amp = r_["amp_step"].mean(0)
        for sign, col in ((1, COL_INC), (-1, COL_DEC)):
            idx = [s for s in range(1, 20) if np.sign(JUMP[s]) == sign]
            a.plot([abs(JUMP[s]) for s in idx], amp[idx], ls, color=col, marker="o", ms=3, lw=1.2,
                   alpha=1 if k[0] == "03/12" else 0.5, label=f"{k[0]} {k[1]} {'inc' if sign > 0 else 'dec'}")
    a.set_xlabel("|jump| (% contrast)"); a.set_ylabel("fast burst (Hz, population)"); a.axhline(0, color="k", lw=0.4)
    a.legend(fontsize=6.5, frameon=False)
    a.set_title("C  fast burst vs step size\n(solid 03/12-start-like = start, dashed = after noise; faint = 22/07)", loc="left", fontsize=9)
    # B5 latency per cell
    a = fig.add_subplot(gs[1, 4])
    for i, k in enumerate(order):
        r_ = res[k]
        both = (r_["ai"] >= 5) & (r_["ad"] >= 5)
        a.scatter(np.full(both.sum(), i) - 0.12, r_["li"][both], s=10, color=COL_INC, alpha=0.6)
        a.scatter(np.full(both.sum(), i) + 0.12, r_["ld"][both], s=10, color=COL_DEC, alpha=0.6)
        a.plot([i - 0.25, i], [np.median(r_["li"][both])] * 2, color=COL_INC, lw=2.5)
        a.plot([i, i + 0.25], [np.median(r_["ld"][both])] * 2, color=COL_DEC, lw=2.5)
        a.text(i, 125, f"n {int(both.sum())}", ha="center", fontsize=8)
    a.set_xticks(range(4), [f"{k[0]}\n{k[1]}" for k in order], fontsize=8); a.set_ylim(10, 130)
    a.set_ylabel("per-cell fast peak latency (ms)")
    a.set_title("D  latency, cells with both bursts >= 5 Hz\n(orange inc, blue dec; bar = median)", loc="left", fontsize=9)
    # row 3: scf on vs off
    for i, k in enumerate(order):
        r_ = res[k]
        a = fig.add_subplot(gs[2, i])
        x = np.arange(8)
        so, sf = r_["spec_on"].mean(0), r_["spec_off"].mean(0)
        a.bar(x - 0.2, so, 0.4, color=LED_C, label="light ON burst")
        a.bar(x + 0.2, sf, 0.4, color=LED_C, alpha=0.4, hatch="//", edgecolor="k", lw=0.3, label="light OFF burst")
        a.set_xticks(x, WL, fontsize=7); a.axhline(0, color="k", lw=0.4)
        a.set_title(f"{'E' if i == 0 else ''}  {k[0]} scf {k[1]} ({r_['mins'][1]:.0f} min): fast burst per LED\n"
                    f"solid = after light ON ({r_['ton']:.0f} ms), hatched = after light OFF ({r_['toff']:.0f} ms)", loc="left", fontsize=9)
        a.set_ylabel("Hz" if i == 0 else "")
        if i == 0:
            a.legend(fontsize=7, frameon=False)
    a = fig.add_subplot(gs[2, 4])
    for k, ls in zip(order, ["-", "--", "-", "--"]):
        r_ = res[k]
        so, sf = r_["spec_on"].mean(0), r_["spec_off"].mean(0)
        al = 1 if k[0] == "03/12" else 0.45
        a.plot(np.arange(8), so / so.max(), ls, color=COL_INC, alpha=al, lw=1.5, label=f"{k[0]} {k[1]} ON")
        a.plot(np.arange(8), sf / sf.max(), ls, color=COL_DEC, alpha=al, lw=1.5, label=f"{k[0]} {k[1]} OFF")
    a.set_xticks(range(8), WL, fontsize=7); a.axhline(0, color="k", lw=0.4); a.set_ylim(-0.4, 1.1)
    a.legend(fontsize=6, frameon=False)
    a.set_title("F  normalised: ON-burst (orange) vs OFF-burst (blue) spectra", loc="left", fontsize=9)
    # row 4: test 3
    for i, when in enumerate(PRES["03/12"]):
        a = fig.add_subplot(gs[3, i])
        for j, (nm, col) in enumerate((("spec_on", COL_INC), ("spec_off", COL_DEC))):
            own, other, pm = t3[(when, nm)]
            a.hist(other[np.isfinite(other)], bins=np.linspace(-1, 1, 21), density=True, histtype="step", color=col, lw=1, ls=":")
            a.hist(own[np.isfinite(own)], bins=np.linspace(-1, 1, 21), density=True, histtype="step", color=col, lw=2,
                   label=f"{'ON' if nm == 'spec_on' else 'OFF'} burst: own {np.nanmedian(own):+.2f} vs other {np.nanmedian(other):+.2f} (p {pm:.2g})")
        a.legend(fontsize=7, frameon=False, loc="upper left")
        a.set_xlabel("per-cell r: scf burst spectrum vs colour-STA centre OFF spectrum (4 LEDs)")
        a.set_title(f"{'G' if i == 0 else ''}  03/12 scf {when} ({res[('03/12', when)]['mins'][1]:.0f} min)\n"
                    "solid = cell's own STA, dotted = other cells' STAs", loc="left", fontsize=9)
    a = fig.add_subplot(gs[3, 3:])
    a.axis("off")
    a.text(0, 1, open(__file__).read().split('"""')[1].strip()[:1600], va="top", fontsize=7.5, family="monospace")
    fig.suptitle("Is P1 a sign-independent change response? csteps increments vs decrements, scf light-on vs light-off, and each cell's "
                 "P1 spectrum vs its own colour-STA centre (OFF-centre RFs).", fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / "p1_change_detector.png", dpi=75)
    print("saved")


if __name__ == "__main__":
    main()
