"""
P2b spectrum (16 Dec 2026, Laura): is the broad late ON after noise (P2b) the same 460-535 nm channel as the sharp
second peak at the start (P2a), only delayed? Or broad incl. red like P1?

scf (light on from dark, 8 LEDs) at the START and AFTER NOISE: 03/12 (0 vs 92 min), 22/07 P01 (0 vs 363 min),
15/01 (0 vs 409 min, after 12 px noise). OFF-centre white RFs (QI > 20, SNR >= 20; fig_surround_split_all_presentations),
split into the strongest and weakest STA-surround thirds; same cells in both presentations.
Per LED, mean PSTH of the third (10 ms bins, 10 ms smoothing, minus 500 ms before light on):
  P1 = rate at the P1 peak +-15 ms;
  late peak = rate at the late peak +-40 ms minus the dip before it (+-20 ms); peak / dip times found in the mean over
  460 / 500 / 535 nm of that third in that presentation (start -> P2a, after noise -> P2b).
95 % intervals: bootstrap over cells (500). Ratio late / P1 removes LED intensity.
Templates: polarspike Govardovskii A1 catch for equal-power 10 nm LEDs (5 nW measured on 03/12 only).
Output: Box .../second_on_peak_survey/p2b_spectrum.png + .csv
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
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_second_peak_spectrum import LED_C, PR, WL, catch  # noqa: E402
from fig_surround_split_all_presentations import OUT, RECS, rf_cells  # noqa: E402

PICK = {"03/12": (0, 7), "22/07": (0, 16), "15/01": (0, 13)}
REF = [3, 4, 5]
BIN, BASE = 0.01, 0.5
rng = np.random.default_rng(0)


def led_psths(root, fs, row, cells):
    starts = (row.begin_fr + np.asarray(row.trigger_fr_relative))[::8][:int(row.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * fs),
                                                         ("times", "<", int(starts[-1] + 33 * fs)),
                                                         ("cell_index", "in", list(cells))]).to_pandas()
    by = {c: g.times.values for c, g in sp.groupby("cell_index")}
    edges = np.arange(-BASE, 0.8 + BIN / 2, BIN)
    t = (edges[:-1] + BIN / 2) * 1000
    out = {}
    for c in cells:
        x = by.get(c, np.empty(0))
        L = []
        for j in range(8):
            H = np.array([np.histogram((x - s) / fs - 4 * j, edges)[0] for s in starts], float).mean(0) / BIN
            m = gaussian_filter1d(H, 1)
            L.append(m - m[t < 0].mean())
        out[c] = np.array(L)
    return out, t


def times(m, t):
    f = (t >= 20) & (t <= 120)
    i_f = np.flatnonzero(f)[np.argmax(m[f])]
    s = (t >= 170) & (t <= 450)
    i_s = np.flatnonzero(s)[np.argmax(m[s])]
    i_d = i_f + np.argmin(m[i_f:i_s + 1])
    return t[i_f], t[i_d], t[i_s]


def measure(M, t, tf, td, ts):
    w = lambda c, h: np.abs(t - c) <= h  # noqa: E731
    return M[..., w(tf, 15)].mean(-1), M[..., w(ts, 40)].mean(-1) - M[..., w(td, 20)].mean(-1)


def main():
    R = catch()
    rows, res = [], {}
    for rec, stims in PICK.items():
        key, root, fs = RECS[rec]
        sur = rf_cells(rec)
        cells = sorted(sur)
        s = np.array([sur[c] for c in cells])
        q1, q2 = np.percentile(s, [100 / 3, 200 / 3])
        groups = {"strong": [c for c in cells if sur[c] >= q2], "weak": [c for c in cells if sur[c] <= q1]}
        st = Overview.Recording.load(root / "overview").stimulus_df
        t0 = st.begin_fr.min()
        for when, stim in zip(("start", "after noise"), stims):
            row = st[st.stimulus_index == stim].iloc[0]
            mins = (row.begin_fr - t0) / fs / 60
            P, t = led_psths(root, fs, row, cells)
            for g, gc in groups.items():
                X = np.array([P[c] for c in gc])                   # cells x LED x time
                m = X.mean(0)
                tf, td, ts = times(m[REF].mean(0), t)
                f, l = measure(m, t, tf, td, ts)
                boot = [measure(X[rng.integers(0, len(X), len(X))].mean(0), t, tf, td, ts) for _ in range(500)]
                bf = np.array([b[0] for b in boot]); bl = np.array([b[1] for b in boot])
                br = bl / np.where(bf > 1, bf, np.nan)
                res[(rec, when, g)] = dict(m=m, t=t, f=f, l=l, llo=np.percentile(bl, 2.5, 0), lhi=np.percentile(bl, 97.5, 0),
                                           r=l / np.where(f > 1, f, np.nan), rlo=np.nanpercentile(br, 2.5, 0),
                                           rhi=np.nanpercentile(br, 97.5, 0), tf=tf, td=td, ts=ts, n=len(gc), mins=mins)
                for j, led in enumerate(WL):
                    rows.append(dict(recording=rec, when=when, minutes=round(mins, 1), third=g, n=len(gc), led=led,
                                     P1_Hz=f[j], late_Hz=l[j], late_lo=res[(rec, when, g)]["llo"][j],
                                     late_hi=res[(rec, when, g)]["lhi"][j], t_late=ts, t_dip=td))
                cs = {k: round(np.corrcoef(R[i], l)[0, 1], 2) for i, k in enumerate(PR)}
                print(f"{rec} {when} {g} (n {len(gc)}): late peak {ts:.0f} ms; late Hz {np.round(l, 1)}; r(catch) {cs}")
    pd.DataFrame(rows).round(3).to_csv(OUT / "p2b_spectrum.csv", index=False)

    x = np.arange(8)
    fig, ax = plt.subplots(len(PICK), 5, figsize=(26, 4.6 * len(PICK)), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1, 1, 1]))
    for i, rec in enumerate(PICK):
        for k, when in enumerate(("start", "after noise")):
            a = ax[i, k]
            c = res[(rec, when, "strong")]
            for j in range(8):
                a.plot(c["t"], c["m"][j], color=LED_C[j], lw=1.1, label=str(WL[j]))
            a.axvspan(c["ts"] - 40, c["ts"] + 40, color="#eeeeee", zorder=0)
            a.axhline(0, color="k", lw=0.4); a.set_xlim(-100, 700)
            a.set_title(f"{rec} {when} ({c['mins']:.0f} min): strongest-surround third (n {c['n']}), per LED\n"
                        f"grey band = late peak ({'P2a' if when == 'start' else 'P2b'}) {c['ts']:.0f} ms", loc="left", fontsize=9)
            a.set_xlabel("time after light on (ms)"); a.set_ylabel("Hz")
            if i == 0 and k == 0:
                a.legend(fontsize=7, ncol=4, frameon=False, title="LED nm", title_fontsize=7)
        # amplitude bars
        a = ax[i, 2]
        for k, (when, g, col, off) in enumerate((("start", "strong", "#1f4e9c", -0.3), ("after noise", "strong", "#c44e1a", -0.1),
                                                   ("start", "weak", "#9ab3d9", 0.1), ("after noise", "weak", "#e8b59a", 0.3))):
            c = res[(rec, when, g)]
            a.bar(x + off, c["l"], 0.2, color=col, label=f"{when}, {g}")
            a.errorbar(x + off, c["l"], [c["l"] - c["llo"], c["lhi"] - c["l"]], fmt="none", ecolor="k", lw=0.6)
        a.axhline(0, color="k", lw=0.4); a.set_xticks(x, WL, fontsize=8)
        a.set_title("late peak above the dip (Hz), 95 % bootstrap", loc="left", fontsize=9)
        if i == 0:
            a.legend(fontsize=7, frameon=False)
        # normalised spectra vs templates
        a = ax[i, 3]
        for kk, col in (("ROD 501", "k"), ("green MWS 480", "#2ca02c"), ("red LWS 570", "#d62728")):
            a.plot(x, R[list(PR).index(kk)], color=col, lw=1, ls="--", alpha=0.7, label=f"{kk} catch" if i == 0 else None)
        for when, col, nm in (("start", "#1f4e9c", "P2a start"), ("after noise", "#c44e1a", "P2b after noise")):
            c = res[(rec, when, "strong")]
            a.plot(x, c["l"] / np.max(c["l"]), "o-", color=col, lw=2.2, label=nm if i == 0 else None)
            a.plot(x, c["f"] / np.max(c["f"]), ":", color=col, lw=1.2, label=f"P1 {when}" if i == 0 else None)
        a.set_ylim(-0.6, 1.15); a.axhline(0, color="k", lw=0.4); a.set_xticks(x, WL, fontsize=8)
        a.set_title("strongest third, normalised (solid = late peak, dotted = P1)", loc="left", fontsize=9)
        if i == 0:
            a.legend(fontsize=6.5, frameon=False, loc="lower left")
        # ratio
        a = ax[i, 4]
        for when, col in (("start", "#1f4e9c"), ("after noise", "#c44e1a")):
            c = res[(rec, when, "strong")]
            a.plot(x, c["r"], "o-", color=col, lw=2, label=when)
            a.fill_between(x, c["rlo"], c["rhi"], color=col, alpha=0.12)
        a.axhline(0, color="k", lw=0.4); a.set_ylim(-0.4, 1.2); a.set_xticks(x, WL, fontsize=8)
        a.set_title("late peak / P1 (LED intensity cancels), strongest third", loc="left", fontsize=9)
        if i == 0:
            a.legend(fontsize=7, frameon=False)
    fig.suptitle("Is P2b (broad late ON after noise) the same 460-535 nm channel as P2a (sharp second peak at the start)? "
                 "scf per LED, OFF-centre RFs split by STA surround; same cells at the start and after noise.",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "p2b_spectrum.png", dpi=85)
    print("saved")


if __name__ == "__main__":
    main()
