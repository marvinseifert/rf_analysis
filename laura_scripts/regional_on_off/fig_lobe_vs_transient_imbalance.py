"""
Laura's idea (16 Dec 2026): the fast transient P1 (~35-45 ms) follows increments AND decrements, so it cancels in the
linear STA; the STA's fast centre ON lobe (positive centre STA at a shorter lag than the OFF peak, e.g. -60..-20 ms)
could be what is LEFT when a cell's increment transient is bigger than its decrement transient.
Test per cell: does the imbalance (increment burst - decrement burst at the P1 latency) predict the STA fast ON lobe?

Cells: OFF-centre white RFs (QI > 20, SNR >= 20, not at the stimulus edge; fig_surround_split_all_presentations.rf_cells).
STA lobe: max of the 0-48 um ring at lags between the OFF peak + 5 ms and -10 ms, / |OFF peak| (and its lag)
  (fig_three_on_peaks_summary.sta_cells).
csteps: big jumps (>= 150 %): increments steps 2,4,6,8, decrements 1,3,5,7; population P1 latency (15-80 ms, from the
  increments); per cell inc = rate at that latency +-8 ms, dec = decrements at the SAME latency +-8 ms (rate change vs
  the 100 ms before); imbalance index = (inc - dec) / (|inc| + |dec|), cells with |inc| + |dec| >= 5 Hz.
Presentations: first csteps of every recording with RF caches, plus the csteps nearest the STA noise for 03/12 (95 min,
right after the white noise 20-90 min) and 22/07 (361 min, after the 32 px noise).
Predictions if Laura is right: lobe rises with the imbalance index (and with inc, falls with dec); lobe lag ~ -P1 latency.
Output: Box .../second_on_peak_survey/lobe_vs_transient_imbalance.png + .csv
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
import fig_p1_change_detector as P  # noqa: E402
from fig_three_on_peaks_summary import sta_cells  # noqa: E402
from fig_surround_split_all_presentations import OUT, RECS, rf_cells  # noqa: E402

INC, DEC = [2, 4, 6, 8], [1, 3, 5, 7]
PRES = [("03/12", "start", None), ("03/12", "95 min (after STA noise)", 8), ("22/07", "start", None),
        ("22/07", "361 min (after STA noise)", 15), ("15/01", "start", None), ("14/08", "start", None),
        ("13/08 P00", "start", None), ("13/08 P02", "start", None), ("22/10 red KO", "start", None)]


def main():
    rows = []
    for rec, when, stim in PRES:
        key, root, fs = RECS[rec]
        sta = sta_cells(rec)
        cells = sorted(c for c in rf_cells(rec) if c in sta)
        st = Overview.Recording.load(root / "overview").stimulus_df
        row = (st[st.stimulus_index == stim].iloc[0] if stim is not None
               else st[st.stimulus_name == "csteps"].sort_values("begin_fr").iloc[0])
        C, t = P.csteps(root, fs, row, cells)
        mi, md = C[:, INC].mean(1), C[:, DEC].mean(1)
        tp = P.peak_t(mi.mean(0), t, 15, 80)
        inc, dec = P.win(mi, t, tp, 8), P.win(md, t, tp, 8)
        for k, c in enumerate(cells):
            tot = abs(inc[k]) + abs(dec[k])
            rows.append(dict(recording=rec, when=when, cell=c, p1_latency=tp, inc=inc[k], dec=dec[k],
                             imbalance=(inc[k] - dec[k]) / tot if tot >= 5 else np.nan, diff=inc[k] - dec[k],
                             lobe=sta[c]["lobe"], lobe_lag=sta[c]["t_lobe"], off_lag=sta[c]["t_off"]))
        print(rec, when, "done", flush=True)
    D = pd.DataFrame(rows)
    D.round(4).to_csv(OUT / "lobe_vs_transient_imbalance.csv", index=False)
    res = []
    for (rec, when), g in D.groupby(["recording", "when"], sort=False):
        g = g.dropna(subset=["imbalance"])
        r = {nm: stats.spearmanr(g.lobe, g[nm]) for nm in ("imbalance", "diff", "inc", "dec")}
        res.append(dict(recording=rec, when=when, n=len(g), **{f"rho_{k}": v[0] for k, v in r.items()},
                        **{f"p_{k}": v[1] for k, v in r.items()}, p1_latency=g.p1_latency.iloc[0],
                        lobe_lag_median=g[g.lobe > 0.2].lobe_lag.median(), frac_lobe=(g.lobe > 0.2).mean()))
        print(f"{rec:13s} {when:26s} n {len(g):3d}  lobe~imbalance {r['imbalance'][0]:+.2f} (p {r['imbalance'][1]:.2g})  "
              f"lobe~inc-dec {r['diff'][0]:+.2f}  lobe~inc {r['inc'][0]:+.2f}  lobe~dec {r['dec'][0]:+.2f} (p {r['dec'][1]:.2g})  "
              f"| P1 {g.p1_latency.iloc[0]:.0f} ms, lobe lag (lobe>0.2) {g[g.lobe > 0.2].lobe_lag.median():.0f} ms, {100 * (g.lobe > 0.2).mean():.0f} % with lobe")
    R = pd.DataFrame(res)

    keys = list(D.groupby(["recording", "when"], sort=False).groups)
    fig, ax = plt.subplots(2, 6, figsize=(30, 10))
    for i, k in enumerate(keys[:5] + [keys[5]]):
        pass
    for i, k in enumerate(keys):
        a = ax.ravel()[i]
        g = D[(D.recording == k[0]) & (D.when == k[1])].dropna(subset=["imbalance"])
        a.scatter(g.imbalance, g.lobe, s=20, c=g.inc, cmap="Oranges", edgecolor="k", lw=0.3)
        rr = R[(R.recording == k[0]) & (R.when == k[1])].iloc[0]
        a.axhline(0.2, color="#bbbbbb", lw=0.6, ls="--"); a.axvline(0, color="#bbbbbb", lw=0.6)
        a.set_xlabel("imbalance (inc - dec) / (|inc| + |dec|) at P1 latency"); a.set_ylabel("STA fast centre ON lobe (/ |OFF peak|)")
        a.set_title(f"{k[0]} {k[1]} (n {int(rr.n)})\nrho {rr.rho_imbalance:+.2f} (p {rr.p_imbalance:.2g}); lobe~dec {rr.rho_dec:+.2f}; "
                    f"{100 * rr.frac_lobe:.0f} % lobe > 0.2", loc="left", fontsize=9)
    # summary panels
    a = ax.ravel()[len(keys)]
    x = np.arange(len(R))
    for j, (nm, col) in enumerate((("imbalance", "#555555"), ("inc", "#c44e1a"), ("dec", "#1f4e9c"))):
        a.bar(x + (j - 1) * 0.27, R[f"rho_{nm}"], 0.26, color=col, label=f"lobe ~ {nm}")
        for xi, (v, p) in enumerate(zip(R[f"rho_{nm}"], R[f"p_{nm}"])):
            if p < 0.05:
                a.text(xi + (j - 1) * 0.27, v + (0.03 if v >= 0 else -0.08), "*", ha="center")
    a.axhline(0, color="k", lw=0.5); a.set_ylim(-0.7, 0.7)
    a.set_xticks(x, [f"{r_}\n{w.split(' (')[0]}" for r_, w in zip(R.recording, R.when)], fontsize=7, rotation=30)
    a.legend(fontsize=7, frameon=False); a.set_ylabel("Spearman rho")
    a.set_title("all presentations: lobe vs imbalance / inc / dec (* p < 0.05)", loc="left", fontsize=9)
    a = ax.ravel()[len(keys) + 1]
    a.scatter(R.p1_latency, -R.lobe_lag_median, s=40, color="#1f4e9c")
    for _, r_ in R.iterrows():
        a.text(r_.p1_latency + 0.5, -r_.lobe_lag_median, f"{r_.recording} {r_.when.split(' (')[0]}", fontsize=6.5)
    a.plot([20, 80], [20, 80], color="#999999", ls="--", lw=0.6)
    a.set_xlabel("P1 latency after increments (ms)"); a.set_ylabel("STA lobe: ms before spike (cells with lobe > 0.2)")
    a.set_title("timing: does the lobe sit at the P1 latency?", loc="left", fontsize=9)
    for a in ax.ravel()[len(keys) + 2:]:
        a.axis("off")
    fig.suptitle("Is the STA's fast centre ON lobe the left-over of an unbalanced fast transient (increment burst bigger than the "
                 "decrement burst)? Per OFF-centre cell; colour = increment burst (Hz).", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "lobe_vs_transient_imbalance.png", dpi=75)
    print("saved")


if __name__ == "__main__":
    main()
