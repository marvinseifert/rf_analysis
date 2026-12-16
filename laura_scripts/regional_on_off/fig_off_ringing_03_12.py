"""
What is the ~20 Hz 'ringing' after csteps DECREMENTS (population peaks ~38, 85, 135, 185 ms)? (16 Dec 2026, Laura.)
03/12 OFF-centre RF cells (fig_surround_split_all_presentations.rf_cells), csteps start (4 min) and after noise (95 min),
decrements of >= 150 % (steps 1, 3, 5, 7), every repeat.
  A  rasters of the 6 cells with the largest decrement response (each row = one repeat x step)
  B  per-cell inter-spike intervals within 20-250 ms after the decrement (all cells pooled)
  C  per cell: ringing period (peak-to-peak spacing of its own PSTH autocorrelation, 30-80 ms lags) vs its firing rate
     in the response -> same period in every cell = shared (network) rhythm; period shorter in faster cells = each
     cell's own firing rhythm
  D  trial-by-trial synchrony: cross-correlation of pairs of cells' spike trains on the SAME trial minus the shuffled-trial
     prediction (shift predictor), 20-250 ms window; a ~20 Hz peak beyond the shift predictor = network oscillation.
Output: Box .../second_on_peak_survey/off_ringing_03_12.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_surround_split_all_presentations import OUT, RECS, rf_cells  # noqa: E402

DEC = [1, 3, 5, 7]
W = (0.02, 0.25)


def trials(root, fs, row, cells):
    starts = (row.begin_fr + np.asarray(row.trigger_fr_relative))[::10][:int(row.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts[0])), ("times", "<", int(starts[-1] + 41 * fs)),
                                                         ("cell_index", "in", cells)]).to_pandas()
    by = {c: g.times.values for c, g in sp.groupby("cell_index")}
    T = {}
    for c in cells:
        x = by.get(c, np.empty(0))
        T[c] = [((x - s) / fs - 2 * i)[((x - s) / fs - 2 * i > -0.1) & ((x - s) / fs - 2 * i < 0.4)] for s in starts for i in DEC]
    return T


def main():
    key, root, fs = RECS["03/12"]
    cells = sorted(rf_cells("03/12"))
    st = Overview.Recording.load(root / "overview").stimulus_df
    fig, ax = plt.subplots(2, 5, figsize=(26, 10), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1, 1, 1]))
    for r, (when, stim) in enumerate((("start (4 min)", 1), ("after noise (95 min)", 8))):
        T = trials(root, fs, st[st.stimulus_index == stim].iloc[0], cells)
        resp = {c: np.mean([((tr > W[0]) & (tr < W[1])).sum() for tr in T[c]]) / (W[1] - W[0]) for c in cells}
        top = sorted(cells, key=lambda c: -resp[c])[:6]
        for k, sub in enumerate((top[:3], top[3:])):
            a = ax[r, k]
            y = 0
            for c in sub:
                for tr in T[c]:
                    a.plot(tr * 1000, np.full(len(tr), y), "|", color="k", ms=3)
                    y += 1
                a.axhline(y - 0.5, color="#c44e1a", lw=0.6)
                a.text(305, y - len(T[c]) / 2, f"cell {c}", fontsize=7, va="center")
            for p in (38, 85, 135, 185):
                a.axvline(p, color="#1f4e9c", lw=0.5, ls=":")
            a.set_xlim(-50, 300); a.set_xlabel("ms after decrement"); a.set_yticks([])
            a.set_title(f"{'A' if k == 0 else ''}  {when}: rasters, strongest cells (dotted = population peaks)", loc="left", fontsize=9)
        # B ISIs
        a = ax[r, 2]
        isi = np.concatenate([np.diff(tr[(tr > W[0]) & (tr < W[1])]) * 1000 for c in cells for tr in T[c] if ((tr > W[0]) & (tr < W[1])).sum() > 1])
        a.hist(isi, bins=np.arange(0, 150, 2.5), color="#555555")
        a.set_xlabel("inter-spike interval (ms)"); a.set_title(f"B  ISIs 20-250 ms after decrements (median {np.median(isi):.0f} ms)", loc="left", fontsize=9)
        # C per-cell period vs rate
        per, rate = [], []
        for c in cells:
            if resp[c] < 10:
                continue
            ac = np.zeros(161)
            for tr in T[c]:
                s = tr[(tr > W[0]) & (tr < W[1])] * 1000
                d = (s[:, None] - s[None, :]).ravel()
                d = d[(d > 0) & (d <= 160)]
                ac += np.histogram(d, np.arange(0, 162))[0]
            ac = np.convolve(ac, np.ones(5) / 5, "same")
            lag = 30 + np.argmax(ac[30:81])
            if ac[lag] > 1.2 * ac[20:100].mean():
                per.append(lag); rate.append(resp[c])
        a = ax[r, 3]
        a.scatter(rate, per, s=18, color="#1f4e9c")
        if len(per) > 4:
            rr, pp = stats.spearmanr(rate, per)
            a.set_title(f"C  per-cell ringing period vs response rate\nrho {rr:+.2f} (p {pp:.2g}), n {len(per)}; median {np.median(per):.0f} ms",
                        loc="left", fontsize=9)
        a.set_xlabel("response rate 20-250 ms (Hz)"); a.set_ylabel("autocorrelation peak lag (ms)")
        # D same-trial vs shift-predictor cross-correlation
        good = [c for c in cells if resp[c] >= 10]
        lags = np.arange(-100, 101, 2)
        same = np.zeros(len(lags) - 1); shift = np.zeros(len(lags) - 1)
        nt = len(T[good[0]]) if good else 0
        for i, c1 in enumerate(good):
            for c2 in good[i + 1:]:
                for k_ in range(nt):
                    a1 = T[c1][k_][(T[c1][k_] > W[0]) & (T[c1][k_] < W[1])] * 1000
                    a2 = T[c2][k_][(T[c2][k_] > W[0]) & (T[c2][k_] < W[1])] * 1000
                    b2 = T[c2][(k_ + 1) % nt]
                    b2 = b2[(b2 > W[0]) & (b2 < W[1])] * 1000
                    same += np.histogram((a1[:, None] - a2[None, :]).ravel(), lags)[0]
                    shift += np.histogram((a1[:, None] - b2[None, :]).ravel(), lags)[0]
        a = ax[r, 4]
        lc = (lags[:-1] + lags[1:]) / 2
        a.plot(lc, same, color="k", lw=1.2, label="same trial")
        a.plot(lc, shift, color="#c44e1a", lw=1.2, label="shuffled trial (stimulus-locked part)")
        a.plot(lc, same - shift, color="#1f4e9c", lw=1.5, label="difference (beyond stimulus locking)")
        a.axhline(0, color="k", lw=0.4); a.set_xlabel("lag between cell pairs (ms)"); a.legend(fontsize=7, frameon=False)
        a.set_title(f"D  pair cross-correlation, {len(good)} cells; a ~48 ms periodic difference = network rhythm", loc="left", fontsize=9)
        print(when, "ISI median", np.median(isi), "period median", np.median(per) if per else None, "n", len(per),
              "rho", stats.spearmanr(rate, per) if len(per) > 4 else None, "diff peak/central", (same - shift)[np.abs(lc) < 6].mean(), flush=True)
    fig.suptitle("03/12: what is the ~20 Hz ringing after decrements? Rasters, ISIs, per-cell period vs rate, pair synchrony beyond the stimulus.",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "off_ringing_03_12.png", dpi=80)
    print("saved")


if __name__ == "__main__":
    main()
