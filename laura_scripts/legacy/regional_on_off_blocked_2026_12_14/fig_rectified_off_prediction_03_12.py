"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): can a RECTIFIED OFF centre + LINEAR ON surround explain the white csteps
responses (incl. the late ~200 ms peak after light increases), where one linear filter predicts a dip?

STA: white noise (20-90 min) from the ring cache of fig_ring_structure_03_12.py (16 um blocks, z units, centred on the
  white pipeline centre). OFF-centre RFs only; cells with > 5 % of the 240 um disk off the stimulus are left out.
  Centre filter k_c = STA summed over blocks within R_SPLIT of the centre; surround filter k_s = summed over all blocks
  beyond R_SPLIT (whole stored window, ~500 um). k(tau) for delays 0..500 ms. Each block's baseline (-800..-530 ms)
  is subtracted before summing (fixes a drift; 14 Dec).
Full-field step of sign s (+1 increment, -1 decrement): drive g(t) = s * cumulative sum of k over delays 0..t.
  Model 1 (one linear filter):            g_c + g_s
  Model 2 (rectified OFF + linear surround): max(g_c, 0) + g_s
  (no fitted parameters: both use the measured STA; the final spike threshold is not modelled, so values below 0 mean
  'suppression'.)
Measured: csteps increments to +90..+60 % and decrements to -90..-60 % (fig_csteps_linear_test_03_12.csteps_psths),
  blocks 0 min (stim 1) and 95 min (stim 8). Late window 150-350 ms.
Output: Box .../colour_vs_white_03_12/rectified_off_prediction_03_12.png + .csv
Usage: python fig_rectified_off_prediction_03_12.py [--split 128]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402
from fig_csteps_linear_test_03_12 import csteps_psths  # noqa: E402

OUT = F.OUT.parent
I0 = int(np.flatnonzero(F.LAGS == 0)[0])          # lag 0
ND = 51                                           # delays 0..500 ms
TD = np.arange(ND) * 10.0
LATE = (150, 350)
BLOCKS = {1: "0 min", 8: "95 min"}


BASE = F.LAGS <= -530


def filters(z, rr, split):
    """Space-summed centre / surround filters for delays 0..500 ms. Each block's own baseline (-800..-530 ms) is
    subtracted first: the cached z blocks carry a small constant offset (~+0.03..0.14 z) that, summed over thousands
    of surround blocks and then over delays, otherwise turns into a steady drift."""
    z = z - np.nanmean(z[BASE], axis=0, keepdims=True)
    k_c = np.nansum(z[:, rr < split], axis=1)
    k_s = np.nansum(z[:, rr >= split], axis=1)
    return k_c[I0::-1][:ND], k_s[I0::-1][:ND]


def predict(k_c, k_s, s):
    g_c, g_s = s * np.cumsum(k_c), s * np.cumsum(k_s)
    return g_c + g_s, np.maximum(g_c, 0) + g_s


def late(y, t):
    w = (t >= LATE[0]) & (t <= LATE[1])
    return y[w].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=float, default=128.0)
    a_ = ap.parse_args()
    T = pd.read_csv(OUT / "rf_types_03_12.csv")
    st = np.load(F.CACHE_FILE)
    rr = F.radius_map()
    cells = []
    for c in T[(T.ch == "white") & (T.centre == "OFF")].cell.astype(int):
        z = st[f"{c}_white"]
        if np.isnan(z[50][rr < 240]).mean() <= 0.05:
            cells.append(c)
    K = {c: filters(st[f"{c}_white"], rr, a_.split) for c in cells}
    # scale: every cell's predictions divided by its largest |model-1 decrement drive| (makes cells comparable)
    pred = {}
    for c, (k_c, k_s) in K.items():
        m1i, m2i = predict(k_c, k_s, +1)
        m1d, m2d = predict(k_c, k_s, -1)
        sc = np.abs(m1d).max() + 1e-9
        pred[c] = dict(m1i=m1i / sc, m2i=m2i / sc, m1d=m1d / sc, m2d=m2d / sc)

    fig, ax = plt.subplots(3, 4, figsize=(20, 14), gridspec_kw=dict(hspace=0.55, wspace=0.32))
    fig.suptitle(f"03/12/2026 white: one linear filter vs RECTIFIED OFF centre (< {a_.split:.0f} um) + LINEAR surround "
                 f"(> {a_.split:.0f} um), predicted from each cell's STA, vs the measured csteps (n = {len(cells)})",
                 fontsize=13, x=0.03, ha="left")
    rows = []
    for k, (stim, lab) in enumerate(BLOCKS.items()):
        P, tt = csteps_psths(stim)
        tm = tt * 1000
        have = [c for c in cells if c in P]
        for j, (ev, what) in enumerate((("i", "increments"), ("d", "decrements"))):
            a = ax[0, 2 * k + j]
            meas = np.array([P[c][0 if ev == "i" else 1][0] for c in have])
            mm = meas.mean(0)
            a.plot(tm, mm / np.abs(mm).max(), color="k", lw=2, label="measured (scaled to its peak)")
            for key, col, nm in ((f"m1{ev}", "#1f5fa8", "one linear filter"),
                                 (f"m2{ev}", "#d98a00", "rectified OFF + linear surround")):
                pm = np.mean([pred[c][key] for c in have], axis=0)
                a.plot(TD, pm / np.abs(pm).max(), color=col, lw=1.8, ls="--", label=f"{nm} (scaled)")
            a.axvspan(*LATE, color="0.9", zorder=-1)
            a.axhline(0, color="0.6", lw=0.6); a.axvline(0, color="k", lw=0.6)
            a.set_xlim(-100, 500); a.set_ylim(-1.15, 1.15)
            a.set_xlabel("time from step (ms)")
            a.set_title(f"{'abcd'[2 * k + j]}  {lab}, {what}: population mean", fontsize=10.5, loc="left")
            if 2 * k + j == 0:
                a.legend(fontsize=7.5, frameon=False, loc="lower right")
                a.set_ylabel("response / drive (each scaled)")
            # per-cell late window: model vs measured
            for r_i, key in ((1, "m1"), (2, "m2")):
                a = ax[r_i, 2 * k + j]
                x = np.array([late(pred[c][f"{key}{ev}"], TD) for c in have])
                y = np.array([late(P[c][0 if ev == "i" else 1][0], tm) for c in have])
                rho, p = stats.spearmanr(x, y)
                a.scatter(x, y, s=22, color="#1f5fa8" if key == "m1" else "#d98a00", alpha=0.8, edgecolor="none")
                a.axhline(0, color="0.6", lw=0.6); a.axvline(0, color="0.6", lw=0.6)
                a.set_xlabel(f"predicted late drive ({'one linear filter' if key == 'm1' else 'rect. OFF + lin. surround'})",
                             fontsize=9)
                if 2 * k + j == 0:
                    a.set_ylabel("measured late response (Hz, 150-350 ms)")
                ps = "p < 0.001" if p < 0.001 else f"p {p:.3f}"
                sign_ok = np.mean(np.sign(x) == np.sign(y))
                a.set_title(f"{lab}, {what}\nrho {rho:+.2f}, {ps}; same sign in {100 * sign_ok:.0f} % of cells",
                            fontsize=10, loc="left")
                rows += [dict(block=lab, event=what, model=key, cell=c, pred_late=xi, meas_late=yi)
                         for c, xi, yi in zip(have, x, y)]
                print(f"{lab:7s} {what:10s} {key}: rho {rho:+.2f} p {p:.4f} same sign {sign_ok:.2f} "
                      f"pred>0 {np.mean(x > 0):.2f} meas>0 {np.mean(y > 0):.2f}")
    fig.text(0.03, 0.01, f"Centre = STA blocks within {a_.split:.0f} um of the white RF centre, surround = all blocks beyond "
             "(stored window ~500 um). Drive = cumulative sum of the space-summed STA over delays (full-field step). "
             "Model 2 clips the centre drive at 0 (an OFF centre cannot be pushed below its floor by light).\n"
             "Rows 2-3: one dot per cell; late window 150-350 ms (grey band in row 1). No parameters fitted. White STA "
             "20-90 min; csteps 0 min (before) and 95 min (~5 min after the white noise).", fontsize=9)
    pd.DataFrame(rows).to_csv(OUT / f"rectified_off_prediction_03_12_split{a_.split:.0f}.csv", index=False)
    out = OUT / f"rectified_off_prediction_03_12_split{a_.split:.0f}.png"
    fig.savefig(out, dpi=105, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
