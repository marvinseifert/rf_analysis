"""
Figure E4 (15 Dec 2026): colour RF quality vs amount of colour noise shown, 03/12/2026 (files A-D, 133-230 min; each
LED gets 5 x 1-min blocks per file = 20 min in total). Colour version of fig_E2.
Reads CACHE/colour_rf_quality_vs_time.pkl and colour_rf_quality_vs_time_sets.npz (build_16).

Panel A: median peak / noise SD of the cells with an RF at that LED (> 8 after 20 min); dashed = growth expected from
         the extra spikes if the RF stayed the same (per cell, from 5 min on).
Panel B: cells passing QI 20 (solid) and QI 10 (thin): pipeline QI formula on 32 um blocks, threshold per LED matched
         by count to the pipeline QI (noise_analysis_colour_ABCD_QI10) after all 20 min (QI_EQ_COLOUR).
Panel C: RF similarity between files after removing what noise alone explains (space only, lags 67-200 ms summed,
         160 um around the peak); cells with quality > 12 after 20 min and enough signal in both files.
Panel D: cells with an RF (quality > 8) measured up to 20 min (solid) and predicted for longer recordings (dashed):
         per cell, signal = sqrt(quality^2 - noise floor^2) (floor = median quality of cells < 6 at 20 min, ~4.1),
         scaled by sqrt(time / 20 min) (same firing rate, RF unchanged), floor added back. Check: predicting 20 min
         from 10 min (open circles) misses ~20% of the cells actually found (weak RFs hidden in the noise at 10 min
         cannot be foreseen) -> the dashed curves are lower bounds. The same method predicts white 20 -> 40 / 60 min
         exactly (100 vs 99, 101 vs 101 cells).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CACHE, GREY, INK, WL, WL_COLOUR, clean, save

LEDS = ["610", "500", "420", "365"]
COL = {l: WL_COLOUR[WL.index(int(l))] for l in LEDS}
COL["365"] = "#9b80c9"            # lighter than 420 nm so the two can be told apart
# block-QI equal in cell count to pipeline QI > 10 / > 20 after 20 min (agreement 43/48, 89/97, 83/86, 56/59 and
# 20/24, 67/72, 67/72, 33/36 cells)
QI_EQ_COLOUR = {"610": (8.8, 27.6), "500": (6.2, 16.7), "420": (7.3, 12.3), "365": (7.0, 14.1)}
PAIRS = ["AB", "BC", "CD", "AD"]
THR = 8
T_PRED = np.arange(20, 81)


def predict(s_t, factor, floor):
    """Quality expected after factor x more data: signal part scales with sqrt(factor), noise floor stays."""
    a = np.sqrt(np.clip(s_t ** 2 - floor ** 2, 0, None))
    return np.sqrt(a ** 2 * factor + floor ** 2)


def similarity(z, df, led):
    L = z["lags"]
    GY, GX = z["grid"]
    cells = z["cells"]
    yy, xx = np.mgrid[:GY, :GX]
    caus, acaus = (L >= 1) & (L <= 3), L < 0
    d = df[(df.led == led) & (df.step == 20)].set_index("cell")
    full = sum(z[f"sta_{led}_{f}"] * z[f"n_{led}_{f}"][:, None, None] for f in "ABCD")
    out = {}
    for a, b in PAIRS:
        v = []
        for c in d.index[d.snr > 12]:
            i = np.searchsorted(cells, c)
            if min(z[f"n_{led}_{a}"][i], z[f"n_{led}_{b}"][i]) < 300:
                continue
            p = np.abs(full[i][(L >= 1) & (L <= 5)]).max(0).argmax()
            m = (np.hypot(yy - p // GX, xx - p % GX) <= 5).ravel()

            def prep(k):
                s = z[f"sta_{led}_{k}"][i]
                x, nz = s[caus].sum(0)[m], s[acaus].sum(0)[m]
                x = x - x.mean()
                return x, 1 - (nz - nz.mean()).var() / x.var()

            xa, ra = prep(a)
            xb, rb = prep(b)
            if ra > 0.3 and rb > 0.3:
                v.append((xa @ xb) / np.sqrt((xa @ xa) * (xb @ xb)) / np.sqrt(ra * rb))
        out[a + b] = np.array(v)
    return out


def main():
    df = pd.read_pickle(CACHE / "colour_rf_quality_vs_time.pkl")
    z = np.load(CACHE / "colour_rf_quality_vs_time_sets.npz")
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6))
    ax = ax.ravel()
    t = np.arange(1, 21)
    for led in LEDS:
        d = df[df.led == led]
        s = d.pivot(index="cell", columns="step", values="snr")
        n = d.pivot(index="cell", columns="step", values="n_spikes")
        rf = s.index[s[20] > 8]
        sr, nr = s.loc[rf], n.loc[rf]
        exp = sr[5].values[:, None] * np.sqrt(nr.values / nr[5].values[:, None])
        exp[:, :4] = np.nan
        ax[0].plot(t, sr.median(), color=COL[led], lw=2, label=f"{led} nm ({len(rf)} cells)")
        ax[0].plot(t, np.nanmedian(exp, 0), "--", color=COL[led], lw=1, alpha=0.7)
        q = d.pivot(index="cell", columns="step", values="qi_block")
        lo, hi = QI_EQ_COLOUR[led]
        k20, k10 = (q > hi).sum(0), (q > lo).sum(0)
        ax[1].plot(t, k20.values, color=COL[led], lw=2, label=f"{led} nm")
        ax[1].plot(t, k10.values, color=COL[led], lw=0.8, alpha=0.7)
        ax[1].annotate(str(k20[20]), (20, k20[20]), xytext=(4, 0), textcoords="offset points", va="center",
                       fontsize=8, color=COL[led])

    a = ax[0]
    for x0 in (5, 10, 15):
        a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
    for i, f in enumerate("ABCD"):
        a.text(2.5 + 5 * i, 0.99, f"file {f}", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    a.plot([], [], "--", color=GREY, lw=1, label="expected if the RF stayed the same")
    a.set(xlabel="minutes of this LED's noise shown", ylabel="RF quality (peak / noise SD)", xlim=(0, 20.5), ylim=(0, None))
    top = a.secondary_xaxis("top", functions=(lambda m: m * 4, lambda f: f / 4))
    top.set_xlabel("minutes of colour noise played (all 4 LEDs)")
    a.legend(frameon=False, loc="lower right", fontsize=8)
    a.set_title("A   quality still rising, close to the expected rate")
    clean(a)

    a = ax[1]
    for x0 in (5, 10, 15):
        a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
    a.plot([], [], color=GREY, lw=2, label="QI > 20")
    a.plot([], [], color=GREY, lw=0.8, label="QI > 10")
    a.set(xlabel="minutes of this LED's noise shown", ylabel="cells with an RF\n(QI formula on 32 um blocks, matched to pipeline QI)",
          xlim=(0, 22), ylim=(0, None))
    a.legend(frameon=False, loc="upper left", fontsize=8)
    a.set_title("B   cells with an RF (QI), not levelling off")
    clean(a)

    a = ax[2]
    w = 0.2
    for j, led in enumerate(LEDS):
        sim = similarity(z, df, led)
        x = np.arange(len(PAIRS)) + (j - 1.5) * w
        med = [np.median(sim[p]) if len(sim[p]) else np.nan for p in PAIRS]
        a.bar(x, med, w * 0.9, color=COL[led], alpha=0.85)
        a.errorbar(x, med, yerr=np.array([[m - np.percentile(sim[p], 25), np.percentile(sim[p], 75) - m]
                                          for m, p in zip(med, PAIRS)]).T, fmt="none", ecolor=INK, lw=0.7, capsize=1.5)
        print(led, {p: (round(float(np.median(sim[p])), 2), len(sim[p])) for p in PAIRS})
    a.axhline(1, color=GREY, lw=0.8, ls=":")
    a.set_xticks(range(len(PAIRS)), ["A and B", "B and C", "C and D", "A and D\n(~75 min apart)"], fontsize=8)
    a.set(ylabel="similarity of RF between files\n(1 = same apart from noise)", ylim=(0, 1.45))
    a.text(0.02, 0.98, "colour RFs stay the same across files\n(white RFs 20-92 min: A and C 0.86)",
           transform=a.transAxes, va="top", fontsize=8, color=INK)
    a.set_title("C   the RF does not change between files")
    clean(a)

    a = ax[3]
    for led in LEDS:
        sn = df[df.led == led].pivot(index="cell", columns="step", values="snr").dropna()
        floor = np.median(sn[20][sn[20] < 6])
        meas = (sn > THR).sum(0)
        pred = np.array([(predict(sn[20], T / 20, floor) > THR).sum() for T in T_PRED])
        check = (predict(sn[10], 2, floor) > THR).sum()
        a.plot(t, meas.values, color=COL[led], lw=2, label=f"{led} nm")
        a.plot(T_PRED, pred, "--", color=COL[led], lw=1.6)
        a.plot(20, check, "o", mfc="white", mec=COL[led], ms=5)
        for T in (40, 80):
            v = pred[T - 20]
            up = led in ("500", "610")                                   # pairs that overlap: one above, one below
            a.annotate(str(v), (T, v), xytext=(3, 4) if up else (3, -4), textcoords="offset points",
                       fontsize=8, color=COL[led], va="bottom" if up else "top")
        print(led, "floor", round(float(floor), 2), "measured 20:", int(meas[20]), "check from 10:", int(check),
              "predicted 40/80:", int(pred[20]), int(pred[60]))
    a.axvline(20, color="#e3e3e3", lw=1, zorder=0)
    a.axvline(40, color=INK, lw=0.8, ls=":")
    a.text(20.5, 0.99, "recorded", transform=a.get_xaxis_transform(), ha="right", va="top", fontsize=8)
    a.text(40.5, 0.99, "40 min per LED", transform=a.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    a.plot([], [], "--", color=GREY, label="predicted (lower bound)")
    a.plot([], [], "o", mfc="white", mec=GREY, ls="none", label="check: 20 min predicted from 10 min")
    a.set(xlabel="minutes of this LED's noise", ylabel="cells with an RF (quality > 8)", xlim=(0, 86), ylim=(0, 100))
    top = a.secondary_xaxis("top", functions=(lambda m: m * 4, lambda f: f / 4))
    top.set_xlabel("minutes of colour noise played (all 4 LEDs)")
    a.legend(frameon=False, loc="lower right", fontsize=8)
    a.set_title("D   40 min per LED: most of the gain")
    clean(a)

    fig.tight_layout()
    save(fig, "E4_colour_rf_quality_vs_time", "E_practical")


if __name__ == "__main__":
    main()
