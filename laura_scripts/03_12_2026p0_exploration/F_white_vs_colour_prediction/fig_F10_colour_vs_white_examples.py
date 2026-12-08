"""
Figure F10 (8 Dec 2026): red / UV ON RFs vs 500 / 420 nm OFF RFs vs the all-OFF white RF, and what the cells do in the
scf and csteps. One row per example cell:
  RF maps (610, 500, 420, 365 nm, white): STA at each channel's own peak lag (largest |STA| at the RF centre in
  -300..-50 ms), 32 um blocks, 640 um window around the RF centre, stimulus coordinates; amber = ON (brighter before the
  spike), blue = OFF; each map scaled to its own max |value|.
  STA time courses at the RF centre (within 64 um, z against far-away spots).
  scf at 230 min (2.2 min after the colour noise, closest to it; repeats 2-5, first repeat left out = screen-change artefact)
  csteps at 232 min (3 repeats).
Bottom row: population (104 cells with a white RF): sign of the RF centre per channel, and how well each STA predicts the
scf / csteps sign (from build_06 / build_08).
Reads CACHE/kernel_stack.npz (build_05), scf_pred.pkl (build_06), prediction_tests.pkl (build_08), spikes from the overview.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from polarspike import Overview

from config import CACHE, CON, GREY, INK, OFF_C, ON_C, ROOT, WL, WL_COLOUR, clean, save

EXAMPLES = [(12, "red ON"), (270, "red ON"), (66, "UV ON"), (166, "UV ON")]
CH = ["610", "500", "420", "365", "white"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -50)
HALF = 10                                 # blocks (32 um) either side -> 640 um window
CMAP = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])
SCF_STIM, CST_STIM = 16, 17


def psth(rec, stim, cell, reps, dur, bin_s=0.2):
    x = rec.get_spikes_triggered([{"stimulus_index": stim, "cell_index": int(cell)}])
    x = x.to_pandas() if hasattr(x, "to_pandas") else x
    bins = np.arange(0, dur + bin_s / 2, bin_s)
    t = x[x.repeat.isin(reps)].times_triggered.to_numpy(float)
    return bins[:-1] + bin_s / 2, np.histogram(t, bins)[0] / (bin_s * len(reps))


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    cells_k = list(ks["cells"]); leds_k = [str(l) for l in ks["leds"]]
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pc = p[p.scale == "centre"]
    rec = Overview.Recording.load(ROOT / "overview")

    n = len(EXAMPLES)
    fig = plt.figure(figsize=(19, 3.0 * n + 4.2))
    top = 1 - 0.9 / fig.get_figheight()
    bottom_ex = 4.0 / fig.get_figheight()
    gs = fig.add_gridspec(n, 10, width_ratios=[1, 1, 1, 1, 1, 0.35, 1.5, 0.15, 2.2, 2.2], left=0.05, right=0.985,
                          top=top, bottom=bottom_ex, hspace=0.45, wspace=0.12)
    for i, (c, kind) in enumerate(EXAMPLES):
        S = ks["sta"][cells_k.index(c)]
        S = np.pad(S, ((0, 0), (0, 0), (HALF, HALF), (HALF, HALF)), constant_values=np.nan)   # RFs near the edge
        loc = pc[pc.cell == c].iloc[0]
        y, x = int(loc.y) + HALF, int(loc.x) + HALF
        ys, xs = slice(y - HALF, y + HALF + 1), slice(x - HALF, x + HALF + 1)
        for j, ch in enumerate(CH):
            ax = fig.add_subplot(gs[i, j])
            k = S[leds_k.index(ch)]
            r = pc[(pc.cell == c) & (pc.channel == ch)].iloc[0]
            lag_i = int(np.argmin(np.abs(LAGS - r.lobe_lag)))
            m = k[lag_i, ys, xs]
            v = np.nanmax(np.abs(m))
            cm = CMAP.copy(); cm.set_bad("#eeeeee")
            ax.imshow(m, cmap=cm, vmin=-v, vmax=v, interpolation="nearest")
            ax.plot(x - xs.start, y - ys.start, "+", color=INK, ms=7, mew=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.5)
            sign = "ON" if r.lobe_z > 3 else ("OFF" if r.lobe_z < -3 else "–")
            ax.set_title(f"{ch}{'' if ch == 'white' else ' nm'}: {sign}", fontsize=9, color=CH_C[ch], pad=3)
            if j == 0:
                ax.set_ylabel(f"Cell {c}\n({kind})", fontsize=10, fontweight="bold")
            if i == n - 1 and j == 0:
                ax.text(0, -0.08, "640 µm; + = RF centre;\nlight grey = outside the stimulus", transform=ax.transAxes,
                        fontsize=7, color=GREY, va="top")
        # time courses
        ax = fig.add_subplot(gs[i, 6])
        for ch in CH:
            r = pc[(pc.cell == c) & (pc.channel == ch)].iloc[0]
            ax.plot(LAGS, r.tc, color=CH_C[ch], lw=1.6 if ch == "white" else 1.1)
        ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
        ax.set_ylabel("STA at centre (z)\nup = ON", fontsize=8); ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_title("STA time courses", fontsize=9.5, loc="left")
        if i == n - 1:
            ax.set_xlabel("time before spike (ms)", fontsize=8)
        clean(ax)
        # scf 230 min, repeats 2-5
        ax = fig.add_subplot(gs[i, 8])
        for k2, col in enumerate(WL_COLOUR):
            ax.axvspan(4 * k2, 4 * k2 + 2, color=col, alpha=0.15, lw=0)
            if i == 0:
                ax.text(4 * k2 + 1, 1.0, str(WL[k2]), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=7, color=col)
        t, pr = psth(rec, SCF_STIM, c, [1, 2, 3, 4], 32)
        ax.plot(t, pr, color=INK, lw=0.8)
        ax.set_xlim(0, 32); ax.set_ylim(bottom=0); ax.tick_params(labelsize=7)
        ax.set_ylabel("Hz", fontsize=8)
        if i == 0:
            ax.set_title("scf, 230 min (repeats 2-5): coloured = LED on", fontsize=9.5, loc="left", pad=12)
        if i == n - 1:
            ax.set_xlabel("time (s)", fontsize=8)
        clean(ax)
        # csteps 232 min
        ax = fig.add_subplot(gs[i, 9])
        for k2, cc in enumerate(CON):
            ax.axvspan(2 * k2, 2 * k2 + 2, color=str(0.5 + 0.5 * cc / 100), alpha=0.3, lw=0)
        t, pr = psth(rec, CST_STIM, c, [0, 1, 2], 40)
        ax.plot(t, pr, color=INK, lw=0.8)
        ax.set_xlim(0, 40); ax.set_ylim(bottom=0); ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_title("csteps, 232 min: grey level = contrast", fontsize=9.5, loc="left", pad=12)
        if i == n - 1:
            ax.set_xlabel("time (s)", fontsize=8)
        clean(ax)

    # population row
    gp = fig.add_gridspec(1, 3, left=0.05, right=0.985, top=3.05 / fig.get_figheight(), bottom=0.55 / fig.get_figheight(),
                          wspace=0.3, width_ratios=[1.2, 1, 1.3])
    s = pd.read_pickle(CACHE / "sum_check.pkl")
    wc = s[s.white_q > 10].cell
    z = pc[pc.cell.isin(wc)].pivot(index="cell", columns="channel", values="lobe_z")
    ax = fig.add_subplot(gp[0, 0])
    for k, ch in enumerate(CH):
        n_on, n_off = int((z[ch] > 3).sum()), int((z[ch] < -3).sum())
        ax.barh(k, n_off, color=OFF_C); ax.barh(k, n_on, left=n_off, color=ON_C)
        ax.barh(k, len(z) - n_on - n_off, left=n_off + n_on, color="#dddddd")
        ax.text(len(z) + 2, k, f"{n_on} ON", va="center", fontsize=8)
    ax.set_yticks(range(5), [f"{c} nm" if c != "white" else "white" for c in CH]); ax.invert_yaxis()
    ax.set_xlim(0, len(z) * 1.18); ax.set_xlabel(f"cells (n = {len(z)}; blue OFF, amber ON, grey unclear)")
    ax.set_title("Population: RF centre sign. Red and UV are often ON; white is always OFF", loc="left", fontsize=9.5)
    clean(ax)

    ax = fig.add_subplot(gp[0, 1])
    A = s[s.white_q > 10][[f"c{l}" for l in ["610", "500", "420", "365"]]].to_numpy()
    share = np.abs(A) / np.abs(A).sum(1, keepdims=True)
    ax.bar(range(4), 100 * share.mean(0), color=[CH_C[l] for l in ["610", "500", "420", "365"]], alpha=0.8)
    for k, v in enumerate(share.mean(0)):
        ax.text(k, 100 * v + 1, f"{100 * v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(range(4), ["610", "500", "420", "365"]); ax.set_ylabel("share of the RF centre (%)")
    ax.set_title("500 + 420 nm (OFF) make up ~70% of the centre,\nso they win when all colours are on together (white)",
                 loc="left", fontsize=9.5)
    clean(ax)

    ax = fig.add_subplot(gp[0, 2])
    g = pd.read_pickle(CACHE / "prediction_tests.pkl")["grid"]
    g = g[g.scale == "wide"].set_index(["block", "predictor"])
    blocks = ["scf 230", "csteps 232"]
    for k, b in enumerate(blocks):
        for m, (key, lab) in enumerate([("on_hit", "measured ON\npredicted ON"), ("off_hit", "measured OFF\npredicted OFF")]):
            x0 = k * 2.6 + m * 1.1
            for w, (who, col) in enumerate([("white", GREY), ("colour", "#2e9e6a")]):
                v = g.loc[(b, who), key]
                ax.bar(x0 + w * 0.45, 100 * v, 0.42, color=col)
                ax.text(x0 + w * 0.45, 100 * v + 2, f"{100 * v:.0f}", ha="center", fontsize=7)
    ax.set_xticks([k * 2.6 + m * 1.1 + 0.22 for k in range(2) for m in range(2)],
                  [f"{b}\n{lab}" for b in ["scf 230", "csteps 232"] for lab in ["ON → ON", "OFF → OFF"]], fontsize=7.5)
    ax.set_ylim(0, 112); ax.set_ylabel("% predicted correctly")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color="#2e9e6a")],
              labels=["white STA", "colour STA(s)"], frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    ax.set_title("Only the colour STAs catch the ON responses", loc="left", fontsize=9.5)
    clean(ax)

    fig.suptitle("03/12/2026: red / UV ON inputs vs 500 / 420 nm OFF inputs - the white RF is OFF because the OFF inputs "
                 "dominate, but the ON inputs show up in the scf", x=0.05, ha="left", fontsize=12)
    save(fig, "fig_F10_colour_vs_white_examples", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
