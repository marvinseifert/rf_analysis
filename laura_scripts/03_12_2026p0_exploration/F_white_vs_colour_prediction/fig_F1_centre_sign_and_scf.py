"""
Figure F1 (8 Dec 2026): white STA vs colour STAs as predictors of the scf. Reads CACHE/scf_pred.pkl, scf_obs.pkl,
sum_check.pkl (build_06_scf_prediction.py; needs build_05_kernel_stack.py first).

a  sign of the RF centre (STA summed within 64 um of the RF centre) for white and each LED
b  which LED is largest at the centre (sum of the 4 colour STAs at its peak lag)
c  scf sign predicted correctly: white STA (one sign for every LED) vs that LED's colour STA (summed within 256 um)
d-g two example cells: STA time courses (summed within 256 um, z) and predicted vs measured scf per LED
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from config import CACHE, GREY, INK, OFF_C, ON_C, clean, save

L = ["610", "500", "420", "365"]
LC = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
T = 2.78            # |t| over 5 repeats (4 df), p < 0.05
ZP = 3              # |z| for a predicted sign
LAGS = -400 + 10 * np.arange(46)
EXAMPLES = [12, 107]
STIMS = [(7, "92 min"), (16, "230 min")]


def accuracy(p, o, stim, scale="wide"):
    ob = o[(o.stim == stim) & o.led.isin(L) & (o.net_z.abs() > T)]
    pp = p[p.scale == scale].set_index(["cell", "channel"]).lobe_z
    out = {}
    for who in ["white", "colour"]:
        z = np.array([pp.get((c, "white" if who == "white" else l), np.nan) for c, l in zip(ob.cell, ob.led)])
        obs = np.sign(ob.net.to_numpy())
        ok = np.abs(z) > ZP
        on = obs > 0
        out[who] = dict(correct=(np.sign(z[ok]) == obs[ok]).mean(), n=int(ok.sum()),
                        on_hit=(z[on] > ZP).mean(), n_on=int(on.sum()),
                        off_hit=(z[~on] < -ZP).mean(), n_off=int((~on).sum()))
    return out


def main():
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    o = pd.read_pickle(CACHE / "scf_obs.pkl")
    s = pd.read_pickle(CACHE / "sum_check.pkl")
    s = s[s.white_q > 10]
    cells = s.cell.to_numpy()

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 4, hspace=0.55, wspace=0.42, left=0.06, right=0.98, top=0.9, bottom=0.08)

    # a: centre sign
    ax = fig.add_subplot(gs[0, 0])
    pc = p[(p.scale == "centre") & p.cell.isin(cells)].pivot(index="cell", columns="channel", values="lobe_z")
    for k, ch in enumerate(["white"] + L):
        z = pc[ch]
        n_on, n_off = int((z > ZP).sum()), int((z < -ZP).sum())
        ax.barh(k, n_off, color=OFF_C)
        ax.barh(k, n_on, left=n_off, color=ON_C)
        ax.barh(k, len(z) - n_on - n_off, left=n_off + n_on, color="#dddddd")
        ax.text(len(z) + 2, k, f"{n_on} ON", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(5), ["white"] + [f"{l} nm" for l in L]); ax.invert_yaxis()
    ax.set_xlabel(f"cells (n = {len(cells)})"); ax.set_xlim(0, len(cells) * 1.25)
    ax.set_title("a  RF centre sign", loc="left")
    n_on_any = int((pc[L] > ZP).any(axis=1).sum())
    ax.text(0, -0.32, f"blue OFF, amber ON, grey no clear lobe (|z| ≤ {ZP}).\nWhite: OFF in {int((pc.white < -ZP).sum())} of {len(pc)} cells; {n_on_any} cells have\nan ON centre at one LED or more.",
            transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    clean(ax)

    # b: largest LED at the centre
    ax = fig.add_subplot(gs[0, 1])
    A = s[[f"c{l}" for l in L]].to_numpy()
    dom = pd.Series(np.array(L)[np.argmax(np.abs(A), 1)]).value_counts().reindex(L).fillna(0)
    ax.bar(range(4), dom.values, color=[LC[l] for l in L], alpha=0.8)
    for k, v in enumerate(dom.values):
        ax.text(k, v + 1, f"{int(v)}", ha="center", fontsize=8)
    ax.set_xticks(range(4), [f"{l} nm" for l in L]); ax.set_ylabel("cells")
    ax.set_title("b  Largest LED at the RF centre", loc="left")
    share = np.abs(A) / np.abs(A).sum(1, keepdims=True)
    ax.text(0, -0.25, "share of the centre (mean): " + ", ".join(f"{l} {v:.0%}" for l, v in zip(L, share.mean(0))) +
            f"\nsum of the 4 colour STAs: OFF in {(s.sum_peak < 0).sum()} of {len(s)} cells",
            transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    clean(ax)

    # c: prediction accuracy
    ax = fig.add_subplot(gs[0, 2:])
    xs, labels = [], []
    for k, (stim, lab) in enumerate(STIMS):
        acc = accuracy(p, o, stim)
        for m, (key, name) in enumerate([("correct", "sign correct"), ("on_hit", "measured ON\npredicted ON"),
                                         ("off_hit", "measured OFF\npredicted OFF")]):
            x0 = k * 7.4 + m * 2.3
            for w, who in enumerate(["white", "colour"]):
                v = acc[who][key]
                ax.bar(x0 + w, 100 * v, color=GREY if who == "white" else "#2e9e6a", width=0.9)
                nn = {"correct": acc[who]["n"], "on_hit": acc[who]["n_on"], "off_hit": acc[who]["n_off"]}[key]
                ax.text(x0 + w, 100 * v + 2, f"{100 * v:.0f}%\nn={nn}", ha="center", fontsize=7)
            xs.append(x0 + 0.5); labels.append(f"{name}\nscf {lab}")
    ax.set_xticks(xs, labels, fontsize=7.5); ax.set_ylim(0, 115); ax.set_ylabel("% of cell × LED")
    ax.legend(handles=[Patch(color=GREY, label="white STA (one sign for all LEDs)"),
                       Patch(color="#2e9e6a", label="colour STA of that LED")], frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.set_title("c  Does the STA predict the sign of the scf response?", loc="left")
    ax.text(0, -0.3, "cell × LED (610/500/420/365) with a clear scf response (ON minus OFF Hz, |t| > 2.78 over 5 repeats);\n"
            "prediction = STA summed within 256 µm of the RF centre, its largest lobe 300-50 ms before the spike (|z| > 3).\n"
            "White noise = all 8 LEDs together, 20-90 min; colour noise = 610/500/420/365 nm only, 133-230 min.",
            transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    clean(ax)

    # d-g: examples
    pw = p[p.scale == "wide"]
    for e, c in enumerate(EXAMPLES):
        ax = fig.add_subplot(gs[1, 2 * e])
        for ch in ["white"] + L:
            r = pw[(pw.cell == c) & (pw.channel == ch)]
            if len(r):
                ax.plot(LAGS, r.tc.iloc[0], color=LC[ch], lw=1.6 if ch == "white" else 1.1,
                        label="white" if ch == "white" else f"{ch} nm")
        ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
        ax.set_xlabel("time before spike (ms)"); ax.set_ylabel("STA within 256 µm (z)")
        ax.set_title(f"{'df'[e]}  Cell {c}: STAs (up = ON)", loc="left")
        if e == 0:
            ax.legend(frameon=False, fontsize=7, loc="lower left")
        clean(ax)

        ax = fig.add_subplot(gs[1, 2 * e + 1])
        pr = pw[pw.cell == c].set_index("channel").lobe_z
        ob = o[(o.cell == c) & (o.stim == 16)].set_index("led").net_z
        x = np.arange(4)
        ax.bar(x - 0.2, [pr[l] for l in L], width=0.4, color=[LC[l] for l in L], alpha=0.45, label="colour STA (z)")
        ax.bar(x + 0.2, [ob[l] for l in L], width=0.4, color=[LC[l] for l in L], label="scf 230 min (t)")
        ax.axhline(pr["white"], color="black", ls="--", lw=1, label="white STA (z)")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(x, [f"{l}" for l in L]); ax.set_xlabel("LED (nm)")
        ax.set_ylabel("up = ON")
        ax.set_title(f"{'eg'[e]}  Cell {c}: predicted vs scf", loc="left")
        ax.legend(frameon=False, fontsize=7, loc="best")
        clean(ax)

    fig.suptitle("03/12/2026: white STA vs colour STAs as predictors of the scf (spectral steps) responses",
                 x=0.06, ha="left", fontsize=11)
    save(fig, "fig_F1_centre_sign_and_scf", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
