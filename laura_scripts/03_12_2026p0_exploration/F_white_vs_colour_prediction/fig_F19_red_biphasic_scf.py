"""
Figure F19 (9 Dec 2026, Laura): do cells with a biphasic red (610 nm) STA respond to both edges of the 610 nm scf step -
a fast ON burst after light on and a later OFF burst after light off - as the biphasic kernel predicts?

Red STA: pooled colour noise (sets A-D, 133-227 min), centre time course (64 um) from scf_pred.pkl, cells with 610 QI > 10.
  main lobe = largest |value| at -300..-50 ms; biphasic index = opposite-sign lobe within 150 ms of it / main lobe.
  Groups: biphasic (index > 0.5), single-lobe ON (main lobe ON, index <= 0.5), single-lobe OFF (main OFF, index <= 0.5).
scf 610 nm step (on at 4 s, off at 6 s within each repeat): repeats 2-5 of the presentations at 0 min (stim 0) and 230 min
(stim 16, 2.2 min after the colour noise - closest to the STAs). PSTH 10 ms bins, smoothed 20 ms, per cell minus its
firing in the 0.5 s before light on; group mean ± SEM.
Per cell: ON burst = mean change 30-250 ms after light on; OFF burst = mean change 30-400 ms after light off (vs the 0.5 s
before light off); peak times from the group PSTH.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polarspike import Overview
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from config import CACHE, GREY, INK, OFF_C, ON_C, ROOT, clean, save

LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -50)
QI = 10
T_ON, T_OFF = 4.0, 6.0                     # 610 nm is the 2nd LED of the scf
BIN = 0.01
STIMS = {0: "0 min (start)", 16: "230 min (after colour noise)"}
GROUP_C = {"biphasic": "#7b3294", "single-lobe ON": ON_C, "single-lobe OFF": OFF_C}


def classify(pc):
    rows = []
    for _, r in pc[(pc.channel == "610") & (pc.qi > QI)].iterrows():
        tc = np.asarray(r.tc)
        i = np.flatnonzero(WIN)[np.argmax(np.abs(tc[WIN]))]
        sg = np.sign(tc[i])
        near = np.abs(LAGS - LAGS[i]) <= 150
        opp = max(0, -(sg * tc[near]).min())
        j = np.flatnonzero(near)[np.argmin(sg * tc[near])]
        bi = opp / abs(tc[i])
        grp = "biphasic" if bi > 0.5 else ("single-lobe ON" if sg > 0 else "single-lobe OFF")
        rows.append(dict(cell=r.cell, bi=bi, main=("ON" if sg > 0 else "OFF"), main_lag=LAGS[i], opp_lag=LAGS[j],
                         group=grp, tc=tc))
    return pd.DataFrame(rows).set_index("cell")


def main():
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    G = classify(p[p.scale == "centre"])
    rec = Overview.Recording.load(ROOT / "overview")
    edges = np.arange(-0.5, 2.6 + BIN / 2, BIN)                   # around light on: -0.5 .. +2.6 s (off at +2.0)
    tt = (edges[:-1] + BIN / 2)
    fig = plt.figure(figsize=(19, 11))

    # a: STA time courses per group
    ax = fig.add_axes([0.05, 0.58, 0.22, 0.32])
    for g, col in GROUP_C.items():
        x = G[G.group == g]
        if len(x) == 0:
            continue
        T = np.stack([t / np.abs(t[WIN]).max() * (1 if m == "ON" else 1) for t, m in zip(x.tc, x.main)])
        m, se = T.mean(0), T.std(0) / np.sqrt(len(T))
        ax.plot(LAGS, m, color=col, lw=2, label=f"{g} (n = {len(x)})")
        ax.fill_between(LAGS, m - se, m + se, color=col, alpha=0.15, lw=0)
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("time before spike (ms)"); ax.set_ylabel("red STA, scaled to its peak (up = ON)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("a  Red (610 nm) STA at the RF centre, by group\n    (pooled colour noise; 610 QI > 10)", loc="left",
                 fontsize=10.5)
    clean(ax)

    stats_txt = []
    for k, (si, lab) in enumerate(STIMS.items()):
        cells = [int(c) for c in G.index]
        x = rec.get_spikes_triggered([{"stimulus_index": si, "cell_index": c} for c in cells])
        x = x.to_pandas() if hasattr(x, "to_pandas") else x
        x = x[x.repeat >= 1]
        n_rep = x.repeat.nunique()
        H = {}
        for c, g in x.groupby("cell_index"):
            h = np.histogram(g.times_triggered.values - T_ON, edges)[0] / BIN / n_rep
            H[c] = gaussian_filter1d(h, 2) - h[(tt >= -0.5) & (tt < 0)].mean()
        ax = fig.add_axes([0.33 + k * 0.33, 0.58, 0.28, 0.32])
        ax.axvspan(0, 2, color="red", alpha=0.08, lw=0)
        rows = []
        for g, col in GROUP_C.items():
            cs = [c for c in G.index[G.group == g] if c in H]
            if not cs:
                continue
            M = np.stack([H[c] for c in cs])
            m, se = M.mean(0), M.std(0) / np.sqrt(len(M))
            ax.plot(tt, m, color=col, lw=1.8, label=f"{g} (n = {len(cs)})")
            ax.fill_between(tt, m - se, m + se, color=col, alpha=0.15, lw=0)
            on_pk = tt[(tt >= 0) & (tt < 0.5)][np.argmax(m[(tt >= 0) & (tt < 0.5)])]
            off_pk = tt[(tt >= 2) & (tt < 2.5)][np.argmax(m[(tt >= 2) & (tt < 2.5)])]
            for c in cs:
                h = H[c]
                pre_off = h[(tt >= 1.5) & (tt < 2.0)].mean()
                rows.append(dict(group=g, cell=c, on=h[(tt >= 0.03) & (tt < 0.25)].mean(),
                                 off=h[(tt >= 2.03) & (tt < 2.4)].mean() - pre_off))
            stats_txt.append(f"{lab:28s} {g:16s} ON peak {1000 * on_pk:4.0f} ms after light on, OFF peak "
                             f"{1000 * (off_pk - 2):4.0f} ms after light off")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xlim(-0.5, 2.6); ax.set_xlabel("time from 610 nm light on (s; light off at 2 s)")
        ax.set_ylabel("firing change (Hz)")
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.set_title(f"{'bc'[k]}  scf 610 nm step, {lab} (repeats 2-5)", loc="left", fontsize=10.5)
        clean(ax)
        # zoom panels: onset and offset, fine time
        R = pd.DataFrame(rows)
        for j, (t0, t1, name) in enumerate(((-0.1, 0.5, "light on"), (1.9, 2.6, "light off"))):
            ax = fig.add_axes([0.05 + (2 * k + j) * 0.235, 0.08, 0.19, 0.32])
            for g, col in GROUP_C.items():
                cs = [c for c in G.index[G.group == g] if c in H]
                if not cs:
                    continue
                M = np.stack([H[c] for c in cs])
                sel = (tt >= t0) & (tt < t1)
                ax.plot(1000 * (tt[sel] - (0 if j == 0 else 2)), M.mean(0)[sel], color=col, lw=2)
            ax.axvline(0, color=GREY, lw=0.6); ax.axhline(0, color=GREY, lw=0.6)
            ax.set_xlabel(f"ms from {name}"); ax.set_ylabel("firing change (Hz)")
            key = "on" if j == 0 else "off"
            b = R[R.group == "biphasic"][key]; o = R[R.group != "biphasic"][key]
            pv = stats.mannwhitneyu(b, o)[1] if len(b) and len(o) else np.nan
            ax.set_title(f"{'defg'[2 * k + j]}  {lab.split(' (')[0]}: {name}\n    {key.upper()} burst: biphasic "
                         f"{b.median():.1f} vs others {o.median():.1f} Hz (p = {pv:.2g})", loc="left", fontsize=9.5)
            clean(ax)
    fig.text(0.05, 0.005, "Biphasic = opposite-sign lobe within 150 ms > half the main lobe. Firing change = vs the 0.5 s "
             "before light on (OFF burst vs the 0.5 s before light off). Repeats 2-5 (repeat 1 = first-flash artefact).",
             fontsize=8.5)
    fig.suptitle("03/12/2026: biphasic vs single-lobe red STA - all groups give fast bursts at BOTH edges of the 610 nm step; "
                 "biphasic cells have the weaker OFF burst", x=0.05, ha="left", fontsize=12.5)
    save(fig, "fig_F19_red_biphasic_scf", "F_white_vs_colour_prediction")
    print(G.group.value_counts().to_dict())
    print(G.groupby("group")[["main_lag", "opp_lag"]].median())
    print("\n".join(stats_txt))


if __name__ == "__main__":
    main()
