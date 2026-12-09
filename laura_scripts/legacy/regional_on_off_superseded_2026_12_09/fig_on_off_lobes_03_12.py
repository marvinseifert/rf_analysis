"""
03/12/2026 (9 Dec 2026, Laura): how often does each colour's RF have an ON lobe and an OFF lobe, and how often is it
biphasic?

Lobes: lobe_location_from_white_peak.csv (fig_lobe_location_peak_03_12.py, ALL lobes incl. the weaker ones): per cell x
channel the strongest ON and the strongest OFF signal within the white centre radius + 160 um, z > 5 (kernel_stack, 32 um
blocks, 3 x 3 smoothing, z against far blocks). Cells: the 84 cells with a white RF and >= 1 colour RF.

Per cell x channel with at least one lobe:
  OFF only / ON only                     one lobe
  ON + OFF, same place (biphasic)        both lobes, blob centres within 64 um: one place, two times
  ON + OFF, different places             both lobes, > 64 um apart (e.g. OFF centre + ON patch beside it)
Biphasic order (same-place pairs): which lobe comes first (further before the spike) - e.g. "ON then OFF" = the cell fires
after light goes bright then dark.
Time courses: STA averaged over the 3 x 3 blocks at the stronger lobe, normalised to that lobe (z units).
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/on_off_lobes.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, INK, OFF_C, ON_C, clean  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
CH = ["white", "610", "500", "420", "365"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
CH_L = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
LAGS = -400 + 10 * np.arange(46)
SAME = 64
CAT = ["OFF only", "ON only", "ON + OFF, same place\n(biphasic in time)", "ON + OFF, different places"]
CAT_C = [OFF_C, ON_C, "#8e6bbf", "#bdbdbd"]


def main():
    d = pd.read_csv(OUT / "lobe_location_from_white_peak.csv")
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    rows = []
    for (c, ch), g in d.groupby(["cell", "channel"]):
        on, off = g[g.polarity == "ON"], g[g.polarity == "OFF"]
        main = g.loc[g.z.idxmax()]
        r = dict(cell=c, channel=ch, main=main.polarity, main_lag=main.lag_ms)
        if len(on) and len(off):
            on, off = on.iloc[0], off.iloc[0]
            same = np.hypot(on.dy_um - off.dy_um, on.dx_um - off.dx_um) <= SAME
            r["cat"] = CAT[2] if same else CAT[3]
            if same:
                first = "ON" if on.lag_ms < off.lag_ms else "OFF"
                r["order"] = f"{first} then {'OFF' if first == 'ON' else 'ON'}"
                weak = min(on.z, off.z) / max(on.z, off.z)
                r["ratio"] = weak
        else:
            r["cat"] = CAT[0] if len(off) else CAT[1]
        # time course at the stronger lobe (blob centre, 3 x 3 blocks), normalised to it
        K = STK[kcells.index(c)][leds.index(ch)]
        far = np.ones(K.shape[1:], bool)
        y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
        yy, xx = np.mgrid[:K.shape[1], :K.shape[2]]
        far = np.hypot(yy - y0, xx - x0) * 32 > 450
        Kz = K / (K[:, far].std() + 1e-12)
        by = int(round(main.py + main.dy_um / 32)); bx = int(round(main.px + main.dx_um / 32))
        near = (np.abs(yy - by) <= 1) & (np.abs(xx - bx) <= 1)
        tc = Kz[:, near].mean(1)
        i = int(np.argmin(np.abs(LAGS - main.lag_ms)))
        r["tc"] = tc / abs(tc[i]) if tc[i] != 0 else tc
        rows.append(r)
    T = pd.DataFrame(rows)

    fig = plt.figure(figsize=(19, 10.5))
    # a: what biphasic means (two real examples)
    ax = fig.add_axes([0.05, 0.58, 0.25, 0.32])
    mono = T[(T.cat == CAT[0]) & (T.channel == "500")]
    bi = T[(T.cat == CAT[2]) & (T.channel == "610") & (T.order == "OFF then ON")]
    for row, col, lab in ((mono.iloc[0] if len(mono) else None, "green", "monophasic"),
                          (bi.sort_values("ratio").iloc[-1] if len(bi) else None, "red", "biphasic")):
        if row is None:
            continue
        ax.plot(LAGS, row.tc, color=col, lw=2, label=f"{lab}: {CH_L[row.channel]}, cell {row.cell}")
    ax.axhline(0, color="#999999", lw=0.6); ax.axvline(0, color=INK, lw=0.8, ls=":")
    ax.set_xlim(-400, 50); ax.set_xlabel("ms before the spike (dotted = spike)")
    ax.set_ylabel("STA at the RF (1 = main lobe)\nup = ON (brighter), down = OFF (darker)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("a  What 'biphasic' means: the STA time course has two lobes of\n    opposite sign at the same "
                 "place (one before the other)", loc="left", fontsize=10.5)
    clean(ax)

    # b: how often ON / OFF lobes exist
    ax = fig.add_axes([0.37, 0.58, 0.3, 0.32])
    for k, ch in enumerate(CH):
        q = T[T.channel == ch]
        bottom = 0
        for cat, col in zip(CAT, CAT_C):
            v = 100 * (q.cat == cat).mean() if len(q) else 0
            ax.bar(k, v, 0.65, bottom=bottom, color=col, edgecolor="white")
            if v >= 6:
                ax.text(k, bottom + v / 2, f"{(q.cat == cat).sum()}", ha="center", va="center", fontsize=8,
                        color="white" if col != "#bdbdbd" else INK)
            bottom += v
        ax.text(k, 102, f"n = {len(q)}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5), [CH_L[c] for c in CH])
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 108); ax.set_ylabel("% of that channel's RFs")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in CAT_C], labels=CAT, frameon=False, fontsize=8,
              loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("b  Does each RF have an ON lobe, an OFF lobe, or both?\n    (number in bar = RFs)", loc="left",
                 fontsize=10.5)
    clean(ax)

    # c: biphasic order
    ax = fig.add_axes([0.05, 0.08, 0.25, 0.36])
    orders = ["ON then OFF", "OFF then ON"]
    oc = {"ON then OFF": OFF_C, "OFF then ON": ON_C}
    for k, ch in enumerate(CH):
        q = T[(T.channel == ch) & (T.cat == CAT[2])]
        bottom = 0
        for o in orders:
            n = (q.order == o).sum()
            ax.bar(k, n, 0.65, bottom=bottom, color=oc[o], edgecolor="white")
            if n:
                ax.text(k, bottom + n / 2, str(n), ha="center", va="center", fontsize=8, color="white")
            bottom += n
    ax.set_xticks(range(5), [CH_L[c] for c in CH])
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylabel("biphasic RFs (number)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=oc[o]) for o in orders],
              labels=["ON then OFF (bright then dark = fires at dimming)",
                      "OFF then ON (dark then bright = fires at brightening)"],
              frameon=False, fontsize=8, loc="upper right")
    ax.set_title("c  Biphasic RFs: which lobe comes first?", loc="left", fontsize=10.5)
    clean(ax)

    # d: average time courses per channel and main polarity
    for k, ch in enumerate(CH):
        ax = fig.add_axes([0.37 + k * 0.125, 0.08, 0.105, 0.36])
        for pol, col in (("OFF", OFF_C), ("ON", ON_C)):
            q = T[(T.channel == ch) & (T.main == pol)]
            if len(q) < 3:
                continue
            M = np.vstack(q.tc.values)
            ax.plot(LAGS, M.mean(0), color=col, lw=2, label=f"main {pol} (n = {len(q)})")
            ax.fill_between(LAGS, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=col, alpha=0.15, lw=0)
        ax.axhline(0, color="#999999", lw=0.6); ax.axvline(0, color=INK, lw=0.8, ls=":")
        ax.set_xlim(-400, 50); ax.set_ylim(-1.2, 1.2)
        ax.set_title(CH_L[ch], color=CH_C[ch], fontsize=10)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax.tick_params(labelsize=7)
        if k == 0:
            ax.set_ylabel("STA at the main lobe (1 = main lobe)")
        ax.set_xlabel("ms before spike", fontsize=8)
        clean(ax)
    fig.text(0.37, 0.475, "d  Average time course at each RF's main lobe (line = mean, band = middle half of RFs)",
             fontsize=10.5)
    fig.suptitle("03/12/2026: ON and OFF lobes in each colour's RF (84 cells with a white RF and >= 1 colour RF; lobe = "
                 "z > 5 in 32 µm blocks; same place = within 64 µm)", x=0.05, ha="left", fontsize=12.5)
    fig.savefig(OUT / "on_off_lobes.png", dpi=110, bbox_inches="tight")
    print(pd.crosstab(T.channel, T.cat).reindex(CH).to_string())
    print(pd.crosstab(T[T.cat == CAT[2]].channel, T[T.cat == CAT[2]].order).reindex(CH).to_string())
    print("weaker / stronger lobe (biphasic, median):", T[T.cat == CAT[2]].groupby("channel").ratio.median().round(2).to_dict())


if __name__ == "__main__":
    main()
