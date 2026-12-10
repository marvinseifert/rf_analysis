"""
03/12/2026 (9 Dec 2026, Laura): for every cell, the PEAK of each RF (white, 610, 500, 420, 365) - the single strongest
point, ON or OFF - and where it sits relative to the cell's white peak.

Cells: white RF and >= 1 colour RF (pipeline QI > 10, colour RF within 500 um of the white RF; see below).
Peak: kernel_stack.npz (STA, 32 um blocks, lags -300..-30 ms), z units (divided by the SD of blocks > 450 um from the RF),
smoothed over 3 x 3 blocks; the block and time with the largest |z| within 320 um of the white peak (the measured extent
of the white surround). An RF exists if the RF PIPELINE quality index (QI) > 10 and the pipeline places the colour RF
within 500 um of the cell's white RF (cells: white QI > 10 and >= 1 colour
QI > 10). Polarity = sign at that point (ON = brighter, OFF = darker before the spike).
White peak = RF pipeline position (database, 2 um resolution; cells 75 and 209: white peak block, pipeline position off).
a  maps: where each channel's peak falls relative to the white peak (+), ON peaks and OFF peaks in separate panels
b  how often each channel's peak is ON or OFF
c  distance of each peak from the white peak (dots = cells, bar = median)
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/peak_location.png (+ .csv)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import rotate, shift, uniform_filter

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, INK, OFF_C, ON_C, clean  # noqa: E402
from pipeline_centre import pipeline_centres  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
CH = ["white", "610", "500", "420", "365"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
CH_L = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -30)
R_SEARCH, ZT = 320, 5
FAR_UM = 500
QI_MIN = 10              # an RF exists in a channel if the RF pipeline's quality index > 10 (Laura, 9 Dec)
LIM = 330
HALF = 10
MIN_N = 5
RC_DEFAULT = 70         # same place = opposite lobe within the cell's own white centre radius (pipeline); 70 if none


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    QI = ks["qi"].copy()     # RF pipeline quality index (noise_data_v2.nc 'quality'), per cell x channel
    # a colour RF only counts if the pipeline ALSO places it within FAR_UM of the cell's white RF (else its QI refers to an
    # RF somewhere else - cells 53, 248, 150, 197, 280 had colour RFs 700-1700 um away; typical offset ~140 um)
    import xarray as xr
    from config import COLOUR_NC, ROOT
    wnc = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    cnc = xr.open_dataset(ROOT / COLOUR_NC)
    chn = {str(ch).split("led_")[1][:3]: ch for ch in cnc.channel.values}
    dropped = []
    for k, c in enumerate(kcells):
        if c not in wnc.cell_index.values or c not in cnc.cell_index.values:
            continue
        pw = wnc.positions.sel(cell_index=c).isel(channel=0).values.astype(float)       # (x, y) px on the canvas
        # if the white pipeline position is itself off (cells 75, 209), use the white STA peak block instead
        Ksw0 = np.abs(uniform_filter(STK[k][leds.index("white")], size=(1, 3, 3))[WIN]).max(0)
        wy0, wx0 = np.unravel_index(np.argmax(Ksw0), Ksw0.shape)
        if np.hypot((pw[1] - 207.5) / 16 - wy0, (pw[0] - 207.5) / 16 - wx0) > 2:
            pw = np.array([wx0 * 16 + 207.5, wy0 * 16 + 207.5])
        # canvas index -> um: the white and colour canvases differ in size (1400 x 1200 vs 1300 x 1100 px), so compare
        # positions in each canvas' own um coordinates, never raw indices (10 Dec 2026 fix: the index comparison
        # created a spurious ~140 um white-colour offset)
        wum = np.array([wnc.x.values[0] + pw[0] * (wnc.x.values[1] - wnc.x.values[0]),
                        wnc.y.values[0] + pw[1] * (wnc.y.values[1] - wnc.y.values[0])])
        for l in ("610", "500", "420", "365"):
            ci = cnc.positions.sel(cell_index=c, channel=chn[l]).values
            cum = np.array([cnc.x.values[int(ci[0])], cnc.y.values[int(ci[1])]])
            if QI[k, leds.index(l)] > QI_MIN and np.hypot(*(cum - wum)) > FAR_UM:
                QI[k, leds.index(l)] = 0
                dropped.append((c, l))
    print("colour RFs dropped (pipeline position > %d um from the white RF):" % FAR_UM, dropped)
    # cells: white RF (pipeline QI > 10) and at least one colour RF (pipeline QI > 10)
    cells = [c for k, c in enumerate(kcells) if QI[k, leds.index("white")] > QI_MIN
             and any(QI[k, leds.index(l)] > QI_MIN for l in ("610", "500", "420", "365"))]
    PC = pipeline_centres()
    H, W = STK.shape[-2:]
    yy, xx = np.mgrid[:H, :W]
    rows = []
    for c in cells:
        Kw = STK[kcells.index(c)][leds.index("white")]
        # white peak block (for cells where the pipeline position is off)
        Ksw = np.abs(uniform_filter(Kw, size=(1, 3, 3))[WIN]).max(0)
        wy, wx = np.unravel_index(np.argmax(Ksw), Ksw.shape)
        py, px = PC.get(c, (wy, wx))
        if np.hypot(py - wy, px - wx) > 2:
            py, px = float(wy), float(wx)
        rr = np.hypot(yy - py, xx - px) * 32
        for ch in CH:
            K = STK[kcells.index(c)][leds.index(ch)]
            if not np.isfinite(K).all():
                continue
            Kz = K / (K[:, rr > 450].std() + 1e-12)
            Ks = uniform_filter(Kz, size=(1, 3, 3))[WIN]
            zone = rr <= R_SEARCH
            A = np.where(zone[None], np.abs(Ks), 0)
            t, y, x = np.unravel_index(np.argmax(A), A.shape)
            z = Ks[t, y, x]
            rows.append(dict(cell=c, channel=ch, z=z, present=bool(QI[kcells.index(c), leds.index(ch)] > QI_MIN), qi=QI[kcells.index(c), leds.index(ch)], polarity="ON" if z > 0 else "OFF",
                             lag_ms=LAGS[WIN][t], dy_um=(y - py) * 32, dx_um=(x - px) * 32,
                             dist_um=np.hypot(y - py, x - px) * 32, py=py, px=px))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "peak_location.csv", index=False)
    P = T[T.present].copy()
    N = len(cells)

    # opposite-polarity lobe of each RF (relative to its own peak): strongest opposite-sign value within R_SEARCH of the
    # white peak (same z units, 3 x 3 smoothing, lags -300..-30); present if z > 3; strong if >= half the peak;
    # same place if within the cell's white centre radius (pipeline outline, cells_03_12.csv) of the peak (= biphasic in time). Also the STA time course at the peak (3 x 3 blocks).
    opp, tcs, raw_pk, raw_op = [], [], [], []
    for i, r in P.iterrows():
        K = STK[kcells.index(r.cell)][leds.index(r.channel)]
        rr = np.hypot(yy - r.py, xx - r.px) * 32
        Kz = K / (K[:, rr > 450].std() + 1e-12)
        sg = 1 if r.polarity == "ON" else -1
        Ks = uniform_filter(Kz, size=(1, 3, 3))[WIN]
        A = np.where((rr <= R_SEARCH)[None], -sg * Ks, -np.inf)
        t, y, x = np.unravel_index(np.argmax(A), A.shape)
        ky, kx = r.py + r.dy_um / 32, r.px + r.dx_um / 32                      # the peak (blocks)
        near = (np.abs(yy - round(ky)) <= 1) & (np.abs(xx - round(kx)) <= 1)
        tcs.append(sg * Kz[:, near].mean(1) / abs(r.z))                       # + = the peak's polarity, 1 ~ peak
        nearo = (np.abs(yy - y) <= 1) & (np.abs(xx - x) <= 1)
        raw_pk.append(Kz[:, near].mean(1) / abs(r.z)); raw_op.append(Kz[:, nearo].mean(1) / abs(r.z))
        opp.append(dict(opp_z=A[t, y, x], opp_ratio=A[t, y, x] / abs(r.z), opp_lag_ms=LAGS[WIN][t],
                        opp_dy_um=(y - ky) * 32, opp_dx_um=(x - kx) * 32,
                        opp_dist_um=np.hypot(y - ky, x - kx) * 32))
    P = pd.concat([P.reset_index(drop=True), pd.DataFrame(opp)], axis=1)
    P["opp_present"] = P.opp_z > 3
    P["opp_strong"] = P.opp_ratio >= 0.5
    RC = pd.read_csv(OUT.parent / "cells_03_12.csv").set_index("cell").r_centre
    P["r_centre"] = P.cell.map(RC).fillna(RC_DEFAULT)
    P["opp_same"] = P.opp_dist_um <= P.r_centre
    P.to_csv(OUT / "peak_opposite.csv", index=False)
    np.save(OUT / "peak_tc.npy", np.vstack(tcs))

    fig = plt.figure(figsize=(19, 13))
    cm = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])
    ext = [-HALF * 32 - 16, HALF * 32 + 16, HALF * 32 + 16, -HALF * 32 - 16]

    def draw_maps(L, ys, what):
        """rotated average maps (as F17): each lobe's map at its own time, centred on the white peak, rotated so the lobe
        points right, scaled to its own max, averaged. One row per polarity."""
        for y, pol in zip(ys, ["OFF", "ON"]):
            for k, ch in enumerate(CH):
                ax = fig.add_axes([0.05 + k * 0.19, y, 0.15, 0.219])
                q = L[(L.channel == ch) & (L.polarity == pol)]
                ax.set_xticks([]); ax.set_yticks([])
                if k == 0:
                    ax.set_ylabel(f"{pol} {what}", fontsize=11, fontweight="bold",
                                  color=OFF_C if pol == "OFF" else "#b07800")
                if len(q) < MIN_N:
                    ax.text(0.5, 0.5, f"{CH_L[ch]} {pol}: n = {len(q)}\n(too few)", transform=ax.transAxes,
                            ha="center", va="center", fontsize=8.5, color="#999999")
                    for sp in ax.spines.values():
                        sp.set_color("#dddddd")
                    continue
                acc = []
                for _, r in q.iterrows():
                    K = STK[kcells.index(r.cell)][leds.index(ch)]
                    li = int(np.argmin(np.abs(LAGS - r.lag_ms)))
                    m = np.pad(uniform_filter(K, size=(1, 2, 2))[li], HALF + 1, constant_values=0)
                    iy, ix = int(round(r.py)), int(round(r.px))
                    m = m[iy:iy + 2 * HALF + 3, ix:ix + 2 * HALF + 3]
                    m = shift(m, (iy - r.py, ix - r.px), order=1)[1:-1, 1:-1]       # white peak exactly in the middle
                    ang = np.degrees(np.arctan2(r.dy_um, r.dx_um)) if r.dist_um > 0 else 0
                    m = rotate(m, ang, reshape=False, order=1)
                    acc.append(m / (np.abs(m).max() + 1e-12))
                M = np.mean(acc, 0)
                v = np.abs(M).max()
                ax.imshow(M, cmap=cm, vmin=-v, vmax=v, extent=ext, interpolation="bilinear")
                ax.plot(0, 0, "+", color=INK, ms=8, mew=1.3)
                for sp in ax.spines.values():
                    sp.set_color(CH_C[ch]); sp.set_linewidth(1.4)
                ax.set_title(f"{CH_L[ch]} {pol} (n = {len(q)}, median {q.dist_um.median():.0f} µm)", fontsize=8.5,
                             color=CH_C[ch], pad=3)

    # a: the peak only
    draw_maps(P, [0.69, 0.445], "peaks")
    fig.text(0.05, 0.43,
             "What the maps show: for every cell with an RF in that channel (pipeline QI > 10), the PEAK is the strongest point "
             "(largest |z|) of its STA within 320 µm of the cell's white RF centre, 30-300 ms before the spike (3 x 3 blocks averaged).\n"
             "The map is that channel's STA frame AT THE PEAK TIME (32 µm blocks), cut out ±320 µm around the white RF centre "
             "(RF pipeline position, +), rotated so the peak lies to the right of +, and scaled by its own largest value "
             "(so every cell counts equally).\nThese maps are averaged over the cells in the group (OFF peaks top row, ON "
             "peaks bottom row; groups of < 5 cells not shown). Blue = darker before the spike (OFF), orange = brighter (ON), "
             "white = no change. Title: number of cells and median distance of the peak from +.",
             fontsize=8.8, color=INK, va="top")
    fig.text(0.05, 0.945, "a  PEAK ONLY (one point per RF): each cell's map at its peak time, centred on its white peak (+), "
             "rotated so the peak points right, averaged (±320 µm)", fontsize=10.5, color=INK)

    # b: polarity of the peak
    ax = fig.add_axes([0.05, 0.1, 0.2, 0.2])
    for k, ch in enumerate(CH):
        q = P[P.channel == ch]
        off, on = (q.polarity == "OFF").sum(), (q.polarity == "ON").sum()
        ax.bar(k, 100 * off / max(len(q), 1), 0.65, color=OFF_C)
        ax.bar(k, 100 * on / max(len(q), 1), 0.65, bottom=100 * off / max(len(q), 1), color=ON_C)
        ax.text(k, 100 * off / max(len(q), 1) / 2, str(off), ha="center", va="center", color="white", fontsize=9)
        if on and 100 * on / len(q) >= 8:
            ax.text(k, 100 * off / len(q) + 100 * on / len(q) / 2, str(on), ha="center", va="center", fontsize=9)
        elif on:                                                     # thin ON slice: number beside the bar
            ax.annotate(str(on), (k + 0.33, 100 - 100 * on / len(q) / 2), xytext=(k + 0.45, 92), fontsize=9,
                        ha="left", va="center", color="#b07800",
                        arrowprops=dict(arrowstyle="-", color="#b07800", lw=0.8))
        ax.text(k, 102, f"n = {len(q)}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5), [CH_L[c] for c in CH])
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 110); ax.set_ylabel("% of cells with that RF")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (OFF_C, ON_C)], labels=["peak OFF", "peak ON"],
              frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title(f"b  Polarity of each RF's peak\n    (n = cells with that RF, pipeline QI > {QI_MIN})", loc="left",
                 fontsize=10.5)
    clean(ax)

    # d: the opposite-polarity lobe
    ax = fig.add_axes([0.31, 0.1, 0.23, 0.2])
    DC = [("strong, same place\n(biphasic in time)", lambda q: q.opp_present & q.opp_strong & q.opp_same, "#6a3d9a"),
          ("strong, elsewhere", lambda q: q.opp_present & q.opp_strong & ~q.opp_same, "#b39ddb"),
          ("weak, same place", lambda q: q.opp_present & ~q.opp_strong & q.opp_same, "#8c8c8c"),
          ("weak, elsewhere", lambda q: q.opp_present & ~q.opp_strong & ~q.opp_same, "#cfcfcf"),
          ("none (z <= 3)", lambda q: ~q.opp_present, "white")]
    for k, ch in enumerate(CH):
        q = P[P.channel == ch]
        bottom = 0
        for lab, f, col in DC:
            n = int(f(q).sum())
            v = 100 * n / max(len(q), 1)
            ax.bar(k, v, 0.65, bottom=bottom, color=col, edgecolor="#777777", lw=0.5)
            if v >= 7:
                ax.text(k, bottom + v / 2, str(n), ha="center", va="center", fontsize=8,
                        color="white" if col in ("#6a3d9a", "#8c8c8c") else INK)
            bottom += v
        ax.text(k, 102, f"n = {len(q)}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5), [CH_L[c] for c in CH])
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 110); ax.set_ylabel("% of cells with that RF")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#777777") for _, _, c in DC],
              labels=[l for l, _, _ in DC], frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=3)
    ax.set_title("c  Does the RF also have a lobe of the\n    OPPOSITE polarity to its peak?\n    (strong = at least half the "
                 f"peak;\n    same place = within the cell's white centre radius, ~{P.r_centre.median():.0f} µm)", loc="left", fontsize=10.5)
    clean(ax)

    # c: distance from the white peak
    ax = fig.add_axes([0.6, 0.1, 0.38, 0.15])
    xt, xl = [], []
    for k, ch in enumerate(CH):
        for j, pol in enumerate(["OFF", "ON"]):
            v = P[(P.channel == ch) & (P.polarity == pol)].dist_um.to_numpy()
            x = k * 2.6 + j
            xt.append(x); xl.append(f"{ch}\n{pol}")
            if not len(v):
                continue
            ax.scatter(np.full(len(v), x) + np.random.default_rng(int(x * 10)).uniform(-0.18, 0.18, len(v)), v, s=10,
                       facecolors=CH_C[ch], edgecolors=CH_C[ch], lw=0.8, alpha=0.75, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
            ax.text(x, 205, f"{np.median(v):.0f} µm\nn = {len(v)}", ha="center", va="bottom", fontsize=7,
                    color=OFF_C if pol == "OFF" else ON_C, fontweight="bold")
    ax.set_xticks(xt, xl, fontsize=8)
    for t, ch in zip(ax.get_xticklabels(), [c for c in CH for _ in range(2)]):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 200); ax.set_yticks([0, 50, 100, 150, 200]); ax.set_ylabel("peak distance from the white peak (µm)")
    ax.set_title("d  Distance of each RF's peak from the white peak (top: median, number of cells)",
                 loc="left", fontsize=10.5, pad=30)
    clean(ax)
    fig.suptitle(f"03/12/2026: the PEAK of each RF (strongest point, ON or OFF, within {R_SEARCH} µm) relative to the "
                 f"cell's white peak ({N} cells with a white RF and >= 1 colour RF, RF = pipeline QI > {QI_MIN}; 32 µm blocks)",
                 x=0.05, y=0.985, ha="left", fontsize=12.5)
    fig.savefig(OUT / "peak_location.png", dpi=105, bbox_inches="tight")
    print(P.groupby(["channel", "polarity"]).agg(n=("cell", "size"), median_um=("dist_um", "median"),
                                                 median_lag=("lag_ms", "median")).round(0).to_string())
    print("RFs per channel:", P.groupby("channel").size().to_dict())


if __name__ == "__main__":
    main()
