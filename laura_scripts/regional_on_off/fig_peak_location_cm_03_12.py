"""
03/12/2026 (10 Dec 2026, Laura): the peak-location figure (fig_peak_location_03_12.py) redone with the RF PIPELINE's
covariance maps (cm_most_important, 2 um grid) instead of my 32 um-block STAs.

RFs / cells: as fig_peak_location_03_12.py (peak_location.csv 'present': pipeline QI > 10 and colour RF within 500 um of
the white RF; white + >= 1 colour RF).
Per cell x channel:
  RF centre  = centroid of |cm| above 50 % of its max (um, the canvas' own coordinates; white and colour canvases differ
               in size, so never compare raw indices)
  polarity   = sign of the pipeline's sta_single_pixel at its largest deviation from 0.5 between -300 and -30 ms
               (cm_most_important's sign is arbitrary)
  map        = cm signed so that the RF centre has that polarity (OFF = negative), cut out +-320 um around the WHITE RF
               centre, rotated so this channel's centre lies to the right, scaled by its own max, averaged per group
  distance   = colour RF centre to white RF centre
a  rotated average maps (OFF top, ON bottom; groups < 5 not shown)   b  polarity   c  distance
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/peak_location_cm.png + .csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import rotate, shift as nd_shift

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import INK, OFF_C, ON_C, ROOT, clean  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
CH = ["white", "610", "500", "420", "365"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
CH_L = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
HALF = 320.0
MIN_N = 5


def centroid(m, xs, ys):
    a = np.abs(m)
    w = np.where(np.isfinite(a) & (a >= 0.5 * np.nanmax(a)), a, 0)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return float((xx * w).sum() / w.sum()), float((yy * w).sum() / w.sum())


def biphasic(k, t):
    """main lobe = largest |k - 0.5| in -300..-30 ms; opposite lobe = largest opposite deviation within 150 ms of it;
    present if > 4 x baseline SD (k at -800..-500 ms; as plot_chromatic_rfs.py --opp-noise-sd 4); returns ratio or 0."""
    d = k - 0.5
    win = (t >= -300) & (t <= -30)
    i = np.flatnonzero(win)[np.argmax(np.abs(d[win]))]
    sg = np.sign(d[i])
    near = np.abs(t - t[i]) <= 150
    opp = max(0.0, float(-(sg * d[near]).min()))
    sd = float(np.std(d[t <= -500]))
    return opp / abs(d[i]) if opp > 4 * sd else 0.0


def polarity(k, t):
    win = (t >= -300) & (t <= -30)
    d = k[win] - 0.5
    return 1 if d[np.argmax(np.abs(d))] > 0 else -1


def crop(m, xs, ys, cx, cy, step):
    """fixed +-HALF um crop of map m centred exactly on (cx, cy) um; zero outside the cutout / canvas."""
    n = int(round(HALF / step))
    ix = int(np.argmin(np.abs(xs - cx))); iy = int(np.argmin(np.abs(ys - cy)))
    pad = np.pad(np.nan_to_num(m), n + 1)
    c = pad[iy:iy + 2 * n + 3, ix:ix + 2 * n + 3]
    c = nd_shift(c, (-(cy - ys[iy]) / step, -(cx - xs[ix]) / step), order=1)
    return c[1:-1, 1:-1]


def main():
    P = pd.read_csv(OUT / "peak_location.csv")
    P = P[P.present]
    cells = sorted(set(P[P.channel == "white"].cell) & set(P[P.channel != "white"].cell))
    w = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10" / "noise_data_v2.nc")
    c = xr.open_dataset(ROOT / "noise_analysis_colour_ABCD_QI10" / "noise_data_v2_spikefix.nc")
    chans = {str(x).split("led_")[1][:3]: x for x in c.channel.values}
    src = {"white": (w, w.channel.values[0])} | {l: (c, chans[l]) for l in CH[1:]}
    rows, maps = [], {}
    for cell in cells:
        wm = w.cm_most_important.sel(cell_index=cell).isel(channel=0).values
        wx, wy = centroid(wm, w.x.values, w.y.values)
        for ch in CH:
            if not ((P.cell == cell) & (P.channel == ch)).any():
                continue
            d, name = src[ch]
            m = d.cm_most_important.sel(cell_index=cell, channel=name).values
            if not np.isfinite(m).any():
                continue
            xs, ys = d.x.values.astype(float), d.y.values.astype(float)
            cx, cy = centroid(m, xs, ys)
            pol = polarity(d.sta_single_pixel.sel(cell_index=cell, channel=name).values, d.time_max.values)
            # sign the map so its centre has the STA polarity: value at the centroid's nearest pixel
            v0 = m[int(np.argmin(np.abs(ys - cy))), int(np.argmin(np.abs(xs - cx)))]
            if not np.isfinite(v0):
                v0 = m.flat[np.nanargmax(np.abs(m))]
            ms = m * pol * np.sign(v0)
            step = float(xs[1] - xs[0])
            maps[(cell, ch)] = crop(ms, xs, ys, wx, wy, step)
            bi = biphasic(d.sta_single_pixel.sel(cell_index=cell, channel=name).values, d.time_max.values)
            rows.append(dict(cell=cell, channel=ch, polarity="ON" if pol > 0 else "OFF", biphasic=bi, dx_um=cx - wx, dy_um=cy - wy,
                             dist_um=np.hypot(cx - wx, cy - wy), stack_polarity=P[(P.cell == cell) & (P.channel == ch)]
                             .polarity.iloc[0]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "peak_location_cm.csv", index=False)
    N = len(cells)
    agree = (T.polarity == T.stack_polarity)
    print(f"{N} cells; polarity agrees with the STA-peak figure in {agree.sum()}/{len(T)}:",
          T[~agree].groupby("channel").size().to_dict())
    print(T.groupby(["channel", "polarity"]).agg(n=("cell", "size"), median_um=("dist_um", "median")).round(0).to_string())

    fig = plt.figure(figsize=(19, 13))
    cm = LinearSegmentedColormap.from_list("offon", [OFF_C, "white", ON_C])
    ext = [-HALF, HALF, HALF, -HALF]
    for y, pol in zip([0.69, 0.445], ["OFF", "ON"]):
        for k, ch in enumerate(CH):
            ax = fig.add_axes([0.05 + k * 0.19, y, 0.15, 0.219])
            q = T[(T.channel == ch) & (T.polarity == pol)]
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.set_ylabel(f"{pol} RFs", fontsize=11, fontweight="bold", color=OFF_C if pol == "OFF" else "#b07800")
            if len(q) < MIN_N:
                ax.text(0.5, 0.5, f"{CH_L[ch]} {pol}: n = {len(q)}\n(too few)", transform=ax.transAxes, ha="center",
                        va="center", fontsize=8.5, color="#999999")
                for sp in ax.spines.values():
                    sp.set_color("#dddddd")
                continue
            acc = []
            for _, r in q.iterrows():
                m = maps[(r.cell, ch)]
                ang = np.degrees(np.arctan2(r.dy_um, r.dx_um)) if r.dist_um > 0 else 0
                # ORIENTATION [per-cell rotation]: rows = +y down; rotating by +ang puts the centre on +x (right)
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
    fig.text(0.05, 0.945, "a  RF pipeline covariance maps (cm_most_important, 2 µm): each cell's map centred on its white RF "
             "centre (+), rotated so this channel's RF centre lies to the right, averaged (±320 µm)", fontsize=10.5, color=INK)
    fig.text(0.05, 0.43,
             "What the maps show: RF centre = centroid of |cm| above 50 % of its max; polarity = sign of the pipeline's "
             "sta_single_pixel (largest deviation from 0.5, 30-300 ms before the spike), because the covariance map's sign "
             "is arbitrary;\nthe map is signed so its centre has that polarity, scaled by its own largest value (every cell "
             "counts equally) and averaged. Blue = darker before the spike (OFF), orange = brighter (ON). Title: number of "
             "cells and median distance from +.", fontsize=8.8, color=INK, va="top")

    ax = fig.add_axes([0.05, 0.1, 0.2, 0.2])
    for k, ch in enumerate(CH):
        q = T[T.channel == ch]
        off, on = (q.polarity == "OFF").sum(), (q.polarity == "ON").sum()
        ax.bar(k, 100 * off / len(q), 0.65, color=OFF_C)
        ax.bar(k, 100 * on / len(q), 0.65, bottom=100 * off / len(q), color=ON_C)
        ax.text(k, 100 * off / len(q) / 2, str(off), ha="center", va="center", color="white", fontsize=9)
        if on:
            ax.text(k + 0.4, 100 - 100 * on / len(q) / 2, str(on), ha="left", va="center", fontsize=9, color="#b07800")
        ax.text(k, 102, f"n = {len(q)}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5), [CH_L[x] for x in CH])
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 110); ax.set_ylabel("% of cells with that RF")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=x) for x in (OFF_C, ON_C)], labels=["OFF", "ON"],
              frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title("b  Polarity of each RF (pipeline sta_single_pixel)", loc="left", fontsize=10.5)
    clean(ax)

    # c: biphasic (pipeline sta_single_pixel at the RF centre)
    ax = fig.add_axes([0.31, 0.1, 0.2, 0.2])
    cats = [("strongly biphasic\n(opposite lobe >= half)", lambda v: v >= 0.5, "#6a3d9a"),
            ("weakly biphasic", lambda v: (v > 0) & (v < 0.5), "#b39ddb"),
            ("monophasic", lambda v: v == 0, "white")]
    for k, ch in enumerate(CH):
        q = T[T.channel == ch].biphasic
        bottom = 0
        for lab, f, col in cats:
            n = int(f(q).sum()); v = 100 * n / len(q)
            ax.bar(k, v, 0.65, bottom=bottom, color=col, edgecolor="#777777", lw=0.5)
            if v >= 7:
                ax.text(k, bottom + v / 2, str(n), ha="center", va="center", fontsize=8.5,
                        color="white" if col == "#6a3d9a" else INK)
            bottom += v
        ax.text(k, 102, f"n = {len(q)}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5), [CH_L[x] for x in CH])
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 110); ax.set_ylabel("% of cells with that RF")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=c_, edgecolor="#777777") for _, _, c_ in cats],
              labels=[l_ for l_, _, _ in cats], frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=3)
    ax.set_title("c  Biphasic? STA at the RF centre (pipeline\n    sta_single_pixel; opposite lobe within 150 ms, > 4 SD)",
                 loc="left", fontsize=10.5)
    clean(ax)

    ax = fig.add_axes([0.58, 0.1, 0.4, 0.15])
    xt, xl = [], []
    for k, ch in enumerate(CH):
        for j, pol in enumerate(["OFF", "ON"]):
            v = T[(T.channel == ch) & (T.polarity == pol)].dist_um.to_numpy()
            x = k * 2.6 + j
            xt.append(x); xl.append(f"{ch}\n{pol}")
            if not len(v):
                continue
            ax.scatter(np.full(len(v), x) + np.random.default_rng(int(x * 10)).uniform(-0.18, 0.18, len(v)), v, s=10,
                       color=CH_C[ch], alpha=0.75, lw=0, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
            ax.text(x, 205, f"{np.median(v):.0f} µm\nn = {len(v)}", ha="center", va="bottom", fontsize=7,
                    color=OFF_C if pol == "OFF" else ON_C, fontweight="bold")
    ax.set_xticks(xt, xl, fontsize=8)
    for t, ch in zip(ax.get_xticklabels(), [x for x in CH for _ in range(2)]):
        t.set_color(CH_C[ch])
    ax.set_ylim(0, 200); ax.set_ylabel("distance from the white RF centre (µm)")
    ax.set_title("d  Distance of each RF centre from the white RF centre (top: median, number of cells)", loc="left",
                 fontsize=10.5, pad=30)
    clean(ax)
    fig.suptitle(f"03/12/2026: where each colour RF sits relative to the white RF - from the RF pipeline covariance maps "
                 f"({N} cells; RF = pipeline QI > 10, colour RF within 500 µm of the white RF)", x=0.05, y=1.0, ha="left",
                 fontsize=12.5)
    fig.savefig(OUT / "peak_location_cm.png", dpi=105, bbox_inches="tight")


if __name__ == "__main__":
    main()
