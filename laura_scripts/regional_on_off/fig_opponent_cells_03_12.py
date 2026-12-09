"""
03/12/2026 (9 Dec 2026, Laura): the 13 opponent cells (by peak polarity, fig_opponency_03_12.py) + one all-OFF example +
the one all-ON cell. One row per cell:
  maps   white, 610, 500, 420, 365 - each at its own peak time (kernel_stack, 32 um blocks, 3 x 3 smoothing, z units),
         scaled to its own max, coolwarm (red = ON, blue = OFF); + = white RF centre (pipeline); title = peak polarity, lag
  overlay  additive colour overlay of the 4 colour RFs (|STA at peak|, median..max; 610 red, 500 green, 420 blue, 365 purple),
           as in chromatic_RFs/spatial_offsets/plot_chromatic_rfs.py
  STAs   time course at each RF's peak (3 x 3 blocks, z units; up = ON, down = OFF); white thin black
  scf (stim 16, 230 min, repeats 2-5) and csteps (stim 17, 232 min, 3 repeats): PSTH (100 ms) over raster
Colours without an RF (pipeline QI <= 10) are left empty, marked 'no RF' with their QI and |z|.
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/opponent_cells_page_1.png, _page_2.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, CON, INK, ROOT, WL, WL_COLOUR  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

SCF, CSTEPS = (16, [1, 2, 3, 4], 32), (17, [0, 1, 2], 40)      # stimulus index, repeats, duration (s): 230 / 232 min


def resp_panel(fig, spec, rec, c, stim, reps, dur, title, first, last):
    """PSTH (100 ms bins, smoothed) over a raster, stimulus shaded (scf: LED colour while on; csteps: grey level)."""
    sub = spec.subgridspec(2, 1, height_ratios=[1, 0.8], hspace=0.06)
    a_p, a_r = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 0])
    x = rec.get_spikes_triggered([{"stimulus_index": stim, "cell_index": int(c)}])
    x = x.to_pandas() if hasattr(x, "to_pandas") else x
    for a in (a_p, a_r):
        if stim == SCF[0]:
            for k, col in enumerate(WL_COLOUR):
                a.axvspan(4 * k, 4 * k + 2, color=col, alpha=0.15, lw=0)
        else:
            for k, cc in enumerate(CON):
                a.axvspan(2 * k, 2 * k + 2, color=str(0.5 + 0.5 * cc / 100), alpha=0.3, lw=0)
        a.set_xlim(0, dur)
        a.spines[["top", "right"]].set_visible(False)
    edges = np.arange(0, dur + 0.05, 0.1)
    h = np.mean([np.histogram(x[x.repeat == r].times_triggered, edges)[0] for r in reps], 0) / 0.1
    a_p.plot(edges[:-1] + 0.05, gaussian_filter1d(h, 1), color=INK, lw=1)
    a_p.set_ylim(bottom=0); a_p.tick_params(labelsize=6.5); a_p.set_xticks([]); a_p.set_ylabel("Hz", fontsize=7)
    for k, r in enumerate(reps):
        t = x[x.repeat == r].times_triggered.to_numpy(float)
        a_r.vlines(t[t <= dur], len(reps) - k - 0.9, len(reps) - k - 0.1, color=INK, lw=0.3)
    a_r.set_ylim(0, len(reps)); a_r.set_yticks([]); a_r.tick_params(axis="x", labelsize=6.5)
    if first:
        a_p.set_title(title, fontsize=8.5, loc="left", pad=12)
        if stim == SCF[0]:
            for k, w in enumerate(WL):
                a_p.text(4 * k + 1, 1.0, str(w), transform=a_p.get_xaxis_transform(), ha="center", va="bottom",
                         fontsize=6, color=WL_COLOUR[k])
    if last:
        a_r.set_xlabel("time (s)", fontsize=8)

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
CH = ["white", "610", "500", "420", "365"]
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
CH_L = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -30)
HALF = 8
OV_RGB = {"610": np.array([1.0, 0, 0]), "500": np.array([0, 1.0, 0]), "420": np.array([0, 0, 1.0]),
          "365": np.array([0.6, 0, 0.8])}     # additive overlay colours (as plot_chromatic_rfs.py RGB, + UV purple)
PER_PAGE = 100          # all on one page (Laura)


def main():
    T = pd.read_csv(OUT / "opponency.csv")
    P = pd.read_csv(OUT / "peak_location.csv")          # all channels incl. those without an RF (present flag)
    Q = pd.read_csv(OUT / "peak_opposite.csv")           # py, px per cell
    cen = Q.groupby("cell")[["py", "px"]].first()
    opp = T[T.type == "opponent"].cell.tolist()
    # all-OFF example: all four colours have an OFF peak, strongest summed |z|
    full = P[P.channel.isin(CH[1:]) & P.present].groupby("cell").agg(n=("channel", "size"), off=("polarity",
                                                                                                  lambda v: (v == "OFF").all()), z=("z", lambda v: v.abs().sum()))
    allon = T[T.type == "all ON"].cell.tolist()
    rec = Overview.Recording.load(ROOT / "overview")
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    QIS = ks["qi"]                                                      # RF pipeline quality index per cell x channel
    # order: by the mean pipeline QI of the cell's colour RFs (highest first); two all-OFF cells (all four colours OFF,
    # highest mean colour QI) at the top
    def mean_qi(c):
        q = [QIS[kcells.index(c)][leds.index(l)] for l in CH[1:]]
        return float(np.mean([v for v in q if v > 10]))
    offs = sorted(full[(full.n == 4) & full.off].index, key=mean_qi, reverse=True)[:2]
    alloff = offs[0]
    opp = sorted(opp, key=mean_qi, reverse=True)
    # pipeline colour RF > 500 um from the white RF: the colour QI refers to an RF elsewhere -> flag (cells 53, 248)
    import xarray as xr
    from config import COLOUR_NC
    wnc = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc"); cnc = xr.open_dataset(ROOT / COLOUR_NC)
    chn = {str(ch).split("led_")[1][:3]: ch for ch in cnc.channel.values}
    def far(c):
        pw = wnc.positions.sel(cell_index=c).isel(channel=0).values
        return [l for l in CH[1:] if QIS[kcells.index(c)][leds.index(l)] > 10 and
                np.hypot(*(cnc.positions.sel(cell_index=c, channel=chn[l]).values - pw)) * 2 > 500]
    cells = [(c, f"ALL OFF (mean colour QI {mean_qi(c):.0f})") for c in offs] + \
            [(c, "opponent: " + T.set_index("cell").combo[c] + f"  (mean colour QI {mean_qi(c):.0f})"
              + ("\n!! pipeline puts the colour RF ~1 mm from this white RF: colour signs here unreliable" if far(c) else ""))
             for c in opp]
    H, W = STK.shape[-2:]
    yy, xx = np.mgrid[:H, :W]
    e = (HALF + .5) * 32

    for pg in range(0, len(cells), PER_PAGE):
        page = cells[pg:pg + PER_PAGE]
        RH = 2.1                                                    # inches per cell row
        fig = plt.figure(figsize=(27, RH * len(page) + 2.2))
        gs = fig.add_gridspec(len(page), 9, width_ratios=[1, 1, 1, 1, 1, 1.1, 1.9, 2.2, 2.2], wspace=0.25, hspace=0.45,
                              left=0.03, right=0.99, top=1 - 2.1 / (RH * len(page) + 2.2),
                              bottom=0.5 / (RH * len(page) + 2.2))
        axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(7)] for i in range(len(page))])
        for i, (c, lab) in enumerate(page):
            py, px = cen.loc[c, "py"], cen.loc[c, "px"]
            iy, ix = int(round(py)), int(round(px))
            ext = [(ix - px - HALF - .5) * 32, (ix - px + HALF + .5) * 32, (iy - py + HALF + .5) * 32,
                   (iy - py - HALF - .5) * 32]
            rr = np.hypot(yy - py, xx - px) * 32
            ao, at = axs[i, 5], axs[i, 6]
            ov = np.zeros((2 * HALF + 1, 2 * HALF + 1, 3))
            for j, ch in enumerate(CH):
                a = axs[i, j]
                a.set_xticks([]); a.set_yticks([])
                r = P[(P.cell == c) & (P.channel == ch)]
                if not len(r):
                    a.axis("off"); continue
                r = r.iloc[0]
                qi = QIS[kcells.index(c)][leds.index(ch)]
                if not r.present:                                       # no RF in this colour: empty panel
                    a.text(0.5, 0.5, f"no RF\n(QI {qi:.0f}, |z| {abs(r.z):.0f})", transform=a.transAxes, ha="center",
                           va="center", fontsize=8, color="#999999")
                    for sp in a.spines.values():
                        sp.set_color("#dddddd")
                    a.set_title(CH_L[ch], fontsize=7.5, color="#999999")
                    if j == 0:
                        a.set_ylabel(f"cell {c}", fontsize=10, fontweight="bold")
                    continue
                K = STK[kcells.index(c)][leds.index(ch)]
                Kz = K / (K[:, rr > 450].std() + 1e-12)
                Ks = uniform_filter(Kz, size=(1, 3, 3))
                li = int(np.argmin(np.abs(LAGS - r.lag_ms)))
                M = np.pad(Ks[li], HALF, constant_values=np.nan)[iy:iy + 2 * HALF + 1, ix:ix + 2 * HALF + 1]
                v = np.nanmax(np.abs(M))
                a.imshow(M, cmap="coolwarm", vmin=-v, vmax=v, extent=ext, interpolation="nearest")
                a.plot(0, 0, "+", color="black", ms=8, mew=1.3)
                a.set_xlim(-e, e); a.set_ylim(e, -e)
                for sp in a.spines.values():
                    sp.set_color(CH_C[ch]); sp.set_linewidth(1.4)
                a.set_title(f"{CH_L[ch]}: {r.polarity} {r.lag_ms:.0f} ms\nQI {qi:.0f}, |z| {abs(r.z):.0f}", fontsize=7.5,
                            color=CH_C[ch])
                if j == 0:
                    a.set_ylabel(f"cell {c}", fontsize=10, fontweight="bold")
                if not r.present:
                    continue
                # overlay (as the chromatic spatial-offset figures): |STA at the channel's peak|, scaled from its median to
                # its max, added in the channel's colour on black (colour channels only)
                if ch in OV_RGB:
                    v = np.abs(M)
                    base, top = np.nanmedian(v), np.nanmax(v)
                    ov += np.nan_to_num(np.clip((v - base) / (top - base + 1e-12), 0, 1))[..., None] * OV_RGB[ch]
                # time course at the peak
                by, bx = int(round(py + r.dy_um / 32)), int(round(px + r.dx_um / 32))
                near = (np.abs(yy - by) <= 1) & (np.abs(xx - bx) <= 1)
                at.plot(LAGS, Kz[:, near].mean(1), color=CH_C[ch], lw=0.9 if ch == "white" else 1.6,
                        alpha=0.6 if ch == "white" else 1, label=f"{CH_L[ch]} ({r.polarity})")
            ao.imshow(np.clip(ov, 0, 1), extent=ext, interpolation="nearest")
            ao.plot(0, 0, "+", color="white", ms=8, mew=1.3)
            ao.set_xlim(-e, e); ao.set_ylim(e, -e); ao.set_aspect("equal")
            ao.set_xticks([]); ao.set_yticks([])
            ao.set_title("colour overlay |STA at peak|\n610 R, 500 G, 420 B, 365 purple", fontsize=7.5)
            at.axhline(0, color="#999999", lw=0.6); at.axvline(0, color=INK, lw=0.8, ls=":")
            at.set_xlim(-400, 50); at.tick_params(labelsize=7)
            at.spines[["top", "right"]].set_visible(False)
            at.legend(frameon=False, fontsize=6.5, loc="lower left", ncol=2)
            at.set_title(lab, fontsize=8.5, fontweight="bold", loc="left")
            at.set_ylabel("STA at peak (z)", fontsize=7.5)
            if i == len(page) - 1:
                at.set_xlabel("ms before spike (dotted = spike)", fontsize=8)
            resp_panel(fig, gs[i, 7], rec, c, *SCF, "scf, 230 min (PSTH + raster, repeats 2-5)", i == 0, i == len(page) - 1)
            resp_panel(fig, gs[i, 8], rec, c, *CSTEPS, "csteps, 232 min (PSTH + raster, 3 repeats)", i == 0,
                       i == len(page) - 1)
        fig.suptitle(f"03/12/2026: two all-OFF cells (top) and the {len(opp)} chromatic-opponent cells (by peak polarity; RF = "
                     "pipeline QI > 10), ordered by the mean pipeline QI of their colour RFs\nMaps: each RF at its own peak time (red = ON, blue = OFF, "
                     f"{2 * HALF * 32 + 32} µm wide, + = white RF centre); empty = no RF in that colour (pipeline QI <= 10);\nQI = RF pipeline quality index, |z| = peak strength. Right: scf at 230 min "
                     "(shading = LED colour while on) and csteps at 232 min (shading = step brightness)",
                     x=0.01, ha="left", fontsize=11)
        fig.savefig(OUT / "opponent_cells.png", dpi=80)
        plt.close(fig)
    print("cells:", [(c, round(mean_qi(c))) for c, _ in cells], "| flagged:", [c for c in opp if far(c)])


if __name__ == "__main__":
    main()
