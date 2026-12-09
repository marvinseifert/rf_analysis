"""
All 03/12/2026 white-noise RFs (32px white A+B+C pooled, QI > 10), one cell per block of 3 panels (9 Dec 2026, Laura):
  1. cm_most_important, coolwarm -1..1 (scaled to its own max, signed so the centre has the STA polarity: OFF = blue)
  2. the same map clipped at +-15% of the centre peak (surround visible)
  3. white STA (kernel_stack.npz, 32 um blocks, light 3x3-block smoothing) at the time of the measured opposite-sign ring
     peak (cells_03_12.csv white_ring_lag), scaled to its own max; black circle = the cell's pipeline centre radius,
     dashed = the measurement ring (r_c + 16 to r_c + 160 um)
Title: cell, csteps class (0 min), white surround z (opposite sign) and area-weighted surround / centre, and whether it
counts as a genuine surround (not spillover). +-320 um around the RF. Pages of 24 cells.
Output: Box Figures/rf_analysis/regional_on_off/white_rfs_03_12/page_XX.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, ROOT  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/white_rfs_03_12")
LAGS = -400 + 10 * np.arange(46)
HALF = 320
PER_PAGE, PER_ROW = 18, 3
NP = 4          # panels per cell


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    ch = d.channel.values[0]
    q = d.quality.sel(channel=ch).values
    R = pd.read_csv(OUT.parent / "cells_03_12.csv").set_index("cell")
    S = pd.read_csv(OUT.parent / "sta_vs_csteps_cells.csv")
    S = S[S.recording == "03_12_2026"].set_index("cell")
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    cells = [int(c) for c in d.cell_index.values[q > 10]]
    order = {"ON-OFF": 0, "OFF": 1, "ON": 2}
    cells.sort(key=lambda c: (order.get(R.csteps.get(c, ""), 3), c))
    xs, ys = d.x.values, d.y.values
    for pg in range(0, len(cells), PER_PAGE):
        page = cells[pg:pg + PER_PAGE]
        nrow = int(np.ceil(len(page) / PER_ROW))
        fig, axs = plt.subplots(nrow, PER_ROW * NP, figsize=(24, 3.0 * nrow + 0.8),
                                gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5] * PER_ROW))
        axs = np.atleast_2d(axs)
        for ax in axs.flat:
            ax.axis("off")
        for k, c in enumerate(page):
            row, col = divmod(k, PER_ROW)
            m = d.cm_most_important.sel(channel=ch, cell_index=c).values
            ok = np.isfinite(m)
            iy, ix = np.unravel_index(np.nanargmax(np.abs(m)), m.shape)
            sta_sign = -1 if S.sta.get(c, "OFF") == "OFF" else 1
            m = m / np.nanmax(np.abs(m)) * (sta_sign * np.sign(m[iy, ix]))
            cy, cx = ys[iy], xs[ix]
            ysel = (ys >= cy - HALF) & (ys <= cy + HALF); xsel = (xs >= cx - HALF) & (xs <= cx + HALF)
            crop = m[np.ix_(ysel, xsel)]
            ext = [-HALF, HALF, HALF, -HALF]
            a1, a2, a3, a4 = (axs[row, col * NP + j] for j in range(NP))
            a1.imshow(crop, cmap="coolwarm", vmin=-1, vmax=1, extent=ext, interpolation="nearest")
            a2.imshow(crop, cmap="coolwarm", vmin=-0.15, vmax=0.15, extent=ext, interpolation="nearest")
            r = R.loc[c] if c in R.index else None
            r_c = float(r.r_centre) if r is not None else 70.0
            if c in kcells and c in loc.index and r is not None and np.isfinite(r.get("white_ring_lag", np.nan)):
                K = uniform_filter(STK[kcells.index(c)][leds.index("white")], size=(1, 3, 3))
                li = int(np.argmin(np.abs(LAGS - r.white_ring_lag)))
                y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
                pad = np.pad(K[li], 10, constant_values=np.nan)[y0:y0 + 21, x0:x0 + 21]
                v = np.nanmax(np.abs(pad))
                a3.imshow(pad, cmap="coolwarm", vmin=-v, vmax=v, extent=[-336, 336, 336, -336], interpolation="nearest")
                for rad, ls in ((r_c, "-"), (r_c + 16, "--"), (r_c + 160, "--")):
                    a3.add_patch(plt.Circle((0, 0), rad, fill=False, color="black", ls=ls, lw=0.8))
                a3.set_xlim(-HALF, HALF); a3.set_ylim(HALF, -HALF)
                # 4. time courses: centre disk vs surround ring (mean per block; ring also shown x5)
                Kr = STK[kcells.index(c)][leds.index("white")]
                H, W = Kr.shape[1:]
                yy, xx = np.mgrid[:H, :W]
                rr = np.hypot(yy - y0, xx - x0) * 32
                tc_c = Kr[:, rr <= max(r_c, 32)].mean(1)
                tc_r = Kr[:, (rr > r_c + 16) & (rr <= r_c + 160)].mean(1)
                a4.axis("on")
                a4.axhline(0, color="#bbbbbb", lw=0.6)
                a4.plot(LAGS, tc_c, color="black", lw=1.3, label="centre")
                a4.plot(LAGS, tc_r * 5, color="#b40426", lw=1.3, label="ring x5")
                a4.axvline(r.white_ring_lag, color="#b40426", lw=0.6, ls=":")
                a4.set_xlim(-400, 50); a4.tick_params(labelsize=6)
                a4.spines[["top", "right"]].set_visible(False)
                a4.set_title("centre vs ring (STA)", fontsize=7)
                if k == 0:
                    a4.legend(frameon=False, fontsize=6, loc="lower left")
            for a in (a1, a2, a3):
                a.axis("on"); a.set_xticks([]); a.set_yticks([])
            if not a4.get_lines():
                a4.axis("off")
            a1.add_patch(plt.Circle((0, 0), r_c, fill=False, color="black", lw=0.6))
            cls = r.csteps if r is not None else "?"
            if r is not None and np.isfinite(r.get("white_ring_opp_z", np.nan)):
                surr = (f"surround z {r.white_ring_opp_z:.1f}, ratio {r.white_ratio:.2f}"
                        f"{' (genuine)' if r.white_surround else ' (spillover)' if r.white_spill else ' (n.s.)'}")
            else:
                surr = "surround not measured"
            a1.set_title(f"cell {c}  [{cls}]", loc="left", fontsize=8, fontweight="bold")
            a2.set_title("cm, +-15%", fontsize=7)
            a3.set_title(f"STA at {r.white_ring_lag:.0f} ms" if r is not None and np.isfinite(r.get("white_ring_lag", np.nan))
                         else "STA", fontsize=7)
            a1.text(0, -0.12, surr, transform=a1.transAxes, fontsize=6.5, va="top")
        fig.suptitle(f"03/12/2026 white-noise RFs (QI > 10), cells {pg + 1}-{pg + len(page)} of {len(cells)}: "
                     "cm_most_important (full scale | clipped +-15%) and the white STA at the surround's peak time "
                     "(circle = pipeline centre, dashed = ring) | centre vs ring STA time course (ring x5; ms before spike); coolwarm, OFF = blue", fontsize=10, x=0.01,
                     ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(OUT / f"page_{pg // PER_PAGE + 1:02d}.png", dpi=90)
        plt.close(fig)
        print("page", pg // PER_PAGE + 1, flush=True)


if __name__ == "__main__":
    main()
