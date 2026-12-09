"""
03/12/2026 opponent cells (9 Dec 2026, Laura): Laura's MAPS and STAs (as plot_chromatic_rfs.py) in my per-cell row layout
with my scf / csteps panels.
One row per cell: two all-OFF cells (283, 282) then the 15 opponent cells (opponency.csv), ordered by the mean pipeline QI
of their colour RFs.
  610 / 500 / 420 / 365 nm  RF pipeline covariance map (cm_most_important, 2 um pixels, coolwarm, sign as stored = arbitrary)
                            with the pipeline centre outline + cutout centre (+) if QI >= 10; 700 um crop; projected frame
  overlay                   all centre outlines + cutout centres (as plot_chromatic_rfs.py)
  RGB |cm|                  additive overlay of |cm| (610 red, 500 green, 420 blue, 365 purple; QI >= 10 only), each from
                            its median to its max (as plot_chromatic_rfs.py rgb_image, + UV)
  spectral kernels          pipeline sta_single_pixel per colour (fraction of spikes on bright, 0.5 = no change; dashed if
                            QI < 10)
  scf 230 min / csteps 232 min  PSTH (100 ms) over raster (fig_opponent_cells_03_12.resp_panel)
Data: noise_analysis_colour_ABCD_QI10/noise_data_v2_spikefix.nc (as plot_chromatic_rfs.py for 03/12).
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/opponent_cells_pipeline_maps.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from polarspike import Overview

REPO = Path("/home/laura/PycharmProjects/rf_analysis")
for p in (REPO, REPO / "laura_scripts" / "03_12_2026p0_exploration", REPO / "laura_scripts" / "regional_on_off"):
    sys.path.insert(0, str(p))
from config import ROOT  # noqa: E402
from fig_opponent_cells_03_12 import CSTEPS, SCF, resp_panel  # noqa: E402
from laura_scripts.Alignment_pipeline.alignment_geometry import stimulus_to_projection_for_recording  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
LABS = ["610", "500", "420", "365"]
CH_C = {"610": "red", "500": "green", "420": "blue", "365": "purple"}
OV = {"610": np.array([1.0, 0, 0]), "500": np.array([0, 1.0, 0]), "420": np.array([0, 0, 1.0]), "365": np.array([0.6, 0, 0.8])}
CROP_UM, MIN_Q = 700.0, 10.0
OFF_CELLS = [283, 282]

# projected frame, exactly as plot_chromatic_rfs.py (--frame projected)
M = np.asarray(stimulus_to_projection_for_recording("03_12_2026")[0])[:2, :2]
SWAP = M[0, 1] != 0
SX, SY = (M[0, 1], M[1, 0]) if SWAP else (M[0, 0], M[1, 1])


def tf_img(a):
    if SWAP:
        a = np.swapaxes(a, 0, 1)
    if SY < 0:
        a = a[::-1]
    if SX < 0:
        a = a[:, ::-1]
    return a


def tf_pt(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return M[0, 0] * x + M[0, 1] * y, M[1, 0] * x + M[1, 1] * y


def tf_ext(ext):
    px, py = tf_pt([ext[0], ext[1], ext[0], ext[1]], [ext[2], ext[2], ext[3], ext[3]])
    return [px.min(), px.max(), py.max(), py.min()]


def main():
    ds = xr.open_dataset(ROOT / "noise_analysis_colour_ABCD_QI10" / "noise_data_v2_spikefix.nc")
    chans = {str(c).split("led_")[1][:3]: c for c in ds.channel.values}
    xs, ys = ds.x.values, ds.y.values
    dx = float(ds.attrs.get("stimulus_pixel_size_um", np.median(np.diff(xs))))
    t_ms = ds.time_max.values.astype(float)
    th = np.deg2rad(ds.degree.values)
    T = pd.read_csv(OUT / "opponency.csv").set_index("cell")
    q = {c: {l: float(np.nan_to_num(ds.quality.sel(cell_index=c, channel=chans[l]))) for l in LABS} for c in ds.cell_index.values}
    mean_q = lambda c: float(np.mean([v for v in q[c].values() if v > MIN_Q] or [0]))
    opp = sorted(T[T.type == "opponent"].index, key=mean_q, reverse=True)
    cells = [(c, f"ALL OFF  (mean colour QI {mean_q(c):.0f})") for c in OFF_CELLS] + \
            [(c, f"{T.combo[c]}  (mean colour QI {mean_q(c):.0f})") for c in opp]
    rec = Overview.Recording.load(ROOT / "overview")

    n = len(cells)
    RH = 2.1
    fig = plt.figure(figsize=(27, RH * n + 2.0))
    gs = fig.add_gridspec(n, 9, width_ratios=[1, 1, 1, 1, 1, 1, 1.8, 2.3, 2.3], wspace=0.3, hspace=0.5, left=0.04,
                          right=0.99, top=1 - 1.6 / (RH * n + 2.0), bottom=0.45 / (RH * n + 2.0))
    for i, (c, lab) in enumerate(cells):
        sel = ds.sel(cell_index=c)
        cm = {l: sel.cm_most_important.sel(channel=chans[l]).values for l in LABS}
        cen = {}
        for l in LABS:
            ok = np.isfinite(cm[l])
            r_, c_ = np.where(ok.any(1))[0], np.where(ok.any(0))[0]
            cen[l] = (xs[c_[0] + len(c_) // 2], ys[r_[0] + len(r_) // 2]) if len(r_) else None
        good = [cen[l] for l in LABS if cen[l] is not None and q[c][l] >= MIN_Q] or [v for v in cen.values() if v]
        cx, cy = np.mean([g[0] for g in good]), np.mean([g[1] for g in good])
        xi = np.where((xs >= cx - CROP_UM / 2) & (xs <= cx + CROP_UM / 2))[0]
        yi = np.where((ys >= cy - CROP_UM / 2) & (ys <= cy + CROP_UM / 2))[0]
        sl = (slice(yi[0], yi[-1] + 1), slice(xi[0], xi[-1] + 1))
        ext = tf_ext([xs[sl[1]][0] - dx / 2, xs[sl[1]][-1] + dx / 2, ys[sl[0]][-1] + dx / 2, ys[sl[0]][0] - dx / 2])
        ov = np.zeros((yi.size, xi.size, 3))
        lines = {}
        for j, l in enumerate(LABS):
            a = fig.add_subplot(gs[i, j])
            a.set_xticks([]); a.set_yticks([])
            m = cm[l][sl]
            if np.isfinite(m).any():
                v = np.nanmax(np.abs(m))
                cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("white")
                a.imshow(tf_img(m), extent=ext, cmap=cmap, vmin=-v, vmax=v, interpolation="nearest")
                if q[c][l] >= MIN_Q and cen[l] is not None:
                    r = ds.center_outline_um.sel(cell_index=c, channel=chans[l]).values
                    if np.any(r > 0):
                        x, y = cen[l][0] + r * np.cos(th), cen[l][1] + r * np.sin(th)
                        lines[l] = tf_pt(np.append(x, x[0]), np.append(y, y[0]))
                        a.plot(*lines[l], color=CH_C[l], lw=1.3)
                    a.plot(*tf_pt(*cen[l]), "+", color=CH_C[l], ms=6)
                    base, top = np.nanmedian(np.abs(cm[l])), np.nanmax(np.abs(m))
                    ov += np.nan_to_num(np.clip((np.abs(m) - base) / (top - base + 1e-12), 0, 1))[..., None] * OV[l]
            else:
                a.text(0.5, 0.5, "no map", transform=a.transAxes, ha="center", fontsize=7)
            a.set_xlim(ext[:2]); a.set_ylim(ext[2], ext[3])
            a.set_title(f"{l} nm (QI {q[c][l]:.0f})", fontsize=7.5, pad=2,
                        color=CH_C[l] if q[c][l] >= MIN_Q else "#999999")
            if j == 0:
                a.set_ylabel(f"cell {c}", fontsize=10, fontweight="bold")
        a = fig.add_subplot(gs[i, 4])                     # outline overlay, as plot_chromatic_rfs.py
        for l in LABS:
            if l in lines:
                a.plot(*lines[l], color=CH_C[l], lw=1.2)
                a.plot(*tf_pt(*cen[l]), "+", color=CH_C[l], ms=6)
        a.set_xlim(ext[:2]); a.set_ylim(ext[2], ext[3]); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title("overlay", fontsize=7.5, pad=2)
        a = fig.add_subplot(gs[i, 5])
        a.imshow(tf_img(np.clip(ov, 0, 1)), extent=ext, interpolation="nearest")
        a.set_xlim(ext[:2]); a.set_ylim(ext[2], ext[3]); a.set_xticks([]); a.set_yticks([])
        a.set_title("RGB |cm| (610 R, 500 G,\n420 B, 365 purple)", fontsize=7, pad=2)
        a = fig.add_subplot(gs[i, 6])
        for l in LABS:
            k = sel.sta_single_pixel.sel(channel=chans[l]).values
            if np.isfinite(k).any():
                a.plot(t_ms, k, color=CH_C[l], lw=1.1, ls="-" if q[c][l] >= MIN_Q else "--", label=f"{l}")
        a.axvline(0, color="0.7", lw=0.6); a.axhline(0.5, color="0.7", lw=0.6)
        a.tick_params(labelsize=6.5); a.spines[["top", "right"]].set_visible(False)
        a.set_title(lab, fontsize=8.5, fontweight="bold", loc="left")
        a.set_ylabel("STA", fontsize=7)
        if i == n - 1:
            a.set_xlabel("time (ms)", fontsize=8)
        if i == 0:
            a.legend(frameon=False, fontsize=6.5, ncol=4, loc="lower left")
        resp_panel(fig, gs[i, 7], rec, c, *SCF, "scf, 230 min (PSTH + raster, repeats 2-5)", i == 0, i == n - 1)
        resp_panel(fig, gs[i, 8], rec, c, *CSTEPS, "csteps, 232 min (PSTH + raster, 3 repeats)", i == 0, i == n - 1)
    fig.suptitle("03/12/2026: two all-OFF cells (top) and the 15 chromatic-opponent cells, ordered by mean colour QI. Maps: RF "
                 "pipeline covariance maps (2 µm pixels, sign arbitrary) with centre outlines (QI >= 10), 700 µm, projected "
                 "frame;\noutline overlay; RGB |cm| overlay; spectral kernels = pipeline sta_single_pixel (0.5 = no change, above = ON, "
                 "dashed = QI < 10); scf 230 min and csteps 232 min (PSTH over raster)", x=0.01, ha="left", fontsize=10.5)
    fig.savefig(OUT / "opponent_cells_pipeline_maps.png", dpi=85)
    print("saved", [c for c, _ in cells])


if __name__ == "__main__":
    main()
