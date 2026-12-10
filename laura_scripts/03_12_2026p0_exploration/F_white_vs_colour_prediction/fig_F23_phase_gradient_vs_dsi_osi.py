"""
F23 (10 Dec 2026, Laura): moving-bar direction / orientation selectivity of 03/12 cells vs the white-noise RF phase gradient.

1 Moving-bar features (white bar, stim 3; 8 directions x 10 repeats x 374 frames at 60 Hz - frames per direction taken
  from the triggers, NOT the pipeline default of 300) with the fff pipeline's
  extract_moving_bar_features.calculate_moving_bar_features (peak-vs-opposite DSI, orientation-vector OSI). Saved to
  Box 03_12_2026p0_exploration/moving_bar_features_03_12_2026.csv and to chromatic_RFs/spatial_offsets/ (the cache
  plot_chromatic_rfs.py reads for its DSI / OSI titles). Skipped if the csv exists (--recompute to redo).
2 Phase gradient + coherence per cell: the phase_analysis plots in
  /mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00/32px_15Hz_20mins_shuffle_x4_A_B_C_combined/phase_analysis/
  (made elsewhere, by code not in this repo) only exist as PNGs, so the values are READ FROM THE PLOT TITLES with
  tesseract OCR ("gradient = X deg/um (coherence=Y)"; checked against the printed values) ->
  phase_gradient_values_from_plots_03_12_2026.csv.
Cells: responsive to the bar (peak >= 10 Hz, >= 100 spikes) with a white RF (pipeline QI; > 10 for the scatter, > 20 for
the panels). 'Edge' = white RF centre (pipeline position) < 100 um from the stimulus edge (stimulus x -1000..998,
y -800..798 um: kernel 1000 x 800 px placed with a 200 px border on the 1400 x 1200 px canvas).
Figures (Box 03_12_2026p0_exploration/):
  phase_gradient_vs_DSI_OSI.png             gradient vs DSI and vs OSI (filled = RF inside, open = at the edge)
  phase_gradient_top_bottom_DSI_OSI.png     right-hand panels of the phase_gradient plots for the top / bottom 10 DSI
                                            and OSI cells (white QI > 20, edge cells excluded)
  moving_bar_phase_<top|bottom>_5_<DSI|OSI>.png   per cell (top / bottom 5, same selection): moving-bar polar plot
                                            (response per direction, Hz; direction convention of the DSI code: up = 0 deg,
                                            clockwise; arrow = preferred direction) | phase overview | phase gradient plot.
                                            NOTE: the phase plots are in stimulus coordinates, the bar directions in the
                                            projected frame - do not compare their angles directly. A raster column
                                            (10 repeats per direction, same spike split as the DSI code) sits between
                                            the polar plot and the phase plots.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "laura_scripts" / "Seaborn" / "fff_feature_pipeline"))
sys.path.insert(0, str(REPO))

REC = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
PHASE = REC / "32px_15Hz_20mins_shuffle_x4_A_B_C_combined" / "phase_analysis"
BOX = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis")
OUT = BOX / "03_12_2026p0_exploration"
MB_CSV = OUT / "moving_bar_features_03_12_2026.csv"
EDGE_UM = 100


def moving_bar():
    if MB_CSV.exists() and "--recompute" not in sys.argv:
        return pd.read_csv(MB_CSV)
    from extract_moving_bar_features import calculate_moving_bar_features
    mb = calculate_moving_bar_features(REC / "overview", 3, frames_per_direction=frames_per_direction())
    for p in (MB_CSV, BOX / "chromatic_RFs" / "spatial_offsets" / "moving_bar_features_03_12_2026.csv"):
        mb.to_csv(p, index=False)
    return mb


def frames_per_direction(n_rep=10, n_dir=8):
    """frames per direction from the triggers (03/12 moving_bar_1000x800: 29920 triggers = 10 x 8 x 374). The fff
    pipeline's default (300) is only right for the older bar files - with 300 the spikes land in the wrong directions."""
    from polarspike import Overview
    row = Overview.Recording.load(REC / "overview").stimulus_df.query("stimulus_index==3").iloc[0]
    n = len(row.trigger_fr_relative)
    fpd = n / (n_rep * n_dir)
    assert abs(fpd - round(fpd)) < 1e-6, f"{n} triggers are not {n_rep} x {n_dir} x whole frames"
    return int(round(fpd))


def gradients(tmp="/tmp/_phase_title.png"):
    rows = []
    for f in sorted(os.listdir(PHASE)):
        m = re.match(r"cell_(\d+)_phase_gradient\.png", f)
        if not m:
            continue
        im = Image.open(PHASE / f); w, _ = im.size
        t = im.crop((int(w * 0.5), 0, w, 30)).convert("L"); t = t.resize((t.width * 4, t.height * 4), Image.LANCZOS)
        t.save(tmp)
        txt = subprocess.run(["tesseract", tmp, "-", "--psm", "7"], capture_output=True, text=True).stdout
        g = re.search(r"gradient\s*=\s*([-\d.]+)", txt); co = re.search(r"coherence\s*=\s*([-\d.]+)", txt)
        rows.append(dict(cell=int(m.group(1)), gradient=float(g.group(1)) if g else np.nan,
                         coherence=float(co.group(1)) if co else np.nan, ocr=txt.strip()))
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "phase_gradient_values_from_plots_03_12_2026.csv", index=False)
    return G


def main():
    mb = moving_bar().set_index("cell_index")
    rc = [c for c in mb.columns if c.startswith("moving_bar_response_")]
    mb["peak"] = mb[rc].max(1)
    w = xr.open_dataset(REC / "noise_analysis_32px_white_QI10" / "noise_data_v2.nc")
    xs, ys = w.x.values, w.y.values
    x0, x1, y0, y1 = xs[200], xs[1199], ys[200], ys[999]
    q = pd.Series(np.nan_to_num(w.quality.isel(channel=0).values), index=w.cell_index.values)

    def edge(c):
        if c not in w.cell_index.values:
            return np.nan
        px, py = w.positions.sel(cell_index=c).isel(channel=0).values
        cx, cy = xs[int(px)], ys[int(py)]
        return min(cx - x0, x1 - cx, cy - y0, y1 - cy)

    G = gradients().join(mb[["moving_bar_DSI", "moving_bar_OSI", "peak", "moving_bar_n_spikes"]], on="cell")
    G["white_QI"] = G.cell.map(q)
    G["edge_um"] = [edge(c) for c in G.cell]
    A = G[(G.white_QI > 10) & (G.peak >= 10) & (G.moving_bar_n_spikes >= 100) & G.gradient.notna()]
    print(f"{len(G)} phase plots read ({G.gradient.isna().sum()} failed); {len(A)} cells for the scatter")

    # gradient vs DSI / OSI (edge cells open)
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for a, (k, lab, col) in zip(axs, (("moving_bar_DSI", "DSI", "#b2182b"), ("moving_bar_OSI", "OSI", "#2166ac"))):
        inn, out = A[A.edge_um >= EDGE_UM], A[A.edge_um < EDGE_UM]
        sc = a.scatter(inn.gradient, inn[k], c=inn.coherence, cmap="viridis", vmin=0, vmax=1, s=32, edgecolor="k",
                       lw=0.4, label=f"RF inside the stimulus (n = {len(inn)})")
        a.scatter(out.gradient, out[k], facecolors="none", edgecolors="#888888", s=32,
                  label=f"RF at the stimulus edge (n = {len(out)})")
        r1, r2 = stats.spearmanr(inn.gradient, inn[k]), stats.spearmanr(A.gradient, A[k])
        a.set_xlabel("phase gradient (°/µm, from the phase_gradient plots)"); a.set_ylabel(f"moving-bar {lab}")
        a.set_title(f"{lab} vs phase gradient\ninside: rho = {r1[0]:.2f}, p = {r1[1]:.2g};  all: rho = {r2[0]:.2f}, "
                    f"p = {r2[1]:.2g}", loc="left", fontsize=10.5, color=col)
        a.legend(frameon=False, fontsize=8.5, loc="upper right")
        a.spines[["top", "right"]].set_visible(False)
    cb = fig.colorbar(sc, ax=axs, shrink=0.8); cb.set_label("coherence (from the plot title)")
    fig.suptitle("03/12/2026: phase gradient (white noise RF) vs moving-bar DSI / OSI (white RF QI > 10, responsive to "
                 "the bar; open = RF centre < 100 µm from the stimulus edge)", x=0.01, ha="left", fontsize=11)
    fig.savefig(OUT / "phase_gradient_vs_DSI_OSI.png", dpi=105, bbox_inches="tight")
    plt.close(fig)

    # top / bottom 10 panels (white QI > 20, no edge cells)
    K = G[(G.white_QI > 20) & (G.peak >= 10) & (G.moving_bar_n_spikes >= 100) & (G.edge_um >= EDGE_UM)].set_index("cell")
    lists = [("top 10 DSI", K.sort_values("moving_bar_DSI", ascending=False).index[:10], "#b2182b"),
             ("bottom 10 DSI", K.sort_values("moving_bar_DSI").index[:10], "#888888"),
             ("top 10 OSI", K.sort_values("moving_bar_OSI", ascending=False).index[:10], "#2166ac"),
             ("bottom 10 OSI", K.sort_values("moving_bar_OSI").index[:10], "#888888")]
    fig, axs = plt.subplots(8, 5, figsize=(30, 40), gridspec_kw=dict(wspace=0.03, hspace=0.2, left=0.045, right=0.995,
                                                                       top=0.955, bottom=0.005))
    for g, (lab, cells, col) in enumerate(lists):
        print(lab, list(cells))
        for k, c in enumerate(cells):
            a = axs[2 * g + k // 5, k % 5]
            im = Image.open(PHASE / f"cell_{c}_phase_gradient.png"); W, H = im.size
            a.imshow(im.crop((int(W * 0.49), 0, W, H)), interpolation="lanczos"); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_color(col); s.set_linewidth(2.5)
            r = K.loc[c]
            a.set_title(f"#{k + 1}  cell {c}:  DSI {r.moving_bar_DSI:.2f},  OSI {r.moving_bar_OSI:.2f},  peak {r.peak:.0f} Hz",
                        fontsize=14)
            if k % 5 == 0:
                a.set_ylabel(lab + ("" if k == 0 else " (6-10)"), fontsize=17, fontweight="bold", color=col)
    fig.suptitle("03/12/2026: phase along the gradient axis (right-hand panel of each cell's phase_gradient.png, 32px "
                 "white noise A+B+C) for the moving-bar top / bottom 10 DSI and OSI cells\n(responsive to the bar, white "
                 "RF QI > 20, RF centre >= 100 µm from the stimulus edge)", x=0.01, ha="left", fontsize=17)
    fig.savefig(OUT / "phase_gradient_top_bottom_DSI_OSI.png", dpi=70)
    plt.close(fig)

    # per group: moving-bar polar plot + phase overview + phase gradient, top / bottom 5
    from laura_scripts.Alignment_pipeline.alignment_geometry import moving_bar_direction_names, moving_bar_directions_deg
    names = list(moving_bar_direction_names(REC / "overview"))
    degs = np.asarray(moving_bar_directions_deg(np.array(names)), float)
    order = np.argsort(degs)
    # rasters: same spike split as the DSI code (fff pipeline), 374 frames per direction
    from extract_moving_bar_features import MovingBarFeatureConfig, split_moving_bar_spikes
    from fff_common import get_cell_stimulus_spikes
    from loading.polarspike_triggers import pad_to_repeats
    from polarspike import Overview
    recording = Overview.Recording.load(REC / "overview")
    pad_to_repeats(recording, 3, 10)
    fpd = frames_per_direction()
    cfg = MovingBarFeatureConfig(stimulus_index=3, frames_per_direction=fpd, direction_names=np.array(names),
                                 directions_deg=degs)
    dur = fpd / 60
    for (lab, cells, col), tag in zip(lists, ("top_5_DSI", "bottom_5_DSI", "top_5_OSI", "bottom_5_OSI")):
        cells = list(cells[:5])
        RH = 6.2
        fig = plt.figure(figsize=(30, RH * len(cells) + 2.2))
        fig.set_size_inches(36, fig.get_size_inches()[1])
        gs = fig.add_gridspec(len(cells), 4, width_ratios=[1, 1.15, 3.1, 2.3], wspace=0.08, hspace=0.42, left=0.025,
                              right=0.995, top=1 - 2.3 / (RH * len(cells) + 2.2), bottom=0.01)
        for i, c in enumerate(cells):
            r = K.loc[c]
            resp = np.array([mb.loc[c, f"moving_bar_response_{n.replace('-', '_')}"] for n in names])
            a = fig.add_subplot(gs[i, 0], projection="polar")
            th = np.radians(np.r_[degs[order], degs[order][0]])
            a.plot(th, np.r_[resp[order], resp[order][0]], "-o", color=col, lw=2, ms=4)
            a.fill(th, np.r_[resp[order], resp[order][0]], color=col, alpha=0.15)
            a.set_theta_zero_location("N"); a.set_theta_direction(-1)        # up = 0, clockwise (as the DSI code)
            a.set_thetagrids([0, 90, 180, 270], ["up", "right", "down", "left"], fontsize=9)
            pd_ = np.radians(mb.loc[c, "moving_bar_preferred_direction_deg"])
            a.annotate("", xy=(pd_, resp.max()), xytext=(0, 0),
                       arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5, shrinkA=0, shrinkB=0))
            a.tick_params(labelsize=8)
            a.set_title(f"cell {c}:  DSI {r.moving_bar_DSI:.2f},  OSI {r.moving_bar_OSI:.2f},  peak {r.peak:.0f} Hz",
                        fontsize=14, color=col, fontweight="bold", pad=22, loc="left")
            # raster: directions in angle order (up, up-right, ... clockwise), 10 repeats each
            a = fig.add_subplot(gs[i, 1])
            ras = split_moving_bar_spikes(get_cell_stimulus_spikes(recording, int(c), 3), cfg)["raster_by_direction"]
            for di, k in enumerate(order):
                for rr, x in enumerate(ras[names[k]]):
                    y = di * 11 + rr
                    a.vlines(x, y, y + 0.85, color="black", lw=0.5)
                a.axhline(di * 11 - 0.5, color="#dddddd", lw=0.6)
            a.set_yticks([di * 11 + 4.5 for di in range(len(order))], [names[k] for k in order], fontsize=9)
            a.set_ylim(len(order) * 11 - 0.5, -0.5); a.set_xlim(0, dur)
            a.set_xlabel("time in sweep (s)", fontsize=9); a.tick_params(axis="x", labelsize=8)
            a.spines[["top", "right"]].set_visible(False)
            a.set_title("raster (10 repeats per direction)", fontsize=10, pad=6)
            for j, (fname, crop) in enumerate(((f"cell_{c}_overview.png", (0, 0.1, 1, 1)),
                                               (f"cell_{c}_phase_gradient.png", (0, 0, 1, 1)))):
                a = fig.add_subplot(gs[i, 2 + j])
                im = Image.open(PHASE / fname); W, H = im.size
                a.imshow(im.crop((int(W * crop[0]), int(H * crop[1]), int(W * crop[2]), int(H * crop[3]))),
                         interpolation="lanczos")
                a.axis("off")
        fig.suptitle(f"03/12/2026: {lab.replace('10', '5')} cells (responsive to the bar, white RF QI > 20, not at the "
                     "stimulus edge): moving-bar responses per direction (left; arrow = preferred direction) | moving-bar "
                     "raster | phase overview | phase gradient\n(phase plots in stimulus coordinates, bar directions in the projected "
                     "frame - compare their angles only after converting)", x=0.01, ha="left", fontsize=15)
        fig.savefig(OUT / f"moving_bar_phase_{tag}.png", dpi=65)
        plt.close(fig)
        print("saved", tag, cells)
    print("saved")


if __name__ == "__main__":
    main()
