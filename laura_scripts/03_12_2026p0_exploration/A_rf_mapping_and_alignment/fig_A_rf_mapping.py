"""
Figure A - RF mapping, alignment and recording integrity (03/12/2026 Phase_00).

a  Stimulus timeline with population firing rate; chip out of the headstage at ~257-259 and ~403-406 min
b  32px white RFs (A+B+C pooled, QI >= 10) on the cone mosaic, START alignment
c  Cell 58, 4px 660 nm noise (A+B+C pooled): covariance map on the cones
d  Cell 58 RMS map with the 50 % RMS outlines of sets B and C (hot spots repeat between independent sets)
e  Number of cells with RFs per noise

Reads CACHE/rate_per_min.npz (build_01) and, if present, CACHE/cell58_4px_maps.npy (made here otherwise).
"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # rf_analysis repo root

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.transforms import Affine2D
from PIL import Image
from polarspike import Overview
from scipy.ndimage import gaussian_filter

from config import BLOCK_MIN, CACHE, EMPTY_HEADSTAGE_MIN, FS, GREY, INK, OFF_C, ROOT, WHITE_32PX, clean, save
from laura_scripts.Alignment_pipeline import alignment_geometry as geom
from laura_scripts.Alignment_pipeline.alignment_recordings import settings_for
from loading.noise_data import load_noise_data

Image.MAX_IMAGE_PIXELS = None
SUB = "A_rf_mapping_and_alignment"
CELL = 58
SETS_4PX = {"A+B+C pooled": ("4px_15Hz_20mins_shuffle_x4_660nm_A_B_C_combined", [20, 22, 23]),
            "set A": ("A_4px_15Hz_20mins_shuffle_x4_660nm_idx_20", [20]),
            "set B": ("B_4px_15Hz_20mins_shuffle_x4_660nm_idx_22", [22]),
            "set C": ("C_4px_15Hz_20mins_shuffle_x4_660nm_idx_23", [23])}


def stimulus_kind(name):
    n = name.lower()
    if "4px" in n and "bar" in n:
        return "bar 660 nm", "#7a1f1f"
    if "4px" in n or "660" in n:
        return "4px noise 660 nm", "#b03a2e"
    if "colour" in n:
        return "32px colour noise", "#2e9e6a"
    if "32px" in n:
        return "32px white noise", "#555555"
    if "ternary" in n or n.strip() == "noise":
        return "other noise", "#aaaaaa"
    if "bar" in n:
        return "white bar", "#bbbbbb"
    if n.strip() in ("scf", "csteps", "chirp"):
        return "scf / csteps / chirp", "#f2a600"
    return "other", "#dddddd"


def alignment():
    """Cone-image transform for the START alignment (stimulus um -> cone px) and the stimulus outline."""
    s = settings_for("03_12_2026_start")
    with contextlib.redirect_stdout(io.StringIO()):
        g = geom.load_alignment_geometry(s["alignment_cache_path"])
    c = np.load(s["alignment_cache_path"])
    Ainv = np.linalg.inv(g.A_image1_to_projected_um)
    M = Ainv @ g.A_raw_rf_to_projected_um @ np.diag([g.rf_scale_factor, g.rf_scale_factor, 1.0])
    hw = int(c["displayed_stim_width_px"]) * g.corrected_stim_um_per_px / 2
    hh = int(c["displayed_stim_height_px"]) * g.corrected_stim_um_per_px / 2
    box = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh], [-hw, -hh]])
    box_c = (Ainv @ np.c_[box, np.ones(5)].T).T[:, :2]
    return s, g, M, box_c, (hw, hh), np.sqrt(abs(np.linalg.det(g.A_image1_to_projected_um[:2, :2])))


def cell58_maps():
    f = CACHE / "cell58_4px_maps.npy"
    if f.exists():
        return np.load(f, allow_pickle=True).item()
    from dim_reduction.covariance import calculate_covariance
    from dim_reduction.rms_error import calculate_rms
    from loading.load_sta import load_and_realign_center
    from location.x_array import x_y_and_scale
    from organize.configs import Collapse_2d_Config, Recording_Config
    from rf_analysis.calculate_quality import quality_on_cells
    rec = Recording_Config(root_path=ROOT)
    for name, (folder, _) in SETS_4PX.items():
        rec.add_pooled_channel(folder_name=folder, name=name, colour="red")
    col = Collapse_2d_Config(recording_config=rec, cut_size_um=x_y_and_scale(800, 800))
    cfg0 = rec.channel_configs["A+B+C pooled"]
    q0 = quality_on_cells(cfg0.root_path, [CELL], cfg0.dt_ms, cfg0.total_sta_len - cfg0.post_spike_bins)
    pos = xr.DataArray(np.array([q0.sel(metrics="center_x").item(), q0.sel(metrics="center_y").item()], float),
                       dims=["metrics"], coords={"metrics": ["center_x", "center_y"]})
    res = {}
    for name, (folder, stims) in SETS_4PX.items():
        cfg = rec.channel_configs[name]
        qi = quality_on_cells(cfg.root_path, [CELL], cfg.dt_ms, cfg.total_sta_len - cfg.post_spike_bins).sel(metrics="quality").item()
        subset, *_ = load_and_realign_center(rec, col, CELL, name, pos)
        n = int(rec.overview.spikes_df.query(f"cell_index=={CELL} & stimulus_index in {stims}")["nr_of_spikes"].sum())
        sta, rms = calculate_rms(subset, n)
        t, h, w = sta.shape
        flat = sta.values.reshape(t, h * w).astype(np.float32)
        cov, _ = calculate_covariance(flat - flat.mean(0, keepdims=True), t)
        xs, ys = subset.coords["x"].values, subset.coords["y"].values
        s = xs[1] - xs[0]
        res[name] = dict(cov=cov.reshape(h, w).T, rms=rms.transpose("y", "x").values,
                         ext=[xs[0] - s / 2, xs[-1] + s / 2, ys[-1] + s / 2, ys[0] - s / 2], X=xs, Y=ys, n=n, qi=qi)
    np.save(f, res, allow_pickle=True)
    return res


def main():
    fig = plt.figure(figsize=(20, 13))
    gs = fig.add_gridspec(2, 4, height_ratios=[.55, 1.6], width_ratios=[1.6, 1, 1, .8])

    # a timeline
    a = fig.add_subplot(gs[0, :])
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    r = np.load(CACHE / "rate_per_min.npz")
    R = r["R"]
    good = R.mean(1) > 0.2
    x = np.arange(R.shape[1]) + .5
    a.plot(x, np.median(R[good], 0), color=INK, lw=1.2)
    a.set_ylabel("median rate (Hz)")
    top = np.median(R[good], 0).max() * 1.1
    seen = {}
    for _, s in st.iterrows():
        lab, col = stimulus_kind(str(s.stimulus_name))
        h = a.axvspan(s.begin_fr / FS / 60, s.end_fr / FS / 60, ymin=.88, ymax=1, color=col, lw=0)
        seen.setdefault(lab, h)
    for t0, t1 in EMPTY_HEADSTAGE_MIN:
        a.axvspan(t0, t1, color=OFF_C, alpha=.25, lw=0)
    a.text(EMPTY_HEADSTAGE_MIN[0][1] + 2, top * .55, "chip out of headstage\n(re-seated; unit identity\nnot guaranteed after)", fontsize=8, color=OFF_C)
    for m in BLOCK_MIN:
        a.annotate("scf/csteps/chirp", (m + 3, top * .86), fontsize=7.5, color=INK, ha="left")
    a.set_ylim(0, top * 1.15)
    a.set_xlim(0, R.shape[1])
    a.set_xlabel("time in recording (min)")
    a.legend(seen.values(), seen.keys(), ncol=8, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.32))
    clean(a)
    a.set_title(f"a  Recording timeline: median firing rate of {good.sum()} cells (> 0.2 Hz overall), 1-min bins", pad=22)

    # b 32px population on cones
    s, g, M, box, (hw, hh), um_px = alignment()
    cones = iio.imread(s["cone_image"])
    cones = cones[..., :3].mean(-1) if cones.ndim == 3 else cones
    ds = load_noise_data(s["path_to_data"], lazy=True)
    q = ds.quality.sel(channel=WHITE_32PX)
    keep = q.cell_index[q >= 10].values
    rfs = ds.cm_most_important.sel(channel=WHITE_32PX, cell_index=keep).load()
    rfs = (rfs / np.abs(rfs).max(dim=["x", "y"])).fillna(0)
    pop = rfs.isel(cell_index=np.abs(rfs).argmax(dim="cell_index")).transpose("y", "x").values
    xx, yy = ds.x.values, ds.y.values
    st_ = xx[1] - xx[0]
    X, Y = np.meshgrid(xx * g.rf_scale_factor, yy * g.rf_scale_factor)
    P = g.A_raw_rf_to_projected_um
    inside = (np.abs(P[0, 0] * X + P[0, 1] * Y + P[0, 2]) <= hw) & (np.abs(P[1, 0] * X + P[1, 1] * Y + P[1, 2]) <= hh)
    pop = np.where(inside & (pop != 0), pop, np.nan)
    a = fig.add_subplot(gs[1, 0])
    D = 4
    cs = cones[::D, ::D]
    a.imshow(cs, cmap="gray", extent=[0, cones.shape[1], cones.shape[0], 0], vmin=np.percentile(cs, 1), vmax=np.percentile(cs, 99.7))
    a.imshow(pop, extent=[xx[0] - st_ / 2, xx[-1] + st_ / 2, yy[-1] + st_ / 2, yy[0] - st_ / 2], origin="upper", cmap="RdBu_r",
             vmin=-1, vmax=1, alpha=.6, interpolation="nearest", transform=Affine2D(M) + a.transData)
    a.plot(*box.T, color="#f2a600", lw=1.5)
    a.set_xlim(box[:, 0].min() - 500, box[:, 0].max() + 500)
    a.set_ylim(box[:, 1].max() + 500, box[:, 1].min() - 500)
    a.set_xticks([]); a.set_yticks([])
    a.set_title(f"b  32px white noise RFs on the cone mosaic ({len(keep)} cells, QI >= 10)\n"
                "START alignment; amber = stimulus area; covariance maps (unsigned), each cell scaled to its max")

    # c, d cell 58 on cones
    res = cell58_maps()
    pooled = res["A+B+C pooled"]
    ctr = (M @ [pooled["X"].mean(), pooled["Y"].mean(), 1])[:2]
    W = 100 / um_px
    x0, x1, y0, y1 = int(ctr[0] - W), int(ctr[0] + W), int(ctr[1] - W), int(ctr[1] + W)
    crop = cones[y0:y1, x0:x1]
    vmin, vmax = np.percentile(crop, 1), np.percentile(crop, 99.7)
    cov = pooled["cov"] / np.abs(pooled["cov"]).max()
    cov = np.clip(cov * np.sign(cov.flat[np.argmax(np.abs(gaussian_filter(cov, 2)))]), 0, None)
    cov = np.where(gaussian_filter(cov, 1) > .15, cov, np.nan)
    rms = pooled["rms"]
    lo, hi = np.percentile(rms, [50, 99.9])
    rmsn = (rms - lo) / (hi - lo)
    XX, YY = np.meshgrid(pooled["X"], pooled["Y"])
    for j, (img, cmap, title) in enumerate([(cov, "Reds", f"c  Cell {CELL}, 4px 660 nm noise: covariance RF on the cones\n"
                                                           f"(A+B+C pooled, QI {pooled['qi']:.0f}; 200 x 200 um, bar 25 um)"),
                                           (np.where(gaussian_filter(rmsn, 1) > .15, rmsn, np.nan), "inferno",
                                            "d  Same cell, RMS map: two hot spots ~20 um apart;\n"
                                            "outlines = 50 % RMS in set B (cyan) and set C (white)")]):
        a = fig.add_subplot(gs[1, 1 + j])
        a.imshow(crop, cmap="gray", extent=[x0, x1, y1, y0], vmin=vmin, vmax=vmax)
        a.imshow(img, extent=pooled["ext"], origin="upper", cmap=cmap, vmin=0, vmax=1, alpha=.8, interpolation="nearest",
                 transform=Affine2D(M) + a.transData)
        if j == 1:
            for name, colr in (("set B", "cyan"), ("set C", "white")):
                rr = res[name]["rms"]
                l2, h2 = np.percentile(rr, [50, 99.9])
                sm = gaussian_filter(((rr - l2) / (h2 - l2)).clip(0), 2)
                a.contour(np.meshgrid(res[name]["X"], res[name]["Y"])[0], np.meshgrid(res[name]["X"], res[name]["Y"])[1], sm / sm.max(),
                          levels=[.5], colors=colr, linewidths=1.5, transform=Affine2D(M) + a.transData)
        a.plot([x0 + .08 * W, x0 + .08 * W + 25 / um_px], [y1 - .08 * W] * 2, "w", lw=3)
        a.set_xlim(x0, x1); a.set_ylim(y1, y0); a.set_xticks([]); a.set_yticks([])
        a.set_title(title)

    # e counts
    a = fig.add_subplot(gs[1, 3])
    qc = xr.open_dataset(ROOT / "noise_analysis_colour_setA_QI10/noise_data_v2.nc").quality.to_pandas()
    names = ["32px white\n(A+B+C)", "colour A\n610 nm", "colour A\n500 nm", "colour A\n420 nm", "colour A\n365 nm", "4px 660 nm\n(real RFs)"]
    vals = [len(keep)] + [int((qc[c] > 10).sum()) for c in qc.columns] + [2]
    cols = ["#555555", "red", "darkcyan", "indigo", "#5b2c83", "#b03a2e"]
    a.barh(range(len(vals))[::-1], vals, color=cols, height=.7)
    for i, v in enumerate(vals):
        a.text(v + 1, len(vals) - 1 - i, str(v), va="center", fontsize=9)
    a.set_yticks(range(len(vals))[::-1]); a.set_yticklabels(names, fontsize=8.5)
    a.set_xlabel("cells with QI > 10")
    clean(a)
    a.set_title("e  Cells with RFs per noise\n(4px: only cells 58 and 282;\nother 4px 'RFs' were false positives)")
    fig.suptitle("Figure A  03/12/2026 Phase_00: RF mapping, alignment and recording integrity", fontsize=13, x=.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, .97])
    save(fig, "fig_A_rf_mapping_and_alignment", SUB)


if __name__ == "__main__":
    main()
