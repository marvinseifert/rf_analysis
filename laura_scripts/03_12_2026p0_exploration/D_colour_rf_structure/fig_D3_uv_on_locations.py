"""
Figure D3 - do the UV ON cells cluster in one part of the retina? (03/12/2026 Phase_00)

a  Cone mosaic (START alignment, door view) with every cell that has a 500 nm OFF RF (colour noise sets A-D pooled): amber = UV
   (365 nm) ON only in the ring around the OFF centre (Figure D c), blue = the others
b  Same mosaic with every categorised cell at its white-noise RF centre: purple = strong scf ON to 420 + 365 nm
   (mean of 92 and 230 min > 5 Hz), grey = the others
c  Clustering test: mean distance between cells of a group vs random groups of the same size drawn from the same cells
   (10 000 draws; small p = the group is more clustered than chance); and the group's mean position vs the others
Retinal orientation (dorsal / ventral, nasal / temporal) is not marked: no optic nerve head position is saved for
03/12/2026, so positions are given in the door-view image only.
Reads CACHE: uv_ring.pkl (build_03), categories.pkl (build_02) + the noise_data_v2 files and the START alignment.
"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image

from config import CACHE, GREY, INK, OFF_C, ON_C, ROOT, clean, save
from laura_scripts.Alignment_pipeline import alignment_geometry as geom
from laura_scripts.Alignment_pipeline.alignment_recordings import settings_for

Image.MAX_IMAGE_PIXELS = None
SUB = "D_colour_rf_structure"
UV_C = "#5b2c83"
rng = np.random.default_rng(0)


def classify(z, nullmax):
    th = np.quantile(nullmax, .95)
    i_on, i_off = np.argmax(z), np.argmin(z)
    return z[i_on] > th and (z[i_off] > -th or i_on > i_off)


def cluster_p(xy, group):
    """Mean pairwise distance within the group vs random same-size groups from all cells (one-sided)."""
    def mpd(p):
        d = np.hypot(*(p[:, None, :] - p[None, :, :]).transpose(2, 0, 1))
        return d[np.triu_indices(len(p), 1)].mean()
    obs = mpd(xy[group])
    k = group.sum()
    null = np.array([mpd(xy[rng.choice(len(xy), k, replace=False)]) for _ in range(10000)])
    return obs, null.mean(), (1 + np.sum(null <= obs)) / 10001


def main():
    s = settings_for("03_12_2026_start")
    with contextlib.redirect_stdout(io.StringIO()):
        g = geom.load_alignment_geometry(s["alignment_cache_path"])
    c = np.load(s["alignment_cache_path"])
    Ainv = np.linalg.inv(g.A_image1_to_projected_um)
    M = Ainv @ g.A_raw_rf_to_projected_um @ np.diag([g.rf_scale_factor, g.rf_scale_factor, 1.0])
    hw = int(c["displayed_stim_width_px"]) * g.corrected_stim_um_per_px / 2
    hh = int(c["displayed_stim_height_px"]) * g.corrected_stim_um_per_px / 2
    box = (Ainv @ np.c_[np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh], [-hw, -hh]]), np.ones(5)].T).T[:, :2]
    um_px = np.sqrt(abs(np.linalg.det(g.A_image1_to_projected_um[:2, :2])))
    cones = iio.imread(s["cone_image"])
    cones = cones[..., :3].mean(-1) if cones.ndim == 3 else cones

    def to_cone(px_x, px_y):
        """stimulus pixels (2 um, 1000 x 800, origin top-left) -> cone image pixels"""
        um = np.c_[(np.asarray(px_x) - 500) * 2.0, (np.asarray(px_y) - 400) * 2.0, np.ones(len(px_x))]
        return (M @ um.T).T[:, :2]

    # a: colour-noise cells (500 nm OFF centre)
    U = pd.read_pickle(CACHE / "uv_ring.pkl")
    A = []
    for cell, gg in U.groupby("cell"):
        r = gg[gg.led == "365"].iloc[0]
        A.append(dict(cell=cell, x=r.x, y=r.y, uv=classify(r.gz, r.null_gmax) and not classify(r.dz, r.null_dmax)))
    A = pd.DataFrame(A)
    A[["cx", "cy"]] = to_cone(A.x, A.y)
    # b: categorised cells at their white-noise RF centre
    D = pd.read_pickle(CACHE / "categories.pkl")
    w = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    pad = (w.x.size - 1000) / 2, (w.y.size - 800) / 2
    pos = w.positions.isel(channel=0).sel(cell_index=D.index).values.astype(float)
    B = pd.DataFrame({"cell": D.index, "x": pos[:, 0] - pad[0], "y": pos[:, 1] - pad[1],
                      "uv": (D[[f"on{w_}_{b}" for w_ in (420, 365) for b in (1, 2)]].mean(1) > 5).values})
    B[["cx", "cy"]] = to_cone(B.x, B.y)

    fig = plt.figure(figsize=(20, 8.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, .8])
    D_ = 4
    cs = cones[::D_, ::D_]
    res = {}
    for j, (T, col, lab, title) in enumerate([(A, ON_C, "UV ON beside the OFF centre", "a  Cells with a 500 nm OFF RF (colour noise)"),
                                              (B, UV_C, "scf ON to 420 + 365 nm > 5 Hz", "b  Categorised cells (white-noise RF centres)")]):
        a = fig.add_subplot(gs[0, j])
        a.imshow(cs, cmap="gray", extent=[0, cones.shape[1], cones.shape[0], 0], vmin=np.percentile(cs, 1), vmax=np.percentile(cs, 99.7))
        a.plot(*box.T, color="#f2a600", lw=1.2)
        a.scatter(T.cx[~T.uv], T.cy[~T.uv], s=28, color=OFF_C if j == 0 else GREY, edgecolor="white", lw=.6, label=f"others (n = {(~T.uv).sum()})")
        a.scatter(T.cx[T.uv], T.cy[T.uv], s=70, color=col, edgecolor="white", lw=1, label=f"{lab} (n = {T.uv.sum()})")
        for _, r in T[T.uv].iterrows():
            a.text(r.cx + 25, r.cy, str(int(r.cell)), color="white", fontsize=7.5)
        a.set_xlim(box[:, 0].min() - 300, box[:, 0].max() + 300); a.set_ylim(box[:, 1].max() + 300, box[:, 1].min() - 300)
        a.set_xticks([]); a.set_yticks([]); a.legend(frameon=True, fontsize=8, loc="lower left")
        a.set_title(title + "\nSTART alignment, door view; amber outline = stimulus", fontsize=10)
        xy = T[["cx", "cy"]].values * um_px
        obs, exp, p = cluster_p(xy, T.uv.values)
        d = xy[T.uv.values].mean(0) - xy[~T.uv.values].mean(0)
        res[lab] = (obs, exp, p, d, T.uv.sum(), len(T))
    a = fig.add_subplot(gs[0, 2])
    a.axis("off")
    lines = ["c  Do the UV ON cells cluster?", ""]
    for lab, (obs, exp, p, d, k, n) in res.items():
        lines += [f"{lab} ({k} of {n} cells):",
                  f"   mean distance between them {obs:.0f} um vs {exp:.0f} um for random groups",
                  f"   clustered more than chance: p = {p:.2g}",
                  f"   their mean position vs the others: {d[0]:+.0f} um right, {d[1]:+.0f} um down (image)", ""]
    lines += ["Retinal orientation is not marked (no optic nerve head",
              "position saved for 03/12/2026), so a cluster can't yet be",
              "assigned to dorsal / ventral / temporal retina.",
              "Zebrafish UV-ON circuits are concentrated in the",
              "ventro-temporal 'acute zone' (Zhou et al. 2020)."]
    a.text(0, .95, "\n".join(lines), va="top", fontsize=10, color=INK, family="DejaVu Sans", linespacing=1.5)
    fig.suptitle("Figure D3  03/12/2026: where are the UV ON cells? (colour noise sets A-D pooled)", fontsize=12.5, x=.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, .95])
    save(fig, "fig_D3_uv_on_locations", SUB)
    for lab, v in res.items():
        print(lab, [np.round(x, 3) if not isinstance(x, np.ndarray) else np.round(x) for x in v])


if __name__ == "__main__":
    main()
