"""
13/08/2026 blue-cone ablation (stage 1): per-cell white-noise RF structure, drawn the same way as the white column of
fig_ring_structure_03_12.py (15 Dec 2026, Laura).

Two recordings with white noise RFs (32px_20Hz_20mins_shuffle_x4, 800 x 800 px window, stim idx 4):
  Phase_00  first fish  (white x2 repeats)
  Phase_02  second fish (white x3; Phase_01 was the same fish but stopped after 1 h, its noise was never analysed)
Cells are sorted separately per phase, so cell numbers are NOT the same cell between phases.

Per cell, one row of four panels:
  1-2  OFF-peak and ON-peak RF maps: STA averaged over +-10 ms around the time of the strongest negative / positive
       16 um annulus value within 480 um (-300..-30 ms), each on its own colour scale; rings at 48 / 112 / 240 / 480 um;
       + = pipeline centre (= map centre).
  3    radius x time: STA averaged in 16 um rings around the centre, -500..+50 ms; dotted lines = the two peak times.
  4    ring time courses (0-48, 48-112, 112-240, 240-480 um), each normalised to its own largest |value|.
Plus one overview sheet per phase (OFF-peak map, ON-peak map and radius x time of every cell, sorted by QI).
Kernels: raw kernel.npy (2 um px, 10 ms bins, -800..+190 ms), per spike, 8 x 8 px = 16 um blocks, z-scored by the SD
of all blocks at -800..-500 ms (identical to 03/12). Cells: pipeline QI > 20 (noise_analysis_QI10/noise_data_v2.nc).

Run:  python fig_ring_structure_13_08.py build      (reads kernels, cache per phase)
      python fig_ring_structure_13_08.py figures
Cache: <phase>/exploration_cache/ring_structure_blocks_white.npz
Figures: Box Figures/cone_ablation_exploration/blue_cone_ablation/13_08_2026_white_ring_structure/ (overview_<phase>_page<n>.png + <phase>/cell_<n>.png)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_ring_structure_03_12 import (BASE, BLOCK, CMAP, DT, HALF_PX, LAGS, NB, R_EDGES, RING_C, RINGS,  # noqa: E402
                                      SHOW, peak_maps, radius_map, read_blocks, ring_courses)

REC = Path("/mnt/mea_nas/Laura/zebrafish_13_08_2026")
PHASES = {"Phase_00": "first fish", "Phase_02": "second fish"}
QI_MIN = 20                    # Laura 15 Dec: only QI > 20 cells (03/12 used 10)
STIM = "32px_20Hz_20mins_shuffle_x4"
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/cone_ablation_exploration/blue_cone_ablation/13_08_2026_white_ring_structure")


# other recordings read the same way (wild-type / knockout comparison, 15 Dec):
# key -> (phase folder, nc channel name, kernel folder, nc folder, kernel pixel size um)
NAS = Path("/mnt/mea_nas/Laura")
SOURCES = {
    "Phase_00": (REC / "Phase_00", STIM, f"{STIM}_idx_4", "noise_analysis_QI10", 2.0),
    "Phase_02": (REC / "Phase_02", STIM, f"{STIM}_idx_4", "noise_analysis_QI10", 2.0),
    "14_08_Phase_00": (NAS / "zebrafish_14_08_2026/Phase_00", "32px_15Hz_20mins_shuffle_x4",
                       "32px_15Hz_20mins_shuffle_x4_idx_6", "noise_analysis_QI10", 2.0),
    "15_01_Phase_00": (NAS / "zebrafish_15_01_2026/Phase_00", "12px_20Hz_shuffle",          # no 32px; 12 px x 5 um = 60 um
                       "12px_20Hz_shuffle_white_idx_16", "noise_analysis_QI10", 5.0),
    "22_07_Phase_01": (NAS / "zebrafish_22_07_2026/Phase_01", "32px_15Hz_20mins_shuffle_x4",
                       "32px_15Hz_20mins_shuffle_x4_idx_14", "noise_analysis_QI10", 2.0),
    "22_10_Phase_00": (NAS / "zebrafish_22_10_2026/Phase_00", "32px_15Hz_20mins_shuffle_x4",  # red-cone KO, 1024 x 800
                       "32px_15Hz_20mins_shuffle_x4_idx_4", "noise_analysis", 2.0),
}


def paths(phase):
    root, _, folder, ncdir, _ = SOURCES[phase]
    return root / ncdir / "noise_data_v2.nc", root / folder, root / "exploration_cache" / "ring_structure_blocks_white.npz"


def cell_table(phase):
    """{cell: qi, kx, ky} with kx / ky = pipeline centre in kernel pixels (canvas border removed per axis)."""
    nc, kdir, _ = paths(phase)
    stim = SOURCES[phase][1]
    d = xr.open_dataset(nc)
    first = next(kdir.glob("cell_*/kernel.npy"))
    _, H, W = np.load(first, mmap_mode="r").shape
    # the pipeline pads both axes by the same border (set by the longer side); a non-square window leaves the rest of the
    # square canvas below / right of it (checked on 22/10, 1024 x 800: border 150 in x AND y)
    bx = by = (d.sizes["x"] - max(H, W)) // 2
    out = {}
    for cell in d.cell_index.values:
        q = float(d.quality.sel(cell_index=cell, channel=stim))
        if not q > QI_MIN:
            continue
        p = d.positions.sel(cell_index=cell, channel=stim)
        out[int(cell)] = dict(qi=q, kx=int(p.sel(pos_dim="x")) - bx, ky=int(p.sel(pos_dim="y")) - by)
    return out


def read_blocks_any(kernel_path, cx, cy, px_um):
    """read_blocks for any kernel pixel size: 2 um kernels go straight through; others are cropped (+-504 um),
    resampled to a 2 um grid (nearest neighbour) and then averaged in the same 16 um blocks."""
    if px_um == 2.0:
        return read_blocks(kernel_path, cx, cy)[0]
    from scipy.ndimage import zoom
    k = np.load(kernel_path, mmap_mode="r")
    T, H, W = k.shape
    n = float(np.asarray(k[0], dtype=np.float64).mean()) / 0.5
    half = int(np.ceil(HALF_PX * 2.0 / px_um)) + 1
    crop = np.full((T, 2 * half, 2 * half), np.nan, np.float32)
    y0, x0 = cy - half, cx - half
    ys, xs, ye, xe = max(y0, 0), max(x0, 0), min(y0 + 2 * half, H), min(x0 + 2 * half, W)
    crop[:, ys - y0:ye - y0, xs - x0:xe - x0] = np.asarray(k[:, ys:ye, xs:xe], dtype=np.float32) / n - 0.5
    f = px_um / 2.0
    up = zoom(np.nan_to_num(crop, nan=np.nan), (1, f, f), order=0, mode="nearest")
    c = up.shape[1] // 2
    up = up[:, c - HALF_PX:c + HALF_PX, c - HALF_PX:c + HALF_PX]
    b = up.reshape(T, NB, BLOCK, NB, BLOCK)
    with np.errstate(invalid="ignore"):
        blocks = np.nanmean(b, axis=(2, 4))
    return (blocks / np.nanstd(blocks[BASE])).astype(np.float32)


def build(phases=PHASES):
    for phase in phases:
        _, kdir, cache = paths(phase)
        cells = cell_table(phase)
        store = dict(np.load(cache)) if cache.exists() else {}
        n_new, miss = 0, 0
        for cell, info in cells.items():
            if str(cell) in store:
                continue
            kp = kdir / f"cell_{cell}" / "kernel.npy"
            if not kp.exists():
                miss += 1
                continue
            store[str(cell)] = read_blocks_any(kp, info["kx"], info["ky"], SOURCES[phase][4])
            n_new += 1
        # sanity: the pipeline centre should sit on the strongest block of the peak map
        offs = []
        rr = radius_map()
        for cell in cells:
            if str(cell) in store:
                off_m, _, on_m, _, _ = peak_maps(store[str(cell)], rr)
                m = off_m if np.nanmax(np.abs(off_m)) >= np.nanmax(np.abs(on_m)) else on_m
                iy, ix = np.unravel_index(np.nanargmax(np.abs(m)), m.shape)
                offs.append(np.hypot(iy - NB // 2, ix - NB // 2) * 16)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **store)
        print(f"{phase}: {len(cells)} cells QI>{QI_MIN}, read {n_new}, missing kernels {miss}; "
              f"peak-to-centre distance median {np.median(offs):.0f} um (90th pct {np.percentile(offs, 90):.0f})")


def draw_map(a, m, title, ext):
    v = np.nanmax(np.abs(m))
    a.imshow(m, cmap=CMAP, vmin=-v, vmax=v, extent=[-ext, ext, ext, -ext], interpolation="nearest")
    for (lo, hi), col in zip(RINGS, RING_C):
        a.add_patch(plt.Circle((0, 0), hi, fill=False, color=col, lw=1.0))
    a.plot(0, 0, "+", color="k", ms=8, mew=1.3)
    a.set_title(title, fontsize=9)


def draw_radius_time(a, z, rr, off_ms, on_ms, t):
    rt = ring_courses(z, rr, list(zip(R_EDGES[:-1], R_EDGES[1:])))[:, SHOW]
    v = np.nanmax(np.abs(rt))
    a.imshow(rt, cmap=CMAP, vmin=-v, vmax=v, aspect="auto", origin="lower",
             extent=[t[0] - DT / 2, t[-1] + DT / 2, 0, R_EDGES[-1]], interpolation="nearest")
    for (lo, hi), col in zip(RINGS[:-1], RING_C):
        a.axhline(hi, color=col, ls="--", lw=0.9)
    for ms, col in ((off_ms, "#08306b"), (on_ms, "#99000d")):
        a.axvline(ms, color=col, ls=":", lw=1.2)


def cell_figure(phase, cell, info, z, out):
    rr = radius_map()
    ext = 16 * NB / 2
    t = LAGS[SHOW]
    off_m, off_ms, on_m, on_ms, ratio = peak_maps(z, rr)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 1.25, 1.25]))
    draw_map(ax[0], off_m, f"OFF peak {off_ms:.0f} ms", ext)
    draw_map(ax[1], on_m, f"ON peak {on_ms:.0f} ms  ({ratio:.2f} x OFF)", ext)
    for a in ax[:2]:
        a.set_xlabel("um")
    draw_radius_time(ax[2], z, rr, off_ms, on_ms, t)
    ax[2].set_xlabel("time rel. spike (ms)")
    ax[2].set_ylabel("radius (um)")
    ax[2].set_title("radius x time (dotted = peak times)", fontsize=9)
    for (lo, hi), col, y in zip(RINGS, RING_C, ring_courses(z, rr, RINGS)):
        y = y[SHOW]
        ax[3].plot(t, y / np.nanmax(np.abs(y)), color=col, lw=1.4, label=f"{lo}-{hi} um")
    ax[3].axhline(0, color="k", lw=0.6)
    ax[3].set_ylim(-1.1, 1.1)
    ax[3].set_xlabel("time rel. spike (ms)")
    ax[3].set_ylabel("annulus STA (norm.)")
    ax[3].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"13/08/2026 {phase} ({PHASES[phase]}, blue-cone ablation) cell {cell}, white noise QI {info['qi']:.0f}.  "
                 "Blue = OFF, red = ON.  + = pipeline centre", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / f"cell_{cell}.png", dpi=110)
    plt.close(fig)


def overview(phase, cells, store, out, per_page=20):
    """Overview sheets, 20 cells per page (2 cells per row: OFF map, ON map, radius x time), sorted by QI."""
    rr = radius_map()
    ext = 16 * NB / 2
    t = LAGS[SHOW]
    order = sorted((c for c in cells if str(c) in store), key=lambda c: -cells[c]["qi"])
    pages = [order[i:i + per_page] for i in range(0, len(order), per_page)]
    for pg, chunk in enumerate(pages, 1):
        nrow = int(np.ceil(per_page / 2))
        fig, ax = plt.subplots(nrow, 6, figsize=(15, 2.4 * nrow + 0.8), gridspec_kw=dict(width_ratios=[1, 1, 1.5] * 2))
        for a in ax.ravel():
            a.set_xticks([]); a.set_yticks([])
        for i, cell in enumerate(chunk):
            z = store[str(cell)]
            off_m, off_ms, on_m, on_ms, ratio = peak_maps(z, rr)
            a0, a1, a2 = ax[i // 2, 3 * (i % 2):3 * (i % 2) + 3]
            draw_map(a0, off_m, f"cell {cell}  QI {cells[cell]['qi']:.0f}\nOFF peak {off_ms:.0f} ms", ext)
            draw_map(a1, on_m, f"ON peak {on_ms:.0f} ms\n({ratio:.2f} x OFF)", ext)
            draw_radius_time(a2, z, rr, off_ms, on_ms, t)
            a2.set_title("radius (0-480 um, up)\nx time (-500..+50 ms)", fontsize=8)
        for j in range(len(chunk), 2 * nrow):
            for a in ax[j // 2, 3 * (j % 2):3 * (j % 2) + 3]:
                a.axis("off")
        fig.suptitle(f"13/08/2026 {phase} ({PHASES[phase]}, blue-cone ablation): white-noise RFs with QI > {QI_MIN}, sorted by QI "
                     f"(page {pg}/{len(pages)})\nMaps +-{ext:.0f} um, rings at 48 / 112 / 240 / 480 um, + = pipeline centre.  "
                     "Blue = OFF, red = ON; each map on its own colour scale", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 1 - 0.9 / (2.4 * nrow + 0.8)])
        fig.savefig(out / f"overview_{phase}_page{pg}.png", dpi=100)
        plt.close(fig)


def figures():
    for phase in PHASES:
        _, _, cache = paths(phase)
        cells = cell_table(phase)
        store = dict(np.load(cache))
        out = OUT / phase
        out.mkdir(parents=True, exist_ok=True)
        for cell, info in cells.items():
            if str(cell) in store:
                cell_figure(phase, cell, info, store[str(cell)], out)
        overview(phase, cells, store, OUT)
        print(f"{phase}: {len(cells)} cell figures + overview -> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "figures"):
        sys.exit(__doc__)
    if sys.argv[1] == "build":
        build(sys.argv[2:] or PHASES)          # e.g. build 14_08_Phase_00
    else:
        figures()
