"""
03/12/2026: per-cell centre / surround, temporal and chromatic RF structure in every noise channel (11 Dec 2026, Laura).

One figure per cell, five columns (white, 610 red, 500 green, 420 blue, 365 UV) plus one column comparing the colours:
  rows 1-2  OFF-peak and ON-peak RF maps (14 Dec, Laura: the covariance map showed only the dominant OFF lobe and
         hid ON at other times): STA averaged over +-10 ms around the time of the strongest negative / positive 16 um
         annulus value within 480 um (-300..-30 ms), each on its own colour scale, title = time and ON/OFF peak ratio.
         Rings at 48 / 112 / 240 / 480 um; + = that channel's own pipeline centre. (Old row 1, the pipeline-method
         covariance map, is still computed by signed_cov_map but no longer drawn.)
  row 3  radius x time (dotted lines = the two peak times): STA averaged in 16 um rings around the centre, -500..+50 ms (blue = OFF, red = ON).
  row 4  ring time courses (0-48, 48-112, 112-240, 240-480 um), each normalised to its own largest |value|.
  last column: the 0-48, 112-240 and 240-480 um ring time courses of all five channels in z units (same scale),
         to compare strength, sign and timing between the colours.
Centre = the white pipeline centre (noise_analysis_32px_white_QI10 `positions`) for every channel, so chromatic offsets
show up as off-centre structure; cells without a white RF use their best colour channel's centre. Positions are
converted between the white (1400 x 1200) and colour (1300 x 1100) canvases through um coordinates (never raw indices).
Channels: an RF = pipeline QI > 10 (white: noise_data_v2.nc; colour: noise_data_v2_spikefix.nc); channels without one are
left empty. Cells: white or any colour QI > 10.
Kernels: raw kernel.npy (2 um pixels, 10 ms bins, -800..+190 ms) of the pooled channels (white 32px A+B+C, colour sets
A-D), per spike (kernel / n - 0.5, n = 2 x kernel mean), averaged in 8 x 8 px = 16 um blocks (the effective resolution
of the 32 px checks shuffled x4), z-scored by the SD of all blocks at -800..-500 ms. Window +-504 um around the centre.

Run:  python fig_ring_structure_03_12.py build [cell ...]   (reads the kernels, ~3 s per cell and channel, saves every 8 min;
                                                re-run until it says 'all done')
      python fig_ring_structure_03_12.py figures [cell ...]
Cache: Phase_00/exploration_cache/ring_structure_blocks.npz
Figures: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/ring_structure/cell_<n>.png
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis")
from config import CACHE, ROOT  # noqa: E402
from dim_reduction.covariance import calculate_covariance  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/ring_structure")
CACHE_FILE = CACHE / "ring_structure_blocks.npz"
WHITE_NC = ROOT / "noise_analysis_32px_white_QI10" / "noise_data_v2.nc"
COLOUR_NC = ROOT / "noise_analysis_colour_ABCD_QI10" / "noise_data_v2_spikefix.nc"
CH = ["white", "610", "500", "420", "365"]
LAB = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
LINE = {"white": "black", "610": "#d62728", "500": "#2ca02c", "420": "#1f3fbf", "365": "#9b30c8"}
QI_MIN = 10
BLOCK = 8                      # px per block (2 um px -> 16 um)
NB = 63                        # blocks across the window; centre block = 31
HALF_PX = NB * BLOCK // 2      # 252 px = 504 um
DT, T0 = 10.0, -800.0          # kernel bins: 100 x 10 ms, first bin -800 ms (post_spike_bins 20)
LAGS = T0 + DT * np.arange(100)
BASE = LAGS <= -500
SHOW = (LAGS >= -500) & (LAGS <= 50)
RINGS = [(0, 48), (48, 112), (112, 240), (240, 480)]
RING_C = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(RINGS)))
R_EDGES = np.arange(0, 481, 16)
CMAP = "RdBu_r"
SAVE_EVERY_S = 8 * 60


def sources():
    """{channel: (dataset, channel name, kernel folder, canvas border px)}."""
    w = xr.open_dataset(WHITE_NC)
    c = xr.open_dataset(COLOUR_NC)
    out = {"white": (w, str(w.channel.values[0]))}
    for name in c.channel.values:
        out[str(name).split("led_")[1][:3]] = (c, str(name))
    return {ch: (d, n, ROOT / n, (d.sizes["x"] - 1000) // 2) for ch, (d, n) in out.items()}


def position_um(d, name, cell):
    """Pipeline centre of `cell` in `name` as (x_um, y_um), via the canvas coordinates."""
    p = d.positions.sel(cell_index=cell, channel=name)
    ix, iy = int(p.sel(pos_dim="x")), int(p.sel(pos_dim="y"))
    return float(d.x.values[ix]), float(d.y.values[iy])


def um_to_kernel_px(d, border, x_um, y_um):
    ix = int(np.argmin(np.abs(d.x.values - x_um)))
    iy = int(np.argmin(np.abs(d.y.values - y_um)))
    return ix - border, iy - border


def cell_table(src):
    """{cell: {'qi': {ch: qi}, 'centre_um': (x, y), 'centre_from': ch, 'own_um': {ch: (x, y)}}}."""
    cells = {}
    w = src["white"][0]
    for cell in w.cell_index.values:
        cell = int(cell)
        qi = {}
        for ch, (d, name, _, _) in src.items():
            q = d.quality.sel(cell_index=cell, channel=name).item()
            qi[ch] = float(q) if np.isfinite(q) else np.nan
        good = [ch for ch in CH if qi[ch] > QI_MIN]
        if not good:
            continue
        ref = "white" if "white" in good else max(good, key=lambda ch: qi[ch])
        d, name, _, _ = src[ref]
        own = {ch: position_um(src[ch][0], src[ch][1], cell) for ch in good}
        cells[cell] = dict(qi=qi, centre_um=own[ref], centre_from=ref, own_um=own)
    return cells


def read_blocks(kernel_path, cx, cy):
    """Kernel crop around kernel pixel (cx, cy) -> per-spike STA in 16 um blocks, z-scored (T x NB x NB, NaN outside)."""
    k = np.load(kernel_path, mmap_mode="r")
    T, H, W = k.shape
    n = float(np.asarray(k[0], dtype=np.float64).mean()) / 0.5
    y0, x0 = cy - HALF_PX, cx - HALF_PX
    crop = np.full((T, 2 * HALF_PX, 2 * HALF_PX), np.nan, np.float32)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + 2 * HALF_PX, H), min(x0 + 2 * HALF_PX, W)
    if ye > ys and xe > xs:
        crop[:, ys - y0:ye - y0, xs - x0:xe - x0] = np.asarray(k[:, ys:ye, xs:xe], dtype=np.float32) / n - 0.5
    b = crop.reshape(T, NB, BLOCK, NB, BLOCK)
    with np.errstate(invalid="ignore"):
        blocks = np.nanmean(b, axis=(2, 4)) if np.isnan(crop).any() else b.mean(axis=(2, 4))
    sd = np.nanstd(blocks[BASE])
    return (blocks / sd).astype(np.float32), n


def build(only=None):
    src = sources()
    cells = cell_table(src)
    store = dict(np.load(CACHE_FILE, allow_pickle=True)) if CACHE_FILE.exists() else {}
    todo = [(c, ch) for c in sorted(cells) if only is None or c in only for ch in CH if cells[c]["qi"][ch] > QI_MIN and f"{c}_{ch}" not in store]
    print(f"{len(cells)} cells, {len(todo)} cell/channel kernels still to read")
    t_start = time.time()
    done = 0
    for cell, ch in todo:
        d, name, folder, border = src[ch]
        cx, cy = um_to_kernel_px(d, border, *cells[cell]["centre_um"])
        try:
            z, n = read_blocks(folder / f"cell_{cell}" / "kernel.npy", cx, cy)
        except FileNotFoundError:
            print("no kernel", cell, ch)
            continue
        store[f"{cell}_{ch}"] = z
        done += 1
        if time.time() - t_start > SAVE_EVERY_S:
            break
    np.savez(CACHE_FILE, **store)
    left = len(todo) - done
    print(f"read {done}, saved {CACHE_FILE}" + ("  -- all done" if left == 0 else f"  -- {left} left, run again"))


def radius_map():
    off = (np.arange(NB) - NB // 2) * 16.0
    return np.hypot(*np.meshgrid(off, off, indexing="ij"))


def ring_courses(z, rr, edges):
    out = []
    for lo, hi in edges:
        m = (rr >= lo) & (rr < hi) if lo > 0 else rr < hi
        out.append(np.nanmean(z[:, m], axis=1) if m.any() else np.full(z.shape[0], np.nan))
    return np.array(out)


def signed_cov_map(z):
    """Pipeline covariance map on the block STA, signed so the most important block has its STA polarity."""
    zz = z[SHOW]
    valid = np.isfinite(zz).all(axis=0)
    flat = zz[:, valid]
    res = calculate_covariance(flat - flat.mean(axis=0, keepdims=True), flat.shape[0])
    out = np.full(z.shape[1:], np.nan)
    if res is None:
        return out
    cov, most = res
    tc = flat[:, most]
    sign = np.sign(tc[np.argmax(np.abs(tc))]) * np.sign(cov[most])
    out[valid] = cov * sign
    return out


def peak_maps(z, rr):
    """OFF-peak and ON-peak RF maps: STA averaged over +-10 ms around the time of the strongest negative / positive
    16 um-annulus value within 480 um (-300..-30 ms). Returns (off_map, off_ms, on_map, on_ms, on/off ratio)."""
    rt = ring_courses(z, rr, list(zip(R_EDGES[:-1], R_EDGES[1:])))
    w = np.flatnonzero((LAGS >= -300) & (LAGS <= -30))
    sub = rt[:, w]
    k_off = w[np.unravel_index(np.nanargmin(sub), sub.shape)[1]]
    k_on = w[np.unravel_index(np.nanargmax(sub), sub.shape)[1]]
    avg = lambda k: np.nanmean(z[max(k - 1, 0):k + 2], axis=0)  # noqa: E731
    return avg(k_off), LAGS[k_off], avg(k_on), LAGS[k_on], np.nanmax(sub) / -np.nanmin(sub)


def figure(cell, info, store):
    rr = radius_map()
    ext = 16 * NB / 2
    fig, ax = plt.subplots(4, 6, figsize=(19, 12.2), gridspec_kw=dict(width_ratios=[1] * 5 + [1.15]))
    t = LAGS[SHOW]
    cx, cy = info["centre_um"]
    centre_courses = {}
    for j, ch in enumerate(CH):
        a_off, a_on, a1, a2 = ax[:, j]
        qi = info["qi"][ch]
        key = f"{cell}_{ch}"
        if not (qi > QI_MIN) or key not in store:
            a_off.set_title(f"{LAB[ch]}: no RF" + (f" (QI {qi:.0f})" if np.isfinite(qi) else ""), fontsize=10)
            for a in (a_off, a_on, a1, a2):
                a.axis("off")
            continue
        z = store[key]
        rc = ring_courses(z, rr, RINGS)
        centre_courses[ch] = ring_courses(z, rr, [RINGS[0], RINGS[2], RINGS[3]])
        off_m, off_ms, on_m, on_ms, ratio = peak_maps(z, rr)
        # rows 1-2: OFF-peak and ON-peak RF maps (each on its own colour scale)
        for a, m, title in ((a_off, off_m, f"{LAB[ch]}  QI {qi:.0f}\nOFF peak {off_ms:.0f} ms"),
                            (a_on, on_m, f"ON peak {on_ms:.0f} ms  ({ratio:.2f} x OFF)")):
            v = np.nanmax(np.abs(m))
            a.imshow(m, cmap=CMAP, vmin=-v, vmax=v, extent=[-ext, ext, ext, -ext], interpolation="nearest")
            for (lo, hi), col in zip(RINGS, RING_C):
                a.add_patch(plt.Circle((0, 0), hi, fill=False, color=col, lw=1.2))
            ox, oy = info["own_um"][ch]
            a.plot(ox - cx, oy - cy, "+", color="k", ms=9, mew=1.5)
            a.set_xlim(-ext, ext); a.set_ylim(ext, -ext)
            a.set_title(title, fontsize=10)
            a.set_xlabel("um")
        # row 3: radius x time, with the two peak times marked
        rt = ring_courses(z, rr, list(zip(R_EDGES[:-1], R_EDGES[1:])))[:, SHOW]
        v = np.nanmax(np.abs(rt))
        a1.imshow(rt, cmap=CMAP, vmin=-v, vmax=v, aspect="auto", origin="lower",
                  extent=[t[0] - DT / 2, t[-1] + DT / 2, 0, R_EDGES[-1]], interpolation="nearest")
        for (lo, hi), col in zip(RINGS[:-1], RING_C):
            a1.axhline(hi, color=col, ls="--", lw=1)
        for ms, col in ((off_ms, "#08306b"), (on_ms, "#99000d")):
            a1.axvline(ms, color=col, ls=":", lw=1.3)
        a1.set_xlabel("time rel. spike (ms)")
        # row 4: annulus time courses, each normalised
        for (lo, hi), col, y in zip(RINGS, RING_C, rc):
            y = y[SHOW]
            a2.plot(t, y / np.nanmax(np.abs(y)), color=col, lw=1.4, label=f"{lo}-{hi} um")
        a2.axhline(0, color="k", lw=0.6)
        a2.set_ylim(-1.1, 1.1)
        a2.set_xlabel("time rel. spike (ms)")
    ax[0, 0].set_ylabel("OFF-peak RF")
    ax[1, 0].set_ylabel("ON-peak RF")
    ax[2, 0].set_ylabel("radius (um)")
    ax[3, 0].set_ylabel("annulus STA (norm.)")
    first = next((j for j, ch in enumerate(CH) if f"{cell}_{ch}" in store and info["qi"][ch] > QI_MIN), None)
    if first is not None:
        ax[3, first].legend(fontsize=7, loc="lower left")
    # last column: colours compared, z units, same y scale
    titles = ["0-48 um (centre)", "112-240 um", "240-480 um"]
    for i, a in enumerate(ax[:3, 5]):
        for ch, cc in centre_courses.items():
            a.plot(t, cc[i][SHOW], color=LINE[ch], lw=1.4, label=LAB[ch])
        a.axhline(0, color="k", lw=0.6)
        a.set_title(titles[i], fontsize=10)
        a.set_ylabel("mean z")
        a.set_xlabel("time rel. spike (ms)")
        lim = max(abs(np.array(a.get_ylim())))
        a.set_ylim(-lim, lim)
    ax[0, 5].legend(fontsize=7, loc="lower left")
    ax[3, 5].axis("off")
    ax[3, 5].text(0, 0.9, "Rows 1-2: STA around the time of the\nstrongest OFF / ON value within 480 um\n"
                  "(+-10 ms; each map on its own scale;\nratio = ON peak / OFF peak).\n"
                  "Dotted lines in row 3 = those times.", va="top", fontsize=9)
    src_note = "" if info["centre_from"] == "white" else f" (no white RF: centred on {LAB[info['centre_from']]})"
    fig.suptitle(f"03/12/2026 cell {cell}{src_note}.  Blue = OFF, red = ON.  + = channel's own pipeline centre", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"cell_{cell}.png", dpi=110)
    plt.close(fig)


def figures(only=None):
    src = sources()
    cells = cell_table(src)
    store = dict(np.load(CACHE_FILE))
    todo = [c for c in sorted(cells) if only is None or c in only]
    for c in todo:
        figure(c, cells[c], store)
    print(f"{len(todo)} figures -> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "figures"):
        sys.exit(__doc__)
    if sys.argv[1] == "build":
        build([int(c) for c in sys.argv[2:]] or None)
    else:
        figures([int(c) for c in sys.argv[2:]] or None)
