"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): is there an OFF zone beyond the ON surround? Ring (annulus) STAs out to
~1000 um, from the FULL white kernels (the ring cache of fig_ring_structure_03_12.py stops at ~500 um).

Kernels: Phase_00/32px_15Hz_20mins_shuffle_x4_A_B_C_combined/cell_N/kernel.npy (100 lags x 800 x 1000 px, 2 um / px;
  sum of stimulus frames before each spike). Per cell: kernel / n - 0.5 (n from the first lag, as in
  fig_ring_structure_03_12.read_blocks), averaged into 16 um blocks, divided by the SD of all blocks at lags <= -500 ms.
  Centre = white pipeline centre. Rings: 16 um annuli out to 1008 um, mean over the blocks inside the stimulus; rings
  from 64 um out count only if >= 50 % of their blocks are inside the stimulus (inner rings hold too few blocks).
White OFF-centre RFs only (rf_types_03_12.csv).

The STA has a slow, non-causal offset (14 Dec): summed over large areas it ramps up towards the spike and stays
  positive AFTER the spike, where a real STA must be 0. Two corrections are compared:
  'post-spike' = subtract each ring's mean over lags +10..+190 ms (removes the offset at the spike time; recommended)
  'early'      = subtract each ring's mean over lags -800..-530 ms (the older fix; leaves the ramp in).
Significance per ring: value / SD of the same corrected ring course over lags -800..-530 ms.

Cache: CACHE/far_rings_white.npz (resumable: run again until 'all done'). Figure: Box .../colour_vs_white_03_12/
  far_rings_03_12.png
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402

OUT = F.OUT.parent
CACHE_FILE = F.CACHE_FILE.parent / "far_rings_white.npz"
L = F.LAGS
EDGES = np.arange(0, 1009, 16)
RC = (EDGES[:-1] + EDGES[1:]) / 2
SAVE_EVERY_S = 8 * 60
POST = (L >= 10) & (L <= 190)
EARLY = L <= -530
WIN = (L >= -300) & (L <= -30)


def ring_courses(kernel_path, cx, cy):
    k = np.load(kernel_path, mmap_mode="r")
    T, H, W = k.shape
    n = float(np.asarray(k[0], dtype=np.float64).mean()) / 0.5
    b = np.asarray(k, dtype=np.float32).reshape(T, H // 8, 8, W // 8, 8).mean(axis=(2, 4)) / n - 0.5
    b /= b[L <= -500].std()
    yy, xx = np.meshgrid((np.arange(H // 8) * 8 + 4 - cy) * 2.0, (np.arange(W // 8) * 8 + 4 - cx) * 2.0, indexing="ij")
    r = np.hypot(yy, xx)
    rings = np.full((len(RC), T), np.nan, np.float32)
    cover = np.zeros(len(RC), np.float32)
    for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        m = (r >= lo) & (r < hi)
        full = np.pi * (hi ** 2 - lo ** 2) / 16 ** 2          # blocks the full annulus would have
        cover[i] = min(m.sum() / full, 1.0)
        if m.sum():
            rings[i] = b[:, m].mean(axis=1)
    return rings, cover


def build(cells):
    src = F.sources()
    d, name, folder, border = src["white"]
    info = F.cell_table(src)
    store = dict(np.load(CACHE_FILE)) if CACHE_FILE.exists() else {}
    todo = [c for c in cells if f"{c}_rings" not in store]
    print(f"{len(todo)} of {len(cells)} cells still to read")
    t0 = time.time()
    for c in todo:
        cx, cy = F.um_to_kernel_px(d, border, *info[c]["centre_um"])
        rings, cover = ring_courses(folder / f"cell_{c}" / "kernel.npy", cx, cy)
        store[f"{c}_rings"], store[f"{c}_cover"] = rings, cover
        if time.time() - t0 > SAVE_EVERY_S:
            break
    np.savez(CACHE_FILE, **store)
    left = len([c for c in cells if f"{c}_rings" not in store])
    print("saved", CACHE_FILE, "-- all done" if left == 0 else f"-- {left} left, run again")
    return store, left


def corrected(rings, how):
    base = rings[:, POST] if how == "post" else rings[:, EARLY]
    y = rings - np.nanmean(base, axis=1, keepdims=True)
    sd = np.nanstd(y[:, EARLY], axis=1, keepdims=True)
    return y, sd


def main():
    T = pd.read_csv(OUT / "rf_types_03_12.csv")
    cells = sorted(T[(T.ch == "white") & (T.centre == "OFF")].cell.astype(int))
    store, left = build(cells)
    if left:
        return
    rows, maps = [], {"post": [], "early": []}
    for c in cells:
        rings = store[f"{c}_rings"].copy()
        rings[(store[f"{c}_cover"] < 0.5) & (RC >= 64)] = np.nan     # partial far rings left out
        for how in ("post", "early"):
            y, sd = corrected(rings, how)
            cen = np.nanmean(y[:3], axis=0)                       # 0-48 um
            i_off = np.flatnonzero(WIN)[np.nanargmin(cen[WIN])]
            scale = -cen[i_off]
            maps[how].append(y / scale)
            for i, r in enumerate(RC):
                if np.isnan(y[i]).all():
                    continue
                w = y[i, WIN]
                rows.append(dict(cell=c, how=how, r=r, at_off=y[i, i_off] / scale, at_off_z=y[i, i_off] / sd[i, 0],
                                 min_z=np.nanmin(w) / sd[i, 0], max_z=np.nanmax(w) / sd[i, 0],
                                 t_min=L[WIN][np.nanargmin(w)], t_max=L[WIN][np.nanargmax(w)],
                                 post_val=np.nanmean(rings[i, POST]) / scale))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "far_rings_03_12.csv", index=False)
    n_per_r = D[D.how == "post"].groupby("r").cell.nunique()

    fig, ax = plt.subplots(2, 3, figsize=(19, 11), gridspec_kw=dict(hspace=0.45, wspace=0.3))
    fig.suptitle(f"03/12/2026 white: ring STAs out to 1000 um from the full kernels (OFF-centre RFs, n = {len(cells)}); "
                 "is there an OFF zone beyond the ON surround?", fontsize=13, x=0.03, ha="left")
    show = (L >= -500) & (L <= 190)
    for j, how in enumerate(("post", "early")):
        a = ax[0, j]
        M = np.nanmean(np.array(maps[how]), axis=0)[:, show]
        im = a.imshow(M, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-0.1, vmax=0.1,
                      extent=[L[show][0] - 5, L[show][-1] + 5, 0, EDGES[-1]], interpolation="nearest")
        a.axvline(0, color="k", lw=0.8)
        for r in (128, 240, 480):
            a.axhline(r, color="0.3", lw=0.7, ls=":")
        a.set_xlabel("time rel. spike (ms)")
        a.set_ylabel("radius (um)")
        a.set_title(f"{'ab'[j]}  mean ring STA, {'POST-SPIKE' if how == 'post' else 'EARLY'} baseline subtracted\n"
                    "(each cell scaled to its centre OFF peak; colour scale +-10 %)", fontsize=10.5, loc="left")
        plt.colorbar(im, ax=a, fraction=0.04)
    # c: number of cells per radius
    a = ax[0, 2]
    a.plot(n_per_r.index, n_per_r.values, color="k")
    a.set_xlabel("radius (um)"); a.set_ylabel("cells with >= 50 % of the ring on the stimulus")
    a.set_title("c  cells contributing per radius", fontsize=10.5, loc="left")
    # d: radial profile at the centre OFF time, both corrections
    a = ax[1, 0]
    for how, col in (("post", "k"), ("early", "0.6")):
        g = D[D.how == how].groupby("r").at_off
        m, se = g.mean(), g.std() / np.sqrt(g.count())
        a.fill_between(m.index, m - se, m + se, color=col, alpha=0.25, lw=0)
        a.plot(m.index, m, color=col, lw=1.8, label=f"{how} baseline")
    a.axhline(0, color="0.5", lw=0.6)
    a.set_ylim(-0.15, 0.15)
    a.set_xlabel("radius (um)"); a.set_ylabel("ring STA at the centre's OFF time\n(fraction of centre OFF peak)")
    a.set_title("d  radial profile at the centre OFF time (mean +- SE;\ncentre itself off scale at -1)", fontsize=10.5,
                loc="left")
    a.legend(fontsize=8, frameon=False)
    # e: share of cells with a significant OFF / ON in each ring (post-spike correction)
    a = ax[1, 1]
    P = D[D.how == "post"]
    for col, lab, cond in (("#1f5fa8", "OFF < -4 SD", P.min_z < -4), ("#c0392b", "ON > 4 SD", P.max_z > 4)):
        s = cond.groupby(P.r).mean()
        a.plot(s.index, 100 * s.values, color=col, lw=1.8, label=lab)
    a.set_xlabel("radius (um)"); a.set_ylabel("% of cells (-300..-30 ms)")
    a.set_ylim(0, 105)
    a.set_title("e  rings with a significant OFF or ON lobe\n(post-spike baseline)", fontsize=10.5, loc="left")
    a.legend(fontsize=8, frameon=False)
    # f: the offset itself: ring value AFTER the spike (before correction)
    a = ax[1, 2]
    g = D[D.how == "post"].groupby("r").post_val
    a.plot(g.mean().index, g.mean().values, color="k", lw=1.8)
    a.axhline(0, color="0.5", lw=0.6)
    a.set_xlabel("radius (um)"); a.set_ylabel("ring STA after the spike, uncorrected\n(fraction of centre OFF peak)")
    a.set_title("f  the non-causal offset: ring value at +10..+190 ms\n(should be 0)", fontsize=10.5, loc="left")
    fig.text(0.03, 0.01, "Rings: 16 um annuli around the white pipeline centre, mean of 16 um blocks inside the stimulus "
             "(ring used if >= 50 % on the stimulus). Post-spike baseline = each ring's mean at +10..+190 ms "
             "(a real STA is 0 there). SD for significance from -800..-530 ms.", fontsize=9)
    fig.savefig(OUT / "far_rings_03_12.png", dpi=105, bbox_inches="tight")
    print("saved", OUT / "far_rings_03_12.png")
    P2 = D[D.how == "post"].assign(rb=lambda x: pd.cut(x.r, [0, 128, 240, 480, 720, 1010]))
    print(P2.groupby("rb", observed=True).agg(n=("cell", "nunique"), at_off=("at_off", "mean"),
                                             off_sig=("min_z", lambda v: np.mean(v < -4)),
                                             on_sig=("max_z", lambda v: np.mean(v > 4))).round(3))


if __name__ == "__main__":
    main()
