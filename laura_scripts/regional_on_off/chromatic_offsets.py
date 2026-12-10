"""
Is there a systematic SPATIAL OFFSET between the chromatic RFs of a recording? (10 Dec 2026, Laura)
Run:  python chromatic_offsets.py --recording 03_12_2026 | 15_10_2026 | 22_10_2026

Data: RF pipeline covariance maps (cm_most_important) of the colour noise (REC below). All channels of one recording share
one stimulus canvas, so their positions are directly comparable. Effective resolution: 32 px checks shuffled in quarters
-> 8 px = 16 um steps (all three recordings).
Which RFs: pipeline QI > 10.
  03/12: colour RFs within 500 um of the white RF (peak_location.csv 'present', fig_peak_location_03_12.py); 610/500/420/365.
  15/10: 610 / 500 / 420 (the interleaved white channel is NOT used). FLAG: on
         15/10 the 420 nm responses are opposite in sign to 500 nm (see SCRIPTS_OVERVIEW).
  22/10: 420 / 500 / 610.
  (15/10, 22/10: a channel is dropped if its centre is > 500 um from the cell's green (500 nm) RF.)
Cells with >= 2 RFs.

Per cell x channel: RF position = centroid of |cm| above 50 % of its max (sub-pixel, um, projected frame as
plot_chromatic_rfs.py). Offsets are measured from the cell's GREEN (500 nm) RF, present in every cell (with only two RFs
'the channel displaced most from the mean' is undefined - both are equally far); spread = largest distance between any
two channels.

Outputs (Box Figures/rf_analysis/regional_on_off/chromatic_offsets_<recording>/):
  chromatic_offsets.csv                 per cell x channel position / offset
  population.png    a offset of each channel from the cell's colour mean (dots = cells) + mean (registration check)
                    b spread per cell vs the weakest RF's QI (noise check) ; c direction of the largest offset per pair
  offset_cells.png  all cells with spread >= SPREAD_MIN: additive overlay of |cm| (610 R, 500 G, 420 B, 365 purple),
                    channel centroids as dots, sorted by spread
  aligned.png       cells grouped by which channel is displaced most; each cell rotated so that channel points right
                    (and optionally scaled by the spread), then the overlays averaged per group
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from scipy.ndimage import rotate, shift as nd_shift, zoom

REPO = Path("/home/laura/PycharmProjects/rf_analysis")
for p in (REPO, REPO / "laura_scripts" / "03_12_2026p0_exploration"):
    sys.path.insert(0, str(p))
from config import ROOT  # noqa: E402
from laura_scripts.Alignment_pipeline.alignment_geometry import stimulus_to_projection_for_recording  # noqa: E402

import argparse  # noqa: E402

BOX = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
PEAK = BOX / "colour_vs_white_03_12/peak_location.csv"
REC = {"03_12_2026": ROOT / "noise_analysis_colour_ABCD_QI10" / "noise_data_v2_spikefix.nc",
       "15_10_2026": Path("/mnt/mea_nas/Laura/zebrafish_15_10_2026/Phase_00/noise_analysis_colour_QI10/noise_data_v2.nc"),
       "22_10_2026": Path("/mnt/mea_nas/Laura/zebrafish_22_10_2026/Phase_01/noise_analysis/noise_data_v2.nc")}
_ap = argparse.ArgumentParser()
_ap.add_argument("--recording", default="03_12_2026", choices=list(REC))
_ap.add_argument("--ref", default="500", choices=["500", "white"],
                 help="reference RF: 500 = the cell's green RF; white = its WHITE-noise RF (03/12: separate white block, "
                      "20-90 min; 15/10: white interleaved in the colour sequence; 22/10: not possible, white sorted "
                      "separately in Phase_00)")
ARGS = _ap.parse_args()
OUT = BOX / f"chromatic_offsets_{ARGS.recording}{'_whiteref' if ARGS.ref == 'white' else ''}"
WHITE_NC = {"03_12_2026": ROOT / "noise_analysis_32px_white_QI10" / "noise_data_v2.nc"}   # separate white block
NAME = {"610": "red", "500": "green", "420": "blue", "365": "UV", "white": "white (interleaved)"}
COL = {"610": "red", "500": "green", "420": "blue", "365": "purple", "white": "black"}
RGB = {"610": np.array([1.0, 0, 0]), "500": np.array([0, 1.0, 0]), "420": np.array([0, 0, 1.0]), "365": np.array([0.6, 0, 0.8])}
QI_MIN, FAR_UM = 10.0, 500.0
REF = ARGS.ref         # reference RF: "500" (green, present in every cell) or "white"
REF_NAME = "white RF" if REF == "white" else "green (500 nm) RF"
SPREAD_MIN = 32.0      # um: offsets of >= 2 shuffle steps (16 um each) are shown as 'offset cells'
HALF_UM = 250.0        # crop half width for overlays
SCALE = False          # True: scale each cell so its spread = the group median before averaging

# ORIENTATION [projected frame]: stimulus -> retina projection as plot_chromatic_rfs.py (--frame projected)
M = np.asarray(stimulus_to_projection_for_recording(ARGS.recording)[0])[:2, :2]


def centroid(m, xs, ys):
    a = np.abs(m)
    if not np.isfinite(a).any():
        return None
    w = np.where(np.isfinite(a) & (a >= 0.5 * np.nanmax(a)), a, 0)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return float((xx * w).sum() / w.sum()), float((yy * w).sum() / w.sum())


def to_frame(x, y):
    return M[0, 0] * x + M[0, 1] * y, M[1, 0] * x + M[1, 1] * y


def frame_img(a):
    """(y, x[, c]) stimulus-frame image -> projected-frame image (as plot_chromatic_rfs.tf_img)."""
    swap = M[0, 1] != 0
    sx, sy = (M[0, 1], M[1, 0]) if swap else (M[0, 0], M[1, 1])
    if swap:
        a = np.swapaxes(a, 0, 1)
    if sy < 0:
        a = a[::-1]
    if sx < 0:
        a = a[:, ::-1]
    return a


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = xr.open_dataset(REC[ARGS.recording])
    chans = {(str(c).split("led_")[1][:3] if "led_" in str(c) else "white"): c for c in ds.channel.values}
    global LABS
    LABS = [l for l in ["610", "500", "420", "365"] if l in chans]          # colour channels only (no white; Laura)
    xs, ys = ds.x.values.astype(float), ds.y.values.astype(float)
    dx = float(np.median(np.diff(xs)))
    if ARGS.recording == "03_12_2026":
        P = pd.read_csv(PEAK, dtype={"channel": str})
        pres = P[P.channel.isin(LABS) & P.present][["cell", "channel"]]
    else:
        q = pd.DataFrame(np.nan_to_num(ds.quality.values), index=ds.cell_index.values, columns=list(chans))
        pres = q.stack().rename("qi").reset_index().rename(columns={"level_0": "cell", "level_1": "channel"})
        pres = pres[(pres.qi > QI_MIN) & pres.channel.isin(LABS)][["cell", "channel"]]
    cells = [c for c, g in pres.groupby("cell") if len(g) >= 2]

    rows, maps = [], {}
    wds = xr.open_dataset(WHITE_NC[ARGS.recording]) if (REF == "white" and ARGS.recording in WHITE_NC) else None
    for c in cells:
        sel = ds.sel(cell_index=c)
        chs = list(pres[pres.cell == c].channel)
        pos = {}
        for l in chs:
            cm = sel.cm_most_important.sel(channel=chans[l]).values
            ctr = centroid(cm, xs, ys)
            if ctr is None:
                continue
            pos[l] = to_frame(*ctr)
            maps.setdefault(c, {})[l] = cm
        if ARGS.recording != "03_12_2026" and "500" in pos:   # drop channels > FAR_UM from the cell's green RF
            gx_, gy_ = pos["500"]                                # (a median of 2 RFs is their midpoint: never drops)
            pos = {l: p for l, p in pos.items() if np.hypot(p[0] - gx_, p[1] - gy_) <= FAR_UM}
        if len(pos) < 2:
            continue
        mx, my = np.mean([p[0] for p in pos.values()]), np.mean([p[1] for p in pos.values()])
        spread = max(np.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]) for a in pos for b in pos)
        wrow = None
        if REF == "white":                                     # the cell's white RF (pipeline QI > 10), same rules
            if ARGS.recording in WHITE_NC:
                wd = wds
                wsel = wd.sel(cell_index=c).isel(channel=0) if c in wd.cell_index.values else None
            else:
                wsel = sel.sel(channel=chans["white"]) if "white" in chans else None
            if wsel is None or float(np.nan_to_num(wsel.quality)) <= QI_MIN:
                continue
            wctr = centroid(wsel.cm_most_important.values, wsel.x.values.astype(float), wsel.y.values.astype(float))
            if wctr is None:
                continue
            wx_, wy_ = to_frame(*wctr)
            wrow = dict(cell=c, channel="white", x_um=wx_, y_um=wy_, dx_um=wx_ - mx, dy_um=wy_ - my,
                        qi=float(wsel.quality), n_ch=len(pos), spread_um=spread, cx_um=mx, cy_um=my)
        for l, (px_, py_) in pos.items():
            rows.append(dict(cell=c, channel=l, x_um=px_, y_um=py_, dx_um=px_ - mx, dy_um=py_ - my,
                             qi=float(ds.quality.sel(cell_index=c, channel=chans[l])), n_ch=len(pos), spread_um=spread,
                             cx_um=mx, cy_um=my))
        if wrow:
            rows.append(wrow)
    T = pd.DataFrame(rows)
    T["off_um"] = np.hypot(T.dx_um, T.dy_um)
    T.to_csv(OUT / "chromatic_offsets.csv", index=False)
    # REFERENCE = the 500 nm (green) RF, present in every cell of all three recordings (10 Dec 2026, Laura: with only two
    # RFs both are equally far from their mean, so 'displaced most' was undefined): every other channel's offset is
    # measured from the green RF centre
    g500 = T[T.channel == REF].set_index("cell")[["x_um", "y_um"]]
    T = T[T.cell.isin(g500.index)].copy()
    T["gx_um"] = T.x_um - T.cell.map(g500.x_um)
    T["gy_um"] = T.y_um - T.cell.map(g500.y_um)
    T["gdist_um"] = np.hypot(T.gx_um, T.gy_um)
    T.to_csv(OUT / "chromatic_offsets.csv", index=False)
    C = T[T.channel != "white"].groupby("cell").agg(spread=("spread_um", "first"), n_ch=("n_ch", "first"),
                                                     qmin=("qi", "min"))
    far = T[(T.channel != REF) & (T.channel != "white")].sort_values("gdist_um").groupby("cell").last()   # farthest from ref
    C["far"] = far.channel
    OTH = [l for l in LABS if l != REF]
    print(f"{len(C)} cells with >= 2 colour RFs (all with a {REF_NAME}); spread median {C.spread.median():.0f} um")
    for l in OTH:
        q = T[T.channel == l]
        if len(q):
            print(f"  {l} relative to {REF}: n = {len(q)}, mean ({q.gx_um.mean():+.0f}, {q.gy_um.mean():+.0f}) um, "
                  f"median distance {q.gdist_um.median():.0f} um, >= {SPREAD_MIN:.0f} um: {(q.gdist_um >= SPREAD_MIN).sum()}")

    # ---------- population ----------
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
    a = axs[0]
    for l in OTH:
        q = T[T.channel == l]
        if not len(q):
            continue
        mxx, myy = q.gx_um.mean(), q.gy_um.mean()
        p = min(stats.ttest_1samp(q.gx_um, 0)[1], stats.ttest_1samp(q.gy_um, 0)[1]) * 2 if len(q) > 2 else np.nan
        cix = 1.96 * q.gx_um.std(ddof=1) / np.sqrt(len(q)) if len(q) > 2 else 0
        ciy = 1.96 * q.gy_um.std(ddof=1) / np.sqrt(len(q)) if len(q) > 2 else 0
        # average shift = arrow from the reference (+) to the mean position; bars = 95 % CI
        a.annotate("", xy=(mxx, myy), xytext=(0, 0),
                   arrowprops=dict(arrowstyle="-|>", color=COL[l], lw=2.4, mutation_scale=16), zorder=5)
        a.errorbar(mxx, myy, xerr=cix, yerr=ciy, fmt="none", ecolor=COL[l], elinewidth=1, alpha=0.6, capsize=2)
        a.annotate(f"{NAME[l]}: average shift {np.hypot(mxx, myy):.0f} um ({mxx:+.0f}, {myy:+.0f}), n = {len(q)}, "
                   f"p = {min(p, 1):.2g}", (0.02, 0.03 + 0.065 * OTH.index(l)), xycoords="axes fraction", fontsize=8,
                   color=COL[l], va="bottom")
    a.plot(0, 0, "+", color="black", ms=16, mew=2.2, zorder=6)
    a.add_patch(plt.Circle((0, 0), 16, fill=False, ls="--", color="#999999", lw=0.9))
    a.text(11.5, 13.5, "16 um\n(resolution)", fontsize=7, color="#888888")
    a.axhline(0, color="#dddddd", lw=0.6); a.axvline(0, color="#dddddd", lw=0.6)
    a.set_xlim(-40, 40); a.set_ylim(40, -40); a.set_aspect("equal")
    a.set_xlabel(f"x offset from the {REF_NAME} (um)"); a.set_ylabel("y offset (um, +y down)")
    a.set_title(f"a  Average shift of each colour RF from the {REF_NAME} (+)\n(arrow = mean over cells, bars = 95 % CI; "
                "individual cells in b and c)", loc="left", fontsize=10)
    a = axs[1]
    a.scatter(C.qmin, C.spread, s=14, c=[COL[m] for m in C.far], alpha=0.7, lw=0)
    a.axhline(SPREAD_MIN, color="#999999", ls="--", lw=0.8)
    for k in (16, 32, 48, 64):
        a.axhline(k, color="#eeeeee", lw=0.6, zorder=0)
    a.set_xscale("log"); a.set_xlabel("QI of the weakest colour RF of the cell (log)")
    a.set_ylabel("spread: largest distance between two colour RFs (um)")
    r, p = stats.spearmanr(C.qmin, C.spread)
    a.set_title(f"b  Spread vs RF quality (rho = {r:.2f}, p = {p:.2g})\ncolour = channel farthest from the reference; grey = 16 um "
                "steps (shuffle resolution)", loc="left", fontsize=10)
    a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(1, 3, 3, projection="polar"); axs[2].remove()
    for l in OTH:
        g = T[(T.channel == l) & (T.gdist_um >= SPREAD_MIN)]
        if len(g):
            a.scatter(np.arctan2(g.gy_um, g.gx_um), g.gdist_um, s=22, color=COL[l], alpha=0.8,
                      label=f"{NAME[l]} (n = {len(g)})")
    a.set_theta_zero_location("E"); a.set_theta_direction(-1)        # +y down, as the maps
    a.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-0.25, -0.15))
    a.set_title(f"c  Direction of each colour RF from the {REF_NAME}\n(offsets >= {SPREAD_MIN:.0f} um; radius = distance, um)",
                fontsize=10)
    fig.suptitle(f"{ARGS.recording}: spatial offsets between chromatic RFs, relative to the {REF_NAME} (pipeline covariance "
                 f"maps; RF = QI > 10; channels {', '.join(LABS)})", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "population.png", dpi=110)
    plt.close(fig)

    # ---------- overlays of all offset cells ----------
    def overlay(c, cx, cy):
        """additive |cm| overlay of all the cell's colour RFs, whole canvas in the projected frame."""
        img = None
        for l, cm in maps[c].items():
            if l not in RGB:                                   # the interleaved white is not part of the colour overlay
                continue
            a = np.abs(frame_img(cm))
            if img is None:
                img = np.zeros(a.shape + (3,))
            base, top_ = np.nanmedian(a), np.nanmax(a)
            img += np.nan_to_num(np.clip((a - base) / (top_ - base + 1e-12), 0, 1))[..., None] * RGB[l]
        return np.clip(img, 0, 1)

    # projected-frame pixel coordinates of the frame image (built from the stimulus grids)
    ax_x, ax_y = frame_axes(xs, ys)

    def crop_at(img, cx, cy, half_um):
        """fixed-size crop (zero padded at the canvas edge) centred EXACTLY on (cx, cy) (sub-pixel shift)."""
        n = int(round(half_um / dx))
        ix = int(np.argmin(np.abs(ax_x - cx))); iy = int(np.argmin(np.abs(ax_y - cy)))
        pad = np.pad(img, ((n + 1, n + 1), (n + 1, n + 1), (0, 0)))
        c = pad[iy:iy + 2 * n + 3, ix:ix + 2 * n + 3]
        c = nd_shift(c, (-(cy - ax_y[iy]) / dx, -(cx - ax_x[ix]) / dx, 0), order=1)
        return c[1:-1, 1:-1]
    big = C[C.spread >= SPREAD_MIN].sort_values("spread", ascending=False)
    ncol = 8
    nrow = int(np.ceil(len(big) / ncol)) or 1
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.5 * nrow + 0.9), squeeze=False)
    for a in axs.flat:
        a.axis("off")
    for k, (c, r) in enumerate(big.iterrows()):
        a = axs.flat[k]
        q = T[T.cell == c]
        cx, cy = q.cx_um.iloc[0], q.cy_um.iloc[0]
        a.imshow(crop_at(overlay(c, cx, cy), cx, cy, HALF_UM), extent=[-HALF_UM, HALF_UM, HALF_UM, -HALF_UM],
                 interpolation="nearest")
        for _, s in q.iterrows():
            a.plot(s.dx_um, s.dy_um, "o", ms=5, mfc=COL[s.channel], mec="white", mew=0.8)
        a.set_xlim(-HALF_UM, HALF_UM); a.set_ylim(HALF_UM, -HALF_UM)
        a.axis("on"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"cell {c}: spread {r.spread:.0f} um\nfarthest from {REF if REF == 'white' else 'green'}: "
                    f"{NAME[r.far]}", fontsize=7.5)
    fig.suptitle(f"{ARGS.recording}: cells whose colour RFs are offset by >= {SPREAD_MIN:.0f} um ({len(big)} of {len(C)} cells "
                 "with >= 2 RFs), largest first. |cm| overlay: 610 red, 500 green, 420 blue, 365 purple; dots = "
                 f"each channel's centroid; {2 * HALF_UM:.0f} um wide, projected frame", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / (2.5 * nrow + 0.9)))
    fig.savefig(OUT / "offset_cells.png", dpi=95)
    plt.close(fig)

    # ---------- aligned: per colour, rotate each cell so that colour (relative to GREEN) points right ----------
    groups = [l for l in OTH if ((T.channel == l) & (T.gdist_um >= SPREAD_MIN)).sum() >= 2]
    fig, axs = plt.subplots(2, max(len(groups), 1), figsize=(4.2 * max(len(groups), 1), 8.6), squeeze=False)
    for j, l in enumerate(groups):
        cl = T[(T.channel == l) & (T.gdist_um >= SPREAD_MIN)].cell
        acc, pts = [], []
        for c in cl:
            q = T[T.cell == c].set_index("channel")
            cx, cy = q.loc[REF, "x_um"], q.loc[REF, "y_um"]
            crop = crop_at(overlay(c, cx, cy), cx, cy, HALF_UM * 1.5)       # centred exactly on the green RF
            ang = np.degrees(np.arctan2(q.loc[l, "gy_um"], q.loc[l, "gx_um"]))
            # ORIENTATION [per-cell rotation]: image rows = +y down, so rotating by +ang (scipy, counter-clockwise on
            # screen) turns a vector at angle ang (measured clockwise on screen) onto +x
            acc.append(rotate(crop, ang, reshape=False, order=1))
            th = np.radians(-ang)
            for ch, s_ in q.iterrows():
                pts.append((ch, s_.gx_um * np.cos(th) - s_.gy_um * np.sin(th), s_.gx_um * np.sin(th) + s_.gy_um * np.cos(th)))
        h = HALF_UM * 1.5
        a = axs[0, j]
        m_ = np.mean(acc, 0)
        a.imshow(np.clip(m_ / m_.max(), 0, 1), extent=[-h, h, h, -h], interpolation="bilinear")
        a.plot(0, 0, "+", color="white", ms=10)
        a.set_xlim(-HALF_UM, HALF_UM); a.set_ylim(HALF_UM, -HALF_UM); a.set_xticks([]); a.set_yticks([])
        rn = "white" if REF == "white" else "green"
        a.set_title(f"{NAME[l]} offset >= {SPREAD_MIN:.0f} um from {rn} (n = {len(cl)})\ncentred on {rn} (+), "
                    f"{NAME[l]} rotated to the right", fontsize=9.5, color=COL[l])
        a = axs[1, j]
        pts = pd.DataFrame(pts, columns=["ch", "x", "y"])
        for ch in LABS:
            s_ = pts[pts.ch == ch]
            if len(s_):
                a.scatter(s_.x, s_.y, s=14, color=COL[ch], alpha=0.6, lw=0)
                a.plot(s_.x.mean(), s_.y.mean(), "o", ms=10, mfc=COL[ch], mec="black")
        a.axhline(0, color="#cccccc", lw=0.6); a.axvline(0, color="#cccccc", lw=0.6)
        a.set_xlim(-150, 150); a.set_ylim(150, -150); a.set_aspect("equal")
        a.set_title(f"all channel centres after rotation (um)\n{NAME[l]} on the right by construction; "
                    "other colours: where?", fontsize=9)
    fig.suptitle(f"{ARGS.recording}: for each colour, cells where it lies >= {SPREAD_MIN:.0f} um from the {REF_NAME}, "
                 "centred on it and rotated so that colour points right", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "aligned.png", dpi=105)
    plt.close(fig)


def frame_axes(xs, ys):
    """1-D coordinates (um) of the columns / rows of frame_img(stimulus image) in the projected frame."""
    swap = M[0, 1] != 0
    if swap:
        col_src, row_src = ys * M[0, 1], xs * M[1, 0]       # x_frame from y_stim, y_frame from x_stim
    else:
        col_src, row_src = xs * M[0, 0], ys * M[1, 1]
    # frame_img flips so that rows / columns ascend
    return np.sort(col_src), np.sort(row_src)


if __name__ == "__main__":
    main()
