"""
03/12/2026, back to basics (9 Dec 2026, Laura): for every cell with a white RF plus at least one chromatic RF, how do
the chromatic RFs (610 / 500 / 420 / 365 nm) relate to the white centre and white surround in POLARITY, TIMING and
LOCATION?

Data: kernel_stack.npz (STAs in 32 um blocks, lags -400..+50 ms, 10 ms steps; white = 32 px white noise, colours =
pooled colour noise sets), RF position = white RF (scf_pred.pkl), centre radius r_c = each cell's pipeline centre
(equal-area radius of center_outline_um, from cells_03_12.csv; 70 um if missing).
Every kernel is expressed in z units: divided by the SD of blocks far from the RF (> 450 um), so channels are comparable
as signal-to-noise (not as response amplitude).

Per cell x channel x polarity (ON / OFF): the strongest signal of that polarity within r_c + 160 um of the white centre,
lags -300..-30 ms (kernel smoothed over 3 x 3 blocks); present if z > 5. Its location = centroid of the blob (> 50 %
of its peak) -> distance from the white centre; 'centre' if <= r_c, else 'surround'. Its time = lag of the peak;
dlag = lag - white centre lag (negative = peaks further before the spike = SLOWER than the white centre). A colour 'has an RF' if any polarity is present.

Outputs (Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/):
  cells_page_XX.png - one row per cell: time courses in the white centre and in the white surround ring (white + 4
     colours, z units, grey band = +-3 SD noise of that average) | maps of white and each colour at its own strongest
     time, + = white RF centre (RF pipeline position) on every map
  summary.png - per channel: where the ON and OFF inputs are (blob centroids relative to the white centre, in units of
     the cell's centre radius), how often (% of cells: ON / OFF x centre / surround), and when (lag vs white centre)
  colour_vs_white_03_12.csv - one row per cell x channel x polarity
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE  # noqa: E402
from pipeline_centre import pipeline_centres  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -30)
CH = ["white", "610", "500", "420", "365"]
LINE = {"white": "black", "610": "#d62728", "500": "#2ca02c", "420": "#1f3fbf", "365": "#9b30c8"}
LAB = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
CW = plt.get_cmap("coolwarm")
ON_C, OFF_C = CW(1.0), CW(0.0)
ZT = 5
HALF = 10          # map half-width in blocks (320 um)
PER_PAGE = 8


def zscore_kernel(K, rr):
    far = rr > 450
    return K / (K[:, far].std() + 1e-12)


def blobs(Kz_s, rr, r_c, sign):
    """strongest signal of one polarity within r_c+160 um; returns z, lag, centroid (dy, dx in blocks), distance (um)"""
    zone = rr <= r_c + 160
    S = sign * Kz_s[WIN][:, zone]
    t, k = np.unravel_index(np.argmax(S), S.shape)
    peak = S[t, k]
    m = np.where(zone, sign * Kz_s[WIN][t], 0)
    w = np.clip(m - 0.5 * peak, 0, None)
    return peak, LAGS[WIN][t], w


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    global PC
    PC = pipeline_centres()
    R = pd.read_csv(OUT.parent / "cells_03_12.csv").set_index("cell")
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    H, W = STK.shape[-2:]
    yy, xx = np.mgrid[:H, :W]

    rows, store = [], {}
    for c in kcells:
        if c not in loc.index or c not in R.index:
            continue
        y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
        r_c = float(R.loc[c, "r_centre"]) if np.isfinite(R.loc[c, "r_centre"]) else 70.0
        rr = np.hypot(yy - y0, xx - x0) * 32
        cdisk = rr <= max(r_c, 32)
        ring = (rr > r_c + 16) & (rr <= r_c + 160)
        d = dict(y0=y0, x0=x0, r_c=r_c, tc_c={}, tc_r={}, maps={}, nc=cdisk.sum(), nr=ring.sum(), pres={})
        for ch in CH:
            K = STK[kcells.index(c)][leds.index(ch)]
            if not np.isfinite(K).all():
                continue
            Kz = zscore_kernel(K, rr)
            Kz_s = uniform_filter(Kz, size=(1, 3, 3))
            d["tc_c"][ch] = Kz[:, cdisk].mean(1)
            d["tc_r"][ch] = Kz[:, ring].mean(1)
            # map at the channel's own strongest time (either sign, within the zone)
            zone = rr <= r_c + 160
            a = np.abs(Kz_s[WIN][:, zone]).max(1)
            ti = np.flatnonzero(WIN)[np.argmax(a)]
            d["maps"][ch] = (Kz_s[ti], LAGS[ti])
            for pol, sign in (("ON", 1), ("OFF", -1)):
                z, lag, w = blobs(Kz_s, rr, r_c, sign)
                cy, cx = (yy * w).sum() / w.sum(), (xx * w).sum() / w.sum()
                dist = np.hypot(cy - y0, cx - x0) * 32
                rows.append(dict(cell=c, csteps=R.loc[c, "csteps"], r_centre=r_c, channel=ch, polarity=pol, z=z,
                                 present=bool(z > ZT), lag_ms=lag, dy_um=(cy - y0) * 32, dx_um=(cx - x0) * 32,
                                 dist_um=dist, location="centre" if dist <= r_c else "surround"))
        store[c] = d
    T = pd.DataFrame(rows)
    # white centre lag per cell = lag of the strongest white blob inside the centre
    wc = (T[(T.channel == "white") & T.present & (T.location == "centre")].sort_values("z", ascending=False)
          .groupby("cell").first())
    T["white_centre_pol"] = T.cell.map(wc.polarity)
    T["dlag_ms"] = T.lag_ms - T.cell.map(wc.lag_ms)
    has_white = set(wc.index)
    has_col = set(T[(T.channel != "white") & T.present].cell)
    cells = sorted(has_white & has_col, key=lambda c: ({"ON-OFF": 0, "OFF": 1, "ON": 2}.get(R.loc[c, "csteps"], 3), c))
    T = T[T.cell.isin(cells)]
    T.to_csv(OUT / "colour_vs_white_03_12.csv", index=False)
    print(f"{len(store)} cells in the kernel stack; white RF (centre blob z > {ZT}): {len(has_white)}; "
          f"plus >= 1 colour RF: {len(cells)}")
    P = T[T.present]
    print("white centre polarity:", wc.loc[cells].polarity.value_counts().to_dict())

    # ---------- per-cell pages ----------
    for f in OUT.glob("cells_page_*.png"):
        f.unlink()
    for pg in range(0, len(cells), PER_PAGE):
        page = cells[pg:pg + PER_PAGE]
        fig, axs = plt.subplots(len(page), 7, figsize=(21, 2.55 * len(page) + 1.0),
                                gridspec_kw=dict(width_ratios=[1.7, 1.7, 1, 1, 1, 1, 1]), squeeze=False)
        for i, c in enumerate(page):
            d = store[c]
            wl = wc.loc[c, "lag_ms"]
            for j, (key, title, n) in enumerate((("tc_c", "in the white CENTRE", d["nc"]),
                                                 ("tc_r", "in the white SURROUND ring", d["nr"]))):
                a = axs[i, j]
                a.axhspan(-3 / np.sqrt(n), 3 / np.sqrt(n), color="#e6e6e6", lw=0)
                a.axhline(0, color="#999999", lw=0.5)
                a.axvline(0, color="black", lw=0.8, ls=":")                 # spike time
                for ch in CH:
                    if ch in d[key]:
                        a.plot(LAGS, d[key][ch], color=LINE[ch], lw=1.8 if ch == "white" else 1.2,
                               label=LAB[ch])
                a.set_xlim(-400, 50)
                a.tick_params(labelsize=7)
                a.spines[["top", "right"]].set_visible(False)
                a.set_title(title, fontsize=8)
                if j == 0:
                    a.set_ylabel(f"cell {c}\n[{R.loc[c, 'csteps']}]\nz (up = ON)", fontsize=8)
                if i == len(page) - 1:
                    a.set_xlabel("ms before spike (dotted = spike)", fontsize=7)
                if i == 0 and j == 0:
                    a.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left")
            for j, ch in enumerate(CH):
                a = axs[i, 2 + j]
                a.set_xticks([]); a.set_yticks([])
                if ch not in d["maps"]:
                    a.axis("off")
                    continue
                M, lag = d["maps"][ch]
                pad = np.pad(M, HALF, constant_values=np.nan)[d["y0"]:d["y0"] + 2 * HALF + 1,
                                                              d["x0"]:d["x0"] + 2 * HALF + 1]
                v = np.nanmax(np.abs(pad))
                ext = [-(HALF + .5) * 32, (HALF + .5) * 32, (HALF + .5) * 32, -(HALF + .5) * 32]
                a.imshow(pad, cmap="coolwarm", vmin=-v, vmax=v, extent=ext, interpolation="nearest")
                py, px = PC.get(c, (d["y0"], d["x0"]))
                if np.hypot(py - d["y0"], px - d["x0"]) > 2:          # pipeline position off (cells 75, 209)
                    py, px = d["y0"], d["x0"]
                a.plot((px - d["x0"]) * 32, (py - d["y0"]) * 32, "+", color="black", ms=9, mew=1.4)
                q = P[(P.cell == c) & (P.channel == ch)]
                txt = ", ".join(f"{r.polarity} {r.location[0]} {r.lag_ms:.0f}" for r in q.itertuples()) or "none"
                a.set_title(f"{LAB[ch]} @ {lag:.0f} ms", fontsize=7.5, color=LINE[ch] if ch != "white" else "black")
                a.text(0.5, -0.04, txt, transform=a.transAxes, ha="center", va="top", fontsize=6.5)
        fig.suptitle(f"03/12/2026 cells with a white RF and >= 1 colour RF ({pg + 1}-{pg + len(page)} of {len(cells)}). "
                     "Left: STA time courses averaged over the white centre and over the white surround ring "
                     "(z units; grey = +-3 SD noise).\nRight: each channel's map at its own strongest time "
                     "(red = ON, blue = OFF; + = white RF centre from the RF pipeline; 640 um wide)."
                     "\nUnder maps: inputs found (z > 5): polarity, c = centre / s = surround, lag (ms)",
                     fontsize=9, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(OUT / f"cells_page_{pg // PER_PAGE + 1:02d}.png", dpi=85)
        plt.close(fig)
    print("pages", int(np.ceil(len(cells) / PER_PAGE)))

    # ---------- summary ----------
    N = len(cells)
    fig, axs = plt.subplots(len(CH), 3, figsize=(16, 3.4 * len(CH)), gridspec_kw=dict(width_ratios=[1.1, 1.3, 1.5]))
    th = np.linspace(0, 2 * np.pi, 200)
    print(f"\npercent of cells (n = {N}) with each input:")
    for i, ch in enumerate(CH):
        q = P[P.channel == ch]
        a = axs[i, 0]
        a.plot(np.cos(th), np.sin(th), color="black", lw=1)
        a.plot((1 + 160 / 72) * np.cos(th), (1 + 160 / 72) * np.sin(th), color="black", lw=0.8, ls="--")
        for pol, col in (("OFF", OFF_C), ("ON", ON_C)):
            s = q[q.polarity == pol]
            a.scatter(s.dx_um / s.r_centre, s.dy_um / s.r_centre, s=14, color=col, alpha=0.7, lw=0,
                      label=f"{pol} (n = {len(s)})")
        a.set_aspect("equal"); a.set_xlim(-3.4, 3.4); a.set_ylim(3.4, -3.4)
        a.set_xticks([]); a.set_yticks([])
        a.set_ylabel(LAB[ch], fontsize=12, fontweight="bold", color=LINE[ch] if ch != "white" else "black")
        a.legend(frameon=False, fontsize=8, loc="upper right")
        if i == 0:
            a.set_title("WHERE: input centroids relative to the white centre\n(units of each cell's centre radius;\n"
                        "circle = centre edge, dashed = ring edge)", fontsize=9)
        a = axs[i, 1]
        cats = [("OFF", "centre"), ("OFF", "surround"), ("ON", "centre"), ("ON", "surround")]
        vals = [100 * q[(q.polarity == p) & (q.location == l)].cell.nunique() / N for p, l in cats]
        a.bar(range(4), vals, color=[OFF_C, OFF_C, ON_C, ON_C], edgecolor="black",
              hatch=["", "//", "", "//"])
        for k, v in enumerate(vals):
            a.text(k, v + 2, f"{v:.0f}%", ha="center", fontsize=8)
        a.set_xticks(range(4), ["OFF\ncentre", "OFF\nsurround", "ON\ncentre", "ON\nsurround"], fontsize=8)
        a.set_ylim(0, 115); a.spines[["top", "right"]].set_visible(False)
        a.set_ylabel("% of cells")
        if i == 0:
            a.set_title(f"HOW OFTEN (% of the {N} cells)", fontsize=9)
        print(f"  {ch:5s}", dict(zip([f"{p} {l}" for p, l in cats], np.round(vals))))
        a = axs[i, 2]
        bins = np.arange(-200, 211, 20)
        for (pol, loc_), col, ls in ((("OFF", "centre"), OFF_C, "-"), (("OFF", "surround"), OFF_C, "--"),
                                     (("ON", "centre"), ON_C, "-"), (("ON", "surround"), ON_C, "--")):
            s = q[(q.polarity == pol) & (q.location == loc_)].dlag_ms.dropna()
            if len(s):
                a.hist(s, bins, histtype="step", color=col, ls=ls, lw=1.6,
                       label=f"{pol} {loc_} (median {s.median():+.0f} ms)")
        a.axvline(0, color="black", lw=0.6)
        a.set_xlabel("peak time minus white centre peak (ms)\n<- slower (further before the spike) | faster ->", fontsize=8)
        a.legend(frameon=False, fontsize=7)
        a.spines[["top", "right"]].set_visible(False)
        if i == 0:
            a.set_title("WHEN: peak time relative to the white centre", fontsize=9)
    fig.suptitle(f"03/12/2026: chromatic inputs relative to the white RF ({N} cells with a white RF and >= 1 colour "
                 "RF; input = strongest ON or OFF signal within the surround ring's outer edge, z > 5)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "summary.png", dpi=100)
    print("\nmedian dlag (ms):\n", P.groupby(["channel", "polarity", "location"]).dlag_ms.median().unstack().to_string())


if __name__ == "__main__":
    main()
