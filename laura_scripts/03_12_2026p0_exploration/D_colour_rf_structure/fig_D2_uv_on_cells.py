"""
Figure D2 - cells with UV ON input beside an OFF RF centre, and how that explains ON responses to full-field light.

One row per example cell:
  white-noise map (20-90 min), 500 nm map and 365 nm map (colour noise sets A-D pooled, 133-230 min) at each map's own peak;
  + = OFF centre, x = strongest 365 nm ON spot within 250 um;
  STA time course in the OFF centre (60 um disk) and at the UV ON spot, 500 vs 365 nm (z vs the pre-spike part);
  scf responses at 0 / 92 / 230 min (one scale per cell; LED shading 660 -> 365 nm);
  scf ON and OFF tuning at 92 and 230 min (the blocks either side of the colour noise).
Bottom: scf ON responses to 420 + 365 nm in cells with UV ON only in the ring around the 500 nm OFF centre vs the
other cells with a 500 nm OFF RF (same test as Figure D c).
8 Dec 2026: colour noise sets A-D pooled (set A only on 7 Dec).
Reads CACHE: uv_ring.pkl (build_03), fff_features.pkl, fff_consistency.pkl (build_01) + STA kernels.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.stats import mannwhitneyu

from config import (BLOCK_C, CACHE, COLOUR_A, GREY, GRID, INK, OFF_C, ON_C, ROOT, SCF, WHITE_32PX, WL, WL_COLOUR, clean, save)

SUB = "D_colour_rf_structure"
CELLS = [166, 38, 230, 60, 256, 29]
CENTRE_OVERRIDE = {166: (350, 27)}      # 166 has a weak 500 nm RF (QI 11): use its white-noise OFF centre
T = (np.arange(100) - 80) * 10


def kernel(folder, c):
    k = np.load(ROOT / folder / f"cell_{c}/kernel.npy").astype(np.float32)
    return k - k.mean(0, keepdims=True)


def classify(z, nullmax):
    th = np.quantile(nullmax, .95)
    i_on, i_off = np.argmax(z), np.argmin(z)
    return z[i_on] > th and (z[i_off] > -th or i_on > i_off)


def main():
    U = pd.read_pickle(CACHE / "uv_ring.pkl")
    F = pd.read_pickle(CACHE / "fff_features.pkl")
    C = pd.read_pickle(CACHE / "fff_consistency.pkl")
    P = C.set_index(["family", "stim", "cell"]).psth
    M = F[F.fam == "scf"].groupby(["block", "cell"]).mean(numeric_only=True)
    yy, xx = np.ogrid[:800, :1000]
    fig = plt.figure(figsize=(24, 3.1 * len(CELLS) + 4.5))
    gs = fig.add_gridspec(len(CELLS) + 1, 7, width_ratios=[1, 1, 1, 1.25, 2.3, 1.15, 1.15], height_ratios=[1] * len(CELLS) + [1.25],
                          hspace=.5, wspace=.3)
    for i, c in enumerate(CELLS):
        if c in CENTRE_OVERRIDE:
            y, x = CENTRE_OVERRIDE[c]
        else:
            u = U[U.cell == c].iloc[0]
            y, x = int(u.y), int(u.x)
        K = {"white": kernel(WHITE_32PX, c), "500": kernel(COLOUR_A["500"], c), "365": kernel(COLOUR_A["365"], c)}
        r = np.hypot(yy - y, xx - x)
        cen = r < 30
        tc365 = gaussian_filter1d(K["365"][:, (r >= 30) & (r < 125)].sum(1), 1)
        L365 = 60 + int(np.argmax(tc365[60:72]))                       # -200 .. -90 ms
        m = gaussian_filter(K["365"][L365], 10)
        m[(r < 30) | (r > 125)] = -np.inf
        oy, ox = np.unravel_index(np.argmax(m), m.shape)
        spot = np.hypot(yy - oy, xx - ox) < 30
        H = 175
        ys, xs = slice(max(y - H, 0), y + H), slice(max(x - H, 0), x + H)
        for j, (led, L) in enumerate([("white", None), ("500", None), ("365", L365)]):
            k = K[led]
            if L is None:
                L = 55 + int(np.argmax(np.abs(k[55:80, cen].mean(1))))
            mm = gaussian_filter(k[L], 4)[ys, xs]
            v = np.abs(mm).max()
            a = fig.add_subplot(gs[i, j])
            a.imshow(mm, cmap="RdBu_r", vmin=-v, vmax=v)
            a.plot(x - xs.start, y - ys.start, "+", color="k", ms=9, mew=1.5)
            a.plot(ox - xs.start, oy - ys.start, "x", color=ON_C, ms=9, mew=2.2)
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{led}{' noise' if led == 'white' else ' nm'}, {T[L]} ms", fontsize=9)
            if j == 0:
                a.set_ylabel(f"cell {c}", fontsize=11, fontweight="bold", color=INK)
        # time courses
        a = fig.add_subplot(gs[i, 3])
        for led, col in (("500", "darkcyan"), ("365", "#5b2c83")):
            for mask, ls in ((cen, "-"), (spot, "--")):
                tc = K[led][:, mask].mean(1)
                a.plot(T, tc / tc[:30].std(), color=col, ls=ls, lw=1.5, label=f"{led} nm {'centre' if ls == '-' else 'UV spot'}")
        a.axhline(0, color=GREY, lw=.8); a.axvline(0, color=GREY, ls=":"); a.set_xlim(-400, 100); clean(a)
        a.set_title("STA: centre (solid) vs UV spot (dashed)", fontsize=9)
        if i == 0:
            a.legend(frameon=False, fontsize=7, loc="lower left")
        # scf traces
        a = fig.add_subplot(gs[i, 4])
        ps = [P.get(("scf", s, c)) for s in SCF[:3]]
        mx = max(np.max(gaussian_filter1d(p, 1)) for p in ps if p is not None)
        for k_, col in enumerate(WL_COLOUR):
            a.axvspan(4 * k_, 4 * k_ + 2, color=col, alpha=.12, lw=0)
        for o, b in enumerate((2, 1, 0)):
            if ps[b] is not None:
                a.plot(np.arange(len(ps[b])) * .1, gaussian_filter1d(ps[b], 1) / mx * .9 + o, color=BLOCK_C[b], lw=1.2)
            a.text(-.4, o + .3, ["0", "92", "230"][b], ha="right", fontsize=8, color=BLOCK_C[b])
        a.set_xlim(0, 32); a.set_ylim(-.05, 3); a.set_yticks([]); clean(a, left=False)
        a.set_title(f"scf 660 -> 365 nm, bottom to top 0 / 92 / 230 min (peak {mx:.0f} Hz)", fontsize=9)
        # tuning
        for j, k in enumerate(("on", "off")):
            a = fig.add_subplot(gs[i, 5 + j])
            for b in (1, 2):
                if (b, c) in M.index:
                    a.plot(range(8), [M.loc[(b, c), f"{k}_{w}"] for w in WL], "-o", ms=3, color=BLOCK_C[b], lw=1.6, label=f"{[0, 92, 230][b]} min")
            a.axhline(0, color=GREY, lw=.8); a.set_xticks(range(8)); a.set_xticklabels(WL, fontsize=6.5, rotation=90)
            a.grid(axis="y", color=GRID, lw=.5); clean(a)
            a.set_title(f"scf light-{k.upper()} (Hz)", fontsize=9, color=ON_C if k == "on" else OFF_C)
            if i == 0 and j == 0:
                a.legend(frameon=False, fontsize=7.5)
    # population link
    rows = []
    for c, g in U.groupby("cell"):
        r365 = g[g.led == "365"].iloc[0]
        ring = classify(r365.gz, r365.null_gmax) and not classify(r365.dz, r365.null_dmax)
        for b in (1, 2):
            if (b, c) in M.index:
                rows.append(dict(cell=c, block=b, ring=ring, uv_on=np.mean([M.loc[(b, c), f"on_{w}"] for w in (420, 365)]),
                                 mid_on=np.mean([M.loc[(b, c), f"on_{w}"] for w in (535, 500)])))
    Q = pd.DataFrame(rows)
    for j, (col, lab) in enumerate((("uv_on", "scf ON to 420 + 365 nm (Hz)"), ("mid_on", "scf ON to 535 + 500 nm (Hz)"))):
        a = fig.add_subplot(gs[len(CELLS), 1 + 3 * j:3 + 3 * j])
        for k, b in enumerate((1, 2)):
            for m_, (sel, colr) in enumerate(((True, ON_C), (False, OFF_C))):
                v = Q[(Q.block == b) & (Q.ring == sel)][col]
                xpos = k * 2.6 + m_
                a.boxplot(v, positions=[xpos], widths=.6, showfliers=False, medianprops=dict(color=INK))
                a.scatter(np.full(len(v), xpos) + np.random.default_rng(k * 2 + m_).uniform(-.18, .18, len(v)), v, s=12, color=colr, alpha=.75)
            p = mannwhitneyu(Q[(Q.block == b) & Q.ring][col], Q[(Q.block == b) & ~Q.ring][col], alternative="greater").pvalue
            a.text(k * 2.6 + .5, a.get_ylim()[1] if False else Q[col].max() * 1.05, f"p = {p:.2g}", ha="center", fontsize=9)
        a.set_xticks([0, 1, 2.6, 3.6]); a.set_xticklabels(["UV ON in ring\n92 min", "others\n92 min", "UV ON in ring\n230 min", "others\n230 min"], fontsize=8.5)
        a.axhline(0, color=GREY, lw=.8); a.set_ylabel(lab); clean(a)
        n1 = Q[(Q.block == 1) & Q.ring].cell.nunique(); n0 = Q[(Q.block == 1) & ~Q.ring].cell.nunique()
        a.set_title(("Population: cells with UV ON beside the OFF centre (n = %d) vs other 500 nm OFF cells (n = %d)\n" % (n1, n0) if j == 0 else "Control: ")
                    + lab + " (one-sided: UV-ring cells larger)", fontsize=9.5)
    fig.suptitle("Figure D2  03/12/2026: UV ON input beside the OFF centre explains ON responses to full-field light. "
                 "The noise RF centre is OFF (mid wavelengths), a 365 nm ON region (x) lies beside it, and full-field UV / violet "
                 "flashes drive that ON region (colour noise sets A-D pooled)", fontsize=11.5, x=.01, ha="left", y=.995)
    fig.subplots_adjust(left=.04, right=.99, top=.95, bottom=.04)
    save(fig, "fig_D2_uv_on_cells", SUB)


if __name__ == "__main__":
    main()
