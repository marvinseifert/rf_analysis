"""
Figure F15 (8 Dec 2026): all cells from the F14 pages in one figure - the 17 chromatically opponent cells (grouped by
ON/OFF combination), cell 5 (ON at 420 + UV) and the all-OFF example (cell 14) - with the F13 overview panels on top.
Each row: covariance RFs (610 / 500 / 420 / 365 nm, white; signed by the STA, own max, coolwarm -1..1; QI on each; "no
covariance RF" below QI 10), STA at the RF centre (QI >= 10 channels), scf at 230 min = PSTH averaged over repeats 2-5.
Reuses the helpers of fig_F13 (data, signs, combinations) and fig_F14 (cell list).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from polarspike import Overview

from config import CACHE, COLOUR_NC, GREY, INK, OFF_C, ON_C, ROOT, WL, WL_COLOUR, clean, save
from fig_F13_white_vs_colour_summary import CH, CH_C, L4, LAGS, NAME, QI, ZP, groups, psth


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    cells_k = list(ks["cells"]); leds_k = [str(l) for l in ks["leds"]]
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pc = p[p.scale == "centre"]
    z = pc.pivot(index="cell", columns="channel", values="lobe_z")
    q = pc.pivot(index="cell", columns="channel", values="qi")
    G, signs = groups(z, q)
    rows = [(c, key) for key, cs in G.items() for c in sorted(cs)]
    rows.append((5, "ON at 420 + UV (ON in every colour with an RF)"))
    all_off = [c for c in z.index if all(q.loc[c, l] > QI and z.loc[c, l] < -ZP for l in L4)]
    best_off = max(all_off, key=lambda c: min(-z.loc[c, l] for l in L4))
    rows.append((best_off, f"all OFF example ({len(all_off)} cells OFF in all 4 colours)"))
    cds = xr.open_dataset(ROOT / COLOUR_NC)
    cchan = {str(ch).split("led_")[1].split("_")[0]: ch for ch in cds.channel.values}
    wds = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    rec = Overview.Recording.load(ROOT / "overview")

    n = len(rows)
    rh = 1.75
    fig = plt.figure(figsize=(18, 5.5 + rh * n))
    H = fig.get_figheight()
    # overview panels (as F13)
    ax = fig.add_axes([0.05, 1 - 4.7 / H, 0.26, 3.0 / H])
    for k, ch in enumerate(CH):
        sel = q[ch] > QI
        zz = z.loc[sel, ch]
        on, off = int((zz > ZP).sum()), int((zz < -ZP).sum())
        ax.bar(k - 0.18, on, 0.34, color=ON_C, label="ON" if k == 0 else None)
        ax.bar(k + 0.18, off, 0.34, color=OFF_C, label="OFF" if k == 0 else None)
        ax.text(k, 120, f"{100 * on / max(int(sel.sum()), 1):.0f}% ON\n(n = {int(sel.sum())})", ha="center", va="bottom",
                fontsize=8.5, color="#b07800" if on else GREY, fontweight="bold")
    ax.set_xticks(range(5), CH, fontsize=9)
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylabel("number of RFs (QI > 10)"); ax.set_ylim(0, 140); ax.set_xlabel("channel (nm)")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0, 0.62))
    ax.set_title("a  ON vs OFF RFs per channel", loc="left", fontsize=10.5, pad=22)
    clean(ax)
    ax = fig.add_axes([0.55, 1 - 4.7 / H, 0.25, 3.0 / H])
    keys = list(G)
    for k, key in enumerate(keys):
        ax.barh(k, len(G[key]), color="#2e9e6a", height=0.65)
        ax.text(len(G[key]) + 0.1, k, str(len(G[key])), va="center", fontsize=8.5)
    ax.set_yticks(range(len(keys)), keys, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("cells")
    ax.set_xlim(0, max(len(v) for v in G.values()) + 1.2)
    ax.set_title(f"b  The {len(signs)} chromatically opponent cells (all OFF in white)", loc="left", fontsize=10.5)
    clean(ax)

    top = 1 - 5.5 / H
    prev = None
    for i, (c, key) in enumerate(rows):
        y0 = top - (i + 1) * rh / H
        g = fig.add_gridspec(1, 9, left=0.05, right=0.99, top=y0 + rh / H - 0.42 / H, bottom=y0 + 0.2 / H, wspace=0.25,
                             width_ratios=[1, 1, 1, 1, 1, 0.1, 2.2, 0.1, 5.5])
        loc = pc[pc.cell == c].iloc[0]
        cx = (int(loc.x) * 16 + 8 - 500) * 2.0
        cy = (int(loc.y) * 16 + 8 - 400) * 2.0
        for j, ch in enumerate(CH):
            ax = fig.add_subplot(g[0, j])
            ds_, chan = (wds, wds.channel.values[0]) if ch == "white" else (cds, cchan[ch])
            m = ds_.cm_most_important.sel(cell_index=c, channel=chan, x=slice(cx - 320, cx + 320),
                                          y=slice(cy - 320, cy + 320)).values
            zc = z.loc[c, ch]
            cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("#f2f2f2")
            if np.isfinite(m).any() and np.nanmax(np.abs(m)) > 0:
                ax.imshow(np.sign(zc) * m / np.nanmax(np.abs(m)), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest",
                          extent=[-320, 320, 320, -320])
            else:
                ax.imshow(np.full((2, 2), np.nan), cmap=cmap, vmin=-1, vmax=1, extent=[-320, 320, 320, -320])
                ax.text(0.5, 0.5, f"QI {q.loc[c, ch]:.1f}\n< 10", transform=ax.transAxes, ha="center", va="center",
                        fontsize=6.5, color=GREY)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.2)
            sign = ("ON" if zc > 0 else "OFF") + ("" if abs(zc) > ZP else "?")
            ax.set_title(f"{ch}: {sign} (QI {q.loc[c, ch]:.0f})", fontsize=6.5, color=CH_C[ch], pad=2)
            if j == 0:
                head = f"cell {c}" + (f"   -   {key}" if key != prev else "")
                ax.text(0, 1.36, head, transform=ax.transAxes, fontsize=9, fontweight="bold" if key != prev else None,
                        color=INK)
        prev = key
        ax = fig.add_subplot(g[0, 6])
        S = ks["sta"][cells_k.index(c)]
        yy_, xx_ = np.ogrid[:S.shape[2], :S.shape[3]]
        disk = np.hypot(yy_ - int(loc.y), xx_ - int(loc.x)) * 32 <= 64
        for ch in CH:
            if q.loc[c, ch] < QI:
                continue
            ax.plot(LAGS, S[leds_k.index(ch)][:, disk].mean(1), color=CH_C[ch], lw=1.5 if ch == "white" else 1.0)
        ax.axhline(0, color=GREY, lw=0.5); ax.axvline(0, color=GREY, lw=0.5)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.set_title("STA at RF centre (up = ON)", fontsize=8.5, loc="left", pad=10)
        if i == n - 1:
            ax.set_xlabel("time before spike (ms)", fontsize=7.5)
        clean(ax)
        ax = fig.add_subplot(g[0, 8])
        for k2, col in enumerate(WL_COLOUR):
            ax.axvspan(4 * k2, 4 * k2 + 2, color=col, alpha=0.15, lw=0)
            if i == 0:
                ax.text(4 * k2 + 1, 1.0, str(WL[k2]), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=7, color=col)
        t, h = psth(rec, 16, c, [1, 2, 3, 4], 32)
        ax.plot(t, h, color=INK, lw=0.9)
        ax.set_xlim(0, 32); ax.set_ylim(bottom=0); ax.tick_params(labelsize=6); ax.set_ylabel("Hz", fontsize=7)
        if i == 0:
            ax.set_title("scf, 230 min (mean of repeats 2-5; coloured = LED on)", fontsize=8.5, loc="left", pad=10)
        if i == n - 1:
            ax.set_xlabel("time (s)", fontsize=7.5)
        clean(ax)
        print(c, flush=True)

    fig.suptitle("03/12/2026: all chromatically opponent cells, cell 5 and an all-OFF cell - RFs, STAs and scf at 230 min",
                 x=0.05, ha="left", fontsize=12.5)
    save(fig, "fig_F15_all_cells_scf230", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
