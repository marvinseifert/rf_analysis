"""
Figure G1 (9 Dec 2026): reverse correlation of the 4px 660 nm moving bar (03/12/2026 stim 25, 356-401 min, 2 repeats).
a  whole-map search: number of cells whose map peak beats 30 time-shifted controls (p < 0.05), whose repeat-1 and
   repeat-2 maps agree (p < 0.05), and both - vs the number expected by chance (5%)
b  targeted test at each cell's known 32px-noise RF (mean of the map within 64 um, vs 64 um disks > 300 um away on the
   same map): p-value distribution (uniform = no responses)
c  maps of the 6 best ON candidates from b (pooled repeats, repeat 1, repeat 2; + = noise RF centre; +-320 um)
Reads CACHE/bar4px_stats.pkl, bar4px_maps.npz, bar4px_rf_location_test.pkl (build_14 + RF-location test).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CACHE, GREY, INK, OFF_C, ON_C, clean, save


def main():
    S = pd.read_pickle(CACHE / "bar4px_stats.pkl")
    D = pd.read_pickle(CACHE / "bar4px_rf_location_test.pkl")
    z = np.load(CACHE / "bar4px_maps.npz"); cells = list(z["cells"])
    p = pd.read_pickle(CACHE / "scf_pred.pkl"); loc = p[p.scale == "centre"].groupby("cell")[["y", "x"]].first()
    n = S.cell.nunique()
    fig = plt.figure(figsize=(18, 11))
    ax = fig.add_axes([0.05, 0.6, 0.27, 0.3])
    labs = ["map peak beats\ntime-shifted controls", "repeat 1 and 2\nmaps agree", "both"]
    for k, (pol, col) in enumerate((("ON", ON_C), ("OFF", OFF_C))):
        x = S[S.pol == pol]
        v = [(x.p_peak < 0.05).sum(), (x.p_rep < 0.05).sum(), ((x.p_peak < 0.05) & (x.p_rep < 0.05)).sum()]
        ax.bar(np.arange(3) + (k - 0.5) * 0.36, v, 0.34, color=col, label=f"{pol} bar")
        for i, vv in enumerate(v):
            ax.text(i + (k - 0.5) * 0.36, vv + 0.3, str(int(vv)), ha="center", fontsize=9)
    ax.axhline(0.05 * n, color=INK, ls="--", lw=1)
    ax.text(2.45, 0.05 * n + 0.4, f"chance\n(5% of {n})", fontsize=8, ha="right")
    ax.set_xticks(range(3), labs, fontsize=8.5); ax.set_ylabel("cells")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("a  Whole-map search: no cell passes both tests", loc="left", fontsize=10.5)
    clean(ax)
    ax = fig.add_axes([0.40, 0.6, 0.25, 0.3])
    for pol, col in (("ON", ON_C), ("OFF", OFF_C)):
        x = D[D.pol == pol].p.dropna()
        ax.hist(x, bins=np.linspace(0, 1, 21), histtype="step", lw=2, color=col,
                label=f"{pol}: {int((x < 0.05).sum())}/{len(x)} cells p < 0.05")
    ax.axhline(len(D) / 2 / 20, color=INK, ls="--", lw=1, label="flat = no responses")
    ax.set_xlabel("p at the cell's noise RF"); ax.set_ylabel("cells")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("b  Targeted test at each cell's 32px-noise RF\n    (cells with a noise RF)", loc="left", fontsize=10.5)
    clean(ax)
    fig.text(0.70, 0.88, "In short", fontsize=11, fontweight="bold", va="top")
    fig.text(0.70, 0.85, "- No cell gives a bar map that is both above\n  chance and the same in the two repeats.\n"
             "- At the known RF positions, ~7% of cells reach\n  p < 0.05 for ON and ~4% for OFF: about chance.\n"
             "- The best candidates (c) change only ~0.2-2 Hz\n  and are not consistent across the repeats.\n"
             "- Cells with 4px-noise RFs (58, 282, 14, 135)\n  show nothing.\n"
             "- Caveats: thin, slow bar (8 um, 26 um/s), 2 repeats,\n  late in the recording (356-401 min) when ON\n"
             "  responses were nearly gone (406 min scf).", fontsize=9.5, va="top", family="monospace")
    top = D[D.pol == "ON"].sort_values("z_at_rf", ascending=False).head(6)
    for r_i, (_, r) in enumerate(top.iterrows()):
        i = cells.index(r.cell)
        cy, cx = (loc.y[r.cell] * 16 + 8) / 8, (loc.x[r.cell] * 16 + 8) / 8
        for j, (m, lab) in enumerate(((z["ON"][i], "pooled"), (z["ON_rep"][i, 0], "repeat 1"), (z["ON_rep"][i, 1], "repeat 2"))):
            ax = fig.add_axes([0.05 + (r_i % 3) * 0.31 + j * 0.095, 0.29 - (r_i // 3) * 0.24, 0.085, 0.17])
            y0, x0 = int(round(cy)), int(round(cx))
            pad = np.pad(m, 20, constant_values=np.nan)[y0:y0 + 41, x0:x0 + 41]
            v = np.nanmax(np.abs(pad))
            ax.imshow(pad, cmap="coolwarm", vmin=-v, vmax=v, extent=[-328, 328, 328, -328])
            ax.plot(0, 0, "+", color="black", ms=7)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{'cell ' + str(int(r.cell)) + ', ' if j == 0 else ''}{lab}", fontsize=8, loc="left")
            if j == 0:
                ax.set_ylabel(f"z {r.z_at_rf:.1f}", fontsize=8)
    fig.text(0.05, 0.49, "c  Best ON candidates from b: bar map (Hz above the mean rate; own colour scale), "
             "+ = 32px-noise RF centre, +-320 um", fontsize=10.5)
    fig.suptitle("03/12/2026: reverse correlation of the 4px 660 nm moving bar - no reliably responding cells", x=0.05,
                 ha="left", fontsize=12.5)
    save(fig, "fig_G1_bar4px_reverse_correlation", "G_4px_bar_reverse_correlation")


if __name__ == "__main__":
    main()
