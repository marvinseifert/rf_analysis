"""
Figure for surround_ring_test.py (9 Dec 2026): ON surround strength in the white STA of OFF-centre cells, by csteps class.
Area-weighted ring / centre = (ring signal opposite to the centre per pixel / |centre| per pixel) x (ring area / centre
area, 21) - a rough linear estimate of how much a full-field step drives the ON surround relative to the OFF centre
(> 1: surround could win). Open symbols: RF within 250 um of the stimulus edge (ring partly outside).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
AREA = (250 ** 2 - 100 ** 2) / 50 ** 2
GROUPS = [("OFF", "OFF only", "#2580e0"), ("ON-OFF", "ON-OFF", "#8c8c8c"), ("ON", "ON only", "#f2a900")]


def main():
    R = pd.read_csv(OUT / "surround_ring_test.csv")
    R = R[R.centre_sign == "OFF"].copy()
    R["aw"] = R.antagonism * AREA
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, (col, ylab, log) in zip(axs, (("aw", "ON surround / OFF centre (area-weighted)", True),
                                          ("ring_opp_z", "ON surround ring signal (z vs far rings)", False))):
        for k, (g, lab, c) in enumerate(GROUPS):
            x = R[R.csteps == g]
            jit = np.random.default_rng(k).uniform(-0.18, 0.18, len(x))
            v = x[col].clip(lower=0.05) if log else x[col]
            ax.scatter(k + jit[~x.near_edge.values], v[~x.near_edge.values], s=22, color=c, alpha=0.8)
            ax.scatter(k + jit[x.near_edge.values], v[x.near_edge.values], s=22, facecolors="none", edgecolors=c)
            ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color="black", lw=2)
            ax.text(k, ax.get_ylim()[1] if False else (np.nanmax(v) * (1.4 if log else 1.08)), f"n = {len(x)}\nmedian {np.median(x[col]):.2f}",
                    ha="center", fontsize=8.5)
        if log:
            ax.set_yscale("log"); ax.axhline(1, color="#999", ls="--", lw=1)
            ax.text(2.45, 1.05, "surround = centre", fontsize=8, color="#777", ha="right", va="bottom")
        else:
            ax.axhline(3, color="#999", ls=":", lw=1)
        ax.set_xticks(range(3), [f"{lab}\n(csteps)" for _, lab, _ in GROUPS])
        ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
    a, b, c = (R[R.csteps == g].aw for g, _, _ in GROUPS)
    p1 = stats.mannwhitneyu(c, a, alternative="greater")[1]; p2 = stats.mannwhitneyu(c, b, alternative="greater")[1]
    p3 = stats.mannwhitneyu(b, a, alternative="greater")[1]
    axs[0].set_title(f"a  ON surround vs OFF centre in the white STA\n    ON > OFF p = {p1:.3f}, ON > ON-OFF p = {p2:.3f}, "
                     f"ON-OFF > OFF p = {p3:.2f}", loc="left", fontsize=10.5)
    axs[1].set_title("b  Strength of the ON surround ring (dotted: z = 3)", loc="left", fontsize=10.5)
    fig.suptitle("Cells with OFF white STAs: is the ON surround stronger in cells that respond ON to full-field steps? "
                 "(open = RF near the stimulus edge)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "surround_ring_test.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
