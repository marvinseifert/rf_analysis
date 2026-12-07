"""
Figure E - practical points: settling, stimulus order and a suggested protocol (03/12/2026 Phase_00).

a  ON/OFF index per scf repeat within each block: the ON shift after the white noise fades within ~1.5 min
b  Do scf, csteps and chirp change the same way? Spearman rho of each cell's change in ON/OFF balance per step
c  How well is each cell's ON/OFF balance kept from one block to the next? (scf, csteps, chirp; chirp played last)
d  Suggested protocol (text)
Reads CACHE: fff_features.pkl, fff_consistency.pkl (build_01), categories.pkl (build_02).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import BLOCK_C, BLOCK_LABEL, CACHE, GREY, GRID, INK, WL, clean, save

SUB = "E_practical"
STEPS = [(0, 1, "0 -> 92"), (1, 2, "92 -> 230"), (2, 3, "230 -> 406"), (0, 2, "0 -> 230")]
STIM_C = {"scf": "#9dc8f7", "csteps": "#1b64be", "chirp": "#2e9e6a"}
COLS = {"scf": "oi", "csteps": "cs_oi", "chirp": "chf"}


def rho(x, y):
    ok = x.notna() & y.notna()
    return spearmanr(x[ok], y[ok]).correlation


def main():
    F = pd.read_pickle(CACHE / "fff_features.pkl")
    C = pd.read_pickle(CACHE / "fff_consistency.pkl")
    D = pd.read_pickle(CACHE / "categories.pkl")
    fig = plt.figure(figsize=(20, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, .85], hspace=.45, wspace=.28)

    # a
    resp = C.set_index(["family", "stim", "cell"]).resp
    X = F[F.fam == "scf"].copy()
    X = X[[resp.get(("scf", s, c), False) for s, c in zip(X.stim, X.cell)]]
    on = X[[f"on_{w}" for w in WL]].clip(lower=0).sum(1)
    off = X[[f"off_{w}" for w in WL]].clip(lower=0).sum(1)
    X["oi"] = (on - off) / (on + off + 1e-9)
    a = fig.add_subplot(gs[0, 0])
    for b in range(4):
        y = X[X.block == b].groupby("rep").oi.agg(["mean", "sem"])
        a.errorbar(y.index + 1, y["mean"], y["sem"], color=BLOCK_C[b], marker="o", lw=2, capsize=2, label=BLOCK_LABEL[b])
    a.axhline(0, color=GREY, lw=.8); a.grid(axis="y", color=GRID, lw=.6)
    a.set_xticks(range(1, 6)); a.set_xlabel("scf repeat within the block (32 s each)"); a.set_ylabel("scf ON/OFF index (mean +- sem over cells)")
    a.legend(frameon=False, fontsize=8); clean(a)
    a.set_title("a  Within a block: the ON shift after the white noise\nfades over the first ~3 repeats (~1.5 min)")

    # b
    a = fig.add_subplot(gs[0, 1])
    pairs = [("scf", "csteps"), ("chirp", "csteps"), ("chirp", "scf")]
    for k, (p, q) in enumerate(pairs):
        v = [rho(D[f"{COLS[p]}_{b1}"] - D[f"{COLS[p]}_{b0}"], D[f"{COLS[q]}_{b1}"] - D[f"{COLS[q]}_{b0}"]) for b0, b1, _ in STEPS]
        a.bar(np.arange(4) + (k - 1) * .26, v, .24, color=["#1b64be", "#2e9e6a", "#9dc8f7"][k], label=f"{p} vs {q}")
    a.set_xticks(range(4)); a.set_xticklabels([s[2] for s in STEPS]); a.set_xlabel("blocks compared (min)"); a.set_ylim(0, 1)
    a.set_ylabel("agreement of each cell's change (Spearman rho)"); a.legend(frameon=False, fontsize=8); clean(a)
    a.set_title("b  The ON/OFF changes are the same in all three stimuli\n(chirp agrees best with csteps: both modulate around grey)")

    # c
    a = fig.add_subplot(gs[0, 2])
    for k, stim in enumerate(["scf", "csteps", "chirp"]):
        v = [rho(D[f"{COLS[stim]}_{b0}"], D[f"{COLS[stim]}_{b1}"]) for b0, b1, _ in STEPS]
        a.bar(np.arange(4) + (k - 1) * .26, v, .24, color=STIM_C[stim], label=stim)
    a.axhline(0, color=GREY, lw=.8); a.set_xticks(range(4)); a.set_xticklabels([s[2] for s in STEPS]); a.set_xlabel("blocks compared (min)")
    a.set_ylabel("rho of ON/OFF balance between blocks"); a.legend(frameon=False, fontsize=8); clean(a)
    a.set_title("c  The chirp (always played last) is the most stable\nfrom block to block (partly because only cells locked\nto the sine are included)")

    # d protocol
    a = fig.add_subplot(gs[1, :])
    a.axis("off")
    a.set_title("d  Suggested protocol (from 03/12/2026 and the cross-recording comparison, Figure C)", fontsize=11)
    boxes = [("Settle", "~1 h on the chip in darkness\n(dark adaptation; RPE-on\ndissection if possible)", "#e6eefb"),
             ("Full-field block", "scf -> csteps -> chirp\n(same order every time;\nignore the first scf repeat)", "#fff2cc"),
             ("Noise", "white / colour / 4px noise\nRF polarity reflects the\nretina's state at that time", "#eeeeee"),
             ("Gap", "a few minutes of grey or\ndark before the next scf\n(post-noise ON shift)", "#e6f4ea"),
             ("Full-field block", "repeat scf -> csteps -> chirp\nafter each long noise", "#fff2cc"),
             ("Bookkeeping", "note chip / headstage moves\n(unit identity breaks);\nkeep temperature stable", "#eeeeee")]
    for i, (h, t, col) in enumerate(boxes):
        x0 = .01 + i * .165
        a.add_patch(plt.Rectangle((x0, .25), .15, .6, color=col, transform=a.transAxes))
        a.text(x0 + .075, .78, h, ha="center", va="top", fontsize=10.5, color=INK, fontweight="bold", transform=a.transAxes)
        a.text(x0 + .075, .62, t, ha="center", va="top", fontsize=9, color=INK, transform=a.transAxes, linespacing=1.4)
        if i < len(boxes) - 1:
            a.annotate("", xy=(x0 + .163, .55), xytext=(x0 + .152, .55), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color=GREY))
    a.text(.01, .08, "Colour balance needs ~2-3 h to settle (Figure C b); white-noise RFs in 03/12 were all OFF while full-field responses were mixed "
           "(Figure D), so compare RF polarity only between stimuli shown in the same state.", fontsize=9, color=INK, transform=a.transAxes)
    fig.suptitle("Figure E  Settling, stimulus order and a suggested protocol", fontsize=13, x=.01, ha="left")
    fig.subplots_adjust(left=.05, right=.99, top=.88, bottom=.03)
    save(fig, "fig_E_practical", SUB)


if __name__ == "__main__":
    main()
