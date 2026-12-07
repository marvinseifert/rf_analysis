"""
Figure B - full-field (scf / csteps / chirp) responses change across the recording (03/12/2026 Phase_00).

a  Fraction of responding cells that are ON (left) / OFF (right) to each LED, per scf block
b  Cell types per block (81 cells; ON, OFF, ON-OFF, opponent = ON in one wavelength group and OFF in another, weak)
c  Response-weighted mean wavelength of OFF and ON responses per cell, 0 / 92 / 230 min
d  The 6 categories: mean scf ON and OFF (all LEDs) at 0 / 92 / 230 min
(agreement between scf / csteps / chirp and block-to-block stability are in Figure E)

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
from scipy.stats import friedmanchisquare

from config import (BLOCK_C, BLOCK_LABEL, CACHE, GREY, GRID, INK, OFF_C, ON_C, ONOFF_C, SCF, WL, WL_COLOUR, clean, save)

SUB = "B_fullfield_changes"
TIMES = ["0", "92", "230", "406"]


def sig(v):
    m, s = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    return m if m > 2 * s and m > 2 else 0


def led_polarity(F, C):
    """Per block and LED: ON / OFF / ON-OFF counts among cells with a reliable scf response in that block."""
    resp = C.set_index(["family", "stim", "cell"]).resp
    S = F[F.fam == "scf"]
    S = S[[resp.get(("scf", s, c), False) for s, c in zip(S.stim, S.cell)]]
    rows = []
    for (b, c), x in S.groupby(["block", "cell"]):
        for w in WL:
            o, f = sig(x[f"on_{w}"].values), sig(x[f"off_{w}"].values)
            k = "ON" if o > 0 and o > 1.5 * f else "OFF" if f > 0 and f > 1.5 * o else "ON-OFF" if o > 0 and f > 0 else None
            if k:
                rows.append((b, w, k))
    return pd.DataFrame(rows, columns=["block", "wl", "type"]).groupby(["block", "wl"]).type.value_counts().unstack(fill_value=0)


def main():
    F = pd.read_pickle(CACHE / "fff_features.pkl")
    C = pd.read_pickle(CACHE / "fff_consistency.pkl")
    D = pd.read_pickle(CACHE / "categories.pkl")
    fig = plt.figure(figsize=(21, 11.5))
    gs = fig.add_gridspec(2, 12, height_ratios=[1, 1], hspace=.5, wspace=1.6)

    # a
    T = led_polarity(F, C)
    for j, (k, title) in enumerate([("ON", "a  Fraction of responding cells ON"), ("OFF", "   Fraction of responding cells OFF")]):
        a = fig.add_subplot(gs[0, 3 * j:3 * j + 3])
        for b in range(4):
            t = T.loc[b].reindex(WL).fillna(0)
            a.plot(range(8), t[k] / t.sum(1), "-o", color=BLOCK_C[b], lw=2, ms=4, label=BLOCK_LABEL[b])
        a.set_xticks(range(8)); a.set_xticklabels(WL, fontsize=8); a.set_xlabel("LED (nm), long -> short")
        a.set_ylim(0, 1); a.set_ylabel(f"fraction of responding cells {k}"); a.grid(axis="y", color=GRID, lw=.6); clean(a)
        a.set_title(title + ("\nUV / violet turn ON after the start" if k == "ON" else "\ngreen / blue stay mostly OFF"))
        if k == "ON":
            a.legend(frameon=False, fontsize=7.5, loc="upper left")

    # b
    a = fig.add_subplot(gs[0, 6:9])
    TY = [("OFF", OFF_C), ("ON-OFF", ONOFF_C), ("ON", ON_C), ("opponent", "#0b2f5e"), ("weak", "#cccccc")]
    bottom = np.zeros(4)
    for ty, col in TY:
        v = np.array([(D[f"type_{b}"] == ty).sum() for b in range(4)])
        a.bar(range(4), v, .7, bottom=bottom, color=col, edgecolor="white", label=ty)
        for i in range(4):
            if v[i] >= 6:
                a.text(i, bottom[i] + v[i] / 2, str(v[i]), ha="center", va="center", fontsize=8, color="white" if ty != "weak" else INK)
        bottom += v
    keep = [(D.type_0 == D[f"type_{b}"]).mean() for b in (1, 2)]
    a.set_xticks(range(4)); a.set_xticklabels(TIMES); a.set_xlabel("time in recording (min)"); a.set_ylabel("cells")
    a.set_ylim(0, 100); a.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center"); clean(a)
    a.set_title(f"b  Cell types per block ({len(D)} cells)\nsame type as at 0 min: {keep[0]:.0%} (92 min), {keep[1]:.0%} (230 min)")

    # c
    a = fig.add_subplot(gs[0, 9:12])
    for j, (k, col) in enumerate([("off", OFF_C), ("on", ON_C)]):
        X = D[[f"{k}_centroid_{b}" for b in range(3)]].dropna()
        m, s = X.mean(), X.sem()
        a.errorbar(np.arange(3) + (j - .5) * .08, m, s, color=col, marker="o", lw=2, capsize=3,
                   label=f"{k.upper()} (n = {len(X)}; difference between blocks p = {friedmanchisquare(*X.T.values).pvalue:.0g})")
    a.set_xticks(range(3)); a.set_xticklabels(TIMES[:3]); a.set_xlabel("time in recording (min)")
    a.set_ylabel("response-weighted mean wavelength (nm)"); a.legend(frameon=False, fontsize=7.5, loc="lower right"); clean(a)
    a.set_title("c  Responses shift to longer wavelengths\n(mostly OFF, and mostly by 92 min)")

    # d categories
    cats = sorted(D.cat.unique())
    for i, cat in enumerate(cats):
        a = fig.add_subplot(gs[1, 2 * i:2 * i + 2])
        g = D[D.cat == cat]
        for k, col in (("on", ON_C), ("off", OFF_C)):
            v = np.array([g[[f"{k}{w}_{b}" for w in WL]].clip(lower=0).mean(1) for b in range(3)]).T
            a.errorbar(range(3), v.mean(0), v.std(0) / np.sqrt(len(v)), color=col, marker="o", lw=2, capsize=2, label=k.upper())
        a.set_xticks(range(3)); a.set_xticklabels(TIMES[:3]); a.set_ylim(bottom=0); clean(a)
        a.set_title(f"{'d  ' if i == 0 else ''}{cat}\n(n = {len(g)})", fontsize=8.5)
        if i == 0:
            a.set_ylabel("scf response (Hz, mean of 8 LEDs)"); a.legend(frameon=False, fontsize=7.5)
        a.set_xlabel("min", fontsize=8)
    fig.suptitle("Figure B  03/12/2026: full-field responses change across the recording (scf at 0, 92, 230 and 406 min; "
                 "92 min = 44 s after 70 min of white noise, 230 min = 2 min after the colour noise)", fontsize=12, x=.01, ha="left")
    fig.subplots_adjust(left=.04, right=.99, top=.86, bottom=.07)
    save(fig, "fig_B_fullfield_changes", SUB)


if __name__ == "__main__":
    main()
