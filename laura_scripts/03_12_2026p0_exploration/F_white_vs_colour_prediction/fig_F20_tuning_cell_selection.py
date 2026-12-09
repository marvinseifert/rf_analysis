"""
Figure F20 (9 Dec 2026, Laura): does the OFF recovery after the noise depend on which cells are included?
scf (repeats 2-5) and csteps OFF / ON tuning at 0, 92/95 and 230/232 min for three cell selections:
  1. all sorted cells (no response criterion)
  2. cells responsive at the START block (repeat-reliable, p < 0.01, >= 20 spikes; fff_consistency.pkl)
  3. cells responsive in ALL of the 0 / 92 / 230 min blocks (the F9 selection)
Reads CACHE/fff_features.pkl and fff_consistency.pkl (B_fullfield_changes/build_01). Mean ± SEM over cells.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CACHE, CON, GREY, WL, WL_COLOUR, clean, save

LEV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
FAM = {"scf": dict(blocks={0: "0 min", 7: "92 min", 16: "230 min"},
                   off=[f"off_{w}" for w in WL], on=[f"on_{w}" for w in WL], x=np.arange(8), xl=[str(w) for w in WL],
                   xlab="LED (nm)"),
       "csteps": dict(blocks={1: "4 min", 8: "95 min", 17: "232 min"},
                      off=[f"step_{-l}" for l in LEV], on=[f"step_{l}" for l in LEV], x=np.array(LEV),
                      xl=[str(l) for l in LEV], xlab="contrast (%)")}
BLOCK_C = ["#9dc8f7", "#7a7a7a", "#1b64be", "#0b2f5e"]


def main():
    F = pd.read_pickle(CACHE / "fff_features.pkl")
    # artefact: population burst in csteps stim 27 repeat 1 just before the -40% step (see adaptation_protocol_checks)
    F.loc[(F.stim == 27) & (F.rep == 0), "step_-40"] = np.nan
    C = pd.read_pickle(CACHE / "fff_consistency.pkl")
    fig = plt.figure(figsize=(20, 11))
    for row, (fam, sp) in enumerate(FAM.items()):
        stims = list(sp["blocks"])
        d = F[(F.fam == fam) & F.stim.isin(stims)]
        if fam == "scf":
            d = d[d.rep > 0]
        c = C[C.family == fam]
        sel = {"all sorted cells": set(d.cell),
               "responsive at the start": set(c[(c.stim == stims[0]) & c.resp].cell),
               "responsive at 0, 92 and 230 min": set.intersection(*[set(c[(c.stim == s) & c.resp].cell) for s in stims[:3]])}
        for j, (lab, cells) in enumerate(sel.items()):
            for k, (key, sgn) in enumerate((("off", "OFF"), ("on", "ON"))):
                ax = fig.add_axes([0.05 + (2 * j + k) * 0.158, 0.56 - row * 0.47, 0.13, 0.33])
                for b, (s, bl) in enumerate(sp["blocks"].items()):
                    pc = d[(d.stim == s) & d.cell.isin(cells)].groupby("cell")[sp[key]].mean()
                    ax.errorbar(sp["x"], pc.mean(), pc.sem(), color=BLOCK_C[b], marker="o", ms=3, lw=1.5, capsize=1.5,
                                ls="--" if b == 3 else "-", label=bl)
                ax.axhline(0, color=GREY, lw=0.6)
                ax.set_xticks(sp["x"], sp["xl"], fontsize=6.5, rotation=90 if fam == "scf" else 0)
                if fam == "scf":
                    for t, col in zip(ax.get_xticklabels(), WL_COLOUR):
                        t.set_color(col)
                ax.set_xlabel(sp["xlab"], fontsize=8)
                ax.set_ylim(-2, 16 if fam == "scf" else 20)
                if j == 0 and k == 0:
                    ax.set_ylabel(f"{fam}: response (Hz)")
                    ax.legend(frameon=False, fontsize=7.5)
                ax.set_title(f"{fam} {sgn}: {lab}\n(n = {len(cells)})", loc="left", fontsize=9,
                             color="#2580e0" if sgn == "OFF" else "#b07800")
                clean(ax)
    fig.suptitle("03/12/2026: scf and csteps tuning at each presentation for three cell selections (does the OFF recovery "
                 "depend on which cells are included?)", x=0.05, ha="left", fontsize=12.5)
    fig.text(0.05, 0.01, "scf repeats 2-5; csteps all 3 repeats. Response = Hz change 0-0.5 s after the step vs the 0.5 s "
             "before. Mean ± SEM over cells.", fontsize=8.5)
    save(fig, "fig_F20_tuning_cell_selection", "F_white_vs_colour_prediction")
    for fam, sp in FAM.items():
        stims = list(sp["blocks"])
        d = F[(F.fam == fam) & F.stim.isin(stims)]
        d = d[d.rep > 0] if fam == "scf" else d
        cols = [f"off_{w}" for w in [535, 500, 460, 420, 365]] if fam == "scf" else sp["off"]
        for lab, cells in (("all", set(d.cell)),):
            v = [d[(d.stim == s) & d.cell.isin(cells)].groupby("cell")[cols].mean().mean(1).mean() for s in stims]
            print(fam, "OFF (scf 535-365) all cells, per block:", [round(x / v[0], 2) for x in v])


if __name__ == "__main__":
    main()
