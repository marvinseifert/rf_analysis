"""
Figure F11 (8 Dec 2026, layout A agreed with Laura): starting from what each cell did in the scf, did its STA predict the
direction? Population level, the 4 colour-noise LEDs (610, 500, 420, 365 nm) pooled.

scf at 230 min (right after the colour noise), all 5 repeats (the first-flash artefact only affects 660 nm, not used).
Clear scf response = ON minus OFF (Hz, 0-0.5 s after light on / off vs the 0.5 s before) with |t| > 2.78 over the 5
repeats (p < 0.05), in cells that respond reliably to the scf at 230 min (fff_consistency resp).
STA direction = the largest lobe (-300..-50 ms) of the STA summed within 64 um of the RF centre (centre only) or within
256 um (centre + surround), |z| > 3 (8 Dec: both shown, to compare);
colour STA = the same LED's STA, white STA = the white-noise STA (one direction for all LEDs).
Reads CACHE/scf_pred.pkl (build_06), fff_features.pkl, fff_consistency.pkl (build_01).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CACHE, INK, OFF_C, ON_C, clean, save

L4 = ["610", "500", "420", "365"]
STIM, ZP, TCRIT = 16, 3, 2.78
SAME, OPP, NONE = "#2e9e6a", "#b30000", "#dddddd"


def main():
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pz = {sc: p[p.scale == sc].set_index(["cell", "channel"]).lobe_z for sc in ("centre", "wide")}
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    resp = set(cons[(cons.family == "scf") & (cons.stim == STIM) & cons.resp].cell)
    d = f[(f.fam == "scf") & (f.stim == STIM) & f.cell.isin(resp)]

    rows = []
    for l in L4:
        net = (d[f"on_{l}"] - d[f"off_{l}"]).groupby(d.cell)
        m = net.mean()
        t = m / (net.std(ddof=1) / np.sqrt(net.count()) + 1e-9)
        for c in m.index[t.abs() > TCRIT]:
            rows.append(dict(led=l, cell=c, scf=1 if m[c] > 0 else -1,
                             **{f"{who}_{sc}": pz[sc].get((c, l if who == "colour" else "white"), np.nan)
                                for who in ("colour", "white") for sc in ("centre", "wide")}))
    r = pd.DataFrame(rows)

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.76, top=0.82, bottom=0.22, wspace=0.1)
    BARS = [("colour_centre", "colour\ncentre\n(64 µm)"), ("colour_wide", "colour\n+ surround\n(256 µm)"),
            ("white_centre", "white\ncentre\n(64 µm)"), ("white_wide", "white\n+ surround\n(256 µm)")]
    for ax, (sgn, lab, col) in zip(axs, [(1, "ON", ON_C), (-1, "OFF", OFF_C)]):
        x = r[r.scf == sgn]
        n = len(x)
        for k0, (who, _) in enumerate(BARS):
            k = k0 + (0.4 if k0 >= 2 else 0)
            z = x[who]
            same = int(((z.abs() > ZP) & (np.sign(z) == sgn)).sum())
            opp = int(((z.abs() > ZP) & (np.sign(z) == -sgn)).sum())
            none = n - same - opp
            bottom = 0
            for v, c in ((same, SAME), (opp, OPP), (none, NONE)):
                ax.bar(k, 100 * v / n, bottom=bottom, color=c, width=0.6)
                if v:
                    ax.text(k, bottom + 50 * v / n, f"{v}", ha="center", va="center", fontsize=10,
                            color="white" if c != NONE else INK, fontweight="bold")
                bottom += 100 * v / n
            ax.text(k, 102, f"{100 * same / n:.0f}%", ha="center", va="bottom", fontsize=11, fontweight="bold",
                    color=SAME)
        ax.set_xticks([0, 1, 2.4, 3.4], [b[1] for b in BARS], fontsize=8.5)
        ax.set_xlim(-0.6, 4.0); ax.set_ylim(0, 115)
        ax.set_title(f"Cell responded {lab} in the scf\n(n = {n} cell × LED)", fontsize=11.5, color=col, pad=10)
        clean(ax)
    axs[0].set_ylabel("% of scf responses")
    axs[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (SAME, OPP, NONE)],
                  labels=["STA predicted the same direction", "STA predicted the opposite", "STA had no clear direction"],
                  frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(2.12, 1.0))
    fig.text(0.775, 0.22,
             "scf at 230 min (right after the colour noise),\nall 5 repeats; LEDs 610, 500, 420 and 365 nm\npooled "
             f"({r.cell.nunique()} cells).\n\nClear scf response: ON minus OFF, |t| > 2.78\nover the 5 repeats.\n\n"
             "STA direction: largest lobe of the STA summed\nwithin 64 µm (centre) or 256 µm (centre +\nsurround) of the RF centre, |z| > 3.\n"
             "Colour STA = that LED; white STA = the\nwhite-noise STA (same for every LED).",
             fontsize=8.5, color=INK, va="bottom")
    fig.suptitle("Does the direction of the RF predict the scf response? Centre only vs centre + surround; % = predicted "
                 "the same direction", x=0.06, ha="left", fontsize=12)
    save(fig, "fig_F11_sta_vs_scf_same_leds", "F_white_vs_colour_prediction")
    for sgn in (1, -1):
        x = r[r.scf == sgn]
        for who, _ in BARS:
            z = x[who]
            print(sgn, who, len(x), int(((z.abs() > ZP) & (np.sign(z) == sgn)).sum()),
                  int(((z.abs() > ZP) & (np.sign(z) == -sgn)).sum()))


if __name__ == "__main__":
    main()
