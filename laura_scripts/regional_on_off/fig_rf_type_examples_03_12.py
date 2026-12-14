"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): one example cell of white RF type A and one of type B
(types from fig_rf_types_03_12.py), white on top and the four colour channels underneath.

Per channel (row): OFF-peak RF map, ON-peak RF map (STA +-10 ms around the strongest negative / positive 16 um
annulus value within 480 um, -300..-30 ms; each map on its own scale), radius x time (16 um annuli; colour scale
saturates at half the channel's largest value so the weaker ON is visible), and the centre (0-48 um) and surround
(112-240 um, x 5) time courses in z units.
Data: ring cache of fig_ring_structure_03_12.py (16 um blocks, z units, centred on the white pipeline centre).
White noise 20-90 min, colour noise 133-230 min.
Defaults: type A = cell 20 (no colour has a fast ON), type B = cell 203 (red + green / blue fast ON); both fully inside
the stimulus (cell 14 was the first choice but sits on the stimulus edge: 27 % of its 240 um disk is missing).
A warning is printed in the row title if > 5 % of the 240 um disk is outside the stimulus.
Usage: python fig_rf_type_examples_03_12.py [--cells 20 203]
Output: Box .../colour_vs_white_03_12/rf_type_examples_03_12_<A>_<B>.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402

OUT = F.OUT.parent
L = F.LAGS
SHOW = (L >= -400) & (L <= 0)
CROP = 320                     # um shown around the centre in the maps
SUR_X = 5


def panel_row(ax, z, rr, info, ch, row_types, t):
    a_off, a_on, a_rt, a_tc = ax
    ext = 16 * F.NB / 2
    off_m, off_ms, on_m, on_ms, ratio = F.peak_maps(z, rr)
    for a, m, title in ((a_off, off_m, f"OFF peak {off_ms:.0f} ms"),
                        (a_on, on_m, f"ON peak {on_ms:.0f} ms ({ratio:.2f} x OFF)")):
        v = np.nanmax(np.abs(m))
        a.imshow(m, cmap=F.CMAP, vmin=-v, vmax=v, extent=[-ext, ext, ext, -ext], interpolation="nearest")
        for r in (48, 112, 240):
            a.add_patch(plt.Circle((0, 0), r, fill=False, color="0.35", lw=0.7, ls=":"))
        a.plot(0, 0, "+", color="k", ms=8, mew=1.3)
        a.set_xlim(-CROP, CROP); a.set_ylim(CROP, -CROP)
        a.set_xticks([-300, 0, 300]); a.set_yticks([-300, 0, 300])
        a.tick_params(labelsize=7)
        a.set_title(title, fontsize=9)
    rt = F.ring_courses(z, rr, list(zip(F.R_EDGES[:-1], F.R_EDGES[1:])))[:, SHOW]
    v = 0.5 * np.nanmax(np.abs(rt))
    a_rt.imshow(rt, cmap=F.CMAP, vmin=-v, vmax=v, aspect="auto", origin="lower",
                extent=[t[0] - F.DT / 2, t[-1] + F.DT / 2, 0, F.R_EDGES[-1]], interpolation="nearest")
    for r in (48, 112, 240):
        a_rt.axhline(r, color="0.35", lw=0.7, ls=":")
    a_rt.set_ylim(0, 400)
    a_rt.tick_params(labelsize=7)
    a_rt.set_title("radius x time", fontsize=9)
    cen, sur = F.ring_courses(z, rr, [(0, 48), (112, 240)])
    a_tc.plot(t, cen[SHOW], color=F.LINE[ch], lw=1.8, label="centre 0-48 um")
    a_tc.plot(t, sur[SHOW] * SUR_X, color=F.LINE[ch], lw=1.1, ls="--", label=f"surround 112-240 um x {SUR_X}")
    a_tc.axhline(0, color="0.6", lw=0.6)
    lim = max(np.nanmax(np.abs(cen[SHOW])), np.nanmax(np.abs(sur[SHOW])) * SUR_X) * 1.15
    a_tc.set_ylim(-lim, lim)
    a_tc.tick_params(labelsize=7)
    r = row_types.get(ch)
    if r is not None:
        feats = []
        if r.centre == "ON":
            feats.append("ON centre")
        if r.early_on_sig:
            feats.append(f"early ON {r.early_on_t:.0f} ms")
        if r.fast_on_sig:
            feats.append(f"fast ON {r.fast_on_t:.0f} ms")
        if r.sur_on_sig:
            feats.append(f"surround ON {100 * r.sur_on:.0f} %")
        lines = ["; ".join(feats[:2]), "; ".join(feats[2:])] if len(feats) > 2 else ["; ".join(feats) or "OFF only"]
        a_tc.set_title("\n".join(lines), fontsize=8.5)
    miss = np.isnan(z[50][rr < 240]).mean()
    if miss > 0.05:
        a_off.text(0, -0.32, f"WARNING: {100 * miss:.0f} % of the 240 um disk is off the stimulus",
                   transform=a_off.transAxes, fontsize=8, color="#b00")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, nargs=2, default=[20, 203])
    args = ap.parse_args()
    st = np.load(F.CACHE_FILE)
    cells = F.cell_table(F.sources())
    rr = F.radius_map()
    T = pd.read_csv(OUT / "rf_types_03_12.csv")
    t = L[SHOW]

    fig = plt.figure(figsize=(22, 17))
    outer = fig.add_gridspec(1, 2, wspace=0.12, left=0.05, right=0.99, top=0.91, bottom=0.05)
    for b, cell in enumerate(args.cells):
        info = cells[cell]
        rows = T[T.cell == cell].set_index("ch")
        rtypes = {ch: rows.loc[ch] for ch in rows.index}
        wt = rows.loc["white"] if "white" in rows.index else None
        g = outer[b].subgridspec(5, 4, hspace=0.55, wspace=0.35, width_ratios=[1, 1, 1.25, 1.35])
        typ = wt.type if wt is not None else "?"
        route = wt.route if wt is not None and isinstance(wt.route, str) else "colour route unknown"
        fig.text(0.05 + 0.475 * b, 0.945, f"Type {typ}: cell {cell}  (white QI {info['qi']['white']:.0f})\n"
                 f"colours: {route}", fontsize=13, ha="left", va="bottom",
                 color="k" if typ == "A" else "#d62728")
        for k, ch in enumerate(F.CH):
            ax = [fig.add_subplot(g[k, j]) for j in range(4)]
            key = f"{cell}_{ch}"
            qi = info["qi"][ch]
            if key not in st.files or not qi > F.QI_MIN:
                for a in ax:
                    a.axis("off")
                ax[0].text(0, 0.5, f"{F.LAB[ch]}: no RF", fontsize=11, transform=ax[0].transAxes)
                continue
            panel_row(ax, st[key], rr, info, ch, rtypes, t)
            ax[0].set_ylabel(f"{F.LAB[ch]}\nQI {qi:.0f}\n\num", fontsize=10.5, color=F.LINE[ch])
            if k == 4:
                ax[2].set_xlabel("time before spike (ms)", fontsize=9)
                ax[3].set_xlabel("time before spike (ms)", fontsize=9)
                ax[0].set_xlabel("um", fontsize=9)
                ax[1].set_xlabel("um", fontsize=9)
            if k == 0:
                ax[2].set_ylabel("radius (um)", fontsize=9)
                ax[3].set_ylabel("STA (z)", fontsize=9)
                ax[3].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("03/12/2026: an example white RF of type A (no fast ON) and type B (fast ON after the OFF), "
                 "and what each colour channel contributes.  Blue = OFF (darker before the spike), red = ON.",
                 fontsize=13, x=0.05, ha="left", y=0.995)
    fig.text(0.05, 0.008, "Maps: STA +-10 ms around the strongest OFF / ON 16 um annulus value within 480 um "
             "(own colour scale each; dotted circles 48 / 112 / 240 um; + = white RF centre). Radius x time: colour "
             "scale saturates at half the channel's largest value.\nRight: centre (solid) and surround x 5 (dashed); "
             "title = lobes > 4 SD (surround ON as % of the centre's main lobe). White noise 20-90 min, colour noise "
             "133-230 min.", fontsize=9)
    out = OUT / f"rf_type_examples_03_12_{args.cells[0]}_{args.cells[1]}.png"
    fig.savefig(out, dpi=100)
    print("saved", out)


if __name__ == "__main__":
    main()
