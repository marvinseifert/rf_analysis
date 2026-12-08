"""
Figure F14 (8 Dec 2026): one page per cell for Laura to choose examples - all 17 chromatically opponent cells, cell 5 (ON at
420 / 365 nm, the only cell ON in every colour with an RF) and one all-OFF cell (OFF in all 4 colours with QI > 10, the
strongest by its weakest OFF lobe).
Each page:
  row 1  covariance RFs 610 / 500 / 420 / 365 nm and white (signed by the STA, own max, coolwarm -1..1; QI on each; "no
         covariance RF" below QI 10), STA at the RF centre (QI >= 10 channels), moving bar per direction (10 min)
  row 2  scf at 0 / 92 / 230 min: PSTH (repeats 2-5) over a raster of ALL 5 repeats (repeat 1 marked: first-flash artefact
         after the noise)
  row 3  csteps at 0 / 95 / 232 min: PSTH over a raster of all 3 repeats
  row 4  scf cut to the 4 colour-noise LEDs (610, 500, 420, 365 nm; 2 s on + 2 s dark each), 0 / 92 / 230 min, PSTH
         (repeats 2-5) over the raster of all repeats; label = that LED's STA sign
Output: results/F_white_vs_colour_prediction/F14_cell_pages/cell_<n>.png (+ Box) and one combined PDF of all pages.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.backends.backend_pdf import PdfPages
from polarspike import Overview

from config import BOX_RESULTS, CACHE, COLOUR_NC, CON, CSTEPS, GREY, INK, RESULTS, ROOT, SCF, WL, WL_COLOUR, clean
from fig_F13_white_vs_colour_summary import (CH, CH_C, L4, LAGS, MB_DIRS, MB_STIM, NAME, NDIR, QI, ZP, groups, moving_bar,
                                             psth)

SUB = "F_white_vs_colour_prediction/F14_cell_pages"
BL_SCF = {SCF[0]: "0 min", SCF[1]: "92 min", SCF[2]: "230 min"}
BL_CST = {CSTEPS[0]: "0 min", CSTEPS[1]: "95 min", CSTEPS[2]: "232 min"}
SEG = {"610": 4, "500": 16, "420": 24, "365": 28}      # LED onset in the scf repeat (s)


def spikes(rec, stim, cell):
    x = rec.get_spikes_triggered([{"stimulus_index": stim, "cell_index": int(cell)}])
    return x.to_pandas() if hasattr(x, "to_pandas") else x


def shade(ax, fam):
    if fam == "scf":
        for k, col in enumerate(WL_COLOUR):
            ax.axvspan(4 * k, 4 * k + 2, color=col, alpha=0.15, lw=0)
    else:
        for k, cc in enumerate(CON):
            ax.axvspan(2 * k, 2 * k + 2, color=str(0.5 + 0.5 * cc / 100), alpha=0.3, lw=0)


def psth_raster(fig, spec, x, reps_all, reps_psth, dur, fam, title, segs=None):
    """PSTH (reps_psth) on top, raster of reps_all below. segs: list of (label, t0, colour) to cut 4 s windows."""
    sub = spec.subgridspec(2, 1, height_ratios=[1, 1], hspace=0.05)
    a_p, a_r = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 0])
    edges = np.arange(0, dur + 0.05, 0.1)
    t_all = {r: x[x.repeat == r].times_triggered.to_numpy(float) for r in reps_all}
    if segs is None:
        for a in (a_p, a_r):
            shade(a, fam)
        h = np.mean([np.histogram(t_all[r], edges)[0] for r in reps_psth], 0) / 0.1
        from scipy.ndimage import gaussian_filter1d
        a_p.plot(edges[:-1] + 0.05, gaussian_filter1d(h, 1), color=INK, lw=0.9)
        for k3, r in enumerate(reps_all):
            tt = t_all[r]
            a_r.vlines(tt[tt <= dur], len(reps_all) - k3 - 0.9, len(reps_all) - k3 - 0.1,
                       color="#999999" if (fam == "scf" and r == 0) else INK, lw=0.3)
        a_p.set_xlim(0, dur); a_r.set_xlim(0, dur)
    else:                                                 # concatenate 4 s windows of the chosen LEDs
        from scipy.ndimage import gaussian_filter1d
        gap = 0.6
        e4 = np.arange(0, 4.05, 0.1)
        for si, (lab, t0, col, sign) in enumerate(segs):
            off = si * (4 + gap)
            for a in (a_p, a_r):
                a.axvspan(off, off + 2, color=col, alpha=0.15, lw=0)
            h = np.mean([np.histogram(t_all[r] - t0, e4)[0] for r in reps_psth], 0) / 0.1
            a_p.plot(off + e4[:-1] + 0.05, gaussian_filter1d(h, 1), color=INK, lw=0.9)
            for k3, r in enumerate(reps_all):
                tt = t_all[r] - t0
                tt = tt[(tt >= 0) & (tt < 4)]
                a_r.vlines(off + tt, len(reps_all) - k3 - 0.9, len(reps_all) - k3 - 0.1,
                           color="#999999" if r == 0 else INK, lw=0.3)
            a_p.text(off + 2, 1.0, f"{lab}\n{sign}", transform=a_p.get_xaxis_transform(), ha="center", va="bottom",
                     fontsize=7, color=col, fontweight="bold")
        a_p.set_xlim(0, len(segs) * (4 + gap) - gap); a_r.set_xlim(0, len(segs) * (4 + gap) - gap)
        a_r.set_xticks([si * (4 + gap) + v for si in range(len(segs)) for v in (0, 2)], ["on", "off"] * len(segs), fontsize=6)
    a_p.set_ylim(bottom=0); a_p.set_xticks([]); a_p.tick_params(labelsize=6.5); a_p.set_ylabel("Hz", fontsize=7)
    a_r.set_ylim(0, len(reps_all)); a_r.set_yticks([len(reps_all) - k3 - 0.5 for k3 in range(len(reps_all))],
                                                   [str(r + 1) for r in reps_all], fontsize=5.5)
    a_r.tick_params(axis="x", labelsize=6.5); a_r.set_ylabel("repeat", fontsize=7)
    a_p.set_title(title, fontsize=9, loc="left", pad=16 if segs else 4)
    for a in (a_p, a_r):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    return a_p, a_r


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    cells_k = list(ks["cells"]); leds_k = [str(l) for l in ks["leds"]]
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pc = p[p.scale == "centre"]
    z = pc.pivot(index="cell", columns="channel", values="lobe_z")
    q = pc.pivot(index="cell", columns="channel", values="qi")
    G, signs = groups(z, q)
    page_cells = []
    for key, cs in G.items():
        for c in sorted(cs):
            page_cells.append((c, f"opponent: {key}"))
    page_cells.append((5, "ON at 420 + UV (the only cell ON in every colour with an RF)"))
    all_off = [c for c in z.index if all(q.loc[c, l] > QI and z.loc[c, l] < -ZP for l in L4)]
    best_off = max(all_off, key=lambda c: min(-z.loc[c, l] for l in L4))
    page_cells.append((best_off, f"all OFF (OFF in all 4 colours; {len(all_off)} such cells; strongest example)"))

    cds = xr.open_dataset(ROOT / COLOUR_NC)
    cchan = {str(ch).split("led_")[1].split("_")[0]: ch for ch in cds.channel.values}
    wds = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    rec = Overview.Recording.load(ROOT / "overview")
    row = rec.dataframes["stimulus_df"].set_index("stimulus_index").loc[MB_STIM]
    trig = row.begin_fr + np.asarray(row.trigger_fr_relative)
    fs = row.sampling_freq

    outdirs = [RESULTS / SUB, BOX_RESULTS / SUB]
    for d in outdirs:
        d.mkdir(parents=True, exist_ok=True)
    pdf = PdfPages(RESULTS / SUB / "F14_cell_pages_all.pdf")
    for c, label in page_cells:
        fig = plt.figure(figsize=(24, 15))
        gs = fig.add_gridspec(4, 1, left=0.04, right=0.99, top=0.92, bottom=0.04, hspace=0.42, height_ratios=[1, 1, 1, 1])
        # row 1
        g1 = gs[0, 0].subgridspec(1, 9, wspace=0.25, width_ratios=[1, 1, 1, 1, 1, 0.2, 2.2, 0.2, 2.6])
        loc = pc[pc.cell == c].iloc[0]
        cx = (int(loc.x) * 16 + 8 - 500) * 2.0
        cy = (int(loc.y) * 16 + 8 - 400) * 2.0
        for j, ch in enumerate(CH):
            ax = fig.add_subplot(g1[0, j])
            ds_, chan = (wds, wds.channel.values[0]) if ch == "white" else (cds, cchan[ch])
            m = ds_.cm_most_important.sel(cell_index=c, channel=chan, x=slice(cx - 320, cx + 320),
                                          y=slice(cy - 320, cy + 320)).values
            zc = z.loc[c, ch]
            cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("#f2f2f2")
            if np.isfinite(m).any() and np.nanmax(np.abs(m)) > 0:
                ax.imshow(np.sign(zc) * m / np.nanmax(np.abs(m)), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest",
                          extent=[-320, 320, 320, -320])
                ax.plot(0, 0, "+", color=INK, ms=5, mew=0.7)
            else:
                ax.imshow(np.full((2, 2), np.nan), cmap=cmap, vmin=-1, vmax=1, extent=[-320, 320, 320, -320])
                ax.text(0.5, 0.5, f"QI {q.loc[c, ch]:.1f} < 10\nno covariance RF", transform=ax.transAxes, ha="center",
                        va="center", fontsize=7.5, color=GREY)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.5)
            sign = ("ON" if zc > 0 else "OFF") + ("" if abs(zc) > ZP else " (weak)")
            ax.set_title(f"{ch}{'' if ch == 'white' else ' nm'}: {sign}\nQI {q.loc[c, ch]:.0f}" + (" < 10" if q.loc[c, ch] < QI else ""),
                         fontsize=8, color=CH_C[ch], pad=3)
        ax = fig.add_subplot(g1[0, 6])
        S = ks["sta"][cells_k.index(c)]
        yy_, xx_ = np.ogrid[:S.shape[2], :S.shape[3]]
        disk = np.hypot(yy_ - int(loc.y), xx_ - int(loc.x)) * 32 <= 64
        for ch in CH:
            if q.loc[c, ch] < QI:
                continue
            ax.plot(LAGS, S[leds_k.index(ch)][:, disk].mean(1), color=CH_C[ch], lw=1.8 if ch == "white" else 1.2,
                    label=f"{ch}{'' if ch == 'white' else ' nm'}")
        ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
        ax.tick_params(labelsize=7); ax.set_xlabel("time before spike (ms)", fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax.set_title("STA at the RF centre (up = ON; QI >= 10 only)", fontsize=9, loc="left")
        clean(ax)
        ax = fig.add_subplot(g1[0, 8])
        tt, Hm = moving_bar(trig, fs, c)
        step = Hm.max() * 1.05 + 1e-9
        for di in range(NDIR):
            ax.plot(tt, Hm[di] + (NDIR - 1 - di) * step, color=INK, lw=0.9)
        ax.set_yticks([(NDIR - 1 - di) * step for di in range(NDIR)], MB_DIRS, fontsize=6.5)
        ax.set_xlim(0, tt[-1]); ax.tick_params(axis="x", labelsize=7); ax.set_xlabel("time in sweep (s)", fontsize=8)
        ax.set_title(f"moving bar, 10 min (line spacing {step:.0f} Hz)", fontsize=9, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        # rows 2-4
        g2 = gs[1, 0].subgridspec(1, 3, wspace=0.12)
        g3 = gs[2, 0].subgridspec(1, 3, wspace=0.12)
        g4 = gs[3, 0].subgridspec(1, 3, wspace=0.12)
        for b, st in enumerate(SCF[:3]):
            x = spikes(rec, st, c)
            psth_raster(fig, g2[0, b], x, [0, 1, 2, 3, 4], [1, 2, 3, 4], 32, "scf",
                        f"scf {BL_SCF[st]}: PSTH (repeats 2-5), raster of all 5 repeats (repeat 1 grey)")
            segs = []
            for l in L4:
                zc = z.loc[c, l]
                sg = ("ON" if zc > ZP else "OFF" if zc < -ZP else "weak") + ("" if q.loc[c, l] >= QI else " (QI<10)")
                segs.append((f"{l} nm", SEG[l], WL_COLOUR[WL.index(int(l))], f"STA {sg}"))
            psth_raster(fig, g4[0, b], x, [0, 1, 2, 3, 4], [1, 2, 3, 4], 32, "scf",
                        f"scf {BL_SCF[st]}: the 4 colour-noise LEDs only", segs=segs)
        for b, st in enumerate(CSTEPS[:3]):
            x = spikes(rec, st, c)
            psth_raster(fig, g3[0, b], x, [0, 1, 2], [0, 1, 2], 40, "csteps",
                        f"csteps {BL_CST[st]}: PSTH and raster, 3 repeats (grey level = contrast)")
        fig.suptitle(f"03/12/2026 - cell {c}: {label}", x=0.04, ha="left", fontsize=14, fontweight="bold")
        for d in outdirs:
            fig.savefig(d / f"cell_{c}.png", dpi=90)
        pdf.savefig(fig, dpi=80)
        plt.close(fig)
        print("saved cell", c, flush=True)
    pdf.close()
    import shutil
    shutil.copy(RESULTS / SUB / "F14_cell_pages_all.pdf", BOX_RESULTS / SUB / "F14_cell_pages_all.pdf")
    print("pages:", [c for c, _ in page_cells])


if __name__ == "__main__":
    main()
