"""
Figure F22 (10 Dec 2026, Laura): scf spectral tuning at 0 / 92 / 230 min, raw and ADJUSTED for the change in contrast
sensitivity measured with the csteps of the same block (0 / 95 / 232 min).

Idea: if at 92 min a 50 % step gives the response that a 10 % step gave at 0 min, the cells are less sensitive; an scf
response measured at 92 min is translated back to the response the 0-min cells would have given to the same drive.
Per polarity (ON: increments -> scf ON; OFF: decrements -> scf OFF), population csteps contrast-response curve per block
R_b(c) (mean over the F9 csteps cells of step_+c / step_-c, c = 10..100 %, anchored at R_b(0) = 0, made monotone with a
running maximum). For a cell's scf response r in block b:
    effective contrast  c_eff = R_b^-1(r)        adjusted response  r_adj = R_0(c_eff)
(linear interpolation; linear extrapolation beyond the curve with its end slopes). The 0-min block is unchanged by
construction.
Cells and amplitudes exactly as F9: scf cells responsive in all three scf blocks (repeats 2-5), csteps cells responsive
in all three csteps blocks; response = change in firing 0-0.5 s after the step vs the 0.5 s before (Hz), from
CACHE/fff_features.pkl + fff_consistency.pkl.
a, b  csteps contrast-response curves (ON, OFF) per block = the sensitivity used
c, d  scf ON / OFF spectral tuning, raw (as F9)        e, f  the same, sensitivity-adjusted
F22b: the population scf PSTHs (same cells, repeats 2-5, 100 ms bins), raw and adjusted the same way bin by bin: the
change in firing from the 0.5 s before each transition is mapped through the ON curves while an LED is on (0-2 s of each
4 s LED slot) and through the OFF curves after it switches off (2-4 s); baseline kept. Approximation: the curves are for
0-0.5 s mean responses, applied here to 100 ms bins (peaks beyond the curve are extrapolated linearly); only increases
above the baseline are mapped (dips are left unchanged). Small increases are multiplied by up to ~4 at 92 min (OFF: the
95-min curve is ~4x flatter at 10 %), so the adjusted 92-min trace is noisier.
Output: results/F_white_vs_colour_prediction/fig_F22_scf_sensitivity_adjusted.png and fig_F22b_scf_psth_adjusted.png
(+ Box)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import BLOCK_C, CACHE, GREY, INK, OFF_C, ON_C, WL, WL_COLOUR, clean, save
from fig_F9_fff_population_combined import psths, same_cells
from polarspike import Overview
from config import ROOT

SCF = {0: "0 min", 7: "92 min", 16: "230 min"}
CST = {1: "0 min", 8: "95 min", 17: "232 min"}
PAIR = {0: 1, 7: 8, 16: 17}
LEV = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
W8 = [str(w) for w in WL]


def curve(d, stim, sign):
    """population contrast-response curve of one csteps block: (contrasts incl. 0, monotone responses)."""
    pc = d[d.stim == stim].groupby("cell")[[f"step_{sign * c}" for c in LEV]].mean().mean().to_numpy()
    r = np.maximum.accumulate(np.r_[0.0, pc])
    return np.r_[0, LEV].astype(float), r


def interp_ext(x, xp, fp):
    """linear interpolation with linear extrapolation at both ends (xp increasing)."""
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    y = np.where(lo, fp[0] + (x - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0]), y)
    y = np.where(hi, fp[-1] + (x - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]), y)
    return y


def invert(r, c, R):
    """effective contrast for response r on curve R(c) (R non-decreasing; flat parts collapsed)."""
    keep = np.r_[True, np.diff(R) > 1e-9]
    return interp_ext(r, R[keep], c[keep])


def main():
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    scf_cells = same_cells(cons, "scf", list(SCF))
    cst_cells = same_cells(cons, "csteps", list(CST))
    S = f[(f.fam == "scf") & f.cell.isin(scf_cells) & (f.rep >= 1)]          # repeats 2-5 (rep index 1-4)
    Cs = f[(f.fam == "csteps") & f.cell.isin(cst_cells)]
    curves = {(s, sg): curve(Cs, s, sg) for s in CST for sg in (1, -1)}
    print(f"scf cells {len(scf_cells)}, csteps cells {len(cst_cells)}")

    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.18, left=0.06, right=0.98, top=0.92, bottom=0.06)
    # a, b: sensitivity curves
    for j, (sg, name, col) in enumerate(((1, "ON (brighter steps)", ON_C), (-1, "OFF (darker steps)", OFF_C))):
        a = fig.add_subplot(gs[0, j])
        for k, s in enumerate(CST):
            c, R = curves[(s, sg)]
            a.plot(c, R, "-o", color=BLOCK_C[k], ms=3.5, lw=1.6, label=CST[s])
        a.axhline(0, color=GREY, lw=0.6)
        a.set_xlabel("step contrast (%)"); a.set_ylabel("response (Hz)")
        a.set_title(f"{'ab'[j]}  csteps {name}: contrast sensitivity per block (population, made monotone)",
                    loc="left", fontsize=10, color=col)
        a.legend(frameon=False, fontsize=9)
        clean(a)
    # c-f: scf raw and adjusted
    out = []
    for i, (what, sg, col) in enumerate((("on", 1, ON_C), ("off", -1, OFF_C))):
        cols = [f"{what}_{w}" for w in W8]
        for j, adj in enumerate((False, True)):
            a = fig.add_subplot(gs[1 + i, j])
            for k, s in enumerate(SCF):
                pc = S[S.stim == s].groupby("cell")[cols].mean()
                if adj and s != 0:
                    c_b, R_b = curves[(PAIR[s], sg)]
                    c_0, R_0 = curves[(PAIR[0], sg)]
                    pc = pc.apply(lambda v: pd.Series(interp_ext(invert(v.to_numpy(), c_b, R_b), c_0, R_0), index=v.index))
                m, se = pc.mean().to_numpy(), pc.sem().to_numpy()
                a.errorbar(WL, m, se, color=BLOCK_C[k], marker="o", ms=3.5, lw=1.6, capsize=2, label=SCF[s])
                out.append(dict(pol=what, adjusted=adj, block=SCF[s], mean=np.round(m, 1)))
            a.axhline(0, color=GREY, lw=0.6)
            a.invert_xaxis()
            a.set_xticks(WL, [str(w) for w in WL])
            for t, cc in zip(a.get_xticklabels(), WL_COLOUR):
                t.set_color(cc)
            a.set_xlabel("LED (nm)"); a.set_ylabel("response (Hz)")
            letter = "cdef"[2 * i + j]
            a.set_title(f"{letter}  scf {what.upper()} tuning, "
                        + ("ADJUSTED for csteps sensitivity (92 / 230 min mapped to the 0-min scale)" if adj else
                           "raw (as F9; repeats 2-5)"), loc="left", fontsize=10, color=col)
            if j == 0 and i == 0:
                a.legend(frameon=False, fontsize=9)
            clean(a)
    # same y range for raw and adjusted of each polarity
    axs = fig.axes
    for r0 in (2, 4):
        lo = min(axs[r0].get_ylim()[0], axs[r0 + 1].get_ylim()[0]); hi = max(axs[r0].get_ylim()[1], axs[r0 + 1].get_ylim()[1])
        axs[r0].set_ylim(lo, hi); axs[r0 + 1].set_ylim(lo, hi)
    fig.suptitle("F22  03/12/2026: scf spectral tuning corrected for the change in contrast sensitivity (csteps of the "
                 "same block). A response at 92 / 230 min is converted to the contrast that would give it on that block's "
                 "csteps curve,\nthen to the response the 0-min curve gives at that contrast (ON with ON curves, OFF with OFF "
                 "curves; population curves; 0 min unchanged).", x=0.01, ha="left", fontsize=11)
    save(fig, "fig_F22_scf_sensitivity_adjusted", "F_white_vs_colour_prediction")
    print(pd.DataFrame(out).to_string(index=False))

    # ---------- F22b: PSTH traces, raw and adjusted ----------
    rec = Overview.Recording.load(ROOT / "overview")
    P = {}
    for s in SCF:
        t, pr = psths(rec, s, scf_cells, 5, 32)
        P[s] = pr[1:].mean(0)                                   # repeats 2-5
    dt = t[1] - t[0]

    def adjust(trace, s):
        if s == 0:
            return trace.copy()
        out_ = trace.copy()
        for k in range(8):
            for sg, a0 in ((1, 4 * k), (-1, 4 * k + 2)):           # ON window: LED on; OFF window: after LED off
                pre = (t >= a0 - 0.5) & (t < a0) if a0 >= 0.5 else (t >= 31.5)
                b = trace[pre].mean()
                w = (t >= a0) & (t < a0 + 2)
                c_b, R_b = curves[(PAIR[s], sg)]
                c_0, R_0 = curves[(PAIR[0], sg)]
                dv = trace[w] - b
                # only firing INCREASES are responses on the csteps curves; dips below baseline are left unchanged
                # (mapping them would extrapolate the steep low-contrast part and amplify noise)
                out_[w] = b + np.where(dv > 0, interp_ext(invert(np.maximum(dv, 0), c_b, R_b), c_0, R_0), dv)
        return out_

    fig = plt.figure(figsize=(17, 13.5))
    gs = fig.add_gridspec(5, 1, hspace=0.5, left=0.06, right=0.98, top=0.91, bottom=0.05)
    ymax = max(max(P[s].max(), adjust(P[s], s).max()) for s in SCF) * 1.08
    for i, s in enumerate(list(SCF) + ["raw_all", "all"]):
        a = fig.add_subplot(gs[i, 0])
        for k, col in enumerate(WL_COLOUR):
            a.axvspan(4 * k, 4 * k + 2, color=col, alpha=0.13, lw=0)
            if i == 0:
                a.text(4 * k + 1, 1.0, W8[k], transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
                       color=col)
        if s == "raw_all":
            for k, b in enumerate(SCF):
                a.plot(t, P[b], color=BLOCK_C[k], lw=1.2, label=SCF[b])
            a.set_title("d  all three overlaid, WITHOUT adjustment (raw)", loc="left", fontsize=10.5)
            a.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
        elif s == "all":
            for k, b in enumerate(SCF):
                a.plot(t, adjust(P[b], b), color=BLOCK_C[k], lw=1.2, label=SCF[b] + (" (adjusted)" if b else ""))
            a.set_title("e  all three overlaid on the 0-min sensitivity scale (92 and 230 min adjusted)", loc="left",
                        fontsize=10.5)
            a.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
        else:
            k = list(SCF).index(s)
            a.plot(t, P[s], color=BLOCK_C[k], lw=1.2, label="raw")
            if s != 0:
                a.plot(t, adjust(P[s], s), color=INK, lw=0.9, ls="--", label="adjusted to the 0-min sensitivity")
            a.set_title(f"{'abc'[i]}  scf {SCF[s]}" + (" (reference)" if s == 0 else ""), loc="left", fontsize=10.5,
                        color=BLOCK_C[k] if s else INK)
            a.legend(frameon=False, fontsize=8.5, loc="upper right")
        a.set_xlim(0, 32); a.set_ylim(0, ymax); a.set_ylabel("Hz")
        clean(a)
    a.set_xlabel("time (s); each LED: 2 s on (shaded), 2 s off")
    fig.suptitle(f"F22b  03/12/2026: population scf PSTHs ({len(scf_cells)} cells, repeats 2-5), raw and adjusted for the "
                 "csteps contrast sensitivity of the same block\n(change in firing after each light-on / light-off mapped "
                 "through that block's csteps ON / OFF curve onto the 0-min curve; only increases mapped; baseline kept)", x=0.01, ha="left",
                 fontsize=11)
    save(fig, "fig_F22b_scf_psth_adjusted", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
