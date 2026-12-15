"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): does the slow ON SURROUND of the STA show up as a LATE ON response to light
steps?

Surround ON (STA) = largest ON value of the 112-240 um ring time course at -300..-30 ms, relative to the centre's main
  lobe (from rf_types_03_12.csv, made by fig_rf_types_03_12.py). OFF-centre RFs only; cells with > 5 % of the 240 um disk
  outside the stimulus are left out (their surround is cut off).
Late ON (steps) = mean rate change 150-350 ms after the light increase minus the 0.5 s before.
  white: csteps block 95 min (stim 8; ~5 min after the white noise, 20-90 min), increments to +90..+60 % (from
         -100..-70 %), 3 repeats x 4 steps (fig_csteps_linear_test_03_12.csteps_psths).
  colour: scf block 230 min (stim 16; right after the colour noise, 133-230 min), light on from dark, repeats 2-5, same
          LED as the noise channel (fig_scf_linear_test_03_12.scf_psths).
Row 1: one dot per cell, Spearman rho. Rows 2 / 3: mean PSTH after the light increase / decrease for the cells with the strongest vs
  the weakest surround (top / bottom third in that panel), +- SE; grey band = late window.
Output: Box .../colour_vs_white_03_12/surround_vs_late_on_03_12.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402
from fig_csteps_linear_test_03_12 import csteps_psths  # noqa: E402
import fig_scf_linear_test_03_12 as SCFT  # noqa: E402
from fig_scf_linear_test_03_12 import scf_psths  # noqa: E402

# block choice (15 Dec, Laura: also at the START of the recording): python fig_surround_late_on_03_12.py [start]
START = len(sys.argv) > 1 and sys.argv[1] == "start"
CST_STIM, SCF_STIM = (1, 0) if START else (8, 16)
CST_LAB, SCF_LAB = ("0 min\n(start, before any noise)", "0 min") if START else ("95 min\n(after white noise)", "230 min")
SUFFIX = "_0min" if START else ""
SCFT.SCF_STIM = SCF_STIM                          # scf_psths reads its module's SCF_STIM

OUT = F.OUT.parent
PANELS = [("white", f"white csteps, {CST_LAB}"), ("365", f"365 UV scf, {SCF_LAB}"),
          ("420", f"420 blue scf, {SCF_LAB}"), ("500", f"500 green scf, {SCF_LAB}"), ("610", f"610 red scf, {SCF_LAB}")]
LATE = (0.15, 0.35)


def pf(p):
    return "p < 0.001" if p < 0.001 else f"p {p:.3f}"


def edge_cells():
    st = np.load(F.CACHE_FILE)
    rr = F.radius_map() < 240
    return {k: bool(np.isnan(st[k][50][rr]).mean() > 0.05) for k in st.files}


def main():
    T = pd.read_csv(OUT / "rf_types_03_12.csv")
    T["ch"] = T.ch.astype(str)
    edge = edge_cells()
    T["edge"] = [edge.get(f"{c}_{ch}", True) for c, ch in zip(T.cell, T.ch)]
    T = T[(T.centre == "OFF") & ~T.edge]

    Pc, tc = csteps_psths(CST_STIM)                    # {cell: [(inc_psth, reps), (dec_psth, reps)]}
    Ps, ts = scf_psths()                         # {cell: {led: ([on_psth, off_psth], [on_reps, off_reps])}}

    def trace_and_late(cell, ch):
        if ch == "white":
            if cell not in Pc:
                return None
            (m, reps), (md, repsd) = Pc[cell]
            return tc, m, reps[2].mean(), md, repsd[2].mean()
        if cell not in Ps or ch not in Ps[cell]:
            return None
        h, ch_rep = Ps[cell][ch]
        return ts, h[0], ch_rep[0][2].mean(), h[1], ch_rep[1][2].mean()

    fig, ax = plt.subplots(3, 5, figsize=(21, 14), gridspec_kw=dict(hspace=0.5, wspace=0.3))
    title = ("03/12/2026, START of the recording (csteps / scf at 0 min): does the STA slow ON SURROUND predict a LATE "
             "(150-350 ms) response to light steps?" if START else
             "03/12/2026: cells with a stronger slow ON SURROUND in the STA fire LATE (150-350 ms) after a light "
             "increase, and stop early / dip below baseline after a light decrease")
    fig.suptitle(title, fontsize=14, x=0.04, ha="left")
    rows = []
    for j, (ch, title) in enumerate(PANELS):
        x = T[T.ch == ch]
        d = []
        for _, r in x.iterrows():
            o = trace_and_late(int(r.cell), ch)
            if o is not None:
                d.append((int(r.cell), 100 * r.sur_on, o[2], o[1], o[4], o[3]))
                rows.append(dict(cell=int(r.cell), ch=ch, surround_on_pct=100 * r.sur_on, late_on_hz=o[2],
                                 late_decrement_hz=o[4]))
        if not d:
            continue
        cells, sur, late, tr, late_d, trd = zip(*d)
        sur, late, tr, late_d, trd = map(np.array, (sur, late, tr, late_d, trd))
        t = (tc if ch == "white" else ts) * 1000
        col = F.LINE[ch]
        rho, p = stats.spearmanr(sur, late)
        a = ax[0, j]
        a.scatter(sur, late, s=26, color=col, alpha=0.75, edgecolor="none")
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xlabel("STA surround ON (% of centre)")
        if j == 0:
            a.set_ylabel("late ON response\n(Hz change, 150-350 ms)")
        a.set_title(f"{title}\nrho {rho:+.2f}, {pf(p)}, n {len(sur)}", fontsize=10.5, loc="left", color=col)
        lo, hi = np.quantile(sur, [1 / 3, 2 / 3])
        for v in (lo, hi):
            a.axvline(v, color="0.5", lw=0.8, ls=":")
        rho_d, p_d = stats.spearmanr(sur, late_d)
        for row, trs, what in ((1, tr, "increase"), (2, trd, "decrease")):
            a = ax[row, j]
            for sel, c2, lab in ((sur >= hi, col, f"strongest third (n {int((sur >= hi).sum())})"),
                                 (sur <= lo, "0.45", f"weakest third (n {int((sur <= lo).sum())})")):
                m = trs[sel].mean(0)
                se = trs[sel].std(0) / np.sqrt(sel.sum())
                a.fill_between(t, m - se, m + se, color=c2, alpha=0.2, lw=0)
                a.plot(t, m, color=c2, lw=1.8, label=lab)
            a.axvspan(LATE[0] * 1000, LATE[1] * 1000, color="0.88", zorder=-1)
            a.axvline(0, color="k", lw=0.6)
            a.axhline(0, color="0.6", lw=0.6)
            a.set_xlim(-200, 600)
            a.set_xlabel(f"time from light {what} (ms)")
            if j == 0:
                a.set_ylabel(f"LIGHT {what.upper()}\nchange in rate (Hz)")
            a.legend(fontsize=8, frameon=False, loc="upper right", title="surround ON", title_fontsize=8)
        ax[1, j].set_title("csteps increment (to +90..+60 %)" if ch == "white" else "scf light on (from dark)",
                           fontsize=9.5, loc="left")
        ax[2, j].set_title(("csteps decrement (to -90..-60 %)" if ch == "white" else "scf light off (to dark)")
                           + f"\nlate window vs surround: rho {rho_d:+.2f}, {pf(p_d)}", fontsize=9.5, loc="left")
        lims = [min(ax[1, j].get_ylim()[0], ax[2, j].get_ylim()[0]), max(ax[1, j].get_ylim()[1], ax[2, j].get_ylim()[1])]
        ax[1, j].set_ylim(lims); ax[2, j].set_ylim(lims)
        print(ch, f"increase rho {rho:+.2f} p {p:.3f} | decrease rho {rho_d:+.2f} p {p_d:.3f}")
    fig.text(0.04, 0.01, "OFF-centre RFs, cells with > 5 % of the 240 um disk off the stimulus left out. Surround ON = "
             "largest ON value of the 112-240 um ring STA (-300..-30 ms) relative to the centre's main lobe. Top row: "
             "dotted lines = thirds.\nGrey band = late window 150-350 ms. Rows 2 and 3 share the y scale per column. The ~35 ms burst is in both groups. "
             + 
             (f"White STA 20-90 min with csteps at {CST_LAB.split(chr(10))[0]}; colour STA 133-230 min with scf at {SCF_LAB}."), fontsize=9)
    pd.DataFrame(rows).to_csv(OUT / f"surround_vs_late_on_03_12{SUFFIX}.csv", index=False)
    fig.savefig(OUT / f"surround_vs_late_on_03_12{SUFFIX}.png", dpi=110, bbox_inches="tight")
    print("saved", OUT / f"surround_vs_late_on_03_12{SUFFIX}.png")


if __name__ == "__main__":
    main()
