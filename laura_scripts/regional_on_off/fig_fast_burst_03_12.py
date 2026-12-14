"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): the fast (~35 ms) step burst in OFF-centre cells, as average PSTHs.

Cells: white OFF-centre RFs (rf_types_03_12.csv, made by fig_rf_types_03_12.py).
csteps: levels follow each other directly (100, -100, 90, -90 ... 10, -10 %; a level every 2 s; no grey in between),
  3 repeats. Step i (1..19) goes to level (100 - 10 * (i // 2)) % with sign + for even i, - for odd i; step 0 (from the
  stimulus start) is left out. ALL step sizes are used here, including the small ones near grey (+10 % from -20 %).
  PSTH: 5 ms bins, Gaussian smoothing 10 ms, change from the 200 ms before the step (= the previous level).
  Blocks: 0 min (stim 1) and 95 min (stim 8, ~5 min after the white noise).
scf: block 230 min (stim 16), repeats 2-5, light on (from dark) and off (to dark) per LED, 10 ms bins (from
  fig_scf_linear_test_03_12.scf_psths).
Output: Box .../colour_vs_white_03_12/fast_burst_03_12.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402
from fig_scf_linear_test_03_12 import scf_psths  # noqa: E402
sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import FS, ROOT  # noqa: E402

OUT = F.OUT.parent
BIN = 0.005
EDGES = np.arange(-0.2, 0.5 + BIN / 2, BIN)
T = (EDGES[:-1] + BIN / 2) * 1000
BASE = T < 0
STEPS = list(range(1, 20))
LEVEL = {i: (100 - 10 * (i // 2)) * (1 if i % 2 == 0 else -1) for i in range(20)}
BLOCKS = {1: "0 min", 8: "95 min"}


def csteps_all_levels(stim, cells):
    """{step: cells x bins} rate change (Hz), mean over repeats."""
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    r = st.query(f"stimulus_index=={stim}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
    sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                          ("times", "<", int(starts[-1] + 41 * FS)),
                                                          ("cell_index", "in", list(cells))]).to_pandas()
    out = {i: [] for i in STEPS}
    for c, g in sp.groupby("cell_index"):
        t = g.times.values
        for i in STEPS:
            H = np.array([np.histogram((t - s) / FS - 2 * i, EDGES)[0] for s in starts], float).mean(0) / BIN
            m = gaussian_filter1d(H, 2)
            out[i].append(m - m[BASE].mean())
    return {i: np.array(v) for i, v in out.items()}


def peak_ms(m, lo=15, hi=150):
    w = (T >= lo) & (T <= hi)
    return T[w][np.argmax(m[w])]


def main():
    R = pd.read_csv(OUT / "rf_types_03_12.csv")
    cells = sorted(R[(R.ch == "white") & (R.centre == "OFF")].cell.astype(int))
    fig, ax = plt.subplots(3, 4, figsize=(20, 14), gridspec_kw=dict(hspace=0.5, wspace=0.3))
    fig.suptitle(f"03/12/2026: the fast step burst in white OFF-centre cells (n = {len(cells)}; population mean). csteps 0 min and 95 min (~5 min after the white noise); scf 230 min",
                 fontsize=14, x=0.03, ha="left")
    inc_c = plt.get_cmap("Oranges")
    dec_c = plt.get_cmap("Blues")
    for k, (stim, lab) in enumerate(BLOCKS.items()):
        P = csteps_all_levels(stim, cells)
        inc = [i for i in STEPS if LEVEL[i] > 0]
        dec = [i for i in STEPS if LEVEL[i] < 0]
        # a: pooled large steps, increments vs decrements
        a = ax[k, 0]
        big_i = np.concatenate([P[i] for i in inc if LEVEL[i] >= 60])
        big_d = np.concatenate([P[i] for i in dec if LEVEL[i] <= -60])
        for M, col, nm in ((big_i, "#d98a00", "increments to +90..+60 %"), (big_d, "#1f5fa8", "decrements to -90..-60 %")):
            m, se = M.mean(0), M.std(0) / np.sqrt(len(cells))
            a.fill_between(T, m - se, m + se, color=col, alpha=0.2, lw=0)
            a.plot(T, m, color=col, lw=2, label=f"{nm} (peak {peak_ms(m):.0f} ms)")
        a.axvline(35, color="0.4", ls=":", lw=1)
        a.set_title(f"a  csteps {lab}: large steps\nmean +- SE over cells", fontsize=10.5, loc="left")
        a.legend(fontsize=8, frameon=False, loc="upper right")
        # b / c: every step size
        for a, steps, cmap, what in ((ax[k, 1], inc, inc_c, "increments"), (ax[k, 2], dec, dec_c, "decrements")):
            for n, i in enumerate(steps):
                m = P[i].mean(0)
                prev = LEVEL[i - 1]
                a.plot(T, m, color=cmap(0.35 + 0.65 * (len(steps) - n) / len(steps)), lw=1.4,
                       label=f"{LEVEL[i]:+d} from {prev:+d}")
            a.axvline(35, color="0.4", ls=":", lw=1)
            a.set_title(f"{'bc'[what == 'decrements']}  {what}, every step size ({lab})", fontsize=10.5, loc="left")
            a.legend(fontsize=7, frameon=False, loc="upper right", ncol=2, title="to level (from)", title_fontsize=7)
        # d: peak time and size vs step size
        a = ax[k, 3]
        for steps, col, nm in ((inc, "#d98a00", "increments"), (dec, "#1f5fa8", "decrements")):
            sw = [abs(LEVEL[i] - LEVEL[i - 1]) for i in steps]
            pk = [peak_ms(P[i].mean(0)) for i in steps]
            a.plot(sw, pk, "o-", color=col, label=nm)
        a.set_xlabel("size of the swing (% contrast change)")
        a.set_ylabel("peak time of the first response (ms)")
        a.set_ylim(0, 160)
        a.set_title(f"d  peak time vs swing size ({lab})\n(first peak 15-150 ms of the mean PSTH)", fontsize=10.5,
                    loc="left")
        a.legend(fontsize=8, frameon=False)
        for a in ax[k, :3]:
            a.axhline(0, color="0.6", lw=0.6)
            a.axvline(0, color="k", lw=0.6)
            a.set_xlim(-100, 400)
            a.set_xlabel("time from step (ms)")
        ax[k, 0].set_ylabel("change in rate (Hz)")
    # row 3: scf per LED
    Ps, ts = scf_psths()
    tms = ts * 1000
    for j, (ev, what) in enumerate(((0, "light ON (from dark)"), (1, "light OFF (to dark)"))):
        a = ax[2, j]
        for ch in ["610", "500", "420", "365"]:
            M = np.array([Ps[c][ch][0][ev] for c in cells if c in Ps and ch in Ps[c]])
            m = M.mean(0)
            w = (tms >= 15) & (tms <= 150)
            a.plot(tms, m, color=F.LINE[ch], lw=1.8, label=f"{F.LAB[ch]} (peak {tms[w][np.argmax(m[w])]:.0f} ms)")
        a.axvline(35, color="0.4", ls=":", lw=1)
        a.axhline(0, color="0.6", lw=0.6)
        a.axvline(0, color="k", lw=0.6)
        a.set_xlim(-100, 400)
        a.set_xlabel("time from step (ms)")
        a.set_ylabel("change in rate (Hz)")
        a.set_title(f"{'ef'[j]}  scf 230 min, {what}\nsame cells, mean over cells", fontsize=10.5, loc="left")
        a.legend(fontsize=8, frameon=False, loc="upper right")
    for a in ax[2, 2:]:
        a.axis("off")
    ax[2, 2].text(0, 0.95,
                  "How to read this\n\n"
                  "Dotted line = 35 ms.\n"
                  "b: the burst after light INCREASES, for every step size;\n"
                  "   the smallest steps (+10 % from -20 %) start close to grey.\n"
                  "c: decreases: the response starts at the same time, then\n"
                  "   continues as the (larger, longer) OFF response.\n"
                  "d: peak time of the first response against swing size.\n"
                  "e-f: the same burst in the scf (from / to dark), every LED.\n\n"
                  "csteps levels follow each other directly (no grey):\n"
                  "a swing of +130 % = from -70 % to +60 %.",
                  va="top", fontsize=10, transform=ax[2, 2].transAxes)
    fig.savefig(OUT / "fast_burst_03_12.png", dpi=105, bbox_inches="tight")
    print("saved", OUT / "fast_burst_03_12.png")


if __name__ == "__main__":
    main()
