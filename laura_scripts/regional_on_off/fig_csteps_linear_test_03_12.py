"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): the white version of fig_scf_linear_test_03_12.py. Is the ON in white OFF-centre
RFs part of one linear (biphasic) filter, or a separately rectified ON input? Test with the white csteps.

The white-noise STA (ring cache, 16 um blocks, z units, 20-90 min) summed over a 240 um disk predicts, for ONE linear
filter + threshold, the response to a full-field increment (+ running sum over delays) and decrement (- the same).
A threshold only shrinks the weaker response, so an ON response clearly above the prediction, or at another time, needs a
separate ON input. Same STA groups as the scf test (ON lobe after / before the OFF, no ON lobe; centre 0-48 um).

csteps: a level every 2 s, alternating above / below grey (100, -100, 90, -90 ... %), 3 repeats of 40 s. Each level
  follows the previous one directly (no grey in between; Laura 14 Dec), so the change at each step is a swing:
  "increments" 90/80/70/60 % (steps 2, 4, 6, 8) come from -100/-90/-80/-70 % (swings +190/+170/+150/+130 %),
  "decrements" -90/-80/-70/-60 % (steps 3, 5, 7, 9) come from +90/+80/+70/+60 % (swings -180/-160/-140/-120 %)
  -> 12 trials each; the first step (from the stimulus start) is left out. Like the scf (steps from dark), each light
  increase comes from a dark-ish level, not from grey. The linear prediction (unit step) is unchanged in shape and sign
  by the step size, so the ON/OFF tests hold; only absolute sizes would scale.
  Response = mean change 30-400 ms after the step minus the 0.5 s before (= during the previous level, not grey); early 30-100 ms, late 150-350 ms; responsive =
  mean / SE over the 3 repeats > 4.3 (t crit, 2 df).
  Blocks: 95 min (stim 8, ~5 min after the white noise: closest, but OFF is reduced then) and 0 min (stim 1) as a check.
Output: Box .../colour_vs_white_03_12/csteps_linear_test_03_12.png + .csv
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
from scipy import stats  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_scf_linear_test_03_12 import GROUP_C, OUT, radius, sta_measures  # noqa: E402
sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, FS, ROOT  # noqa: E402

BLOCKS = {8: "95 min (5 min after the white noise)", 1: "0 min (start, check)"}
INC, DEC = [2, 4, 6, 8], [3, 5, 7, 9]
BIN = 0.01
T_CRIT = 4.30


def csteps_psths(stim):
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    r = st.query(f"stimulus_index=={stim}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
    sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                          ("times", "<", int(starts[-1] + 41 * FS))]).to_pandas()
    edges = np.arange(-0.5, 0.6 + BIN / 2, BIN)
    out = {}
    for c, g in sp.groupby("cell_index"):
        t = g.times.values
        res = []
        for steps in (INC, DEC):
            H = np.array([[np.histogram((t - s) / FS - 2 * i, edges)[0] for i in steps] for s in starts], float) / BIN
            m = gaussian_filter1d(H.mean((0, 1)), 2)
            per_rep = H.mean(1)                                       # repeats x bins (mean over the 4 steps)
            b0 = per_rep[:, :50].mean(1)
            res.append((m - m[:50].mean(), np.stack([per_rep[:, 53:90].mean(1) - b0, per_rep[:, 53:60].mean(1) - b0,
                                                     per_rep[:, 65:85].mean(1) - b0])))
        out[int(c)] = res
    return out, edges[:-1] + BIN / 2


def zval(r):
    return r.mean() / (r.std(ddof=1) / np.sqrt(len(r)) + 1e-9)


def table(store, rr, P):
    rows, drives = [], {}
    for key in store.files:
        cell, ch = key.split("_")
        if ch != "white" or int(cell) not in P:
            continue
        cell = int(cell)
        m = sta_measures(store[key], rr)
        if m is None:
            continue
        drives[cell] = m.pop("drive")
        (_, ron), (_, roff) = P[cell]
        rows.append(dict(cell=cell, **m, obs_on=ron[0].mean(), obs_off=roff[0].mean(), on_z=zval(ron[0]),
                         off_z=zval(roff[0]), on_early=ron[1].mean(), on_early_z=zval(ron[1]), on_late=ron[2].mean(),
                         on_late_z=zval(ron[2])))
    D = pd.DataFrame(rows)
    D["on_resp"], D["off_resp"] = D.on_z > T_CRIT, D.off_z > T_CRIT
    D["obs_ratio"] = D.obs_on.clip(lower=0) / D.obs_off.clip(lower=1e-9)
    return D, drives


def main():
    store = np.load(CACHE / "ring_structure_blocks.npz", allow_pickle=True)
    rr = radius()
    fig = plt.figure(figsize=(16, 10.5))
    fig.suptitle("03/12/2026 white: is the ON in OFF-centre RFs part of one linear filter?  White-noise STA -> predicted "
                 "csteps response (steps to +/-60-90 %, straight from the previous level) vs the measured csteps", x=0.03, ha="left")
    allD = []
    for k, (stim, lab) in enumerate(BLOCKS.items()):
        P, tt = csteps_psths(stim)
        D, drives = table(store, rr, P)
        D["block"] = lab
        allD.append(D)
        x = D[D.off_resp]
        y0 = 0.53 - 0.47 * k
        # a: obs vs predicted ratio
        ax = fig.add_axes([0.05, y0, 0.25, 0.33])
        for g, col in GROUP_C.items():
            q = x[x.group == g]
            ax.scatter(q.pred_ratio_240.clip(upper=1.5), q.obs_ratio.clip(upper=1.5), s=22, color=col, alpha=0.8,
                       edgecolor="none", label=f"{g} ({len(q)})")
        ax.plot([0, 1.5], [0, 1.5], color="k", lw=0.8, ls="--")
        above = (x.obs_ratio > x.pred_ratio_240 + 0.2) & x.on_resp
        ax.set_xlim(-0.05, 1.55); ax.set_ylim(-0.05, 1.55)
        ax.set_xlabel("predicted increment / decrement response (one linear filter)")
        ax.set_ylabel("measured csteps increment / decrement")
        ax.set_title(f"{lab}\nOFF-centre RFs with a decrement response: {above.sum()}/{len(x)} have a real\n"
                     f"increment response > prediction + 0.2", fontsize=9.5)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        # b: early / late increment response by group
        ax = fig.add_axes([0.38, y0, 0.25, 0.33])
        rng = np.random.default_rng(0)
        for wi, cn in enumerate(("on_early", "on_late")):
            for gi, (g, col) in enumerate(GROUP_C.items()):
                v = x[x.group == g][cn].values
                xp = wi * 4 + gi
                ax.scatter(xp + rng.uniform(-0.2, 0.2, len(v)), v, s=14, color=col, alpha=0.8, edgecolor="none")
                if len(v):
                    ax.plot([xp - 0.3, xp + 0.3], [np.median(v)] * 2, color="k", lw=1.5)
        ttl = []
        for other in ("ON lobe after OFF", "ON lobe before OFF"):
            a_, b_ = x[x.group == other], x[x.group == "no ON lobe"]
            if len(a_) >= 3 and len(b_) >= 3:
                p1 = stats.mannwhitneyu(a_.on_early, b_.on_early).pvalue
                p2 = stats.mannwhitneyu(a_.on_late, b_.on_late).pvalue
                ttl.append(f"{other.split()[2]} vs none: early p {p1:.2g}, late p {p2:.2g}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([1, 5]); ax.set_xticklabels(["early\n30-100 ms", "late\n150-350 ms"])
        ax.set_ylabel("csteps increment response (Hz change)")
        ax.set_title("increment response by STA group (black = median)\n" + "\n".join(ttl), fontsize=9)
        # c: group mean PSTHs
        ax = fig.add_axes([0.71, y0, 0.26, 0.33])
        for g, col in GROUP_C.items():
            cs = x[x.group == g].cell.values
            if len(cs) < 3:
                continue
            on = np.mean([P[c][0][0] for c in cs], axis=0)
            off = np.mean([P[c][1][0] for c in cs], axis=0)
            ax.plot(1000 * tt, on, color=col, lw=1.8, label=f"{g}: increment")
            ax.plot(1000 * tt, off, color=col, lw=1.0, ls=":", label=f"{g}: decrement")
            dr = np.mean([drives[c] / np.abs(drives[c][:41]).max() for c in cs], axis=0)
            ax.plot(np.arange(len(dr)) * 10, dr * max(off.max(), 1), color=col, lw=0.8, alpha=0.6)
        ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
        ax.set_xlim(-200, 600)
        ax.set_xlabel("time from step (ms)"); ax.set_ylabel("change in rate (Hz)")
        ax.set_title("group mean csteps: solid = increment, dotted = decrement\nthin = linear drive after an "
                     "increment (scaled)", fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="upper right")

        print(f"--- {lab}: OFF-centre white RFs with a decrement response n = {len(x)}; increment above prediction "
              f"{above.sum()}")
        for g in GROUP_C:
            q = x[x.group == g]
            if len(q):
                print(f"  {g:20s} n={len(q):3d} inc resp {q.on_resp.sum():3d}  pred {q.pred_ratio_240.median():.2f}  "
                      f"obs {q.obs_ratio.median():.2f}  early {q.on_early.median():5.1f} Hz (sig {(q.on_early_z > T_CRIT).sum()})"
                      f"  late {q.on_late.median():5.1f} Hz (sig {(q.on_late_z > T_CRIT).sum()})")
        for t in ttl:
            print("  ", t)
    pd.concat(allD).to_csv(OUT / "csteps_linear_test_03_12.csv", index=False)
    fig.savefig(OUT / "csteps_linear_test_03_12.png", dpi=110)


if __name__ == "__main__":
    main()
