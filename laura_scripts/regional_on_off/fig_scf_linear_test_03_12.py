"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): is the ON in OFF-centre RFs a separate (separately rectified) ON input, or
part of one linear (biphasic) filter? Test with the scf light steps of the same LEDs.

Logic. If a cell is ONE linear filter followed by a threshold, its response to a full-field step is fixed by its STA:
    drive after light ON (t)  = + sum of the space-summed STA over delays 0..t
    drive after light OFF (t) = - the same
  -> predicted ON / OFF ratio = max(+drive) / max(-drive), predicted latencies = where the drives peak.
  A threshold only makes the weaker response weaker still, so for an OFF cell the observed ON / OFF ratio should be AT OR
  BELOW the prediction. An ON response well above it (or at a different time) needs a separately rectified ON input.

STA: ring cache of fig_ring_structure_03_12.py (16 um blocks, z units, pooled colour noise sets A-D, 133-230 min),
  summed over a disk of 240 um (and 480 um as a check) around the cell's centre, delays 0..500 ms.
  OFF-centre RF = the strongest lobe of the 0-48 um centre at -300..-30 ms is OFF.
  Light-ON response also split into early (30-100 ms) and late (150-350 ms) windows; groups compared
  with Mann-Whitney (ON lobe before OFF vs no ON lobe).
Shape of the centre STA: "ON lobe after OFF" (ON at a shorter delay: biphasic filter predicts a fast ON at light on),
  "ON lobe before OFF" (ON at a longer delay: biphasic filter predicts NO ON at light on), "no ON lobe" (< 3 SD).
scf: block 230 min (stim 16, 2.2 min after the colour noise), repeats 2-5. Response = mean change in rate 30-400 ms after
  the step minus the 0.5 s before; responsive = mean / SE over the 4 repeats > 3. Peak time from the PSTH (10 ms bins,
  smoothed 20 ms), 20-400 ms after the step.
Output: Box .../colour_vs_white_03_12/scf_linear_test_03_12.png + .csv
Caveats: the scf steps start from dark and the noise was at mean grey; white has no matching step (not tested).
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

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, FS, ROOT  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
LAGS = -800.0 + 10 * np.arange(100)
CH = ["610", "500", "420", "365"]
LAB = {"610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
LINE = {"610": "#d62728", "500": "#2ca02c", "420": "#1f3fbf", "365": "#9b30c8"}
SCF_IDX = {"610": 1, "500": 4, "420": 6, "365": 7}      # position in the scf (on at 4i s, off at 4i + 2 s)
SCF_STIM, REPS = 16, slice(1, 5)
BIN = 0.01
GROUP_C = {"ON lobe after OFF": "#e08a00", "ON lobe before OFF": "#257de0", "no ON lobe": "#999999"}
NB, BL = 63, 16.0


def radius():
    i = (np.arange(NB) - NB // 2) * BL
    return np.hypot(*np.meshgrid(i, i, indexing="ij"))


def sta_measures(z, rr):
    """Per RF: OFF-centre flag, shape group, linear step predictions for 240 and 480 um disks."""
    win = (LAGS >= -300) & (LAGS <= -30)
    base = LAGS <= -500
    cen = np.nanmean(z[:, rr < 48], axis=1)
    sd = cen[base].std()
    i_off = np.flatnonzero(win)[np.argmin(cen[win])]
    if -cen[i_off] < cen[win].max():
        return None                                          # not an OFF centre
    i_on = np.flatnonzero(win)[np.argmax(cen[win])]
    if cen[i_on] < 3 * sd:
        grp = "no ON lobe"
    else:
        grp = "ON lobe after OFF" if LAGS[i_on] > LAGS[i_off] else "ON lobe before OFF"
    out = dict(group=grp, off_lag=LAGS[i_off], on_lag=LAGS[i_on], on_rel=cen[i_on] / -cen[i_off])
    delays = (LAGS <= 0) & (LAGS >= -500)
    for R in (240, 480):
        s = np.nansum(z[:, rr <= R], axis=1)
        k = s[delays][::-1]                                  # delay 0, 10, ... 500 ms
        drive = np.cumsum(k)
        noise = s[base].std() * np.sqrt(np.arange(1, len(k) + 1))
        d_on, d_off = drive[:41].max(), -drive[:41].min()   # delays up to 400 ms
        out[f"pred_on_{R}"] = max(d_on, 0) / (np.abs(drive).max() + 1e-9)
        out[f"pred_ratio_{R}"] = max(d_on, 0) / max(d_off, 1e-9)
        out[f"pred_on_z_{R}"] = d_on / noise[np.argmax(drive[:41])]
        out[f"pred_on_t_{R}"] = 10 * np.argmax(drive[:41])
        out[f"pred_off_t_{R}"] = 10 * np.argmin(drive[:41])
        if R == 240:
            out["drive"] = drive
    return out


def scf_psths():
    """{cell: {led: (on_psth, off_psth)}} change in Hz, 10 ms bins, -0.5..+0.6 s around the step."""
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    r = st.query(f"stimulus_index=={SCF_STIM}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::8][:int(r.nr_repeats)][REPS]
    sp = pq.read_table(ROOT / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * FS),
                                                          ("times", "<", int(starts[-1] + 33 * FS))]).to_pandas()
    edges = np.arange(-0.5, 0.6 + BIN / 2, BIN)
    out = {}
    for c, g in sp.groupby("cell_index"):
        t = g.times.values
        d = {}
        for led, i in SCF_IDX.items():
            h, ch_rep = [], []
            for t_ev in (4 * i, 4 * i + 2):
                H = np.array([np.histogram((t - s) / FS - t_ev, edges)[0] for s in starts], float) / BIN
                m = gaussian_filter1d(H.mean(0), 2)
                h.append(m - m[:50].mean())
                b0 = H[:, :50].mean(1)
                ch_rep.append(np.stack([H[:, 53:90].mean(1) - b0,          # 30-400 ms minus the 0.5 s before
                                        H[:, 53:60].mean(1) - b0,          # early 30-100 ms
                                        H[:, 65:85].mean(1) - b0]))        # late 150-350 ms
            d[led] = (h, ch_rep)
        out[int(c)] = d
    return out, edges[:-1] + BIN / 2


def observed(hc, tt):
    (on, off), (r_on, r_off) = hc
    w = (tt >= 0.02) & (tt <= 0.4)
    i, j = np.argmax(on[w]), np.argmax(off[w])
    z = lambda r: r.mean() / (r.std(ddof=1) / np.sqrt(len(r)) + 1e-9)
    return dict(obs_on=r_on[0].mean(), obs_off=r_off[0].mean(), on_z=z(r_on[0]), off_z=z(r_off[0]),
                on_early=r_on[1].mean(), on_early_z=z(r_on[1]), on_late=r_on[2].mean(), on_late_z=z(r_on[2]),
                obs_on_t=1000 * tt[w][i], obs_off_t=1000 * tt[w][j])


def main():
    store = np.load(CACHE / "ring_structure_blocks.npz", allow_pickle=True)
    rr = radius()
    P, tt = scf_psths()
    rows, drives = [], {}
    for key in store.files:
        cell, ch = key.split("_")
        if ch not in CH:
            continue
        cell = int(cell)
        m = sta_measures(store[key], rr)
        if m is None or cell not in P:
            continue
        drives[(cell, ch)] = m.pop("drive")
        rows.append(dict(cell=cell, ch=ch, **m, **observed(P[cell][ch], tt)))
    D = pd.DataFrame(rows)
    D["on_resp"], D["off_resp"] = D.on_z > 3, D.off_z > 3
    D["obs_ratio"] = D.obs_on.clip(lower=0) / D.obs_off.clip(lower=1e-9)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "scf_linear_test_03_12.csv", index=False)

    # ---------- figure ----------
    fig = plt.figure(figsize=(17, 13))
    fig.suptitle("03/12/2026: is the ON in OFF-centre RFs part of one linear filter?  "
                 "Colour-noise STA -> predicted scf step response vs the measured scf (230 min)", x=0.03, ha="left")
    lines = []
    for k, ch in enumerate(CH):
        x = D[(D.ch == ch) & D.off_resp]
        # row 1: obs vs predicted ON/OFF ratio
        ax = fig.add_axes([0.05 + 0.24 * k, 0.69, 0.19, 0.22])
        for g, col in GROUP_C.items():
            y = x[x.group == g]
            ax.scatter(y.pred_ratio_240.clip(upper=1.5), y.obs_ratio.clip(upper=1.5), s=22, color=col, alpha=0.8,
                       edgecolor="none", label=f"{g} ({len(y)})")
        ax.plot([0, 1.5], [0, 1.5], color="k", lw=0.8, ls="--")
        above = (x.obs_ratio > x.pred_ratio_240 + 0.2) & x.on_resp
        ax.set_xlim(-0.05, 1.55); ax.set_ylim(-0.05, 1.55)
        ax.set_xlabel("predicted ON / OFF (one linear filter)")
        if k == 0:
            ax.set_ylabel("measured scf ON / OFF")
        ax.set_title(f"{LAB[ch]}: OFF-centre RFs with an scf OFF response\n"
                     f"{above.sum()}/{len(x)} have a real ON response > prediction + 0.2", fontsize=9.5)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        lines.append(f"{LAB[ch]}: n = {len(x)}, ON response above linear prediction: {above.sum()} "
                     f"({100 * above.mean():.0f}%); median obs {x.obs_ratio.median():.2f} vs pred "
                     f"{x.pred_ratio_240.median():.2f}")
        # row 2: early (30-100 ms) and late (150-350 ms) response to light ON, by STA group
        ax = fig.add_axes([0.05 + 0.24 * k, 0.38, 0.19, 0.22])
        rng = np.random.default_rng(0)
        for wi, col_name in enumerate(("on_early", "on_late")):
            for gi, (g, col) in enumerate(GROUP_C.items()):
                v = x[x.group == g][col_name].values
                xpos = wi * 4 + gi
                ax.scatter(xpos + rng.uniform(-0.2, 0.2, len(v)), v, s=14, color=col, alpha=0.8, edgecolor="none")
                if len(v):
                    ax.plot([xpos - 0.3, xpos + 0.3], [np.median(v)] * 2, color="k", lw=1.5)
        ttl = []
        a_, b_ = x[x.group == "ON lobe before OFF"], x[x.group == "no ON lobe"]
        for col_name, lab in (("on_early", "early"), ("on_late", "late")):
            if len(a_) >= 3 and len(b_) >= 3:
                ttl.append(f"{lab}: p = {stats.mannwhitneyu(a_[col_name], b_[col_name]).pvalue:.2g}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([1, 5]); ax.set_xticklabels(["early ON\n30-100 ms", "late ON\n150-350 ms"])
        if k == 0:
            ax.set_ylabel("scf response to light ON (Hz change)")
        ax.set_title("response to light ON by STA group (black = median)\nblue vs grey: " + ",  ".join(ttl),
                     fontsize=9.5)
        # row 3: group mean PSTH ON and OFF vs mean predicted drive
        ax = fig.add_axes([0.05 + 0.24 * k, 0.07, 0.19, 0.22])
        for g, col in GROUP_C.items():
            cs = x[x.group == g].cell.values
            if len(cs) < 3:
                continue
            on = np.mean([P[c][ch][0][0] for c in cs], axis=0)
            off = np.mean([P[c][ch][0][1] for c in cs], axis=0)
            ax.plot(1000 * tt, on, color=col, lw=1.8, label=f"{g}: light ON")
            ax.plot(1000 * tt, off, color=col, lw=1.0, ls=":", label=f"{g}: light OFF")
            dr = np.mean([drives[(c, ch)] / np.abs(drives[(c, ch)][:41]).max() for c in cs], axis=0)
            sc = max(off.max(), 1)
            ax.plot(np.arange(len(dr)) * 10, dr * sc, color=col, lw=0.8, alpha=0.6)
        ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
        ax.set_xlim(-200, 600)
        ax.set_xlabel("time from step (ms)")
        if k == 0:
            ax.set_ylabel("change in rate (Hz)")
        ax.set_title("group mean scf: solid = light ON, dotted = light OFF\nthin = linear drive after light ON "
                     "(scaled)", fontsize=9)
        if k == 3:
            ax.legend(frameon=False, fontsize=7, loc="upper right")

    fig.savefig(OUT / "scf_linear_test_03_12.png", dpi=110)
    print("\n".join(lines))
    # per-group detail
    for ch in CH:
        x = D[(D.ch == ch) & D.off_resp]
        for g in GROUP_C:
            y = x[x.group == g]
            if len(y):
                yr = y[y.on_resp]
                print(f"{ch} {g:20s} n={len(y):3d}  ON resp {len(yr):3d}  pred {y.pred_ratio_240.median():.2f} "
                      f"(480: {y.pred_ratio_480.median():.2f})  obs {y.obs_ratio.median():.2f}  "
                      f"ON lat {yr.obs_on_t.median() if len(yr) else np.nan:.0f}  OFF lat {y.obs_off_t.median():.0f}"
                      f"  pred ON t {y.pred_on_t_240.median():.0f} pred OFF t {y.pred_off_t_240.median():.0f}")
        a = x[x.group == "ON lobe before OFF"]; b = x[x.group == "no ON lobe"]
        if len(a) >= 3 and len(b) >= 3:
            for col in ("on_early", "on_late"):
                u = stats.mannwhitneyu(a[col], b[col])
                print(f"  {ch} {col}: ON-before-OFF median {a[col].median():.1f} Hz (sig {(a[col + '_z'] > 3).sum()}/{len(a)})"
                      f" vs no ON lobe {b[col].median():.1f} Hz (sig {(b[col + '_z'] > 3).sum()}/{len(b)}), p {u.pvalue:.2g}")
        w = stats.wilcoxon(x.obs_ratio - x.pred_ratio_240) if len(x) > 5 else None
        if w is not None:
            print(f"  {ch}: obs - pred ratio median {np.median(x.obs_ratio - x.pred_ratio_240):+.2f}, Wilcoxon p {w.pvalue:.2g}")


if __name__ == "__main__":
    main()
