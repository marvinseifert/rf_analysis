"""
Cell by cell: do the cells that still have a late / second ON after noise = the cells that had the biggest START second
peak? Or = the strong-STA-surround cells, independent of their start peak? (16 Dec 2026, Laura.)

03/12 (start vs 92-95 min, after 1 h of 32 px white noise) and 22/07 P01 (start vs 361-363 min, after 32 px noise),
csteps (increments +50..+90 %) and scf (light on at 460 / 500 / 535 nm).
Cells: every cell firing >= 0.5 Hz in both presentations; the OFF-centre RF cells (QI > 20, SNR >= 20, as in
fig_surround_split_all_presentations.py) also have an STA surround value.
Per cell and presentation (rate change vs before the step):
  'second peak' = mean rate at the START population second-peak time +-40 ms minus the dip before it (+-20 ms); the SAME
     windows are used after noise (from fig_second_peak_timing: 03/12 ~200 ms, 22/07 ~270-285 ms);
  'broad late ON' (csteps) = mean rate in the after-noise strong-weak half-max span (03/12 238-383, 22/07 278-418 ms)
     minus the 200 ms before the step.
Reliability ceiling: odd vs even repeats within the same presentation (Spearman, all cells).
Tests: Spearman start vs after noise (all cells; RF cells); for RF cells also surround vs each, and a partial correlation
(rank residuals) of after noise on start with surround removed, and of after noise on surround with start removed.
Output: Box .../second_on_peak_survey/second_peak_cell_by_cell.png + .csv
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
from fig_surround_split_all_presentations import INC, OUT, RECS, SCF_POS, rf_cells  # noqa: E402

PICK = {"03/12": {"csteps": (1, 8), "scf": (0, 7)}, "22/07": {"csteps": (1, 15), "scf": (0, 16)}}
BROAD = {"03/12": (238, 383), "22/07": (278, 418)}


def per_repeat(root, fs, row, kind):
    """{cell: repeats x time} rate change (Hz), events averaged within a repeat; + t; + rate in the presentation."""
    per, span, bin_, base = (10, 41, 0.005, 0.2) if kind == "csteps" else (8, 33, 0.01, 0.5)
    events = [2 * i for i in INC] if kind == "csteps" else [4 * i for i in SCF_POS]
    starts = (row.begin_fr + np.asarray(row.trigger_fr_relative))[::per][:int(row.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * fs),
                                                         ("times", "<", int(starts[-1] + span * fs))]).to_pandas()
    edges = np.arange(-base, 0.6 + bin_ / 2, bin_)
    t = (edges[:-1] + bin_ / 2) * 1000
    out, rate = {}, {}
    for c, g in sp.groupby("cell_index"):
        x = g.times.values
        rate[c] = ((x >= starts[0]) & (x < starts[-1] + span * fs)).sum() / (len(starts) * span)
        R = []
        for s in starts:
            H = np.mean([np.histogram((x - s) / fs - ev, edges)[0] for ev in events], 0) / bin_
            m = gaussian_filter1d(H, 2 if kind == "csteps" else 1)
            R.append(m - m[t < 0].mean())
        out[int(c)] = np.array(R)
    return out, t, rate


def windows(m, t):
    f = (t >= 20) & (t <= 120)
    i_f = np.flatnonzero(f)[np.argmax(m[f])]
    s = (t >= 170) & (t <= 450)
    i_s = np.flatnonzero(s)[np.argmax(m[s])]
    i_d = i_f + np.argmin(m[i_f:i_s + 1])
    return t[i_d], t[i_s]


def second(y, t, td, ts):
    return y[..., np.abs(t - ts) <= 40].mean(-1) - y[..., np.abs(t - td) <= 20].mean(-1)


def rank_resid(y, x):
    ry, rx = stats.rankdata(y), stats.rankdata(x)
    b = np.polyfit(rx, ry, 1)
    return ry - np.polyval(b, rx)


def main():
    rows, panels = [], []
    for rec, kinds in PICK.items():
        key, root, fs = RECS[rec]
        sur = rf_cells(rec)
        st = Overview.Recording.load(root / "overview").stimulus_df
        for kind, (s0, s1) in kinds.items():
            A, t, ra = per_repeat(root, fs, st[st.stimulus_index == s0].iloc[0], kind)
            B, _, rb = per_repeat(root, fs, st[st.stimulus_index == s1].iloc[0], kind)
            cells = sorted(c for c in A if c in B and ra[c] >= 0.5 and rb[c] >= 0.5)
            td, ts = windows(np.mean([A[c].mean(0) for c in cells], 0), t)
            a = np.array([second(A[c].mean(0), t, td, ts) for c in cells])
            b = np.array([second(B[c].mean(0), t, td, ts) for c in cells])
            lo, hi = BROAD[rec]
            broad = np.array([B[c].mean(0)[(t >= lo) & (t <= hi)].mean() for c in cells])
            # split-half reliability (odd vs even repeats)
            rel = {}
            for nm, D in (("start", A), ("after", B)):
                o = [second(D[c][0::2].mean(0), t, td, ts) for c in cells]
                e = [second(D[c][1::2].mean(0), t, td, ts) for c in cells]
                rel[nm] = stats.spearmanr(o, e)[0]
            r_all, p_all = stats.spearmanr(a, b)
            r_br, p_br = stats.spearmanr(a, broad)
            d = dict(recording=rec, kind=kind, t_dip=td, t_second=ts, n_all=len(cells), rel_start=rel["start"],
                     rel_after=rel["after"], rho_start_after=r_all, p_start_after=p_all, rho_start_broad=r_br, p_start_broad=p_br)
            rf = [i for i, c in enumerate(cells) if c in sur]
            s = np.array([sur[cells[i]] for i in rf])
            if len(rf) > 8:
                ar, br, bb = a[rf], b[rf], broad[rf]
                d.update(n_rf=len(rf),
                         rho_sur_start=stats.spearmanr(s, ar)[0], p_sur_start=stats.spearmanr(s, ar)[1],
                         rho_sur_after=stats.spearmanr(s, br)[0], p_sur_after=stats.spearmanr(s, br)[1],
                         rho_sur_broad=stats.spearmanr(s, bb)[0], p_sur_broad=stats.spearmanr(s, bb)[1],
                         rho_start_after_rf=stats.spearmanr(ar, br)[0], p_start_after_rf=stats.spearmanr(ar, br)[1])
                for nm, y in (("after", br), ("broad", bb)):
                    r1 = stats.spearmanr(rank_resid(y, s), rank_resid(ar, s))      # start, surround removed
                    r2 = stats.spearmanr(rank_resid(y, ar), rank_resid(s, ar))     # surround, start removed
                    d[f"partial_{nm}_start|sur"], d[f"p_partial_{nm}_start|sur"] = r1
                    d[f"partial_{nm}_sur|start"], d[f"p_partial_{nm}_sur|start"] = r2
            rows.append(d)
            panels.append((d, a, b, broad, rf, s))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()})
    D = pd.DataFrame(rows)
    D.round(4).to_csv(OUT / "second_peak_cell_by_cell.csv", index=False)

    fig, ax = plt.subplots(len(panels), 3, figsize=(17, 4.3 * len(panels)))
    for i, (d, a, b, broad, rf, s) in enumerate(panels):
        tag = f"{d['recording']} {d['kind']}"
        rest = [j for j in range(len(a)) if j not in rf]
        # 1 start vs after (same window)
        x = ax[i, 0]
        x.scatter(a[rest], b[rest], s=10, color="#cccccc", label="no RF value")
        sc = x.scatter(a[rf], b[rf], s=22, c=s, cmap="viridis", edgecolor="k", lw=0.3, label="OFF-centre RF (colour = surround)")
        x.axhline(0, color="k", lw=0.4); x.axvline(0, color="k", lw=0.4)
        x.set_xlabel(f"START second peak (Hz, {d['t_second']:.0f} ms)"); x.set_ylabel("AFTER NOISE, same window (Hz)")
        x.set_title(f"{tag}: same-window peak, start vs after\nall cells rho {d['rho_start_after']:+.2f} (p {d['p_start_after']:.3g}, "
                    f"n {d['n_all']});  reliability start {d['rel_start']:.2f}, after {d['rel_after']:.2f}", loc="left", fontsize=9)
        if i == 0:
            x.legend(fontsize=7, frameon=False)
        plt.colorbar(sc, ax=x, fraction=0.04, label="STA surround ON / |centre|")
        # 2 start vs broad after
        x = ax[i, 1]
        x.scatter(a[rest], broad[rest], s=10, color="#cccccc")
        x.scatter(a[rf], broad[rf], s=22, c=s, cmap="viridis", edgecolor="k", lw=0.3)
        x.axhline(0, color="k", lw=0.4); x.axvline(0, color="k", lw=0.4)
        lo, hi = BROAD[d["recording"]]
        x.set_xlabel("START second peak (Hz)"); x.set_ylabel(f"AFTER NOISE broad late ON {lo}-{hi} ms (Hz)")
        x.set_title(f"start peak vs broad late ON after noise\nall cells rho {d['rho_start_broad']:+.2f} (p {d['p_start_broad']:.3g})",
                    loc="left", fontsize=9)
        # 3 bars: what predicts after noise in RF cells
        x = ax[i, 2]
        labs, vals, ps = [], [], []
        for nm in ("after", "broad"):
            for k, l in ((f"partial_{nm}_start|sur", f"start peak\n(surround removed)"),
                         (f"partial_{nm}_sur|start", f"surround\n(start removed)")):
                labs.append(f"{'same window' if nm == 'after' else 'broad'}:\n{l}")
                vals.append(d.get(k, np.nan)); ps.append(d.get("p_" + k, np.nan))
        cols = ["#1f4e9c", "#c44e1a", "#1f4e9c", "#c44e1a"]
        x.bar(range(4), vals, color=cols, alpha=0.8)
        for j, (v, p) in enumerate(zip(vals, ps)):
            x.text(j, v + (0.03 if v >= 0 else -0.08), f"p {p:.3g}", ha="center", fontsize=8)
        x.axhline(0, color="k", lw=0.5); x.set_ylim(-0.6, 0.8)
        x.set_xticks(range(4), labs, fontsize=7.5)
        x.set_title(f"RF cells (n {d.get('n_rf', 0)}): partial rank correlation with AFTER-NOISE response\n"
                    f"surround vs start peak itself: rho {d.get('rho_sur_start', np.nan):+.2f}", loc="left", fontsize=9)
    fig.suptitle("Cell by cell: is the after-noise late ON carried by the cells that had the biggest START second peak, "
                 "or by the strong-STA-surround cells? (cells firing >= 0.5 Hz in both presentations)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT / "second_peak_cell_by_cell.png", dpi=85)
    print("saved")


if __name__ == "__main__":
    main()
