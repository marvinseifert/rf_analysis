"""
Figure E5 (15 Dec 2026): white 32px RF quality vs minutes of noise in 8 recordings.
03/12/2026 = three DIFFERENT 20-min files; all others = ONE 20-min file played 3x identically.
Reads CACHE/rf_quality_vs_time.pkl (build_15, 03/12) and rf_quality_vs_time_<rec>.pkl (build_17).

RF cells = quality (peak / noise SD) > 8 after 60 min (cells without an RF reach ~4).
Panel A: median quality of the RF cells relative to its 20-min value; dashed grey = growth expected if every extra
         spike added new information (sqrt of the spike ratio; median over all recordings).
Panel B: cells passing QI 20 as % of the cells passing at 60 min. QI = pipeline QI formula on 32 um blocks, threshold
         matched by count to each recording's own pipeline QI at 60 min (noise_analysis_QI10, else noise_analysis).
01/10/2026 (20 Hz) left out: no cell has a 32px RF (pipeline QI max 14).
Panel C: per recording, median growth from 20 to 60 min vs the growth its extra spikes predict.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from build_17_rf_quality_vs_time_14_08 import NAS, RECS
from config import CACHE, GREY, INK, ROOT, clean, save

EXCLUDE = {"01_10_2026"}   # no 32px RFs at all (pipeline QI max 14, none > 20) -> left out
C_UNIQUE = "#0b2f5e"
C15 = ["#2e9e6a", "#5bb98b", "#1f7a50", "#8fd1ae", "#3f8f6f"]     # 15 Hz repeat recordings (greens)
C20 = ["#7a7a7a", "#b0b0b0"]                                       # 20 Hz repeat recordings (greys)


def pipeline_qi(tag):
    if tag == "03_12_2026":
        p, ch = ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc", "32px_15Hz_20mins_shuffle_x4_A_B_C_combined"
    else:
        root = NAS / f"zebrafish_{tag}" / RECS[tag][0]
        p = root / "noise_analysis_QI10/noise_data_v2.nc"
        if not p.exists():
            p = root / "noise_analysis/noise_data_v2.nc"
        ds = xr.open_dataset(p)
        ch = [c for c in ds.channel.values if str(c).startswith("32px")][0]
    return xr.open_dataset(p).quality.sel(channel=ch).to_series()


def load(tag):
    df = pd.read_pickle(CACHE / ("rf_quality_vs_time.pkl" if tag == "03_12_2026" else f"rf_quality_vs_time_{tag}.pkl"))
    s = df.pivot(index="cell", columns="step", values="snr")
    n = df.pivot(index="cell", columns="step", values="n_spikes")
    q = df.pivot(index="cell", columns="step", values="qi_block")
    pq_ = pipeline_qi(tag).reindex(q.index)
    k = int((pq_ > 20).sum())
    thr = np.sort(q[60].dropna().values)[::-1][k - 1]      # NaN = cells without spikes
    agree = len(set(q.index[q[60] >= thr]) & set(pq_.index[pq_ > 20]))
    return s, n, q, thr, k, agree


def main():
    tags = ["03_12_2026"] + [t for t in RECS if t not in EXCLUDE]
    style, i15, i20 = {}, 0, 0
    for t in tags:
        if t == "03_12_2026":
            style[t] = dict(color=C_UNIQUE, lw=2.6, ls="-")
        elif RECS[t][4] == 20:
            style[t] = dict(color=C20[i20], lw=1.4, ls="-")
            i20 += 1
        else:
            style[t] = dict(color=C15[i15], lw=1.4, ls="-")
            i15 += 1

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.8), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    exp_all, rows = [], []
    for t in tags:
        s, n, q, thr, k, agree = load(t)
        rf = s.index[s[60] > 8]
        ok = rf[n.loc[rf, 20] >= 100]
        tt = s.columns.values.astype(float)
        rel = s.loc[rf].div(s.loc[rf, 20], axis=0).median()
        exp_all.append(np.sqrt(n.loc[ok].div(n.loc[ok, 20], axis=0)).median())
        hz = 15 if t == "03_12_2026" else RECS[t][4]
        lab = f"{t[:5].replace('_', '/')} ({hz} Hz, {len(rf)} RF cells)" + (" - 3 different files" if t == "03_12_2026" else "")
        ax[0].plot(tt, rel.values, label=lab, **style[t])
        cnt = (q > thr).sum(0)
        ax[1].plot(tt, 100 * cnt.values / max(cnt[60], 1), **style[t])
        g = float((s.loc[ok, 60] / s.loc[ok, 20]).median())
        e = float(np.sqrt(n.loc[ok, 60] / n.loc[ok, 20]).median())
        ax[2].scatter(e, g, s=60 if t == "03_12_2026" else 35, color=style[t]["color"], zorder=3, edgecolor="white", lw=0.5)
        dy = {"22_07_2026": -7, "14_08_2026": 5}.get(t, 0)          # two points sit on top of each other
        ax[2].annotate(t[:5].replace("_", "/"), (e, g), xytext=(5, dy), textcoords="offset points", va="center",
                       fontsize=8, color=style[t]["color"])
        rows.append(dict(rec=t, hz=hz, rf_cells=len(rf), gain40=round(float(rel[40]), 2), gain60=round(g, 2),
                         expected60=round(e, 2), qi20_at20=int(cnt[20]), qi20_at40=int(cnt[40]), qi20_at60=int(cnt[60]),
                         pct_found_by20=round(100 * cnt[20] / max(cnt[60], 1)), qi_thr=round(float(thr), 1),
                         pipeline_qi20=k, agree=agree))

    a = ax[0]
    tt = np.arange(1, 61)
    a.plot(tt[19:], pd.concat(exp_all, axis=1).median(1).values[19:], "--", color=GREY, lw=1.5,
           label="expected if every spike added new information")
    for x0 in (20, 40):
        a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
    a.axhline(1, color="#e3e3e3", lw=1, zorder=0)
    a.set(xlabel="minutes of 32px white noise shown", ylabel="RF quality relative to 20 min", xlim=(0, 61), ylim=(0, 2.1))
    a.legend(frameon=False, loc="lower right", fontsize=7)
    a.set_title("A   quality vs time (median of RF cells)")
    clean(a)

    a = ax[1]
    for x0 in (20, 40):
        a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
    a.set(xlabel="minutes of 32px white noise shown", ylabel="cells with QI > 20\n(% of those found by 60 min)",
          xlim=(0, 61), ylim=(0, 105))
    a.text(0.97, 0.05, "QI formula on 32 um blocks,\nthreshold matched to each\nrecording's pipeline QI",
           transform=a.transAxes, ha="right", fontsize=8, color=GREY)
    a.set_title("B   RF cells found")
    clean(a)

    a = ax[2]
    a.plot((1, 2.4), (1, 2.4), "--", color=GREY, lw=1)
    a.text(2.35, 2.35, "every spike adds\nnew information", ha="right", va="bottom", fontsize=8, color=GREY)
    a.axhline(1, color="#e3e3e3", lw=1, zorder=0)
    a.set(xlim=(1, 2.5), ylim=(0.9, 2.5), xlabel="expected growth 20 -> 60 min\n(square root of spikes at 60 / at 20 min)",
          ylabel="measured growth 20 -> 60 min\n(median of RF cells)")
    a.set_title("C   growth after 20 min, per recording")
    clean(a)
    fig.tight_layout()
    save(fig, "E5_quality_vs_time_all_recordings", "E_practical")
    out = pd.DataFrame(rows)
    out.to_csv(Path(__file__).resolve().parents[1] / "results/E_practical/E5_quality_vs_time_all_recordings.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
