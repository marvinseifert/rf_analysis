"""
Figure E7 (15 Dec 2026): do DIFFERENT noise frames help more than REPEATING the same frames? Tested inside each
recording, so retina, adaptation and RF drift do not enter.

STA noise = SD of the STA at non-causal lags (stimulus AFTER the spike; each lag map minus its spatial mean). It has
two parts: spike randomness (averages out with more spikes, also over repeated frames) and chance patterns in the
frames themselves (identical in every repeat of the same file -> do not average out over repeats).
Reads CACHE/rf_quality_vs_time*.pkl (noise column) and *_sets.npz (STA of each 20-min part) from build_15 / build_17.
Cells: quality > 8 at 60 min, >= 300 spikes in every 20-min part.

Panel A: noise of the cumulative STA relative to its 20-min value (median of RF cells); dashed = 1 / sqrt(spikes),
         what independent data give.
Panel B: noise of the pooled 60-min STA divided by the noise expected if the three 20-min parts were independent
         (sqrt of the summed per-part noise variances). 1 = frames as good as new; sqrt(3) = 1.73 = the extra repeats
         removed no noise at all. 03/12 (three different files) is the control.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_17_rf_quality_vs_time_14_08 import RECS
from config import CACHE, GREY, INK, clean, save

TAGS = ["03_12_2026", "22_07_2026", "14_08_2026", "13_08_2026", "22_10_2026", "07_08_2026", "12_08_2026"]
C_UNIQUE, C_REP = "#0b2f5e", "#2e9e6a"


def files(tag):
    if tag == "03_12_2026":
        return "rf_quality_vs_time.pkl", "rf_quality_vs_time_sets.npz", list("ABC")
    return f"rf_quality_vs_time_{tag}.pkl", f"rf_quality_vs_time_{tag}_sets.npz", ["R1", "R2", "R3"]


def penalty(tag):
    fp, fz, sets = files(tag)
    df = pd.read_pickle(CACHE / fp)
    s = df.pivot(index="cell", columns="step", values="snr")
    z = np.load(CACHE / fz)
    L = z["lags"]
    ac = L < 0
    rf = s.index[s[60] > 8]
    idx = np.searchsorted(z["cells"], rf)
    n = np.stack([z[f"n_{k}"][idx] for k in sets])
    keep = (n >= 300).all(0)
    idx, n, cells = idx[keep], n[:, keep], rf[keep]

    def nvar(a):
        x = a[:, ac]
        x = x - x.mean(2, keepdims=True)
        return x.var((1, 2))

    sums = [z[f"sta_{k}"][idx] * z[f"n_{k}"][idx][:, None, None] for k in sets]
    N = n.sum(0)
    measured = nvar(sum(sums) / N[:, None, None])
    independent = sum(nvar(S) for S in sums) / N ** 2
    return np.sqrt(measured / independent), df, cells


def main():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    rows = []
    for i, tag in enumerate(TAGS):
        ratio, df, cells = penalty(tag)
        noise = df.pivot(index="cell", columns="step", values="noise").loc[cells]
        nsp = df.pivot(index="cell", columns="step", values="n_spikes").loc[cells]
        t = noise.columns.values.astype(float)
        col, lw = (C_UNIQUE, 2.6) if tag == "03_12_2026" else (C_REP, 1.0)
        lab = ("03/12: 3 different files" if tag == "03_12_2026"
               else ("1 file played 3x (6 recordings)" if i == 1 else None))
        ax[0].plot(t, noise.div(noise[20], axis=0).median().values, color=col, lw=lw, label=lab, alpha=1 if lw > 2 else 0.8)
        if tag == "03_12_2026":
            ax[0].plot(t, np.sqrt(nsp[20].values[:, None] / nsp.values).mean(0), "--", color=GREY, lw=1.5,
                       label="1 / sqrt(spikes): independent data")
        hz = 15 if tag == "03_12_2026" else RECS[tag][4]
        rows.append(dict(rec=tag[:5].replace("_", "/"), hz=hz, cells=len(cells), median=np.median(ratio),
                         q25=np.percentile(ratio, 25), q75=np.percentile(ratio, 75), unique=tag == "03_12_2026"))
    a = ax[0]
    for x0 in (20, 40):
        a.axvline(x0, color="#e3e3e3", lw=1, zorder=0)
    a.set(xlabel="minutes of 32px white noise shown", ylabel="STA noise relative to 20 min", xlim=(0, 61), ylim=(0.4, 2.5))
    a.set_yscale("log")
    a.set_yticks([0.5, 0.6, 0.8, 1, 1.5, 2], ["0.5", "0.6", "0.8", "1", "1.5", "2"])
    a.yaxis.set_minor_formatter(plt.NullFormatter())
    a.legend(frameon=False, loc="upper right", fontsize=8)
    a.text(0.02, 0.04, "after the first repeat the noise falls more slowly\nwhen the same frames are shown again",
           transform=a.transAxes, fontsize=8, color=INK)
    a.set_title("A   STA noise over time (median of RF cells)")
    clean(a)

    a = ax[1]
    r = pd.DataFrame(rows)
    for k, row in r.iterrows():
        uniq = bool(row["unique"])                      # (row.unique would be the pandas method)
        col = C_UNIQUE if uniq else C_REP
        a.errorbar(k, row["median"], yerr=[[row["median"] - row.q25], [row.q75 - row["median"]]], fmt="o", color=col,
                   ms=8 if uniq else 6, capsize=3)
        a.annotate(f"x{row['median']:.2f}", (k, row.q75), xytext=(0, 4), textcoords="offset points", ha="center",
                   fontsize=8, color=col)
    a.axhline(1, color=C_UNIQUE, lw=0.8, ls=":")
    a.axhline(np.sqrt(3), color=GREY, lw=0.8, ls=":")
    a.text(len(r) - 0.5, 1.0, "frames as good as new", ha="right", va="bottom", fontsize=8, color=C_UNIQUE)
    a.text(len(r) - 0.5, np.sqrt(3), "repeats removed no noise (x1.73)", ha="right", va="bottom", fontsize=8, color=GREY)
    a.set_xticks(range(len(r)), [f"{x.rec}\n{'different' if x.unique else 'same'}\n({x.cells} cells)" for x in r.itertuples()],
                 fontsize=8)
    a.set(ylabel="noise of the 60-min STA\n/ noise if the three 20-min parts were independent", ylim=(0.9, 1.85),
          xlim=(-0.5, len(r) - 0.4))
    a.set_title("B   cost of repeating frames (within each recording)")
    clean(a)
    fig.tight_layout()
    save(fig, "E7_unique_vs_repeated_frames", "E_practical")
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
