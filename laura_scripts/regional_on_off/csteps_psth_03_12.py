"""
03/12/2026 csteps PSTHs by RF group (9 Dec 2026, Laura): is the ON step response of ON-OFF cells WITHOUT a white surround
fast (direct ON input hidden from the STA) or delayed (rebound / slow full-field input)?
First csteps (0 min), as on_off_by_region.py; steps every 2 s from t = 2i s. Bright steps = +50..+100 %, dark steps =
-50..-100 %. PSTH per cell (10 ms bins, -0.5..2 s around step onset, mean over steps x repeats, baseline 0.5 s before
subtracted). Groups from cells_03_12.csv: ON-OFF no surround, ON-OFF with surround, OFF only.
Per cell: ON latency = time of the peak of the bright-step PSTH in 0-1 s (smoothed 30 ms); OFF latency likewise.
Output: Box Figures/rf_analysis/regional_on_off/csteps_psth_03_12.png + csteps_psth_03_12.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import uniform_filter1d
from polarspike import Overview

from on_off_by_region import CON, EXTRA

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
ROOT = EXTRA["03_12_2026/Phase_00"][0]
FS = 20000
EDGES = np.arange(-0.5, 2.0001, 0.01)
T = EDGES[:-1] + 0.005
CW = plt.get_cmap("coolwarm")


def main():
    R = pd.read_csv(OUT / "cells_03_12.csv")
    R = R[R.csteps.isin(["ON-OFF", "OFF", "ON"]) & (R.white_sta == "OFF")]
    R["group"] = np.where(R.csteps == "ON-OFF", np.where(R.white_surround, "ON-OFF, with surround",
                                                          "ON-OFF, no surround"), R.csteps + " only")
    rec = Overview.Recording.load(ROOT / "overview")
    s = rec.stimulus_df
    si = int(s[s.stimulus_name.str.startswith("csteps")].stimulus_index.min())
    r = s.query(f"stimulus_index=={si}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
    sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                       filters=[("times", ">=", int(starts[0]) - FS),
                                ("times", "<", int(starts[-1]) + 41 * FS)]).to_pandas()
    sp = sp[sp.cell_index.isin(R.cell)]
    rows, ps = [], {}
    for c, g in sp.groupby("cell_index"):
        out = {}
        for name, sel in (("bright", [i for i, k in enumerate(CON) if k >= 50]),
                          ("dark", [i for i, k in enumerate(CON) if k <= -50])):
            h = []
            for s0 in starts:
                x = (g.times.values - s0) / FS
                for i in sel:
                    h.append(np.histogram(x - 2 * i, EDGES)[0])
            h = np.mean(h, 0) / 0.01
            h = h - h[T < 0].mean()
            out[name] = h
        ps[int(c)] = out
        sm = {k: uniform_filter1d(v, 3) for k, v in out.items()}
        w = (T > 0) & (T < 1)
        rows.append(dict(cell=int(c), on_lat_ms=1000 * T[w][np.argmax(sm["bright"][w])],
                         on_peak_hz=sm["bright"][w].max(), off_lat_ms=1000 * T[w][np.argmax(sm["dark"][w])],
                         off_peak_hz=sm["dark"][w].max()))
    L = pd.DataFrame(rows).merge(R[["cell", "group"]], on="cell")
    L.to_csv(OUT / "csteps_psth_03_12.csv", index=False)
    groups = ["ON-OFF, no surround", "ON-OFF, with surround", "OFF only", "ON only"]
    print(L.groupby("group")[["on_lat_ms", "off_lat_ms", "on_peak_hz", "off_peak_hz"]].median().round(0)
          .reindex(groups).to_string())
    print(L.groupby("group").size().reindex(groups).to_dict())

    fig, axs = plt.subplots(3, len(groups), figsize=(17, 10), gridspec_kw=dict(height_ratios=[1, 2.2, 2.2]))
    for j, gname in enumerate(groups):
        cells = L[L.group == gname].sort_values("on_lat_ms").cell.tolist()
        if not cells:
            for a in axs[:, j]:
                a.axis("off")
            continue
        a = axs[0, j]
        for name, col in (("bright", CW(1.0)), ("dark", CW(0.0))):
            m = np.mean([ps[c][name] for c in cells], 0)
            a.plot(T, uniform_filter1d(m, 3), color=col, lw=1.5, label=f"{name} steps (50-100 %)")
        a.axvline(0, color="k", lw=0.6); a.axhline(0, color="#bbbbbb", lw=0.6)
        a.set_title(f"{gname} (n = {len(cells)})", fontsize=11, fontweight="bold")
        a.set_xlim(-0.5, 2); a.spines[["top", "right"]].set_visible(False)
        a.set_ylabel("rate change (Hz)" if j == 0 else "")
        if j == 0:
            a.legend(frameon=False, fontsize=8)
        for k, name in enumerate(("bright", "dark")):
            a = axs[1 + k, j]
            M = np.array([uniform_filter1d(ps[c][name], 3) for c in cells])
            M = M / (np.abs(M).max(1, keepdims=True) + 1e-9)
            a.imshow(M, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1, extent=[T[0], T[-1], len(cells), 0],
                     interpolation="nearest")
            a.axvline(0, color="k", lw=0.6)
            a.set_yticks([])
            a.set_ylabel(f"{name} steps: cells\n(sorted by ON latency)" if j == 0 else "")
            if k == 1:
                a.set_xlabel("time from step (s)")
    fig.suptitle("03/12/2026 first csteps (0 min): responses to bright and dark steps, by white-RF group "
                 "(all white centres OFF).\nTop: group mean; heatmaps: each cell (row) scaled to its own max, "
                 "red = firing up, blue = firing down", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "csteps_psth_03_12.png", dpi=100)
    print("saved")


if __name__ == "__main__":
    main()
