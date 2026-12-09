"""
Do the cells with ON white-noise STAs also respond ON in the csteps? (9 Dec 2026, Laura)
Per recording with a white RF: each cell's STA sign (as sta_on_off_by_region.py: QI > 10, clear STA) against its csteps
class (on_off_by_region_cells.csv: first csteps, ON / ON-OFF / OFF / no clear response; or "csteps QI <= 0.5").
Same cell_index in both (same sorting / phase). Output: sta_vs_csteps_cells.csv + crosstab printed and a figure.
"""
import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from sta_on_off_by_region import DB, EXTRA, OUT


def signs(path, channel):
    d = xr.open_dataset(path)
    ch = channel if channel is not None else d.channel.values[0]
    t = d.time_max.values.astype(float)
    w, base = (t >= -300) & (t <= -30), t <= -500
    q = d.quality.sel(channel=ch).values
    S = d.sta_single_pixel.sel(channel=ch).values
    out = {}
    for i in np.flatnonzero(q > 10):
        v = S[i][w] - np.nanmean(S[i][base]); sd = np.nanstd(S[i][base])
        if np.isfinite(v).any():
            k = np.nanargmax(np.abs(v))
            if abs(v[k]) > 4 * sd:
                out[int(d.cell_index.values[i])] = "ON" if v[k] > 0 else "OFF"
    return out


def main():
    c = sqlite3.connect(DB)
    src = pd.read_sql("select recording, channel, provenance from rf_sources", c)
    rows = [(r.recording, json.loads(r.provenance)["file"]["path"], r.channel) for _, r in src.iterrows()]
    rows += [(rec, path, ch) for rec, _, path, ch in EXTRA]
    cs = pd.read_csv(OUT / "on_off_by_region_cells.csv")
    cs = cs[cs.recording.isin([r[0] for r in rows])]
    recs = []
    for rec, path, ch in rows:
        sg = signs(path, ch)
        cls = cs[cs.recording == rec].set_index("cell").type
        for cell, s in sg.items():
            recs.append(dict(recording=rec, cell=cell, sta=s, csteps=cls.get(cell, "csteps QI <= 0.5")))
        print(rec, flush=True)
    D = pd.DataFrame(recs)
    D.to_csv(OUT / "sta_vs_csteps_cells.csv", index=False)
    order = ["ON", "ON-OFF", "OFF", "no clear step response", "csteps QI <= 0.5"]
    X = pd.crosstab(D.sta, D.csteps).reindex(columns=order, fill_value=0)
    print("\nALL recordings: STA sign (rows) x csteps class (columns)\n", X.to_string())
    on = D[D.sta == "ON"]
    print("\nON-STA cells per recording x csteps class\n",
          pd.crosstab(on.recording, on.csteps).reindex(columns=order, fill_value=0).to_string())
    # figure: for ON- and OFF-STA cells, the share of csteps classes (cells with csteps QI > 0.5)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    cols = {"ON": "#f2a900", "ON-OFF": "#8c8c8c", "OFF": "#2580e0", "no clear step response": "#e6e6e6"}
    for ax, s in zip(axs, ("ON", "OFF")):
        x = D[(D.sta == s) & (D.csteps != "csteps QI <= 0.5")]
        per = pd.crosstab(x.recording, x.csteps).reindex(columns=list(cols), fill_value=0)
        bottom = np.zeros(len(per))
        for k, col in cols.items():
            ax.bar(range(len(per)), per[k].values, bottom=bottom, color=col, label=k)
            bottom += per[k].values
        n_all = D[D.sta == s].groupby("recording").size().reindex(per.index)
        for i, (r, tot) in enumerate(zip(per.index, bottom)):
            ax.text(i, tot + 0.3, f"{int(tot)}/{int(n_all[r])}", ha="center", fontsize=7)
        ax.set_xticks(range(len(per)), per.index, rotation=70, ha="right", fontsize=8)
        ax.set_ylabel("cells (white STA, and csteps QI > 0.5)")
        ax.set_title(f"{'ab'[s == 'OFF']}  cells with {s} white STA: their csteps class\n    (label = with csteps QI > 0.5 / "
                     f"all {s}-STA cells)", loc="left", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
        if s == "ON":
            ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "sta_vs_csteps_cells.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
