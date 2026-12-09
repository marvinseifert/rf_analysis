"""
ON vs OFF white-noise STAs across recordings / retinal regions (9 Dec 2026, Laura) - companion of on_off_by_region.py.
RF per recording: the white-noise channel used for clustering (rf_sources in retina_master.sqlite), plus 22/10 P0
(32px 15 Hz) and 03/12 (32px white A+B+C pooled). Cells with QI > 10; sign = largest deviation of sta_single_pixel from its
baseline (-800..-500 ms) within -300..-30 ms, counted only if > 4 x baseline SD (ON = brighter before spikes).
Also plotted: % ON cells from the first csteps (on_off_by_region.csv) for the same recording.
Note: 22/04, 24/04, 14/05, 15/05 use 12px noise after the 20/04/2026 pixel-size change (not used for clustering RFs);
the STA sign is still valid.
Output: Box Figures/rf_analysis/regional_on_off/sta_on_off_by_region.png + .csv
"""
import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

DB = "/mnt/mea_nas/Laura/RGC_clustering/master_data_extraction/retina_master.sqlite"
SEL = "/mnt/mea_nas/Laura/RGC_clustering/master_data_extraction/master_stimulus_selection.json"
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
EXTRA = [("22_10_2026", "Phase_00", "/mnt/mea_nas/Laura/zebrafish_22_10_2026/Phase_00/noise_analysis/noise_data_v2.nc", None),
         ("03_12_2026", "Phase_00", "/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00/noise_analysis_32px_white_QI10/noise_data_v2.nc", None)]


def count(path, channel):
    d = xr.open_dataset(path)
    ch = channel if channel is not None else d.channel.values[0]
    t = d.time_max.values.astype(float)
    w, base = (t >= -300) & (t <= -30), t <= -500
    q = d.quality.sel(channel=ch).values
    S = d.sta_single_pixel.sel(channel=ch).values
    on = off = unclear = 0
    for i in np.flatnonzero(q > 10):
        v = S[i][w] - np.nanmean(S[i][base]); sd = np.nanstd(S[i][base])
        if not np.isfinite(v).any():
            unclear += 1; continue
        k = np.nanargmax(np.abs(v))
        if abs(v[k]) > 4 * sd:
            on += v[k] > 0; off += v[k] < 0
        else:
            unclear += 1
    return int(on), int(off), int(unclear)


def main():
    regions = json.load(open(SEL))["regions"]
    c = sqlite3.connect(DB)
    src = pd.read_sql("select recording, channel, provenance from rf_sources", c)
    ph = pd.read_sql("select recording, phase from recordings", c).set_index("recording").phase
    rows = []
    for _, r in src.iterrows():
        path = json.loads(r.provenance)["file"]["path"]
        rows.append((r.recording, ph[r.recording], path, r.channel))
    rows += EXTRA
    out = []
    for rec, phase, path, ch in rows:
        on, off, unc = count(path, ch)
        reg = regions.get(f"{rec}/{phase}", "unknown (03/12)" if rec == "03_12_2026" else "not listed")
        out.append(dict(region=reg, recording=rec, sta_ON=on, sta_OFF=off, unclear=unc,
                        pct_sta_ON=round(100 * on / max(on + off, 1))))
        print(rec, on, off, flush=True)
    T = pd.DataFrame(out)
    cs = pd.read_csv(OUT / "on_off_by_region.csv")
    T = T.merge(cs[["recording", "%ON"]].rename(columns={"%ON": "pct_csteps_ON"}), on="recording", how="left")
    T = T.sort_values(["region", "recording"]).reset_index(drop=True)
    T.to_csv(OUT / "sta_on_off_by_region.csv", index=False)
    print(T.to_string())
    fig, ax = plt.subplots(figsize=(13, 6.5))
    x = np.arange(len(T))
    n = T.sta_ON + T.sta_OFF
    pon = 100 * T.sta_ON / n.clip(lower=1)
    ax.bar(x, 100 - pon, color="#2580e0", width=0.8, label="OFF STA")
    ax.bar(x, pon, bottom=100 - pon, color="#f2a900", width=0.8, label="ON STA")
    ax.plot(x, 100 - T.pct_csteps_ON, "k_", ms=22, mew=2.5, label="csteps: % ON cells (shown from the top)")
    for i, nn in enumerate(n):
        ax.text(i, 101, str(nn), ha="center", fontsize=8)
    ax.set_xticks(x, [f"{a}\n{b}" for a, b in zip(T.region, T.recording)], rotation=70, ha="right", fontsize=8)
    ax.set_ylabel("% of white-noise RFs (QI > 10, clear STA)"); ax.set_ylim(0, 106)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.1), fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("White-noise STA polarity per recording, grouped by retinal region (number = RFs; black dash = ON "
                 "fraction from csteps)", loc="left", fontsize=11, pad=26)
    fig.tight_layout()
    fig.savefig(OUT / "sta_on_off_by_region.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
