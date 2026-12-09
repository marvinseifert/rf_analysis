"""
Per-cell heatmap (9 Dec 2026, Laura): one row per cell with a measured surround; columns
  1. csteps class (ON only / ON-OFF / OFF only)
  2. white-noise STA polarity (ON / OFF)
  3. centre: polarity (colour), all at full colour (the reference)
  4. surround (ring 100-250 um, z > 3): polarity (colour), strength relative to the centre (intensity = area-weighted
     ring / centre, 0 -> 1; full colour = as strong as the centre or stronger); white = no surround. If the ring has both signs, the stronger one is shown.
Rows sorted by csteps class, then STA, then surround (opposite / same / none), then surround strength.
  python fig_cell_heatmap.py              all 15 recordings (surround sample, as in the flow figures)
  python fig_cell_heatmap.py 03_12_2026   one recording
"""
import json
import sqlite3
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from fig_flow_summary import OUT, load
from sta_on_off_by_region import DB, EXTRA

CW = plt.get_cmap("coolwarm")                     # Laura's colour scheme: ON = red end, OFF = blue end
ON, OFF, OO = np.array(CW(1.0)[:3]), np.array(CW(0.0)[:3]), np.array(to_rgb("#8c8c8c"))
WHITE = np.ones(3)


def shade(col, f):
    """coolwarm shade: f = 0 -> the pale middle of coolwarm, 1 -> the full ON (red) or OFF (blue) end."""
    f = float(np.clip(f, 0, 1))
    return np.array(CW(0.5 + 0.5 * f)[:3]) if col is ON or np.allclose(col, ON) else np.array(CW(0.5 - 0.5 * f)[:3])


def centre_strength(D):
    src = pd.read_sql("select recording, channel, provenance from rf_sources", sqlite3.connect(DB))
    P = {r.recording: (json.loads(r.provenance)["file"]["path"], r.channel) for _, r in src.iterrows()}
    for rec, _, p, ch in EXTRA:
        P[rec] = (p, ch)
    out = {}
    for rec, g in D.groupby("recording"):
        p, ch = P[rec]
        d = xr.open_dataset(p)
        ch = ch if ch is not None else d.channel.values[0]
        t = d.time_max.values.astype(float)
        w, base = (t >= -300) & (t <= -30), t <= -500
        for c in g.cell:
            s_ = d.sta_single_pixel.sel(cell_index=int(c), channel=ch).values
            v = s_[w] - np.nanmean(s_[base])
            out[(rec, c)] = np.nanmax(np.abs(v)) / (np.nanstd(s_[base]) + 1e-12)
    return out


def main():
    rec = sys.argv[1] if len(sys.argv) > 1 else None
    D, recs = load(rec)
    X = D[D.type.isin(["ON", "ON-OFF", "OFF"]) & D.sta.isin(["ON", "OFF"]) & D.ring_cat.notna()].copy()
    cz = centre_strength(X)
    X["cz"] = [cz[(r, c)] for r, c in zip(X.recording, X.cell)]
    opp_pol = {"ON": "OFF", "OFF": "ON"}
    # surround shown: opposite if only opposite (or both and opposite stronger), same if only same (or both, same stronger)
    show_opp = (X.ring_cat == "opposite") | ((X.ring_cat == "both") & (X.aw >= X.same_aw))
    show_same = (X.ring_cat == "same") | ((X.ring_cat == "both") & (X.aw < X.same_aw))
    X["surr_pol"] = np.select([show_opp, show_same], [X.sta.map(opp_pol), X.sta], "none")
    X["surr_str"] = np.select([show_opp, show_same], [X.aw, X.same_aw], 0.0)
    X["surr_rank"] = np.select([show_opp, show_same], [0, 1], 2)
    X["t_rank"] = X.type.map({"ON-OFF": 0, "OFF": 1, "ON": 2})
    X["s_rank"] = X.sta.map({"OFF": 0, "ON": 1})          # OFF STA first within each csteps class (Laura)
    X["opp_str"] = np.where(X.ring_cat.isin(["opposite", "both"]), X.aw, np.nan)
    X["same_str"] = np.where(X.ring_cat.isin(["same", "both"]), X.same_aw, np.nan)
    X = X.sort_values(["t_rank", "s_rank", "opp_str"], ascending=[True, True, False],
                      na_position="last").reset_index(drop=True)
    # predicted step response from the centre / opposite-surround balance (opposite component of the ring, if significant):
    # ratio > 2 -> the surround's polarity; 0.5-2 -> ON-OFF (balanced); < 0.5 or no opposite surround -> the centre's
    has_opp = X.ring_cat.isin(["opposite", "both"])
    ratio = np.where(has_opp, X.aw, 0.0)
    X["pred"] = np.select([ratio > 2, ratio >= 0.5], [X.sta.map(opp_pol), "ON-OFF"], X.sta)
    n = len(X)
    img = np.ones((n, 4, 3))
    for i, r in X.iterrows():
        img[i, 0] = {"ON": ON, "OFF": OFF, "ON-OFF": OO}[r.type]
        img[i, 1] = ON if r.sta == "ON" else OFF
        img[i, 2] = ON if r.sta == "ON" else OFF                       # centre = reference (full colour)
        lvl = lambda v: 0.12 + 0.88 * (np.log(np.clip(v, 0.25, 4)) - np.log(0.25)) / (np.log(4) - np.log(0.25))
        cpol = ON if r.sta == "ON" else OFF
        opol = OFF if r.sta == "ON" else ON
        if np.isfinite(r.opp_str):
            img[i, 3] = shade(opol, lvl(r.opp_str))
    h = max(6, n * 0.055)
    fig = plt.figure(figsize=(10, h + 3.2))
    ax = fig.add_axes([0.3, 1.0 / (h + 3.2), 0.4, h / (h + 3.2)])
    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(4), ["csteps\nresponse", "white\nSTA", "centre", "surround\n(opposite\nsign)"], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks([])
    for x in (0.5, 1.5, 2.5):
        ax.axvline(x, color="white", lw=2)
    # group separators and labels
    grp = X.groupby(["t_rank", "s_rank"]).size().cumsum()
    start = 0
    for (tr, sr), end in grp.items():
        ax.axhline(end - 0.5, color="black", lw=1.2)
        sub = X.iloc[start:end]
        lab = {0: "ON-OFF", 1: "OFF only", 2: "ON only"}[tr]
        n_sur = (sub.surr_pol != "none").sum()
        n_opp = (sub.surr_pol == sub.sta.map(opp_pol)).sum()
        n_strong = ((sub.surr_pol == sub.sta.map(opp_pol)) & (sub.surr_str > 1)).sum()
        fig.text(0.31, 1 - (1 - (1.0 / (h + 2.2))) * 0 - 0, "", fontsize=1)
        ytxt = (start + end) / 2 - 0.5
        ax.text(-0.6, ytxt, f"{lab}, {'OFF' if sr == 0 else 'ON'} STA (n = {end - start})", ha="right", va="center",
                fontsize=8.5, fontweight="bold")
        pass
        start = end
    leg = [Patch(color=ON, label="ON"), Patch(color=OFF, label="OFF"), Patch(color=OO, label="ON-OFF (csteps)"),
           Patch(facecolor="white", edgecolor="#999999", label="no surround"),
           Patch(color=shade(OFF, 0.2), label="surround <= 0.25 x centre"),
           Patch(color=shade(OFF, 0.56), label="surround = centre"),
           Patch(color=OFF, label="surround >= 4 x centre")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.05, 1.0 / (h + 3.2) - 0.005), ncol=2, frameon=False,
               fontsize=8.5)
    title = rec.replace("_", "/") if rec else f"All {len(recs)} recordings"
    agree = 100 * (X.pred == X.type).mean()
    fig.suptitle(f"{title}: one row per cell (n = {n}{'' if rec else ', surround-measured sample'})\n"
                 "centre = full colour (reference); surround = opposite-sign ring (100-250 um), shade = area-weighted ring / centre,\n"
                 "log scale (0.25x pale, 1x mid, 4x full; white = no opposite-sign surround)",
                 x=0.02, ha="left", fontsize=11)
    name = f"cell_heatmap_{rec}" if rec else "cell_heatmap_all_recordings"
    fig.savefig(OUT / f"{name}.png", dpi=110, bbox_inches="tight", pad_inches=0.3)
    print("saved", name, n)


if __name__ == "__main__":
    main()
