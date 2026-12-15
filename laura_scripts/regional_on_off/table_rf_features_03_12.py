"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): table of RF peak time, peak location and size, per polarity, for white and
each colour, across cells.

Per RF (ring cache of fig_ring_structure_03_12.py: 16 um blocks, z units, centred on the white pipeline centre;
RF = pipeline QI > 10; cells with > 5 % of the 240 um disk off the stimulus left out). Each block's mean over lags
+10..+190 ms is subtracted first (post-spike baseline; removes the non-causal STA offset, see far_rings_03_12.py).
For each polarity (OFF = negative, ON = positive), searched over 0-480 um and -400..-10 ms:
  peak time      = lag of the strongest value of the 16 um ring averages
  significant    = that value > 4 x the SD of the same ring at -800..-530 ms
  peak location  = distance from the white RF centre of the strongest block in the map at the peak time (+-10 ms),
                   within 320 um (2D, so off-centre patches count)
  size           = half-peak radius of the polarity's radial profile (largest value per ring over time), interpolated
                   outwards from the peak ring
ON lobes are also split into 'before the OFF' (peak time earlier than the OFF peak) and 'after the OFF'.
Output: Box .../colour_vs_white_03_12/rf_feature_table_03_12.csv (per RF), rf_feature_table_03_12_summary.csv
(median [IQR] (10-90 %)) and rf_feature_table_03_12.png (the summary as a figure, median [IQR]; rows 'ON (all)' left out).
Usage: python table_rf_features_03_12.py [--figure-only]   (figure-only redraws the PNG from the summary CSV)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402

OUT = F.OUT.parent
L = F.LAGS
POST = (L >= 10) & (L <= 190)
EARLY = L <= -530
WIN = (L >= -400) & (L <= -10)
EDGES = np.arange(0, 481, 16)
RC = (EDGES[:-1] + EDGES[1:]) / 2


def r_half(p, i0):
    m = p[i0]
    for j in range(i0, len(p) - 1):
        if p[j + 1] < 0.5 * m:
            return RC[j] + (RC[j + 1] - RC[j]) * (p[j] - 0.5 * m) / (p[j] - p[j + 1])
    return np.nan


def measure(z, rr):
    z = z - np.nanmean(z[POST], axis=0, keepdims=True)
    rings = F.ring_courses(z, rr, list(zip(EDGES[:-1], EDGES[1:])))
    sd = np.nanstd(rings[:, EARLY], axis=1)
    out = {}
    w = np.flatnonzero(WIN)
    for pol, s in (("OFF", -1), ("ON", 1)):
        sub = s * rings[:, w]
        i_r, i_t = np.unravel_index(np.nanargmax(sub), sub.shape)
        k = w[i_t]
        val = sub[i_r, i_t]
        prof = np.nanmax(sub, axis=1)
        m = s * np.nanmean(z[max(k - 1, 0):k + 2], axis=0)
        m[rr > 320] = np.nan
        j = np.unravel_index(np.nanargmax(m), m.shape)
        out[pol] = dict(sig=bool(val > 4 * sd[i_r]), t=L[k], loc=float(rr[j]), r50=r_half(prof, int(np.nanargmax(prof))),
                        amp=val)
    return out


def q(v, fmt="{:.0f}"):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "-"
    a = np.percentile(v, [10, 25, 50, 75, 90])
    return f"{fmt.format(a[2])} [{fmt.format(a[1])} to {fmt.format(a[3])}] ({fmt.format(a[0])} to {fmt.format(a[4])})"


def figure(T):
    """Summary table as a PNG: median [IQR] per channel x polarity."""
    T = T[T.polarity != "ON (all)"].copy()
    short = lambda v: v.split(" (")[0] if isinstance(v, str) and v != "-" else v  # noqa: E731
    cols = ["peak time (ms before spike)", "peak distance from white centre (um)", "half-peak radius (um)",
            "strength (x strongest lobe)"]
    head = ["Channel", "Polarity", "RFs", "Peak time\n(ms rel. spike)", "Peak distance from\nwhite centre (um)",
            "Half-peak\nradius (um)", "Strength\n(x strongest lobe)"]
    cell_text, row_cols = [], []
    chan_col = {"white": "black", "610 red": "#d62728", "500 green": "#2ca02c", "420 blue": "#1f3fbf",
                "365 UV": "#9b30c8"}
    prev = None
    for _, r in T.iterrows():
        cell_text.append([r.channel if r.channel != prev else "", r.polarity, r.RFs] + [short(r[c]) for c in cols])
        row_cols.append(chan_col[r.channel])
        prev = r.channel
    fig, ax = plt.subplots(figsize=(15, 0.3 * len(cell_text) + 0.9))
    ax.axis("off")
    tb = ax.table(cellText=cell_text, colLabels=head, loc="upper center", cellLoc="center",
                  colWidths=[0.09, 0.11, 0.07, 0.17, 0.19, 0.15, 0.15])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.5)
    tb.scale(1, 1.55)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor("0.85")
        if i == 0:
            c.set_text_props(weight="bold")
            c.set_facecolor("0.93")
            c.set_height(c.get_height() * 1.5)
            continue
        if j == 0:
            c.set_text_props(color=row_cols[i - 1], weight="bold")
        pol = cell_text[i - 1][1]
        c.set_facecolor("#eaf1fb" if pol == "OFF" else "#fbeeee")
    ax.set_title("03/12/2026: RF peak time, location and size per polarity, white and each colour "
                 "(median [interquartile range] across RFs)", fontsize=12.5, loc="left", pad=12)
    ax.text(0.0, -0.09, "RFs with pipeline QI > 10 fully inside the stimulus; a lobe counts if > 4 SD. Peak time = strongest "
             "value of the 16 um ring averages (-400..-10 ms); 'ON before / after OFF' relative to the same channel's OFF "
             "peak; one ON peak per RF (the strongest).\nPeak distance from the 2D map at that time (within 320 um). "
             "Half-peak radius of the ring profile. Strength relative to the RF's strongest lobe. Post-spike baseline "
             "subtracted. White noise 20-90 min, colour noise 133-230 min (colours peak ~40-60 ms later than white).",
             fontsize=8.5, va="top", transform=ax.transAxes)
    fig.savefig(OUT / "rf_feature_table_03_12.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / "rf_feature_table_03_12.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure-only", action="store_true")
    if ap.parse_args().figure_only:
        figure(pd.read_csv(OUT / "rf_feature_table_03_12_summary.csv"))
        return
    st = np.load(F.CACHE_FILE)
    cells = F.cell_table(F.sources())
    rr = F.radius_map()
    rows = []
    for c, info in cells.items():
        for ch in F.CH:
            key = f"{c}_{ch}"
            if key not in st.files or not info["qi"][ch] > F.QI_MIN:
                continue
            z = st[key]
            if np.isnan(z[50][rr < 240]).mean() > 0.05:
                continue
            o = measure(z, rr)
            centre = "OFF" if o["OFF"]["amp"] >= o["ON"]["amp"] else "ON"
            for pol in ("OFF", "ON"):
                d = o[pol]
                rows.append(dict(cell=c, ch=ch, qi=info["qi"][ch], centre=centre, polarity=pol, sig=d["sig"],
                                 peak_t_ms=d["t"], peak_loc_um=d["loc"], half_peak_radius_um=d["r50"],
                                 rel_amp=d["amp"] / max(o["OFF"]["amp"], o["ON"]["amp"]),
                                 on_order=("before OFF" if d["t"] < o["OFF"]["t"] else "after OFF") if pol == "ON"
                                 else ""))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "rf_feature_table_03_12.csv", index=False)
    S = D[D.sig]
    summ = []
    for ch in F.CH:
        n_rf = D[D.ch == ch].cell.nunique()
        groups = [("OFF", S[(S.ch == ch) & (S.polarity == "OFF")]),
                  ("ON (all)", S[(S.ch == ch) & (S.polarity == "ON")]),
                  ("ON before OFF", S[(S.ch == ch) & (S.polarity == "ON") & (S.on_order == "before OFF")]),
                  ("ON after OFF", S[(S.ch == ch) & (S.polarity == "ON") & (S.on_order == "after OFF")])]
        for lab, x in groups:
            summ.append({"channel": F.LAB[ch], "polarity": lab, "RFs": f"{len(x)} / {n_rf}",
                         "peak time (ms before spike)": q(x.peak_t_ms),
                         "peak distance from white centre (um)": q(x.peak_loc_um),
                         "half-peak radius (um)": q(x.half_peak_radius_um),
                         "strength (x strongest lobe)": q(x.rel_amp, "{:.2f}")})
    T = pd.DataFrame(summ)
    T.to_csv(OUT / "rf_feature_table_03_12_summary.csv", index=False)
    print(T.to_markdown(index=False))
    figure(T)


if __name__ == "__main__":
    main()
