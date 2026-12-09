"""
03/12/2026 (9 Dec 2026, Laura): for every cell with a csteps class and a white RF, where and when does each colour (and
white) carry input of the OPPOSITE polarity to the white centre (white centres are all OFF here -> ON inputs), measured
relative to the white RF - regardless of whether that colour has its own centre.

Geometry: white RF position (scf_pred.pkl) and each cell's pipeline centre radius r_c (equal-area radius of
center_outline_um). Kernels: kernel_stack.npz (32 um blocks, lags -400..+50 ms, light 3x3-block smoothing).
Per cell x channel: the strongest opposite-polarity (ON) signal within r_c + 160 um of the white centre, over lags
-300..-30 ms -> its block position and lag. z = that value / SD of the same smoothed map at far positions (> 450 um,
same lags). Input present if z > 4.
  location: 'centre' if the blob (50%-of-max centre of mass) lies within r_c of the white centre, else 'surround'
  dist_um, lag_ms, dlag_ms = lag - white centre lag (negative = earlier than the white OFF centre)
Output: Box Figures/rf_analysis/regional_on_off/colour_on_inputs_03_12.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -30)
CH = ["white", "610", "500", "420", "365"]
ZT = 4


def main():
    R = pd.read_csv(OUT / "cells_03_12.csv")
    R = R[R.csteps.isin(["ON", "ON-OFF", "OFF"]) & R.white_sta.isin(["ON", "OFF"])]
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; cells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    rows = []
    for _, r in R.iterrows():
        c = int(r.cell)
        y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
        wsign = 1 if r.white_sta == "ON" else -1          # white centre polarity
        Kw = STK[cells.index(c)][leds.index("white")]
        Kw_c = uniform_filter(Kw, size=(1, 3, 3))[:, y0, x0]
        wlag = LAGS[WIN][np.argmax(wsign * Kw_c[WIN])]
        for ch in CH:
            K = STK[cells.index(c)][leds.index(ch)]
            if not np.isfinite(K).all():
                continue
            Ks = -wsign * uniform_filter(K, size=(1, 3, 3))        # > 0 = opposite polarity to the white centre
            H, W = Ks.shape[1:]
            yy, xx = np.mgrid[:H, :W]
            rr = np.hypot(yy - y0, xx - x0) * 32
            zone = rr <= r.r_centre + 160
            far = rr > 450
            sub = Ks[WIN][:, zone]
            t, k = np.unravel_index(np.argmax(sub), sub.shape)
            peak = sub[t, k]
            sd = Ks[WIN][:, far].std() + 1e-12
            m = np.where(zone, Ks[WIN][t], 0)
            w = np.clip(m - 0.5 * peak, 0, None)
            cy, cx = (yy * w).sum() / w.sum(), (xx * w).sum() / w.sum()
            dist = np.hypot(cy - y0, cx - x0) * 32
            rows.append(dict(cell=c, csteps=r.csteps, white_sta=r.white_sta, r_centre=r.r_centre, channel=ch,
                             z=peak / sd, present=bool(peak / sd > ZT), dist_um=dist,
                             location="centre" if dist <= r.r_centre else "surround", lag_ms=LAGS[WIN][t],
                             white_centre_lag_ms=wlag, dlag_ms=LAGS[WIN][t] - wlag))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "colour_on_inputs_03_12.csv", index=False)
    P = T[T.present]
    print("cells per csteps class:", R.csteps.value_counts().to_dict())
    print("\n% of cells with an opposite-polarity (ON) input, by channel and location:")
    tab = (P.groupby(["csteps", "channel", "location"]).cell.nunique().unstack(["channel", "location"]).fillna(0)
           .div(R.csteps.value_counts(), axis=0) * 100).round(0)
    print(tab.to_string())
    print("\nany ON input (any channel incl. white):", (P.groupby("csteps").cell.nunique() / R.csteps.value_counts() * 100).round(0).to_dict())
    print("any COLOUR ON input:", (P[P.channel != "white"].groupby("csteps").cell.nunique() / R.csteps.value_counts() * 100).round(0).to_dict())
    print("\ntiming of ON inputs vs the white OFF centre (median dlag ms; negative = earlier):")
    print(P.groupby(["channel", "location"]).dlag_ms.median().to_string())


if __name__ == "__main__":
    main()
