"""
Centre / surround from the pipeline's covariance map (cm_most_important) for every cell with a white-noise RF
(QI > 10) in the 15 recordings (9 Dec 2026, Laura).

cm_most_important = spatial map of the main component of the STA (pixels with the centre's time course have one sign,
pixels with the inverted time course - an antagonistic surround - the other). The sign of the whole map is arbitrary, so the
centre is defined as the sign of the map's largest |value| (its polarity from the STA sign, sta_vs_csteps_cells.csv).
Per cell: noise = 1.4826 x MAD of the map's stored window; significant pixels = |value| > 3 x noise.
  centre_mass   = sum of |value| over significant pixels of the centre sign (area-integrated strength)
  surround_mass = same for the opposite sign
  cm_ratio      = surround_mass / centre_mass
  surround      = True if the significant opposite-sign area is at least half a check (so single noisy pixels do not count)
  centre_area_um2, surround_area_um2, surround_dist_um (mass-weighted distance of the surround from the centre peak)
Output: Box Figures/rf_analysis/regional_on_off/cm_surround.csv
"""
import json
import sqlite3

import numpy as np
import pandas as pd
import xarray as xr

from sta_on_off_by_region import DB, EXTRA, OUT


def main():
    src = pd.read_sql("select recording, channel, provenance from rf_sources", sqlite3.connect(DB))
    P = [(r.recording, json.loads(r.provenance)["file"]["path"], r.channel) for _, r in src.iterrows()]
    P += [(rec, p, ch) for rec, _, p, ch in EXTRA]
    sta = pd.read_csv(OUT / "sta_vs_csteps_cells.csv").set_index(["recording", "cell"]).sta
    rows = []
    for rec, p, ch in P:
        d = xr.open_dataset(p)
        ch = ch if ch is not None else d.channel.values[0]
        px = float(d.attrs.get("stimulus_pixel_size_um", 2.0))
        dy = abs(float(d.y.values[1] - d.y.values[0])); dx = abs(float(d.x.values[1] - d.x.values[0]))
        check_um = 60.0 if px == 5.0 else (24.0 if "12px" in str(ch) else 64.0)
        q = d.quality.sel(channel=ch).values
        for i in np.flatnonzero(q > 10):
            c = int(d.cell_index.values[i])
            m = d.cm_most_important.sel(channel=ch).isel(cell_index=i).values
            ok = np.isfinite(m)
            if ok.sum() < 50:
                continue
            v = m[ok]
            noise = 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-12
            iy, ix = np.unravel_index(np.nanargmax(np.abs(m)), m.shape)
            sgn = np.sign(m[iy, ix])
            sig = ok & (np.abs(np.nan_to_num(m)) > 3 * noise)
            cen = sig & (np.sign(np.nan_to_num(m)) == sgn)
            sur = sig & (np.sign(np.nan_to_num(m)) == -sgn)
            cm_c = np.abs(m[cen]).sum(); cm_s = np.abs(m[sur]).sum()
            yy, xx = np.nonzero(sur)
            dist = (np.sqrt(((yy - iy) * dy) ** 2 + ((xx - ix) * dx) ** 2) * np.abs(m[sur])).sum() / cm_s if cm_s > 0 else np.nan
            a_s = sur.sum() * dy * dx
            rows.append(dict(recording=rec, cell=c, sta=sta.get((rec, c), "none"), centre_mass=cm_c, surround_mass=cm_s,
                             cm_ratio=cm_s / cm_c if cm_c > 0 else np.nan, centre_area_um2=cen.sum() * dy * dx,
                             surround_area_um2=a_s, surround=bool(a_s >= 0.5 * check_um ** 2), surround_dist_um=dist))
        print(rec, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "cm_surround.csv", index=False)
    print("saved", len(R))


if __name__ == "__main__":
    main()
