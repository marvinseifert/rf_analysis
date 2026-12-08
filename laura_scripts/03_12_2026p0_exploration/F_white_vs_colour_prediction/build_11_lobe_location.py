"""
Where does each channel's ON and OFF input sit? (8 Dec 2026, Laura: repeat the UV/red location analysis for every channel and
both signs.) Generalises build_10.

Reference point: the RF centre from the white noise (the location in scf_pred.pkl: white RF centre when white QI > 10, else
the best colour channel) - independent of the colour being measured.
Cells: a lobe of that sign at that channel (pooled STA summed within 64 um (centre) or 256 um (wide), |z| > 3 with that sign;
scf_pred.pkl). From kernel_stack.npz (32 um blocks, 3-block smoothing): the channel's map at the lag of its strongest lobe of
that sign within 256 um of the reference; blob = values of that sign beyond 50% of the extreme.
  dist_um, dx_um, dy_um   blob centre of mass relative to the reference (kernel frame, +y down)
  density_ratio           mean signal per block inside 64 um / in the ring 64-256 um (> 1 = concentrated on the centre)
  quadrant_share          largest share of the ring signal in any 90-degree sector (0.25 = even ring)
  lag                     peak time (ms before the spike)
Output: CACHE/lobe_location.pkl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from config import CACHE

LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -50)
CHANNELS = ["610", "500", "420", "365", "white"]


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    cells = list(ks["cells"]); leds = [str(l) for l in ks["leds"]]
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    ref = p[p.scale == "centre"].groupby("cell")[["y", "x"]].first()
    rows = []
    for ch in CHANNELS:
        z = p[p.channel == ch].pivot(index="cell", columns="scale", values="lobe_z")
        q = p[(p.channel == ch) & (p.scale == "centre")].set_index("cell").qi
        for sign, sname in ((1, "ON"), (-1, "OFF")):
            for c in [c for c in z.index if sign * z.loc[c, "centre"] > 3 or sign * z.loc[c, "wide"] > 3]:
                S = ks["sta"][cells.index(c)][leds.index(ch)]
                if not np.isfinite(S).all():
                    continue
                y0, x0 = int(ref.loc[c, "y"]), int(ref.loc[c, "x"])
                sm = sign * uniform_filter(S, size=(1, 3, 3))
                H, W = sm.shape[1:]
                yy, xx = np.mgrid[:H, :W]
                r = np.hypot(yy - y0, xx - x0) * 32
                ang = np.arctan2(yy - y0, xx - x0)
                ext = np.array([sm[t][r <= 256].max() for t in range(len(LAGS))])
                ti = np.flatnonzero(WIN)[np.argmax(ext[WIN])]
                v = np.clip(sm[ti], 0, None) * (r <= 256)
                if v.max() <= 0:
                    continue
                w = (v > 0.5 * v.max()) * v
                cy, cx = (yy * w).sum() / w.sum(), (xx * w).sum() / w.sum()
                ring = (r > 64) & (r <= 256)
                vr = v * ring
                shares = [vr[((ang - a0) % (2 * np.pi)) < np.pi / 2].sum() / (vr.sum() + 1e-12)
                          for a0 in np.linspace(-np.pi, np.pi, 36, endpoint=False)]
                rows.append(dict(channel=ch, sign=sname, cell=c, qi=q.get(c, np.nan), z_centre=z.loc[c, "centre"],
                                 z_wide=z.loc[c, "wide"], lag=LAGS[ti], dist_um=np.hypot(cy - y0, cx - x0) * 32,
                                 dx_um=(cx - x0) * 32, dy_um=(cy - y0) * 32, y0=y0, x0=x0,
                                 density_ratio=v[r <= 64].mean() / (v[ring].mean() + 1e-12), quadrant_share=max(shares)))
    d = pd.DataFrame(rows)
    d.to_pickle(CACHE / "lobe_location.pkl")
    print(d.groupby(["channel", "sign"]).agg(n=("cell", "size"), dist=("dist_um", "median"),
                                             central=("dist_um", lambda v: int((v <= 64).sum())),
                                             density=("density_ratio", "median"), quadrant=("quadrant_share", "median"),
                                             lag=("lag", "median")).round(2).to_string())


if __name__ == "__main__":
    main()
