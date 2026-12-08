"""
Where do the UV (365) and red (610) ON inputs sit relative to the 500 nm OFF centre? (8 Dec 2026, Laura: "is UV normally a
surround?")
Cells with an ON lobe at that LED (pooled STA, centre 64 um or wide 256 um sum, z > 3; scf_pred.pkl). From kernel_stack.npz
(32 um blocks, 3-block smoothing): 500 nm OFF centre = strongest OFF (-300..-50 ms); the LED's map at the lag of its strongest
ON within 256 um of that centre; ON blob = positive values > 50% of the maximum within 256 um.
  dist_um         distance of the ON blob's centre of mass from the 500 nm OFF centre
  density_ratio   mean ON per block inside 64 um / in the ring 64-256 um (> 1 = concentrated on the centre)
  quadrant_share  largest share of the ring's ON signal in any 90-degree sector (0.25 = an even ring = a true surround)
  on_lag, off500_lag   peak times (ms before the spike)
  dx_um, dy_um    ON blob position relative to the OFF centre (kernel frame, +y down); y5, x5 = OFF centre block
Output: CACHE/uv_red_on_location.pkl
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


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    cells = list(ks["cells"]); leds = [str(l) for l in ks["leds"]]
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    rows = []
    for led in ["365", "610"]:
        z = p[p.channel == led].pivot(index="cell", columns="scale", values="lobe_z")
        q = p[(p.channel == led) & (p.scale == "centre")].set_index("cell").qi
        for c in [c for c in z.index if z.loc[c, "centre"] > 3 or z.loc[c, "wide"] > 3]:
            S = ks["sta"][cells.index(c)]
            if not np.isfinite(S[leds.index("500")]).all():
                continue
            a = uniform_filter(S[leds.index("500")][WIN], size=(1, 3, 3))
            t5, y5, x5 = np.unravel_index(np.argmin(a), a.shape)
            sm = uniform_filter(S[leds.index(led)], size=(1, 3, 3))
            H, W = sm.shape[1:]
            yy, xx = np.mgrid[:H, :W]
            r = np.hypot(yy - y5, xx - x5) * 32
            ang = np.arctan2(yy - y5, xx - x5)
            on_t = np.array([sm[t][r <= 256].max() for t in range(len(LAGS))])
            ti = np.flatnonzero(WIN)[np.argmax(on_t[WIN])]
            pos = np.clip(sm[ti], 0, None) * (r <= 256)
            blob = pos > 0.5 * pos.max()
            w = blob * pos
            cy, cx = (yy * w).sum() / w.sum(), (xx * w).sum() / w.sum()
            ring = (r > 64) & (r <= 256)
            pr = pos * ring
            shares = [pr[((ang - a0) % (2 * np.pi)) < np.pi / 2].sum() / (pr.sum() + 1e-12)
                      for a0 in np.linspace(-np.pi, np.pi, 36, endpoint=False)]
            rows.append(dict(led=led, cell=c, qi=q.get(c, np.nan), z_centre=z.loc[c, "centre"], z_wide=z.loc[c, "wide"],
                             on_lag=LAGS[ti], off500_lag=LAGS[WIN][t5], dist_um=np.hypot(cy - y5, cx - x5) * 32,
                             dx_um=(cx - x5) * 32, dy_um=(cy - y5) * 32, y5=y5, x5=x5,
                             density_ratio=pos[r <= 64].mean() / (pos[ring].mean() + 1e-12), quadrant_share=max(shares)))
    d = pd.DataFrame(rows)
    d.to_pickle(CACHE / "uv_red_on_location.pkl")
    for led, g in d.groupby("led"):
        print(led, len(g), "median dist", round(g.dist_um.median()), "um; within 64 um", int((g.dist_um <= 64).sum()),
              "; density centre/ring", round(g.density_ratio.median(), 2), "; quadrant share", round(g.quadrant_share.median(), 2))


if __name__ == "__main__":
    main()
