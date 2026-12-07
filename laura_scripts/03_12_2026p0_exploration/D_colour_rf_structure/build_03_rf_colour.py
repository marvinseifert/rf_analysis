"""
RF polarity and colour structure from the STA kernels (32px white A+B+C pooled, 20-90 min; colour noise set A,
133-158 min, LEDs 610/500/420/365). Kernels = sum of the binary stimulus (1 = white) over each cell's spikes, so
"darker before the spike" = OFF.

NOTE (7 Dec 2026): colour noise sets C and D were still being processed; this uses set A only. Re-run once all
colour sets are pooled (change COLOUR_A in config.py to the pooled folders).

Outputs in CACHE:
  rf_white.pkl        per cell (white QI > 10): QI, sign of the strongest lobe at the RF centre pixel, time course
  rf_colour_sign.pkl  per cell x LED (colour QI > 10): sign, peak lag, QI
  uv_ring.pkl         cells with a 500 nm OFF RF: STA summed in a disk (< 60 um) at the 500 nm OFF centre and in a
                      ring (60-250 um) for white and each LED, as z against the same sums at 40 random far-away spots
                      of the same kernel (lags -250..-50 ms), plus each null spot's max over those lags
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter

from config import CACHE, COLOUR_A, ROOT, WHITE_32PX

W = np.arange(55, 76)                 # kernel bins 55..75 = -250..-50 ms (bin 80 = spike, 10 ms bins)
GOOD_PEAK = (55, 79)                  # a real RF peaks 250-10 ms before the spike


def load(folder, c):
    k = np.load(ROOT / folder / f"cell_{c}/kernel.npy").astype(np.float32)
    return k - k.mean(0, keepdims=True)


def peak_sign(kz):
    """Sign and bin of the strongest lobe at the pixel with the largest variance over time."""
    T = kz.shape[0]
    flat = kz.reshape(T, -1)
    tc = flat[:, np.argmax(flat.var(0))]
    i = int(np.argmax(np.abs(tc)))
    return ("ON" if tc[i] > 0 else "OFF"), i, tc / (np.abs(tc).max() + 1e-12)


def main():
    qw = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc").quality.isel(channel=0).to_series()
    qc = xr.open_dataset(ROOT / "noise_analysis_colour_setA_QI10/noise_data_v2.nc").quality.to_pandas()
    qc.columns = [str(c).split("_")[-1] for c in qc.columns]

    rows = []
    for c in qw.index[qw > 10]:
        s, i, tc = peak_sign(load(WHITE_32PX, c))
        rows.append(dict(cell=c, qi=qw[c], sign=s, peak_bin=i, tc=tc))
    pd.DataFrame(rows).set_index("cell").to_pickle(CACHE / "rf_white.pkl")
    print("white done", flush=True)

    rows = []
    for led, folder in COLOUR_A.items():
        for c in qc.index[qc[led] > 10]:
            s, i, _ = peak_sign(load(folder, c))
            rows.append(dict(cell=c, led=int(led), qi=qc.loc[c, led], sign=s, peak_bin=i, good=GOOD_PEAK[0] <= i <= GOOD_PEAK[1]))
    S = pd.DataFrame(rows)
    S.to_pickle(CACHE / "rf_colour_sign.pkl")
    print("colour signs done", flush=True)

    cells = sorted(S[(S.led == 500) & (S.sign == "OFF") & S.good].cell)
    yy, xx = np.ogrid[:800, :1000]
    rng = np.random.default_rng(0)
    rows = []
    for c in cells:
        k5 = load(COLOUR_A["500"], c)
        y, x = np.unravel_index(np.argmin(gaussian_filter(k5[60:75].min(0), 6)), k5.shape[1:])   # 500 nm OFF centre
        r = np.hypot(yy - y, xx - x)
        disk, ring = r < 30, (r >= 30) & (r < 125)                                                 # 2 um pixels
        far = [(a, b) for a, b in zip(rng.integers(125, 675, 4000), rng.integers(125, 875, 4000)) if np.hypot(a - y, b - x) > 400][:40]
        for led, folder in [("white", WHITE_32PX)] + list(COLOUR_A.items()):
            kz = (k5 if led == "500" else load(folder, c))[W[0]:W[-1] + 1]
            d = np.array([k[disk].sum() for k in kz])
            g = np.array([k[ring].sum() for k in kz])
            nd, ng = [], []
            for a, b in far:
                sub = kz[:, a - 125:a + 125, b - 125:b + 125]
                rr = np.hypot(yy[a - 125:a + 125] - a, xx[:, b - 125:b + 125] - b)
                nd.append(sub[:, rr < 30].sum(1))
                ng.append(sub[:, (rr >= 30) & (rr < 125)].sum(1))
            nd, ng = np.array(nd), np.array(ng)
            rows.append(dict(cell=c, led=led, y=y, x=x, dz=d / nd.std(), gz=g / ng.std(),
                             null_dmax=(nd / nd.std()).max(1), null_gmax=(ng / ng.std()).max(1)))
        print(c, flush=True)
    pd.DataFrame(rows).to_pickle(CACHE / "uv_ring.pkl")


if __name__ == "__main__":
    main()
