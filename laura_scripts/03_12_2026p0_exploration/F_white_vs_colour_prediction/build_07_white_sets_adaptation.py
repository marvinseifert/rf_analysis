"""
Test 1 (8 Dec 2026): does the white STA change over the white noise (sets A 20-40, B 49-69, C 72-92 min)?
Light adaptation would make the kernel faster (peak closer to the spike), more biphasic and smaller per spike.

Cells: white QI > 10 (pooled A+B+C). Location: the RF centre used in build_06 (scf_pred.pkl, white rows).
Per set: kernel bins -400..+50 ms, 16x16-pixel blocks (32 um), sta = kernel / n_spikes - 0.5 (n from bins 0-9, as
build_05), summed within 64 um of the centre -> centre time course. Noise = SD of the same sum at 40 far spots.

Measures per cell x set (main lobe = largest |value| in -300..-50 ms; sub-bin times by parabolic interpolation):
  peak_ms     time of the main lobe
  half_ms     time when the main lobe has fallen back to half, on the spike side (later edge)
  rebound     largest opposite-sign value between the main lobe and +0 ms, / |main lobe|  (biphasic index)
  amp         main lobe value (fraction bright - 0.5, summed over the disk), snr = |amp| / noise SD
  n_spikes
Output: CACHE/white_sets.pkl (+ per-cell parts in CACHE/white_sets/, re-run until it says saved: 8-min chunks)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from build_05_kernel_stack import reduced
from build_06_scf_prediction import LAGS, WIN, disk, far_spots
from config import CACHE

SETS = {"A": ("A_32px_15Hz_20mins_shuffle_x4_idx_4", 29.7), "B": ("B_32px_15Hz_20mins_shuffle_x4_idx_5", 58.9),
        "C": ("C_32px_15Hz_20mins_shuffle_x4_idx_6", 81.7)}   # folder, mid time (min)
R_UM = 64
MAX_S = 480


def parabolic(y, i):
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        return i + (0.5 * (a - c) / den if den != 0 else 0.0)
    return float(i)


def measures(tc):
    i = np.flatnonzero(WIN)[np.argmax(np.abs(tc[WIN]))]
    amp = tc[i]
    sgn = np.sign(amp)
    peak = LAGS[0] + 10 * parabolic(sgn * tc, i)
    after = sgn * tc[i:]
    k = np.flatnonzero(after < 0.5 * abs(amp))
    if len(k):
        j = k[0]                                   # first bin below half, linear interpolation
        frac = (after[j - 1] - 0.5 * abs(amp)) / (after[j - 1] - after[j])
        half = LAGS[i + j - 1] + 10 * frac
    else:
        half = np.nan
    stop = np.searchsorted(LAGS, 0, side="right")
    reb = max(0.0, -(sgn * tc[i:stop]).min()) / abs(amp) if stop > i else np.nan
    return amp, peak, half, reb


def main():
    pred = pd.read_pickle(CACHE / "scf_pred.pkl")
    loc = pred[(pred.channel == "white") & (pred.scale == "centre") & (pred.qi > 10)].set_index("cell")[["y", "x"]]
    part = CACHE / "white_sets"
    part.mkdir(exist_ok=True)
    t0 = time.time()
    for c, (y, x) in loc.iterrows():
        f_out = part / f"cell_{c}.pkl"
        if f_out.exists():
            continue
        if time.time() - t0 > MAX_S:
            print("time limit, re-run to continue", flush=True)
            return
        rows = []
        for s, (folder, tmid) in SETS.items():
            a, n = reduced(folder, c)
            if a is None:
                continue
            H, W = a.shape[1:]
            m = disk(H, W, y, x, R_UM)
            tc = a[:, m].sum(1)
            null = np.array([a[:, disk(H, W, p, q, R_UM)].sum(1) for p, q in far_spots(H, W, y, x, R_UM)])
            amp, peak, half, reb = measures(tc)
            rows.append(dict(cell=c, set=s, t_min=tmid, n_spikes=n, amp=amp, snr=abs(amp) / null.std(),
                             peak_ms=peak, half_ms=half, rebound=reb, tc=tc.astype(np.float32)))
        pd.DataFrame(rows).to_pickle(f_out)
        print(c, [(r["set"], round(r["peak_ms"]), round(r["snr"], 1)) for r in rows], flush=True)
    out = pd.concat([pd.read_pickle(part / f"cell_{c}.pkl") for c in loc.index], ignore_index=True)
    out.to_pickle(CACHE / "white_sets.pkl")
    print("saved", CACHE / "white_sets.pkl", len(out))


if __name__ == "__main__":
    main()
