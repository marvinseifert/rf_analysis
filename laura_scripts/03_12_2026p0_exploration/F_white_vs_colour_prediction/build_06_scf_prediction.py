"""
Tasks 4+5 (8 Dec 2026): do the white STA or the colour STAs predict the scf responses (sign per LED, spectral tuning)?
Is the white STA the sum of the colour STAs, dominated by an OFF 500 nm centre?

Input: CACHE/kernel_stack.npz (build_05; white 32px 20-90 min, colour 610/500/420/365 sets A-D 133-230 min,
       32 um blocks, lags -400..+50 ms, sta = fraction of bright frames - 0.5) and CACHE/fff_features.pkl (build_01).

Location: one point per cell = the white RF centre (white QI > 10), else the centre of the colour channel with the
highest QI (largest |STA| over lags -300..-50 ms after 1-block smoothing). Every channel is read at that point.

Linear full-field prediction per channel and scale: STA summed in a disk around the location
    centre  r <= 64 um  (the RF centre)
    wide    r <= 256 um (centre + surround)
-> time course, z against the same sums at 40 random far spots (> 2 x radius away, disk inside the grid).
Predicted sign/size = the lobe with the largest |z| in -300..-50 ms (z > 0 = brighter before spikes = ON).

Outputs in CACHE:
  scf_pred.pkl   one row per cell x channel x scale: lobe_z, lobe_lag, lobe_amp, tc (time course, z)
  scf_obs.pkl    one row per cell x block x LED: on/off (Hz, mean of 5 repeats), net = on - off, net_z (t over repeats)
  sum_check.pkl  per cell: white vs sum of the 4 colour STAs (centre time course r, peak-lag map r, signs, LED shares)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from config import CACHE, SCF

BLOCK_UM = 32
T0 = -400                                    # lag of stack bin 0 (10 ms bins)
LAGS = T0 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -50)
SCALES = {"centre": 64, "wide": 256}
LED4 = ["610", "500", "420", "365"]
rng = np.random.default_rng(0)


def disk(H, W, y, x, r_um):
    yy, xx = np.ogrid[:H, :W]
    return np.hypot(yy - y, xx - x) * BLOCK_UM <= r_um


def far_spots(H, W, y, x, r_um, n=40):
    rb = int(np.ceil(r_um / BLOCK_UM))
    out = []
    for _ in range(5000):
        a, b = rng.integers(rb, H - rb), rng.integers(rb, W - rb)
        if np.hypot(a - y, b - x) * BLOCK_UM > 2 * r_um:
            out.append((a, b))
        if len(out) == n:
            break
    return out


def lobe(tc_z, tc_raw):
    i = np.flatnonzero(WIN)[np.argmax(np.abs(tc_z[WIN]))]
    return tc_z[i], LAGS[i], tc_raw[i]


def location(sta, qi):
    """(y, x) block of the strongest |STA| in the reference channel (white if QI > 10, else best colour)."""
    j = 0 if qi[0] > 10 else 1 + int(np.nanargmax(qi[1:]))
    k = sta[j][WIN]
    if not np.isfinite(k).all():
        j = 1 + int(np.nanargmax(np.where(np.isfinite(sta[1:, 0, 0, 0]), qi[1:], -1)))
        k = sta[j][WIN]
    a = np.abs(uniform_filter(k, size=(1, 3, 3)))
    _, y, x = np.unravel_index(np.argmax(a), a.shape)
    return int(y), int(x), j


def main():
    d = np.load(CACHE / "kernel_stack.npz")
    cells, leds, S, Q = d["cells"], [str(l) for l in d["leds"]], d["sta"], d["qi"]
    _, C, T, H, W = S.shape

    pred, sums = [], []
    for i, c in enumerate(cells):
        y, x, jref = location(S[i], np.nan_to_num(Q[i], nan=0))
        for scale, r in SCALES.items():
            m = disk(H, W, y, x, r)
            spots = far_spots(H, W, y, x, r)
            for j, led in enumerate(leds):
                if not np.isfinite(S[i, j, 0, 0, 0]):
                    continue
                tc = S[i, j][:, m].sum(1)
                null = np.array([S[i, j][:, disk(H, W, a, b, r)].sum(1) for a, b in spots])
                z = tc / null.std()
                lz, lt, la = lobe(z, tc)
                pred.append(dict(cell=c, channel=led, scale=scale, qi=Q[i, j], y=y, x=x, ref=leds[jref],
                                 lobe_z=lz, lobe_lag=lt, lobe_amp=la, null_sd=null.std(), tc=z.astype(np.float32)))
        # white vs sum of colours (only where white and all 4 LEDs exist)
        if np.isfinite(S[i, :, 0, 0, 0]).all():
            m = disk(H, W, y, x, SCALES["centre"])
            tcs = {led: S[i, j][:, m].mean(1) for j, led in enumerate(leds)}
            ssum = sum(tcs[l] for l in LED4)
            iw = np.flatnonzero(WIN)[np.argmax(np.abs(tcs["white"][WIN]))]
            isum = np.flatnonzero(WIN)[np.argmax(np.abs(ssum[WIN]))]
            mw, msum = S[i, 0, iw], sum(S[i, j, isum] for j in range(1, 5))
            win = disk(H, W, y, x, 400)
            sums.append(dict(cell=c, white_q=Q[i, 0], tc_r=np.corrcoef(tcs["white"][WIN], ssum[WIN])[0, 1],
                             map_r=np.corrcoef(mw[win], msum[win])[0, 1],
                             white_peak=tcs["white"][iw], white_lag=LAGS[iw], sum_peak=ssum[isum], sum_lag=LAGS[isum],
                             **{f"c{l}": tcs[l][isum] for l in LED4},
                             tc_white=tcs["white"], tc_sum=ssum))
        print(i, c, flush=True)
    pd.DataFrame(pred).to_pickle(CACHE / "scf_pred.pkl")
    pd.DataFrame(sums).to_pickle(CACHE / "sum_check.pkl")

    f = pd.read_pickle(CACHE / "fff_features.pkl")
    f = f[(f.fam == "scf") & f.cell.isin(cells)]
    rows = []
    for (c, b, s), g in f.groupby(["cell", "block", "stim"]):
        for l in ["660", "610", "560", "535", "500", "460", "420", "365"]:
            net = g[f"on_{l}"] - g[f"off_{l}"]
            se = net.std(ddof=1) / np.sqrt(len(net))
            rows.append(dict(cell=c, block=b, stim=s, led=l, on=g[f"on_{l}"].mean(), off=g[f"off_{l}"].mean(),
                             on_z=g[f"on_{l}"].mean() / (g[f"on_{l}"].std(ddof=1) / np.sqrt(len(g)) + 1e-9),
                             off_z=g[f"off_{l}"].mean() / (g[f"off_{l}"].std(ddof=1) / np.sqrt(len(g)) + 1e-9),
                             net=net.mean(), net_z=net.mean() / (se + 1e-9), n_rep=len(net)))
    pd.DataFrame(rows).to_pickle(CACHE / "scf_obs.pkl")
    print("saved scf_pred, sum_check, scf_obs; scf stims", SCF)


if __name__ == "__main__":
    main()
