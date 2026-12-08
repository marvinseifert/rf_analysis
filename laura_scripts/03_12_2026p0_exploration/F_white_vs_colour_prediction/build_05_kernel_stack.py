"""
Shared, reduced STA kernels for tasks 4 and 5 (8 Dec 2026): white 32px A+B+C pooled (20-90 min) and the 4 colour LEDs
(610/500/420/365, sets A-D pooled, 133-230 min), loaded once from the NAS.

Per kernel: lags -400..+50 ms (bins 40..85, bin 80 = spike, 10 ms bins), block-averaged over 16x16 kernel pixels
(= 2x2 stimulus checks, 32 um at 2 um per pixel), normalised to a spike-triggered average of contrast:
    sta = kernel / n_spikes - 0.5        (binary stimulus, mean 0.5; n_spikes = 2 * mean of kernel bins 0-9)
so sta < 0 = darker before the spike (OFF). Same units for white and every LED.

Cells: white QI > 10 or any LED QI > 10. Run repeatedly until it says saved. Output: CACHE/kernel_stack.npz
    cells (N,), leds ['white','610','500','420','365'], sta (N, 5, 46, 50, 62) float32, n_spikes (N, 5), qi (N, 5)
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import xarray as xr

from config import CACHE, COLOUR_A, COLOUR_NC, ROOT, WHITE_32PX

BINS = slice(40, 86)
B = 16                                     # kernel pixels per block
LEDS = ["white", "610", "500", "420", "365"]
MAX_S = 480                                # stop starting new cells after 8 min (re-run to continue)
FOLDERS = [WHITE_32PX] + [COLOUR_A[l] for l in LEDS[1:]]


def reduced(folder, c):
    p = ROOT / folder / f"cell_{c}/kernel.npy"
    if not p.exists():
        return None, 0.0
    k = np.load(p, mmap_mode="r")
    n = 2 * float(np.asarray(k[0:10], dtype=np.float64).mean())
    a = np.asarray(k[BINS], dtype=np.float32)
    T, H, W = a.shape
    a = a[:, :H // B * B, :W // B * B].reshape(T, H // B, B, W // B, B).mean((2, 4))   # drops the last 8 px columns
    return (a / n - 0.5) if n > 0 else None, n


def main():
    qw = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc").quality.isel(channel=0).to_series()
    qc = xr.open_dataset(ROOT / COLOUR_NC).quality.to_pandas()
    qc.columns = [re.search(r"led_(\d+)", str(c)).group(1) for c in qc.columns]
    q = qc[LEDS[1:]].reindex(qc.index.union(qw.index))
    q.insert(0, "white", qw.reindex(q.index))
    cells = sorted(q.index[(q.fillna(0) > 10).any(axis=1)])
    print(len(cells), "cells", flush=True)

    # one file per cell in CACHE/kernel_stack/ (skipped if present) so the run can be split into foreground chunks
    part = CACHE / "kernel_stack"
    part.mkdir(exist_ok=True)
    t0 = time.time()
    for i, c in enumerate(cells):
        f_out = part / f"cell_{c}.npz"
        if f_out.exists():
            continue
        if time.time() - t0 > MAX_S:
            print("time limit, re-run to continue", flush=True)
            return
        sta = np.full((5, 46, 800 // B, 1000 // B), np.nan, np.float32)
        nsp = np.zeros(5)
        for j, f in enumerate(FOLDERS):
            a, nsp[j] = reduced(f, c)
            if a is not None:
                sta[j] = a
        np.savez(f_out, sta=sta, n_spikes=nsp)
        print(i, c, np.round(nsp).astype(int), flush=True)

    sta = np.full((len(cells), 5, 46, 800 // B, 1000 // B), np.nan, np.float32)
    nsp = np.zeros((len(cells), 5))
    for i, c in enumerate(cells):
        d = np.load(part / f"cell_{c}.npz")
        sta[i], nsp[i] = d["sta"], d["n_spikes"]
    np.savez(CACHE / "kernel_stack.npz", cells=np.array(cells), leds=np.array(LEDS), sta=sta, n_spikes=nsp,
             qi=q.loc[cells, LEDS].to_numpy(float))
    print("saved", CACHE / "kernel_stack.npz")


if __name__ == "__main__":
    main()
