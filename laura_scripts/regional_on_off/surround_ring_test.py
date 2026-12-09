"""
Surround-ring test (9 Dec 2026, Laura's hypothesis): cells that are ON-only to full-field csteps but have an OFF white STA
should have an ON surround around their OFF centre (full-field steps drive the ON surround; the checkerboard mainly the
OFF centre). Compared with OFF-only and ON-OFF cells that also have OFF STAs.

Per cell (white-noise kernel of the clustering RF, kernel.npy, bins -250..0 ms): deviation map = kernel minus its spatial
mean at each lag, smoothed with a box of one check; RF centre = largest |deviation| (search window 300 um around the noise
RF position not needed: global peak within -250..-50 ms). Centre = disk <= 50 um; ring = 100-250 um.
  centre time course and ring time course (mean per pixel); ring_z = ring extreme (-250..-30 ms) / SD of the same-size
  ring mean at 6 far positions (> 400 um away); antagonism = ring value opposite in sign to the centre (> 0) / |centre|.
Groups (sta_vs_csteps_cells.csv, OFF white STA): ON-only csteps (all), OFF-only and ON-OFF (random 60 each, seed 0).
Resumable: per-cell results in /mnt/mea_nas/Laura/RGC_clustering/surround_ring_test/; stops after 8 min - re-run.
"""
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter

from sta_on_off_by_region import DB, EXTRA, OUT

CACHE = Path("/mnt/mea_nas/Laura/RGC_clustering/surround_ring_test_v2")   # v2 (9 Dec): + same-sign ring, ON-STA cells
LAGS = -800 + 10 * np.arange(100)
B0, B1 = np.searchsorted(LAGS, -250), np.searchsorted(LAGS, 0)
CHECK_UM = {5.0: 60.0}


def paths():
    src = pd.read_sql("select recording, channel, provenance from rf_sources", sqlite3.connect(DB))
    P = {r.recording: (json.loads(r.provenance)["file"]["path"], r.channel) for _, r in src.iterrows()}
    for rec, _, p, ch in EXTRA:
        P[rec] = (p, ch)
    return P


def one(kp, px_um, check_um):
    K = np.asarray(np.load(kp, mmap_mode="r")[B0:B1], np.float32)
    K -= K.mean((1, 2), keepdims=True)
    b = max(1, int(round(check_um / px_um)))
    Ks = uniform_filter(K, size=(1, b, b))
    lags = LAGS[B0:B1]
    win = (lags >= -250) & (lags <= -50)
    t, y, x = np.unravel_index(np.argmax(np.abs(Ks[win])), Ks[win].shape)
    H, W = K.shape[1:]
    yy, xx = np.ogrid[:H, :W]
    r = np.hypot(yy - y, xx - x) * px_um
    cen, ring = r <= 50, (r >= 100) & (r <= 250)
    tc_c = K[:, cen].mean(1); tc_r = K[:, ring].mean(1)
    tw = (lags >= -250) & (lags <= -30)
    ic = np.flatnonzero(tw)[np.argmax(np.abs(tc_c[tw]))]
    sgn = np.sign(tc_c[ic])
    # far rings for noise: shift the ring mask by >= 400 um in 6 directions (inside the kernel)
    null = []
    for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        dy, dx = (np.array([np.sin(ang), np.cos(ang)]) * 450 / px_um).astype(int)
        ny, nx = y + dy, x + dx
        if 250 / px_um < ny < H - 250 / px_um and 250 / px_um < nx < W - 250 / px_um:
            rr = np.hypot(yy - ny, xx - nx) * px_um
            null.append(K[:, (rr >= 100) & (rr <= 250)].mean(1)[tw])
        if len(null) == 6:
            break
    sd = np.std(np.concatenate(null)) if null else np.nan
    opp = (-sgn * tc_r[tw])                         # > 0 = ring opposite to the centre (antagonistic)
    io = np.argmax(opp)
    return dict(centre_sign="ON" if sgn > 0 else "OFF", centre_lag=lags[ic], ring_opp_z=opp[io] / sd,
                ring_opp_lag=lags[tw][io], antagonism=opp[io] / abs(tc_c[ic]),
                ring_same_z=(sgn * tc_r[tw]).max() / sd, same=max((sgn * tc_r[tw]).max(), 0) / abs(tc_c[ic]), near_edge=bool(y < 250 / px_um or x < 250 / px_um or
                                                                     y > H - 250 / px_um or x > W - 250 / px_um))


def main():
    CACHE.mkdir(exist_ok=True)
    S = pd.read_csv(OUT / "sta_vs_csteps_cells.csv")
    S = S[S.sta == "OFF"]   # (the --all-of option below also takes ON-STA cells)
    rng = np.random.default_rng(0)
    sel = [S[S.csteps == "ON"]]
    for g in ("OFF", "ON-OFF"):
        x = S[S.csteps == g]
        sel.append(x.iloc[rng.choice(len(x), min(60, len(x)), replace=False)])
    sel = pd.concat(sel)
    import sys
    # v2: also every ON-STA cell with a csteps class (QI > 0.5) and all 03/12 cells
    A = pd.read_csv(OUT / "sta_vs_csteps_cells.csv")
    sel = pd.concat([sel, A[(A.sta == "ON") & (A.csteps != "csteps QI <= 0.5")], A[A.recording == "03_12_2026"]])
    sel = sel.drop_duplicates(["recording", "cell"])
    if "--all-cells" in sys.argv:     # 9 Dec (Laura): every cell with a white RF and a csteps class (QI > 0.5)
        sel = A[A.csteps != "csteps QI <= 0.5"].drop_duplicates(["recording", "cell"])
        print(len(sel), "cells selected", flush=True)
    if "--all-of" in sys.argv:                          # every OFF/ON-STA cell of one recording (e.g. 03_12_2026)
        rec = sys.argv[sys.argv.index("--all-of") + 1]
        A = pd.read_csv(OUT / "sta_vs_csteps_cells.csv")
        sel = A[A.recording == rec]
    P = paths()
    t0 = time.time()
    for _, r in sel.iterrows():
        f = CACHE / f"{r.recording}_{r.cell}.json"
        if f.exists():
            continue
        if time.time() - t0 > 480:
            print("time limit - re-run", flush=True)
            return
        p, ch = P[r.recording]
        d = xr.open_dataset(p)
        ch = ch if ch is not None else str(d.channel.values[0])
        px = float(d.attrs.get("stimulus_pixel_size_um", 2.0))
        sp = str(d.sta_path.sel(cell_index=r.cell, channel=ch).values).replace("\\", "/")
        kp = os.path.join(os.path.dirname(os.path.dirname(p)), sp)
        check = 60.0 if px == 5.0 else (24.0 if "12px" in sp else 64.0)
        res = one(kp, px, check)
        res.update(recording=r.recording, cell=int(r.cell), csteps=r.csteps, px_um=px, check_um=check)
        f.write_text(json.dumps({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res.items()}))
    R = pd.DataFrame([json.loads(f.read_text()) for f in CACHE.glob("*.json")])
    R.to_csv(OUT / "surround_ring_test_v2.csv", index=False)
    print("done", len(R))


if __name__ == "__main__":
    main()
