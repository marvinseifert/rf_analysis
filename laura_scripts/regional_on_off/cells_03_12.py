"""
03/12/2026, all cells (9 Dec 2026, Laura): csteps class (first presentation, 0 min) -> white STA -> white centre and
surround -> chromatic centre and surround, with each cell's own centre size from the RF pipeline.

Centre radius: equal-area radius of the pipeline's centre outline (noise_analysis_32px_white_QI10, center_outline_um, polar
per 10 deg); cells without one get 70 um. Centre = disk of that radius around the RF position (scf_pred.pkl); surround
ring = centre radius + 16 um to centre radius + 160 um. Kernels: kernel_stack.npz (32 um blocks; white = 32px white noise
A+B+C, colours = colour noise sets A-D pooled; lags -400..+50 ms).
Per channel (white, 610, 500, 420, 365):
  centre z    = centre time course peak (-300..-50 ms) / SD of the same-size disk at 8 far positions (> 400 um)
  ring_opp_z  = ring signal of the OPPOSITE sign to the centre at its own strongest time, / SD of far rings
  ratio       = (ring opposite-sign mean x ring area) / (|centre peak| x centre area)
  centre sign ON / OFF if |centre z| > 3; surround = opposite-sign ring with z > 3 that is NOT spillover (at the
  ring's peak time the centre is not more opposite-signed per pixel than the ring - else it is the centre's own biphasic
  lobe spreading outwards).
Output: Box Figures/rf_analysis/regional_on_off/cells_03_12.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE, ROOT  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -50)
CH = ["white", "610", "500", "420", "365"]


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; cells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    d = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    co = d.center_outline_um.isel(channel=0)
    dth = 2 * np.pi / co.sizes["degree"]
    rc = {}
    for i, c in enumerate(d.cell_index.values):
        r = co.isel(cell_index=i).values
        a = np.nansum(0.5 * r ** 2 * dth)
        if a > 0:
            rc[int(c)] = np.sqrt(a / np.pi)
    C = pd.read_csv(OUT / "on_off_by_region_cells.csv")
    C = C[C.recording == "03_12_2026"].set_index("cell").type
    S = pd.read_csv(OUT / "sta_vs_csteps_cells.csv")
    S = S[S.recording == "03_12_2026"].set_index("cell").sta
    rows = []
    for c in cells:
        if c not in loc.index:
            continue
        y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
        r_c = rc.get(c, 70.0)
        H, W = STK.shape[-2:]
        yy, xx = np.mgrid[:H, :W]
        def masks(cy, cx):
            r = np.hypot(yy - cy, xx - cx) * 32
            return r <= max(r_c, 32), (r > r_c + 16) & (r <= r_c + 160)
        cen, ring = masks(y0, x0)
        far = []
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            ny, nx = int(round(y0 + 14 * np.sin(ang))), int(round(x0 + 14 * np.cos(ang)))
            if 6 <= ny < H - 6 and 6 <= nx < W - 6:
                far.append(masks(ny, nx))
            if len(far) == 8:
                break
        row = dict(cell=c, csteps=C.get(c, "csteps QI <= 0.5 / none"), white_sta=S.get(c, "no clear white RF"), r_centre=r_c)
        for ch in CH:
            K = STK[cells.index(c)][leds.index(ch)]
            if not np.isfinite(K).all():
                continue
            tc_c = K[:, cen].mean(1); tc_r = K[:, ring].mean(1)
            sd_c = np.std(np.concatenate([K[:, m[0]].mean(1)[WIN] for m in far])) + 1e-12
            sd_r = np.std(np.concatenate([K[:, m[1]].mean(1)[WIN] for m in far])) + 1e-12
            ic = np.flatnonzero(WIN)[np.argmax(np.abs(tc_c[WIN]))]
            sg = np.sign(tc_c[ic])
            opp = -sg * tc_r[WIN]
            io = np.argmax(opp)
            k_r = np.flatnonzero(WIN)[io]
            # spillover check: at the ring's peak time, is the centre itself MORE opposite-signed per pixel than the ring?
            # then the 'surround' is the centre's own (biphasic) opposite lobe spreading out, not a separate surround
            spill = (-sg * tc_c[k_r]) > (-sg * tc_r[k_r])
            row.update({f"{ch}_cz": tc_c[ic] / sd_c, f"{ch}_ring_opp_z": opp[io] / sd_r, f"{ch}_spill": bool(spill),
                        f"{ch}_surround": bool(opp[io] / sd_r > 3 and not spill and abs(tc_c[ic] / sd_c) > 3),
                        f"{ch}_ratio": max(opp[io], 0) * ring.sum() / (abs(tc_c[ic]) * cen.sum()),
                        f"{ch}_ring_lag": LAGS[WIN][io], f"{ch}_centre_lag": LAGS[ic]})
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "cells_03_12.csv", index=False)
    print(len(R), "cells; centre radius median", round(R.r_centre.median()), "um")
    X = R[R.csteps.isin(["ON", "ON-OFF", "OFF"])]
    for ch in CH:
        cs = np.where(X[f"{ch}_cz"] > 3, "ON", np.where(X[f"{ch}_cz"] < -3, "OFF", "-"))
        sur = (X[f"{ch}_ring_opp_z"] > 3) & (cs != "-")
        print(f"{ch:5s}", pd.crosstab(X.csteps, cs).to_dict(), "| surround (opp) %:",
              (X.assign(s=sur).groupby("csteps").s.mean() * 100).round(0).to_dict())


if __name__ == "__main__":
    main()
