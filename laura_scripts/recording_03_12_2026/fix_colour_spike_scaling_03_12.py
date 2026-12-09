"""
fix_colour_spike_scaling_03_12.py (9 Dec 2026): correct the spike normalisation of the 03/12/2026 colour-noise RF data.

Bug: the v2 RF pipeline (combined_analysis/reduce_all.py) divides each colour's kernel by ALL spikes of the stimulus
(stimulus_index in the overview), but the per-colour kernels (Laura's colour-sequence STA, and pool_sta_channels.py for the
pooled sets) only contain the spikes during that colour (spike_counts.npy in each channel folder). Checked 9 Dec:
15/10 and 22/10 (October pipeline) are NOT affected (implied spike number = colour spikes, ratio 0.93-1.08); 03/12 is
(ratio 2.4-5.4).

Fix (written to a COPY next to the original, noise_data_v2_spikefix.nc; the original is never changed):
  sta_single_pixel   stored = kernel / N_all  ->  x (N_all / n_colour)            (exact)
  rms                stored = max_t (kernel / N_all - 0.5)^2 -> recomputed from kernel.npy with n_colour inside the
                     kernel (validated: recomputing with N_all reproduces the stored map, max diff 1e-8); outside the
                     kernel (pipeline padding, constant over time) via the inverse of the same formula
  quality, cm_most_important, positions, outlines: unchanged (not affected)
  new variable colour_spike_factor (cell, channel) = N_all / n_colour; attrs record the fix.
Resumable: progress in <analysis>/spikefix_progress.json; stops starting new cells after 8 min - re-run until "done".

    python laura_scripts/recording_03_12_2026/fix_colour_spike_scaling_03_12.py noise_analysis_colour_ABCD_QI10
"""
import json
import re
import shutil
import sys
import time
from pathlib import Path

import netCDF4
import numpy as np
from polarspike import Overview

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
BORDER = 150


def main(analysis):
    a_dir = ROOT / analysis
    src, dst = a_dir / "noise_data_v2.nc", a_dir / "noise_data_v2_spikefix.nc"
    prog_f = a_dir / "spikefix_progress.json"
    if not dst.exists():
        print("copying", src.name, "->", dst.name, flush=True)
        shutil.copyfile(src, dst.with_suffix(".tmp"))
        dst.with_suffix(".tmp").rename(dst)
        print("copied", flush=True)
        return
    prog = json.loads(prog_f.read_text()) if prog_f.exists() else {"done": [], "sta_done": False}
    cfg = json.loads((a_dir / "recording_config.json").read_text())
    sdf = Overview.Recording.load(ROOT / "overview").dataframes["spikes_df"]
    t0 = time.time()
    with netCDF4.Dataset(dst, "r+") as nc:
        channels = [str(c) for c in nc["channel"][:]] if nc["channel"].dtype == str else \
            [str(c) for c in netCDF4.chartostring(nc["channel"][:])] if nc["channel"].ndim > 1 else [str(c) for c in nc["channel"][:]]
        cells = np.asarray(nc["cell_index"][:]).astype(int)
        factor = np.full((len(cells), len(channels)), np.nan, np.float32)
        info = {}
        for j, ch in enumerate(channels):
            folder = re.split(r"[\\/]", cfg["channel_configs"][ch]["root_path"])[-1]
            kd = ROOT / folder
            pinfo = kd / "pooling_info.json"
            ids = ([int(s["noise_stim_index"]) for s in json.loads(pinfo.read_text())["sets"]] if pinfo.exists()
                   else [int(folder.rsplit("_idx_", 1)[1])])
            n_all = sdf.query(f"stimulus_index in {ids}").groupby("cell_index").nr_of_spikes.sum()
            n_col = dict(np.load(kd / "spike_counts.npy"))
            for i, c in enumerate(cells):
                if n_col.get(c, 0) > 0 and n_all.get(c, 0) > 0:
                    factor[i, j] = n_all[c] / n_col[c]
            info[ch] = (kd, n_all, n_col)
        if "colour_spike_factor" not in nc.variables:
            v = nc.createVariable("colour_spike_factor", "f4", ("cell_index", "channel"))
            v.long_name = "N_all / n_colour: spikes of the whole stimulus / spikes used for this colour's kernel"
            v[:] = factor
        if not prog["sta_done"]:
            sta = nc["sta_single_pixel"][:]
            nc["sta_single_pixel"][:] = sta * factor[:, :, None]
            prog["sta_done"] = True
            prog_f.write_text(json.dumps(prog))
            print("sta_single_pixel rescaled", flush=True)
        rms = nc["rms"]
        for j, ch in enumerate(channels):
            kd, n_all, n_col = info[ch]
            q = np.asarray(nc["quality"][:, j])
            for i, c in enumerate(cells):
                key = f"{j}_{c}"
                if key in prog["done"]:
                    continue
                if time.time() - t0 > 480:
                    prog_f.write_text(json.dumps(prog))
                    print("time limit - re-run to continue;", len(prog["done"]), "maps done", flush=True)
                    return
                r = np.ma.filled(rms[i, j, :, :], np.nan)
                ok = np.isfinite(r)
                if not ok.any() or not np.isfinite(factor[i, j]):
                    prog["done"].append(key)
                    continue
                ys, xs = np.nonzero(ok)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                K = np.load(kd / f"cell_{c}" / "kernel.npy", mmap_mode="r")
                H, W = K.shape[1:]
                ky0, ky1, kx0, kx1 = y0 - BORDER, y1 - BORDER, x0 - BORDER, x1 - BORDER
                sy0, sx0, sy1, sx1 = max(0, ky0), max(0, kx0), min(H, ky1), min(W, kx1)
                win = r[y0:y1, x0:x1].copy()
                # outside the kernel: constant padding p with stored (p/N - 0.5)^2 -> p = N (0.5 - sqrt(stored))
                N, n = float(n_all[c]), float(n_col[c])
                new = ((N * (0.5 - np.sqrt(np.clip(win, 0, None)))) / n - 0.5) ** 2
                if sy1 > sy0 and sx1 > sx0:
                    crop = np.asarray(K[:, sy0:sy1, sx0:sx1], dtype=np.float64)
                    new[sy0 - ky0:sy1 - ky0, sx0 - kx0:sx1 - kx0] = ((crop / n - 0.5) ** 2).max(0)
                new[~np.isfinite(win)] = np.nan
                r[y0:y1, x0:x1] = new
                rms[i, j, y0:y1, x0:x1] = new.astype(np.float32)
                prog["done"].append(key)
                if len(prog["done"]) % 25 == 0:
                    prog_f.write_text(json.dumps(prog))
                    print(len(prog["done"]), "maps", flush=True)
        nc.setncattr("colour_spike_scaling",
                     "fixed 9 Dec 2026 (fix_colour_spike_scaling_03_12.py): sta_single_pixel and rms normalised by the "
                     "colour's own spikes (spike_counts.npy) instead of all spikes of the stimulus; original file "
                     "noise_data_v2.nc unchanged")
    prog["finished"] = True
    prog_f.write_text(json.dumps(prog))
    print("done")


if __name__ == "__main__":
    main(sys.argv[1])
