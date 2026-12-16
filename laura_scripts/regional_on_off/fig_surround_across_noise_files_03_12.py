"""
Does white noise weaken the surround? 03/12: the STA of each 20 min white-noise file separately (16 Dec 2026, Laura).

Files: A (19.5-39.5 min), B (48.7-68.7), C (71.5-91.5) of 32px_15Hz_20mins_shuffle_x4 white (idx 4 / 5 / 6), each with
its own kernels; first full-field presentations after them: scf 92 min, csteps 95 min.
Cells: OFF-centre white RFs, QI > 20, SNR >= 20, < 5 % of the 240 um disk off the stimulus (same as
fig_surround_split_all_presentations.py), centre = pipeline centre of the pooled A+B+C RF.
Per cell and file (blocks of 16 um, ring method of fig_ring_structure_03_12.py, kernels per spike, NOT z-scored so the
amplitudes are comparable between files: units = mean stimulus contrast before a spike):
  centre  = mean of the 0-48 um ring at the pooled centre peak time +-10 ms
  surround ON = mean of the 112-240 um ring at the pooled surround ON peak time +-20 ms
  ratio = surround / |centre|; plus the time of the centre peak in each file.
Fixed (pooled) times so the shorter, noisier single-file STAs are not biased by picking noise maxima.
Stats: Wilcoxon signed-rank, A vs C (paired cells).
Output: Box Figures/rf_analysis/regional_on_off/second_on_peak_survey/surround_across_noise_files_03_12.png + .csv
Cache: Phase_00/exploration_cache/surround_per_file_white.npz
Run: python fig_surround_across_noise_files_03_12.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as r03  # noqa: E402
from fig_ring_structure_03_12 import BASE, BLOCK, HALF_PX, LAGS, NB, radius_map, ring_courses  # noqa: E402
from fig_surround_split_all_presentations import rf_cells  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/second_on_peak_survey")
FILES = {"A 20-40 min": "A_32px_15Hz_20mins_shuffle_x4_idx_4", "B 49-69 min": "B_32px_15Hz_20mins_shuffle_x4_idx_5",
         "C 72-92 min": "C_32px_15Hz_20mins_shuffle_x4_idx_6"}
FILE_C = ["#9ecae1", "#4292c6", "#08306b"]
CACHE = r03.CACHE / "surround_per_file_white.npz"
RR = radius_map()
SEARCH = (LAGS >= -300) & (LAGS <= -30)


def per_spike_blocks(path, cx, cy):
    """read_blocks without the z-scoring: per-spike STA (contrast) in 16 um blocks, + baseline SD."""
    k = np.load(path, mmap_mode="r")
    T, H, W = k.shape
    n = float(np.asarray(k[0], dtype=np.float64).mean()) / 0.5
    y0, x0 = cy - HALF_PX, cx - HALF_PX
    crop = np.full((T, 2 * HALF_PX, 2 * HALF_PX), np.nan, np.float32)
    ys, xs, ye, xe = max(y0, 0), max(x0, 0), min(y0 + 2 * HALF_PX, H), min(x0 + 2 * HALF_PX, W)
    crop[:, ys - y0:ye - y0, xs - x0:xe - x0] = np.asarray(k[:, ys:ye, xs:xe], dtype=np.float32) / n - 0.5
    with np.errstate(invalid="ignore"):
        b = np.nanmean(crop.reshape(T, NB, BLOCK, NB, BLOCK), axis=(2, 4))
    return b, float(np.nanstd(b[BASE])), n


def build(cells):
    src = r03.sources()
    d, name, _, border = src["white"]
    store = dict(np.load(CACHE)) if CACHE.exists() else {}
    for c in cells:
        x_um, y_um = r03.position_um(d, name, c)
        cx, cy = r03.um_to_kernel_px(d, border, x_um, y_um)
        for f, folder in FILES.items():
            key = f"{c}_{f[0]}"
            if key in store:
                continue
            kp = r03.ROOT / folder / f"cell_{c}" / "kernel.npy"
            if not kp.exists():                       # no kernel in this file (too few spikes) -> cell left out
                continue
            b, sd, n = per_spike_blocks(kp, cx, cy)
            store[key] = b.astype(np.float32)
            store[key + "_sd"] = np.array([sd, n])
    np.savez(CACHE, **store)
    return store


def main():
    sur_pooled = rf_cells("03/12")
    cells = sorted(sur_pooled)
    print(len(cells), "cells")
    store = build(cells)
    missing = [c for c in cells if any(f"{c}_{f[0]}" not in store for f in FILES)]
    print("left out (no kernel in a file):", missing)
    cells = [c for c in cells if c not in missing]
    pooled = np.load(r03.CACHE_FILE)
    rows, courses = [], {f: [] for f in FILES}
    for c in cells:
        z = pooled[f"{c}_white"]
        cen, sur = ring_courses(z, RR, [(0, 48), (112, 240)])
        tc = LAGS[SEARCH][np.nanargmin(cen[SEARCH])]
        ts = LAGS[SEARCH][np.nanargmax(sur[SEARCH])]
        for f in FILES:
            b = store[f"{c}_{f[0]}"]
            sd, n = store[f"{c}_{f[0]}_sd"]
            ce, su = ring_courses(b, RR, [(0, 48), (112, 240)])
            centre = np.nanmean(ce[np.abs(LAGS - tc) <= 10])
            surround = np.nanmean(su[np.abs(LAGS - ts) <= 20])
            rows.append(dict(cell=c, file=f, spikes=n, base_sd=sd, centre=centre, surround=surround,
                             ratio=surround / abs(centre), t_centre_file=LAGS[SEARCH][np.nanargmin(ce[SEARCH])],
                             t_centre_pooled=tc, t_surround_pooled=ts, pooled_ratio=sur_pooled[c]))
            courses[f].append((ce / abs(centre), su / abs(centre)))
    D = pd.DataFrame(rows)
    D.round(5).to_csv(OUT / "surround_across_noise_files_03_12.csv", index=False)
    W = {v: D.pivot(index="cell", columns="file", values=v) for v in ("centre", "surround", "ratio", "spikes", "t_centre_file")}
    fa, fc = list(FILES)[0], list(FILES)[-1]
    for v in W:
        a, cc = W[v][fa], W[v][fc]
        p = stats.wilcoxon(a, cc).pvalue
        print(f"{v:14s} median A {a.median():+.4f}  B {W[v][list(FILES)[1]].median():+.4f}  C {cc.median():+.4f}   "
              f"C/A median {np.median(cc / a):.2f}  Wilcoxon A vs C p {p:.4f}")

    fig, ax = plt.subplots(1, 5, figsize=(24, 5.2))
    t = LAGS
    for k, (f, col) in enumerate(zip(FILES, FILE_C)):
        ce = np.nanmedian([x[0] for x in courses[f]], 0)
        su = np.nanmedian([x[1] for x in courses[f]], 0)
        ax[0].plot(t, ce, color=col, lw=1.5, label=f"{f} centre 0-48 um")
        ax[0].plot(t, 5 * su, color=col, lw=1.5, ls="--", label=f"{f} surround 112-240 um (x5)")
    ax[0].axhline(0, color="k", lw=0.4); ax[0].set_xlim(-500, 50)
    ax[0].set_xlabel("time before spike (ms)"); ax[0].set_ylabel("STA / |centre peak| of that file")
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("A  median ring time courses per file", loc="left")
    titles = {"centre": "B  centre (per-spike contrast)", "surround": "C  surround ON (per-spike contrast)",
              "ratio": "D  surround ON / |centre|", "spikes": "E  spikes in the file (n)"}
    for a, v in zip(ax[1:], titles):
        M = W[v][list(FILES)].values
        x = np.arange(3)
        for m in M:
            a.plot(x, m, color="#bbbbbb", lw=0.5, alpha=0.6)
        a.plot(x, np.median(M, 0), "o-", color="k", lw=2.5)
        p = stats.wilcoxon(M[:, 0], M[:, 2]).pvalue
        a.set_xticks(x, list(FILES), fontsize=8)
        a.set_title(f"{titles[v]}\nmedian C/A {np.median(M[:, 2] / M[:, 0]):.2f}, A vs C p = {p:.3g}", loc="left", fontsize=10)
        a.axhline(0, color="k", lw=0.4)
        lo, hi = np.percentile(M, [2, 98])
        a.set_ylim(min(lo, 0) * 1.1, hi * 1.1)
    fig.suptitle(f"03/12: does 1 h of white noise weaken the surround? Each 20 min white-noise file's STA separately "
                 f"(n = {len(cells)} OFF-centre RFs, QI > 20). Fixed times from the pooled STA. Grey lines = cells, black = median.",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "surround_across_noise_files_03_12.png", dpi=95)
    print("saved")


if __name__ == "__main__":
    main()
