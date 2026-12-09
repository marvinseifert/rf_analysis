"""
4px 660 nm moving bar (03/12/2026 stim 25), step 2 (9 Dec 2026): reverse-correlation maps for every cell.
For each cell: spikes counted per frame (trigger to trigger); the bar position of frame k is credited with the spikes of
frames k+1 and k+2 (77-230 ms later; the bar moves only ~2-6 um in that time). Map = mean response (Hz) when the bar
covered each 16 um block / occupancy, minus the cell's mean rate during that polarity; light Gaussian smoothing (1 block).
ON maps from the bright-bar half, OFF maps from the dark-bar half. Both repeats pooled, and each repeat alone.
Tests:
  chance      peak of the smoothed map vs 30 circular time shifts of the response within each repeat (>= 1000 frames)
              -> z_peak; p_peak = (1 + n shuffles >= real) / 31
  reliability Pearson r between repeat-1 and repeat-2 maps within 160 um of the pooled peak, vs the same with repeat 2
              shuffled -> r_rep, p_rep
  location    distance from the map peak to the cell's 32px-noise RF centre (scf_pred.pkl location, same frame)
Output: CACHE/bar4px_maps.npz (maps per cell / polarity) and CACHE/bar4px_stats.pkl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview
from scipy.ndimage import gaussian_filter

from config import CACHE, FS, ROOT

STIM = 25
NF = 17740
N_SHUF = 30
rng = np.random.default_rng(0)


def smooth(M):
    return gaussian_filter(M, (0, 1, 1))


def main():
    z = np.load(CACHE / "bar4px_coverage.npz")
    cov, pol = z["cov"], z["polarity"]
    GY, GX = cov.shape[1:]
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    r = st.query(f"stimulus_index=={STIM}").iloc[0]
    trig = r.begin_fr + np.asarray(r.trigger_fr_relative)
    n_rep = int(r.nr_repeats)
    edges = trig[:n_rep * NF + 1]
    frame_s = np.median(np.diff(edges)) / FS
    sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                       filters=[("times", ">=", int(edges[0])), ("times", "<", int(edges[-1]))]).to_pandas()
    cells = np.sort(sp.cell_index.unique())
    ci = np.searchsorted(cells, sp.cell_index.values)
    fi = np.searchsorted(edges, sp.times.values, side="right") - 1
    counts = np.zeros((len(cells), n_rep * NF), np.float32)
    np.add.at(counts, (ci, fi), 1)
    counts = counts.reshape(len(cells), n_rep, NF)
    resp = np.zeros_like(counts)
    resp[:, :, :-2] = (counts[:, :, 1:-1] + counts[:, :, 2:]) / 2          # credit frame k with spikes of k+1, k+2
    print(len(cells), "cells; frame", round(frame_s * 1000, 1), "ms", flush=True)

    out_maps, rows = {}, []
    for sgn, name in ((1, "ON"), (-1, "OFF")):
        idx = np.flatnonzero(pol == sgn)
        C = cov[idx].reshape(len(idx), -1).astype(np.float32) / 255
        occ = C.sum(0)
        ok = occ > 0.5
        R = resp[:, :, idx]                                                   # cells x rep x frames

        def maps(Rc):                                                         # Rc: cells x frames -> cells x GY x GX (Hz)
            M = np.full((Rc.shape[0], GY * GX), np.nan, np.float32)
            M[:, ok] = (Rc @ C[:, ok]) / occ[ok]
            M = (M - Rc.mean(1, keepdims=True)) / frame_s
            return smooth(np.nan_to_num(M).reshape(-1, GY, GX))

        pooled = maps(R.mean(1))
        reps = [maps(R[:, k]) for k in range(n_rep)]
        peak = pooled.reshape(len(cells), -1).max(1)
        null_peak = np.zeros((N_SHUF, len(cells)), np.float32)
        null_rep2 = []
        for s in range(N_SHUF):
            Rs = np.stack([np.roll(R[:, k], rng.integers(1000, len(idx) - 1000), axis=1) for k in range(n_rep)], 1)
            null_peak[s] = maps(Rs.mean(1)).reshape(len(cells), -1).max(1)
            if s < 10:
                null_rep2.append(maps(Rs[:, 1]))
            print(name, "shuffle", s, flush=True)
        for c_i, c in enumerate(cells):
            py, px = np.unravel_index(np.argmax(pooled[c_i]), (GY, GX))
            yy, xx = np.ogrid[:GY, :GX]
            win = (np.hypot(yy - py, xx - px) * 16 <= 160)
            a = reps[0][c_i][win]; b = reps[1][c_i][win]
            rr = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
            rn = [np.corrcoef(a, n[c_i][win])[0, 1] for n in null_rep2 if n[c_i][win].std() > 0]
            rows.append(dict(cell=int(c), pol=name, peak_hz=peak[c_i], z_peak=(peak[c_i] - null_peak[:, c_i].mean()) /
                             (null_peak[:, c_i].std() + 1e-9), p_peak=(1 + (null_peak[:, c_i] >= peak[c_i]).sum()) / (N_SHUF + 1),
                             r_rep=rr, p_rep=(1 + sum(x >= rr for x in rn)) / (len(rn) + 1) if np.isfinite(rr) else np.nan,
                             peak_y_px=py * 8 + 4, peak_x_px=px * 8 + 4, rate_hz=R.mean((1, 2))[c_i] / frame_s))
        out_maps[name] = pooled
        out_maps[name + "_rep"] = np.stack(reps, 1)
    S = pd.DataFrame(rows)
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    loc = p[p.scale == "centre"].groupby("cell")[["y", "x"]].first()
    S["noise_y_px"] = S.cell.map(lambda c: loc.y.get(c, np.nan) * 16 + 8)
    S["noise_x_px"] = S.cell.map(lambda c: loc.x.get(c, np.nan) * 16 + 8)
    S["dist_um"] = np.hypot(S.peak_y_px - S.noise_y_px, S.peak_x_px - S.noise_x_px) * 2
    np.savez_compressed(CACHE / "bar4px_maps.npz", cells=cells, **out_maps)
    S.to_pickle(CACHE / "bar4px_stats.pkl")
    for name in ("ON", "OFF"):
        x = S[S.pol == name]
        print(name, "p_peak < 0.05:", int((x.p_peak < 0.05).sum()), "| z > 4:", int((x.z_peak > 4).sum()),
              "| reliable (p_rep < 0.05):", int((x.p_rep < 0.05).sum()), "| both:", int(((x.p_peak < 0.05) & (x.p_rep < 0.05)).sum()),
              "| median dist to noise RF (cells with RF):", round(x.dist_um.median(), 0))
    print("saved")


if __name__ == "__main__":
    main()
