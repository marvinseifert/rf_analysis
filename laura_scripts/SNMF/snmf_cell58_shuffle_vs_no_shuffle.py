"""
sNMF for cell 58, 03/12/2026 4px 660 nm noise: NO-shuffle vs shuffle, real spikes vs time-shifted spikes
(15 Dec 2026). Snippets from snippets_cell58_03_12.py.

Question (Laura): does the no-shuffle noise (fixed 4px = 8 um checks) give sNMF subunit structure that the shuffled
noise does not? With shuffled noise, neighbouring pixels are correlated, so modules are smooth even for random
times (20 Nov 2026, 14/08) and the Moran's I cut-off counts them as "subunits".

Fair comparison (all three stimuli treated the same):
  - Window cropped to whole no-shuffle checks (x 380-435, y 208-263 stimulus px = 14 x 14 checks, 112 um) and
    every snippet averaged in 4x4-pixel blocks -> 8 um pixels for BOTH stimuli. In no-shuffle these are the
    independent checks; in shuffle the shifted grid still blurs across neighbouring blocks.
  - Same number of snippets: B and C randomly thinned (seed 0) to the no-shuffle count; first 100 dropped (as
    gollisch_pipeline.py).
  - Time collapse with each run's own REAL-spike STA (as snmf_real_vs_random.py); the shifted control uses the
    real STA of the same stimulus.
  - Same sNMF settings for all: r 8, sparsity 0.1, Moran's I cut-off 0.25. (r 30 / sparsity 0.5 as in
    snmf_real_vs_random.py collapsed: most modules empty or one check; EMPTY modules get Moran's I = 1 in stnmf and
    were counted as subunits -> empty modules are now dropped before counting.)
Control = the real spike train shifted in time (snippets_shifted_seed0.h5): same spikes and bursts, no link to the
stimulus.
Also reported: Moran's I of each module, module size (pixels > 50 % of peak), and the overlap of each module with the
RF (fraction of its weight inside the 50 % contour of the STA map).

Outputs: Box Figures/rf_analysis/SNMF/snmf_cell58_shuffle_vs_no_shuffle_r<r>.png/.pdf + .npz
Run from the repo root (one at a time):  MPLBACKEND=Agg poetry run python laura_scripts/SNMF/snmf_cell58_shuffle_vs_no_shuffle.py
"""
import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from stnmf import STNMF

ap = argparse.ArgumentParser()
ap.add_argument("--r", type=int, default=8)
ap.add_argument("--sparsity", type=float, default=0.1)
ap.add_argument("--moransi-threshold", type=float, default=0.25)
ap.add_argument("--drop-first", type=int, default=100)
args = ap.parse_args()

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
STIMS = {"no-shuffle A": "A_4px_15Hz_20mins_no_shuffle_idx_21",
         "shuffle B": "B_4px_15Hz_20mins_shuffle_x4_660nm_idx_22",
         "shuffle C": "C_4px_15Hz_20mins_shuffle_x4_660nm_idx_23"}
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/SNMF")
GRID_X0, GRID_Y0, N_CHECK, B = 380, 208, 14, 4     # whole 4px checks inside the 60x60 window
STA_BINS = slice(40, 80)                            # 400 ms before the spike (bin 79 = spike)
rng = np.random.default_rng(0)


def load(path, keep_idx=None):
    """Snippets -> (N, T, 14, 14) block-averaged, values 0..1; optional subset of snippet indices."""
    with h5py.File(path, "r") as f:
        d = f["snippets"]
        a = d.attrs
        oy, ox = int(a["window_origin_y"]), int(a["window_origin_x"])
        y0, x0 = GRID_Y0 - oy, GRID_X0 - ox
        n = d.shape[0]
        idx = np.arange(args.drop_first, n) if keep_idx is None else keep_idx
        out = []
        for i in range(0, len(idx), 500):
            sel = np.sort(idx[i:i + 500])
            x = d[sel, STA_BINS, y0:y0 + N_CHECK * B, x0:x0 + N_CHECK * B].astype(np.float32)
            out.append(x.reshape(len(sel), x.shape[1], N_CHECK, B, N_CHECK, B).mean((3, 5)))
    return np.concatenate(out), n


def run(x, weights):
    ste = np.einsum("nthw,thw->hwn", x - 0.5, weights, optimize=True)
    m = STNMF(ste, r=args.r, sparsity=args.sparsity, moransi_threshold=args.moransi_threshold)
    mods = np.asarray(m.modules).reshape(args.r, N_CHECK, N_CHECK)
    # EMPTY modules get Moran's I = 1 from stnmf and would be counted as subunits (seen 15 Dec with r 30,
    # sparsity 0.5): keep only non-empty modules
    nonempty = np.array([q.max() > 0 for q in mods])
    mi = np.asarray(m.moransi, float)[nonempty]
    return dict(moransi=mi, n_sub=int((mi > args.moransi_threshold).sum()), modules=mods[nonempty],
                n_nonempty=int(nonempty.sum()), outlines=[o for o, k in zip(m.outlines, np.flatnonzero(nonempty)) if True])


def main():
    n_counts = {}
    for k, f in STIMS.items():
        with h5py.File(ROOT / f / "cell_58/snippets.h5", "r") as h:
            n_counts[k] = h["snippets"].shape[0]
    n_use = min(n_counts.values()) - args.drop_first
    print("snippets per stimulus", n_counts, "-> using", n_use, "each", flush=True)

    res = {}
    for k, f in STIMS.items():
        cd = ROOT / f / "cell_58"
        n = n_counts[k]
        keep = np.sort(rng.choice(np.arange(args.drop_first, n), n_use, replace=False))
        real, _ = load(cd / "snippets.h5", keep)
        shifted, _ = load(cd / "snippets_shifted_seed0.h5", keep)
        sta = real.mean(0)
        w = sta - 0.5
        rfmap = np.abs(w).max(0)
        rf_mask = rfmap > 0.5 * rfmap.max()
        res[k] = dict(sta_map=w[np.unravel_index(np.abs(w).argmax(), w.shape)[0]], rf_mask=rf_mask)
        for kind, x in (("real", real), ("shifted", shifted)):
            print(f"{k} {kind}: sNMF on {len(x)} snippets ...", flush=True)
            r = run(x, w)
            mods = r["modules"]
            inside = [float((np.clip(m, 0, None) * rf_mask).sum() / max(np.clip(m, 0, None).sum(), 1e-12)) for m in mods]
            sizes = [int((m > 0.5 * m.max()).sum()) if m.max() > 0 else 0 for m in mods]
            r.update(inside_rf=np.array(inside), sizes=np.array(sizes))
            res[k][kind] = r
            print(f"   {r['n_sub']} of {args.r} modules Moran's I > {args.moransi_threshold}; median Moran's I "
                  f"{np.median(r['moransi']):.2f}; median module size {np.median(sizes):.0f} checks; "
                  f"median weight inside RF {np.median(inside):.2f}", flush=True)

    # ---- figure: rows = stimuli; columns = Moran's I, real modules, shifted modules ----
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(3, 3, figsize=(12.5, 12), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    for row, k in enumerate(STIMS):
        a = ax[row, 0]
        for j, (kind, col) in enumerate((("real", "#1b64be"), ("shifted", "#999999"))):
            mi = res[k][kind]["moransi"]
            a.scatter(j + np.random.default_rng(1).uniform(-0.15, 0.15, mi.size), mi, s=16, color=col, alpha=0.8)
        a.axhline(args.moransi_threshold, color="grey", ls="--", lw=1)
        a.set_xticks([0, 1], [f"real spikes\n{res[k]['real']['n_sub']} of {res[k]['real']['n_nonempty']} pass",
                              f"shifted spikes\n{res[k]['shifted']['n_sub']} of {res[k]['shifted']['n_nonempty']} pass"])
        a.set_xlim(-0.5, 1.5)
        a.set_ylabel("Moran's I of each non-empty module")
        a.set_title(f"{k}  ({n_use} snippets)", loc="left")
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for j, kind in enumerate(("real", "shifted")):
            a = ax[row, 1 + j]
            m = res[k]["sta_map"]
            v = np.abs(m).max()
            a.imshow(m, cmap="gray", vmin=-v, vmax=v, origin="lower")
            a.set_xlim(-0.5, N_CHECK - 0.5)
            a.set_ylim(-0.5, N_CHECK - 0.5)
            a.set_xticks([])
            a.set_yticks([])
            a.plot([0.5, 0.5 + 25 / 8 * 2], [0.5, 0.5], "w-", lw=3)
            sz = [int((q > 0.5 * q.max()).sum()) for q in res[k][kind]["modules"]]
            for q in res[k][kind]["modules"]:                   # mark each module's peak check
                yy, xx = np.unravel_index(q.argmax(), q.shape)
                a.plot(xx, yy, "s", mfc="none", mec="#1b64be" if kind == "real" else "#2e9e6a", ms=9, mew=1.5)
            a.set_title(f"{kind} spikes: module sizes {sorted(sz)} checks", fontsize=9, loc="left")
    fig.suptitle(f"Cell 58 (03/12/2026, 4px 660 nm): sNMF on no-shuffle vs shuffled noise, real vs time-shifted spikes "
                 f"(r = {args.r}, sparsity = {args.sparsity}; 8 um pixels; scale bar 50 um)", x=0.01, ha="left")
    fig.text(0.01, 0.005, "Grey background: STA map at its peak lag (dark = OFF). All runs: same window (14 x 14 checks of "
             "8 um), same number of snippets, time course from the real-spike STA. A subunit result counts only if real "
             "spikes give larger / more localised modules than the shifted control. Squares = peak check of each module.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    stem = f"snmf_cell58_shuffle_vs_no_shuffle_r{args.r}_sparsity{args.sparsity}"
    for fmt in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{fmt}", dpi=150 if fmt == "png" else None)
    np.savez(OUT / f"{stem}.npz", **{f"{k.replace(' ', '_')}_{kind}_{q}": res[k][kind][q]
                                     for k in STIMS for kind in ("real", "shifted")
                                     for q in ("moransi", "inside_rf", "sizes")}, n_use=n_use)
    print("saved", OUT / f"{stem}.png")


if __name__ == "__main__":
    main()
