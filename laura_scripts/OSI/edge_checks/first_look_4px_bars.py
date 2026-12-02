"""First look at the 4px ON/OFF moving bars (stimuli_Nov_2026/4px_13fps_moving_bar_ON_OFF.h5), 2 Dec 2026.

Two questions, straight after spike sorting (no RFs or cone images needed):

1. DID CELLS RESPOND?  Per cell and per sweep, firing is binned (0.25 s) and the repeats are
   correlated with each other. Chance = the same spikes with each repeat shifted by its own random
   offset inside the sweep (100 shifts). A cell responds to a sweep when it beats 99 % of the
   shifts; the summary counts cells responding to any ON / any OFF sweep.

2. IS THERE CONE-ROW-RATE MODULATION?  The 8 um bar moves 2 um per frame (13 fps -> ~26 um/s),
   so crossing rows 5-15 um apart modulates firing at ~1.7-5 Hz (speed measured from the triggers). For responding cells and sweeps:
   repeat-locked power in 1.5-6 Hz = cross-spectrum between repeats (40 ms bins; only structure
   that is the same in every repeat survives). Chance = same with each repeat shifted randomly
   (100 shifts). Reported per sweep: z, p, and the peak frequency -> spacing = speed / frequency.
   If cone rows drive it: significant sweeps in many cells, peak spacing ~5-15 um, and stronger
   for bar orientations parallel to rows (rows are known only after aligning to the cone image).
   NOTE: any other fine structure (e.g. RF subunits) also gives modulation; this is a first check.

Timing always comes from the triggers (one per frame). 13 fps files play at 13 fps on average,
but frames alternate between 4 and 5 projector refreshes (67 / 83 ms), so never use the median interval.
Directions are named in STIMULUS coordinates (not yet turned to retina coordinates).
Needs >= 2 repeats (one pair). Also runs on the July 2026 single-polarity bar files (for testing).

Usage:
  python first_look_4px_bars.py --rec 02_12_2026 --idx 19
  [--phase Phase_00] [--stim-file /mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026/4px_13fps_moving_bar_ON_OFF.h5]
Writes results/first_look_bars_<rec>_<idx>_{cells,sweeps}.csv and a figure on Box
(Figures/rf_analysis/OSI/edge_checks/first_look_bars_<rec>_<idx>.png).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (needed to read the compressed stimulus)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

RES = Path(__file__).resolve().parent / "results"
FIG = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/OSI/edge_checks")
DEFAULT_STIM = "/mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026/4px_13fps_moving_bar_ON_OFF.h5"
PX_UM = 2.0                      # one projector pixel = 2 um on the retina
REL_BIN, ROW_BIN = 0.25, 0.04    # s
BAND = (1.5, 6.0)                # Hz, cone-row crossing rates
N_SHIFTS, P_LEVEL = 100, 99
MIN_SPIKES = 20                  # spikes in all sweeps together


def load(args):
    root = Path(f"/mnt/mea_nas/Laura/zebrafish_{args.rec}/{args.phase}")
    with open(root / "overview", "rb") as fh:
        o = pickle.load(fh)
    r = o.stimulus_df[o.stimulus_df.stimulus_index == args.idx].iloc[0]
    trig = np.asarray(r.trigger_fr_relative, dtype=np.int64) + int(r.begin_fr)
    fs, R = float(r.sampling_freq), int(r.nr_repeats)

    with h5py.File(args.stim_file, "r") as h:
        start, count = h["Direction_Start_Frame"][()], h["Direction_Frame_Count"][()]
        n_per = h["Noise"].shape[0]
        dirs = [d.decode() for d in h["Directions"][()]]
        speed_px = float(h["Bar_Speed_Px_Per_Frame"][()]) if "Bar_Speed_Px_Per_Frame" in h else 1.0
        if "Segment_Polarity" in h:
            pol = [p.decode() for p in h["Segment_Polarity"][()]]
        else:
            name = Path(args.stim_file).name
            pol = ["OFF" if "_OFF_" in name else "ON"] * len(start)

    print(f"{args.rec} {args.phase} stimulus {args.idx} '{str(r.stimulus_name).strip()}': {R} repeats, "
          f"{len(trig)} triggers (expected {R * n_per} = {R} x {n_per} frames), {fs:.0f} Hz")
    if len(trig) < R * n_per:
        sys.exit("Fewer triggers than frames x repeats: check the stimulus file / repeats.")
    if R < 2:
        sys.exit("Needs at least 2 repeats.")
    fps = (R * n_per) * fs / (trig[R * n_per] - trig[0])   # MEAN frame rate (median would say ~12 for 13 fps)
    print(f"Real frame rate {fps:.2f} fps -> bar speed {speed_px * PX_UM * fps:.1f} um/s")

    sweeps = []
    for k in range(len(start)):
        win = [(trig[rep * n_per + start[k]], trig[rep * n_per + start[k] + count[k]]) for rep in range(R)]
        sweeps.append(dict(sweep=k, direction=dirs[k], polarity=pol[k], win=win,
                           dur=min(b - a for a, b in win) / fs))

    lo = min(w[0] for s in sweeps for w in s["win"])
    hi = max(w[1] for s in sweeps for w in s["win"])
    sp = pd.read_parquet(root / "alldata.parquet", columns=["cell_index", "times"],
                         filters=[("times", ">=", lo), ("times", "<", hi)])
    cells = np.sort(o.spikes_df["cell_index"].dropna().astype(int).unique())
    by_cell = {int(c): g.times.to_numpy() for c, g in sp.groupby("cell_index")}
    return by_cell, cells, sweeps, fs, speed_px * PX_UM * fps


def rel_corr(reps, dur, shifts=None):
    nb = int(dur / REL_BIN)
    if shifts is not None:
        reps = [(x + s) % dur for x, s in zip(reps, shifts)]
    V = [np.histogram(x, np.arange(nb + 1) * REL_BIN)[0].astype(float) for x in reps]
    cc = [np.corrcoef(V[a], V[b])[0, 1] for a in range(len(V)) for b in range(a + 1, len(V))
          if V[a].std() > 0 and V[b].std() > 0]
    return np.mean(cc) if cc else np.nan


def cross_spec(reps, dur, shifts=None):
    nb = int(dur / ROW_BIN)
    if shifts is not None:
        reps = [(x + s) % dur for x, s in zip(reps, shifts)]
    X = []
    for x in reps:
        h = np.histogram(x, np.arange(nb + 1) * ROW_BIN)[0].astype(float)
        X.append(np.fft.rfft((h - h.mean()) * np.hanning(nb)))
    cp = np.mean([np.real(X[a] * np.conj(X[b])) for a in range(len(X)) for b in range(a + 1, len(X))], axis=0)
    return np.fft.rfftfreq(nb, ROW_BIN), cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--idx", type=int, required=True)
    ap.add_argument("--phase", default="Phase_00")
    ap.add_argument("--stim-file", default=DEFAULT_STIM)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    by_cell, cells, sweeps, fs, speed = load(args)
    rows_c, rows_s = [], []
    for c in tqdm(cells, desc="Cells", unit="cell"):
        t = by_cell.get(int(c), np.array([], dtype=np.int64))
        per = [[(t[(t >= a) & (t < b)] - a) / fs for a, b in s["win"]] for s in sweeps]
        n = int(sum(len(x) for p in per for x in p))
        rc = dict(cell=int(c), n_spikes=n, ON_responds=False, OFF_responds=False,
                  n_resp_sweeps=0, n_row_sweeps=0)
        if n >= MIN_SPIKES:
            for s, reps in zip(sweeps, per):
                if sum(len(x) for x in reps) < 5:
                    continue
                dur = s["dur"]
                real = rel_corr(reps, dur)
                null = np.array([rel_corr(reps, dur, rng.uniform(0, dur, len(reps))) for _ in range(N_SHIFTS)])
                null = null[np.isfinite(null)]
                resp = bool(np.isfinite(real) and null.size and real > np.percentile(null, P_LEVEL))
                row = dict(cell=int(c), sweep=s["sweep"], direction=s["direction"], polarity=s["polarity"],
                           n_spikes=int(sum(len(x) for x in reps)), reliability=real,
                           rel_null99=np.percentile(null, P_LEVEL) if null.size else np.nan, responds=resp)
                if resp:
                    rc[f"{s['polarity']}_responds"] = True
                    rc["n_resp_sweeps"] += 1
                    f, cp = cross_spec(reps, dur)
                    band = (f >= BAND[0]) & (f <= BAND[1])
                    real_b = cp[band].sum()
                    nb_ = np.array([cross_spec(reps, dur, rng.uniform(0, dur, len(reps)))[1][band].sum()
                                    for _ in range(N_SHIFTS)])
                    p = (1 + np.sum(nb_ >= real_b)) / (1 + N_SHIFTS)
                    fpk = f[band][np.argmax(cp[band])]
                    row.update(band_power=real_b, band_z=(real_b - nb_.mean()) / (nb_.std() + 1e-12), band_p=p,
                               peak_hz=fpk, peak_spacing_um=speed / fpk)
                    if p <= 1 - P_LEVEL / 100:
                        rc["n_row_sweeps"] += 1
                rows_s.append(row)
        rows_c.append(rc)

    dc, ds = pd.DataFrame(rows_c), pd.DataFrame(rows_s)
    RES.mkdir(exist_ok=True)
    tag = f"{args.rec}_{args.idx}"
    dc.to_csv(RES / f"first_look_bars_{tag}_cells.csv", index=False)
    ds.to_csv(RES / f"first_look_bars_{tag}_sweeps.csv", index=False)

    # --- summary ---------------------------------------------------------------
    n_chance = 1 - P_LEVEL / 100
    print(f"\n{len(dc)} cells ({(dc.n_spikes >= MIN_SPIKES).sum()} with >= {MIN_SPIKES} spikes in the sweeps)")
    for pol in ["ON", "OFF"]:
        if (ds.polarity == pol).any() if len(ds) else False:
            print(f"  respond to >= 1 {pol} sweep: {dc[f'{pol}_responds'].sum()} cells")
    print(f"  (by chance ~{n_chance * 100:.0f} % of tested sweeps pass; tested {len(ds)}, passed "
          f"{int(ds.responds.sum()) if len(ds) else 0})")
    resp = ds[ds.responds] if len(ds) else ds
    if len(resp):
        sig = resp[resp.band_p <= n_chance]
        print(f"\nRow-rate modulation ({BAND[0]}-{BAND[1]} Hz) in responding sweeps: {len(sig)} of {len(resp)} "
              f"({len(sig) / len(resp) * 100:.0f} %; chance ~{n_chance * 100:.0f} %), "
              f"in {sig.cell.nunique()} cells")
        if len(sig):
            print(f"  peak spacing of significant sweeps: median {sig.peak_spacing_um.median():.1f} um "
                  f"(IQR {sig.peak_spacing_um.quantile(.25):.1f}-{sig.peak_spacing_um.quantile(.75):.1f})")
            print("  significant sweeps per direction:")
            print(sig.groupby(["polarity", "direction"]).size().to_string())

    # --- figure ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    names = [f"{s['polarity']} {s['direction']}" for s in sweeps]
    if len(ds):
        n_resp = ds.groupby("sweep").responds.sum().reindex(range(len(sweeps)), fill_value=0)
        ax[0].barh(range(len(sweeps)), n_resp.values, color="0.4")
        ax[0].set_yticks(range(len(sweeps)), names, fontsize=7)
        ax[0].invert_yaxis()
    ax[0].set_xlabel("cells responding (above chance)")
    ax[0].set_title("Which sweeps drive cells?")
    if len(resp):
        ax[1].hist(resp.band_z.clip(-5, 15), bins=40, color="0.4")
        ax[1].axvline(0, color="k", lw=0.8)
        ax[1].set_xlabel(f"row-rate power ({BAND[0]}-{BAND[1]} Hz), z vs chance")
        ax[1].set_ylabel("responding sweeps")
        ax[1].set_title("Repeat-locked modulation at cone-row rates")
        if len(sig):
            ax[2].hist(sig.peak_spacing_um, bins=np.arange(0, speed / BAND[0] + 2, 1), color="0.4")
        ax[2].set_xlabel("spacing implied by peak frequency (um)")
        ax[2].set_ylabel("significant sweeps")
        ax[2].set_title(f"Spacing (bar speed {speed:.1f} um/s)")
    fig.suptitle(f"4px moving bars, {args.rec} stimulus {args.idx}: first look")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"first_look_bars_{tag}.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
