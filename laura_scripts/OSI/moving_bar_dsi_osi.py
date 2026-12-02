"""DSI and OSI for every cell from the big white moving bar (8 directions, 300 frames each), 2 Dec 2026.

Timing straight from the triggers (one per frame) and the recording's own sampling rate, so it
works at 10 kHz (22/07) as well as 20 kHz. Directions are the PROJECTED directions for the
recording's date (alignment_geometry.moving_bar_direction_names; 0 deg = up, clockwise).

Per cell:
  response   = spike rate (Hz) during each direction block, mean over repeats
  DSI        = |sum r e^(i theta)| / sum r        (0 = no preferred direction, 1 = one direction only)
  OSI        = |sum r e^(2i theta)| / sum r       (0 = no preferred axis, 1 = one axis only)
  preferred direction (0-360) and preferred axis of motion (0-180; the bar itself lies across it)
  responds   = the response pattern repeats from repeat to repeat: mean correlation between repeats
               of the 0.1 s firing-rate trace, above 99 % of 100 shuffles (each repeat shifted in time)
  DSI_p, OSI_p = chance of a DSI / OSI this large if direction did not matter: the single-repeat
               responses are shuffled across the 8 directions (2000 shuffles)
  responding also needs >= MIN_PREF_SPIKES (3) spikes per sweep on average in the best direction
  (very sparse responses give unreliable DSI / OSI)
Only cells that respond are shown in the histograms; 'selective' = p < 0.01.

Usage: python moving_bar_dsi_osi.py --rec 22_07_2026 --idx 3 [--phase Phase_01] [--cells 12 40 ...]
Writes results/moving_bar_dsi_osi_<rec>_<idx>.csv and, on Box (Figures/rf_analysis/OSI/),
moving_bar_dsi_osi_hist_<rec>.png and moving_bar_dsi_osi_examples_<rec>.png
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Alignment_pipeline"))
from alignment_geometry import moving_bar_direction_names, moving_bar_directions_deg  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
FIG = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/OSI")
FRAMES_PER_DIR, N_DIR = 300, 8
REL_BIN, N_SHIFT, N_PERM, ALPHA = 0.1, 100, 2000, 0.01
MIN_PREF_SPIKES = 3   # mean spikes per sweep in the best direction, to count as responding
SEL, NONSEL = "#1f4e79", "#b0b0b0"


def vector_stats(r, theta):
    tot = r.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (r * np.exp(1j * theta)).sum(axis=-1) / tot
        o = (r * np.exp(2j * theta)).sum(axis=-1) / tot
    return np.abs(d), np.abs(o), np.rad2deg(np.angle(d)) % 360, np.rad2deg(np.angle(o)) / 2 % 180


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--idx", type=int, required=True)
    ap.add_argument("--phase", default="Phase_00")
    ap.add_argument("--cells", type=int, nargs="*", help="example cells to plot (default: chosen automatically)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    root = Path(f"/mnt/mea_nas/Laura/zebrafish_{args.rec}/{args.phase}")
    with open(root / "overview", "rb") as fh:
        o = pickle.load(fh)
    r = o.stimulus_df[o.stimulus_df.stimulus_index == args.idx].iloc[0]
    trig = np.asarray(r.trigger_fr_relative, dtype=np.int64) + int(r.begin_fr)
    fs = float(r.sampling_freq)
    per_rep = FRAMES_PER_DIR * N_DIR
    R = min(int(r.nr_repeats), (len(trig) - 1) // per_rep)
    print(f"{args.rec} {args.phase} stimulus {args.idx} '{str(r.stimulus_name).strip()}': {len(trig)} triggers, "
          f"{R} whole repeats, {fs:.0f} Hz, {(len(trig) - 1) * fs / (trig[-1] - trig[0]):.1f} fps")
    names = moving_bar_direction_names(str(root / "overview"))
    theta_deg = moving_bar_directions_deg(names)
    theta = np.deg2rad(theta_deg)

    # block edges (repeat, direction) in samples
    a = np.array([[trig[rep * per_rep + k * FRAMES_PER_DIR] for k in range(N_DIR)] for rep in range(R)])
    b = np.array([[trig[rep * per_rep + (k + 1) * FRAMES_PER_DIR] for k in range(N_DIR)] for rep in range(R)])
    rep_start, rep_len = a[:, 0], int(np.min(b[:, -1] - a[:, 0]))
    blk_s = float(np.median(b - a) / fs)

    sp = pd.read_parquet(root / "alldata.parquet", columns=["cell_index", "times"],
                         filters=[("times", ">=", int(a.min())), ("times", "<", int(b.max()))])
    cells = np.sort(o.spikes_df["cell_index"].dropna().astype(int).unique())
    by_cell = {int(c): g.times.to_numpy() for c, g in sp.groupby("cell_index")}

    nb = int(rep_len / fs / REL_BIN)
    edges = np.arange(nb + 1) * REL_BIN

    def reliability(reps, shifts=None):
        if shifts is not None:
            reps = [(x + s) % (rep_len / fs) for x, s in zip(reps, shifts)]
        V = np.array([np.histogram(x, edges)[0] for x in reps], float)
        V = V[V.std(axis=1) > 0]
        if len(V) < 2:
            return np.nan
        c = np.corrcoef(V)
        return c[np.triu_indices(len(V), 1)].mean()

    rows, rasters = [], {}
    for c in tqdm(cells, desc="Cells", unit="cell"):
        t = by_cell.get(int(c), np.array([], dtype=np.int64))
        counts = np.array([[np.count_nonzero((t >= a[i, k]) & (t < b[i, k])) for k in range(N_DIR)]
                           for i in range(R)], float)
        rate = counts / ((b - a) / fs)                       # (repeat, direction)
        row = dict(cell=int(c), n_spikes=int(counts.sum()))
        rasters[int(c)] = [[(t[(t >= a[i, k]) & (t < b[i, k])] - a[i, k]) / fs for i in range(R)]
                           for k in range(N_DIR)]
        if counts.sum() < 10:
            rows.append(row)
            continue
        reps = [(t[(t >= s0) & (t < s0 + rep_len)] - s0) / fs for s0 in rep_start]
        rel = reliability(reps)
        null = np.array([reliability(reps, rng.uniform(0, rep_len / fs, R)) for _ in range(N_SHIFT)])
        null = null[np.isfinite(null)]
        m = rate.mean(axis=0)
        dsi, osi, pdir, pori = vector_stats(m, theta)
        # shuffle single-repeat responses across directions
        flat = rate.ravel()
        perm = np.array([rng.permutation(flat) for _ in range(N_PERM)]).reshape(N_PERM, R, N_DIR).mean(axis=1)
        pd_, po_, _, _ = vector_stats(perm, theta)
        row.update(pref_spikes_per_sweep=counts.mean(axis=0).max(), mean_rate_hz=m.mean(), peak_rate_hz=m.max(), reliability=rel,
                   reliability_null99=np.percentile(null, 99) if null.size else np.nan,
                   DSI=dsi, OSI=osi, preferred_direction_deg=pdir, preferred_motion_axis_deg=pori,
                   DSI_p=(1 + np.sum(pd_ >= dsi)) / (1 + N_PERM), OSI_p=(1 + np.sum(po_ >= osi)) / (1 + N_PERM),
                   **{f"rate_{n}": v for n, v in zip(names, m)})
        rows.append(row)

    d = pd.DataFrame(rows)
    d["responds"] = (d.reliability > d.reliability_null99) & (d.pref_spikes_per_sweep >= MIN_PREF_SPIKES)
    d["DS"] = d.responds & (d.DSI_p < ALPHA)
    d["OS"] = d.responds & (d.OSI_p < ALPHA)
    RES.mkdir(exist_ok=True)
    d.to_csv(RES / f"moving_bar_dsi_osi_{args.rec}_{args.idx}.csv", index=False)

    resp = d[d.responds]
    print(f"\n{len(d)} cells; respond to the moving bar: {len(resp)}")
    print(f"  direction selective (DSI p<{ALPHA}): {resp.DS.sum()}   orientation selective (OSI p<{ALPHA}): "
          f"{resp.OS.sum()}   both: {(resp.DS & resp.OS).sum()}")
    print(f"  DSI median {resp.DSI.median():.2f}, OSI median {resp.OSI.median():.2f} (responding cells)")

    # ---------------- histograms ----------------
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    bins = np.linspace(0, 1, 21)
    for axi, (col, flag, label) in zip(ax, [("DSI", "DS", "direction"), ("OSI", "OS", "orientation")]):
        axi.hist([resp.loc[resp[flag], col], resp.loc[~resp[flag], col]], bins=bins, stacked=True,
                 color=[SEL, NONSEL], label=[f"{label} selective (p < {ALPHA}): {resp[flag].sum()}",
                                             f"not selective: {(~resp[flag]).sum()}"])
        axi.set_xlabel(col)
        axi.set_xlim(0, 1)
        axi.legend(frameon=False, fontsize=8)
        axi.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("cells")
    fig.suptitle(f"{args.rec}: moving bar, {len(resp)} of {len(d)} cells respond")
    fig.tight_layout()
    out = FIG / f"moving_bar_dsi_osi_hist_{args.rec}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

    # ---------------- example cells ----------------
    if args.cells:
        ex = [(c, "") for c in args.cells]
    else:
        ds = resp[resp.DS].sort_values("DSI", ascending=False)
        os_ = resp[resp.OS & ~resp.DS].sort_values("OSI", ascending=False)
        ns = resp[~resp.DS & ~resp.OS].sort_values("reliability", ascending=False)
        ex = ([(c, "direction selective") for c in ds.cell[:2]] + [(c, "orientation selective") for c in os_.cell[:2]]
              + [(c, "not selective") for c in ns.cell[:2]])
    n = len(ex)
    fig = plt.figure(figsize=(3.2 * n, 7.2))
    order = np.argsort(theta_deg)
    for j, (c, kind) in enumerate(ex):
        row = d.set_index("cell").loc[c]
        m = np.array([row[f"rate_{nm}"] for nm in names])
        axp = fig.add_subplot(2, n, j + 1, projection="polar")
        axp.set_theta_zero_location("N")
        axp.set_theta_direction(-1)
        th = np.append(theta[order], theta[order][0])
        axp.plot(th, np.append(m[order], m[order][0]), color="k", lw=1.5)
        axp.fill(th, np.append(m[order], m[order][0]), color=SEL, alpha=0.15)
        axp.set_yticks([])
        axp.set_xticks(np.deg2rad([0, 90, 180, 270]), ["up", "right", "down", "left"], fontsize=8)
        pf = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        axp.set_title(f"cell {c}\n{kind}\nDSI {row.DSI:.2f} ({pf(row.DSI_p)})\nOSI {row.OSI:.2f} ({pf(row.OSI_p)})"
                      f"\nbest direction {row.pref_spikes_per_sweep:.1f} spikes/sweep", fontsize=8)
        axr = fig.add_subplot(2, n, n + j + 1)
        y = 0
        for k in order:
            for i, x in enumerate(rasters[int(c)][k]):
                axr.vlines(x, y + i, y + i + 0.8, color="k", lw=0.5)
            y += R + 2
        axr.set_yticks([(R + 2) * q + R / 2 for q in range(N_DIR)], [names[k] for k in order], fontsize=7)
        axr.set_ylim(y, -1)
        axr.set_xlim(0, blk_s)
        axr.set_xlabel("time in sweep (s)")
        axr.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{args.rec}: example cells (moving bar; polar = mean firing rate per direction)", y=0.995)
    fig.tight_layout()
    out = FIG / f"moving_bar_dsi_osi_examples_{args.rec}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
