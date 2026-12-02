"""Moving edges in the aligned recordings: responsive cells, DSI / OSI, and preferred motion vs
RF long axis and cone rows (2 Dec 2026).

Conditions (CONDITIONS below): every edge stimulus played in an aligned recording
  22/07 (Phase_01, 10 kHz): ON / OFF 5 px, 13 fps and 60 fps
  14/08: ON / OFF 20 px, 13 fps          07/08: ON 20 px, 60 fps

Timing: straight from the triggers (one per frame) and the recording's sampling rate. Each
direction's sweep runs from the trigger of its start frame to the trigger after its last frame
(Direction_Start_Frame / Direction_Frame_Count in the H5). Short last repeats are filled in at the
median frame interval. Directions are the PROJECTED directions for the recording's date
(alignment_geometry.moving_bar_direction_table; 0 deg = up, clockwise).

Per cell and condition:
  responds  firing repeats from repeat to repeat: mean correlation between repeats of the 0.25 s
            firing-rate trace over all 8 sweeps, above 99 % of 200 shuffles (each repeat shifted
            in time by its own random amount), and >= MIN_SPIKES spikes.
  response  per direction: peak of the repeat-averaged firing rate (0.25 s bins) minus the cell's
            mean rate over all sweeps (clipped at 0). Edges sweep for 17-100 s and a cell fires
            only while the edge crosses its RF, so the mean over the sweep would hide the tuning.
  DSI, OSI  |sum r e^(i theta)| / sum r and |sum r e^(2i theta)| / sum r (0 = untuned, 1 = one
            direction / one axis); preferred direction (0-360) and preferred motion axis (0-180).
  DSI_p, OSI_p  whole sweeps (single repeats) shuffled across the 8 directions, 1000 shuffles.
            DS / OS = responds and p < 0.01.

RF long axis and cone-row axis: per-cell table of the cone-row analysis
(RF_cone_row_angle_prediction/rf_cone_row_angle.py -> rf_vs_cone_row_angle_all_recordings_cells.csv).
The cone-row axis is PREDICTED, not measured: the major cone rows are assumed to radiate from the
optic nerve head, so a cell's row axis = the line from the ONH (clicked on the cone image) to its RF
centre, both put in the projected frame with the alignment transforms. That table uses 0 deg =
right; converted here to the polar frame (0 deg = up): axis_polar = (axis_projected + 90) % 180.
Differences between axes are 0-90 deg (45 deg for random axes); chance = axes shuffled between the
cells of the same condition (5000 shuffles).

Usage: python edge_tuning_population.py            (all conditions, ~ a few minutes)
Writes results/edge_tuning_population_cells.csv, results/edge_tuning_population_summary.csv and
Box Figures/rf_analysis/OSI/edge_tuning_population.png
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Alignment_pipeline"))
from alignment_geometry import moving_bar_direction_table, moving_bar_directions_deg  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/OSI")
ROWS_CSV = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/Elongated receptive fields/"
                "RF_cone_row_angle_prediction/rf_vs_cone_row_angle_all_recordings_cells.csv")
STIM = Path("/mnt/mea_nas/Laura/stimuli/stimuli_July_2026")
F_ON = "moving_bar_weighted_{fps}fps_ON_800px_wide_800px_high_{px}px_thick_30.0px_ramp_1.0px_per_frame.h5"
F_OFF = "moving_edge_weighted_{fps}fps_OFF_800px_wide_800px_high__{px}px_thick_30.0px_ramp_1.0px_per_frame.h5"
CONDITIONS = [  # recording, phase, stimulus index, label, H5 file
    ("22_07_2026", "Phase_01", 4, "ON 5px 13fps", F_ON.format(fps=13, px=5)),
    ("22_07_2026", "Phase_01", 6, "OFF 5px 13fps", F_OFF.format(fps=13, px=5)),
    ("22_07_2026", "Phase_01", 7, "ON 5px 60fps", F_ON.format(fps=60, px=5)),
    ("22_07_2026", "Phase_01", 8, "OFF 5px 60fps", F_OFF.format(fps=60, px=5)),
    ("14_08_2026", "Phase_00", 15, "ON 20px 13fps", F_ON.format(fps=13, px=20)),
    ("14_08_2026", "Phase_00", 16, "OFF 20px 13fps", F_OFF.format(fps=13, px=20)),
    ("07_08_2026", "Phase_00", 11, "ON 20px 60fps", F_ON.format(fps=60, px=20)),
]
BIN = 0.25
MIN_SPIKES = 30
N_SHIFT, N_PERM, N_SHUFFLE, ALPHA = 200, 1000, 5000, 0.01
SEL, NONSEL = "#1f4e79", "#b0b0b0"


def vector_stats(r, theta):
    tot = r.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (r * np.exp(1j * theta)).sum(axis=-1) / tot
        o = (r * np.exp(2j * theta)).sum(axis=-1) / tot
    return np.abs(d), np.abs(o), np.rad2deg(np.angle(d)) % 360, np.rad2deg(np.angle(o)) / 2 % 180


def axis_diff(a, b):
    return np.abs(((np.asarray(a) - np.asarray(b)) + 90) % 180 - 90)


def shuffle_test(a, b, rng, smaller=True):
    if len(a) < 3:
        return np.nan, np.nan, np.nan
    real = axis_diff(a, b).mean()
    null = np.array([axis_diff(a, rng.permutation(b)).mean() for _ in range(N_SHUFFLE)])
    hits = np.sum(null <= real) if smaller else np.sum(null >= real)
    return real, null.mean(), (1 + hits) / (1 + N_SHUFFLE)


def analyse_condition(rec, phase, idx, label, h5_name, rng):
    root = Path(f"/mnt/mea_nas/Laura/zebrafish_{rec}/{phase}")
    with open(root / "overview", "rb") as fh:
        o = pickle.load(fh)
    r = o.stimulus_df[o.stimulus_df.stimulus_index == idx].iloc[0]
    trig = np.asarray(r.trigger_fr_relative, dtype=np.int64) + int(r.begin_fr)
    fs, R = float(r.sampling_freq), int(r.nr_repeats)
    with h5py.File(STIM / h5_name, "r") as h:
        st, cn = h["Direction_Start_Frame"][()], h["Direction_Frame_Count"][()]
        n_per = h["Noise"].shape[0]
        h5_dirs = [d.decode() if isinstance(d, bytes) else str(d) for d in h["Directions"][()]]
    needed = R * n_per + 1
    if len(trig) < needed:
        step = int(np.median(np.diff(trig)))
        trig = np.concatenate([trig, trig[-1] + step * np.arange(1, needed - len(trig) + 1)])
    trig = trig[:needed]
    fps = (needed - 1) * fs / (trig[-1] - trig[0])
    table = moving_bar_direction_table(str(root / "overview"))
    names = [table[d] for d in h5_dirs]
    theta = np.deg2rad(moving_bar_directions_deg(names))
    a = np.array([[trig[rep * n_per + st[k]] for k in range(len(st))] for rep in range(R)])
    b = np.array([[trig[rep * n_per + st[k] + cn[k]] for k in range(len(st))] for rep in range(R)])
    dur = (b - a).min(axis=0) / fs                         # per direction (s)
    nbins = np.floor(dur / BIN).astype(int)
    print(f"{rec} {label} (stim {idx}): {R} repeats, {fps:.2f} fps, sweeps {dur.min():.0f}-{dur.max():.0f} s")

    sp = pd.read_parquet(root / "alldata.parquet", columns=["cell_index", "times"],
                         filters=[("times", ">=", int(a.min())), ("times", "<", int(b.max()))])
    by_cell = {int(c): g.times.to_numpy() for c, g in sp.groupby("cell_index")}
    cells = np.sort(o.spikes_df["cell_index"].dropna().astype(int).unique())
    maxb = nbins.max()
    rows = []
    for c in tqdm(cells, desc=label, unit="cell", leave=False):
        t = by_cell.get(int(c), np.array([], dtype=np.int64))
        # trial matrix (repeat, direction, bin), NaN after the end of shorter sweeps
        M = np.full((R, len(st), maxb), np.nan)
        for rep in range(R):
            for k in range(len(st)):
                x = (t[(t >= a[rep, k]) & (t < b[rep, k])] - a[rep, k]) / fs
                M[rep, k, :nbins[k]] = np.histogram(x, np.arange(nbins[k] + 1) * BIN)[0] / BIN
        n = int(np.nansum(M) * BIN)
        row = dict(recording=rec, condition=label, stimulus_index=idx, cell=int(c), n_spikes=n)
        if n < MIN_SPIKES:
            rows.append(row)
            continue
        # reliability between repeats over all sweeps
        V = np.concatenate([M[:, k, :nbins[k]] for k in range(len(st))], axis=1)

        def rel(Vx):
            Vx = Vx[Vx.std(axis=1) > 0]
            if len(Vx) < 2:
                return np.nan
            cc = np.corrcoef(Vx)
            return cc[np.triu_indices(len(Vx), 1)].mean()

        real_rel = rel(V)
        null_rel = np.array([rel(np.array([np.roll(v, rng.integers(V.shape[1])) for v in V]))
                             for _ in range(N_SHIFT)])
        base = np.nanmean(V)
        resp = np.clip(np.nanmax(np.nanmean(M, axis=0), axis=1) - base, 0, None)
        dsi, osi, pdir, pax = vector_stats(resp, theta)
        # shuffle whole sweeps across directions
        trials = M.reshape(R * len(st), maxb)
        perm_resp = np.empty((N_PERM, len(st)))
        for i in range(N_PERM):
            P = trials[rng.permutation(len(trials))].reshape(len(st), R, maxb)
            with np.errstate(all="ignore"):
                perm_resp[i] = np.clip(np.nanmax(np.nanmean(P, axis=1), axis=1) - base, 0, None)
        pd_, po_, _, _ = vector_stats(perm_resp, theta)
        row.update(reliability=real_rel, reliability_null99=np.nanpercentile(null_rel, 99),
                   baseline_hz=base, peak_response_hz=resp.max(), DSI=dsi, OSI=osi,
                   preferred_direction_deg=pdir, preferred_motion_axis_deg=pax,
                   DSI_p=(1 + np.sum(pd_ >= dsi)) / (1 + N_PERM),
                   OSI_p=(1 + np.sum(po_ >= osi)) / (1 + N_PERM),
                   **{f"resp_{nm}": v for nm, v in zip(names, resp)})
        rows.append(row)
    d = pd.DataFrame(rows)
    d["responds"] = (d.reliability > d.reliability_null99).fillna(False)
    d["DS"] = d.responds & (d.DSI_p < ALPHA)
    d["OS"] = d.responds & (d.OSI_p < ALPHA)
    return d


def main():
    rng = np.random.default_rng(0)
    all_d = pd.concat([analyse_condition(*c, rng) for c in CONDITIONS], ignore_index=True)

    rows = pd.read_csv(ROWS_CSV)
    rows["recording"] = rows.recording.astype(str)
    rows = rows[["recording", "cell_index", "quality", "tilt", "elongated", "rf_axis_projected_deg",
                 "cone_row_axis_projected_deg", "near_edge"]]
    m = all_d.merge(rows, left_on=["recording", "cell"], right_on=["recording", "cell_index"], how="left")
    m["rf_axis_polar"] = (m.rf_axis_projected_deg + 90) % 180
    m["row_axis_polar"] = (m.cone_row_axis_projected_deg + 90) % 180
    m["motion_vs_row_deg"] = axis_diff(m.preferred_motion_axis_deg, m.row_axis_polar)
    m["motion_vs_rf_deg"] = axis_diff(m.preferred_motion_axis_deg, m.rf_axis_polar)
    RES.mkdir(exist_ok=True)
    m.to_csv(RES / "edge_tuning_population_cells.csv", index=False)

    summ = []
    order = [c[3] for c in CONDITIONS]
    keys = [(c[0], c[3]) for c in CONDITIONS]
    for rec, lab in keys:
        d = m[(m.recording == rec) & (m.condition == lab)]
        resp = d[d.responds]
        al = resp[resp.rf_axis_polar.notna()]
        t_row = shuffle_test(al.preferred_motion_axis_deg.values, al.row_axis_polar.values, rng, True)
        t_rf = shuffle_test(al.preferred_motion_axis_deg.values, al.rf_axis_polar.values, rng, False)
        osal = al[al.OS]
        t_row_os = shuffle_test(osal.preferred_motion_axis_deg.values, osal.row_axis_polar.values, rng, True)
        summ.append(dict(recording=rec, condition=lab, cells=len(d), responding=len(resp),
                         pct_responding=100 * len(resp) / len(d), DS=int(resp.DS.sum()), OS=int(resp.OS.sum()),
                         DSI_median=resp.DSI.median(), OSI_median=resp.OSI.median(),
                         responding_with_rf=len(al), OS_with_rf=len(osal),
                         motion_vs_row_mean=t_row[0], motion_vs_row_chance=t_row[1], motion_vs_row_p=t_row[2],
                         OS_motion_vs_row_mean=t_row_os[0], OS_motion_vs_row_chance=t_row_os[1],
                         OS_motion_vs_row_p=t_row_os[2],
                         motion_vs_rf_mean=t_rf[0], motion_vs_rf_chance=t_rf[1], motion_vs_rf_p=t_rf[2]))
    S = pd.DataFrame(summ)
    S.to_csv(RES / "edge_tuning_population_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(S.round(3).to_string(index=False))

    # ---------------- figure ----------------
    lab = [f"{r.recording[:5].replace('_', '/')} {r.condition}" for r in S.itertuples()]
    y = np.arange(len(S))[::-1]
    fig, ax = plt.subplots(1, 5, figsize=(21, 0.62 * len(S) + 2.6), sharey=True,
                           gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1, 1]))
    ax[0].barh(y, S.pct_responding, color=NONSEL)
    ax[0].barh(y, 100 * S.OS / S.cells, color=SEL, height=0.4, label="orientation selective")
    ax[0].barh(y - 0.0, 100 * S.DS / S.cells, color="k", height=0.18, label="direction selective")
    for yi, r in zip(y, S.itertuples()):
        ax[0].text(r.pct_responding + 1, yi, f"{r.responding}/{r.cells}", va="center", fontsize=8)
    ax[0].set_yticks(y, lab, fontsize=9)
    ax[0].set_xlabel("% of cells")
    ax[0].set_title("Responding cells (grey)\nselective (blue: orientation, black: direction)", fontsize=9)
    ax[0].set_xlim(0, max(60, S.pct_responding.max() + 15))
    for j, (col, title) in enumerate([("DSI", "DSI (responding cells)"), ("OSI", "OSI (responding cells)"),
                                      ("motion_vs_row_deg", "Difference between preferred\nmotion and cone rows"),
                                      ("motion_vs_rf_deg", "Difference between preferred\nmotion and RF long axis")], start=1):
        flag = "DS" if col == "DSI" else "OS"
        for yi, r in zip(y, S.itertuples()):
            d = m[(m.recording == r.recording) & (m.condition == r.condition) & m.responds]
            if col.startswith("motion"):
                d = d[d.rf_axis_polar.notna()]
            jit = rng.uniform(-0.25, 0.25, len(d))
            ax[j].scatter(d[col], yi + jit, s=9, c=np.where(d[flag], SEL, NONSEL), lw=0)
            if len(d):
                ax[j].plot([d[col].mean()] * 2, [yi - 0.35, yi + 0.35], color="k", lw=2)
            if col == "motion_vs_row_deg" and np.isfinite(r.motion_vs_row_p):
                ax[j].text(92, yi, f"{r.motion_vs_row_mean:.0f}° vs {r.motion_vs_row_chance:.0f}°\n"
                                   f"p = {r.motion_vs_row_p:.3f} (n={r.responding_with_rf})", va="center", fontsize=7)
            if col == "motion_vs_rf_deg" and np.isfinite(r.motion_vs_rf_p):
                ax[j].text(92, yi, f"{r.motion_vs_rf_mean:.0f}° vs {r.motion_vs_rf_chance:.0f}°\n"
                                   f"p = {r.motion_vs_rf_p:.3f}", va="center", fontsize=7)
        if col.startswith("motion"):
            ax[j].axvline(45, color="k", ls=":", lw=1)
            ax[j].set_xlim(0, 90)
            ax[j].set_xticks([0, 45, 90])
            ax[j].set_xlabel("difference (°)  [" + ("0 = along the rows" if "row" in col else "90 = across the RF") + "]")
        else:
            ax[j].set_xlim(0, 1)
            ax[j].set_xlabel(col + " (blue: p < 0.01)")
        ax[j].set_title(title, fontsize=9)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Moving edges in the aligned recordings (black line = mean; dotted = random axes; "
                 "text = mean vs chance, shuffle test)", fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "edge_tuning_population.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
