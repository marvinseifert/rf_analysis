"""
build_overview.py - make the polarspike overview of 02/12/2026 without the gui (2 Dec 2026).

Does what gui.ipynb (Rec_UI.Explorer) does, but the begin/end "clicks" come from the trigger channel:
  1. Find trigger rising edges in analog/*_aux.dat (one int16 channel, like 14/08).
  2. Split them into stimuli using the agreed table (expected trigger counts, in order), checking that
     every stimulus starts and ends at a clear pause. Stimuli Laura said to ignore are found and skipped.
     A single gap threshold does not work (chirp has 30 s between its own triggers).
  3. polarspike Stimulus_Extractor.get_stim_range_new(begins, ends) snaps to the triggers exactly like
     the gui; then names / repeat logic are filled in, find_ends, get_nr_repeats.
  4. Spikes: Extractor_SPC_h5 (h5py reader identical to polarspike's Extractor_SPC; circus not
     installable here) -> alldata.parquet in Phase_00; Overview.Recording -> Phase_00/overview.
Stops with an explanation (writes no overview) if the triggers do not match the table.

    python build_overview.py --triggers-only   # steps 1-3 + check figure (no spikes needed)
    python build_overview.py                   # everything
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from spc_h5_extractor import Extractor_SPC_h5  # noqa: E402  (stubs circus first)
from polarspike import Overview, stimulus_trace  # noqa: E402

PHASE = Path("/mnt/mea_nas/Laura/zebrafish_02_12_2026/Phase_00")
SORTED = PHASE                                     # data extracted / sorted in Phase_00
AUX = SORTED / "analog" / "2026-12-02T12-00-00McsRecording_aux.dat"
PRB = PHASE / "small_mea_252_100.prb"
RECORDING_NAME = "zebrafish_02_12_2026_p0"
FS = 20000.0
OUT = PHASE / "quick_checks"
OVERVIEW = PHASE / "overview"

# (name, repeat_logic, sublogic, expected triggers, kind)
#  kind: keep | skip_count (ignored, known count) | skip_run (ignored, one run of fast triggers)
#        | skip_optional (ignored, may have produced no triggers at all)
TABLE = [
    ("scf", 8, 2, 40, "keep"),
    ("csteps", 10, 2, 30, "keep"),
    ("chirp", 2, 1, 6, "keep"),
    ("csteps_660nm", 10, 2, 30, "keep"),
    ("moving_bar_1000x800", 2992, 1, 29920, "keep"),
    ("A_32px_15Hz_20mins_shuffle_x4", 18000, 1, 18000, "keep"),
    ("B_32px_15Hz_20mins_shuffle_x4", 18000, 1, 18000, "keep"),
    ("scf", 8, 2, 40, "keep"),
    ("csteps", 10, 2, 30, "keep"),
    ("chirp", 2, 1, 6, "keep"),
    ("led_660 (ignored)", 0, 0, None, "skip_optional"),
    ("A_4px aborted (ignored)", 0, 0, None, "skip_run"),
    ("A_4px_15Hz_20mins_shuffle_x4", 18000, 1, 18000, "keep"),
    ("A_4px_15Hz_20mins_no_shuffle", 18000, 1, 18000, "keep"),
    ("B_4px_15Hz_20mins_shuffle_x4", 18000, 1, 18000, "keep"),
    ("C_4px_15Hz_20mins_shuffle_x4", 18000, 1, 18000, "keep"),
    ("4px_13fps_moving_bar_ON_OFF_660nm", 17740, 1, 35480, "keep"),
    ("scf", 8, 2, 40, "keep"),
    # csteps after this scf is in stimuli.txt but has NO triggers in the recording (checked 2 Dec:
    # after scf come 12 triggers in the chirp pattern = the two chirps; recording ends 46 s later)
    ("chirp (ignored, 2P noise)", 2, 1, 6, "skip_count"),
    ("chirp", 2, 1, 6, "keep"),
]
PAUSE_S = 5.0          # a pause between stimuli is at least this long
COUNT_TOLERANCE = 0.001  # long stimuli: accept a run differing by <=0.1 % from the expected count


def rising_edges(aux):
    x = np.memmap(aux, dtype=np.int16, mode="r")
    lo, hi = int(x.min()), int(x.max())
    thr = lo + (hi - lo) / 2  # same half-voltage threshold as Stimulus_Extractor
    edges = []
    step = 50_000_000
    prev = False
    for s in range(0, len(x), step):
        b = np.asarray(x[s:s + step]) > thr
        d = np.flatnonzero(np.diff(np.r_[prev, b].astype(np.int8)) == 1) + s
        edges.append(d)
        prev = bool(b[-1])
    return np.concatenate(edges), len(x), (lo, hi)


def runs(edges, start, pause=PAUSE_S):
    """End index (exclusive) of the run of triggers starting at `start` (split at pauses > pause)."""
    g = np.diff(edges[start:]) / FS
    big = np.flatnonzero(g > pause)
    return start + (big[0] + 1 if len(big) else len(edges) - start)


def gap_after(edges, j):
    return (edges[j + 1] - edges[j]) / FS if j + 1 < len(edges) else np.inf


def segment(edges):
    log, segs, i = [], [], 0
    for k, (name, logic, sub, n, kind) in enumerate(TABLE):
        if i >= len(edges):
            if kind == "skip_optional":
                continue
            raise SystemExit(f"STOP: ran out of triggers at table row '{name}'.\n" + "\n".join(log))
        if kind == "skip_optional":
            # the next real stimulus (aborted 4px noise) is a run of ~15 Hz triggers; if the next run is
            # NOT like that, it is the LED step -> skip it
            j = runs(edges, i)
            iv = np.median(np.diff(edges[i:j])) / FS if j - i > 1 else np.nan
            if j - i > 100 and abs(iv - 1 / 15) < 0.01:
                log.append(f"{name}: no triggers found (next run is 15 Hz noise)")
                continue
            log.append(f"{name}: skipped {j - i} triggers at {edges[i] / FS / 60:.1f} min")
            i = j
            continue
        if kind == "skip_run":
            j = runs(edges, i)
            iv = np.median(np.diff(edges[i:j])) / FS if j - i > 1 else np.nan
            if not (abs(iv - 1 / 15) < 0.01 and j - i < 18000):
                raise SystemExit(f"STOP: expected the aborted 4px noise (<18000 triggers at 15 Hz) at "
                                 f"{edges[i] / FS / 60:.1f} min, found {j - i} triggers, median interval "
                                 f"{iv:.4f} s.\n" + "\n".join(log))
            log.append(f"{name}: skipped {j - i} triggers at {edges[i] / FS / 60:.1f} min")
            i = j
            continue
        # keep / skip_count: take n triggers, check the pause after them
        if n > 1000:  # long stimulus: use the natural run and allow a tiny count difference
            j = runs(edges, i)
            if abs((j - i) - n) > COUNT_TOLERANCE * n:
                raise SystemExit(f"STOP: '{name}' expected {n} triggers, the run at "
                                 f"{edges[i] / FS / 60:.1f} min has {j - i}.\n" + "\n".join(log))
        else:
            j = i + n
            seg = edges[i:j]
            intra = np.max(np.diff(seg)) / FS
            if len(seg) < n or gap_after(edges, j - 1) < max(PAUSE_S, intra + 1):
                raise SystemExit(
                    f"STOP: '{name}' at {edges[i] / FS / 60:.1f} min: no clear pause after {n} triggers "
                    f"(pause {gap_after(edges, j - 1):.1f} s, longest interval inside {intra:.1f} s).\n"
                    + "\n".join(log))
        pause_before = (edges[i] - edges[i - 1]) / FS if i > 0 else np.inf
        msg = (f"{name}: {j - i} triggers (expected {n}), {edges[i] / FS / 60:.1f}-"
               f"{edges[j - 1] / FS / 60:.1f} min, pause before {pause_before:.1f} s")
        log.append(msg)
        if kind == "keep":
            segs.append(dict(stimulus_name=name, logic=logic, sub=sub, expected=n,
                             begin=int(edges[i]), end=int(edges[j - 1]), n=j - i))
        i = j
    if i != len(edges):
        raise SystemExit(f"STOP: {len(edges) - i} triggers left over after the last table row "
                         f"(from {edges[i] / FS / 60:.1f} min).\n" + "\n".join(log))
    return segs, log


def check_figure(aux, n_samples, segs, stim_df, path):
    x = np.memmap(aux, dtype=np.int16, mode="r")
    ds = 10000  # 0.5 s bins (max), like the gui's 500 ms downsampling
    nb = n_samples // ds
    trace = np.asarray(x[: nb * ds]).reshape(nb, ds).max(axis=1)
    t = np.arange(nb) * ds / FS / 60
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.plot(t, trace, color="black", lw=0.5)
    for r, (_, row) in enumerate(stim_df.iterrows()):
        b, e = row.begin_fr / FS / 60, row.end_fr / FS / 60
        ax.axvspan(b, e, color=f"C{r % 10}", alpha=0.3)
        ax.text((b + e) / 2, trace.max() * (1.02 + 0.06 * (r % 3)), f"{row.stimulus_index}: {row.stimulus_name}",
                rotation=60, fontsize=7, ha="left", va="bottom")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("trigger channel")
    ax.set_title("02/12/2026 stimuli found from the triggers (shaded); unshaded trigger bursts were ignored")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triggers-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    edges, n_samples, (lo, hi) = rising_edges(AUX)
    print(f"{n_samples / FS / 3600:.2f} h, trigger channel {lo}..{hi}, {len(edges)} rising edges")
    segs, log = segment(edges)
    print("\n".join(log))

    stim = stimulus_trace.Stimulus_Extractor(str(AUX), FS, second_trigger=False)
    stim_df = stim.get_stim_range_new([s["begin"] for s in segs], [s["end"] for s in segs])
    del stim
    problems = []
    for idx, s in enumerate(segs):
        stim_df.loc[idx, "stimulus_name"] = s["stimulus_name"]
        stim_df.loc[idx, "stimulus_repeat_logic"] = s["logic"]
        stim_df.loc[idx, "stimulus_repeat_sublogic"] = s["sub"]
        n_snap = len(stim_df.loc[idx, "trigger_fr_relative"]) - 1
        if n_snap != s["n"]:
            problems.append(f"{idx} {s['stimulus_name']}: polarspike found {n_snap} triggers, I found {s['n']}")
    stim_df["stimulus_repeat_logic"] = stim_df["stimulus_repeat_logic"].astype(int)
    stim_df["stimulus_repeat_sublogic"] = stim_df["stimulus_repeat_sublogic"].astype(int)
    stim_df["recording"] = RECORDING_NAME
    stim_df["sampling_freq"] = FS
    stim_df = stimulus_trace.find_ends(stim_df)
    stim_df = stimulus_trace.get_nr_repeats(stim_df)

    summary = pd.DataFrame(dict(
        stimulus_index=stim_df.stimulus_index, stimulus_name=stim_df.stimulus_name,
        repeat_logic=stim_df.stimulus_repeat_logic, sublogic=stim_df.stimulus_repeat_sublogic,
        triggers=[len(t) - 1 for t in stim_df.trigger_fr_relative],
        expected=[s["expected"] for s in segs], nr_repeats=stim_df.nr_repeats,
        begin_min=(stim_df.begin_fr / FS / 60).round(2), end_min=(stim_df.end_fr / FS / 60).round(2),
        mean_trigger_interval_ms=[np.mean(t) / FS * 1000 for t in stim_df.trigger_int],
    ))
    print(summary.to_string(index=False))
    summary.to_csv(OUT / "stimulus_table_check.csv", index=False)
    (OUT / "trigger_segmentation_log.txt").write_text("\n".join(log + problems) + "\n")
    check_figure(AUX, n_samples, segs, stim_df, OUT / "stimulus_triggers_check.png")
    stim_df.to_pickle(OUT / "stimulus_df_from_triggers.pkl")
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    if args.triggers_only:
        print("Triggers only: stimulus table OK, no overview written.")
        return

    # --- spikes and overview (as Rec_UI.Explorer.stimulus_spikes + save_to_overview) ---------------
    extractor = Extractor_SPC_h5(SORTED / "alldata.dat", PRB, parquet_path=PHASE / "alldata.dat",
                                 stimulus_df=stim_df)
    extractor.get_spikes()
    spikes_df = extractor.load(recording_name=RECORDING_NAME)
    spikes_df["filter"] = True
    recording = Overview.Recording(PHASE / "alldata.parquet", SORTED / "alldata.dat",
                                   {"spikes_df": spikes_df, "stimulus_df": stim_df}, FS)
    if OVERVIEW.exists():
        raise SystemExit(f"STOP: {OVERVIEW} already exists, not overwriting.")
    recording.save(OVERVIEW)
    print(f"Saved {OVERVIEW}: {recording.nr_cells} cells, {recording.nr_stimuli} stimuli.")


if __name__ == "__main__":
    main()
