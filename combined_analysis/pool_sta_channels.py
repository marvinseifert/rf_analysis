"""
pool_sta_channels.py — combine the STAs of several noise sets into one channel (2 Dec 2026).

Use when one noise stimulus was played as several separate files (e.g. 32px sets A + B, or
4px shuffle sets A + B + C) and each file got its own STAs from rf_torch.

Why simply adding works: rf_torch saves each cell's kernel.npy as the SUM of the stimulus
over all of that cell's spikes (int32, time x y x). Adding the kernels of the separate sets
therefore gives exactly the STA of one long recording containing all their spikes.
No weighting by spike count is needed.

What it does
  1. Finds the STA folders of the chosen sets (<stimulus>_idx_<n> in ROOT).
  2. Checks they can be added: same sampling rate, STA length, time bins, image size,
     pixel size, noise square size (e.g. all 4px), kernel shape/dtype and the same cells.
  3. For every cell: adds the kernel.npy files and saves the result in a NEW folder
     ROOT/<OUTPUT_NAME>/cell_<n>/kernel.npy (int32, like the originals), together with a
     noise_params.json (so the RF pipeline reads it like any other channel) and
     pooling_info.json (which sets went in).
  ALLOW_MISSING_SETS = True (added 6 Dec 2026 for 03/12/2026): a cell with no kernel.npy in
  some set (rf_torch writes none when the cell fired 0 spikes in that set) is pooled from the
  sets it has - exact, since a set without spikes adds zero. Which sets each cell used/missed
  is saved in pooling_info.json and cells_sets_used.csv in the pooled folder.
  Nothing existing is changed. Cells already pooled are skipped, so an interrupted run can
  simply be restarted.

Then run the RF pipeline (combined_analysis/RF_pipeline.py) with:
    rec_object.add_pooled_channel(
        folder_name="32px_15Hz_20mins_shuffle_x4_A_B_combined",
        name="32px_15Hz_20mins_shuffle_x4_A_B_combined", colour="red")
The separate sets can still be added as normal channels (add_channel) for comparison.

Disk: the pooled folder is as big as ONE set (~100 GB for ~300 cells of 4px noise).
Run it on its own (heavy NAS reading/writing); set CHECK_ONLY = True first to see the checks.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# SETTINGS — edit these
# ---------------------------------------------------------------------------
ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")

# Sets to pool: stimulus indices (int) or full STA folder names (str), e.g.
#   [3, 9]  or  ["32px_15Hz_20mins_shuffle_x4_A_idx_3", "32px_15Hz_20mins_shuffle_x4_B_idx_9"]
CHANNELS = [20, 22, 23]      # A, B, C 4px shuffle x4 660 nm (03/12/2026)

# Name of the pooled channel = name of the new folder in ROOT
OUTPUT_NAME = "4px_15Hz_20mins_shuffle_x4_660nm_A_B_C_combined"
# (02/12/2026 example: CHANNELS = [3, 9], "32px_15Hz_20mins_shuffle_x4_A_B_combined")

# True: cells missing from some sets are pooled from the sets they have (see docstring).
# False: every cell must have a kernel in every set, otherwise stop.
ALLOW_MISSING_SETS = True
# True: only run the checks and print what would be done (writes nothing)
CHECK_ONLY = True
# ---------------------------------------------------------------------------
# Optional command line instead of editing the settings above:
#   python pool_sta_channels.py ROOT CHANNELS OUTPUT_NAME [--run]
#   e.g. ... /mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00 4,5,6 32px_15Hz_20mins_shuffle_x4_A_B_C_combined --run
# Without --run only the checks are done.
if len(sys.argv) >= 4:
    ROOT = Path(sys.argv[1])
    CHANNELS = [int(c) if c.isdigit() else c for c in sys.argv[2].split(",")]
    OUTPUT_NAME = sys.argv[3]
    CHECK_ONLY = "--run" not in sys.argv[4:]

# noise_params.json fields that must be identical in every set
MUST_MATCH = ["sample_freq", "target_ms", "total_sta_len", "post_spike_len",
              "noise_pixel_size", "x_len", "y_len"]


def find_folder(root: Path, channel) -> Path:
    if isinstance(channel, str):
        folder = root / channel
        if not folder.is_dir():
            sys.exit(f"STA folder not found: {folder}")
        return folder
    hits = sorted(p for p in root.glob(f"*_idx_{int(channel)}") if p.is_dir())
    if len(hits) != 1:
        found = "\n  ".join(p.name for p in hits) or "(none)"
        sys.exit(f"Stimulus index {channel}: expected 1 STA folder, found {len(hits)}:\n  {found}\n"
                 f"Give the folder name instead of the index.")
    return hits[0]


def cell_ids(folder: Path) -> set[int]:
    return {int(p.name.split("_")[1]) for p in folder.glob("cell_*")
            if (p / "kernel.npy").exists()}


def square_size(name: str) -> str | None:
    m = re.search(r"(?<![0-9])(\d+)px", name)
    return m.group(1) if m else None


def main():
    if len(CHANNELS) < 2:
        sys.exit("CHANNELS needs at least 2 sets to pool.")
    folders = [find_folder(ROOT, c) for c in CHANNELS]
    params = [json.loads((f / "noise_params.json").read_text()) for f in folders]

    print(f"Pooling {len(folders)} sets into {ROOT / OUTPUT_NAME}:")
    for f, p in zip(folders, params):
        print(f"  {f.name}   (noise file {Path(str(p['noise_file']).replace(chr(92), '/')).name})")

    # --- checks ---------------------------------------------------------------
    problems = []
    for key in MUST_MATCH:
        values = [p.get(key) for p in params]
        if len(set(values)) > 1:
            problems.append(f"{key} differs: {values}")
    squares = [square_size(p["noise_stim_name"]) for p in params]
    if None in squares or len(set(squares)) > 1:
        problems.append(f"noise square size differs or unknown: {[p['noise_stim_name'] for p in params]}")
    shuffled = ["shuffle" in p["noise_stim_name"] for p in params]
    if len(set(shuffled)) > 1:
        print("  NOTE: mixing shuffle and no-shuffle sets (allowed, same squares).")

    cells_per_set = [cell_ids(f) for f in folders]
    in_all = sorted(set.intersection(*cells_per_set))
    cells = sorted(set.union(*cells_per_set)) if ALLOW_MISSING_SETS else in_all
    for f, cs in zip(folders, cells_per_set):
        missing = sorted(set.union(*cells_per_set) - cs)
        if missing:
            msg = (f"{f.name} has no kernel.npy for cells {missing[:20]}"
                   f"{' ...' if len(missing) > 20 else ''} ({len(missing)} cells)")
            if ALLOW_MISSING_SETS:
                print("  NOTE: " + msg + " -> pooled from the other sets")
            else:
                problems.append(msg)
    sets_used = {c: [f.name for f, cs in zip(folders, cells_per_set) if c in cs] for c in cells}
    if not in_all:
        problems.append("no cells with kernel.npy in every set (cannot compare kernel shapes)")
    else:
        heads = [np.load(f / f"cell_{in_all[0]}" / "kernel.npy", mmap_mode="r") for f in folders]
        if len({(h.shape, h.dtype.str) for h in heads}) > 1:
            problems.append(f"kernel shape/dtype differs: {[(h.shape, h.dtype) for h in heads]}")
        shape, dtype = heads[0].shape, heads[0].dtype
        del heads

    if problems:
        print("\nCANNOT POOL:")
        for p in problems:
            print("  - " + p)
        sys.exit(1)

    gb = np.prod(shape) * np.dtype(dtype).itemsize * len(cells) / 1e9
    print(f"\nChecks OK: {len(cells)} cells ({len(in_all)} in every set, "
          f"{len(cells) - len(in_all)} missing from some), kernel {shape} {dtype}; "
          f"pooled folder ~{gb:.0f} GB.")

    out = ROOT / OUTPUT_NAME
    done = cell_ids(out) if out.exists() else set()
    todo = [c for c in cells if c not in done]
    if done:
        print(f"{len(done)} cells already pooled in {out.name}, {len(todo)} to do.")
    if CHECK_ONLY:
        print("CHECK_ONLY = True: nothing written. Set it to False to pool.")
        return

    # --- write parameters ------------------------------------------------------
    out.mkdir(exist_ok=True)
    pooled_params = dict(params[0])
    pooled_params.update(noise_stim_name=OUTPUT_NAME, output_folder=str(out),
                         project_root=str(ROOT))
    info = dict(created=datetime.now().isoformat(timespec="seconds"),
                pooled_name=OUTPUT_NAME, method="sum of kernel.npy (spike-summed STAs)",
                n_cells=len(cells), n_cells_in_every_set=len(in_all),
                allow_missing_sets=ALLOW_MISSING_SETS,
                cells_missing_sets={str(c): sorted(set(f.name for f in folders) - set(u))
                                    for c, u in sets_used.items() if len(u) < len(folders)},
                sets=[dict(folder=f.name, noise_stim_index=p["noise_stim_index"],
                           noise_stim_name=p["noise_stim_name"], noise_file=p["noise_file"],
                           stim_repeats=p["stim_repeats"], trigger_per_repeat=p["trigger_per_repeat"])
                      for f, p in zip(folders, params)])
    params_file = out / "noise_params.json"
    if not params_file.exists():
        params_file.write_text(json.dumps(pooled_params, indent=4))
    (out / "pooling_info.json").write_text(json.dumps(info, indent=2))
    with open(out / "cells_sets_used.csv", "w") as fh:
        fh.write("cell_index,n_sets_used," + ",".join(f"in_{f.name}" for f in folders) + "\n")
        for c in cells:
            fh.write(f"{c},{len(sets_used[c])}," +
                     ",".join(str(int(f.name in sets_used[c])) for f in folders) + "\n")

    # --- pool -----------------------------------------------------------------
    i32 = np.iinfo(np.int32)
    for cell in tqdm(todo, desc="Pooling", unit="cell"):
        total = np.zeros(shape, dtype=np.int64)
        for f in folders:
            if f.name not in sets_used[cell]:
                continue                            # no spikes in this set -> adds zero
            total += np.load(f / f"cell_{cell}" / "kernel.npy")
        if total.min() < i32.min or total.max() > i32.max:
            sys.exit(f"cell {cell}: pooled values exceed int32, stopping")
        cell_dir = out / f"cell_{cell}"
        cell_dir.mkdir(exist_ok=True)
        tmp = cell_dir / "kernel_partial.npy"      # renamed when complete -> no half-written kernels
        np.save(tmp, total.astype(dtype))
        tmp.rename(cell_dir / "kernel.npy")

    print(f"\nDone: {len(cells)} cells in {out}")
    print("Next: RF_pipeline.py with rec_object.add_pooled_channel("
          f"folder_name=\"{OUTPUT_NAME}\", name=\"{OUTPUT_NAME}\", colour=...)")


if __name__ == "__main__":
    main()
