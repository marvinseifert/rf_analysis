"""
Snippets for cell 58, 03/12/2026 Phase_00, 4px 660 nm noise: no-shuffle vs shuffle (15 Dec 2026), for sNMF.

Aim (Laura): does the NO-shuffle noise (fixed 4px = 8 um grid) give subunit structure that the shuffled noise
(grid shifted 0-3 px every frame) does not, given that sNMF on shuffled noise returns modules that reflect the shuffled
stimulus rather than the RF (see [[snmf-subunit-tests-20-11]] notes: smooth modules also from random-time snippets)?

Stimuli (20 min each, stim_repeats = 1): 21 A no-shuffle (2751 spikes), 22 B shuffle (6126), 23 C shuffle (6767);
20 A shuffle (311 spikes) with --with-a. WARNING (build_18): cell 58's RF is weak in any single 20-min file
(local quality no-shuffle 4.2, B 5.7, C 4.8; chance ~3.5-4) -> a negative sNMF result will not be conclusive.

Same settings as rf_torch main_sta_snippets_all.py (60x60-pixel window = 120 um, 100 bins: 79 before, 1, 20 after,
10 ms, max 50000 spikes, seed 0) and the same window centre for every stimulus: x 407, y 238 stimulus pixels (cell 58
in the pooled A+B+C quality.npy; all 4px files are shown in the same 1000x800 window). Only the window is read from
the stimulus file (no 14 GB load).

Per stimulus, written into <stim folder>/cell_58/ (existing files are never overwritten):
    snippets.h5 + params.json + spike_times_snippets.npy   (real spikes, as main_sta_snippets_all.py)
    snippets_shifted_seed0.h5 + params_snippets_shifted_seed0.json   (control: the real spike train moved by one offset
        of 10-90 % of the stimulus, wrapping round; as random_control_snippets.py --mode shifted)

Run from the repo root (GPU):   poetry run python laura_scripts/SNMF/snippets_cell58_03_12.py [--with-a]
"""
import argparse
import json
import shutil
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from polarspike import Overview
from rf_torch import sta_gpu
from rf_torch.parameters import Cell_Params, Noise_Params, Snippet_Params

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
STIMULI = Path("/mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026")
CELL = 58
LOCATION = (407, 238)                       # (x, y) stimulus pixels
STIMS = {21: ("A_4px_15Hz_20mins_no_shuffle", "A_4px_15Hz_20mins_no_shuffle.h5"),
         22: ("B_4px_15Hz_20mins_shuffle_x4_660nm", "B_4px_15Hz_20mins_shuffle_x4.h5"),
         23: ("C_4px_15Hz_20mins_shuffle_x4_660nm", "C_4px_15Hz_20mins_shuffle_x4.h5")}
STIM_A = {20: ("A_4px_15Hz_20mins_shuffle_x4_660nm", "A_4px_15Hz_20mins_shuffle_x4.h5")}
MAX_SPIKES, CUT_HALF, BORDER_SIZE, CHUNK_LEN = 50000, 30, 0, 30
TMP_DIR = Path.home() / "snippets_tmp"


def read_window(noise_file, key):
    """60x60 window around LOCATION, all frames, as (h, w, t) uint8 0/1; zero-padded outside the stimulus."""
    size = 2 * CUT_HALF
    oy, ox = LOCATION[1] - CUT_HALF - BORDER_SIZE, LOCATION[0] - CUT_HALF - BORDER_SIZE
    with h5py.File(noise_file, "r") as f:
        d = f[key]
        _, H, W = d.shape
        y0, y1, x0, x1 = max(oy, 0), min(oy + size, H), max(ox, 0), min(ox + size, W)
        part = d[:, y0:y1, x0:x1]
    window = np.zeros((size, size, part.shape[0]), np.uint8)
    window[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = np.moveaxis(part == 255, 0, -1)
    attrs = dict(window_origin_y=oy, window_origin_x=ox, cut_begin_y=y0, cut_end_y=y1, cut_begin_x=x0, cut_end_x=x1)
    return window, attrs


def write(tmp_file, final_file):
    part = final_file.with_name(final_file.name + ".part")
    shutil.copyfile(tmp_file, part)
    if part.stat().st_size != tmp_file.stat().st_size:
        raise IOError(f"size mismatch copying {tmp_file}")
    part.replace(final_file)
    tmp_file.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-a", action="store_true", help="also shuffle A (stim 20, only 311 spikes)")
    args = ap.parse_args()
    stims = {**(STIM_A if args.with_a else {}), **STIMS}
    TMP_DIR.mkdir(exist_ok=True)
    recording = Overview.Recording.load(ROOT / "overview")
    for idx, (name, fname) in stims.items():
        folder = ROOT / f"{name}_idx_{idx}"
        cell_dir = folder / f"cell_{CELL}"
        cell_dir.mkdir(exist_ok=True)
        noise_params = Noise_Params.load_json(folder / "noise_params.json")
        noise_params.noise_file = STIMULI / fname            # json holds Windows paths
        noise_params.output_folder = folder
        triggers = recording.stimulus_df.query(f"stimulus_index=={idx}")["trigger_fr_relative"].to_numpy()[0]
        spikes = recording.get_spikes_triggered([{"stimulus_index": idx, "cell_index": CELL}], time="frames",
                                                pandas=False)
        if len(spikes) > MAX_SPIKES:
            spikes = spikes.sample(n=MAX_SPIKES, seed=0)
        times = np.sort(spikes["times_relative"].to_numpy().astype(np.int64).ravel())
        window, attrs = read_window(noise_params.noise_file, noise_params.noise_key)
        print(f"stim {idx} {name}: {len(times)} spikes, window {window.shape}", flush=True)

        total = int(triggers.max())
        rng = np.random.default_rng(0)
        offset = int(rng.uniform(0.1, 0.9) * total)            # stim_repeats = 1
        runs = {"snippets": (times, {}),
                "snippets_shifted_seed0": (np.sort((times + offset) % total),
                                           dict(offset_samples=offset, offset_s=offset / noise_params.sample_freq))}
        for out_name, (idxs, extra) in runs.items():
            final = cell_dir / f"{out_name}.h5"
            if final.exists():
                print(f"   {final.name} exists - skipped")
                continue
            tmp = TMP_DIR / f"03_12_2026_{name}_cell_{CELL}_{out_name}.h5"
            a = dict(attrs, shifted_spikes=int(out_name != "snippets"))
            sta_gpu.kernel_gpu_snippets_buffered(window, idxs, triggers, total_len=noise_params.total_sta_len,
                                                 post_spike_len=noise_params.post_spike_len,
                                                 downsample=noise_params.downsample, h5_path=tmp,
                                                 stim_repeats=noise_params.stim_repeats, chunk_len=CHUNK_LEN, attrs=a)
            write(tmp, final)
            if out_name == "snippets":
                np.save(cell_dir / "spike_times_snippets.npy", spikes["times"].to_numpy().flatten())
                snip = Snippet_Params(cell_idx=CELL, recording=recording.name, output_folder=cell_dir,
                                      output_name="snippets", max_spikes_nr=MAX_SPIKES, cut_half=CUT_HALF,
                                      border_size=BORDER_SIZE, chunk_len=CHUNK_LEN, random_control=False)
                with open(cell_dir / "params.json", "w") as f:
                    f.write(Cell_Params(cell_idx=CELL, recording=recording.name, output_folder=cell_dir,
                                        noise_params=noise_params, snippet_params=snip).model_dump_json(indent=4))
            else:
                with open(cell_dir / f"params_{out_name}.json", "w") as f:
                    json.dump(dict(cell_idx=CELL, n_spikes=int(len(idxs)), mode="shifted", seed=0, **extra,
                                   location_xy=LOCATION, cut_half=CUT_HALF, noise_file=str(noise_params.noise_file),
                                   source="laura_scripts/SNMF/snippets_cell58_03_12.py"), f, indent=4)
            print(f"   wrote {final}", flush=True)


if __name__ == "__main__":
    main()
