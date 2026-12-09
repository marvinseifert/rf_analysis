"""
run_sta.py - rf_torch STAs for one noise stimulus (Linux copy of rf_torch/rf_torch/main_sta_LS.py, 2 Dec 2026).

Same computation as main_sta_LS.py ("not merging repeats" branch: all triggers, times_relative), with:
  - settings as command-line arguments instead of edited constants (Windows paths in the original),
  - `import hdf5plugin` (the Nov 2026 noise files are compressed with a plugin filter),
  - restartable: cells that already have kernel.npy are skipped,
  - optional --cells / --output-folder for testing on a few cells.

STA folder = <project_root>/<noise_stim_name>_idx_<index> (what RF_pipeline add_channel looks for when
noise_stim_name = the overview's stimulus name).

    python run_sta.py --root /mnt/mea_nas/Laura/zebrafish_02_12_2026/Phase_00 --index 10 \
        --name A_4px_15Hz_20mins_shuffle_x4 \
        --noise-file /mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026/A_4px_15Hz_20mins_shuffle_x4.h5
"""
import argparse
import time
from pathlib import Path

import einops
import h5py
import hdf5plugin  # noqa: F401  (registers the compression filter)
import numpy as np
import tqdm
from polarspike import Overview
from rf_torch import sta_gpu
from rf_torch.parameters import Noise_Params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--index", required=True, type=int)
    ap.add_argument("--name", required=True)
    ap.add_argument("--noise-file", required=True, type=Path)
    ap.add_argument("--stim-repeats", type=int, default=1)
    ap.add_argument("--trigger-per-repeat", type=int, default=18000)
    ap.add_argument("--sample-freq", type=float, default=20000)
    ap.add_argument("--pixel-size", type=float, default=2.0, help="µm per projector pixel")
    ap.add_argument("--cells", type=int, nargs="*", help="only these cells (testing)")
    ap.add_argument("--output-folder", type=Path, help="override output folder (testing)")
    args = ap.parse_args()

    params = Noise_Params(
        noise_path=args.noise_file.parent,
        noise_file=args.noise_file,
        project_root=args.root,
        noise_stim_index=args.index,
        noise_stim_name=args.name,
        noise_pixel_size=args.pixel_size,
        total_sta_len=100,   # frames of target_ms (100 x 10 ms = 1 s)
        post_spike_len=20,   # of which after the spike
        noise_key="Noise",
        sample_freq=args.sample_freq,
        stim_repeats=args.stim_repeats,
        trigger_per_repeat=args.trigger_per_repeat,
        target_ms=10,
        x_len=0,
        y_len=0,
        output_folder=args.output_folder,
    )
    params["output_folder"].mkdir(exist_ok=True, parents=True)
    with h5py.File(params["noise_file"], "r") as f:
        noise_shape = f[params["noise_key"]].shape
    setattr(params, "x_len", noise_shape[2])
    setattr(params, "y_len", noise_shape[1])
    params.save_json()
    print(f"noise shape (t, y, x) {noise_shape}; output {params['output_folder']}", flush=True)

    recording = Overview.Recording.load(params["project_root"] / "overview")
    stim_df = recording.dataframes["stimulus_df"].query("stimulus_index == @args.index")
    if stim_df["stimulus_name"].values[0].strip() != args.name.strip():
        raise SystemExit(f"Stimulus {args.index} in the overview is "
                         f"'{stim_df['stimulus_name'].values[0]}', not '{args.name}'")
    triggers = stim_df["trigger_fr_relative"].to_numpy()[0]
    expected = noise_shape[0] * args.stim_repeats + 1
    if len(triggers) != expected:
        raise SystemExit(f"{len(triggers)} trigger entries, expected {expected} "
                         f"({noise_shape[0]} frames x {args.stim_repeats} repeats + 1)")

    noise_analysis = recording.dataframes["spikes_df"].query("stimulus_index == @args.index")
    cells = noise_analysis["cell_index"].unique()
    if args.cells:
        cells = [c for c in cells if c in set(args.cells)]

    print(f"Loading stimulus {params['noise_file']}", flush=True)
    t0 = time.time()
    with h5py.File(params["noise_file"], "r") as h5file:
        stim = h5file[params["noise_key"]][()]
    stim = einops.rearrange(stim, "t h w -> h w t")
    stim = (stim == 255).astype(np.uint8)
    print(f"stimulus loaded in {time.time() - t0:.0f} s", flush=True)

    kernel_data_gpu = sta_gpu.initialize_kernel_data(
        stim, triggers, params["downsample"], params["stim_repeats"])

    n_done = n_skip = 0
    for cell in tqdm.tqdm(cells, desc=f"STA {args.name}", mininterval=60):
        cell_dir = params["output_folder"] / f"cell_{int(cell)}"
        if (cell_dir / "kernel.npy").exists():
            n_skip += 1
            continue
        spikes = recording.get_spikes_triggered(
            [{"stimulus_index": args.index, "cell_index": int(cell)}], time="frames", pandas=False)
        if len(spikes) == 0:
            continue
        spike_idxs = np.sort(spikes["times_relative"].to_numpy())
        cell_dir.mkdir(exist_ok=True)
        kernel = sta_gpu.compute_kernel(
            kernel_data_gpu, spike_idxs, params["total_sta_len"], params["post_spike_len"])
        tmp = cell_dir / "kernel.tmp.npy"
        np.save(tmp, kernel)
        tmp.rename(cell_dir / "kernel.npy")  # only complete kernels count as done
        n_done += 1
    print(f"DONE {args.name}: {n_done} new kernels, {n_skip} already there", flush=True)


if __name__ == "__main__":
    main()
