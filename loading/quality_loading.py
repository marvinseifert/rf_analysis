import numpy as np
from pathlib import Path
from location.locate import locate_across_channels


def load_quality_data(recording_config, threshold):
    channel_roots = [
        channel["root_path"] for channel in recording_config.channel_configs.values()
    ]
    nr_cells = np.max(recording_config.overview.spikes_df["cell_index"]) + 1
    nr_channels = recording_config.nr_channels

    # 2. Locate cells across channels
    # This is done by taking the weighted average of the positions of the cells in each individual channel,
    # with the weights being the quality metrics of the cells in each channel.
    cell_qualities, positions = locate_across_channels(
        channel_roots,
        threshold=threshold,
        channel_names=recording_config.channel_names,
        channel_configs=recording_config.channel_configs,
    )

    # 3. Reshape Quality Data (Must be 2D: N_cells,  N_channels)
    quality_data = (
        cell_qualities.sel(metrics="quality")
        .to_numpy()  # This is likely 2D already (channel x cell_index) from xarray/polars
        .flatten("F")  # This flattens it 1D, Fortran-style (channel repeats first)
        .reshape(nr_cells, nr_channels, order="C")
        # ^^^^^ IMPORTANT: Reshape to (N_cells, N_channels), using C-order
        # because the flattened F-order data naturally arranges itself that way when reshaping to (N_cells, N_channels)
    )

    # 4. Create STA paths array which is ( N_cells, N_channels)
    sta_paths_1d = np.array(
        [
            str(
                Path(channel_roots[channel].parts[-1])
                / f"cell_{cell_idx}"
                / "kernel.npy"
            )
            for cell_idx in cell_qualities["cell_index"].values
            for channel in range(nr_channels)
        ]
    )
    sta_paths_2d = sta_paths_1d.reshape(nr_cells, nr_channels)
    return cell_qualities, positions, quality_data, sta_paths_2d
