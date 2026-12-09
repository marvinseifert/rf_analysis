"""
reduce_all.py — v2 (fixed) version, the default since 18/11/2026.
The original v1 file is kept in legacy/combined_analysis/reduce_all.py.
Writes noise_data_v2.nc; the original noise_data.nc is never written.

Changes from v1:
  1. sta_2d_cov_collapse: RF maps (cm_most_important, rms) are pasted into the
     final (y, x) grid with y indices on y and x indices on x. reduce_all.py swapped
     them, so every stored map had x and y exchanged relative to the stimulus,
     kernel.npy and dataset["positions"]. Now everything in noise_data.nc is in
     STIMULUS coordinates (numpy 'upper': x = column, y = row, +y down).
  2. fill_defaults: store shape matches its (x, y) labels (only matters for
     non-square cut sizes).
  3. circular_reduction: polar radius sampled in 1-px steps from 0 to half the cut,
     so center/surround/in_out outlines are in true µm (were 1.41x too large).
     Polar centre/reshape use the (y, x) storage order.
  4. Uses loading/load_sta.py (v2) (cutout variance map labelled with its real
     (x, y) order).
Use with stats/summary.py (v2) (RF areas no longer multiplied by pixel_size²).
"""
from __future__ import annotations

from itertools import product

import json
import einops
import numpy as np
import xarray as xr
from tqdm import tqdm

from dim_reduction.circular_reduction import polar_transform
from loading.load_sta import load_and_realign_center
from location.locate import locate_across_channels
from location.x_array import x_y_and_scale
from organize.decorators import depends_on
import matplotlib.pyplot as plt
from location.locate import px_int_to_um
from dim_reduction.rms_error import calculate_rms
from dim_reduction.covariance import calculate_covariance
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator

# Written to noise_data.nc attrs by the v2 pipeline / conversion. Means: rms and
# cm_most_important are stored (y, x) in stimulus coordinates (x = column, y = row,
# +y down), the same frame as kernel.npy, quality.nc and dataset["positions"].
RF_MAP_FRAME = "stimulus_v2"


def plot_sanity_fig(
    subset: xr.DataArray,
    c_x: int,
    c_y: int,
    channel: str,
    recording_config: "Recording_Config",
    collapse_2d_config: "Collapse_2d_Config",
):
    fig, ax = plt.subplots(figsize=(10, 10))
    ishow = subset.var("time").plot.imshow(
        ax=ax,
        cmap="gray",
        x="x",
        y="y",
        cbar_kwargs={"shrink": 0.5},
    )
    ax.set_aspect("equal")
    ax.set_title("Sanity plot subset")
    c_x_um, c_y_um = px_int_to_um(
        c_x,
        c_y,
        recording_config.channel_configs[channel].pixel_size,
        collapse_2d_config.extended_cut_size_px[channel],
    )
    ax.scatter(
        c_x_um,
        c_y_um,
        color="red",
        marker="x",
    )
    fig.show()


def interpolate_sta_timecourse(
    array, min_time_old, max_time_old, min_time_new, max_time_new, new_time_bins
):
    """
    Interpolates a 1D array from old time coordinates to new time coordinates.
    """
    # Calculate size using round to avoid floating point truncation errors (e.g. 9.99->9)
    expected_size = int(np.round((max_time_new - min_time_new) / new_time_bins)) + 1

    # Check if interpolation is strictly necessary
    if (
        min_time_old == min_time_new
        and max_time_old == max_time_new
        and array.shape[0] == expected_size
    ):
        return array

    # Create time vectors
    old_time = np.linspace(min_time_old, max_time_old, array.shape[0])
    new_time = np.linspace(min_time_new, max_time_new, expected_size)

    # Use numpy's native 1D interpolation (faster and handles boundaries gracefully)
    # left=0, right=0 handles values outside the old time range (padding with zeros)
    new_array = np.interp(new_time, old_time, array, left=0, right=0)

    return new_array


def interpolate_2d_results(array, old_x_len, old_y_len, new_x_len, new_y_len):
    """
    Interpolates a 2D array from old coordinates to new coordinates using bilinear interpolation.

    Parameters
    ----------
    array : np.ndarray
        The 2D array to be interpolated.
    old_x_len : int
        The length of the original x-dimension.
    old_y_len : int
        The length of the original y-dimension.
    new_x_len : int
        The length of the new x-dimension.
    new_y_len : int
        The length of the new y-dimension.

    Returns
    -------
    np.ndarray
        The interpolated 2D array.
    """
    if old_x_len == new_x_len and old_y_len == new_y_len:
        return array  # No interpolation needed
    else:
        old_x = np.linspace(0, 1, old_x_len)
        old_y = np.linspace(0, 1, old_y_len)
        new_x = np.linspace(0, 1, new_x_len)
        new_y = np.linspace(0, 1, new_y_len)
        interp_obj = RegularGridInterpolator(
            (old_y, old_x), array, method="nearest", bounds_error=False, fill_value=0
        )
        new_y_grid, new_x_grid = np.meshgrid(new_y, new_x, indexing="ij")
        points = np.column_stack([new_y_grid.ravel(), new_x_grid.ravel()])
        new_array = interp_obj(points).reshape(new_y_len, new_x_len)
        return new_array


def interpolate_pixel_space(array, x_num, y_num):
    """
    Interpolates x/y coordinates and returns a list of (x, y) pairs
    corresponding to a flattened 2D image (Row-Major/C-style).
    """

    resampled = array.interp(
        x=np.linspace(array.x[0], array.x[-1], x_num),
        y=np.linspace(array.y[0], array.y[-1], y_num),
    )
    return resampled


def fill_defaults(  # noqa: F821  # noqa: F821
    recording_config: "Recording_Config", collapse_2d_config: "Collapse_2d_Config"
) -> tuple(
    xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, np.ndarray, np.ndarray
):
    """
    This function pre-fills the stores with default values (zeros) for all cells and channels based
    on the information from the recording and collapse configurations.

    Parameters
    ----------
    recording_config : Recording_Config
        The recording configuration containing details about the recording setup.
    collapse_2d_config : Collapse_2d_Config
        The collapse 2D configuration containing details about the cut sizes.
    Returns
    -------
    tuple(np.ndarray, np.ndarray, np.ndarray, np.ndarray)
        A tuple containing:
        - cm_most_important_store: An array to store the most important covariance matrices.
        - sta_single_store: An array to store single pixel STA time courses.
        - rms_store: An array to store RMS values.
        - cell_sta_coordinates: An array to store STA coordinates for each cell and channel.
        - differing_channels_space: A boolean array indicating channels with differing pixel sizes.
        - differing_channels_time: A boolean array indicating channels with differing time resolutions.

    """
    nr_cells = np.max(recording_config.overview.spikes_df["cell_index"]) + 1
    nr_channels = recording_config.nr_channels
    pixel_sizes = [
        recording_config.channel_configs[channel].pixel_size
        for channel in recording_config.channel_names
    ]
    dts = [
        recording_config.channel_configs[channel].dt_ms
        for channel in recording_config.channel_names
    ]
    cell_indices = np.arange(nr_cells)
    if not all(np.array(pixel_sizes) == pixel_sizes[0]):
        # Interpolation needed
        # find which channels have different pixel sizes compared to the smallest one
        differing_channels_space = np.asarray(pixel_sizes) != min(pixel_sizes)
        print(
            f"Channels with differing pixel sizes: {np.asarray(recording_config.channel_names)[differing_channels_space]}"
        )
        common_pixel_size = min(pixel_sizes)
        print(f"Interpolating to common pixel size, pixel size: {common_pixel_size} um")
        # define common size by using the size from one of the channels with the smallest pixel size
        reference_channel = np.where(np.array(pixel_sizes) == common_pixel_size)[0][0]
        common_image_size = collapse_2d_config.cut_size_px[
            recording_config.channel_names[reference_channel]
        ]
    else:
        common_image_size = collapse_2d_config.cut_size_px[
            recording_config.channel_names[0]
        ]
        differing_channels_space = np.array([False] * nr_channels)
    # Pre-fill stores
    cm_most_important_store = xr.DataArray(
        np.zeros(
            (
                nr_cells,
                nr_channels,
                common_image_size.loc["x"].item(),
                common_image_size.loc["y"].item(),
            ),
            dtype=np.float32,
        ),
        dims=["cell_index", "channel", "x", "y"],
        coords={
            "cell_index": cell_indices,
            "channel": recording_config.channel_names,
            "x": np.arange(common_image_size.loc["x"].item()),
            "y": np.arange(common_image_size.loc["y"].item()),
        },
    )
    rms_store = xr.full_like(cm_most_important_store, 0)
    positions_placeholder = np.empty((nr_cells, nr_channels), dtype=object)

    if not all(np.array(dts) == dts[0]):
        # This can be done very simply by taking the min time, max time and calculating the number of bins
        common_dt = min(dts)
        print(
            f"Channels with differing time resolutions, interpolating to dt: {common_dt} ms"
        )
        differing_channels_time = np.asarray(dts) != common_dt
    else:
        common_dt = dts[0]
        differing_channels_time = np.array([False] * nr_channels)
    min_time = (
        -np.min(
            [
                total_sta_len - post_spike_bins
                for total_sta_len, post_spike_bins in zip(
                    [
                        recording_config.channel_configs[channel].total_sta_len
                        for channel in recording_config.channel_names
                    ],
                    [
                        recording_config.channel_configs[channel].post_spike_bins
                        for channel in recording_config.channel_names
                    ],
                )
            ]
        )
        * common_dt
    )
    max_time = (
        np.max(
            [
                post_spike_bins
                for post_spike_bins in [
                    recording_config.channel_configs[channel].post_spike_bins
                    for channel in recording_config.channel_names
                ]
            ]
        )
        * common_dt
    )
    common_time_frame = np.arange(
        min_time,
        max_time,
        common_dt,
    )
    sta_single_store = xr.DataArray(
        np.zeros((nr_cells, nr_channels, common_time_frame.shape[0]), dtype=np.float32),
        dims=["cell_index", "channel", "time"],
        coords={
            "cell_index": cell_indices,
            "channel": recording_config.channel_names,
            "time": common_time_frame,
        },
    )

    return (
        cm_most_important_store,
        sta_single_store,
        rms_store,
        positions_placeholder,
        differing_channels_space,
        differing_channels_time,
    )


@depends_on("calculate_rf_quality")
def sta_2d_cov_collapse(
    recording_config: "Recording_Config",
    collapse_2d_config: "Collapse_2d_Config",
    analysis_folder: str,
) -> None:
    """
    Perform STA 2D covariance collapse across multiple channels and save the results.
    Parameters
    ----------
    recording_config : Recording_Config
        The recording configuration containing details about the recording setup.
    collapse_2d_config : Collapse_2d_Config
        The collapse 2D configuration containing details about the cut sizes and thresholds.
    analysis_folder : str
        The folder where analysis results will be saved.
    Returns
    -------
    None (saves results to disk)
    """

    # 1. Extract some general parameters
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
        threshold=collapse_2d_config.threshold,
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

    # 5. Create empty xarray Dataset
    ds = xr.Dataset(
        data_vars={
            "quality": (("cell_index", "channel"), quality_data),
            "positions": (
                ("cell_index", "pos_dim", "channel"),
                einops.rearrange(
                    positions.to_numpy(),
                    "channel cells positions -> cells positions channel",
                ),
            ),
            "sta_path": (("cell_index", "channel"), sta_paths_2d),
        },
        coords={
            "cell_index": cell_qualities["cell_index"].values,
            "channel": recording_config.channel_names,
            "pos_dim": ["x", "y"],
        },
    )
    # save as netcdf file with compression
    ds.to_netcdf(
        recording_config.root_path
        / recording_config.output_folder
        / analysis_folder
        / "noise_data_v2.nc",
        engine="netcdf4",
        # encoding={var: {"zlib": True, "complevel": 9} for var in ds.data_vars},
    )
    # 6. Define default output values (zeros) for all variables to be calculated in the loop
    (
        cm_most_important_store,
        sta_single_store,
        rms_store,
        positions_placeholder,
        differing_channels_space,
        differing_channels_time,
    ) = fill_defaults(recording_config, collapse_2d_config)
    common_shape_x = cm_most_important_store.coords["x"].max().item() + 1
    common_shape_y = cm_most_important_store.coords["y"].max().item() + 1
    plot_trigger = 0  # This is a switch to only plot the first cell for sanity check
    # 7. Loop over all cells and channels to calculate covariance matrices
    for cell_pos, cell_idx in tqdm(
        enumerate(ds["cell_index"].to_numpy()),
        total=ds.sizes["cell_index"],
        desc="Calculating covariance matrices",
    ):
        # Loop over channels
        for channel_index, channel in enumerate(recording_config.channel_names):
            channel_data = ds.sel(cell_index=cell_idx, channel=channel)
            # Skip low quality cells
            if np.isnan(channel_data["quality"].item()):
                continue
            if channel_data["quality"].item() < collapse_2d_config.threshold:
                continue

            result = load_and_realign_center(
                recording_config,
                collapse_2d_config,
                cell_idx,
                channel,
                positions.sel(cell_index=cell_idx, channel=channel),
            )
            # The function will return None if the cell could not be loaded or aligned
            if result is None:
                continue
            subset, c_x, c_y, var_coordinates = result
            positions_placeholder[cell_pos, channel_index] = interpolate_pixel_space(
                var_coordinates,
                common_shape_x,
                common_shape_y,
            )
            # update positions
            positions.loc[dict(cell_index=cell_idx, channel=channel)] = xr.DataArray(
                data=np.array([c_x, c_y]),
                dims=["metrics"],
                coords={"metrics": ["center_x", "center_y"]},
            )
            if plot_trigger == 0:
                # Sanity plot for the first cell only
                plot_trigger = 1
                plot_sanity_fig(
                    subset, c_x, c_y, channel, recording_config, collapse_2d_config
                )

            # Now that the data are loaded, we can calculate RMS and covariance map
            # 8. Calculate RMS
            # Pooled channels (combined_analysis/pool_sta_channels.py, 6 Dec 2026): the kernel is
            # the sum over several noise sets, so use the summed spike count of those sets
            # (listed in pooling_info.json). Normal channels: index from the folder name.
            pooling_info = (
                recording_config.channel_configs[channel].root_path / "pooling_info.json"
            )
            if pooling_info.exists():
                stimulus_ids = [
                    int(s["noise_stim_index"])
                    for s in json.loads(pooling_info.read_text())["sets"]
                ]
            else:
                stimulus_ids = [
                    int(Path(channel_data["sta_path"].item()).parts[-3].split("_")[-1])
                ]
            nr_of_spikes = recording_config.overview.spikes_df.query(
                f"stimulus_index in {stimulus_ids} & cell_index=={cell_idx}"
            )["nr_of_spikes"].sum()
            # Colour-sequence / pooled channels: the kernel holds only the spikes used for this colour
            # (spike_counts.npy written by the colour-sequence STA / pool_sta_channels.py), so normalise by those.
            # Before 9 Dec 2026 all spikes of the stimulus were used here (03/12/2026 colour data affected; fixed
            # copies: noise_data_v2_spikefix.nc). Old version: legacy/combined_analysis/reduce_all_before_colour_spike_fix_2026_12_09.py
            spike_counts_file = (
                recording_config.channel_configs[channel].root_path / "spike_counts.npy"
            )
            if spike_counts_file.exists():
                colour_counts = dict(np.load(spike_counts_file))
                if colour_counts.get(cell_idx, 0) > 0:
                    nr_of_spikes = colour_counts[cell_idx]
            sta_per_spike_raw, rms = calculate_rms(subset, nr_of_spikes)
            # Interpolate covariance map if needed, will return same data if no interpolation needed
            rms_store.loc[cell_idx, channel] = interpolate_2d_results(
                rms.values.astype(np.float32, copy=False),
                rms.sizes["y"],
                rms.sizes["x"],
                rms_store.loc[cell_idx, channel].sizes["y"],
                rms_store.loc[cell_idx, channel].sizes["x"],
            )
            time_bins, h, w = sta_per_spike_raw.shape

            # 9. Reshape data for SVD
            flat = sta_per_spike_raw.values.reshape(time_bins, h * w).astype(
                np.float32, copy=False
            )
            results = calculate_covariance(
                flat - flat.mean(axis=0, keepdims=True), time_bins
            )
            if results is None:
                print(
                    f"SVD failed, could not calculate covariance map for cell {cell_idx}."
                )
                continue
            cov_with_most, most_idx = results
            cov_with_most = np.reshape(
                cov_with_most,
                (
                    h,
                    w,
                ),
            )
            # Interpolate covariance map if needed, will return same data if no interpolation needed
            cm_most_important_store.loc[cell_idx, channel] = interpolate_2d_results(
                cov_with_most,
                h,
                w,
                cm_most_important_store.loc[cell_idx, channel].sizes["y"],
                cm_most_important_store.loc[cell_idx, channel].sizes["x"],
            )
            # Store STA time course of the selected pixel
            pix_y, pix_x = divmod(most_idx, w)
            sta_single_store.loc[cell_idx, channel] = interpolate_sta_timecourse(
                (sta_per_spike_raw[:, pix_y, pix_x] + 0.5).values,
                sta_per_spike_raw[:, pix_y, pix_x].time.values[0],
                sta_per_spike_raw[:, pix_y, pix_x].time.values[-1],
                sta_single_store.loc[cell_idx, channel].time.values[0],
                sta_single_store.loc[cell_idx, channel].time.values[-1],
                abs(
                    sta_single_store.loc[cell_idx, channel].time.values[0]
                    - sta_single_store.loc[cell_idx, channel].time.values[1]
                ),
            )

    # Data reshaping for optimap storing.
    # If the data are from noise with different pixel sizes, we need to interpolate them to the same coordinate system.
    # For example, if we have one noise at size 4 um per pixel and another at 8 um per pixel,
    # we need to interpolate the 8 um data to 4 um per pixel. We can do this using xarray's interpolation functions.
    # First, test if interpolation is needed, if not we can skip this step.

    # Calculate the size in um of the complete sta image. All cutouts from all channels will fit in this space.
    reference_channel = np.asarray(recording_config.channel_names)[
        ~differing_channels_space
    ][0]
    common_pixel_size = recording_config.channel_configs[reference_channel].pixel_size
    max_y_size_um = max(
        (
            recording_config.channel_configs[channel]["image_shape"].loc["y"].item()
            + collapse_2d_config.border_buffer_px[channel].loc["y"].item() * 2
        )  # both sides)
        * common_pixel_size
        for channel in recording_config.channel_names
    )
    max_x_size_um = max(
        (
            recording_config.channel_configs[channel]["image_shape"].loc["x"].item()
            + collapse_2d_config.border_buffer_px[channel].loc["x"].item() * 2
        )  # both sides)
        * common_pixel_size
        for channel in recording_config.channel_names
    )
    max_y_size_px = int(np.ceil(max_y_size_um / common_pixel_size))
    max_x_size_px = int(np.ceil(max_x_size_um / common_pixel_size))

    pixel_space = x_y_and_scale(max_x_size_px, max_y_size_px)

    # map common coordinates
    y_coords_px = np.arange(0, max_y_size_px)
    x_coords_px = np.arange(0, max_x_size_px)
    y_coords_um = (y_coords_px - max_y_size_px / 2) * common_pixel_size
    x_coords_um = (x_coords_px - max_x_size_px / 2) * common_pixel_size

    nr_cells = ds.sizes["cell_index"]
    nr_channels = ds.sizes["channel"]

    cm_final_array = np.full(
        (nr_cells, nr_channels, max_y_size_px, max_x_size_px), np.nan, dtype=np.float32
    )

    rms_final = np.full_like(cm_final_array, np.nan, dtype=np.float32)
    # Prepare the final (N_cells, N_channels, Max_Time) array
    sta_final_array = np.full(
        (nr_cells, nr_channels, sta_single_store.shape[2]), np.nan, dtype=np.float32
    )

    # Store the cell coordinates for each cell and channel

    store_idx = 0
    for cell_idx in range(nr_cells):
        for channel_idx in range(nr_channels):
            coords = positions_placeholder[cell_idx][channel_idx]
            if np.all(coords == None):
                store_idx += 1
                continue
            y_indices = np.clip(
                np.searchsorted(y_coords_um, coords["y"].values), 0, max_y_size_px - 1
            )
            x_indices = np.clip(
                np.searchsorted(x_coords_um, coords["x"].values), 0, max_x_size_px - 1
            )

            # Ensure indices are unique and maintain the correct shape
            if len(np.unique(y_indices)) != len(y_indices) or len(
                np.unique(x_indices)
            ) != len(x_indices):
                # Use nearest neighbor assignment instead
                y_indices = np.arange(len(coords["y"].values)) + y_indices[0]
                x_indices = np.arange(len(coords["x"].values)) + x_indices[0]
                y_indices = np.clip(y_indices, 0, max_y_size_px - 1)
                x_indices = np.clip(x_indices, 0, max_x_size_px - 1)

            # create meshgrid for indexing
            y_grid, x_grid = np.ix_(y_indices, x_indices)
            # ORIENTATION [DATA FIX] Place the cm_data at the correct coordinates.
            # The final arrays are (cell, channel, y, x): y indices go on the y axis,
            # x indices on the x axis. (Before 2026-11-18 these were swapped, which
            # stored every map with x and y exchanged relative to the stimulus,
            # kernel.npy and dataset["positions"].)
            cm_final_array[
                cell_idx,
                channel_idx,
                y_grid,
                x_grid,
            ] = (
                cm_most_important_store[cell_idx, channel_idx, :, :]
                .transpose("y", "x")
                .values
            )
            rms_final[
                cell_idx,
                channel_idx,
                y_grid,
                x_grid,
            ] = (
                rms_store[cell_idx, channel_idx, :, :].transpose("y", "x").values
            )
            # Place the sta time course at the correct time indices
            sta_final_array[cell_idx, channel_idx, :] = sta_single_store[
                cell_idx, channel_idx, :
            ]
            store_idx += 1

    # Add new dimensions and variables to the dataset
    ds = ds.assign_coords(
        y=y_coords_um,
        x=x_coords_um,
        time_max=sta_single_store.coords["time"].values.astype(np.float32, copy=False),
    )

    # Note: These coordinates are not fully correct, as they don't map to physical units
    # for the entire padded space. They are placeholders for NetCDF structure.
    # The actual physical coordinates should be stored as separate data variables if needed.

    # Add the padded arrays to the dataset
    ds["cm_most_important"] = (
        ("cell_index", "channel", "y", "x"),
        cm_final_array,
    )
    ds["rms"] = (("cell_index", "channel", "y", "x"), rms_final)
    ds["sta_single_pixel"] = (
        ("cell_index", "channel", "time_max"),
        sta_final_array,
    )

    # v2: mark the coordinate frame so downstream code can check it.
    ds.attrs["rf_map_frame"] = RF_MAP_FRAME

    print("Finished, saving dataset.")

    # Save the updated dataset
    ds.to_netcdf(
        recording_config.root_path
        / recording_config.output_folder
        / analysis_folder
        / "noise_data_v2.nc",
        engine="netcdf4",
        # encoding={var: {"zlib": True, "complevel": 9} for var in ds.data_vars},
    )


def compute_circular_outlines(
    ds: xr.Dataset,
    channel_names: list[str],
    threshold: float,
    x_cut_size: int,
    y_cut_size: int,
    degree_bins: int,
    min_pixel_size: float,
) -> xr.Dataset:
    """
    Polar outlines of every cell's cm_most_important map (v2).

    Pure calculation (no configs, no file I/O), used by the pipeline task below and
    by combined_analysis/convert_noise_data_v2.py. Maps must be in stimulus
    coordinates, stored (y, x). Adds center/surround/in_out outlines (µm) and the
    placeholder center/surround std to ds and returns it.
    """
    n_cells, n_channels = ds.sizes["cell_index"], ds.sizes["channel"]
    center_outline_store = xr.DataArray(
        np.zeros((n_cells, int(360 / degree_bins), n_channels)),
        dims=["cell_index", "degree", "channel"],
        coords={
            "cell_index": ds.cell_index.values,
            "degree": np.arange(0, 360, degree_bins),
            "channel": ds.channel.values,
        },
    )
    surround_outline_store = xr.full_like(center_outline_store, 0)
    # Sample the polar transform in 1-pixel radius steps, from the centre to the
    # edge of the cutout (0 .. half cut size). The old code spread
    # max_radius_px (~cut*sqrt(2)/2) bins over only half the cut, so each bin was
    # ~0.71 px but was converted to µm as if it were 1 px -> radii 1.41x and
    # areas ~2x too large.
    max_radius = min(x_cut_size, y_cut_size) // 2 + 1
    in_out_outline_store = xr.DataArray(
        np.zeros((n_cells, max_radius, n_channels)),
        dims=["cell_index", "radius", "channel"],
        coords={
            "cell_index": ds.cell_index.values,
            "radius": np.arange(0, max_radius),
            "channel": ds.channel.values,
        },
    )
    std_template = xr.DataArray(
        np.zeros((n_cells, n_channels)),
        dims=["cell_index", "channel"],
        coords={"cell_index": ds.cell_index.values, "channel": ds.channel.values},
    )
    # polar_transform unpacks center as (row, column) = (y, x)
    center = (y_cut_size // 2, x_cut_size // 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        for cell_index in ds.cell_index.values:
            for channel in channel_names:
                cell = ds.sel(cell_index=cell_index, channel=channel)
                quality = cell.quality.item()
                if np.isnan(quality) or quality < threshold:  # skip low quality
                    continue
                cm = cell.cm_most_important.values
                cm_unpadded = cm[~np.isnan(cm)]
                try:
                    polar_cm = polar_transform(
                        cm_unpadded.reshape(y_cut_size, x_cut_size),  # stored (y, x)
                        center,
                        max_radius=max_radius,
                    )
                except ValueError:
                    print(f"Shape mismatch for cell {cell_index}, {channel}; skipped.")
                    continue
                entries = np.asarray(
                    [
                        np.mean(polar_cm[deg_step : deg_step + degree_bins, :], axis=0)
                        for deg_step in range(0, 360, degree_bins)
                    ]
                )
                entries_pos = np.clip(entries, 0, None)
                entries_mean = (
                    np.mean(entries_pos / np.max(entries_pos), axis=1)
                    * entries_pos.shape[1]
                )
                entries_neg = np.clip(entries, None, 0)
                entries_mean_neg = (
                    np.mean(entries_neg / np.min(entries_neg), axis=1)
                    * entries_neg.shape[1]
                )
                entries_mean[np.isnan(entries_mean)] = 0
                entries_mean_neg[np.isnan(entries_mean_neg)] = 0

                where = dict(cell_index=cell_index, channel=channel)
                center_outline_store.loc[where] = entries_mean
                surround_outline_store.loc[where] = entries_mean_neg
                in_out_outline_store.loc[where] = np.mean(entries, axis=0)

    ds["center_outline_um"] = center_outline_store * min_pixel_size
    ds["surround_outline_um"] = surround_outline_store * min_pixel_size
    ds["in_out_outline_um"] = in_out_outline_store.assign_coords(
        radius=in_out_outline_store.radius.values * min_pixel_size
    )
    ds["center_std"] = std_template.copy()
    ds["surround_std"] = std_template.copy()
    return ds


@depends_on("calculate_rf_quality")
@depends_on("sta_2d_cov_collapse")
def circular_reduction(
    recording_config: "Recording_Config",
    collapse_2d_config: "Collapse_2d_Config",
    circular_reduction_config: "Circular_Reduction_Config",
    analysis_folder: str,
):
    path = (
        recording_config.root_path
        / recording_config.output_folder
        / analysis_folder
        / "noise_data_v2.nc"
    )
    ds = xr.load_dataset(path)
    ds = compute_circular_outlines(
        ds,
        channel_names=recording_config.channel_names,
        threshold=collapse_2d_config.threshold,
        x_cut_size=int(
            max(size.loc["x"].item() for size in collapse_2d_config.cut_size_px.values())
        ),
        y_cut_size=int(
            max(size.loc["y"].item() for size in collapse_2d_config.cut_size_px.values())
        ),
        degree_bins=circular_reduction_config.degree_bins,
        min_pixel_size=min(
            recording_config.channel_configs[channel].pixel_size
            for channel in recording_config.channel_configs
        ),
    )
    print("Finished circular reduction, saving dataset.")
    ds.to_netcdf(path, engine="netcdf4")
