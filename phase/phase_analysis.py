from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_erosion, gaussian_filter
from tqdm import tqdm

import phase.pca as pp
from loading.load_sta import load_and_realign_center
from loading.quality_loading import load_quality_data
from organize.dataset_io import load_dataset_netcdf, save_dataset_netcdf
from organize.decorators import depends_on

if TYPE_CHECKING:
    # Imported only for type checking / linting. A runtime import would be circular,
    # because organize.configs imports this module to register calc_phase_stats.
    # The pipeline resolves these string annotations against organize.configs globals
    # (where the classes are defined) in Analysis_Pipeline.schedule().
    from organize.configs import (
        Collapse_2d_Config,
        Phase_Analysis_Config,
        Recording_Config,
    )


def smooth_complex_map(complex_map: np.ndarray, sigma: float) -> np.ndarray:
    """
    Smooth a complex spatial map by filtering its real and imaginary parts separately.

    Smoothing the complex representation (rather than the wrapped phase) avoids the
    discontinuity artefacts that arise when filtering angles directly.

    Parameters
    ----------
    complex_map : np.ndarray
        Complex-valued 2D spatial map.
    sigma : float
        Gaussian sigma in pixels. Values <= 0 disable smoothing.

    Returns
    -------
    np.ndarray
        Smoothed complex map of the same shape.
    """
    if sigma is None or sigma <= 0:
        return complex_map
    return gaussian_filter(complex_map.real, sigma=sigma) + 1j * gaussian_filter(
        complex_map.imag, sigma=sigma
    )


def complex_map_to_stimulus_grid(
    complex_map: np.ndarray,
    subset: xr.DataArray,
    grid_x: xr.DataArray,
    grid_y: xr.DataArray,
) -> np.ndarray:
    """
    Place a CPC spatial map onto the common stimulus-space (micrometre) grid.

    The complex map is defined on the cell's local cut-out, whose ``x``/``y``
    coordinates are already in micrometres relative to the stimulus centre (see
    :func:`location.locate.px_position_to_um`). Interpolating the real and imaginary
    parts separately onto the global ``grid_x``/``grid_y`` coordinates registers the
    map to the same physical grid used by ``cm_most_important``; pixels outside the
    cut-out become NaN.

    Parameters
    ----------
    complex_map : np.ndarray
        Complex CPC spatial map with shape ``(x, y)`` matching ``subset`` spatial dims.
    subset : xr.DataArray
        The realigned STA cut-out (dims ``time, x, y``) carrying micrometre coordinates.
    grid_x, grid_y : xr.DataArray
        Target micrometre coordinates of the global dataset grid (``ds.x`` / ``ds.y``).

    Returns
    -------
    np.ndarray
        Complex map on the ``(y, x)`` global grid, NaN-padded outside the cut-out.
    """
    complex_da = xr.DataArray(
        complex_map,
        dims=["x", "y"],
        coords={"x": subset.coords["x"], "y": subset.coords["y"]},
    )
    real_grid = complex_da.real.interp(x=grid_x, y=grid_y).transpose("y", "x")
    imag_grid = complex_da.imag.interp(x=grid_x, y=grid_y).transpose("y", "x")
    return real_grid.values + 1j * imag_grid.values


def reference_phase(complex_grid: np.ndarray) -> np.ndarray:
    """
    Express phase relative to the strongest pixel and wrap to ``(-pi, pi]``.

    Complex PCA fixes phase only up to a global rotation, so absolute phase is not
    comparable across cells. Anchoring to the highest-magnitude pixel (the RF centre)
    makes the relative spatial phase structure interpretable and comparable.

    Parameters
    ----------
    complex_grid : np.ndarray
        Complex spatial map (may contain NaNs outside the RF).

    Returns
    -------
    np.ndarray
        Referenced phase in radians, NaN where the input was NaN.
    """
    magnitudes = np.abs(complex_grid)
    if np.all(np.isnan(magnitudes)) or np.nanmax(magnitudes) == 0:
        return np.full(complex_grid.shape, np.nan, dtype=np.float32)
    ref_phase = np.angle(complex_grid.flat[np.nanargmax(magnitudes)])
    return np.angle(complex_grid * np.exp(-1j * ref_phase))


def phase_gradient_analysis(
    complex_grid: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    sigma_extent: float,
    n_samples: int,
    threshold_frac: float,
) -> dict:
    """
    Estimate the dominant phase-gradient ("direction of movement") of a complex RF map.

    The gradient is derived from the complex field ``z`` directly, avoiding 2D phase
    unwrapping: because ``Im(conj(z) * grad z) == |z|**2 * grad(phase)``, the per-pixel
    phase gradient is ``g = Im(conj(z) * grad z) / |z|**2``, and its magnitude-weighted
    resultant is

        ``G = sum Im(conj(z) * grad z) / sum |z|**2``  (rad/µm).

    To avoid forcing a single direction onto complex (e.g. centre-surround, multi-region)
    receptive fields, ``G`` and a **coherence** are computed only over the
    magnitude-significant subset (``|z| >= threshold_frac * max|z|``, eroded to drop the
    border). The coherence is the resultant-length ratio of the local gradient field,

        ``coherence = |sum g_i| / sum |g_i|``  in [0, 1],

    which is 1 for a single coherent travelling wave and ~0 when local gradients disagree
    (so the single ``G`` direction is meaningless). A profile line is sampled through the
    magnitude-weighted centroid along ``G``, spanning ``+/- sigma_extent * sigma``.

    Parameters
    ----------
    complex_grid : np.ndarray
        Complex CPC map on the ``(y, x)`` µm grid, NaN outside the RF.
    grid_x, grid_y : np.ndarray
        1D monotonic µm coordinates of the grid.
    sigma_extent : float
        Half-length of the profile line in units of the weighted spatial std.
    n_samples : int
        Number of samples along the profile line.
    threshold_frac : float
        Significance threshold for the gradient/coherence, as a fraction of the peak
        magnitude.

    Returns
    -------
    dict
        Scalars (``gradient_rad_per_um``, ``angle_deg``, ``coherence``, ``extent_um``),
        the 1D profile (``phase_profile``, ``magnitude_profile``, ``profile_distance``),
        and the ``endpoints`` ``[cx, cy, x_start, y_start, x_end, y_end]`` in µm.
    """
    nan_profile = np.full(n_samples, np.nan, dtype=np.float32)
    empty = {
        "gradient_rad_per_um": np.nan,
        "angle_deg": np.nan,
        "coherence": np.nan,
        "extent_um": np.nan,
        "phase_profile": nan_profile.copy(),
        "magnitude_profile": nan_profile.copy(),
        "profile_distance": nan_profile.copy(),
        "endpoints": np.full(6, np.nan, dtype=np.float32),
    }

    magnitude = np.abs(complex_grid)
    valid = np.isfinite(magnitude) & (magnitude > 0)
    if valid.sum() < 3:
        return empty

    x_grid, y_grid = np.meshgrid(grid_x, grid_y)  # (ny, nx)
    z = np.where(valid, complex_grid, 0.0)
    weights = np.abs(z) ** 2  # |z|**2 weights (cancel against the gradient identity)
    weight_sum = weights.sum()
    if weight_sum == 0:
        return empty

    # Magnitude-weighted centroid.
    cx = (weights * x_grid).sum() / weight_sum
    cy = (weights * y_grid).sum() / weight_sum

    # Gradient + coherence on the magnitude-significant subset only (eroded to drop the
    # NaN-filled border, whose artificial step would otherwise contaminate the estimate).
    grad_y, grad_x = np.gradient(z, grid_y, grid_x)
    significant = valid & (magnitude >= threshold_frac * np.nanmax(magnitude))
    interior = binary_erosion(significant)
    if interior.sum() < 3:
        return empty
    # Per-pixel phase-gradient vector field, x/y components (= |z|**2 * grad phase).
    grad_vec_x = np.imag(np.conj(z) * grad_x)[interior]
    grad_vec_y = np.imag(np.conj(z) * grad_y)[interior]
    interior_weight_sum = weights[interior].sum()
    gradient_x = grad_vec_x.sum() / interior_weight_sum
    gradient_y = grad_vec_y.sum() / interior_weight_sum
    gradient_mag = float(np.hypot(gradient_x, gradient_y))
    if gradient_mag == 0 or not np.isfinite(gradient_mag):
        return empty
    unit_x, unit_y = gradient_x / gradient_mag, gradient_y / gradient_mag
    angle_deg = float(np.degrees(np.arctan2(gradient_y, gradient_x)))

    # Coherence: resultant length / summed length of the local gradient vectors. The
    # |z|**2 weight cancels, so this is summed directly over the significant interior.
    resultant = np.hypot(grad_vec_x.sum(), grad_vec_y.sum())
    summed_length = np.hypot(grad_vec_x, grad_vec_y).sum()
    coherence = float(resultant / summed_length) if summed_length > 0 else np.nan

    # Magnitude-weighted spatial std projected onto the gradient axis -> profile length.
    projection = (x_grid - cx) * unit_x + (y_grid - cy) * unit_y
    sigma = float(np.sqrt((weights * projection**2).sum() / weight_sum))
    if sigma == 0 or not np.isfinite(sigma):
        return empty
    half_length = sigma_extent * sigma

    # Sample the complex field along the axis (interpolate real/imag, then re-derive phase).
    distances = np.linspace(-half_length, half_length, n_samples)
    sample_x = cx + distances * unit_x
    sample_y = cy + distances * unit_y
    points = np.column_stack([sample_y, sample_x])
    interp_real = RegularGridInterpolator(
        (grid_y, grid_x), complex_grid.real, bounds_error=False, fill_value=np.nan
    )
    interp_imag = RegularGridInterpolator(
        (grid_y, grid_x), complex_grid.imag, bounds_error=False, fill_value=np.nan
    )
    sampled = interp_real(points) + 1j * interp_imag(points)
    # Reference the phase to the strongest pixel (= 0), matching the stored phase_map so
    # the profile and the map share the same anchor.
    reference_offset = np.angle(complex_grid.flat[np.nanargmax(magnitude)])
    phase_profile = np.angle(sampled * np.exp(-1j * reference_offset))
    magnitude_profile = np.abs(sampled)

    return {
        "gradient_rad_per_um": gradient_mag,
        "angle_deg": angle_deg,
        "coherence": coherence,
        "extent_um": float(2 * half_length),
        "phase_profile": phase_profile.astype(np.float32),
        "magnitude_profile": magnitude_profile.astype(np.float32),
        "profile_distance": distances.astype(np.float32),
        "endpoints": np.array(
            [
                cx,
                cy,
                cx - half_length * unit_x,
                cy - half_length * unit_y,
                cx + half_length * unit_x,
                cy + half_length * unit_y,
            ],
            dtype=np.float32,
        ),
    }


@depends_on("calculate_rf_quality")
@depends_on("sta_2d_cov_collapse")
def calc_phase_stats(
    recording_config: "Recording_Config",
    collapse_2d_config: "Collapse_2d_Config",
    phase_analysis_config: "Phase_Analysis_Config",
    analysis_folder: str,
) -> None:
    """
    Characterise the spatio-temporal structure of receptive fields via complex PCA.

    For every cell/channel that passes the quality threshold, the realigned STA cut-out
    is decomposed with complex (analytic-signal) PCA. The dominant complex principal
    component (CPC1) yields a spatial **magnitude** map (where the RF is) and a spatial
    **phase** map (the relative temporal lag across the RF, i.e. travelling-wave /
    space-time-tilt structure). Results are written into the shared ``noise_data.nc``
    dataset on the same micrometre stimulus grid as ``cm_most_important``.

    Added variables
    ---------------
    phase_map : (cell_index, channel, cpc_component, y, x)
        Per-CPC phase in radians, referenced to the strongest pixel.
    phase_magnitude : (cell_index, channel, cpc_component, y, x)
        Per-CPC magnitude (spatial weight of the component).
    cpc_var_explained : (cell_index, channel, cpc_component)
        Fraction of variance explained by each retained CPC.
    cpc_time_real / cpc_time_imag : (cell_index, channel, cpc_component, time_max)
        Real and imaginary parts of the complex CPC time courses (NetCDF cannot store
        complex arrays). Sweeping the phase ``PC * exp(i*theta)`` and taking the real
        part reconstructs the temporal kernel at lag ``theta``.
    cpc1_magnitude_fraction : (cell_index, channel, y, x)
        CPC1 share of the total spatial magnitude per pixel (generalised dominance).
    phase_gradient_rad_per_um / phase_gradient_angle_deg / phase_gradient_coherence /
    phase_profile_extent_um : (cell_index, channel)
        CPC1 phase-gradient scalars: magnitude (rad/µm), direction (deg), gradient-field
        coherence in [0, 1], and the significant profile length (µm).
        See :func:`phase_gradient_analysis`.
    phase_profile / magnitude_profile / profile_distance : (cell_index, channel, profile_sample)
        CPC1 phase and magnitude sampled along the gradient axis, with their signed µm
        distance from the centroid.
    phase_axis_endpoints : (cell_index, channel, endpoint_coord)
        Centroid and +/- extent endpoints of the profile line (µm), for plotting overlays.

    Parameters
    ----------
    recording_config : Recording_Config
        Recording configuration (channels, paths, overview).
    collapse_2d_config : Collapse_2d_Config
        Cut-out and quality-threshold configuration (shared with the 2D collapse).
    phase_analysis_config : Phase_Analysis_Config
        Number of components and spatial smoothing for the phase analysis.
    analysis_folder : str
        Analysis sub-folder holding ``noise_data.nc``.

    Returns
    -------
    None (updates ``noise_data.nc`` in place).
    """
    _, positions, _, _ = load_quality_data(
        recording_config, collapse_2d_config.threshold
    )

    dataset_path = (
        recording_config.root_path
        / recording_config.output_folder
        / analysis_folder
        / "noise_data.nc"
    )
    ds = load_dataset_netcdf(dataset_path)
    print("Loaded existing dataset")

    n_components = phase_analysis_config.n_components
    nr_cells = ds.sizes["cell_index"]
    nr_channels = ds.sizes["channel"]
    nr_y = ds.sizes["y"]
    nr_x = ds.sizes["x"]
    nr_time = ds.sizes["time_max"]
    subset_time = ds.coords["time_max"].values

    # Pre-allocate output arrays (NaN = cell/channel not analysed). Spatial maps are kept
    # for every component so that downstream plotting (CPC2, dominance, ...) reads straight
    # from the dataset without recomputing the decomposition.
    phase_map = np.full(
        (nr_cells, nr_channels, n_components, nr_y, nr_x), np.nan, dtype=np.float32
    )
    magnitude_map = np.full_like(phase_map, np.nan)
    var_explained = np.full(
        (nr_cells, nr_channels, n_components), np.nan, dtype=np.float32
    )
    cpc_time_real = np.full(
        (nr_cells, nr_channels, n_components, nr_time), np.nan, dtype=np.float32
    )
    cpc_time_imag = np.full_like(cpc_time_real, np.nan)

    # CPC1 phase-gradient ("direction of movement") outputs.
    n_samples = phase_analysis_config.profile_n_samples
    grad_rad_per_um = np.full((nr_cells, nr_channels), np.nan, dtype=np.float32)
    grad_angle_deg = np.full_like(grad_rad_per_um, np.nan)
    grad_coherence = np.full_like(grad_rad_per_um, np.nan)
    grad_extent_um = np.full_like(grad_rad_per_um, np.nan)
    phase_profile = np.full(
        (nr_cells, nr_channels, n_samples), np.nan, dtype=np.float32
    )
    magnitude_profile = np.full_like(phase_profile, np.nan)
    profile_distance = np.full_like(phase_profile, np.nan)
    axis_endpoints = np.full((nr_cells, nr_channels, 6), np.nan, dtype=np.float32)

    grid_x = ds.coords["x"].values
    grid_y = ds.coords["y"].values

    for cell_pos, cell_idx in tqdm(
        enumerate(ds["cell_index"].to_numpy()),
        total=nr_cells,
        desc="Complex PCA phase analysis",
    ):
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
            # The function returns None if the cell could not be loaded or aligned.
            if result is None:
                continue
            subset = result[0]
            nx, ny = subset.shape[1], subset.shape[2]

            # Reshape to (pixels, time) and run complex PCA over the spatial signals.
            sta_flat = subset.values.reshape(subset.shape[0], nx * ny)
            U, S, Vh, PCs, var = pp.complex_pca(sta_flat.T, n_components=n_components)
            var_explained[cell_pos, channel_index, :] = var[:n_components]

            sub_time = subset.coords["time"].values
            for component in range(n_components):
                # Referenced phase + magnitude on the common stimulus grid.
                u = U[:, component].reshape(nx, ny)
                u_smooth = smooth_complex_map(u, phase_analysis_config.smoothing_sigma)
                complex_grid = complex_map_to_stimulus_grid(
                    u_smooth, subset, ds.coords["x"], ds.coords["y"]
                )
                phase_map[cell_pos, channel_index, component] = reference_phase(
                    complex_grid
                )
                magnitude_map[cell_pos, channel_index, component] = np.abs(complex_grid)

                # Phase-gradient / profile from the dominant component (CPC1) only.
                if component == 0:
                    grad = phase_gradient_analysis(
                        complex_grid,
                        grid_x,
                        grid_y,
                        phase_analysis_config.profile_sigma_extent,
                        n_samples,
                        phase_analysis_config.gradient_threshold_frac,
                    )
                    grad_rad_per_um[cell_pos, channel_index] = grad["gradient_rad_per_um"]
                    grad_angle_deg[cell_pos, channel_index] = grad["angle_deg"]
                    grad_coherence[cell_pos, channel_index] = grad["coherence"]
                    grad_extent_um[cell_pos, channel_index] = grad["extent_um"]
                    phase_profile[cell_pos, channel_index] = grad["phase_profile"]
                    magnitude_profile[cell_pos, channel_index] = grad[
                        "magnitude_profile"
                    ]
                    profile_distance[cell_pos, channel_index] = grad["profile_distance"]
                    axis_endpoints[cell_pos, channel_index] = grad["endpoints"]

                # Complex temporal CPC interpolated onto the common time axis.
                cpc_time_real[cell_pos, channel_index, component] = np.interp(
                    subset_time,
                    sub_time,
                    PCs[component].real,
                    left=np.nan,
                    right=np.nan,
                )
                cpc_time_imag[cell_pos, channel_index, component] = np.interp(
                    subset_time,
                    sub_time,
                    PCs[component].imag,
                    left=np.nan,
                    right=np.nan,
                )

    # Attach results to the shared dataset.
    ds = ds.assign_coords(cpc_component=np.arange(n_components))
    ds["phase_map"] = (("cell_index", "channel", "cpc_component", "y", "x"), phase_map)
    ds["phase_map"].attrs.update(
        units="radians",
        description="Per-CPC phase referenced to the strongest pixel; wrapped to (-pi, pi].",
    )
    ds["phase_magnitude"] = (
        ("cell_index", "channel", "cpc_component", "y", "x"),
        magnitude_map,
    )
    ds["phase_magnitude"].attrs.update(
        description="Per-CPC spatial magnitude (weight). Use to mask/weight phase_map."
    )
    # Display-ready dominance: CPC1's share of the total spatial magnitude per pixel.
    # Generalises across n_components (=1 for a single component) and is comparable
    # across cells/channels.
    with np.errstate(invalid="ignore", divide="ignore"):
        total_magnitude = np.nansum(magnitude_map, axis=2)
        cpc1_fraction = magnitude_map[:, :, 0] / (total_magnitude + 1e-10)
    ds["cpc1_magnitude_fraction"] = (
        ("cell_index", "channel", "y", "x"),
        cpc1_fraction.astype(np.float32),
    )
    ds["cpc1_magnitude_fraction"].attrs.update(
        description="CPC1 share of total spatial magnitude per pixel (generalised dominance)."
    )
    ds["cpc_var_explained"] = (
        ("cell_index", "channel", "cpc_component"),
        var_explained,
    )
    ds["cpc_time_real"] = (
        ("cell_index", "channel", "cpc_component", "time_max"),
        cpc_time_real,
    )
    ds["cpc_time_imag"] = (
        ("cell_index", "channel", "cpc_component", "time_max"),
        cpc_time_imag,
    )

    # CPC1 phase-gradient ("direction of movement") scalars + profile + axis overlay.
    ds = ds.assign_coords(
        profile_sample=np.arange(n_samples),
        endpoint_coord=["cx", "cy", "x_start", "y_start", "x_end", "y_end"],
    )
    ds["phase_gradient_rad_per_um"] = (("cell_index", "channel"), grad_rad_per_um)
    ds["phase_gradient_rad_per_um"].attrs.update(
        units="radians/µm",
        description="CPC1 magnitude-weighted mean phase-gradient magnitude (travelling-wave rate).",
    )
    ds["phase_gradient_angle_deg"] = (("cell_index", "channel"), grad_angle_deg)
    ds["phase_gradient_angle_deg"].attrs.update(
        units="degrees",
        description="Direction of the CPC1 phase gradient (atan2(Gy, Gx)).",
    )
    ds["phase_gradient_coherence"] = (("cell_index", "channel"), grad_coherence)
    ds["phase_gradient_coherence"].attrs.update(
        description=(
            "Resultant-length ratio |sum g| / sum|g| of the local phase-gradient field "
            "over significant pixels, in [0, 1]. 1 = coherent single direction."
        ),
    )
    ds["phase_profile_extent_um"] = (("cell_index", "channel"), grad_extent_um)
    ds["phase_profile_extent_um"].attrs.update(
        units="µm",
        description="Total profile length (2 * sigma_extent * weighted spatial std).",
    )
    ds["phase_profile"] = (
        ("cell_index", "channel", "profile_sample"),
        phase_profile,
    )
    ds["phase_profile"].attrs.update(
        units="radians", description="CPC1 phase sampled along the gradient axis."
    )
    ds["magnitude_profile"] = (
        ("cell_index", "channel", "profile_sample"),
        magnitude_profile,
    )
    ds["profile_distance"] = (
        ("cell_index", "channel", "profile_sample"),
        profile_distance,
    )
    ds["profile_distance"].attrs.update(
        units="µm", description="Signed distance from the centroid along the gradient axis."
    )
    ds["phase_axis_endpoints"] = (
        ("cell_index", "channel", "endpoint_coord"),
        axis_endpoints,
    )
    ds["phase_axis_endpoints"].attrs.update(
        units="µm", description="Centroid and +/- extent endpoints of the profile line."
    )

    print("Finished phase analysis, saving dataset.")
    save_dataset_netcdf(ds, dataset_path)
