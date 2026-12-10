"""
Plotting helpers for the complex-PCA phase analysis (:mod:`phase.phase_analysis`).

These are exploratory/inspection tools, intentionally kept out of the pipeline task.
They read straight from the ``noise_data.nc`` dataset produced by ``calc_phase_stats``:
the per-component phase/magnitude maps, variance explained and complex temporal CPCs are
all persisted there, so nothing needs to be recomputed for plotting.
"""

from __future__ import annotations

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from scaling.cuts import cutout_nans

# Phase colormap. Phase is circular (-180° == +180°), so a cyclic map is used (CET_C3).
# Note: CET_C3 passes through a near-white tone, which can resemble the transparent /
# zero-amplitude background (magnitude is drawn as alpha).
PHASE_CMAP = cc.cm.CET_C3
# Sign convention (scipy.signal.hilbert -> e^{+i w t}; phase referenced to the strongest
# pixel = 0): positive phase = the pixel's kernel peaks further before the spike, i.e.
# LONGER latency; negative phase = SHORTER latency. The conversion to ms depends on the
# kernel's dominant frequency, and +/-180° is one point (half a cycle), not a latency.
PHASE_TICKLABELS = [
    "±180°",
    "-90° (shorter latency)",
    "0° (RF centre)",
    "+90° (longer latency)",
    "±180°",
]


def phase_rgba(phase: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    """Map a phase array to RGBA, using normalised magnitude as alpha."""
    phase_norm = (phase + np.pi) / (2 * np.pi)
    rgba = PHASE_CMAP(np.nan_to_num(phase_norm))
    with np.errstate(invalid="ignore"):
        mag_norm = (magnitude - np.nanmin(magnitude)) / (
            np.nanmax(magnitude) - np.nanmin(magnitude)
        )
    rgba[..., 3] = np.nan_to_num(mag_norm)
    return rgba


def _extent_um(arr: xr.DataArray) -> list[float]:
    """imshow extent (in µm) for an array carrying x/y coordinates."""
    return [
        float(arr.x.min()),
        float(arr.x.max()),
        float(arr.y.min()),
        float(arr.y.max()),
    ]


def _crop_to_rf(sel: xr.Dataset) -> xr.Dataset:
    """Crop a single cell/channel selection to the CPC1 magnitude footprint."""
    footprint = cutout_nans(sel["phase_magnitude"].isel(cpc_component=0))
    # Index by plain values so the indexer does not carry the scalar ``cpc_component``
    # coordinate left behind by ``isel``, which would clash with the dataset dimension.
    return sel.sel(x=footprint.x.values, y=footprint.y.values)


def plot_phase_map(ds: xr.Dataset, cell_index: int, channel: str):
    """CPC1 phase map (magnitude as alpha) next to the RMS map, cropped to the RF in µm."""
    sel = _crop_to_rf(ds.sel(cell_index=cell_index, channel=channel))
    phase = sel["phase_map"].isel(cpc_component=0)
    magnitude = sel["phase_magnitude"].isel(cpc_component=0)
    extent = _extent_um(magnitude)

    fig, ax = plt.subplots(ncols=2, figsize=(16, 8), sharex=True, sharey=True)
    ax[0].imshow(
        phase_rgba(phase.values, magnitude.values), origin="lower", extent=extent
    )
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=PHASE_CMAP), ax=ax[0], shrink=0.5)
    cbar.set_ticks(np.linspace(0, 1, 5))
    cbar.set_ticklabels(PHASE_TICKLABELS)
    var = float(sel["cpc_var_explained"].isel(cpc_component=0))
    ax[0].set_title(f"CPC1 phase (var={var:.1%})")

    cov = ax[1].imshow(sel["rms"].values, origin="lower", extent=extent, cmap="gray")
    fig.colorbar(cov, ax=ax[1], shrink=0.5)
    ax[1].set_title("RMS map")
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("x (µm)")
        a.set_ylabel("y (µm)")
    fig.tight_layout()
    return fig, ax


def plot_phase_gradient(ds: xr.Dataset, cell_index: int, channel: str):
    """
    CPC1 phase-gradient: the sampled axis drawn over the phase map, and the clean
    phase-vs-distance profile along it (replacing the magnitude-as-colour heatmap).

    The profile is already trimmed to the significant region (+/- sigma_extent * sigma)
    by the analysis; the low-magnitude ends are additionally faded to white via a
    magnitude-driven opacity overlay. All quantities are read from the dataset.
    """
    full = ds.sel(cell_index=cell_index, channel=channel)
    sel = _crop_to_rf(full)
    phase = sel["phase_map"].isel(cpc_component=0)
    magnitude = sel["phase_magnitude"].isel(cpc_component=0)
    extent = _extent_um(magnitude)

    endpoints = full["phase_axis_endpoints"].values  # cx, cy, x0, y0, x1, y1
    distance = full["profile_distance"].values
    phase_profile = full["phase_profile"].values
    magnitude_profile = full["magnitude_profile"].values
    gradient = float(full["phase_gradient_rad_per_um"])
    angle = float(full["phase_gradient_angle_deg"])
    coherence = float(full["phase_gradient_coherence"])

    fig, ax = plt.subplots(ncols=2, figsize=(16, 7))

    # Left: phase map with the sampled axis overlaid.
    ax[0].imshow(
        phase_rgba(phase.values, magnitude.values), origin="lower", extent=extent
    )
    cx, cy, x0, y0, x1, y1 = endpoints
    ax[0].plot([x0, x1], [y0, y1], color="black", lw=2)
    ax[0].scatter([cx], [cy], color="black", s=30, zorder=3)
    ax[0].scatter([x1], [y1], color="white", edgecolors="black", s=40, zorder=3)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x (µm)")
    ax[0].set_ylabel("y (µm)")
    ax[0].set_title(f"CPC1 phase + gradient axis ({angle:.0f}°)")

    # Right: clean phase-vs-distance profile.
    ax[1].plot(distance, np.rad2deg(phase_profile), color="black", lw=2, zorder=2)
    ax[1].set_xlabel("distance along axis (µm)")
    ax[1].set_ylabel("phase (°)  [+ = longer latency]")
    ax[1].set_title(
        f"gradient = {np.rad2deg(gradient):.2f} °/µm   (coherence={coherence:.2f})"
    )
    ax[1].set_xlim(distance.min(), distance.max())

    # Magnitude-driven white overlay: low-magnitude (edge) samples fade to white so the
    # unreliable ends are hidden. Alpha = 1 - normalised magnitude, smoothed horizontally.
    mag = np.nan_to_num(magnitude_profile)
    mag_norm = mag / mag.max() if mag.max() > 0 else mag
    white_mask = np.ones((1, mag_norm.size, 4))
    white_mask[0, :, 3] = 1.0 - mag_norm
    ymin, ymax = ax[1].get_ylim()
    ax[1].imshow(
        white_mask,
        extent=[distance.min(), distance.max(), ymin, ymax],
        aspect="auto",
        origin="lower",
        interpolation="bilinear",
        zorder=3,
    )
    ax[1].set_ylim(ymin, ymax)
    ax[1].scatter([0], [0], marker="+", c="red", zorder=4)
    fig.tight_layout()
    return fig, ax


def _temporal_pc(sel: xr.Dataset, component: int) -> np.ndarray:
    """Reconstruct the complex temporal CPC from the stored real/imag parts."""
    return (
        sel["cpc_time_real"].isel(cpc_component=component).values
        + 1j * sel["cpc_time_imag"].isel(cpc_component=component).values
    )


def plot_temporal_pcs(ds: xr.Dataset, cell_index: int, channel: str):
    """Temporal CPCs swept through 0°/±90° to show the phase-encoded dynamics."""
    sel = ds.sel(cell_index=cell_index, channel=channel)
    time = ds.time_max.values
    n_components = ds.sizes["cpc_component"]

    fig, ax = plt.subplots(
        ncols=n_components, figsize=(8 * n_components, 5), squeeze=False
    )
    for component in range(n_components):
        pc = _temporal_pc(sel, component)
        var = float(sel["cpc_var_explained"].isel(cpc_component=component))
        for deg in (0, 90, -90):
            ax[0, component].plot(
                time,
                (pc * np.exp(1j * np.deg2rad(deg))).real,
                color=PHASE_CMAP((np.deg2rad(deg) + np.pi) / (2 * np.pi)),
                label=f"{deg:+d}°",
            )
        ax[0, component].set_title(f"CPC{component + 1} (var={var:.1%})")
        ax[0, component].set_xlabel("time (ms)")
        ax[0, component].legend()
    fig.tight_layout()
    return fig, ax


def plot_phase_overview(ds: xr.Dataset, cell_index: int, channel: str):
    """
    Combined overview of a cell's complex-PCA decomposition, reading from the dataset.

    Scales with the number of stored components (``ds.sizes["cpc_component"]``). The
    figure has one column per CPC plus a final summary column:

    * Top row    -- per-CPC phase map (magnitude as alpha), then CPC1's share of the
      total spatial magnitude (generalised dominance, meaningful for any n_components).
    * Bottom row -- per-CPC complex temporal trace swept through 0° / ±90°, then all real
      CPC time courses overlaid.
    """
    sel = _crop_to_rf(ds.sel(cell_index=cell_index, channel=channel))
    phase = sel["phase_map"]
    magnitude = sel["phase_magnitude"]
    var = sel["cpc_var_explained"].values
    time = ds.time_max.values
    extent = _extent_um(magnitude)
    n_components = ds.sizes["cpc_component"]

    ncols = n_components + 1  # one column per CPC, plus a summary column
    fig, ax = plt.subplots(
        ncols=ncols,
        nrows=2,
        figsize=(8 * ncols, 12),
        gridspec_kw={"height_ratios": [10, 3]},
        squeeze=False,
    )

    # --- Top row: per-CPC spatial phase maps ---
    for component in range(n_components):
        ax[0, component].imshow(
            phase_rgba(
                phase.isel(cpc_component=component).values,
                magnitude.isel(cpc_component=component).values,
            ),
            origin="lower",
            extent=extent,
        )
        cbar = fig.colorbar(
            plt.cm.ScalarMappable(cmap=PHASE_CMAP), ax=ax[0, component], shrink=0.5
        )
        cbar.set_ticks(np.linspace(0, 1, 5))
        cbar.set_ticklabels(PHASE_TICKLABELS)
        ax[0, component].set_title(f"CPC{component + 1} (var={var[component]:.1%})")

    # Summary column: CPC1 magnitude fraction (precomputed in the analysis).
    dom = ax[0, -1].imshow(
        sel["cpc1_magnitude_fraction"].values,
        cmap="magma",
        clim=(0, 1),
        origin="lower",
        extent=extent,
    )
    fig.colorbar(dom, ax=ax[0, -1], shrink=0.5)
    ax[0, -1].set_title("CPC1 magnitude fraction")
    for a in ax[0]:
        a.set_aspect("equal")
        a.set_xlabel("x (µm)")
        a.set_ylabel("y (µm)")

    # --- Bottom row: per-CPC temporal traces ---
    for component in range(n_components):
        pc = _temporal_pc(sel, component)
        for deg in (0, 90, -90):
            ax[1, component].plot(
                time,
                (pc * np.exp(1j * np.deg2rad(deg))).real,
                color=PHASE_CMAP((np.deg2rad(deg) + np.pi) / (2 * np.pi)),
                label=f"{deg:+d}°",
            )
        ax[1, component].set_title(f"CPC{component + 1} (var={var[component]:.1%})")
        ax[1, component].set_xlabel("time (ms)")
        ax[1, component].legend()

    # Summary column: all real CPC time courses overlaid.
    for component in range(n_components):
        ax[1, -1].plot(
            time,
            _temporal_pc(sel, component).real,
            label=f"CPC{component + 1} ({var[component]:.1%})",
        )
    ax[1, -1].set_title("CPC time courses")
    ax[1, -1].set_xlabel("time (ms)")
    ax[1, -1].legend()

    fig.tight_layout()
    return fig, ax
