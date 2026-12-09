"""
Mark crystalline / disrupted / larval-patch regions on a recording's cone image (by hand).

BLIND: no RFs or results are shown, only the cone image, the optic nerve head (from
optic_nerve_head_positions.json) and the outline of the displayed noise stimulus, so you can
see which part of the image matters. Use --no-onh / --no-stimulus to hide those too.

Regions are saved to mosaic_regions.json (next to this script) as polygons in pixels of the
door-view (flipped) cone image the alignment uses (alignment_recordings.cone_image_file).
Use region_of_projected_um() / region_of_cone_px() below to label RFs afterwards.

Run from the repo root, one recording at a time:
    poetry run python "laura_scripts/Elongated receptive fields/RF_cone_row_angle_prediction/mark_mosaic_regions.py" --recording 14_08_2026

In the window:
  * 1 = crystalline (blue), 2 = disrupted (grey), 3 = larval patch (orange): sets the label
    of the NEXT polygon (shown in the title)
  * LEFT click to add corners; click the first corner again to close the polygon. A closed
    polygon is stored with the current label and a new one can be started straight away.
    ESC clears a half-drawn polygon.
  * U = remove the last stored polygon;  G = 200 µm grid on/off
  * --map <file.npz>: lattice-regularity map (crystallinity v3; xs, ys in projected µm, res3)
    drawn faintly over the image; M = map on/off. Shows crystallinity only, never RFs.
  * axes are in µm (200 µm ticks) measured from the ONH (or from the image's top-left corner
    if the ONH is not clicked/hidden); a 200 µm scale bar is in the lower left
  * every closed polygon (and every undo) is SAVED AUTOMATICALLY to mosaic_regions.json;
    W saves again, Q (or closing the window) quits
  * zoom / pan with the toolbar (switch the zoom/pan tool OFF again before drawing)
  * --downsample 2 shows more detail (slower); polygons are always stored in full-size px
Existing regions of the recording are shown and kept; new polygons are added to them.

Rules when labelling points (region_of_*):
  * a point in no polygon -> None (unmarked)
  * a point in overlapping polygons of different labels -> larval patch beats disrupted, which
    beats crystalline (drawing order does not matter). So you can draw one big crystalline area
    and mark disrupted patches / the larval patch inside it, before or after.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np

REGIONS_FILE = Path(__file__).resolve().parent / "mosaic_regions.json"
ONH_FILE = Path(__file__).resolve().parent / "optic_nerve_head_positions.json"
LABELS = {"1": "crystalline", "2": "disrupted", "3": "larval patch"}
COLOURS = {"crystalline": "#1e6fd9", "disrupted": "0.45", "larval patch": "#d98c3a"}
PRIORITY = ["crystalline", "disrupted", "larval patch"]  # where polygons overlap, the later one here wins


# ----------------------------------------------------------------------------- loading
def load_mosaic_regions(path: Path = REGIONS_FILE) -> dict:
    """All recordings: {recording: {"regions": [{"label", "polygon_px"}, ...], ...}}."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def region_of_cone_px(recording: str, x_px, y_px, path: Path = REGIONS_FILE) -> np.ndarray:
    """Region label per point given in cone-image pixels (None = unmarked).
    Overlaps: larval patch > disrupted > crystalline (see PRIORITY)."""
    from matplotlib.path import Path as MplPath

    x_px, y_px = np.atleast_1d(np.asarray(x_px, float)), np.atleast_1d(np.asarray(y_px, float))
    out = np.full(x_px.shape, None, dtype=object)
    entry = load_mosaic_regions(path).get(recording)
    if entry is None:
        raise KeyError(f"No regions marked for {recording} in {path}")
    points = np.c_[x_px, y_px]
    # lowest priority first, so higher-priority labels overwrite it
    for region in sorted(entry["regions"], key=lambda r: PRIORITY.index(r["label"])):
        inside = MplPath(np.asarray(region["polygon_px"], float)).contains_points(points)
        out[inside] = region["label"]
    return out


def region_of_projected_um(recording: str, x_um, y_um, path: Path = REGIONS_FILE) -> np.ndarray:
    """Region label per point in projected stimulus µm (e.g. x_projected_um / y_projected_um of
    rf_vs_cone_row_angle_all_recordings_cells.csv), via the recording's v2 alignment."""
    from laura_scripts.Alignment_pipeline import alignment_geometry as g
    from laura_scripts.Alignment_pipeline.alignment_recordings import alignment_cache_v2_file
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        geo = g.load_alignment_geometry(alignment_cache_v2_file(recording))
    A_inv = np.linalg.inv(geo.A_image1_to_projected_um)  # projected µm -> cone-image px
    x_um, y_um = np.atleast_1d(np.asarray(x_um, float)), np.atleast_1d(np.asarray(y_um, float))
    p = A_inv @ np.vstack([x_um, y_um, np.ones_like(x_um)])
    return region_of_cone_px(recording, p[0] / p[2], p[1] / p[2], path)


# ----------------------------------------------------------------------------- GUI helpers
TICK_UM = 200.0


def _cone_um_per_px(recording: str) -> float | None:
    """µm per cone-image pixel from the v2 alignment (sqrt of |det| of the image -> projected µm
    affine; the affine is 2-5 % anisotropic, so this is the mean scale)."""
    try:
        import contextlib
        import io

        from laura_scripts.Alignment_pipeline import alignment_geometry as g
        from laura_scripts.Alignment_pipeline.alignment_recordings import alignment_cache_v2_file

        with contextlib.redirect_stdout(io.StringIO()):
            geo = g.load_alignment_geometry(alignment_cache_v2_file(recording))
        return float(np.sqrt(abs(np.linalg.det(geo.A_image1_to_projected_um[:2, :2]))))
    except Exception as error:
        print(f"(No µm scale: {error})")
        return None


def _stimulus_outline_px(recording: str) -> np.ndarray | None:
    """Displayed noise stimulus outline (closed, 5 x 2) in cone-image px, or None."""
    try:
        import contextlib
        import io

        from laura_scripts.Alignment_pipeline import alignment_geometry as g
        from laura_scripts.Alignment_pipeline.alignment_recordings import alignment_cache_v2_file

        with contextlib.redirect_stdout(io.StringIO()):
            geo = g.load_alignment_geometry(alignment_cache_v2_file(recording))
        cache = np.load(alignment_cache_v2_file(recording))
        hw = int(cache["displayed_stim_width_px"]) * geo.corrected_stim_um_per_px / 2
        hh = int(cache["displayed_stim_height_px"]) * geo.corrected_stim_um_per_px / 2
        box = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh], [-hw, -hh]])
        p = np.linalg.inv(geo.A_image1_to_projected_um) @ np.c_[box, np.ones(5)].T
        return np.c_[p[0] / p[2], p[1] / p[2]]
    except Exception as error:  # the outline is only a guide
        print(f"(No stimulus outline: {error})")
        return None


class RegionMarker:
    def __init__(self, recording, image_small, full_w, full_h, existing, onh=None, outline=None,
                 um_per_px=None, overlay=None):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import PolygonSelector

        self.plt = plt
        self.recording = recording
        self.full_w, self.full_h = full_w, full_h
        self.regions = [dict(r) for r in existing]
        self.label = "crystalline"
        self.saved = True
        self.fig, self.ax = plt.subplots(figsize=(12, 12))
        self.ax.set_facecolor("0.6")
        # extent in FULL-SIZE pixels: clicks come back in full-size pixels.
        # ORIENTATION [DISPLAY only]: origin="upper", y down, exactly as the image file.
        self.ax.imshow(image_small, extent=[0, full_w, full_h, 0], origin="upper", interpolation="nearest")
        if outline is not None:
            self.ax.plot(outline[:, 0], outline[:, 1], color="yellow", lw=1.5, ls="--", label="noise stimulus")
        if onh is not None:
            self.ax.plot(onh[0], onh[1], "c+", ms=25, mew=2.5, label="ONH")
        if outline is not None or onh is not None:
            self.ax.legend(loc="upper right", fontsize=9)
        xs = [0, full_w] + ([] if onh is None else [onh[0]]) + ([] if outline is None else list(outline[:, 0]))
        ys = [0, full_h] + ([] if onh is None else [onh[1]]) + ([] if outline is None else list(outline[:, 1]))
        pad = 0.03 * max(np.ptp(xs), np.ptp(ys))
        self.ax.set_xlim(min(xs) - pad, max(xs) + pad)
        self.ax.set_ylim(max(ys) + pad, min(ys) - pad)
        self.grid_on = False
        self.overlay = None
        if overlay is not None:
            self._add_overlay(*overlay)
        if um_per_px:
            self._add_um_scale(um_per_px, onh)
        self.patches = []
        self._redraw_regions()
        self.selector = PolygonSelector(self.ax, self._on_polygon, useblit=True,
                                        props=dict(color=COLOURS[self.label], lw=2))
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._update_title()

    def _add_um_scale(self, um_per_px, onh):
        """Axes in µm (TICK_UM steps) from the ONH (or the image corner), plus a scale bar."""
        from matplotlib.ticker import FuncFormatter, MultipleLocator
        from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

        step_px = TICK_UM / um_per_px
        ox, oy = (onh if onh is not None else (0.0, 0.0))
        where = "from ONH" if onh is not None else "from image top-left"
        for axis, origin in ((self.ax.xaxis, ox), (self.ax.yaxis, oy)):
            axis.set_major_locator(MultipleLocator(step_px, offset=origin % step_px))
            axis.set_major_formatter(FuncFormatter(lambda v, _, o=origin: f"{(v - o) * um_per_px:.0f}"))
        self.ax.tick_params(labelsize=8)
        self.ax.set_xlabel(f"µm {where} (right = +)   [{um_per_px:.4f} µm/px]")
        self.ax.set_ylabel(f"µm {where} (down = +)")
        self.ax.add_artist(AnchoredSizeBar(self.ax.transData, step_px, f"{TICK_UM:.0f} µm", "lower left",
                                           pad=0.6, color="white", frameon=True, size_vertical=step_px / 25,
                                           fontproperties=dict(size=11)))
        for artist in self.ax.get_children():
            if isinstance(artist, AnchoredSizeBar):
                artist.patch.set_facecolor("black"); artist.patch.set_alpha(0.6)

    def _add_overlay(self, PX, PY, values):
        from matplotlib.colors import BoundaryNorm, ListedColormap

        bounds = [-0.001, 0.001, .1, .15, .2, .3, .4, .5, .7]
        cols = ["#000000", "#d7301f", "#fc8d59", "#fdcc8a", "#d9ef8b", "#91bfdb", "#4575b4", "#253494"]
        self.overlay = self.ax.pcolormesh(PX, PY, np.ma.masked_invalid(values), cmap=ListedColormap(cols),
                                          norm=BoundaryNorm(bounds, len(cols)), alpha=0.35, shading="flat", zorder=2)
        cb = self.fig.colorbar(self.overlay, ax=self.ax, fraction=0.03, pad=0.01)
        cb.set_label("crystallinity v3 (M = on/off)")

    def _redraw_regions(self):
        from matplotlib.patches import Polygon

        for p in self.patches:
            p.remove()
        self.patches = []
        for i, r in enumerate(self.regions):
            colour = COLOURS[r["label"]]
            patch = Polygon(np.asarray(r["polygon_px"]), closed=True, facecolor=colour, alpha=0.25,
                            edgecolor=colour, lw=2, zorder=4)
            self.ax.add_patch(patch)
            self.patches.append(patch)
            cx, cy = np.mean(np.asarray(r["polygon_px"]), axis=0)
            self.patches.append(self.ax.text(cx, cy, f"{i + 1}: {r['label']}", color="white", fontsize=9,
                                             ha="center", va="center", zorder=5,
                                             bbox=dict(facecolor=colour, alpha=0.7, lw=0)))
        self.fig.canvas.draw_idle()

    def _update_title(self):
        counts = {lab: sum(r["label"] == lab for r in self.regions) for lab in COLOURS}
        status = "saved" if self.saved else "UNSAVED changes (W = save)"
        self.ax.set_title(
            f"{self.recording}: next polygon = {self.label.upper()}   "
            f"[1 crystalline, 2 disrupted, 3 larval patch]\n"
            f"click corners, close on the first corner | U undo | G grid | M map | Q quit (autosaves) | "
            f"{counts} | {status}", fontsize=10)
        self.fig.canvas.draw_idle()

    def _on_polygon(self, vertices):
        if len(vertices) < 3:
            return
        self.regions.append(dict(label=self.label,
                                 polygon_px=[[round(float(x), 1), round(float(y), 1)] for x, y in vertices]))
        self.selector.clear()
        self._redraw_regions()
        self.save()  # autosave: every closed polygon is written straight away

    def _on_key(self, event):
        key = (event.key or "").lower()
        if key in LABELS:
            self.label = LABELS[key]
            self.selector.set_props(color=COLOURS[self.label])
            self._update_title()
        elif key == "u" and self.regions:
            self.regions.pop()
            self._redraw_regions()
            self.save()  # autosave
        elif key == "m" and self.overlay is not None:
            self.overlay.set_visible(not self.overlay.get_visible())
            self.fig.canvas.draw_idle()
        elif key == "g":
            self.grid_on = not self.grid_on
            self.ax.grid(self.grid_on, color="white", alpha=0.35, lw=0.7)
            self.fig.canvas.draw_idle()
        elif key == "w":
            self.save()
        elif key == "q":
            if not self.saved:
                print("Quit with UNSAVED changes: they were not written.")
            self.plt.close(self.fig)

    def save(self, path: Path = REGIONS_FILE):
        regions = load_mosaic_regions(path)  # re-read in case another recording was saved meanwhile
        regions[self.recording] = dict(
            image=self.image_name, image_size_px=[self.full_w, self.full_h],
            marked=datetime.date.today().isoformat(), regions=self.regions)
        Path(path).write_text(json.dumps(dict(sorted(regions.items())), indent=1) + "\n")
        self.saved = True
        print(f"Saved {len(self.regions)} regions for {self.recording} to {path}")
        self._update_title()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", required=True, help="DD_MM_YYYY, e.g. 14_08_2026")
    parser.add_argument("--downsample", type=int, default=4, help="display downsampling (2 = more detail)")
    parser.add_argument("--no-onh", action="store_true", help="hide the optic nerve head marker")
    parser.add_argument("--no-stimulus", action="store_true", help="hide the noise stimulus outline")
    parser.add_argument("--map", default=None, help="crystallinity v3 map .npz (xs, ys, res3) to overlay")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Qt5Agg")
    import matplotlib.pyplot as plt
    # Our own keys: switch off matplotlib's built-in G/g (grid) shortcut so it does not double-toggle.
    plt.rcParams["keymap.grid"] = []
    plt.rcParams["keymap.grid_minor"] = []
    # L / K would switch the axes to log scale, which breaks the µm axes: switch those off too.
    plt.rcParams["keymap.yscale"] = []
    plt.rcParams["keymap.xscale"] = []
    plt.rcParams["keymap.zoom"] = [k for k in plt.rcParams["keymap.zoom"] if k != "m"]
    from PIL import Image

    from laura_scripts.Alignment_pipeline.alignment_recordings import cone_image_file

    Image.MAX_IMAGE_PIXELS = None
    image_path = cone_image_file(args.recording)
    print(f"Cone image: {image_path}")
    img = Image.open(image_path)
    full_w, full_h = img.size
    small = np.asarray(img.convert("RGB").reduce(args.downsample))

    onh = None
    if not args.no_onh and ONH_FILE.exists():
        o = json.loads(ONH_FILE.read_text()).get(args.recording)
        onh = None if o is None else (o["x_px"], o["y_px"])
    outline = None if args.no_stimulus else _stimulus_outline_px(args.recording)
    existing = load_mosaic_regions().get(args.recording, {}).get("regions", [])
    print(f"{len(existing)} existing regions for {args.recording}")

    overlay = None
    if args.map:
        import contextlib
        import io

        from laura_scripts.Alignment_pipeline import alignment_geometry as g
        from laura_scripts.Alignment_pipeline.alignment_recordings import alignment_cache_v2_file

        z = np.load(args.map)
        xs, ys, values = z["xs"], z["ys"], z["res3"]
        with contextlib.redirect_stdout(io.StringIO()):
            geo = g.load_alignment_geometry(alignment_cache_v2_file(args.recording))
        step = xs[1] - xs[0]
        EX, EY = np.meshgrid(np.r_[xs - step / 2, xs[-1] + step / 2], np.r_[ys - step / 2, ys[-1] + step / 2])
        P = np.linalg.inv(geo.A_image1_to_projected_um) @ np.vstack([EX.ravel(), EY.ravel(), np.ones(EX.size)])
        overlay = ((P[0] / P[2]).reshape(EX.shape), (P[1] / P[2]).reshape(EX.shape), values)
    marker = RegionMarker(args.recording, small, full_w, full_h, existing, onh=onh, outline=outline,
                          um_per_px=_cone_um_per_px(args.recording), overlay=overlay)
    marker.image_name = image_path.name
    plt.show()
    if not marker.saved:
        print("Window closed with UNSAVED changes: they were not written (press W before closing).")


if __name__ == "__main__":
    main()
