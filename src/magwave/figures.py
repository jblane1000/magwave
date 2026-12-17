"""Qt-free, PyVista-lazy FR-051 field dataset builders and offscreen figure renderer.

This module owns the shared 3D geometry, bounds, slice/streamline/iso-surface dataset
builders, plotter population logic, and offscreen PNG figure export used by both
:mod:`magwave.gui` and ``magwave report --figures``.

Importing :mod:`magwave.figures` never imports ``PySide6``, ``pyvista``, or
``matplotlib``; ``pyvista`` is imported lazily only when rendering or reading PNGs.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .cases import QUANTITY_UNITS, Case, Coil, Magnet
from .engines.base import Engine

ISO_AUTO_PERCENTILE: float = 90.0

_DEFAULT_COMPONENT_COLOR: str = "steelblue"
_DEFAULT_COMPONENT_OPACITY: float = 0.45

DEFAULT_FIGURE_SPECS: tuple[tuple[str, str], ...] = (
    ("slice", "|B| slice (z mid-plane)"),
    ("streamlines", "Streamlines"),
    ("iso", "|B| iso-surfaces (p90 auto)"),
)


class FigureError(RuntimeError):
    """Raised when figure generation or validation fails."""


class UnsupportedSamplerError(FigureError):
    """Raised when figure generation is requested on an engine with no point sampler."""


@dataclass(frozen=True)
class VisualOptions:
    """Opt-in FR-051 field visualisation settings for :class:`FieldViewport` and figures."""

    show_slice: bool = False
    slice_axis: str = "z"
    slice_offset: float | None = None
    show_streamlines: bool = False
    show_iso: bool = False
    iso_value: float | None = None
    slice_resolution: int = 41
    volume_resolution: int = 21
    streamline_steps: int = 200
    streamline_seeds: Any | None = None


@dataclass(frozen=True)
class Steel:
    """Placeholder permeable-material body used to exercise capability-gap validation (FR-041).

    The Tier 0 analytic engine cannot model permeable material and rejects any case
    containing a :class:`Steel` component via :meth:`Engine.validate`.
    """

    kind: str = "cuboid"
    dims: Mapping[str, float] = None  # type: ignore[assignment]
    mu_r: float = 1000.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ""

    def __post_init__(self) -> None:
        if self.dims is None:
            object.__setattr__(self, "dims", {"size_x": 0.02, "size_y": 0.02, "size_z": 0.02})


def _require_pyvista() -> Any:
    """Lazily import ``pyvista`` for offscreen rendering or PNG inspection."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise FigureError(
            'pyvista is required to render figures; install it with: pip install "magwave[gui]"'
        ) from exc
    return pv


def component_mesh(pv: Any, component: Any) -> Any:
    """Build a PyVista mesh representing ``component`` geometry."""
    cx, cy, cz = component.center
    if isinstance(component, Magnet):
        dims = component.dims
        if component.kind == "cuboid":
            hx = 0.5 * dims["size_x"]
            hy = 0.5 * dims["size_y"]
            hz = 0.5 * dims["size_z"]
            return pv.Box(bounds=(cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz))
        if component.kind == "cylinder":
            return pv.Cylinder(
                center=component.center,
                direction=(0.0, 0.0, 1.0),
                radius=dims["radius"],
                height=dims["length"],
            )
        if component.kind == "sphere":
            return pv.Sphere(radius=dims["radius"], center=component.center)
        height = max(2.0 * dims["outer_radius"], 0.01)
        outer = pv.Cylinder(
            center=component.center,
            direction=(0.0, 0.0, 1.0),
            radius=dims["outer_radius"],
            height=height,
            capping=False,
        )
        inner = pv.Cylinder(
            center=component.center,
            direction=(0.0, 0.0, 1.0),
            radius=dims["inner_radius"],
            height=height,
            capping=False,
        )
        return outer + inner
    if isinstance(component, Coil):
        dims = component.dims
        if component.kind == "loop":
            loop = pv.Circle(radius=dims["radius"])
            loop.translate(component.center, inplace=True)
            return loop
        return pv.Cylinder(
            center=component.center,
            direction=(0.0, 0.0, 1.0),
            radius=dims["outer_radius"],
            height=dims["length"],
            capping=False,
        )
    if isinstance(component, Steel):
        dims = component.dims
        if component.kind == "cylinder" and "radius" in dims and "length" in dims:
            return pv.Cylinder(
                center=component.center,
                direction=(0.0, 0.0, 1.0),
                radius=dims["radius"],
                height=dims["length"],
            )
        hx = 0.5 * dims.get("size_x", 0.02)
        hy = 0.5 * dims.get("size_y", 0.02)
        hz = 0.5 * dims.get("size_z", 0.02)
        return pv.Box(bounds=(cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz))
    return pv.Sphere(radius=0.03, center=component.center)


def scene_extent(component_meshes: Sequence[tuple[str, Any]], points: np.ndarray) -> float:
    """Return the bounding-box diagonal of component meshes and probe ``points``."""
    coords: list[np.ndarray] = []
    if len(points):
        coords.append(points)
    for _, mesh in component_meshes:
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        coords.append(np.array([[xmin, ymin, zmin], [xmax, ymax, zmax]], dtype=float))
    if not coords:
        return 1.0
    stacked = np.vstack(coords)
    span = np.max(stacked, axis=0) - np.min(stacked, axis=0)
    diag = float(np.linalg.norm(span))
    return diag if diag > 0.0 else 1.0


def scene_bounds(
    component_meshes: Sequence[tuple[str, Any]], points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return padded ``(lo, hi)`` 3D scene bounds covering components and probe points."""
    coords: list[np.ndarray] = []
    if len(points):
        coords.append(np.asarray(points, dtype=float).reshape(-1, 3))
    for _, mesh in component_meshes:
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        coords.append(np.array([[xmin, ymin, zmin], [xmax, ymax, zmax]], dtype=float))
    if not coords:
        return np.array([-0.5, -0.5, -0.5], dtype=float), np.array([0.5, 0.5, 0.5], dtype=float)
    stacked = np.vstack(coords)
    raw_lo = np.min(stacked, axis=0)
    raw_hi = np.max(stacked, axis=0)
    mid = 0.5 * (raw_lo + raw_hi)
    span = raw_hi - raw_lo
    max_span = float(np.max(span))
    if max_span <= 0.0:
        max_span = 1.0
    half = np.maximum(0.5 * span, 0.25 * max_span) * 1.25
    return mid - half, mid + half


def case_scene_bounds(pv: Any, case: Case) -> tuple[np.ndarray, np.ndarray]:
    """Return padded ``(lo, hi)`` 3D scene bounds for ``case`` components and probes."""
    component_meshes = [
        (getattr(component, "name", "") or f"#{idx}", component_mesh(pv, component))
        for idx, component in enumerate(case.components)
    ]
    points = np.array([probe.point for probe in case.probes], dtype=float)
    return scene_bounds(component_meshes, points)


def engine_supports_sampling(engine: Any) -> bool:
    """Return ``True`` when ``engine`` exposes a callable ``sample(case, points)`` method."""
    return callable(getattr(engine, "sample", None))


def sample_b_and_magnitude(
    engine: Any, case: Case, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``B`` in tesla via ``engine.sample`` and return ``(B_vectors, |B|)``."""
    field = np.asarray(engine.sample(case, points), dtype=float).reshape(-1, 3)
    magnitude = np.linalg.norm(field, axis=1)
    return field, magnitude


def build_slice_dataset(
    pv: Any,
    engine: Any,
    case: Case,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    axis: str,
    offset: float | None,
    resolution: int,
) -> tuple[Any, np.ndarray, np.ndarray, str]:
    """Build a PyVista ``StructuredGrid`` slice plane sampled through ``engine.sample``."""
    axis_key = axis.strip().lower()
    axis_map = {"x": (0, 1, 2), "y": (1, 0, 2), "z": (2, 0, 1)}
    if axis_key not in axis_map:
        raise ValueError(f"slice_axis must be 'x', 'y', or 'z', got {axis!r}")
    res = int(resolution)
    if res < 2:
        raise ValueError(f"slice_resolution must be >= 2, got {resolution}")

    fixed_idx, u_idx, v_idx = axis_map[axis_key]
    plane_offset = float(0.5 * (lo[fixed_idx] + hi[fixed_idx])) if offset is None else float(offset)

    u_vals = np.linspace(float(lo[u_idx]), float(hi[u_idx]), res)
    v_vals = np.linspace(float(lo[v_idx]), float(hi[v_idx]), res)
    u_grid, v_grid = np.meshgrid(u_vals, v_vals, indexing="ij")

    coords: list[np.ndarray] = [
        np.empty((res, res, 1), dtype=float),
        np.empty((res, res, 1), dtype=float),
        np.empty((res, res, 1), dtype=float),
    ]
    coords[fixed_idx] = np.full((res, res, 1), plane_offset, dtype=float)
    coords[u_idx] = u_grid[:, :, None]
    coords[v_idx] = v_grid[:, :, None]

    grid = pv.StructuredGrid(coords[0], coords[1], coords[2])
    slice_points = np.asarray(grid.points, dtype=float).copy()
    field, magnitude = sample_b_and_magnitude(engine, case, slice_points)
    grid.point_data["B"] = field
    grid.point_data["B_magnitude"] = magnitude
    title = f"|B| ({QUANTITY_UNITS['B']})"
    return grid, slice_points, magnitude, title


def default_streamline_seeds(case: Case, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Return case probe coordinates when present, otherwise a 3x3 mid-plane seed grid."""
    if case.probes:
        return np.array([probe.point for probe in case.probes], dtype=float).reshape(-1, 3)
    xs = np.linspace(float(lo[0] + 0.2 * (hi[0] - lo[0])), float(hi[0] - 0.2 * (hi[0] - lo[0])), 3)
    ys = np.linspace(float(lo[1] + 0.2 * (hi[1] - lo[1])), float(hi[1] - 0.2 * (hi[1] - lo[1])), 3)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = np.full_like(gx, float(0.5 * (lo[2] + hi[2])))
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def unit_field_directions(
    engine: Any, case: Case, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(unit_B, valid_mask)`` at ``points``, marking zero/non-finite fields invalid."""
    field, mag = sample_b_and_magnitude(engine, case, points)
    valid = np.all(np.isfinite(field), axis=1) & np.isfinite(mag) & (mag > 0.0)
    dirs = np.zeros_like(field)
    dirs[valid] = field[valid] / mag[valid, None]
    return dirs, valid


def build_streamline_dataset(
    pv: Any,
    engine: Any,
    case: Case,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    steps: int,
    seeds: Any | None,
) -> tuple[Any, np.ndarray]:
    """Integrate magnetic field lines with batched RK4 and return ``(PolyData, seeds)``."""
    seed_arr = (
        default_streamline_seeds(case, lo, hi)
        if seeds is None
        else np.asarray(seeds, dtype=float).reshape(-1, 3)
    )
    if len(seed_arr) == 0:
        return pv.PolyData(), seed_arr

    extent = float(np.linalg.norm(hi - lo))
    if extent <= 0.0:
        extent = 1.0
    step_size = extent / 100.0
    n_steps = max(1, int(steps))

    lines: list[list[np.ndarray]] = [[seed.copy()] for seed in seed_arr]
    active_ids = np.arange(len(seed_arr), dtype=int)
    pos = seed_arr.copy()

    for _ in range(n_steps):
        if len(active_ids) == 0:
            break
        k1, ok1 = unit_field_directions(engine, case, pos)
        if not np.any(ok1):
            break
        active_ids, pos, k1 = active_ids[ok1], pos[ok1], k1[ok1]

        k2, ok2 = unit_field_directions(engine, case, pos + 0.5 * step_size * k1)
        if not np.any(ok2):
            break
        active_ids, pos, k1, k2 = active_ids[ok2], pos[ok2], k1[ok2], k2[ok2]

        k3, ok3 = unit_field_directions(engine, case, pos + 0.5 * step_size * k2)
        if not np.any(ok3):
            break
        active_ids, pos, k1, k2, k3 = (
            active_ids[ok3],
            pos[ok3],
            k1[ok3],
            k2[ok3],
            k3[ok3],
        )

        k4, ok4 = unit_field_directions(engine, case, pos + step_size * k3)
        if not np.any(ok4):
            break
        active_ids, pos, k1, k2, k3, k4 = (
            active_ids[ok4],
            pos[ok4],
            k1[ok4],
            k2[ok4],
            k3[ok4],
            k4[ok4],
        )

        p_next = pos + (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        in_bounds = np.all(np.isfinite(p_next), axis=1) & np.all(
            (p_next >= lo) & (p_next <= hi), axis=1
        )
        if not np.any(in_bounds):
            break
        active_ids = active_ids[in_bounds]
        pos = p_next[in_bounds]
        for idx, pt in zip(active_ids, pos, strict=True):
            lines[int(idx)].append(pt.copy())

    valid_lines = [np.vstack(pts) for pts in lines if len(pts) >= 2]
    if not valid_lines:
        return pv.PolyData(), seed_arr

    all_points = np.vstack(valid_lines)
    connectivity: list[int] = []
    offset = 0
    for line_pts in valid_lines:
        count = len(line_pts)
        connectivity.append(count)
        connectivity.extend(range(offset, offset + count))
        offset += count
    poly = pv.PolyData(all_points, lines=np.asarray(connectivity, dtype=np.int64))
    return poly, seed_arr


def build_iso_dataset(
    pv: Any,
    engine: Any,
    case: Case,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    resolution: int,
    iso_value: float | None,
) -> tuple[Any, np.ndarray, np.ndarray, float | None, Any, str]:
    """Sample ``|B|`` on a 3D ``ImageData`` grid and extract an iso-surface ``PolyData``."""
    res = int(resolution)
    if res < 2:
        raise ValueError(f"volume_resolution must be >= 2, got {resolution}")

    spacing = (hi - lo) / float(res - 1)
    volume = pv.ImageData(
        dimensions=(res, res, res),
        spacing=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
        origin=(float(lo[0]), float(lo[1]), float(lo[2])),
    )
    volume_points = np.asarray(volume.points, dtype=float).copy()
    _, volume_values = sample_b_and_magnitude(engine, case, volume_points)
    volume.point_data["B_magnitude"] = volume_values
    title = f"|B| ({QUANTITY_UNITS['B']})"

    finite_vals = volume_values[np.isfinite(volume_values)]
    chosen: float | None
    if iso_value is None:
        if len(finite_vals):
            p = float(np.percentile(finite_vals, ISO_AUTO_PERCENTILE))
            vmin = float(np.min(finite_vals))
            vmax = float(np.max(finite_vals))
            if vmin < p < vmax:
                chosen = p
            elif vmin < vmax:
                chosen = 0.5 * (vmin + vmax)
            else:
                chosen = None
        else:
            chosen = None
    else:
        chosen = float(iso_value)

    if chosen is not None and len(finite_vals):
        iso_mesh = volume.contour([chosen], scalars="B_magnitude")
    else:
        iso_mesh = pv.PolyData()
    return volume, volume_points, volume_values, chosen, iso_mesh, title


# Underscore aliases retained so gui.py and callers share one definition with zero duplication.
_component_mesh = component_mesh
_scene_extent = scene_extent
_scene_bounds = scene_bounds
_case_scene_bounds = case_scene_bounds
_engine_supports_sampling = engine_supports_sampling
_sample_b_and_magnitude = sample_b_and_magnitude
_build_slice_dataset = build_slice_dataset
_default_streamline_seeds = default_streamline_seeds
_unit_field_directions = unit_field_directions
_build_streamline_dataset = build_streamline_dataset
_build_iso_dataset = build_iso_dataset


def populate_plotter(
    plotter: Any,
    component_meshes: Sequence[tuple[str, Any]],
    *,
    component_styles: Sequence[tuple[str, float]] | None = None,
    slice_mesh: Any | None = None,
    slice_scalar_bar_title: str = "",
    streamline_mesh: Any | None = None,
    iso_mesh: Any | None = None,
    iso_scalar_bar_title: str = "",
    probe_mesh: Any | None = None,
    glyph_mesh: Any | None = None,
    scalar_bar_title: str = "",
    include_overlays: bool = True,
) -> None:
    """Populate a PyVista ``plotter`` with component geometry, FR-051 layers, and overlays."""
    for idx, (_, mesh) in enumerate(component_meshes):
        if component_styles is not None and idx < len(component_styles):
            color, opacity = component_styles[idx]
        else:
            color, opacity = _DEFAULT_COMPONENT_COLOR, _DEFAULT_COMPONENT_OPACITY
        plotter.add_mesh(mesh, color=color, opacity=opacity, show_edges=True)
    if slice_mesh is not None and slice_mesh.n_points > 0:
        plotter.add_mesh(
            slice_mesh,
            scalars="B_magnitude",
            cmap="viridis",
            opacity=0.85,
            scalar_bar_args={"title": slice_scalar_bar_title},
        )
    if streamline_mesh is not None and streamline_mesh.n_points > 0:
        plotter.add_mesh(streamline_mesh, color="gold", line_width=2)
    if iso_mesh is not None and iso_mesh.n_points > 0 and iso_mesh.n_cells > 0:
        if "B_magnitude" in iso_mesh.point_data:
            plotter.add_mesh(
                iso_mesh,
                scalars="B_magnitude",
                opacity=0.45,
                scalar_bar_args={"title": iso_scalar_bar_title},
            )
        else:
            plotter.add_mesh(iso_mesh, color="tomato", opacity=0.45)
    if not include_overlays:
        plotter.add_axes()
        plotter.reset_camera()
        return
    if probe_mesh is not None:
        if "value" in probe_mesh.point_data:
            plotter.add_mesh(
                probe_mesh,
                scalars="value",
                render_points_as_spheres=True,
                point_size=14,
                scalar_bar_args={"title": scalar_bar_title},
            )
        else:
            plotter.add_mesh(
                probe_mesh,
                color="crimson",
                render_points_as_spheres=True,
                point_size=12,
            )
    if glyph_mesh is not None and glyph_mesh.n_points > 0:
        plotter.add_mesh(glyph_mesh, color="darkorange")
    plotter.add_axes()
    plotter.reset_camera()


def png_unique_colours(path: str | Path) -> int:
    """Return the number of distinct pixel colours in a PNG file."""
    pv = _require_pyvista()
    image = pv.read(str(path))
    pixels = np.asarray(image.point_data["PNGImage"])
    if pixels.size == 0:
        return 0
    if pixels.ndim == 1:
        return int(np.unique(pixels).size)
    return int(np.unique(pixels.reshape(-1, pixels.shape[-1]), axis=0).shape[0])


def png_is_flat(path: str | Path) -> bool:
    """Return ``True`` when ``path`` is missing, empty, or has at most one unique pixel colour."""
    png_path = Path(path)
    if not png_path.is_file() or png_path.stat().st_size <= 0:
        return True
    return png_unique_colours(png_path) <= 1


def figure_links(paths: Sequence[Path], relative_to: str | Path) -> list[tuple[str, str]]:
    """Return ``(label, posix_relative_path)`` pairs for existing figure PNG files."""
    base_dir = Path(relative_to).resolve()
    labels_by_suffix = {f"-{key}.png": label for key, label in DEFAULT_FIGURE_SPECS}
    entries: list[tuple[str, str]] = []
    for idx, fig_path in enumerate(paths):
        if not fig_path.is_file():
            continue
        label = next(
            (text for suffix, text in labels_by_suffix.items() if fig_path.name.endswith(suffix)),
            DEFAULT_FIGURE_SPECS[idx][1] if idx < len(DEFAULT_FIGURE_SPECS) else fig_path.stem,
        )
        rel = Path(os.path.relpath(fig_path.resolve(), start=base_dir)).as_posix()
        entries.append((label, rel))
    return entries


def _render_single_layer(
    pv: Any,
    out_path: Path,
    component_meshes: Sequence[tuple[str, Any]],
    *,
    window_size: tuple[int, int],
    slice_mesh: Any | None = None,
    slice_scalar_bar_title: str = "",
    streamline_mesh: Any | None = None,
    iso_mesh: Any | None = None,
    iso_scalar_bar_title: str = "",
) -> Path:
    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    try:
        populate_plotter(
            plotter,
            component_meshes,
            slice_mesh=slice_mesh,
            slice_scalar_bar_title=slice_scalar_bar_title,
            streamline_mesh=streamline_mesh,
            iso_mesh=iso_mesh,
            iso_scalar_bar_title=iso_scalar_bar_title,
            include_overlays=False,
        )
        plotter.screenshot(str(out_path))
    finally:
        plotter.close()

    if not out_path.is_file() or out_path.stat().st_size <= 0:
        raise FigureError(f"offscreen figure render produced missing or empty PNG: {out_path}")
    if png_is_flat(out_path):
        raise FigureError(f"offscreen figure render produced a flat PNG: {out_path}")
    return out_path


def render_figures(
    case: Case,
    engine: Engine,
    out_dir: str | Path,
    stem: str | None = None,
    *,
    window_size: tuple[int, int] = (1024, 768),
) -> list[Path]:
    """Render the default FR-051 slice, streamline, and iso-surface PNGs offscreen.

    Returns the three written PNG paths ``[slice_path, streamlines_path, iso_path]``
    named ``<stem>-slice.png``, ``<stem>-streamlines.png``, and ``<stem>-iso.png``.
    """
    if not engine_supports_sampling(engine):
        engine_id = engine.capabilities().engine_id
        raise UnsupportedSamplerError(
            f"figures are not available on this engine ({engine_id}: no point sampler)"
        )

    file_stem = (case.name if stem is None else stem).strip()
    if not file_stem:
        raise ValueError("figure stem must be non-empty")

    pv = _require_pyvista()
    component_meshes = [
        (getattr(component, "name", "") or f"#{idx}", component_mesh(pv, component))
        for idx, component in enumerate(case.components)
    ]
    points = np.array([probe.point for probe in case.probes], dtype=float)
    lo, hi = scene_bounds(component_meshes, points)

    defaults = VisualOptions(
        show_slice=True,
        slice_axis="z",
        slice_offset=None,
        show_streamlines=True,
        show_iso=True,
        iso_value=None,
    )
    slice_mesh, _, _, slice_title = build_slice_dataset(
        pv,
        engine,
        case,
        lo,
        hi,
        axis=defaults.slice_axis,
        offset=defaults.slice_offset,
        resolution=defaults.slice_resolution,
    )
    streamline_mesh, _ = build_streamline_dataset(
        pv,
        engine,
        case,
        lo,
        hi,
        steps=defaults.streamline_steps,
        seeds=defaults.streamline_seeds,
    )
    _, _, _, _, iso_mesh, iso_title = build_iso_dataset(
        pv,
        engine,
        case,
        lo,
        hi,
        resolution=defaults.volume_resolution,
        iso_value=defaults.iso_value,
    )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    slice_path = _render_single_layer(
        pv,
        target_dir / f"{file_stem}-slice.png",
        component_meshes,
        window_size=window_size,
        slice_mesh=slice_mesh,
        slice_scalar_bar_title=slice_title,
    )
    streamlines_path = _render_single_layer(
        pv,
        target_dir / f"{file_stem}-streamlines.png",
        component_meshes,
        window_size=window_size,
        streamline_mesh=streamline_mesh,
    )
    iso_path = _render_single_layer(
        pv,
        target_dir / f"{file_stem}-iso.png",
        component_meshes,
        window_size=window_size,
        iso_mesh=iso_mesh,
        iso_scalar_bar_title=iso_title,
    )
    return [slice_path, streamlines_path, iso_path]
