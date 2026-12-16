"""Tier 2 3D Elmer finite-element engine implementing the MagWave Engine protocol."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ...cad.manifest import DEFECT_BLOCKING_KINDS
from ...cad.roles import describe_defect
from ...cases import AssemblyRegion, Case, Coil, Magnet, Permeable, SurfaceAverage, UniformField
from ...materials import load_library
from ...materials.nonlinear import validate_bh_table
from ...units import MU0
from ..base import (
    E_CAD_MANIFEST_DEFECTS,
    Capabilities,
    ConvergenceInfo,
    EngineError,
    Problem,
    Result,
    Sample,
    pick,
    raise_on_errors,
)
from .deck import (
    assembly_sif,
    loop_sif,
    sphere_magnet_sif,
    sphere_nonlinear_uniform_field_sif,
    sphere_uniform_field_sif,
    uniform_field_sif,
)
from .mesh import (
    node_at,
    validate_layer_overrides,
    write_assembly_mesh,
    write_box_mesh,
    write_ogrid_mesh,
    write_sphere_box_mesh,
)
from .runtime import (
    DEFAULT_IMAGE,
    ElmerUnavailableError,
    _one_line,
    ensure_docker_image,
    format_provenance,
    image_digest,
    nonlinear_convergence_from_log,
    solver_convergence_from_log,
    solver_version_from_log,
)
from .vtu import read_nodal_vectors

ENGINE_ID = "elmer"
RUNG = "Tier 2"
MATERIAL_MODELS = ("linear", "nonlinear")
DEFAULT_MAX_ITERATIONS = 50
DEFAULT_NONLINEAR_TOL = 1e-8
DEFAULT_NEWTON_AFTER_ITERATIONS = 1
DEFAULT_RELAXATION_FACTOR = 1.0

E_REQUIRES_FULL_3D = "E_REQUIRES_FULL_3D"
E_UNSUPPORTED_SOURCE = "E_UNSUPPORTED_SOURCE_TYPE"
E_UNSUPPORTED_QUANTITY = "E_UNSUPPORTED_QUANTITY"
E_UNSUPPORTED_MATERIAL = "E_UNSUPPORTED_MATERIAL"
E_PROBE_OFF_MESH = "E_PROBE_OFF_MESH"
E_ELMER_UNAVAILABLE = "E_ELMER_UNAVAILABLE"
E_ELMER_FAILED = "E_ELMER_FAILED"
E_NOT_CONVERGED = "E_NOT_CONVERGED"
E_MESH_UNDER_RESOLVED = "E_MESH_UNDER_RESOLVED"

ASSEMBLY_DOCKER_FLAGS: tuple[str, ...] = (
    "--env",
    "OMP_NUM_THREADS=1",
    "--ulimit",
    "stack=-1",
)

_RADIAL_FACTORS: tuple[float, ...] = (
    0.42,
    0.60,
    0.80,
    0.90,
    0.95,
    1.00,
    1.05,
    1.10,
    1.25,
    1.50,
    1.90,
    2.40,
    3.00,
    3.80,
    5.00,
    6.50,
    8.50,
    11.0,
    14.5,
    20.0,
)
_AXIAL_FACTORS: tuple[float, ...] = (
    0.20,
    0.35,
    0.50,
    0.75,
    1.00,
    1.30,
    1.70,
    2.20,
    2.90,
    3.80,
    5.00,
    6.50,
    8.50,
    11.0,
    14.5,
    20.0,
)
_SPHERE_FACE_BASE = 12


def _merge_levels(
    base: list[float],
    required: list[float],
    *,
    min_gap: float,
    tol: float = 1e-12,
) -> list[float]:
    clean_req: list[float] = []
    for val in sorted(required):
        if not clean_req or abs(val - clean_req[-1]) > tol:
            clean_req.append(val)

    merged = list(clean_req)
    for val in base:
        if any(abs(val - req) < min_gap for req in clean_req):
            continue
        merged.append(val)

    merged.sort()
    deduped: list[float] = []
    for val in merged:
        if not deduped or abs(val - deduped[-1]) > tol:
            deduped.append(val)
    return deduped


def _refine_near_levels(
    levels: list[float],
    *,
    limit: float,
    factor: int,
) -> list[float]:
    """Split every interval whose upper bound is ``<= limit`` into ``factor`` equal parts."""
    if factor == 1 or len(levels) < 2:
        return list(levels)
    refined = [levels[0]]
    for low, high in zip(levels, levels[1:], strict=False):
        if high <= limit + 1e-12:
            for j in range(1, factor):
                refined.append(low + (high - low) * j / factor)
        refined.append(high)
    return refined


_AXIS_INDEX: dict[str, int] = {"x": 0, "y": 1, "z": 2}


def _surface_average_points(
    avg: SurfaceAverage,
    n0: int,
    n1: int,
) -> tuple[list[float], list[float], list[tuple[float, float, float]]]:
    """Cell-centre sample grid for ``avg`` at ``n0 x n1`` points.

    Samples sit at the centres of ``n0`` (resp. ``n1``) equal sub-intervals of the
    declared extent, never on the extent boundary where the steel/air face makes
    tangential B discontinuous. Sampling on the boundary blends steel and air nodal
    values and is what made round one's mean depend on the sample density.
    """
    ax_idx = _AXIS_INDEX[avg.axis]
    rem_axes = [idx for idx in (0, 1, 2) if idx != ax_idx]
    (u0, u1), (v0, v1) = avg.extent
    u_vals = [u0 + (u1 - u0) * (i + 0.5) / n0 for i in range(n0)]
    v_vals = [v0 + (v1 - v0) * (j + 0.5) / n1 for j in range(n1)]
    points_3d: list[tuple[float, float, float]] = []
    at_val = float(avg.at)
    for u in u_vals:
        for v in v_vals:
            coords = [0.0, 0.0, 0.0]
            coords[ax_idx] = at_val
            coords[rem_axes[0]] = u
            coords[rem_axes[1]] = v
            points_3d.append((coords[0], coords[1], coords[2]))
    return u_vals, v_vals, points_3d


def _surface_average_grid(
    avg: SurfaceAverage,
) -> tuple[list[float], list[float], list[tuple[float, float, float]]]:
    """Return ``(u_vals, v_vals, points_3d)`` for ``avg`` at its declared density."""
    n0, n1 = avg.samples
    return _surface_average_points(avg, n0, n1)


def _vectorized_node_indices(
    points: np.ndarray,
    targets: Sequence[tuple[float, float, float]],
    tol: float = 1e-12,
) -> list[int]:
    """Return 0-based mesh node indices matching ``targets`` within ``tol``."""
    indices: list[int] = []
    px_col = points[:, 0]
    py_col = points[:, 1]
    pz_col = points[:, 2]
    for target in targets:
        px, py, pz = float(target[0]), float(target[1]), float(target[2])
        cand_mask = (
            (np.abs(px_col - px) <= tol)
            & (np.abs(py_col - py) <= tol)
            & (np.abs(pz_col - pz) <= tol)
        )
        cand_idx = np.flatnonzero(cand_mask)
        if cand_idx.size > 0:
            diffs = points[cand_idx] - np.array([px, py, pz], dtype=np.float64)
            dists = np.linalg.norm(diffs, axis=1)
            local_best = int(np.argmin(dists))
            best_dist = float(dists[local_best])
            if best_dist <= tol:
                indices.append(int(cand_idx[local_best]))
                continue
        else:
            dists_all = np.linalg.norm(points - np.array([px, py, pz], dtype=np.float64), axis=1)
            best_dist = float(np.min(dists_all))
        raise RuntimeError(
            f"probe point {target!r} is not an exact mesh node "
            f"(nearest node distance {best_dist:.3e} m > tol {tol:.3e} m)"
        )
    return indices


def _trilinear_sample(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray,
    point: Sequence[float],
) -> np.ndarray:
    """Trilinearly interpolate a nodal 3-vector field on a tensor-product grid."""
    if isinstance(axis_lines, Mapping):
        gx = np.asarray(axis_lines["x"], dtype=np.float64)
        gy = np.asarray(axis_lines["y"], dtype=np.float64)
        gz = np.asarray(axis_lines["z"], dtype=np.float64)
    else:
        gx = np.asarray(axis_lines[0], dtype=np.float64)
        gy = np.asarray(axis_lines[1], dtype=np.float64)
        gz = np.asarray(axis_lines[2], dtype=np.float64)

    nx1, ny1, nz1 = gx.size, gy.size, gz.size
    if nx1 < 2 or ny1 < 2 or nz1 < 2:
        raise ValueError("each axis in axis_lines must contain at least 2 grid lines")

    field = np.asarray(b_nodal, dtype=np.float64).reshape((nx1, ny1, nz1, 3))
    px, py, pz = float(point[0]), float(point[1]), float(point[2])

    def _bracket(coords: np.ndarray, val: float) -> tuple[int, float]:
        idx = int(np.searchsorted(coords, val, side="right")) - 1
        idx = max(0, min(idx, coords.size - 2))
        span = float(coords[idx + 1] - coords[idx])
        frac = (val - float(coords[idx])) / span if span > 0.0 else 0.0
        return idx, max(0.0, min(1.0, frac))

    ix, tx = _bracket(gx, px)
    iy, ty = _bracket(gy, py)
    iz, tz = _bracket(gz, pz)

    c000 = field[ix, iy, iz]
    c100 = field[ix + 1, iy, iz]
    c010 = field[ix, iy + 1, iz]
    c110 = field[ix + 1, iy + 1, iz]
    c001 = field[ix, iy, iz + 1]
    c101 = field[ix + 1, iy, iz + 1]
    c011 = field[ix, iy + 1, iz + 1]
    c111 = field[ix + 1, iy + 1, iz + 1]

    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx

    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty

    return np.asarray(c0 * (1.0 - tz) + c1 * tz, dtype=np.float64)


def _assembly_resolution_counts(
    regions: Sequence[AssemblyRegion],
    mesh_info: Mapping[str, Any],
) -> tuple[int | None, int | None]:
    pole = next((reg for reg in regions if reg.name == "pole"), None)
    if pole is None:
        return None, None
    pole_thickness_cells = int(mesh_info["region_cells"]["pole"][1])
    pole_max_x = max(float(box[1]) for box in pole.boxes)
    coil_min_xs = [
        float(box[0])
        for reg in regions
        if reg.role == "coil"
        for box in reg.boxes
        if float(box[0]) > pole_max_x - 1e-12
    ]
    if not coil_min_xs:
        return pole_thickness_cells, None
    nearest_coil_min_x = min(coil_min_xs)
    gx = mesh_info["axis_lines"]["x"]
    x_mids = [0.5 * (gx[i] + gx[i + 1]) for i in range(len(gx) - 1)]
    gap_cells = sum(1 for xm in x_mids if pole_max_x <= xm <= nearest_coil_min_x)
    return pole_thickness_cells, gap_cells


class ElmerEngine:
    """Tier 2 3D magnetostatics solver driving Elmer WhitneyAVSolver via Docker.

    The adapter's structured meshes are built from fixed level ladders, and
    ``mesh_resolution = r`` refines the discretisation of everything that carries
    the solution near the source (ring/core azimuthal count, near-field radial and
    axial ladders up to ``4 * a``, and the conductor cross-section). Level ``1``
    is Phase A1's baseline mesh.
    """

    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        *,
        allow_pull: bool = False,
        wire_half_thickness: float | None = None,
        n_side: int = 12,
        mesh_resolution: int = 1,
        material_model: str = "linear",
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        tol: float = DEFAULT_NONLINEAR_TOL,
        relaxation_factor: float = DEFAULT_RELAXATION_FACTOR,
        newton_after_iterations: int = DEFAULT_NEWTON_AFTER_ITERATIONS,
        box_half_extent: float | None = None,
        inner_box_half: float | None = None,
        assembly_element_size: float | None = None,
        assembly_layer_overrides: Sequence[tuple[int, float, float, int]] = (),
        solve_timeout_s: int = 900,
        assembly_linear_tolerance: float = 1e-3,
        assembly_linear_max_iterations: int = 4000,
        nonlinear_tolerance: float = DEFAULT_NONLINEAR_TOL,
    ) -> None:
        """Configure the Tier 2 Elmer engine.

        ``mesh_resolution`` refines the structured near-source discretisation: the
        adapter's structured meshes are built from fixed level ladders, and
        ``mesh_resolution = r`` scales ``n_side`` by ``r``, splits near-field radial
        and axial ladder intervals with upper bound ``<= 4 * a`` into ``r`` equal
        parts, and discretises the conductor cross-section into ``4 * r`` axial
        parts across ``[-w, w]`` and ``2 * r`` radial parts across ``[a - w, a + w]``.
        Level ``1`` reproduces Phase A1's mesh byte-for-byte.

        ``assembly_element_size`` overrides ``case.assembly.element_size`` (metres) for
        multi-body tensor-grid assembly meshes. ``assembly_layer_overrides`` is purely a
        meshing control (never physics): each ``(axis, lo, hi, cells)`` tuple forces an
        adjacent-face interval ``[lo, hi]`` on ``axis`` (0/1/2 for x/y/z) to be subdivided
        into exactly ``cells`` layers, e.g. to resolve an air clearance beneath a Maxwell-stress
        surface where default body sizing would leave one layer. ``solve_timeout_s`` sets the
        Docker solver timeout (seconds, default 900) for assembly solves.
        """
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"image must be a non-empty string, got {image!r}")
        if wire_half_thickness is not None and (
            isinstance(wire_half_thickness, bool)
            or not isinstance(wire_half_thickness, int | float)
            or not math.isfinite(float(wire_half_thickness))
            or float(wire_half_thickness) <= 0.0
        ):
            raise ValueError(
                f"wire_half_thickness must be positive and finite, got {wire_half_thickness!r}"
            )
        if isinstance(n_side, bool) or not isinstance(n_side, int) or n_side < 2 or n_side % 2 != 0:
            raise ValueError(f"n_side must be an even integer >= 2, got {n_side!r}")
        if (
            isinstance(mesh_resolution, bool)
            or not isinstance(mesh_resolution, int)
            or mesh_resolution < 1
        ):
            raise ValueError(f"mesh_resolution must be an integer >= 1, got {mesh_resolution!r}")
        if material_model not in MATERIAL_MODELS:
            raise ValueError(
                f"material_model must be one of {MATERIAL_MODELS}, got {material_model!r}"
            )
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")
        if (
            isinstance(tol, bool)
            or not isinstance(tol, int | float)
            or not math.isfinite(float(tol))
            or float(tol) <= 0.0
        ):
            raise ValueError(f"tol must be positive and finite, got {tol!r}")
        if (
            isinstance(relaxation_factor, bool)
            or not isinstance(relaxation_factor, int | float)
            or not math.isfinite(float(relaxation_factor))
            or float(relaxation_factor) <= 0.0
            or float(relaxation_factor) > 1.0
        ):
            raise ValueError(f"relaxation_factor must be in (0, 1], got {relaxation_factor!r}")
        if (
            isinstance(newton_after_iterations, bool)
            or not isinstance(newton_after_iterations, int)
            or newton_after_iterations < 0
        ):
            raise ValueError(
                f"newton_after_iterations must be an integer >= 0, got {newton_after_iterations!r}"
            )
        if box_half_extent is not None and (
            isinstance(box_half_extent, bool)
            or not isinstance(box_half_extent, int | float)
            or not math.isfinite(float(box_half_extent))
            or float(box_half_extent) <= 0.0
        ):
            raise ValueError(
                f"box_half_extent must be positive and finite, got {box_half_extent!r}"
            )
        if inner_box_half is not None and (
            isinstance(inner_box_half, bool)
            or not isinstance(inner_box_half, int | float)
            or not math.isfinite(float(inner_box_half))
            or float(inner_box_half) <= 0.0
        ):
            raise ValueError(f"inner_box_half must be positive and finite, got {inner_box_half!r}")
        if assembly_element_size is not None and (
            isinstance(assembly_element_size, bool)
            or not isinstance(assembly_element_size, int | float)
            or not math.isfinite(float(assembly_element_size))
            or float(assembly_element_size) <= 0.0
        ):
            raise ValueError(
                f"assembly_element_size must be positive and finite, got {assembly_element_size!r}"
            )
        if (
            isinstance(solve_timeout_s, bool)
            or not isinstance(solve_timeout_s, int)
            or solve_timeout_s < 1
        ):
            raise ValueError(f"solve_timeout_s must be an integer >= 1, got {solve_timeout_s!r}")
        if (
            isinstance(nonlinear_tolerance, bool)
            or not isinstance(nonlinear_tolerance, int | float)
            or not math.isfinite(float(nonlinear_tolerance))
            or float(nonlinear_tolerance) <= 0.0
        ):
            raise ValueError(
                f"nonlinear_tolerance must be positive and finite, got {nonlinear_tolerance!r}"
            )

        self._image = image.strip()
        self._allow_pull = bool(allow_pull)
        self._wire_half_thickness = (
            None if wire_half_thickness is None else float(wire_half_thickness)
        )
        self._n_side = int(n_side)
        self._mesh_resolution = int(mesh_resolution)
        self._material_model = material_model
        self._max_iterations = int(max_iterations)
        self._tol = float(tol)
        self._nonlinear_tolerance = float(nonlinear_tolerance)
        self._relaxation_factor = float(relaxation_factor)
        self._newton_after_iterations = int(newton_after_iterations)
        self._box_half_extent = None if box_half_extent is None else float(box_half_extent)
        self._inner_box_half = None if inner_box_half is None else float(inner_box_half)
        self._assembly_element_size = (
            None if assembly_element_size is None else float(assembly_element_size)
        )
        self._assembly_layer_overrides = validate_layer_overrides(assembly_layer_overrides)
        self._solve_timeout_s = int(solve_timeout_s)
        self._assembly_linear_tolerance = float(assembly_linear_tolerance)
        self._assembly_linear_max_iterations = int(assembly_linear_max_iterations)
        self._version = "ElmerSolver (pinned at solve time)"

    @property
    def mesh_resolution(self) -> int:
        """Structured near-field mesh refinement factor (1 is Phase A1's baseline mesh)."""
        return self._mesh_resolution

    @property
    def material_model(self) -> str:
        """Selected permeable material law (``'linear'`` or ``'nonlinear'``)."""
        return self._material_model

    @property
    def max_iterations(self) -> int:
        """Maximum nonlinear iterations allowed for nonlinear solves."""
        return self._max_iterations

    @property
    def tol(self) -> float:
        """Relative change convergence tolerance for nonlinear solves."""
        return self._tol

    @property
    def nonlinear_tolerance(self) -> float:
        """Relative change convergence tolerance for nonlinear assembly solves."""
        return self._nonlinear_tolerance

    @property
    def relaxation_factor(self) -> float:
        """Nonlinear relaxation factor in ``(0, 1]``."""
        return self._relaxation_factor

    @property
    def newton_after_iterations(self) -> int:
        """Picard iterations before switching to Newton linearization."""
        return self._newton_after_iterations

    @property
    def box_half_extent(self) -> float | None:
        """Optional explicit half-extent [m] of the enclosing box for sphere magnets."""
        return self._box_half_extent

    @property
    def inner_box_half(self) -> float | None:
        """Optional fixed inner box half-extent [m] for nested truncation sweeps."""
        return self._inner_box_half

    @property
    def assembly_element_size(self) -> float | None:
        """Optional element size override [m] for multi-body assembly meshes."""
        return self._assembly_element_size

    @property
    def assembly_layer_overrides(self) -> tuple[tuple[int, float, float, int], ...]:
        """Optional per-axis ``(axis, lo, hi, cells)`` meshing overrides for assemblies."""
        return self._assembly_layer_overrides

    @property
    def solve_timeout_s(self) -> int:
        """Docker solver timeout [s] for assembly solves."""
        return self._solve_timeout_s

    def capabilities(self) -> Capabilities:
        return Capabilities(
            engine_id=ENGINE_ID,
            rung=RUNG,
            source_types=frozenset({"coil", "magnet", "uniform_field"}),
            magnet_kinds=frozenset({"sphere"}),
            coil_kinds=frozenset({"loop"}),
            quantities=frozenset({"B"}),
            force_methods=(),
            engine_version=self._version,
            materials=frozenset({"air", "linear_permeable", "nonlinear_permeable"}),
        )

    def validate(self, case: Case) -> list[Problem]:
        """Validate ``case`` against Tier 2 Phase A2 capabilities."""
        problems: list[Problem] = []

        # 1. Explicit full-3D symmetry requirement.
        if case.frame.symmetry != "none":
            problems.append(
                Problem(
                    E_REQUIRES_FULL_3D,
                    f"{case.name}: case declares frame.symmetry={case.frame.symmetry!r}; "
                    "the Elmer adapter meshes a fully 3D domain and will not revolve an "
                    "axisymmetric case. Declare frame.symmetry='none' to run --engine elmer.",
                    "error",
                )
            )

        # 2. Manifest defects and unsupported manifest body roles.
        if case.manifest is not None:
            for defect in case.manifest.defects:
                severity = "error" if defect.kind in DEFECT_BLOCKING_KINDS else "warning"
                problems.append(
                    Problem(
                        E_CAD_MANIFEST_DEFECTS,
                        f"{case.name}: CAD manifest defect: {describe_defect(case.manifest, defect)}",
                        severity,
                    )
                )
            for body in case.manifest.bodies:
                if body.role not in ("air", "symmetry_plane"):
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: manifest body #{body.index} ({body.display_name}) has "
                            f"role {body.role!r}; Phase A2 supports explicit sphere cases only",
                            "error",
                        )
                    )

        if case.assembly is not None:
            return self._validate_assembly(case, problems)

        # 3. Component kinds: exactly one source (UniformField, single-turn loop Coil, or
        #    sphere Magnet) and at most one Permeable sphere paired with UniformField.
        component_kind_errors = False
        sources: list[UniformField | Coil | Magnet] = []
        permeables: list[tuple[int, Permeable]] = []
        for index, component in enumerate(case.components):
            if isinstance(component, UniformField):
                sources.append(component)
                continue
            if isinstance(component, Coil):
                if component.kind != "loop":
                    component_kind_errors = True
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_SOURCE,
                            f"{case.name}: component #{index} ({type(component).__name__}) has "
                            f"kind={component.kind!r}; Phase A2 supports 'loop' coils only",
                            "error",
                        )
                    )
                else:
                    sources.append(component)
                continue
            if isinstance(component, Magnet):
                if component.kind != "sphere":
                    component_kind_errors = True
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_SOURCE,
                            f"{case.name}: component #{index} ({type(component).__name__}) has "
                            f"kind={component.kind!r}; ElmerEngine supports 'sphere' magnets only",
                            "error",
                        )
                    )
                    continue
                sources.append(component)
                if component.demag_curve is not None:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: component #{index} ({component.name or 'magnet'}) "
                            f"declares demag_curve={component.demag_curve!r}; ElmerEngine supports "
                            "linear permanent magnetisation only",
                            "error",
                        )
                    )
                    continue
                if self._material_model == "nonlinear":
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: component #{index} ({component.name or 'magnet'}) "
                            "cannot run with material_model='nonlinear'; permanent magnets use "
                            "linear recoil permeability",
                            "error",
                        )
                    )
                    continue
                radius = float(component.dims["radius"])
                cx, cy, cz = component.center
                max_probe_coord = max(
                    (
                        max(
                            abs(p.point[0] - cx),
                            abs(p.point[1] - cy),
                            abs(p.point[2] - cz),
                        )
                        for p in case.probes
                    ),
                    default=0.0,
                )
                if self._box_half_extent is not None:
                    if self._box_half_extent <= radius:
                        problems.append(
                            Problem(
                                E_UNSUPPORTED_SOURCE,
                                f"{case.name}: box_half_extent={self._box_half_extent:g} m must "
                                f"exceed sphere radius={radius:g} m",
                                "error",
                            )
                        )
                        continue
                    if max_probe_coord >= self._box_half_extent:
                        problems.append(
                            Problem(
                                E_PROBE_OFF_MESH,
                                f"{case.name}: probe coordinate {max_probe_coord:g} m lies on or "
                                f"outside box_half_extent={self._box_half_extent:g} m",
                                "error",
                            )
                        )
                        continue
                resolved_box_half = (
                    self._box_half_extent
                    if self._box_half_extent is not None
                    else max(10.0 * radius, 2.0 * max_probe_coord)
                )
                if self._inner_box_half is not None:
                    if not (radius < self._inner_box_half <= resolved_box_half):
                        problems.append(
                            Problem(
                                E_UNSUPPORTED_SOURCE,
                                f"{case.name}: inner_box_half={self._inner_box_half:g} m must "
                                f"satisfy radius < inner_box_half <= box_half ({resolved_box_half:g} m)",
                                "error",
                            )
                        )
                        continue
                    for p in case.probes:
                        pr = math.sqrt(
                            (p.point[0] - cx) ** 2 + (p.point[1] - cy) ** 2 + (p.point[2] - cz) ** 2
                        )
                        if pr > radius and pr >= self._inner_box_half:
                            problems.append(
                                Problem(
                                    E_PROBE_OFF_MESH,
                                    f"{case.name}: exterior probe {p.point} at radius {pr:g} m "
                                    f"is not strictly inside inner_box_half={self._inner_box_half:g} m",
                                    "error",
                                )
                            )
                            break
                continue
            if isinstance(component, Permeable):
                permeables.append((index, component))
                continue
            component_kind_errors = True
            problems.append(
                Problem(
                    E_UNSUPPORTED_SOURCE,
                    f"{case.name}: component #{index} ({type(component).__name__}) is not "
                    "supported in Phase A2 (supports UniformField, single-turn loop Coil, and Permeable sphere)",
                    "error",
                )
            )
        if not component_kind_errors and len(sources) != 1:
            problems.append(
                Problem(
                    E_UNSUPPORTED_SOURCE,
                    f"{case.name}: ElmerEngine supports exactly one source component, "
                    f"got {len(sources)}",
                    "error",
                )
            )
        if len(permeables) > 1:
            names = ", ".join(comp.name or f"#{idx}" for idx, comp in permeables)
            problems.append(
                Problem(
                    E_UNSUPPORTED_MATERIAL,
                    f"{case.name}: got {len(permeables)} permeable bodies ({names}); "
                    "the A2 mesher meshes one sphere only",
                    "error",
                )
            )
        for index, comp in permeables:
            label = comp.name or f"component #{index}"
            if comp.kind != "sphere":
                problems.append(
                    Problem(
                        E_UNSUPPORTED_MATERIAL,
                        f"{case.name}: {label} has kind={comp.kind!r}; "
                        "the A2 mesher meshes one sphere only",
                        "error",
                    )
                )
                continue
            if self._material_model == "nonlinear":
                if comp.mu_r is not None:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: {label} specifies linear mu_r override ({comp.mu_r:g}), "
                            "which cannot be combined with material_model='nonlinear'",
                            "error",
                        )
                    )
                    continue
                try:
                    mat = load_library().get(comp.material)
                except ValueError as exc:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: {label} material error: {exc}",
                            "error",
                        )
                    )
                    continue
                if mat.bh_table is None:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: {label} material {mat.name!r} has no B-H table data; "
                            "cannot solve with material_model='nonlinear' "
                            "(will not downgrade to linear_permeable)",
                            "error",
                        )
                    )
                    continue
                try:
                    validate_bh_table(mat.bh_table, mat.name)
                except ValueError as exc:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: {label}: {exc}",
                            "error",
                        )
                    )
                    continue
            else:
                try:
                    mat, _ = load_library().with_override(comp.material, comp.mu_r)
                except ValueError as exc:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: {label} material error: {exc}",
                            "error",
                        )
                    )
                    continue
                if not math.isfinite(mat.mu_r) or mat.mu_r <= 0.0:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: {label} requires a positive finite linear mu_r",
                            "error",
                        )
                    )
        if permeables and any(isinstance(src, Coil | Magnet) for src in sources):
            problems.append(
                Problem(
                    E_UNSUPPORTED_MATERIAL,
                    f"{case.name}: the A2 mesher meshes a single sphere in a uniform applied "
                    "field; a loop or magnet plus a permeable body is Phase B",
                    "error",
                )
            )

        # 4. Probe quantities ('B' only).
        for index, probe in enumerate(case.probes):
            if probe.quantity != "B":
                problems.append(
                    Problem(
                        E_UNSUPPORTED_QUANTITY,
                        f"{case.name}: probe #{index} asks for {probe.quantity!r}; "
                        "ElmerEngine Phase A1 samples magnetic flux density 'B' only",
                        "error",
                    )
                )

        # 5. Loop turns == 1 only in Phase A1.
        for index, component in enumerate(case.components):
            if isinstance(component, Coil) and component.kind == "loop" and component.turns != 1:
                problems.append(
                    Problem(
                        E_UNSUPPORTED_SOURCE,
                        f"{case.name}: component #{index} (Coil) has turns={component.turns}; "
                        "Phase A1 supports single-turn loops (turns=1) only",
                        "error",
                    )
                )

        if case.averages:
            problems.append(
                Problem(
                    E_UNSUPPORTED_QUANTITY,
                    f"{case.name}: surface averages require a case.assembly specification",
                    "error",
                )
            )

        return problems

    def _validate_assembly(self, case: Case, problems: list[Problem]) -> list[Problem]:
        assert case.assembly is not None
        assembly = case.assembly
        if case.components:
            problems.append(
                Problem(
                    E_UNSUPPORTED_SOURCE,
                    f"{case.name}: assembly cases must not define components",
                    "error",
                )
            )

        steel_materials = {
            reg.material for reg in assembly.regions if reg.role == "steel" and reg.material
        }
        if len(steel_materials) > 1:
            problems.append(
                Problem(
                    E_UNSUPPORTED_MATERIAL,
                    f"{case.name}: multiple steel materials {sorted(steel_materials)} are not "
                    "supported in a single assembly solve",
                    "error",
                )
            )
        elif len(steel_materials) == 1:
            mat_name = next(iter(steel_materials))
            try:
                mat = load_library().get(mat_name)
            except ValueError as exc:
                problems.append(
                    Problem(
                        E_UNSUPPORTED_MATERIAL,
                        f"{case.name}: steel material error: {exc}",
                        "error",
                    )
                )
            else:
                if self._material_model == "nonlinear":
                    if mat.bh_table is None:
                        problems.append(
                            Problem(
                                E_UNSUPPORTED_MATERIAL,
                                f"{case.name}: steel material {mat.name!r} has no B-H table data; "
                                "cannot solve with material_model='nonlinear'",
                                "error",
                            )
                        )
                    else:
                        try:
                            validate_bh_table(mat.bh_table, mat.name)
                        except ValueError as exc:
                            problems.append(
                                Problem(E_UNSUPPORTED_MATERIAL, f"{case.name}: {exc}", "error")
                            )
                elif not math.isfinite(mat.mu_r) or mat.mu_r <= 0.0:
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: steel material {mat.name!r} requires positive finite mu_r",
                            "error",
                        )
                    )

        for index, probe in enumerate(case.probes):
            if probe.quantity != "B":
                problems.append(
                    Problem(
                        E_UNSUPPORTED_QUANTITY,
                        f"{case.name}: probe #{index} asks for {probe.quantity!r}; "
                        "ElmerEngine samples magnetic flux density 'B' only",
                        "error",
                    )
                )

        (ox0, ox1), (oy0, oy1), (oz0, oz1) = assembly.outer_box
        for index, probe in enumerate(case.probes):
            px, py, pz = probe.point
            if not (ox0 < px < ox1 and oy0 < py < oy1 and oz0 < pz < oz1):
                problems.append(
                    Problem(
                        E_PROBE_OFF_MESH,
                        f"{case.name}: probe #{index} at {probe.point} is not strictly inside "
                        f"assembly outer_box {assembly.outer_box}",
                        "error",
                    )
                )

        for avg in case.averages:
            if avg.quantity != "B":
                problems.append(
                    Problem(
                        E_UNSUPPORTED_QUANTITY,
                        f"{case.name}: average {avg.name!r} asks for {avg.quantity!r}; only 'B' is supported",
                        "error",
                    )
                )
            _, _, avg_pts = _surface_average_grid(avg)
            for pt in avg_pts:
                if not (ox0 < pt[0] < ox1 and oy0 < pt[1] < oy1 and oz0 < pt[2] < oz1):
                    problems.append(
                        Problem(
                            E_PROBE_OFF_MESH,
                            f"{case.name}: average {avg.name!r} point {pt} is not strictly inside "
                            f"assembly outer_box {assembly.outer_box}",
                            "error",
                        )
                    )
                    break

        elem_size = (
            self._assembly_element_size
            if self._assembly_element_size is not None
            else assembly.element_size
        )
        min_edge = min(ox1 - ox0, oy1 - oy0, oz1 - oz0)
        if elem_size is None or elem_size <= 0.0 or elem_size > min_edge / 20.0:
            problems.append(
                Problem(
                    E_UNSUPPORTED_SOURCE,
                    f"{case.name}: resolved assembly element_size={elem_size!r} m must be > 0 and "
                    f"<= {min_edge / 20.0:.6g} m (1/20 of smallest outer_box edge)",
                    "error",
                )
            )
        return problems

    def _prepare_uniform_field(
        self, case: Case, component: UniformField, mesh_dir: Path
    ) -> tuple[dict[str, int], str, str]:
        max_coord = max(
            (max(abs(p.point[0]), abs(p.point[1]), abs(p.point[2])) for p in case.probes),
            default=0.0,
        )
        half_extent = max(4.0 * max_coord, 0.05)
        extra_coords = (
            [p.point[0] for p in case.probes],
            [p.point[1] for p in case.probes],
            [p.point[2] for p in case.probes],
        )
        mesh_info = write_box_mesh(mesh_dir, half_extent, 10, extra_coords=extra_coords)
        b0_z = MU0 * float(component.h0)
        sif_text = uniform_field_sif(
            b0_z=b0_z,
            outer_boundary_ids=(1, 2, 3, 4, 5, 6),
            output_name="result",
            mesh_dir="mesh",
        )
        return mesh_info, sif_text, "box"

    def _prepare_loop(
        self, case: Case, component: Coil, mesh_dir: Path
    ) -> tuple[dict[str, int], str, str]:
        a = float(component.dims["radius"])
        w = (
            self._wire_half_thickness
            if self._wire_half_thickness is not None
            else max(2e-4 * a, a / 20.0)
        )
        if w >= 0.5 * a:
            raise EngineError(
                ENGINE_ID,
                [
                    Problem(
                        E_UNSUPPORTED_SOURCE,
                        f"{case.name}: wire_half_thickness={w!r} must be < 0.5 * radius ({0.5 * a!r})",
                        "error",
                    )
                ],
            )
        cx, cy, cz = component.center
        core_half = min(0.25 * a, 0.45 * (a - w))
        r_first = min(0.42 * a, 0.5 * (core_half * math.sqrt(2.0) * 1.15 + (a - w)))
        if r_first <= core_half * math.sqrt(2.0) * 1.001:
            r_first = core_half * math.sqrt(2.0) * 1.05

        max_probe_r = max(
            (math.hypot(p.point[0] - cx, p.point[1] - cy) for p in case.probes),
            default=0.0,
        )
        max_probe_z = max((abs(p.point[2] - cz) for p in case.probes), default=0.0)
        r_outer = max(20.0 * a, 4.0 * max_probe_r, 4.0 * max_probe_z)
        z_outer = max(20.0 * a, 4.0 * max_probe_z, 4.0 * max_probe_r)

        r = self.mesh_resolution
        base_r = [r_first, *(f * a for f in _RADIAL_FACTORS if f * a > r_first + 1e-12)]
        while base_r[-1] < r_outer * (1.0 - 1e-12):
            next_r = base_r[-1] * 1.35
            base_r.append(min(next_r, r_outer))
        base_r = _refine_near_levels(base_r, limit=4.0 * a, factor=r)
        req_r = [a - w, a, a + w] if r == 1 else [a + w * (j - r) / r for j in range(2 * r + 1)]
        for probe in case.probes:
            pr = math.hypot(probe.point[0] - cx, probe.point[1] - cy)
            if pr > r_first + 1e-12:
                req_r.append(pr)
        r_nodes = _merge_levels(base_r, req_r, min_gap=0.15 * w / r)
        if r_nodes[0] != r_first:
            r_nodes = [r_first, *(r_val for r_val in r_nodes if r_val > r_first + 1e-12)]

        if r == 1:
            wire_z = [-w, -0.5 * w, 0.0, 0.5 * w, w]
        else:
            wire_z = [w * (j - 2 * r) / (2 * r) for j in range(4 * r + 1)]
        field_z_pos = [f * a for f in _AXIAL_FACTORS if f * a > w + 1e-12]
        while field_z_pos[-1] < z_outer * (1.0 - 1e-12):
            next_z = field_z_pos[-1] * 1.35
            field_z_pos.append(min(next_z, z_outer))
        field_z_pos = _refine_near_levels(field_z_pos, limit=4.0 * a, factor=r)
        base_z = [*(-z for z in reversed(field_z_pos)), *wire_z, *field_z_pos]
        req_z = [-z_outer, *wire_z, z_outer]
        for probe in case.probes:
            req_z.append(probe.point[2] - cz)
        z_rel = _merge_levels(base_z, req_z, min_gap=0.15 * w / r)
        z_nodes = [z + cz for z in z_rel]

        mesh_info = write_ogrid_mesh(
            mesh_dir,
            loop_radius=a,
            wire_half_thickness=w,
            core_half=core_half,
            n_side=self._n_side * r,
            radial_nodes=r_nodes,
            axial_nodes=z_nodes,
            body_ids=(1, 2),
            center=component.center,
        )
        wire_area = (2.0 * w) ** 2
        sif_text = loop_sif(
            current=float(component.current),
            wire_area=wire_area,
            outer_boundary_ids=(1, 2, 3),
            output_name="result",
            mesh_dir="mesh",
            center=component.center,
        )
        return mesh_info, sif_text, "ogrid"

    def _prepare_sphere(
        self,
        case: Case,
        uniform: UniformField,
        permeable: Permeable,
        mesh_dir: Path,
    ) -> tuple[dict[str, int], str, str]:
        radius = float(permeable.dims["radius"])
        cx, cy, cz = permeable.center
        max_probe_coord = max(
            (
                max(
                    abs(probe.point[0] - cx),
                    abs(probe.point[1] - cy),
                    abs(probe.point[2] - cz),
                )
                for probe in case.probes
            ),
            default=0.0,
        )
        box_half = max(10.0 * radius, 2.0 * max_probe_coord)
        res = self.mesh_resolution
        n_face = _SPHERE_FACE_BASE * res
        shell_layers = 3 * res
        outer_layers = 8 * res
        axis_probe_radii = [
            abs(probe.point[2] - cz)
            for probe in case.probes
            if math.hypot(probe.point[0] - cx, probe.point[1] - cy) < 1e-12 * radius
            and abs(probe.point[2] - cz) > radius
        ]
        b0_z = MU0 * float(uniform.h0)
        mesh_info = write_sphere_box_mesh(
            mesh_dir,
            sphere_radius=radius,
            box_half=box_half,
            n_face=n_face,
            shell_layers=shell_layers,
            outer_layers=outer_layers,
            axis_probe_radii=axis_probe_radii,
            center=permeable.center,
            body_ids=(1, 2),
        )
        if self._material_model == "nonlinear":
            mat = load_library().get(permeable.material)
            assert mat.bh_table is not None  # guarded by validate()
            sif_text = sphere_nonlinear_uniform_field_sif(
                b0_z=b0_z,
                bh_table=mat.bh_table,
                material_name=mat.name,
                outer_boundary_ids=(1, 2, 3, 4, 5, 6),
                output_name="result",
                mesh_dir="mesh",
                air_body_id=1,
                sphere_body_id=2,
                saturation_B=mat.saturation_B,
                max_iterations=self._max_iterations,
                nonlinear_tol=self._tol,
                newton_after_iterations=self._newton_after_iterations,
                relaxation_factor=self._relaxation_factor,
                abort_not_converged=True,
            )
        else:
            mat, _ = load_library().with_override(permeable.material, permeable.mu_r)
            sif_text = sphere_uniform_field_sif(
                b0_z=b0_z,
                mu_r=float(mat.mu_r),
                outer_boundary_ids=(1, 2, 3, 4, 5, 6),
                output_name="result",
                mesh_dir="mesh",
                air_body_id=1,
                sphere_body_id=2,
            )
        return mesh_info, sif_text, "sphere_box"

    def _prepare_magnet_sphere(
        self,
        case: Case,
        magnet: Magnet,
        mesh_dir: Path,
    ) -> tuple[dict[str, int], str, str]:
        radius = float(magnet.dims["radius"])
        cx, cy, cz = magnet.center
        max_probe_coord = max(
            (
                max(
                    abs(probe.point[0] - cx),
                    abs(probe.point[1] - cy),
                    abs(probe.point[2] - cz),
                )
                for probe in case.probes
            ),
            default=0.0,
        )
        box_half = (
            self._box_half_extent
            if self._box_half_extent is not None
            else max(10.0 * radius, 2.0 * max_probe_coord)
        )
        res = self.mesh_resolution
        n_face = _SPHERE_FACE_BASE * res
        shell_layers = 3 * res
        outer_layers = (10 if self._inner_box_half is not None else 8) * res

        axis_probe_radii: list[float] = []
        tol = 1e-12 * radius
        for probe in case.probes:
            dx = probe.point[0] - cx
            dy = probe.point[1] - cy
            dz = probe.point[2] - cz
            r_probe = math.sqrt(dx * dx + dy * dy + dz * dz)
            if r_probe <= radius + tol:
                continue
            zero_axes = sum(abs(coord) < tol for coord in (dx, dy, dz))
            if zero_axes == 2 and not any(abs(r_probe - seen) <= tol for seen in axis_probe_radii):
                axis_probe_radii.append(r_probe)

        mesh_info = write_sphere_box_mesh(
            mesh_dir,
            sphere_radius=radius,
            box_half=box_half,
            n_face=n_face,
            shell_layers=shell_layers,
            outer_layers=outer_layers,
            axis_probe_radii=axis_probe_radii,
            center=magnet.center,
            body_ids=(1, 2),
            inner_box_half=self._inner_box_half,
        )
        mu_r = 1.0 if magnet.mu_r is None else float(magnet.mu_r)
        magnetization = (
            float(magnet.br[0]) / MU0,
            float(magnet.br[1]) / MU0,
            float(magnet.br[2]) / MU0,
        )
        sif_text = sphere_magnet_sif(
            magnetization=magnetization,
            mu_r=mu_r,
            outer_boundary_ids=(1, 2, 3, 4, 5, 6),
            output_name="result",
            mesh_dir="mesh",
            air_body_id=1,
            sphere_body_id=2,
        )
        return mesh_info, sif_text, "sphere_box"

    def _prepare_assembly(
        self,
        case: Case,
        mesh_dir: Path,
    ) -> tuple[dict[str, Any], str, str]:
        assert case.assembly is not None
        assembly = case.assembly
        elem_size = (
            self._assembly_element_size
            if self._assembly_element_size is not None
            else assembly.element_size
        )
        assert elem_size is not None

        # Probes are interpolated, not forced as grid lines: forcing two probe points into
        # the tensor grid added x=0/y=0 planes and shifted the sampled pole mean from
        # -1.745 T to -1.413 T on an otherwise identical deck. The mesh is now independent
        # of where the case chooses to sample.
        req_coords: tuple[tuple[float, ...], ...] = ((), (), ())

        mesh_info = write_assembly_mesh(
            mesh_dir,
            regions=assembly.regions,
            outer_box=assembly.outer_box,
            element_size=float(elem_size),
            required_coords=(req_coords[0], req_coords[1], req_coords[2]),
            layer_overrides=self._assembly_layer_overrides,
        )

        pole_thickness_cells, gap_cells = _assembly_resolution_counts(assembly.regions, mesh_info)
        mesh_info["pole_thickness_cells"] = pole_thickness_cells
        mesh_info["gap_cells"] = gap_cells
        res_problems: list[Problem] = []
        if pole_thickness_cells is not None and pole_thickness_cells < 3:
            res_problems.append(
                Problem(
                    E_MESH_UNDER_RESOLVED,
                    f"{case.name}: pole thickness spans {pole_thickness_cells} cells on y "
                    "(requires >= 3)",
                    "error",
                )
            )
        if gap_cells is not None and gap_cells < 2:
            res_problems.append(
                Problem(
                    E_MESH_UNDER_RESOLVED,
                    f"{case.name}: pole-to-coil gap spans {gap_cells} cells on x (requires >= 2)",
                    "error",
                )
            )
        if res_problems:
            raise EngineError(ENGINE_ID, res_problems)

        sif_regions: list[tuple[int, str, str, tuple[float, float, float] | None]] = [
            (1, "Air", "air", None)
        ]
        steel_name = ""
        bh_table = None
        saturation_b = None
        linear_mu_r = None
        for idx, reg in enumerate(assembly.regions, start=2):
            sif_regions.append((idx, reg.name, reg.role, reg.current_density))
            if reg.role == "steel" and not steel_name:
                assert reg.material is not None
                mat = load_library().get(reg.material)
                steel_name = mat.name
                bh_table = mat.bh_table
                saturation_b = mat.saturation_B
                linear_mu_r = float(mat.mu_r)

        sif_text = assembly_sif(
            regions=sif_regions,
            steel_material=steel_name,
            bh_table=bh_table,
            saturation_B=saturation_b,
            outer_boundary_ids=(1, 2, 3, 4, 5, 6),
            output_name="result",
            mesh_dir="mesh",
            material_model=self._material_model,
            linear_mu_r=linear_mu_r,
            max_iterations=self._max_iterations,
            nonlinear_tol=self._nonlinear_tolerance,
            newton_after_iterations=self._newton_after_iterations,
            relaxation_factor=self._relaxation_factor,
            abort_not_converged=True,
            gauge="tree",
            use_piola=False,
            linear_preconditioning="none",
            linear_method="bicgstab2",
            linear_tolerance=self._assembly_linear_tolerance,
            linear_max_iterations=self._assembly_linear_max_iterations,
            linear_solver_type="direct",
            linear_direct_method="mumps",
        )
        return mesh_info, sif_text, "assembly"

    def solve(self, case: Case) -> Result:
        """Validate ``case``, invoke Elmer in Docker, and return nodal probe samples."""
        result, _ = self.solve_with_report(case)
        return result

    def solve_with_report(
        self,
        case: Case,
        *,
        force_box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
        | None = None,
        force_samples: tuple[int, int] = (9, 5),
    ) -> tuple[Result, dict[str, Any]]:
        """Solve ``case`` and return ``(Result, report_dict)``."""
        if force_box is not None and case.assembly is None:
            raise ValueError(f"{case.name}: force_box requires a case.assembly specification")
        warnings = raise_on_errors(ENGINE_ID, self.validate(case))

        try:
            ensure_docker_image(self._image, allow_pull=self._allow_pull)
            digest = image_digest(self._image)
        except ElmerUnavailableError as exc:
            raise EngineError(
                ENGINE_ID,
                [Problem(E_ELMER_UNAVAILABLE, str(exc), "error")],
            ) from exc

        with tempfile.TemporaryDirectory(prefix="magwave-elmer-3d-") as tmp:
            workdir = Path(tmp)
            # Required on userns-remapped Docker hosts so the container process can chdir and write logs/VTU.
            os.chmod(workdir, 0o777)  # noqa: S103
            mesh_dir = workdir / "mesh"
            mesh_dir.mkdir()
            os.chmod(mesh_dir, 0o777)  # noqa: S103

            permeables: list[Permeable] = []
            mesh_info: dict[str, Any]
            if case.assembly is not None:
                mesh_info, sif_text, mesh_kind = self._prepare_assembly(case, mesh_dir)
            else:
                permeables = [comp for comp in case.components if isinstance(comp, Permeable)]
                sources = [
                    comp
                    for comp in case.components
                    if isinstance(comp, UniformField | Coil | Magnet)
                ]
                component = sources[0]
                if permeables and isinstance(component, UniformField):
                    mesh_info, sif_text, mesh_kind = self._prepare_sphere(
                        case, component, permeables[0], mesh_dir
                    )
                elif isinstance(component, Magnet):
                    mesh_info, sif_text, mesh_kind = self._prepare_magnet_sphere(
                        case, component, mesh_dir
                    )
                elif isinstance(component, UniformField):
                    mesh_info, sif_text, mesh_kind = self._prepare_uniform_field(
                        case, component, mesh_dir
                    )
                elif isinstance(component, Coil):
                    mesh_info, sif_text, mesh_kind = self._prepare_loop(case, component, mesh_dir)
                else:  # pragma: no cover - guarded by validate()
                    raise EngineError(
                        ENGINE_ID,
                        [
                            Problem(
                                E_UNSUPPORTED_SOURCE,
                                f"unsupported source {type(component).__name__}",
                                "error",
                            )
                        ],
                    )

            (workdir / "case.sif").write_text(sif_text, encoding="utf-8")

            script = (
                "trap 'rm -f /w/mesh/*.vtu; chmod 666 /w/solve.log /w/result.vtu 2>/dev/null' EXIT && "
                "cd /w && "
                "ElmerSolver case.sif > solve.log 2>&1 && "
                "cp /w/mesh/result_t0001.vtu /w/result.vtu && "
                "echo SOLVED"
            )
            timeout_s = self._solve_timeout_s if case.assembly is not None else 900
            docker_cmd = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{workdir}:/w",
                "-w",
                "/w",
                *(ASSEMBLY_DOCKER_FLAGS if case.assembly is not None else ()),
                self._image,
                "bash",
                "-lc",
                script,
            ]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    docker_cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise EngineError(
                    ENGINE_ID,
                    [
                        Problem(
                            E_ELMER_FAILED, f"ElmerSolver timed out after {timeout_s} s", "error"
                        )
                    ],
                ) from exc
            wall_time_s = time.perf_counter() - t0

            solve_log_path = workdir / "solve.log"
            has_log = solve_log_path.exists()
            if proc.returncode != 0 and not has_log:
                detail = _one_line(proc.stderr or proc.stdout)
                raise EngineError(
                    ENGINE_ID,
                    [
                        Problem(
                            E_ELMER_UNAVAILABLE,
                            f"docker container execution failed: {detail}",
                            "error",
                        )
                    ],
                )

            log_text = (
                solve_log_path.read_text(encoding="utf-8", errors="replace") if has_log else ""
            )
            if case.assembly is not None:
                has_steel = any(reg.role == "steel" for reg in case.assembly.regions)
                is_nonlinear = bool(has_steel and self._material_model == "nonlinear")
            else:
                is_nonlinear = bool(permeables and self._material_model == "nonlinear")
            effective_nl_tol = self._nonlinear_tolerance if case.assembly is not None else self._tol
            if is_nonlinear:
                nl_converged, nl_iters, nl_final_res, nl_history = nonlinear_convergence_from_log(
                    log_text,
                    tol=effective_nl_tol,
                    max_iterations=self._max_iterations,
                )
                if not nl_converged:
                    raise EngineError(
                        ENGINE_ID,
                        [
                            Problem(
                                E_NOT_CONVERGED,
                                f"{case.name}: Elmer nonlinear solver did not converge "
                                f"(converged: NO, iterations={nl_iters}, cap={self._max_iterations}, "
                                f"final_relative_residual={nl_final_res:.6e}, tol={effective_nl_tol:.6e}); "
                                "no result produced",
                                "error",
                            )
                        ],
                    )
            vtu_path = workdir / "result.vtu"
            if "SOLVED" not in proc.stdout or not vtu_path.exists():
                tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
                raise EngineError(
                    ENGINE_ID,
                    [Problem(E_ELMER_FAILED, f"ElmerSolver failed: {_one_line(tail)}", "error")],
                )

            solver_version = solver_version_from_log(log_text) or "unknown"
            iterations, final_rel_res, res_history = solver_convergence_from_log(log_text)
            points, vectors = read_nodal_vectors(vtu_path)
            b_nodal = vectors["magnetic flux density"]

        samples: list[Sample] = []
        probe_reports: list[dict[str, Any]] = []
        if case.assembly is not None:
            for probe in case.probes:
                vec_arr = _trilinear_sample(mesh_info["axis_lines"], b_nodal, probe.point)
                vec = (float(vec_arr[0]), float(vec_arr[1]), float(vec_arr[2]))
                samples.append(
                    Sample(
                        point=probe.point,
                        quantity="B",
                        vector=vec,
                        unit="T",
                        component=probe.component,
                    )
                )
                probe_reports.append(
                    {
                        "point": list(probe.point),
                        "component": probe.component,
                        "value": float(pick(vec, probe.component)),
                        "unit": "T",
                    }
                )
        else:
            points_list = points.tolist()
            for probe in case.probes:
                try:
                    idx = node_at(points_list, probe.point)
                except RuntimeError as exc:
                    raise EngineError(
                        ENGINE_ID,
                        [Problem(E_PROBE_OFF_MESH, str(exc), "error")],
                    ) from exc
                vec = (float(b_nodal[idx, 0]), float(b_nodal[idx, 1]), float(b_nodal[idx, 2]))
                samples.append(
                    Sample(
                        point=probe.point,
                        quantity="B",
                        vector=vec,
                        unit="T",
                        component=probe.component,
                    )
                )
                probe_reports.append(
                    {
                        "point": list(probe.point),
                        "component": probe.component,
                        "value": float(pick(vec, probe.component)),
                        "unit": "T",
                    }
                )

        average_reports: list[dict[str, Any]] = []
        for avg in case.averages:
            _, _, avg_pts = _surface_average_grid(avg)
            b_vecs = np.array(
                [_trilinear_sample(mesh_info["axis_lines"], b_nodal, pt) for pt in avg_pts],
                dtype=np.float64,
            )
            if avg.component == "x":
                vals = b_vecs[:, 0]
            elif avg.component == "y":
                vals = b_vecs[:, 1]
            elif avg.component == "z":
                vals = b_vecs[:, 2]
            else:
                vals = np.linalg.norm(b_vecs, axis=1)
            value = float(np.mean(vals))
            n0, n1 = avg.samples
            # Convergence is measured against a *refined* density (2n-1) sampled at cell
            # centres, not a nested coarsening: a coarser grid is a worse quadrature, not a
            # convergence check. Round one compared against a coarser grid and read 30 %.
            ref_n0, ref_n1 = 2 * n0 - 1, 2 * n1 - 1
            _, _, ref_pts = _surface_average_points(avg, ref_n0, ref_n1)
            ref_vecs = np.array(
                [_trilinear_sample(mesh_info["axis_lines"], b_nodal, pt) for pt in ref_pts],
                dtype=np.float64,
            )
            if avg.component == "x":
                ref_vals = ref_vecs[:, 0]
            elif avg.component == "y":
                ref_vals = ref_vecs[:, 1]
            elif avg.component == "z":
                ref_vals = ref_vecs[:, 2]
            else:
                ref_vals = np.linalg.norm(ref_vecs, axis=1)
            value_refined = float(np.mean(ref_vals))
            rel_delta: float | None = abs(value - value_refined) / max(abs(value_refined), 1e-30)
            average_reports.append(
                {
                    "name": avg.name,
                    "value": value,
                    "unit": "T",
                    "value_refined": value_refined,
                    "samples_refined": [ref_n0, ref_n1],
                    "value_half": value_refined,
                    "samples": [n0, n1],
                    "samples_half": [ref_n0, ref_n1],
                    "rel_delta": rel_delta,
                    "nodes": int(n0 * n1),
                }
            )

        self._version = format_provenance(solver_version, self._image, digest)
        if is_nonlinear:
            if case.assembly is not None:
                steel_mat_name = next(
                    reg.material
                    for reg in case.assembly.regions
                    if reg.role == "steel" and reg.material is not None
                )
            else:
                steel_mat_name = permeables[0].material
            mat = load_library().get(steel_mat_name)
            material_desc = f"{mat.name} nonlinear H-B (Real Cubic Monotone)" + (
                f", Ms={mat.saturation_B:g} T" if mat.saturation_B is not None else ""
            )
            convergence = ConvergenceInfo(
                iterations=nl_iters,
                final_relative_residual=nl_final_res,
                residual_history=nl_history,
                nodes=int(mesh_info["nodes"]),
                elements=int(mesh_info["elements"]),
                interface_nodes=0,
                solver="Elmer WhitneyAVSolver 3D (Newton-Raphson)",
                relaxation=(
                    f"Nonlinear System Relaxation Factor = {self._relaxation_factor:g}, "
                    f"Newton after {self._newton_after_iterations} iter(s)"
                ),
                material_model=material_desc,
            )
            method = (
                "Elmer 3D WhitneyAVSolver + tree gauge (nonlinear Newton-Raphson, direct MUMPS)"
                if case.assembly is not None
                else "Elmer 3D WhitneyAVSolver + Lagrange gauge + Piola transform "
                "(nonlinear Newton-Raphson, bicgstab2)"
            )
        else:
            convergence = ConvergenceInfo(
                iterations=iterations,
                final_relative_residual=final_rel_res,
                residual_history=res_history,
                nodes=int(mesh_info["nodes"]),
                elements=int(mesh_info["elements"]),
                interface_nodes=0,
                solver="Elmer WhitneyAVSolver 3D",
                relaxation="none",
                material_model="linear",
            )
            method = (
                "Elmer 3D WhitneyAVSolver + tree gauge (direct MUMPS)"
                if case.assembly is not None
                else "Elmer 3D WhitneyAVSolver + Lagrange gauge (iterative bicgstab2)"
            )
        result = Result(
            engine_id=ENGINE_ID,
            engine_version=self._version,
            rung=RUNG,
            method=method,
            samples=tuple(samples),
            problems=tuple(warnings),
            convergence=convergence,
        )
        report: dict[str, Any] = {
            "nodes": int(mesh_info["nodes"]),
            "elements": int(mesh_info["elements"]),
            "mesh_kind": mesh_kind,
            "solver_version": solver_version,
            "image_digest": digest,
            "wall_time_s": wall_time_s,
            "probes": probe_reports,
        }
        if is_nonlinear:
            report["converged"] = True
            report["iterations"] = nl_iters
            report["final_relative_residual"] = nl_final_res
            report["residual_history"] = list(nl_history)
            report["material_model"] = convergence.material_model
        if case.assembly is not None:
            report["averages"] = average_reports
            report["region_elements"] = mesh_info["region_elements"]
            report["region_volumes"] = mesh_info["region_volumes"]
            report["region_cells"] = mesh_info["region_cells"]
            report["pole_thickness_cells"] = mesh_info["pole_thickness_cells"]
            report["gap_cells"] = mesh_info["gap_cells"]
            report["air_elements"] = mesh_info["air_elements"]
            report["cell_size_max"] = mesh_info["cell_size_max"]
            report["solver"] = "tree gauge + direct MUMPS"
            report["docker_flags"] = list(ASSEMBLY_DOCKER_FLAGS)
            report["nonlinear_tolerance"] = self._nonlinear_tolerance
            report["linear_solver_type"] = "direct"
            report["linear_direct_method"] = "mumps"
            report["gauge"] = "tree"
            report["use_piola"] = False
            report["element_size"] = float(
                self._assembly_element_size
                if self._assembly_element_size is not None
                else case.assembly.element_size
            )
            report["layer_overrides"] = [
                [axis, lo, hi, cells] for axis, lo, hi, cells in self._assembly_layer_overrides
            ]
            if force_box is not None:
                from .force import box_force, steel_mu_lookup

                force_rep = box_force(
                    mesh_info["axis_lines"],
                    b_nodal,
                    force_box,
                    samples=force_samples,
                    mu_at=steel_mu_lookup(case.assembly),
                    refine=True,
                )
                report["force"] = {
                    "force_n": list(force_rep.force_n),
                    "force_z": float(force_rep.force_z),
                    "faces": [
                        {
                            "name": face.name,
                            "normal": list(face.normal),
                            "area": float(face.area),
                            "samples": list(face.samples),
                            "force_n": list(face.force_n),
                            "in_steel": bool(face.in_steel),
                        }
                        for face in force_rep.faces
                    ],
                    "box": [list(pair) for pair in force_rep.box],
                    "samples": list(force_rep.samples),
                    "samples_refined": list(force_rep.samples_refined),
                    "force_refined_z": float(force_rep.force_refined_n[2]),
                    "quadrature_rel_delta": float(force_rep.quadrature_rel_delta),
                    "mu_model": force_rep.mu_model,
                }
        return result, report

    def close(self) -> None:
        """Release any engine resources (no persistent state in Phase A1)."""
        return None
