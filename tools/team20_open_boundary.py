#!/usr/bin/env python3
"""M7 Phase B3b round-13 TEAM 20 dipole-matched asymptotic outer boundary runner and analyser.

Implements Stage 0 / Stage 1 measured findings for Elmer 9.0 ``WhitneyAVSolver``
(pinned image ``scimulate/elmer:latest``):

- The 3D ``WhitneyAVSolver`` has no native open-boundary / far-field / infinity /
  Robin keyword in ``/usr/share/elmersolver/lib/SOLVER.KEYWORDS``.
- An inhomogeneous outer ``AV {e} 1/2/3`` driven by MATC coordinate expressions is
  accepted, but the tree gauge does NOT honour the inhomogeneous values (centre Bz
  error -11.3 % / -3.05 % / -7.4 % at 343 / 2197 / 9261 nodes on a 0.01 T probe).
- The Lagrange gauge with ``Use Piola Transform = Logical False`` honours the MATC
  boundary to machine precision (< 1e-11 centre error at all three resolutions).
  Accordingly, round 13 uses ``gauge="lagrange"`` for nonzero dipole moments while
  keeping the shipped tree-gauge Dirichlet deck unchanged for the ``m = 0`` baseline.

Subcommands:

1. ``build``: writes a rung case JSON outside ``examples/`` via round 12's writer.
2. ``sphere``: runs Stage 1 magnetised-sphere validation (Dirichlet vs dipole ABC).
3. ``run``: runs one env-gated nonlinear 3000 AT TEAM 20 outer iteration.
4. ``iterate``: runs the fixed-point outer loop (step 0 Dirichlet tree baseline,
   subsequent steps dipole-matched Lagrange ABC) until moment/force convergence or
   ``--max-outer``.
5. ``analyse``: reads saved JSON record lists without running Docker and prints the
   sphere validation table, fixed-point history, Maxwell per-face table, spread
   arithmetic, gate table, and verdict.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_box_family as boxfamily  # noqa: E402
import team20_force_round3 as round3  # noqa: E402
import team20_force_round4 as round4  # noqa: E402
import team20_force_round5 as round5  # noqa: E402
import team20_polefield_round6 as round6  # noqa: E402
import team20_polefield_round7 as round7  # noqa: E402
from magwave.analytic import sphere_magnet_B  # noqa: E402
from magwave.cases import AssemblyRegion, Case  # noqa: E402
from magwave.engines.elmer.deck import sphere_magnet_sif  # noqa: E402
from magwave.engines.elmer.engine import (  # noqa: E402
    ElmerEngine,
    _trilinear_sample,
)
from magwave.engines.elmer.force import (  # noqa: E402
    BoxBounds,
    box_force,
    pole_force_box,
    steel_mu_lookup,
)
from magwave.engines.elmer.mesh import (  # noqa: E402
    node_at,
    write_sphere_box_mesh,
)
from magwave.engines.elmer.runtime import (  # noqa: E402
    DEFAULT_IMAGE,
    ElmerUnavailableError,
    _one_line,
    ensure_docker_image,
    image_digest,
    nonlinear_convergence_from_log,
    solver_version_from_log,
)
from magwave.engines.elmer.vtu import read_nodal_vectors  # noqa: E402
from magwave.units import MU0  # noqa: E402

STUDY: str = "openboundary"
BASE_HALF_EXTENT_M: float = 0.25
RUNG_SCALES: dict[str, float] = boxfamily.RUNG_SCALES
RUNG_TAGS: tuple[str, ...] = boxfamily.RUNG_TAGS
RUNG_ARMS: dict[str, str] = boxfamily.RUNG_ARMS
BASELINE_RUNG_TAG: str = "B0"
SECOND_RUNG_TAG: str = "B2"

DEFAULT_OUT_DIR: Path = ROOT / "build" / "team20-round13"
DEFAULT_RECORD_PATH: Path = DEFAULT_OUT_DIR / "openboundary.json"

BASE_EXCITATION_AT: float = 3000.0
MEASURED_POLE_BZ: float = -1.75
MEASURED_FZ_MAG: float = 54.4
FORCE_GATE_TOL: float = 0.05

DIRICHLET_5R_REL_L2: float = 0.013758
DIRICHLET_10R_REL_L2: float = 0.002993
DIRICHLET_20R_REL_L2: float = 0.002703
SPHERE_SUCCESS_REL_L2: float = 0.002993
SPHERE_STRONG_REL_L2: float = 0.002703

ABC_FORCE_SPREAD_MAX: float = 0.02
ABC_FIELD_SPREAD_MAX: float = 0.005

VERDICT_WORKS: str = "The asymptotic boundary works on TEAM 20"
VERDICT_PARTIAL: str = "Partial"
VERDICT_NOT_CONVERGED: str = "Not established: the asymptotic boundary did not converge"
VERDICT_NO_RULE: str = "No pre-declared rule fired"

ROUND12_DIRICHLET_FORCE_SPREAD_FRAC: float = 0.253194
ROUND12_DIRICHLET_FIELD_SPREAD_FRAC: float = 0.181680

SPHERE_RADIUS: float = 0.01
SPHERE_MP: float = 3.2e5
SPHERE_MU_R: float = 1.0
SPHERE_EXTERIOR_RADII: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
SPHERE_BOX_MULT: float = 5.0

SHIPPED_OUTER_BC: str = """Boundary Condition 1
  Target Boundaries(6) = 1 2 3 4 5 6
  Name = "outer"
  AV {e} 1 = Real 0.0
  AV {e} 2 = Real 0.0
  AV {e} 3 = Real 0.0
End"""

GEOMETRY_DESC: str = (
    "TEAM 20 dipole-matched asymptotic outer boundary study at fixed near mesh: "
    "iteration 0 uses the shipped Dirichlet tree-gauge outer BC (m = 0); subsequent "
    "outer iterations apply the dipole vector potential MATC outer BC with the "
    "Lagrange gauge and Use Piola Transform = Logical False."
)
CLEARANCE_POLICY_DESC: str = round6.CLEARANCE_POLICY_DESC
NODAL_METHOD_DESC: str = round6.NODAL_METHOD_DESC
ENERGY_METHOD_DESC: str = round5.ENERGY_METHOD_DESC
EXACT_METHOD_DESC: str = round7.EXACT_METHOD_DESC
QUADRATURE_REL_BOUND: float = round7.QUADRATURE_REL_BOUND

exact_surface_mean = round7.exact_surface_mean
compute_pole_field_metrics = round7.compute_pole_field_metrics
decorate_study_sif = round6.decorate_study_sif
compute_yoke_mean_bz_metrics = boxfamily.compute_yoke_mean_bz_metrics
gate_arithmetic = boxfamily.gate_arithmetic
write_rung = boxfamily.write_rung
check_containment = boxfamily.check_containment
mesh_identity_guard = boxfamily.mesh_identity_guard
diff_paths = boxfamily.diff_paths
_load_records = round3._load_records
_append_record = round3._append_record

_AXIS_TOL: float = 1e-12
_FACE_ORDER: tuple[str, ...] = ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max")
_AXES: tuple[str, str, str] = ("x", "y", "z")
_VALID_GAUGES: tuple[str, ...] = ("tree", "lagrange")
_TREE_TRUE_MARKER: str = "Use Tree Gauge = Logical True"
_TREE_FALSE_MARKER: str = "Use Tree Gauge = Logical False"
_LAGRANGE_FALSE_MARKER: str = "Use Lagrange Gauge = Logical False"
_LAGRANGE_TRUE_MARKER: str = "Use Lagrange Gauge = Logical True"
_COULOMB_DIPOLE_C: float = MU0 / (4.0 * math.pi)


def default_case_path(tag: str) -> Path:
    """Return the default case JSON path for ``tag`` under ``build/team20-round13``."""
    boxfamily.rung_half_extent(tag)
    return DEFAULT_OUT_DIR / f"team20-field-3000at-{tag.lower()}.json"


def _is_real_number(value: Any) -> bool:
    return not isinstance(value, bool | np.bool_) and isinstance(
        value, int | float | np.integer | np.floating
    )


def _finite_number(value: Any) -> float | None:
    if not _is_real_number(value):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _require_finite_float(value: Any, name: str) -> float:
    if not _is_real_number(value):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_positive_finite(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def _require_non_negative_finite(value: Any, name: str) -> float:
    out = _require_finite_float(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def _require_int_ge(value: Any, minimum: int, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return out


# ------------------------------------------------ 1. dipole potential & BC helpers


def validate_moment_vector(m: Any, name: str = "m") -> np.ndarray:
    """Validate a 3-vector of finite real numbers (rejecting booleans)."""
    if isinstance(m, str | bytes | Mapping):
        raise ValueError(f"{name} must be a 3-vector of finite numbers, got {type(m).__name__}")
    if isinstance(m, np.ndarray):
        if m.dtype == np.bool_ or m.shape != (3,):
            raise ValueError(f"{name} must have shape (3,) of numeric values, got shape {m.shape}")
        if not np.issubdtype(m.dtype, np.number) or np.issubdtype(m.dtype, np.complexfloating):
            raise ValueError(f"{name} must contain real numbers, got dtype {m.dtype}")
        arr = m.astype(np.float64, copy=True)
    elif isinstance(m, Sequence):
        if len(m) != 3:
            raise ValueError(f"{name} must be a 3-vector, got length {len(m)}")
        vals = [_require_finite_float(m[i], f"{name}[{i}]") for i in range(3)]
        arr = np.array(vals, dtype=np.float64)
    else:
        raise ValueError(f"{name} must be a 3-vector of finite numbers, got {type(m).__name__}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values: {arr!r}")
    return arr


def _is_exact_zero_vec(vec: np.ndarray) -> bool:
    return bool(vec[0] == 0.0 and vec[1] == 0.0 and vec[2] == 0.0)


def dipole_A(m: Any, point: Any) -> np.ndarray:
    """Return the magnetic vector potential ``A(r)`` (T m) of a magnetic dipole at the origin."""
    m_vec = validate_moment_vector(m, "m")
    r_vec = validate_moment_vector(point, "point")
    r_norm = float(np.linalg.norm(r_vec))
    if r_norm == 0.0:
        raise ValueError("point must have non-zero radius from origin")
    return np.asarray(
        _COULOMB_DIPOLE_C * np.cross(m_vec, r_vec) / (r_norm**3),
        dtype=np.float64,
    )


def sphere_moment(radius: float, mp: float, mu_r: float = 1.0) -> tuple[float, float, float]:
    """Return the effective dipole moment ``(0, 0, m_z)`` (A m^2) of a uniformly magnetised sphere."""
    r_val = _require_positive_finite(radius, "radius")
    mp_val = _require_finite_float(mp, "mp")
    mur_val = _require_positive_finite(mu_r, "mu_r")
    mz = 4.0 * math.pi * (r_val**3) * mp_val / (mur_val + 2.0)
    return (0.0, 0.0, float(mz))


def dipole_boundary_block(m: Any, *, gauge: str = "lagrange") -> str:
    """Return the Elmer ``Boundary Condition 1`` outer block for dipole moment ``m``."""
    m_vec = validate_moment_vector(m, "m")
    if gauge not in _VALID_GAUGES:
        raise ValueError(f"gauge must be one of {_VALID_GAUGES}, got {gauge!r}")
    if _is_exact_zero_vec(m_vec):
        return SHIPPED_OUTER_BC

    c_str = f"{_COULOMB_DIPOLE_C:.17g}"
    mx_str = f"{float(m_vec[0]):.17g}"
    my_str = f"{float(m_vec[1]):.17g}"
    mz_str = f"{float(m_vec[2]):.17g}"
    r3_expr = "(tx(0)^2+tx(1)^2+tx(2)^2)^1.5"

    ax_expr = f"({c_str})*(({my_str})*tx(2)-({mz_str})*tx(1))/{r3_expr}"
    ay_expr = f"({c_str})*(({mz_str})*tx(0)-({mx_str})*tx(2))/{r3_expr}"
    az_expr = f"({c_str})*(({mx_str})*tx(1)-({my_str})*tx(0))/{r3_expr}"

    return (
        "Boundary Condition 1\n"
        "  Target Boundaries(6) = 1 2 3 4 5 6\n"
        '  Name = "outer"\n'
        "  AV {e} 1 = Variable Coordinate 1, Coordinate 2, Coordinate 3\n"
        f'    Real MATC "{ax_expr}"\n'
        "  AV {e} 2 = Variable Coordinate 1, Coordinate 2, Coordinate 3\n"
        f'    Real MATC "{ay_expr}"\n'
        "  AV {e} 3 = Variable Coordinate 1, Coordinate 2, Coordinate 3\n"
        f'    Real MATC "{az_expr}"\n'
        "End"
    )


def open_boundary_sif(sif_text: str, m: Any, *, gauge: str = "lagrange") -> str:
    """Transform a shipped tree-gauge assembly SIF string to apply dipole moment ``m``."""
    if not isinstance(sif_text, str):
        raise ValueError(f"sif_text must be a str, got {type(sif_text).__name__}")
    if gauge not in _VALID_GAUGES:
        raise ValueError(f"gauge must be one of {_VALID_GAUGES}, got {gauge!r}")
    m_vec = validate_moment_vector(m, "m")

    bc_count = sif_text.count(SHIPPED_OUTER_BC)
    if bc_count != 1:
        raise ValueError(f"expected SHIPPED_OUTER_BC exactly once in SIF text, found {bc_count}")

    replacement = dipole_boundary_block(m_vec, gauge=gauge)
    if _is_exact_zero_vec(m_vec):
        assert replacement == SHIPPED_OUTER_BC
        return sif_text

    if gauge != "lagrange":
        raise ValueError(
            "nonzero dipole outer BC requires gauge='lagrange' "
            "(Stage 0 measured that the tree gauge does not honour inhomogeneous MATC AV values)"
        )

    tree_count = sif_text.count(_TREE_TRUE_MARKER)
    if tree_count != 1:
        raise ValueError(
            f"expected {_TREE_TRUE_MARKER!r} exactly once in SIF text, found {tree_count}"
        )
    lagrange_count = sif_text.count(_LAGRANGE_FALSE_MARKER)
    if lagrange_count != 1:
        raise ValueError(
            f"expected {_LAGRANGE_FALSE_MARKER!r} exactly once in SIF text, found {lagrange_count}"
        )

    out = sif_text.replace(SHIPPED_OUTER_BC, replacement, 1)
    out = out.replace(_TREE_TRUE_MARKER, _TREE_FALSE_MARKER, 1)
    out = out.replace(_LAGRANGE_FALSE_MARKER, _LAGRANGE_TRUE_MARKER, 1)
    return out


def replace_sphere_outer_bc(sif_text: str, m: Any) -> str:
    """Replace the outer BC of a sphere SIF deck (already Piola + Lagrange gauge)."""
    if not isinstance(sif_text, str):
        raise ValueError(f"sif_text must be a str, got {type(sif_text).__name__}")
    m_vec = validate_moment_vector(m, "m")
    bc_count = sif_text.count(SHIPPED_OUTER_BC)
    if bc_count != 1:
        raise ValueError(f"expected SHIPPED_OUTER_BC exactly once in SIF text, found {bc_count}")
    if _is_exact_zero_vec(m_vec):
        return sif_text
    replacement = dipole_boundary_block(m_vec, gauge="lagrange")
    return sif_text.replace(SHIPPED_OUTER_BC, replacement, 1)


# ------------------------------------------------ 2. dipole moment integrator


def _extract_regions(regions_or_case: Any) -> list[Any]:
    if isinstance(regions_or_case, Case):
        if regions_or_case.assembly is None:
            raise ValueError(f"{regions_or_case.name}: expected an assembly case")
        return list(regions_or_case.assembly.regions)
    if isinstance(regions_or_case, str | bytes | Mapping):
        raise ValueError(
            f"expected a Case with .assembly or an iterable of regions, "
            f"got {type(regions_or_case).__name__}"
        )
    if isinstance(regions_or_case, Iterable):
        return list(regions_or_case)
    raise ValueError(
        f"expected a Case with .assembly or an iterable of regions, "
        f"got {type(regions_or_case).__name__}"
    )


def _region_attr(region: Any, name: str) -> Any:
    if isinstance(region, Mapping):
        return region.get(name)
    if isinstance(region, AssemblyRegion) or hasattr(region, name):
        return getattr(region, name)
    return None


def _parse_axis_lines(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(axis_lines, Mapping):
        raw = [axis_lines.get(ax) for ax in _AXES]
        if any(item is None for item in raw):
            raise ValueError("axis_lines mapping must contain 'x', 'y', and 'z'")
    elif (
        not isinstance(axis_lines, str | bytes)
        and isinstance(axis_lines, Sequence)
        and len(axis_lines) == 3
    ):
        raw = list(axis_lines)
    else:
        raise ValueError("axis_lines must be a mapping with x/y/z or a 3-sequence")

    parsed: list[np.ndarray] = []
    for ax_name, lines in zip(_AXES, raw, strict=True):
        arr = np.asarray(lines, dtype=np.float64)
        if arr.ndim != 1 or arr.size < 2:
            raise ValueError(f"axis_lines[{ax_name!r}] must be 1D with at least 2 entries")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"axis_lines[{ax_name!r}] contains non-finite values")
        if np.any(np.diff(arr) <= 0.0):
            raise ValueError(f"axis_lines[{ax_name!r}] must be strictly increasing")
        parsed.append(arr)
    return (parsed[0], parsed[1], parsed[2])


def _relative_vec_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Relative vector difference ``||a - b|| / ||b||`` (0 when both are zero)."""
    diff = float(np.linalg.norm(a - b))
    ref = float(np.linalg.norm(b))
    if ref == 0.0:
        return 0.0 if diff == 0.0 else float("inf")
    return diff / ref


def coil_moment(regions_or_case: Any) -> dict[str, Any]:
    """Compute exact free-current dipole moment ``sum 0.5 * V * (c x J)`` over coil boxes."""
    regions = _extract_regions(regions_or_case)
    m_total = np.zeros(3, dtype=np.float64)
    box_count = 0
    vol_total = 0.0

    for r_idx, reg in enumerate(regions):
        role = _region_attr(reg, "role")
        if role != "coil":
            continue
        reg_name = _region_attr(reg, "name") or f"region[{r_idx}]"
        j_raw = _region_attr(reg, "current_density")
        j_vec = validate_moment_vector(j_raw, f"coil {reg_name!r} current_density")
        boxes = _region_attr(reg, "boxes")
        if isinstance(boxes, str | bytes) or not isinstance(boxes, Sequence):
            raise ValueError(f"coil {reg_name!r} boxes must be a sequence")
        for b_idx, raw_box in enumerate(boxes):
            x0, x1, y0, y1, z0, z1 = boxfamily._validate_box(raw_box, f"coil {reg_name!r}[{b_idx}]")
            vol = (x1 - x0) * (y1 - y0) * (z1 - z0)
            centroid = np.array(
                [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)],
                dtype=np.float64,
            )
            m_total += 0.5 * vol * np.cross(centroid, j_vec)
            box_count += 1
            vol_total += vol

    return {
        "m_coil": [float(v) for v in m_total],
        "boxes": int(box_count),
        "volume_m3": float(vol_total),
    }


def _assert_box_aligned(
    box: tuple[float, float, float, float, float, float],
    grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    label: str,
    tol: float = _AXIS_TOL,
) -> None:
    for ax_idx, ax_name in enumerate(_AXES):
        coords = grid[ax_idx]
        for bound_idx, bound_val in enumerate((box[2 * ax_idx], box[2 * ax_idx + 1])):
            if not bool(np.any(np.abs(coords - bound_val) <= tol)):
                raise ValueError(
                    f"{label} {ax_name}[{bound_idx}]={bound_val:g} is not aligned to axis_lines"
                )


def coil_moment_quadrature(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    regions_or_case: Any,
    *,
    samples_per_cell: int = 1,
) -> dict[str, Any]:
    """Cross-check free-current dipole moment using tensor-grid cell quadrature."""
    spc = _require_int_ge(samples_per_cell, 1, "samples_per_cell")
    gx, gy, gz = _parse_axis_lines(axis_lines)
    regions = _extract_regions(regions_or_case)

    cx = 0.5 * (gx[:-1] + gx[1:])
    cy = 0.5 * (gy[:-1] + gy[1:])
    cz = 0.5 * (gz[:-1] + gz[1:])
    dx = np.diff(gx)
    dy = np.diff(gy)
    dz = np.diff(gz)

    offsets = (np.arange(spc, dtype=np.float64) + 0.5) / spc
    m_quad = np.zeros(3, dtype=np.float64)
    claimed = np.zeros((cx.size, cy.size, cz.size), dtype=bool)

    for r_idx, reg in enumerate(regions):
        if _region_attr(reg, "role") != "coil":
            continue
        reg_name = _region_attr(reg, "name") or f"region[{r_idx}]"
        j_vec = validate_moment_vector(
            _region_attr(reg, "current_density"),
            f"coil {reg_name!r} current_density",
        )
        boxes = _region_attr(reg, "boxes")
        if isinstance(boxes, str | bytes) or not isinstance(boxes, Sequence):
            raise ValueError(f"coil {reg_name!r} boxes must be a sequence")
        for b_idx, raw_box in enumerate(boxes):
            box = boxfamily._validate_box(raw_box, f"coil {reg_name!r}[{b_idx}]")
            _assert_box_aligned(box, (gx, gy, gz), f"coil {reg_name!r}[{b_idx}]")
            x0, x1, y0, y1, z0, z1 = box
            mx_mask = (cx >= x0 + _AXIS_TOL) & (cx < x1 - _AXIS_TOL)
            my_mask = (cy >= y0 + _AXIS_TOL) & (cy < y1 - _AXIS_TOL)
            mz_mask = (cz >= z0 + _AXIS_TOL) & (cz < z1 - _AXIS_TOL)
            box_mask = mx_mask[:, None, None] & my_mask[None, :, None] & mz_mask[None, None, :]
            new_mask = box_mask & (~claimed)
            claimed |= new_mask
            for i, j, k in np.argwhere(new_mask):
                sub_vol = float(dx[i] * dy[j] * dz[k]) / (spc**3)
                xs = gx[i] + offsets * dx[i]
                ys = gy[j] + offsets * dy[j]
                zs = gz[k] + offsets * dz[k]
                for xv in xs:
                    for yv in ys:
                        for zv in zs:
                            r_pt = np.array([xv, yv, zv], dtype=np.float64)
                            m_quad += 0.5 * sub_vol * np.cross(r_pt, j_vec)

    analytic = np.array(coil_moment(regions)["m_coil"], dtype=np.float64)
    rel_delta = _relative_vec_delta(m_quad, analytic)
    return {
        "m_coil": [float(v) for v in m_quad],
        "m_coil_rel_delta": float(rel_delta),
    }


def _integrate_m_cells(
    grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    m_nodal: np.ndarray,
    cell_indices: np.ndarray,
    spc: int,
) -> np.ndarray:
    gx, gy, gz = grid
    dx = np.diff(gx)
    dy = np.diff(gy)
    dz = np.diff(gz)
    offsets = (np.arange(spc, dtype=np.float64) + 0.5) / spc
    total = np.zeros(3, dtype=np.float64)
    inv_n3 = 1.0 / float(spc**3)
    for i, j, k in cell_indices:
        sub_vol = float(dx[i] * dy[j] * dz[k]) * inv_n3
        xs = gx[i] + offsets * dx[i]
        ys = gy[j] + offsets * dy[j]
        zs = gz[k] + offsets * dz[k]
        for xv in xs:
            for yv in ys:
                for zv in zs:
                    total += sub_vol * _trilinear_sample(grid, m_nodal, (xv, yv, zv))
    return total


def steel_moment(
    steel_boxes: Sequence[Sequence[float]],
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: Any,
    h_nodal: Any,
    *,
    samples_per_cell: int = 1,
    refine: bool = True,
) -> dict[str, Any]:
    """Integrate magnetisation ``M = B/MU0 - H`` over tensor-grid cells inside ``steel_boxes``."""
    spc = _require_int_ge(samples_per_cell, 1, "samples_per_cell")
    if not isinstance(refine, bool):
        raise ValueError(f"refine must be a bool, got {type(refine).__name__}")
    gx, gy, gz = _parse_axis_lines(axis_lines)
    n_nodes = gx.size * gy.size * gz.size

    b_arr = np.asarray(b_nodal, dtype=np.float64)
    h_arr = np.asarray(h_nodal, dtype=np.float64)
    if b_arr.shape != (n_nodes, 3):
        raise ValueError(f"b_nodal must have shape ({n_nodes}, 3), got {b_arr.shape}")
    if h_arr.shape != (n_nodes, 3):
        raise ValueError(f"h_nodal must have shape ({n_nodes}, 3), got {h_arr.shape}")
    if not np.all(np.isfinite(b_arr)):
        raise ValueError("b_nodal contains non-finite values")
    if not np.all(np.isfinite(h_arr)):
        raise ValueError("h_nodal contains non-finite values")

    if isinstance(steel_boxes, str | bytes) or not isinstance(steel_boxes, Sequence):
        raise ValueError("steel_boxes must be a sequence of 6-tuples")
    validated_boxes = [
        boxfamily._validate_box(raw_box, f"steel_boxes[{idx}]")
        for idx, raw_box in enumerate(steel_boxes)
    ]

    cx = 0.5 * (gx[:-1] + gx[1:])
    cy = 0.5 * (gy[:-1] + gy[1:])
    cz = 0.5 * (gz[:-1] + gz[1:])
    dx = np.diff(gx)
    dy = np.diff(gy)
    dz = np.diff(gz)

    selected = np.zeros((cx.size, cy.size, cz.size), dtype=bool)
    for x0, x1, y0, y1, z0, z1 in validated_boxes:
        mx_mask = (cx >= x0 + _AXIS_TOL) & (cx < x1 - _AXIS_TOL)
        my_mask = (cy >= y0 + _AXIS_TOL) & (cy < y1 - _AXIS_TOL)
        mz_mask = (cz >= z0 + _AXIS_TOL) & (cz < z1 - _AXIS_TOL)
        selected |= mx_mask[:, None, None] & my_mask[None, :, None] & mz_mask[None, None, :]

    cell_indices = np.argwhere(selected)
    cell_vols = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    steel_volume = float(np.sum(cell_vols[selected]))

    m_nodal = b_arr / MU0 - h_arr
    grid = (gx, gy, gz)
    m_coarse = _integrate_m_cells(grid, m_nodal, cell_indices, spc)
    if refine:
        m_ref = _integrate_m_cells(grid, m_nodal, cell_indices, 2 * spc)
        rel_delta = _relative_vec_delta(m_ref, m_coarse)
        m_ref_out: list[float] | None = [float(v) for v in m_ref]
        method = (
            f"trilinear M=B/MU0-H midpoint {spc}^3 vs refined {2 * spc}^3 sub-cells per steel cell"
        )
    else:
        m_ref_out = None
        rel_delta = 0.0
        method = f"trilinear M=B/MU0-H midpoint {spc}^3 sub-cells per steel cell (unrefined)"

    return {
        "m_steel": [float(v) for v in m_coarse],
        "m_steel_refined": m_ref_out,
        "rel_delta": float(rel_delta),
        "steel_volume_m3": float(steel_volume),
        "cells": int(cell_indices.shape[0]),
        "method": method,
    }


def dipole_moment(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: Any,
    h_nodal: Any,
    *,
    samples_per_cell: int = 1,
    refine: bool = True,
) -> dict[str, Any]:
    """Compute total dipole moment ``m = m_coil + m_steel`` for an assembly ``Case``."""
    if not isinstance(case, Case) or case.assembly is None:
        raise ValueError("dipole_moment requires a Case with a non-None assembly")

    steel_boxes: list[tuple[float, float, float, float, float, float]] = []
    for reg in case.assembly.regions:
        if reg.role == "steel":
            steel_boxes.extend(reg.boxes)

    coil_info = coil_moment(case)
    steel_info = steel_moment(
        steel_boxes,
        axis_lines,
        b_nodal,
        h_nodal,
        samples_per_cell=samples_per_cell,
        refine=refine,
    )

    try:
        coil_quad = coil_moment_quadrature(axis_lines, case, samples_per_cell=samples_per_cell)
        coil_xcheck: float | None = float(coil_quad["m_coil_rel_delta"])
    except ValueError:
        coil_xcheck = None

    m_coil = np.array(coil_info["m_coil"], dtype=np.float64)
    m_steel = np.array(steel_info["m_steel"], dtype=np.float64)
    m_total = m_coil + m_steel
    return {
        "m": [float(v) for v in m_total],
        "m_coil": [float(v) for v in m_coil],
        "m_steel": [float(v) for v in m_steel],
        "m_steel_refined": steel_info["m_steel_refined"],
        "m_steel_quadrature_rel_delta": float(steel_info["rel_delta"]),
        "coil_moment_cross_check_rel_delta": coil_xcheck,
        "steel_volume_m3": float(steel_info["steel_volume_m3"]),
        "steel_cells": int(steel_info["cells"]),
        "method": f"m = m_coil (exact 0.5*V*(c x J)) + m_steel ({steel_info['method']})",
    }


# ------------------------------------------------ 3. fixed-point & decision logic


def outer_step_metrics(m_prev: Any, m_curr: Any) -> dict[str, Any]:
    """Compute step vector and relative norm change between consecutive dipole moments."""
    prev_vec = validate_moment_vector(m_prev, "m_prev")
    curr_vec = validate_moment_vector(m_curr, "m_curr")
    delta = curr_vec - prev_vec
    delta_norm = float(np.linalg.norm(delta))
    m_norm = float(np.linalg.norm(curr_vec))
    delta_rel = (
        delta_norm / m_norm if m_norm > 0.0 else (0.0 if delta_norm == 0.0 else float("inf"))
    )
    return {
        "m_prev": [float(v) for v in prev_vec],
        "m_curr": [float(v) for v in curr_vec],
        "delta": [float(v) for v in delta],
        "delta_norm": delta_norm,
        "m_norm": m_norm,
        "delta_rel": float(delta_rel),
    }


def _record_moment(record: Mapping[str, Any], label: str) -> np.ndarray:
    raw = record.get("m")
    if raw is None:
        raw = record.get("m_computed")
    if raw is None:
        raise ValueError(f"{label} is missing 'm' / 'm_computed'")
    return validate_moment_vector(raw, f"{label}.m")


def check_convergence(
    history: Sequence[Mapping[str, Any]],
    *,
    rel_tol: float = 1e-3,
    force_tol: float = 0.01,
) -> dict[str, Any]:
    """Check fixed-point convergence on the last two records (strict ``<`` thresholds)."""
    r_tol = _require_positive_finite(rel_tol, "rel_tol")
    f_tol = _require_positive_finite(force_tol, "force_tol")
    if isinstance(history, str | bytes) or not isinstance(history, Sequence):
        raise ValueError("history must be a sequence of record mappings")
    if len(history) < 2:
        return {
            "converged": False,
            "reason": "none",
            "delta_rel": None,
            "force_delta_n": None,
        }

    prev = history[-2]
    curr = history[-1]
    if not isinstance(prev, Mapping) or not isinstance(curr, Mapping):
        raise ValueError("history entries must be mappings")

    m_prev = _record_moment(prev, "history[-2]")
    m_curr = _record_moment(curr, "history[-1]")
    fz_prev = _require_finite_float(prev.get("maxwell_force_z"), "history[-2].maxwell_force_z")
    fz_curr = _require_finite_float(curr.get("maxwell_force_z"), "history[-1].maxwell_force_z")

    step = outer_step_metrics(m_prev, m_curr)
    delta_rel = float(step["delta_rel"])
    force_delta_n = abs(fz_curr - fz_prev)

    moment_hit = delta_rel < r_tol
    force_hit = force_delta_n < f_tol
    if moment_hit and force_hit:
        reason = "both"
    elif moment_hit:
        reason = "moment"
    elif force_hit:
        reason = "force"
    else:
        reason = "none"

    return {
        "converged": bool(moment_hit or force_hit),
        "reason": reason,
        "delta_rel": delta_rel,
        "force_delta_n": float(force_delta_n),
    }


def _team20_records_by_tag(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    if isinstance(records, str | bytes) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")
        if "study" in rec and rec.get("study") != STUDY:
            continue
        kind = rec.get("kind")
        if kind is not None and kind != "team20":
            continue
        tag = rec.get("tag")
        if not isinstance(tag, str) or not tag:
            raise ValueError(f"records[{idx}] is missing a non-empty string 'tag'")
        if "outer_iteration" in rec and rec["outer_iteration"] is not None:
            _require_int_ge(rec["outer_iteration"], 0, f"records[{idx}].outer_iteration")
        grouped.setdefault(tag, []).append(rec)

    for tag in grouped:
        indexed = list(enumerate(grouped[tag]))
        indexed.sort(key=lambda pair: (int(pair[1].get("outer_iteration") or 0), pair[0]))
        grouped[tag] = [rec for _, rec in indexed]
    return grouped


def latest_records_by_tag(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Return the latest TEAM 20 record (largest ``outer_iteration``) per tag."""
    grouped = _team20_records_by_tag(records)
    return {tag: hist[-1] for tag, hist in grouped.items()}


def _tag_mapping_from_input(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    if isinstance(records, Mapping):
        out: dict[str, Mapping[str, Any]] = {}
        for tag, rec in records.items():
            if not isinstance(rec, Mapping):
                raise ValueError(f"record for tag {tag!r} must be a mapping")
            out[str(tag)] = rec
        return out
    return latest_records_by_tag(records)


def box_spread_arithmetic(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute force and pole-field spread over ``B0`` and ``B2`` normalised by ``|B0|``."""
    by_tag = _tag_mapping_from_input(records)
    tags = (BASELINE_RUNG_TAG, SECOND_RUNG_TAG)
    missing = [tag for tag in tags if tag not in by_tag]
    if missing:
        raise ValueError(f"missing required record(s): {', '.join(missing)}")

    force_values: dict[str, float] = {}
    field_values: dict[str, float] = {}
    for tag in tags:
        rec = by_tag[tag]
        fz = _finite_number(rec.get("maxwell_force_z"))
        if fz is None:
            raise ValueError(f"record {tag!r} is missing finite 'maxwell_force_z'")
        bz = _finite_number(rec.get("pole_exact_bz"))
        if bz is None:
            raise ValueError(f"record {tag!r} is missing finite 'pole_exact_bz'")
        force_values[tag] = fz
        field_values[tag] = bz

    force_denom = abs(force_values[BASELINE_RUNG_TAG])
    if not math.isfinite(force_denom) or force_denom == 0.0:
        raise ValueError(
            f"{BASELINE_RUNG_TAG} maxwell_force_z denominator must be finite and non-zero, "
            f"got {force_denom!r}"
        )
    field_denom = abs(field_values[BASELINE_RUNG_TAG])
    if not math.isfinite(field_denom) or field_denom == 0.0:
        raise ValueError(
            f"{BASELINE_RUNG_TAG} pole_exact_bz denominator must be finite and non-zero, "
            f"got {field_denom!r}"
        )

    f_max = max(force_values.values())
    f_min = min(force_values.values())
    f_spread = f_max - f_min
    b_max = max(field_values.values())
    b_min = min(field_values.values())
    b_spread = b_max - b_min

    return {
        "force": {
            "values": force_values,
            "max": f_max,
            "min": f_min,
            "spread_n": f_spread,
            "spread_frac": f_spread / force_denom,
            "denom_n": force_denom,
        },
        "field": {
            "values": field_values,
            "max": b_max,
            "min": b_min,
            "spread_t": b_spread,
            "spread_frac": b_spread / field_denom,
            "denom_t": field_denom,
        },
        "tags": [BASELINE_RUNG_TAG, SECOND_RUNG_TAG],
    }


def abc_verdict(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Apply the pre-declared round-13 asymptotic-boundary decision rule."""
    if isinstance(records, Mapping):
        by_tag = _tag_mapping_from_input(records)
        iter_counts = {
            tag: (int(rec["outer_iteration"]) + 1 if "outer_iteration" in rec else 0)
            for tag, rec in by_tag.items()
        }
    else:
        grouped = _team20_records_by_tag(records)
        by_tag = {tag: hist[-1] for tag, hist in grouped.items()}
        iter_counts = {tag: len(hist) for tag, hist in grouped.items()}

    tags = (BASELINE_RUNG_TAG, SECOND_RUNG_TAG)
    missing = [tag for tag in tags if tag not in by_tag]
    if missing:
        raise ValueError(f"missing required record(s): {', '.join(missing)}")

    per_tag_status: dict[str, dict[str, Any]] = {}
    converged_all = True
    for tag in tags:
        rec = by_tag[tag]
        conv_flag = bool(rec.get("converged_outer") is True)
        n_iters = iter_counts[tag]
        tag_ok = conv_flag and n_iters >= 2
        if not tag_ok:
            converged_all = False
        per_tag_status[tag] = {
            "converged_outer": conv_flag,
            "outer_iterations": n_iters,
            "stop_reason": rec.get("stop_reason"),
        }

    if not converged_all:
        spread_opt: dict[str, Any] | None
        try:
            spread_opt = box_spread_arithmetic(by_tag)
        except ValueError:
            spread_opt = None
        fz0 = _finite_number(by_tag[BASELINE_RUNG_TAG].get("maxwell_force_z"))
        fz2 = _finite_number(by_tag[SECOND_RUNG_TAG].get("maxwell_force_z"))
        return {
            "rule": "not_converged",
            "text": VERDICT_NOT_CONVERGED,
            "force_spread_frac": spread_opt["force"]["spread_frac"] if spread_opt else None,
            "field_spread_frac": spread_opt["field"]["spread_frac"] if spread_opt else None,
            "force_spread_n": spread_opt["force"]["spread_n"] if spread_opt else None,
            "field_spread_t": spread_opt["field"]["spread_t"] if spread_opt else None,
            "force_spread_arithmetic": spread_opt["force"] if spread_opt else None,
            "field_spread_arithmetic": spread_opt["field"] if spread_opt else None,
            "b0_gate": gate_arithmetic(abs(fz0)) if fz0 is not None else None,
            "second_gate": gate_arithmetic(abs(fz2)) if fz2 is not None else None,
            "converged_all": False,
            "per_tag": per_tag_status,
        }

    spread = box_spread_arithmetic(by_tag)
    f_frac = spread["force"]["spread_frac"]
    b_frac = spread["field"]["spread_frac"]
    if f_frac <= ABC_FORCE_SPREAD_MAX and b_frac <= ABC_FIELD_SPREAD_MAX:
        rule, text = "works", VERDICT_WORKS
    else:
        rule, text = "partial", VERDICT_PARTIAL

    fz0_val = abs(spread["force"]["values"][BASELINE_RUNG_TAG])
    fz2_val = abs(spread["force"]["values"][SECOND_RUNG_TAG])
    return {
        "rule": rule,
        "text": text,
        "force_spread_frac": f_frac,
        "field_spread_frac": b_frac,
        "force_spread_n": spread["force"]["spread_n"],
        "field_spread_t": spread["field"]["spread_t"],
        "force_spread_arithmetic": spread["force"],
        "field_spread_arithmetic": spread["field"],
        "b0_gate": gate_arithmetic(fz0_val),
        "second_gate": gate_arithmetic(fz2_val),
        "converged_all": True,
        "per_tag": per_tag_status,
    }


def sphere_verdict(rel_l2: float) -> dict[str, Any]:
    """Classify a Stage 1 sphere 49-probe relative L2 error against 10R/20R thresholds."""
    val = _require_non_negative_finite(rel_l2, "rel_l2")
    success = val <= SPHERE_SUCCESS_REL_L2
    strong = val <= SPHERE_STRONG_REL_L2
    if strong:
        text = f"STRONG (<= {SPHERE_STRONG_REL_L2 * 100.0:.4f}% 20R level)"
    elif success:
        text = f"SUCCESS (<= {SPHERE_SUCCESS_REL_L2 * 100.0:.4f}% 10R level)"
    else:
        text = f"BELOW TARGET (> {SPHERE_SUCCESS_REL_L2 * 100.0:.4f}% 10R level)"
    return {
        "rel_l2": val,
        "success": bool(success),
        "strong": bool(strong),
        "text": text,
    }


# ------------------------------------------------ 4. Stage 1 sphere validation


def sphere_probes(radius: float = SPHERE_RADIUS) -> tuple[tuple[float, float, float], ...]:
    """Return the exact 49 deterministic probes of ``test_elmer_open_boundary._omega_b_probes``."""
    r = _require_positive_finite(radius, "radius")
    a_half = r / math.sqrt(3.0)
    points: list[tuple[float, float, float]] = [
        (0.0, 0.0, 0.0),
        (0.5 * a_half, 0.0, 0.0),
        (-0.5 * a_half, 0.0, 0.0),
        (0.0, 0.5 * a_half, 0.0),
        (0.0, -0.5 * a_half, 0.0),
        (0.0, 0.0, 0.5 * a_half),
        (0.0, 0.0, -0.5 * a_half),
    ]
    for mult in SPHERE_EXTERIOR_RADII:
        rho = mult * r
        points.extend(
            [
                (rho, 0.0, 0.0),
                (-rho, 0.0, 0.0),
                (0.0, rho, 0.0),
                (0.0, -rho, 0.0),
                (0.0, 0.0, rho),
                (0.0, 0.0, -rho),
            ]
        )
    return tuple(points)


def probe_l2_metrics(
    points: Sequence[Sequence[float]],
    b_vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    radius: float = SPHERE_RADIUS,
    mp: float = SPHERE_MP,
    mu_r: float = SPHERE_MU_R,
) -> dict[str, Any]:
    """Compute 49-probe relative L2 error metrics against analytic ``sphere_magnet_B``."""
    r_val = _require_positive_finite(radius, "radius")
    mp_val = _require_finite_float(mp, "mp")
    mur_val = _require_positive_finite(mu_r, "mu_r")
    pts = list(points)
    b_arr = np.asarray(b_vectors, dtype=np.float64)
    if not pts:
        raise ValueError("points must not be empty")
    if b_arr.shape != (len(pts), 3):
        raise ValueError(f"b_vectors must have shape ({len(pts)}, 3), got {b_arr.shape}")

    num_all = 0.0
    den_all = 0.0
    num_ext = 0.0
    den_ext = 0.0
    for pt, b_vec in zip(pts, b_arr, strict=True):
        pt_t = (float(pt[0]), float(pt[1]), float(pt[2]))
        b_exact = sphere_magnet_B(r_val, mp_val, pt_t, mu_r=mur_val)
        err_sq = float(np.sum((b_vec - b_exact) ** 2))
        ref_sq = float(np.sum(b_exact**2))
        num_all += err_sq
        den_all += ref_sq
        if math.sqrt(sum(c * c for c in pt_t)) > r_val:
            num_ext += err_sq
            den_ext += ref_sq

    if den_all == 0.0:
        raise ValueError("analytic reference norm is zero")
    l2_sq = num_all / den_all
    rel_l2 = math.sqrt(l2_sq)
    ext_rel_l2 = math.sqrt(num_ext / den_ext) if den_ext > 0.0 else 0.0
    return {
        "probes": len(pts),
        "rel_l2": float(rel_l2),
        "l2_sq": float(l2_sq),
        "ext_rel_l2": float(ext_rel_l2),
        "rel_l2_percent": float(100.0 * rel_l2),
        "ext_rel_l2_percent": float(100.0 * ext_rel_l2),
    }


def _docker_run_cmd(workdir: Path, image: str, script: str) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{workdir}:/w",
        "-w",
        "/w",
        "--env",
        "OMP_NUM_THREADS=1",
        "--ulimit",
        "stack=-1",
        image,
        "bash",
        "-lc",
        script,
    ]


def run_sphere_validation(
    *,
    out_path: Path = DEFAULT_RECORD_PATH,
    box_mult: float = SPHERE_BOX_MULT,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run Stage 1 sphere validation (Dirichlet baseline and dipole-matched outer BC)."""
    try:
        bm = _require_positive_finite(box_mult, "box_mult")
        if bm < SPHERE_BOX_MULT:
            raise ValueError(f"box_mult must be >= {SPHERE_BOX_MULT}, got {bm!r}")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if os.environ.get("MAGWAVE_TEAM20_SOLVE") != "1":
        print("SKIP: solve is env-gated; set MAGWAVE_TEAM20_SOLVE=1 to run sphere validation")
        return 3

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    probes = sphere_probes(SPHERE_RADIUS)
    moment_dipole = sphere_moment(SPHERE_RADIUS, SPHERE_MP, SPHERE_MU_R)
    dirichlet_rel_l2: float | None = None
    rows: list[dict[str, Any]] = []

    for mode, m_used in (("dirichlet", (0.0, 0.0, 0.0)), ("dipole", moment_dipole)):
        with tempfile.TemporaryDirectory(prefix="magwave-elmer-openboundary-sphere-") as tmp:
            workdir = Path(tmp)
            os.chmod(workdir, 0o777)  # noqa: S103
            mesh_dir = workdir / "mesh"
            mesh_dir.mkdir()
            os.chmod(mesh_dir, 0o777)  # noqa: S103

            mesh_info = write_sphere_box_mesh(
                mesh_dir,
                sphere_radius=SPHERE_RADIUS,
                box_half=bm * SPHERE_RADIUS,
                n_face=12,
                shell_layers=3,
                outer_layers=10,
                axis_probe_radii=[mult * SPHERE_RADIUS for mult in SPHERE_EXTERIOR_RADII],
                center=(0.0, 0.0, 0.0),
                body_ids=(1, 2),
                inner_box_half=SPHERE_BOX_MULT * SPHERE_RADIUS,
            )
            base_sif = sphere_magnet_sif(
                magnetization=(0.0, 0.0, SPHERE_MP),
                mu_r=SPHERE_MU_R,
                outer_boundary_ids=(1, 2, 3, 4, 5, 6),
                output_name="result",
                mesh_dir="mesh",
                air_body_id=1,
                sphere_body_id=2,
            )
            sif_text = replace_sphere_outer_bc(base_sif, m_used)
            (workdir / "case.sif").write_text(sif_text, encoding="utf-8")

            script = (
                "trap 'rm -f /w/mesh/*.vtu; chmod 666 /w/solve.log /w/result.vtu 2>/dev/null' "
                "EXIT && cd /w && ElmerSolver case.sif > solve.log 2>&1 && "
                "cp /w/mesh/result_t0001.vtu /w/result.vtu && echo SOLVED"
            )
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    _docker_run_cmd(workdir, image, script),
                    capture_output=True,
                    text=True,
                    timeout=3600,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                print(
                    f"ERROR: sphere ElmerSolver timed out after 3600 s (mode={mode}, box={bm:g}R)",
                    file=sys.stderr,
                )
                return 1
            wall_time_s = time.perf_counter() - t0

            solve_log_path = workdir / "solve.log"
            if proc.returncode != 0 and not solve_log_path.exists():
                detail = _one_line(proc.stderr or proc.stdout)
                print(f"SKIP: docker container execution failed: {detail}")
                return 3

            log_text = (
                solve_log_path.read_text(encoding="utf-8", errors="replace")
                if solve_log_path.exists()
                else ""
            )
            vtu_path = workdir / "result.vtu"
            if (
                proc.returncode != 0
                or "SOLVED" not in proc.stdout
                or "Elmer Solver: ALL DONE" not in log_text
                or not vtu_path.exists()
            ):
                tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
                print(
                    f"ERROR: sphere ElmerSolver failed with exit code {proc.returncode} "
                    f"(mode={mode}, box={bm:g}R): {_one_line(tail)}",
                    file=sys.stderr,
                )
                return 1

            solver_version = solver_version_from_log(log_text) or "unknown"
            points, vectors = read_nodal_vectors(vtu_path)
            b_nodal = vectors["magnetic flux density"]
            pts_list = points.tolist()
            sampled_b = np.array(
                [b_nodal[node_at(pts_list, pt)] for pt in probes], dtype=np.float64
            )
            metrics = probe_l2_metrics(
                probes,
                sampled_b,
                radius=SPHERE_RADIUS,
                mp=SPHERE_MP,
                mu_r=SPHERE_MU_R,
            )

        if mode == "dirichlet":
            dirichlet_rel_l2 = metrics["rel_l2"]
            reduction: float | None = None
        else:
            ref_d = dirichlet_rel_l2 if dirichlet_rel_l2 is not None else DIRICHLET_5R_REL_L2
            reduction = ref_d / metrics["rel_l2"] if metrics["rel_l2"] > 0.0 else None

        rec: dict[str, Any] = {
            "study": STUDY,
            "kind": "sphere",
            "mode": mode,
            "box_mult": float(bm),
            "radius": SPHERE_RADIUS,
            "mp": SPHERE_MP,
            "mu_r": SPHERE_MU_R,
            "moment": [float(v) for v in m_used],
            "probes": metrics["probes"],
            "rel_l2": metrics["rel_l2"],
            "l2_sq": metrics["l2_sq"],
            "ext_rel_l2": metrics["ext_rel_l2"],
            "reduction_vs_dirichlet": reduction,
            "elements": int(mesh_info["elements"]),
            "nodes": int(mesh_info["nodes"]),
            "wall_time_s": float(wall_time_s),
            "image_digest": str(digest),
            "solver_version": str(solver_version),
            "timestamp": datetime.now(UTC).isoformat(),
        }
        round3._append_record(out_path, rec)
        rows.append(rec)

    print("| mode | box | probes | rel_L2 (%) | L2_sq | reduction | verdict |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for rec in rows:
        sv = sphere_verdict(rec["rel_l2"])
        red = rec["reduction_vs_dirichlet"]
        red_str = f"{red:.2f}x" if red is not None else "n/a"
        print(
            f"| {rec['mode']} | {rec['box_mult']:g}R | {rec['probes']} | "
            f"{rec['rel_l2'] * 100.0:.4f} | {rec['l2_sq']:.4e} | {red_str} | {sv['text']} |"
        )
    return 0


# ------------------------------------------------ 5. TEAM 20 build & guards


def build_case(tag: str, out_path: Path | None = None) -> dict[str, Any]:
    """Build and write a rung case JSON via round 12's ``write_rung``."""
    dest = out_path if out_path is not None else default_case_path(tag)
    return write_rung(dest, tag)


def validate_case_for_run(
    case_path: Path,
    tag: str,
    *,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> dict[str, Any]:
    """Validate case identity, outer box, containment, and near-window mesh identity."""
    h = boxfamily.rung_half_extent(tag)
    expected_box = boxfamily.expected_outer_box(tag)
    _require_int_ge(max_iterations, 1, "max_iterations")
    if not case_path.exists():
        raise ValueError(f"case file not found: {case_path}")
    if case_path.resolve() == round3.TEAM20_CASE_PATH.resolve():
        raise ValueError(f"refusing to run shipped example case directly: {case_path}")

    shipped_text = round3.TEAM20_CASE_PATH.read_text(encoding="utf-8")
    shipped_dict = json.loads(shipped_text)
    case_text = case_path.read_text(encoding="utf-8")
    case_dict = json.loads(case_text)
    if not isinstance(case_dict, Mapping):
        raise ValueError(f"{case_path} must contain a JSON object")

    paths = diff_paths(shipped_dict, case_dict)
    expected_paths = boxfamily._expected_diff_paths(tag)
    if paths != expected_paths:
        raise ValueError(
            f"rung {tag!r} device diff guard failed: diff_paths={paths!r} "
            f"!= expected {expected_paths!r}"
        )

    case_assembly = case_dict.get("assembly")
    if not isinstance(case_assembly, Mapping) or "outer_box" not in case_assembly:
        raise ValueError(f"{case_path}: missing 'assembly.outer_box'")

    containment = check_containment(case_assembly["outer_box"], case_assembly["regions"])
    if not containment["ok"]:
        raise ValueError(
            f"rung {tag!r} containment guard failed: {'; '.join(containment['violations'])}"
        )

    if not boxfamily._outer_boxes_close(case_assembly["outer_box"], expected_box, tol=_AXIS_TOL):
        raise ValueError(
            f"rung {tag!r} outer_box {case_assembly['outer_box']!r} does not match "
            f"expected {expected_box!r}"
        )

    shipped_case = Case.from_json(shipped_text)
    case = Case.from_json(case_text)
    if case.assembly is None or not boxfamily._outer_boxes_close(
        case.assembly.outer_box, expected_box, tol=_AXIS_TOL
    ):
        raise ValueError(f"rung {tag!r} parsed outer_box does not match expected {expected_box!r}")

    engine = ElmerEngine(
        image=image,
        allow_pull=allow_pull,
        material_model="nonlinear",
        solve_timeout_s=7200,
        assembly_linear_tolerance=1e-3,
        assembly_linear_max_iterations=4000,
        max_iterations=max_iterations,
        nonlinear_tolerance=1e-5,
    )
    mesh_identity = mesh_identity_guard(shipped_case, case, engine)

    return {
        "tag": tag,
        "arm": RUNG_ARMS[tag],
        "scale": float(RUNG_SCALES[tag]),
        "half_extent_m": h,
        "outer_box": expected_box,
        "diff_paths": paths,
        "containment": containment,
        "mesh_identity": mesh_identity,
        "case": case,
        "engine": engine,
    }


# ------------------------------------------------ 6. solve, iterate & formatting


def _resolve_gauge_and_boundary(m_used: np.ndarray, gauge: str | None) -> tuple[str, str]:
    if _is_exact_zero_vec(m_used):
        if gauge is not None and gauge not in _VALID_GAUGES:
            raise ValueError(f"gauge must be one of {_VALID_GAUGES}, got {gauge!r}")
        return (gauge or "tree", "dirichlet")
    if gauge is not None and gauge != "lagrange":
        raise ValueError(
            "nonzero dipole outer BC requires gauge='lagrange' "
            "(Stage 0 measured that the tree gauge does not honour inhomogeneous MATC AV values)"
        )
    return ("lagrange", "dipole-matc")


def _solve_one_iteration(
    *,
    validated: Mapping[str, Any],
    iteration: int,
    m_used: np.ndarray,
    gauge: str,
    boundary_form: str,
    digest: str,
    image: str,
    max_iterations: int,
) -> dict[str, Any]:
    tag: str = validated["tag"]
    case: Case = validated["case"]
    engine: ElmerEngine = validated["engine"]
    mesh_identity: Mapping[str, Any] = validated["mesh_identity"]
    guard_hexes = int(mesh_identity["elements"])
    guard_nodes = int(mesh_identity["nodes"])

    assert case.assembly is not None
    regions_by_name = {reg.name: reg for reg in case.assembly.regions}
    px0, px1, py0, py1, pz0, pz1 = regions_by_name["pole"].boxes[0]
    pole_box: BoxBounds = ((px0, px1), (py0, py1), (pz0, pz1))

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-openboundary-") as tmp:
        workdir = Path(tmp)
        os.chmod(workdir, 0o777)  # noqa: S103
        mesh_dir = workdir / "mesh"
        mesh_dir.mkdir()
        os.chmod(mesh_dir, 0o777)  # noqa: S103

        mesh_info, sif_text, _kind = engine._prepare_assembly(case, mesh_dir)
        decorated = decorate_study_sif(sif_text)
        if _is_exact_zero_vec(m_used):
            study_sif = decorated
        else:
            study_sif = open_boundary_sif(decorated, m_used, gauge=gauge)
        (workdir / "case.sif").write_text(study_sif, encoding="utf-8")

        script = (
            "trap 'rm -f /w/mesh/*.vtu; chmod 666 /w/solve.log /w/result.vtu 2>/dev/null' EXIT && "
            "cd /w && "
            "ElmerSolver case.sif > solve.log 2>&1 && "
            "cp /w/mesh/result_t0001.vtu /w/result.vtu && "
            "echo SOLVED"
        )
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                _docker_run_cmd(workdir, image, script),
                capture_output=True,
                text=True,
                timeout=7200,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"ElmerSolver timed out after 7200 s "
                f"(tag={tag}, iter={iteration}, hexes={guard_hexes}, nodes={guard_nodes})"
            ) from exc
        wall_time_s = time.perf_counter() - t0

        solve_log_path = workdir / "solve.log"
        if proc.returncode != 0 and not solve_log_path.exists():
            detail = _one_line(proc.stderr or proc.stdout)
            raise _DockerSkipError(f"docker container execution failed: {detail}")

        log_text = (
            solve_log_path.read_text(encoding="utf-8", errors="replace")
            if solve_log_path.exists()
            else ""
        )
        if proc.returncode != 0:
            tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
            raise RuntimeError(
                f"ElmerSolver failed with exit code {proc.returncode} "
                f"(tag={tag}, iter={iteration}, hexes={guard_hexes}, nodes={guard_nodes}): "
                f"{_one_line(tail)}"
            )

        nl_converged, nl_iters, nl_final_res, _nl_history = nonlinear_convergence_from_log(
            log_text,
            tol=1e-5,
            max_iterations=max_iterations,
        )
        if not nl_converged:
            raise RuntimeError(
                "Elmer nonlinear solver did not converge "
                f"(iterations={nl_iters}, final_relative_residual={nl_final_res:.6e}, "
                f"hexes={guard_hexes}, nodes={guard_nodes})"
            )

        vtu_path = workdir / "result.vtu"
        if "SOLVED" not in proc.stdout or not vtu_path.exists():
            tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
            raise RuntimeError(
                f"ElmerSolver failed with exit code {proc.returncode} "
                f"(tag={tag}, iter={iteration}, hexes={guard_hexes}, nodes={guard_nodes}): "
                f"{_one_line(tail)}"
            )

        solver_version = solver_version_from_log(log_text) or "unknown"
        elmer_nodal_force = round4.parse_reduced_force(log_text, component_name="pole")
        electric_energy_j, magnetic_energy_j, magnetic_coenergy_j = round5.parse_energy_values(
            log_text
        )

        points, vectors = read_nodal_vectors(vtu_path)
        for required_array in ("magnetic flux density", "magnetic field strength", "nodal force"):
            if required_array not in vectors:
                raise RuntimeError(
                    f"VTU result missing {required_array!r} vector array (found {sorted(vectors)})"
                )

    b_nodal = vectors["magnetic flux density"]
    h_nodal = vectors["magnetic field strength"]
    nodal_force = vectors["nodal force"]
    axis_lines = mesh_info["axis_lines"]

    moment_info = dipole_moment(case, axis_lines, b_nodal, h_nodal)
    pole_metrics = compute_pole_field_metrics(case, axis_lines, b_nodal)
    yoke_bz, yoke_bz_refined, yoke_bz_rel_delta = compute_yoke_mean_bz_metrics(
        case, axis_lines, b_nodal
    )
    vtu_nodal_sum = round4.sum_nodal_force_over_box(points, nodal_force, pole_box)
    mesh_stats = round3.measure_mesh_stats(mesh_info)

    mw_box = pole_force_box(case.assembly)
    mu_at = steel_mu_lookup(case.assembly)
    mw_rep = box_force(axis_lines, b_nodal, mw_box, samples=(9, 5), mu_at=mu_at, refine=True)
    maxwell_force_faces = {face.name: float(face.force_n[2]) for face in mw_rep.faces}
    maxwell_force_face_in_steel = {face.name: bool(face.in_steel) for face in mw_rep.faces}

    return {
        "study": STUDY,
        "kind": "team20",
        "tag": tag,
        "arm": validated["arm"],
        "scale": validated["scale"],
        "half_extent_m": validated["half_extent_m"],
        "outer_box": validated["outer_box"],
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "outer_iteration": int(iteration),
        "m_used": [float(v) for v in m_used],
        "m": list(moment_info["m"]),
        "m_computed": list(moment_info["m"]),
        "m_steel": list(moment_info["m_steel"]),
        "m_steel_refined": moment_info["m_steel_refined"],
        "m_coil": list(moment_info["m_coil"]),
        "m_steel_quadrature_rel_delta": moment_info["m_steel_quadrature_rel_delta"],
        "coil_moment_cross_check_rel_delta": moment_info["coil_moment_cross_check_rel_delta"],
        "steel_volume_m3": moment_info["steel_volume_m3"],
        "steel_cells": moment_info["steel_cells"],
        "moment_method": moment_info["method"],
        "gauge": gauge,
        "boundary_form": boundary_form,
        "m_delta_rel": None,
        "converged_outer": False,
        "stop_reason": None,
        "geometry": GEOMETRY_DESC,
        "clearance_policy": CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
        "device_diff_paths": [list(p) for p in validated["diff_paths"]],
        "containment_ok": bool(validated["containment"]["ok"]),
        "near_window_identical": bool(mesh_identity["near_window_identical"]),
        "mesh_unchanged_from_shipped": bool(mesh_identity["mesh_unchanged_from_shipped"]),
        "axis_line_counts": dict(mesh_identity["axis_line_counts"]),
        "elements": mesh_stats["elements"],
        "nodes": mesh_stats["nodes"],
        "cell_size_min": mesh_stats["cell_size_min"],
        "cell_size_max": mesh_stats["cell_size_max"],
        "pole_axial_cells": mesh_stats["pole_axial_cells"],
        "pole_axial_mean_m": mesh_stats["pole_axial_mean_m"],
        "wall_time_s": float(wall_time_s),
        "iterations": int(nl_iters),
        "max_iterations": int(max_iterations),
        "final_relative_residual": float(nl_final_res),
        "converged": bool(nl_converged),
        "electric_field_energy_j": float(electric_energy_j),
        "magnetic_field_energy_j": float(magnetic_energy_j),
        "magnetic_coenergy_j": float(magnetic_coenergy_j),
        "energy_method": ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [float(v) for v in elmer_nodal_force],
        "elmer_nodal_force_z": float(elmer_nodal_force[2]),
        "vtu_nodal_force_sum_n": [float(v) for v in vtu_nodal_sum],
        "vtu_nodal_force_sum_z": float(vtu_nodal_sum[2]),
        "nodal_method": NODAL_METHOD_DESC,
        "maxwell_box": [list(pair) for pair in mw_box],
        "maxwell_samples": [9, 5],
        "maxwell_force_n": [float(v) for v in mw_rep.force_n],
        "maxwell_force_z": float(mw_rep.force_z),
        "maxwell_force_refined_z": float(mw_rep.force_refined_n[2]),
        "maxwell_quadrature_rel_delta": float(mw_rep.quadrature_rel_delta),
        "maxwell_mu_model": str(mw_rep.mu_model),
        "maxwell_force_faces": maxwell_force_faces,
        "maxwell_force_face_in_steel": maxwell_force_face_in_steel,
        "yoke_mean_bz": float(yoke_bz),
        "yoke_mean_bz_refined": float(yoke_bz_refined),
        "yoke_mean_bz_rel_delta": float(yoke_bz_rel_delta),
        "image_digest": str(digest),
        "solver_version": str(solver_version),
        **pole_metrics,
    }


class _DockerSkipError(RuntimeError):
    """Internal marker for pre-solve Docker launch failures that should SKIP (exit 3)."""


def run_iteration(
    *,
    tag: str,
    case_path: Path,
    out_path: Path,
    iteration: int = 0,
    m_used: Sequence[float] = (0.0, 0.0, 0.0),
    gauge: str | None = None,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> int:
    """Validate and run one TEAM 20 outer-boundary iteration."""
    try:
        iter_idx = _require_int_ge(iteration, 0, "iteration")
        m_vec = validate_moment_vector(m_used, "m_used")
        resolved_gauge, boundary_form = _resolve_gauge_and_boundary(m_vec, gauge)
        validated = validate_case_for_run(
            case_path,
            tag,
            image=image,
            allow_pull=allow_pull,
            max_iterations=max_iterations,
        )
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if os.environ.get("MAGWAVE_TEAM20_SOLVE") != "1":
        print("SKIP: solve is env-gated; set MAGWAVE_TEAM20_SOLVE=1 to run the open-boundary solve")
        return 3

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    try:
        record = _solve_one_iteration(
            validated=validated,
            iteration=iter_idx,
            m_used=m_vec,
            gauge=resolved_gauge,
            boundary_form=boundary_form,
            digest=digest,
            image=image,
            max_iterations=max_iterations,
        )
    except _DockerSkipError as exc:
        print(f"SKIP: {exc}")
        return 3
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def iterate(
    *,
    tag: str,
    case_path: Path,
    out_path: Path,
    max_outer: int = 6,
    rel_tol: float = 1e-3,
    force_tol: float = 0.01,
    max_iterations: int = 40,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run the TEAM 20 dipole-matched outer-boundary fixed-point loop."""
    try:
        n_outer = _require_int_ge(max_outer, 1, "max_outer")
        r_tol = _require_positive_finite(rel_tol, "rel_tol")
        f_tol = _require_positive_finite(force_tol, "force_tol")
        validated = validate_case_for_run(
            case_path,
            tag,
            image=image,
            allow_pull=allow_pull,
            max_iterations=max_iterations,
        )
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if os.environ.get("MAGWAVE_TEAM20_SOLVE") != "1":
        print("SKIP: solve is env-gated; set MAGWAVE_TEAM20_SOLVE=1 to run the open-boundary loop")
        return 3

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    history: list[dict[str, Any]] = []
    m_next = np.zeros(3, dtype=np.float64)
    for outer_idx in range(n_outer):
        resolved_gauge, boundary_form = _resolve_gauge_and_boundary(m_next, None)
        try:
            record = _solve_one_iteration(
                validated=validated,
                iteration=outer_idx,
                m_used=m_next,
                gauge=resolved_gauge,
                boundary_form=boundary_form,
                digest=digest,
                image=image,
                max_iterations=max_iterations,
            )
        except _DockerSkipError as exc:
            print(f"SKIP: {exc}")
            return 3
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        prospective = [*history, record]
        if outer_idx >= 1:
            conv = check_convergence(prospective, rel_tol=r_tol, force_tol=f_tol)
            record["m_delta_rel"] = conv["delta_rel"]
            if conv["converged"]:
                record["converged_outer"] = True
                record["stop_reason"] = conv["reason"]
            elif outer_idx == n_outer - 1:
                record["stop_reason"] = "max_outer_iterations"
        elif outer_idx == n_outer - 1:
            record["stop_reason"] = "max_outer_iterations"

        print(format_record_block(record))
        round3._append_record(out_path, record)
        history.append(record)
        if record["converged_outer"]:
            break
        m_next = validate_moment_vector(record["m_computed"], "m_computed")

    print(
        "\n| iter | boundary | gauge | m_z (A m^2) | |delta m|/|m| | Fz (N) | pole_exact_bz (T) |"
    )
    print("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
    for rec in history:
        mz = _finite_number(rec["m_computed"][2])
        mz_str = f"{mz:+.6f}" if mz is not None else "n/a"
        print(
            f"| {rec['outer_iteration']} | {rec['boundary_form']} | {rec['gauge']} | {mz_str} | "
            f"{_fmt_opt_float(rec.get('m_delta_rel'), '.3e')} | "
            f"{_fmt_opt_float(rec.get('maxwell_force_z'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('pole_exact_bz'), '+.6f')} |"
        )
    return 0


def _fmt_opt_float(value: Any, fmt: str) -> str:
    num = _finite_number(value)
    return "n/a" if num is None else format(num, fmt)


def _fmt_opt_int(value: Any) -> str:
    if isinstance(value, bool | np.bool_) or not _is_real_number(value):
        return "n/a"
    if not math.isfinite(float(value)):
        return "n/a"
    return str(int(value))


def _fmt_opt_pct(value: Any) -> str:
    num = _finite_number(value)
    return "n/a" if num is None else f"{num * 100.0:.4f}%"


def _fmt_vec(value: Any, unit: str) -> str:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes) and len(value) == 3:
        nums = [_finite_number(v) for v in value]
        if all(n is not None for n in nums):
            x, y, z = (float(n) for n in nums if n is not None)
            return f"[{x:+.6f}, {y:+.6f}, {z:+.6f}] {unit}"
    return "n/a"


def _fmt_force_line(scalar_val: Any, vec_val: Any) -> str:
    s_str = _fmt_opt_float(scalar_val, "+.6f")
    if s_str == "n/a":
        return "n/a"
    v_str = _fmt_vec(vec_val, "N")
    return f"{s_str} N" if v_str == "n/a" else f"{s_str} N ({v_str})"


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for a round-13 open-boundary record."""
    study = str(record.get("study", "unknown"))
    tag = str(record.get("tag", "n/a"))
    iter_str = _fmt_opt_int(record.get("outer_iteration"))
    m_comp = record.get("m_computed") if record.get("m_computed") is not None else record.get("m")
    exc_num = _finite_number(record.get("excitation_at"))
    exc_str = f"{exc_num:g} AT" if exc_num is not None else "n/a"
    wall_num = _finite_number(record.get("wall_time_s"))
    wall_str = f"{wall_num:.2f} s" if wall_num is not None else "n/a"

    exact_str = _fmt_opt_float(record.get("pole_exact_bz"), "+.6f")
    exact_disp = f"{exact_str} T" if exact_str != "n/a" else "n/a"
    bz_str = _fmt_opt_float(record.get("pole_mean_bz"), "+.6f")
    bz_disp = f"{bz_str} T" if bz_str != "n/a" else "n/a"
    bz_ref_raw = record.get("pole_mean_bz_refined")
    if bz_ref_raw is None:
        bz_ref_raw = record.get("pole_refined_bz")
    bz_ref_str = _fmt_opt_float(bz_ref_raw, "+.6f")
    bz_ref_disp = f"{bz_ref_str} T" if bz_ref_str != "n/a" else "n/a"
    yoke_str = _fmt_opt_float(record.get("yoke_mean_bz"), "+.6f")
    yoke_disp = f"{yoke_str} T" if yoke_str != "n/a" else "n/a"
    mw_z = _fmt_opt_float(record.get("maxwell_force_z"), "+.6f")
    mw_z_disp = f"{mw_z} N" if mw_z != "n/a" else "n/a"
    mw_ref = _fmt_opt_float(record.get("maxwell_force_refined_z"), "+.6f")
    mw_ref_disp = f"{mw_ref} N" if mw_ref != "n/a" else "n/a"

    faces_raw = record.get("maxwell_force_faces")
    in_steel_raw = record.get("maxwell_force_face_in_steel")
    face_lines: list[str] = []
    if isinstance(faces_raw, Mapping) and faces_raw:
        ordered = [name for name in _FACE_ORDER if name in faces_raw]
        ordered.extend(name for name in faces_raw if name not in ordered)
        for name in ordered:
            fz_disp = _fmt_opt_float(faces_raw.get(name), "+.6f")
            steel_val = in_steel_raw.get(name) if isinstance(in_steel_raw, Mapping) else None
            steel_str = str(steel_val) if steel_val is not None else "n/a"
            face_lines.append(f"    {name:<6s} : {fz_disp} N (in_steel={steel_str})")
    else:
        face_lines.append("    n/a")

    m_delta_str = _fmt_opt_float(record.get("m_delta_rel"), ".3e")
    steel_qd_str = _fmt_opt_float(record.get("m_steel_quadrature_rel_delta"), ".3e")
    coil_xd_str = _fmt_opt_float(record.get("coil_moment_cross_check_rel_delta"), ".3e")
    stop_val = record.get("stop_reason")
    stop_str = str(stop_val) if stop_val is not None else "n/a"
    conv_outer = record.get("converged_outer")
    conv_outer_str = str(conv_outer) if conv_outer is not None else "n/a"

    lines = [
        f"=== TEAM 20 Round-13 Open-Boundary Study [{study}]: {tag} iter {iter_str} ===",
        f"  tag                             : {tag}",
        f"  outer_iteration                 : {iter_str}",
        f"  boundary_form                   : {record.get('boundary_form', 'n/a')}",
        f"  gauge                           : {record.get('gauge', 'n/a')}",
        f"  m_used                          : {_fmt_vec(record.get('m_used'), 'A m^2')}",
        f"  m_computed                      : {_fmt_vec(m_comp, 'A m^2')}",
        f"  m_coil                          : {_fmt_vec(record.get('m_coil'), 'A m^2')}",
        f"  m_steel                         : {_fmt_vec(record.get('m_steel'), 'A m^2')}",
        f"  m_steel_quadrature_rel_delta    : {steel_qd_str}",
        f"  coil_moment_cross_check_delta   : {coil_xd_str}",
        f"  m_delta_rel                     : {m_delta_str}",
        f"  stop_reason                     : {stop_str}",
        f"  converged_outer                 : {conv_outer_str}",
        f"  outer_box                       : {record.get('outer_box', 'n/a')}",
        f"  excitation_at                   : {exc_str}",
        (
            f"  mesh                            : {_fmt_opt_int(record.get('elements'))} hexes, "
            f"{_fmt_opt_int(record.get('nodes'))} nodes "
            f"(cell range {round4._cell_range_mm_str(record)} mm, "
            f"pole_axial_cells={_fmt_opt_int(record.get('pole_axial_cells'))})"
        ),
        (
            f"  guards                          : "
            f"device_diff_paths={record.get('device_diff_paths', 'n/a')}, "
            f"containment_ok={record.get('containment_ok', 'n/a')}, "
            f"near_window_identical={record.get('near_window_identical', 'n/a')}, "
            f"mesh_unchanged_from_shipped={record.get('mesh_unchanged_from_shipped', 'n/a')}"
        ),
        f"  wall_time_s                     : {wall_str}",
        (
            f"  convergence                     : converged={record.get('converged', 'n/a')} "
            f"iterations={_fmt_opt_int(record.get('iterations'))} "
            f"max_iterations={_fmt_opt_int(record.get('max_iterations'))} "
            f"final_relative_residual={_fmt_opt_float(record.get('final_relative_residual'), '.3e')}"
        ),
        f"  pole_exact_bz                   : {exact_disp}",
        f"  pole_mean_Bz                    : declared_9x5={bz_disp}, refined_17x9={bz_ref_disp}",
        f"  yoke_mean_Bz                    : {yoke_disp}",
        (
            "  elmer_nodal_force               : "
            f"{_fmt_force_line(record.get('elmer_nodal_force_z'), record.get('elmer_nodal_force_n'))}"
        ),
        (
            f"  maxwell_force                   : z={mw_z_disp}, refined_z={mw_ref_disp}, "
            f"quadrature_rel_delta={_fmt_opt_pct(record.get('maxwell_quadrature_rel_delta'))}"
        ),
        "  maxwell_force_faces             :",
        *face_lines,
        (
            "  Magnetic Field Energy           : "
            f"{_fmt_opt_float(record.get('magnetic_field_energy_j'), '.6E')} J"
        ),
        (
            "  Magnetic Coenergy               : "
            f"{_fmt_opt_float(record.get('magnetic_coenergy_j'), '.6E')} J"
        ),
        (
            "  Electric Field Energy           : "
            f"{_fmt_opt_float(record.get('electric_field_energy_j'), '.6E')} J"
        ),
        f"  moment_method                   : {record.get('moment_method', 'n/a')}",
        f"  exact_method                    : {record.get('exact_method', 'n/a')}",
        f"  energy_method                   : {record.get('energy_method', 'n/a')}",
        f"  nodal_method                    : {record.get('nodal_method', 'n/a')}",
        f"  image_digest                    : {record.get('image_digest', 'n/a')}",
        f"  solver_version                  : {record.get('solver_version', 'n/a')}",
    ]
    return "\n".join(lines)


# ------------------------------------------------ 7. offline analyser


def _ordered_tags(tags: Iterable[str]) -> list[str]:
    known = [tag for tag in (BASELINE_RUNG_TAG, SECOND_RUNG_TAG, *RUNG_TAGS) if tag in tags]
    deduped = list(dict.fromkeys(known))
    extras = sorted(tag for tag in tags if tag not in deduped)
    return [*deduped, *extras]


def analyse(records: Sequence[Mapping[str, Any]]) -> str:
    """Analyse saved round-13 sphere and TEAM 20 open-boundary records without Docker."""
    if isinstance(records, str | bytes) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")

    study_recs = [rec for rec in records if isinstance(rec, Mapping) and rec.get("study") == STUDY]
    sphere_recs = [rec for rec in study_recs if rec.get("kind") == "sphere"]
    team20_recs = [
        rec
        for rec in study_recs
        if rec.get("kind") == "team20"
        or (rec.get("kind") is None and rec.get("tag") in RUNG_SCALES)
    ]

    lines: list[str] = [
        "## TEAM 20 round-13 asymptotic (dipole-matched) outer boundary",
        "",
        "### Stage 1 sphere validation",
    ]

    if not sphere_recs:
        lines.append("sphere validation: not run")
    else:
        lines.extend(
            [
                (
                    "| mode | box | probes | rel_L2 (%) | L2_sq | reduction vs Dirichlet | "
                    f"threshold (success {SPHERE_SUCCESS_REL_L2 * 100.0:.4f}%, "
                    f"strong {SPHERE_STRONG_REL_L2 * 100.0:.4f}%) |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for rec in sphere_recs:
            mode = str(rec.get("mode", "n/a"))
            bm = _finite_number(rec.get("box_mult"))
            box_str = f"{bm:g}R" if bm is not None else "n/a"
            probes_str = _fmt_opt_int(rec.get("probes"))
            rl2 = _finite_number(rec.get("rel_l2"))
            rl2_pct = f"{rl2 * 100.0:.4f}" if rl2 is not None else "n/a"
            l2_sq_str = _fmt_opt_float(rec.get("l2_sq"), ".4e")
            red = _finite_number(rec.get("reduction_vs_dirichlet"))
            red_str = f"{red:.2f}x" if red is not None else "n/a"
            thresh_str = sphere_verdict(rl2)["text"] if rl2 is not None else "n/a"
            lines.append(
                f"| {mode} | {box_str} | {probes_str} | {rl2_pct} | {l2_sq_str} | "
                f"{red_str} | {thresh_str} |"
            )

    lines.extend(["", "### TEAM 20 fixed-point history"])
    grouped = _team20_records_by_tag(team20_recs)
    if not grouped:
        lines.append("TEAM 20 fixed-point history: not run")
    else:
        tags = _ordered_tags(grouped.keys())
        for tag in tags:
            hist = grouped[tag]
            lines.extend(
                [
                    "",
                    f"#### {tag}",
                    (
                        "| iteration | gauge | boundary | m_x | m_y | m_z (A m^2) | "
                        "|delta m|/|m| | Fz (N) | delta Fz (N) | nonlinear iterations | "
                        "final residual | wall (s) | pole_exact_bz (T) | pole 9x5 (T) | "
                        "pole 17x9 (T) | yoke_mean_Bz (T) | nodal Fz (N) | U (J) | W' (J) |"
                    ),
                    (
                        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
                        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
                    ),
                ]
            )
            prev_fz: float | None = None
            for rec in hist:
                m_raw = rec.get("m_computed") if rec.get("m_computed") is not None else rec.get("m")
                if (
                    isinstance(m_raw, Sequence)
                    and not isinstance(m_raw, str | bytes)
                    and len(m_raw) == 3
                ):
                    mx_s = _fmt_opt_float(m_raw[0], "+.4f")
                    my_s = _fmt_opt_float(m_raw[1], "+.4f")
                    mz_s = _fmt_opt_float(m_raw[2], "+.4f")
                else:
                    mx_s = my_s = mz_s = "n/a"

                fz = _finite_number(rec.get("maxwell_force_z"))
                dfz_s = (
                    f"{fz - prev_fz:+.6f}" if (fz is not None and prev_fz is not None) else "n/a"
                )
                prev_fz = fz

                bz_ref_raw = rec.get("pole_mean_bz_refined")
                if bz_ref_raw is None:
                    bz_ref_raw = rec.get("pole_refined_bz")

                lines.append(
                    f"| {_fmt_opt_int(rec.get('outer_iteration'))} | "
                    f"{rec.get('gauge', 'n/a')} | {rec.get('boundary_form', 'n/a')} | "
                    f"{mx_s} | {my_s} | {mz_s} | "
                    f"{_fmt_opt_float(rec.get('m_delta_rel'), '.3e')} | "
                    f"{_fmt_opt_float(fz, '+.6f')} | {dfz_s} | "
                    f"{_fmt_opt_int(rec.get('iterations'))} | "
                    f"{_fmt_opt_float(rec.get('final_relative_residual'), '.3e')} | "
                    f"{_fmt_opt_float(rec.get('wall_time_s'), '.2f')} | "
                    f"{_fmt_opt_float(rec.get('pole_exact_bz'), '+.6f')} | "
                    f"{_fmt_opt_float(rec.get('pole_mean_bz'), '+.6f')} | "
                    f"{_fmt_opt_float(bz_ref_raw, '+.6f')} | "
                    f"{_fmt_opt_float(rec.get('yoke_mean_bz'), '+.6f')} | "
                    f"{_fmt_opt_float(rec.get('elmer_nodal_force_z'), '+.6f')} | "
                    f"{_fmt_opt_float(rec.get('magnetic_field_energy_j'), '.6f')} | "
                    f"{_fmt_opt_float(rec.get('magnetic_coenergy_j'), '.6f')} |"
                )
            last = hist[-1]
            stop_s = last.get("stop_reason")
            stop_disp = str(stop_s) if stop_s is not None else "n/a"
            conv_disp = str(last.get("converged_outer", "n/a"))
            lines.append(f"{tag} stop: converged_outer={conv_disp}, stop_reason={stop_disp}")

        lines.extend(
            [
                "",
                "#### Maxwell pole_force_box per-face contributions (last iteration)",
                "| face | " + " | ".join(tags) + " |",
                "| --- | " + " | ".join("---:" for _ in tags) + " |",
            ]
        )
        for face_name in _FACE_ORDER:
            cells: list[str] = []
            for tag in tags:
                faces_raw = grouped[tag][-1].get("maxwell_force_faces")
                val = faces_raw.get(face_name) if isinstance(faces_raw, Mapping) else None
                cells.append(_fmt_opt_float(val, "+.6f"))
            lines.append(f"| {face_name} | " + " | ".join(cells) + " |")
        total_cells: list[str] = []
        for tag in tags:
            faces_raw = grouped[tag][-1].get("maxwell_force_faces")
            if not isinstance(faces_raw, Mapping):
                total_cells.append("n/a")
                continue
            vals = [_finite_number(faces_raw.get(name)) for name in _FACE_ORDER]
            if all(v is not None for v in vals):
                total_cells.append(f"{sum(float(v) for v in vals if v is not None):+.6f}")
            else:
                total_cells.append("n/a")
        lines.append("| total | " + " | ".join(total_cells) + " |")

    lines.extend(["", "### Box spread arithmetic and decision rule"])
    has_both = BASELINE_RUNG_TAG in grouped and SECOND_RUNG_TAG in grouped
    if not has_both:
        lines.append("box spread: not run")
        return "\n".join(lines)

    # Validates required maxwell_force_z / pole_exact_bz fields on B0 and B2.
    spread = box_spread_arithmetic({tag: hist[-1] for tag, hist in grouped.items()})
    verdict = abc_verdict(team20_recs)
    f_art = spread["force"]
    b_art = spread["field"]
    pair_tags = (BASELINE_RUNG_TAG, SECOND_RUNG_TAG)
    f_vals_str = ", ".join(f"{t}={f_art['values'][t]:+.6f} N" for t in pair_tags)
    b_vals_str = ", ".join(f"{t}={b_art['values'][t]:+.6f} T" for t in pair_tags)

    lines.extend(
        [
            (
                "Pre-declared rule: force spread = (max - min) / |Fz(B0)| over B0 and B2 on the "
                "Maxwell pole_force_box, field spread = same over pole_exact_bz; "
                "<= 2% force AND <= 0.5% field = works; partial if the fixed point converges "
                "but spread exceeds either; not established if the fixed point did not converge "
                "or the image cannot impose inhomogeneous AV."
            ),
            (
                f"Force ({f_vals_str}): max={f_art['max']:+.6f} N, min={f_art['min']:+.6f} N, "
                f"spread={f_art['spread_n']:.6f} N, denom |Fz(B0)|={f_art['denom_n']:.6f} N, "
                f"spread={f_art['spread_frac'] * 100.0:.4f}%"
            ),
            (
                f"Field ({b_vals_str}): max={b_art['max']:+.6f} T, min={b_art['min']:+.6f} T, "
                f"spread={b_art['spread_t']:.6f} T, denom |pole_exact_bz(B0)|={b_art['denom_t']:.6f} T, "
                f"spread={b_art['spread_frac'] * 100.0:.4f}%"
            ),
            (
                "Round-12 Dirichlet reference spread: "
                f"force={ROUND12_DIRICHLET_FORCE_SPREAD_FRAC * 100.0:.4f}%, "
                f"field={ROUND12_DIRICHLET_FIELD_SPREAD_FRAC * 100.0:.4f}%"
            ),
            "",
            "| tag | |Fz| (N) | error vs 54.4 N (%) | within 5% gate [51.68, 57.12] |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for tag in pair_tags:
        gate = gate_arithmetic(abs(f_art["values"][tag]))
        err_pct = gate["signed_error_n"] / gate["reference_n"] * 100.0
        lines.append(f"| {tag} | {gate['fz_mag']:.6f} | {err_pct:+.2f}% | {gate['within_gate']} |")
    lines.append(f"verdict: {verdict['text']}")
    return "\n".join(lines)


# ------------------------------------------------ 8. CLI


def run_build(*, tag: str, out_path: Path | None) -> int:
    """Build and write a rung case JSON file via round 12."""
    try:
        info = build_case(tag, out_path)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cont = info["containment"]
    mi = info["mesh_identity"]
    print(f"Wrote rung {info['tag']} case: {info['path']}")
    print(
        f"  arm / s / h             : {info['arm']} / {info['scale']:g} / "
        f"{info['half_extent_m']:.4g} m"
    )
    print(f"  outer_box               : {info['outer_box']}")
    print(f"  diff_paths              : {info['diff_paths']}")
    print(f"  containment_margin_min  : {cont['margin_min_m']:.6g} m (ok={cont['ok']})")
    print(
        f"  mesh_identity           : near_window_identical={mi['near_window_identical']}, "
        f"hexes={mi['elements']}, nodes={mi['nodes']}, "
        f"pole_axial_cells={mi['pole_axial_cells']}, "
        f"mesh_unchanged_from_shipped={mi['mesh_unchanged_from_shipped']}"
    )
    return 0


def run_analyse(*, records_path: Path) -> int:
    """Load saved JSON records and print the round-13 open-boundary analysis."""
    try:
        records = _load_records(records_path)
        matches = [rec for rec in records if isinstance(rec, Mapping) and rec.get("study") == STUDY]
        if not matches:
            raise ValueError(f"no {STUDY!r} records found in {records_path}")
        print(analyse(matches))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-13 TEAM 20 open-boundary studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build",
        help="write a TEAM 20 rung case JSON outside examples/",
    )
    p_build.add_argument("--tag", required=True, choices=RUNG_TAGS)
    p_build.add_argument("--out", type=Path, default=None)

    p_run = subparsers.add_parser(
        "run",
        help="run one env-gated TEAM 20 outer-boundary iteration",
    )
    p_run.add_argument("--tag", required=True, choices=RUNG_TAGS)
    p_run.add_argument("--case", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=DEFAULT_RECORD_PATH)
    p_run.add_argument("--iteration", type=int, default=0)
    p_run.add_argument(
        "--m", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("MX", "MY", "MZ")
    )
    p_run.add_argument("--gauge", choices=list(_VALID_GAUGES), default=None)
    p_run.add_argument("--max-iterations", type=int, default=40, metavar="INT")
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--allow-pull", action="store_true")

    p_iter = subparsers.add_parser(
        "iterate",
        help="run the env-gated TEAM 20 dipole-matched fixed-point loop",
    )
    p_iter.add_argument("--tag", required=True, choices=RUNG_TAGS)
    p_iter.add_argument("--case", type=Path, default=None)
    p_iter.add_argument("--out", type=Path, default=DEFAULT_RECORD_PATH)
    p_iter.add_argument("--max-outer", type=int, default=6)
    p_iter.add_argument("--rel-tol", type=float, default=1e-3)
    p_iter.add_argument("--force-tol", type=float, default=0.01)
    p_iter.add_argument("--max-iterations", type=int, default=40, metavar="INT")
    p_iter.add_argument("--image", default=DEFAULT_IMAGE)
    p_iter.add_argument("--allow-pull", action="store_true")

    p_sphere = subparsers.add_parser(
        "sphere",
        help="run env-gated Stage 1 sphere validation (Dirichlet vs dipole ABC)",
    )
    p_sphere.add_argument("--out", type=Path, default=DEFAULT_RECORD_PATH)
    p_sphere.add_argument("--box-mult", type=float, default=SPHERE_BOX_MULT)
    p_sphere.add_argument("--image", default=DEFAULT_IMAGE)
    p_sphere.add_argument("--allow-pull", action="store_true")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved open-boundary records without Docker",
    )
    p_analyse.add_argument("--records", required=True, type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-13 TEAM 20 open-boundary study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        return run_build(tag=args.tag, out_path=args.out)
    if args.command == "run":
        case_path = args.case if args.case is not None else default_case_path(args.tag)
        return run_iteration(
            tag=args.tag,
            case_path=case_path,
            out_path=args.out,
            iteration=args.iteration,
            m_used=args.m,
            gauge=args.gauge,
            image=args.image,
            allow_pull=args.allow_pull,
            max_iterations=args.max_iterations,
        )
    if args.command == "iterate":
        case_path = args.case if args.case is not None else default_case_path(args.tag)
        return iterate(
            tag=args.tag,
            case_path=case_path,
            out_path=args.out,
            max_outer=args.max_outer,
            rel_tol=args.rel_tol,
            force_tol=args.force_tol,
            max_iterations=args.max_iterations,
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "sphere":
        return run_sphere_validation(
            out_path=args.out,
            box_mult=args.box_mult,
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "analyse":
        return run_analyse(records_path=args.records)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
