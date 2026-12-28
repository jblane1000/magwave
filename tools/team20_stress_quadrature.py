#!/usr/bin/env python3
"""M7 Phase B3b round-17 TEAM 20 stress-surface quadrature convergence study.

Re-solves the round-16 Lagrange-gauge, divergence-free-current clearance ladder
rungs ``r0``, ``r1``, and ``r2`` (unchanged meshes, ``Use Lagrange Gauge = Logical True``,
``Use Piola Transform = Logical False``, round-14 merged closed coil ``CoilSolver`` at
3000 A, shipped 0.5 m Dirichlet outer wall, nonlinear tolerance 1e-5, cap 40), saves
each converged VTU once, and post-processes the Maxwell ``pole_force_box`` integral
across the full quadrature list up to ``(257, 129)`` in both uniform and per-face
commensurate sampling modes without re-solving per setting.

Subcommands:

1. ``build``: writes a variant case JSON outside ``examples/`` and validates diffs,
   containment, mesh identity, the Lagrange-gauge SIF transform, and the commensurate
   sampling map against the shipped ``pole_force_box``.
2. ``run``: validates the rung, case, iteration cap, wall-time cap, and quadrature list
   before the ``MAGWAVE_TEAM20_SOLVE=1`` env gate and Docker, then runs one nonlinear
   3000 AT Elmer solve (recording a ceiling record on wall-cap timeout, linear solver
   failure, nonlinear non-convergence abort, or zero-field solution), copies the VTU,
   evaluates all 9x2 quadrature entries from that single nodal field, and appends one
   record to the JSON list.
3. ``analyse``: reads saved JSON record lists without running Docker and prints the
   round-16 reproducibility pin check, uniform and commensurate per-face quadrature
   tables, convergence arithmetic, nodal-force comparison, ``Fc`` vs 54.4 N and
   rung-to-rung spread, field gate reading, and the pre-declared decision-rule verdicts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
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

import team20_coil_current as cc  # noqa: E402
import team20_current_ladder as cl  # noqa: E402
import team20_force_round3 as round3  # noqa: E402
import team20_force_round4 as round4  # noqa: E402
import team20_force_round5 as round5  # noqa: E402
import team20_gauge_ladder as gl  # noqa: E402
import team20_open_boundary as round13  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.elmer.engine import ElmerEngine  # noqa: E402
from magwave.engines.elmer.engine import _trilinear_sample as _trilinear_sample  # noqa: E402
from magwave.engines.elmer.force import (  # noqa: E402
    BoxBounds,
    _extract_axes,
    _validate_box,
    _validate_positive_float,
    _validate_samples,
    maxwell_traction,
    pole_force_box,
    steel_mu_lookup,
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

STUDY: str = "stressquad"
RUNG_ORDER: tuple[str, ...] = ("r0", "r1", "r2")
GAUGE: str = "lagrange"
PIOLA: bool = False
DEFAULT_WALL_CAP_S: float = 5400.0

DEFAULT_OUT_DIR: Path = ROOT / "build" / "team20-round17"
DEFAULT_RECORD_PATH: Path = DEFAULT_OUT_DIR / "records.json"
TEAM20_CASE_PATH: Path = round3.TEAM20_CASE_PATH

QUADRATURE_LIST: tuple[tuple[int, int], ...] = (
    (9, 5),
    (13, 7),
    (17, 9),
    (21, 11),
    (25, 13),
    (33, 17),
    (65, 33),
    (129, 65),
    (257, 129),
)
FACE_ORDER: tuple[str, ...] = ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max")

CONVERGE_TOL: float = 0.01
AGREE_TOL: float = 0.01
MEASURED_FZ_MAG: float = 54.4
FORCE_GATE_TOL: float = 0.05
FORCE_BAND_N: tuple[float, float] = (51.68, 57.12)
MEASURED_POLE_BZ: float = -1.75
FIELD_GATE_TOL: float = 0.045
FIELD_BAND_T: tuple[float, float] = (-1.82875, -1.67125)
LOOP_CURRENT_TOL_A: float = 1e-3
LOOP_CURRENT_BAND_A: tuple[float, float] = (2999.999, 3000.001)

BASE_EXCITATION_AT: float = cl.BASE_EXCITATION_AT
SHIPPED_COIL_VOLUME_M3: float = cc.SHIPPED_COIL_VOLUME_M3
COST_NOTE: str = (
    "one solve per rung; all 9x2 settings re-sampled from the saved VTU nodal field, "
    "no re-solve per setting"
)

MESH_PINS: dict[str, tuple[int, int]] = {
    "r0": (68850, 74060),
    "r1": (99640, 106272),
    "r2": (147392, 156000),
}

ROUND16_LAGRANGE_REF: dict[str, dict[str, float]] = {
    "r0": {
        "maxwell_force_z": -82.41777916693293,
        "pole_exact_bz": -1.768113336133054,
        "elmer_nodal_force_z": -97.0865,
        "magnetic_field_energy_j": 0.4752628,
        "magnetic_coenergy_j": 1.147218,
        "m_x": 2.1714878159495576e-13,
        "symmetry_mean_abs_bx_plus_mirror_t": 1.2749028437724169e-14,
    },
    "r1": {
        "maxwell_force_z": -69.6996524940518,
        "pole_exact_bz": -1.8364628751411953,
        "elmer_nodal_force_z": -96.85811,
        "magnetic_field_energy_j": 0.4738086,
        "magnetic_coenergy_j": 1.151828,
        "m_x": 3.168159365494333e-12,
        "symmetry_mean_abs_bx_plus_mirror_t": 1.1143149103681705e-08,
    },
    "r2": {
        "maxwell_force_z": -84.47624513013582,
        "pole_exact_bz": -1.8757091020984236,
        "elmer_nodal_force_z": -96.84726,
        "magnetic_field_energy_j": 0.4730304,
        "magnetic_coenergy_j": 1.153057,
        "m_x": -2.9965151182847344e-12,
        "symmetry_mean_abs_bx_plus_mirror_t": 6.0433196112317215e-09,
    },
}

PIN_TOLS: dict[str, float] = {
    "maxwell_force_z": 1e-3,
    "pole_exact_bz": 1e-5,
    "magnetic_field_energy_j": 1e-5,
    "magnetic_coenergy_j": 1e-5,
    "m_x": 1e-9,
    "symmetry_mean_abs_bx_plus_mirror_t": 1e-9,
}

_PIN_SPEC: tuple[tuple[str, str, str, str], ...] = (
    ("maxwell_force_z", "pin_fz_delta_n", "N", "+.6f"),
    ("pole_exact_bz", "pin_pole_exact_bz_delta_t", "T", "+.6f"),
    ("magnetic_field_energy_j", "pin_u_delta_j", "J", ".6f"),
    ("magnetic_coenergy_j", "pin_wp_delta_j", "J", ".6f"),
    ("m_x", "pin_mx_delta_a_m2", "A m^2", "+.6e"),
    ("symmetry_mean_abs_bx_plus_mirror_t", "pin_sym_mean_delta_t", "T", ".6e"),
)

_RUNG_PIN_KEYS: dict[str, tuple[str, ...]] = {
    "r0": tuple(item[0] for item in _PIN_SPEC),
    "r1": ("maxwell_force_z", "pole_exact_bz"),
    "r2": ("maxwell_force_z", "pole_exact_bz"),
}

_GAP_FACES: tuple[str, ...] = ("z_min", "z_max")
_SIDE_FACES: tuple[str, ...] = ("x_min", "x_max", "y_min", "y_max")

GEOMETRY_DESC: str = (
    "TEAM 20 round-17 stress-surface quadrature study: round-16 Lagrange-gauge rungs r0..r2 "
    "(one merged closed coil body 'coil', CoilSolver 3000 A, Use Lagrange Gauge = Logical True, "
    "Use Piola Transform = Logical False, Dirichlet AV = 0 outer wall on the shipped 0.5 m box) "
    "post-processed on the fixed pole_force_box across uniform and commensurate per-face grids "
    "up to (257, 129)."
)
CLEARANCE_POLICY_DESC: str = (
    "Round-2 clearance ladder r0..r2 in the Lagrange gauge (Piola = False): r0 shipped (1 layer, "
    "no override); r1/r2 pole x/y 1.75 / 1.1667 mm with z clearance [0.025, 0.0266] overridden "
    "to 3 / 5 layers. r3 is out of scope (round-16 MUMPS ceiling)."
)

PREDECLARED_RULE_TEXT: str = (
    "Surface integral converged if the successive relative change between the two finest settings "
    "(and between the finest commensurate setting and its next-finer pair) is <= 1 % and the "
    "sequence is monotone; report the converged value Fc in N. Estimators agree if "
    "|Fc - F_nodal| / |F_nodal| <= 1 %. If they do not, record the gap and which faces carry it "
    "(gap face vs sides). Report Fc against 54.4 N at each rung and the rung-to-rung spread of Fc; "
    "the 5 % force gate [51.68, 57.12] N and the strict xfail on test_team20_force_gate_at_3000at "
    "stay unchanged whatever the numbers read (a pass inside the band is recorded, not applied); "
    "the field gate (-1.75 T, 4.5 %) is unchanged. If the sweep shows the per-face sampling "
    "cannot converge within the list, say so and record the ceiling - do not tune toward 54.4 N "
    "and do not narrow the box."
)


# ------------------------------------------------ 1. quadrature & per-face integrator


def _require_rung(rung: str) -> dict[str, Any]:
    if not isinstance(rung, str) or rung not in RUNG_ORDER:
        raise ValueError(f"unknown rung {rung!r}; expected one of {RUNG_ORDER}")
    return cl.LADDER_RUNGS[rung]


def _box_extents(box: BoxBounds) -> tuple[float, float, float]:
    if isinstance(box, str | bytes) or not isinstance(box, Sequence) or len(box) != 3:
        raise ValueError(f"box must be ((x0, x1), (y0, y1), (z0, z1)), got {box!r}")
    extents: list[float] = []
    for axis_name, pair in zip(("x", "y", "z"), box, strict=True):
        if isinstance(pair, str | bytes) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f"box[{axis_name}] must be a (lo, hi) pair, got {pair!r}")
        lo_raw, hi_raw = pair
        if (
            isinstance(lo_raw, bool)
            or isinstance(hi_raw, bool)
            or not isinstance(lo_raw, int | float | np.floating | np.integer)
            or not isinstance(hi_raw, int | float | np.floating | np.integer)
        ):
            raise ValueError(f"box[{axis_name}] bounds must be numbers, got {pair!r}")
        lo = float(lo_raw)
        hi = float(hi_raw)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"box[{axis_name}] bounds must be finite, got {pair!r}")
        if hi <= lo:
            raise ValueError(
                f"degenerate box on {axis_name}: upper bound {hi:g} must be > lower bound {lo:g}"
            )
        extents.append(hi - lo)
    return (extents[0], extents[1], extents[2])


def _validate_box_size(box_size: Sequence[float]) -> tuple[float, float, float]:
    if (
        isinstance(box_size, str | bytes)
        or not isinstance(box_size, Sequence)
        or len(box_size) != 3
    ):
        raise ValueError(f"box_size must be a 3-sequence (Lx, Ly, Lz), got {box_size!r}")
    return (
        _validate_positive_float(box_size[0], "box_size[0]"),
        _validate_positive_float(box_size[1], "box_size[1]"),
        _validate_positive_float(box_size[2], "box_size[2]"),
    )


def validate_quadrature_list(
    pairs: Sequence[Sequence[int]] = QUADRATURE_LIST,
) -> tuple[tuple[int, int], ...]:
    """Validate a strictly increasing, duplicate-free sequence of ``(n0, n1)`` pairs >= 3."""
    if isinstance(pairs, str | bytes) or not isinstance(pairs, Sequence) or len(pairs) == 0:
        raise ValueError(f"quadrature list must be a non-empty sequence of pairs, got {pairs!r}")
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    prev_key: tuple[int, int, int] | None = None
    for idx, raw in enumerate(pairs):
        try:
            pair = _validate_samples(raw)
        except ValueError as exc:
            raise ValueError(f"quadrature_list[{idx}]: {exc}") from exc
        if pair in seen:
            raise ValueError(f"duplicate quadrature setting {pair!r} at index {idx}")
        seen.add(pair)
        key = (pair[0] * pair[1], pair[0], pair[1])
        if prev_key is not None and key <= prev_key:
            raise ValueError(
                f"quadrature list must be strictly increasing in (n0*n1, n0, n1) order; "
                f"got {pair!r} after {out[-1]!r}"
            )
        prev_key = key
        out.append(pair)
    return tuple(out)


def commensurate_face_samples(
    gap_samples: Sequence[int],
    box: BoxBounds,
) -> dict[str, tuple[int, int]]:
    """Return per-face sample counts matching the gap-face spacing along the tall side faces."""
    nx, ny = _validate_samples(gap_samples)
    lx, ly, lz = _box_extents(box)
    nz_x = math.ceil(lz * ny / ly)
    nz_y = math.ceil(lz * nx / lx)
    if nz_x < 3 or nz_y < 3:
        raise ValueError(
            f"commensurate side-face z counts must be >= 3, got nz_x={nz_x}, nz_y={nz_y} "
            f"for gap_samples=({nx}, {ny}) and box extents=({lx:g}, {ly:g}, {lz:g})"
        )
    return {
        "z_min": (nx, ny),
        "z_max": (nx, ny),
        "x_min": (ny, nz_x),
        "x_max": (ny, nz_x),
        "y_min": (nx, nz_y),
        "y_max": (nx, nz_y),
    }


def uniform_face_samples(gap_samples: Sequence[int]) -> dict[str, tuple[int, int]]:
    """Return uniform per-face sample counts ``(nx, ny)`` for all six faces."""
    nx, ny = _validate_samples(gap_samples)
    return {name: (nx, ny) for name in FACE_ORDER}


def _bracket_axis(coords: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(coords, vals, side="right") - 1
    idx = np.clip(idx, 0, coords.size - 2)
    spans = coords[idx + 1] - coords[idx]
    frac = np.where(spans > 0.0, (vals - coords[idx]) / spans, 0.0)
    return idx, np.clip(frac, 0.0, 1.0)


def _sample_face_trilinear(
    field: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    fixed_idx: int,
    fixed_val: float,
    u_idx: int,
    u_vals: np.ndarray,
    v_idx: int,
    v_vals: np.ndarray,
) -> np.ndarray:
    """Vectorized trilinear sampling on a box face matching ``_trilinear_sample``."""
    axes = (gx, gy, gz)
    ix, tx = _bracket_axis(axes[fixed_idx], np.asarray([fixed_val], dtype=np.float64))
    iu, tu = _bracket_axis(axes[u_idx], u_vals)
    iv, tv = _bracket_axis(axes[v_idx], v_vals)

    if fixed_idx == 0:
        # fixed=x, u=y, v=z
        i0 = int(ix[0])
        fx = float(tx[0])
        i1, t1 = iu, tu
        i2, t2 = iv, tv
        c000 = field[i0, i1[:, None], i2[None, :]]
        c100 = field[i0 + 1, i1[:, None], i2[None, :]]
        c010 = field[i0, i1[:, None] + 1, i2[None, :]]
        c110 = field[i0 + 1, i1[:, None] + 1, i2[None, :]]
        c001 = field[i0, i1[:, None], i2[None, :] + 1]
        c101 = field[i0 + 1, i1[:, None], i2[None, :] + 1]
        c011 = field[i0, i1[:, None] + 1, i2[None, :] + 1]
        c111 = field[i0 + 1, i1[:, None] + 1, i2[None, :] + 1]
        w_x = fx
        w_y = t1[:, None, None]
        w_z = t2[None, :, None]
    elif fixed_idx == 1:
        # fixed=y, u=x, v=z
        j0 = int(ix[0])
        fy = float(tx[0])
        c000 = field[iu[:, None], j0, iv[None, :]]
        c100 = field[iu[:, None] + 1, j0, iv[None, :]]
        c010 = field[iu[:, None], j0 + 1, iv[None, :]]
        c110 = field[iu[:, None] + 1, j0 + 1, iv[None, :]]
        c001 = field[iu[:, None], j0, iv[None, :] + 1]
        c101 = field[iu[:, None] + 1, j0, iv[None, :] + 1]
        c011 = field[iu[:, None], j0 + 1, iv[None, :] + 1]
        c111 = field[iu[:, None] + 1, j0 + 1, iv[None, :] + 1]
        w_x = tu[:, None, None]
        w_y = fy
        w_z = tv[None, :, None]
    else:
        # fixed=z, u=x, v=y
        k0 = int(ix[0])
        fz = float(tx[0])
        c000 = field[iu[:, None], iv[None, :], k0]
        c100 = field[iu[:, None] + 1, iv[None, :], k0]
        c010 = field[iu[:, None], iv[None, :] + 1, k0]
        c110 = field[iu[:, None] + 1, iv[None, :] + 1, k0]
        c001 = field[iu[:, None], iv[None, :], k0 + 1]
        c101 = field[iu[:, None] + 1, iv[None, :], k0 + 1]
        c011 = field[iu[:, None], iv[None, :] + 1, k0 + 1]
        c111 = field[iu[:, None] + 1, iv[None, :] + 1, k0 + 1]
        w_x = tu[:, None, None]
        w_y = tv[None, :, None]
        w_z = fz

    c00 = c000 * (1.0 - w_x) + c100 * w_x
    c10 = c010 * (1.0 - w_x) + c110 * w_x
    c01 = c001 * (1.0 - w_x) + c101 * w_x
    c11 = c011 * (1.0 - w_x) + c111 * w_x

    c0 = c00 * (1.0 - w_y) + c10 * w_y
    c1 = c01 * (1.0 - w_y) + c11 * w_y
    return np.asarray(c0 * (1.0 - w_z) + c1 * w_z, dtype=np.float64).reshape((-1, 3))


def integrate_box_faces_per_face(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray,
    box: BoxBounds,
    face_samples: Mapping[str, Sequence[int]],
    mu_at: Callable[[tuple[float, float, float], float], float] | None = None,
) -> dict[str, Any]:
    """Integrate the closed-surface Maxwell stress with per-face ``(n0, n1)`` counts."""
    gx, gy, gz = _extract_axes(axis_lines)
    n_expected = gx.size * gy.size * gz.size
    b_arr = np.asarray(b_nodal, dtype=np.float64)
    if b_arr.shape not in ((n_expected, 3), (gx.size, gy.size, gz.size, 3)):
        raise ValueError(
            f"b_nodal shape {b_arr.shape} does not match axis_lines grid "
            f"({gx.size}, {gy.size}, {gz.size}, 3)"
        )
    if not np.all(np.isfinite(b_arr)):
        raise ValueError("b_nodal contains non-finite values")

    validated_box = _validate_box(box, gx, gy, gz)
    if not isinstance(face_samples, Mapping):
        raise ValueError(f"face_samples must be a mapping, got {type(face_samples).__name__}")
    missing_faces = [name for name in FACE_ORDER if name not in face_samples]
    extra_faces = [name for name in face_samples if name not in FACE_ORDER]
    if missing_faces or extra_faces:
        raise ValueError(
            f"face_samples keys must match {FACE_ORDER}; "
            f"missing={missing_faces}, extra={extra_faces}"
        )
    validated_counts: dict[str, tuple[int, int]] = {}
    for name in FACE_ORDER:
        try:
            validated_counts[name] = _validate_samples(face_samples[name])
        except ValueError as exc:
            raise ValueError(f"face_samples[{name!r}]: {exc}") from exc

    field = b_arr.reshape((gx.size, gy.size, gz.size, 3))
    (x0, x1), (y0, y1), (z0, z1) = validated_box

    face_specs: tuple[
        tuple[
            str,
            int,
            float,
            tuple[float, float, float],
            int,
            tuple[float, float],
            int,
            tuple[float, float],
        ],
        ...,
    ] = (
        ("x_min", 0, x0, (-1.0, 0.0, 0.0), 1, (y0, y1), 2, (z0, z1)),
        ("x_max", 0, x1, (1.0, 0.0, 0.0), 1, (y0, y1), 2, (z0, z1)),
        ("y_min", 1, y0, (0.0, -1.0, 0.0), 0, (x0, x1), 2, (z0, z1)),
        ("y_max", 1, y1, (0.0, 1.0, 0.0), 0, (x0, x1), 2, (z0, z1)),
        ("z_min", 2, z0, (0.0, 0.0, -1.0), 0, (x0, x1), 1, (y0, y1)),
        ("z_max", 2, z1, (0.0, 0.0, 1.0), 0, (x0, x1), 1, (y0, y1)),
    )

    is_in_steel_fn = getattr(mu_at, "is_in_steel", None)
    faces_out: dict[str, dict[str, Any]] = {}
    force_faces: dict[str, float] = {}
    face_force_n: dict[str, list[float]] = {}
    force_face_in_steel: dict[str, bool] = {}
    total_fx = 0.0
    total_fy = 0.0
    total_fz = 0.0

    for name, fixed_idx, fixed_val, normal, u_idx, (u0, u1), v_idx, (v0, v1) in face_specs:
        n0, n1 = validated_counts[name]
        area = (u1 - u0) * (v1 - v0)
        du = (u1 - u0) / n0
        dv = (v1 - v0) / n1
        weight = area / (n0 * n1)

        u_vals = u0 + (np.arange(n0, dtype=np.float64) + 0.5) * du
        v_vals = v0 + (np.arange(n1, dtype=np.float64) + 0.5) * dv
        b_samples = _sample_face_trilinear(
            field, gx, gy, gz, fixed_idx, fixed_val, u_idx, u_vals, v_idx, v_vals
        )

        in_steel = False
        if mu_at is None:
            mu_samples = np.full(n0 * n1, MU0, dtype=np.float64)
        else:
            b_mags = np.linalg.norm(b_samples, axis=1).tolist()
            mu_list: list[float] = []
            u_list = u_vals.tolist()
            v_list = v_vals.tolist()
            idx = 0
            for u_val in u_list:
                for v_val in v_list:
                    coords = [0.0, 0.0, 0.0]
                    coords[fixed_idx] = fixed_val
                    coords[u_idx] = u_val
                    coords[v_idx] = v_val
                    pt = (coords[0], coords[1], coords[2])
                    mu_val = _validate_positive_float(mu_at(pt, b_mags[idx]), "mu_at(point, |B|)")
                    if callable(is_in_steel_fn):
                        if is_in_steel_fn(pt):
                            in_steel = True
                    elif abs(mu_val - MU0) > 1e-12 * MU0:
                        in_steel = True
                    mu_list.append(mu_val)
                    idx += 1
            mu_samples = np.asarray(mu_list, dtype=np.float64)

        normals_arr = np.broadcast_to(np.asarray(normal, dtype=np.float64), b_samples.shape)
        traction = maxwell_traction(b_samples, normals_arr, mu=mu_samples)
        f_face = np.sum(traction, axis=0) * weight
        fx, fy, fz = float(f_face[0]), float(f_face[1]), float(f_face[2])
        total_fx += fx
        total_fy += fy
        total_fz += fz

        faces_out[name] = {
            "force_n": [fx, fy, fz],
            "force_z": fz,
            "samples": [n0, n1],
            "in_steel": in_steel,
            "area": float(area),
        }
        force_faces[name] = fz
        face_force_n[name] = [fx, fy, fz]
        force_face_in_steel[name] = in_steel

    ordered_faces = {name: faces_out[name] for name in FACE_ORDER}
    ordered_force_faces = {name: force_faces[name] for name in FACE_ORDER}
    ordered_face_force_n = {name: face_force_n[name] for name in FACE_ORDER}
    ordered_in_steel = {name: force_face_in_steel[name] for name in FACE_ORDER}
    gap_faces_total = float(sum(ordered_force_faces[name] for name in _GAP_FACES))
    sides_total = float(sum(ordered_force_faces[name] for name in _SIDE_FACES))

    return {
        "faces": ordered_faces,
        "force_n": [total_fx, total_fy, total_fz],
        "force_z": float(total_fz),
        "force_faces": ordered_force_faces,
        "face_force_n": ordered_face_force_n,
        "force_face_in_steel": ordered_in_steel,
        "gap_faces_total": gap_faces_total,
        "sides_total": sides_total,
    }


def make_sweep_entry(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray,
    box: BoxBounds,
    mu_at: Callable[[tuple[float, float, float], float], float] | None,
    gap_samples: Sequence[int],
    sampling: str,
    box_size: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build one uniform or commensurate sweep entry over ``box``."""
    if sampling not in ("uniform", "commensurate"):
        raise ValueError(f"sampling must be 'uniform' or 'commensurate', got {sampling!r}")
    nx, ny = _validate_samples(gap_samples)
    lx, ly, lz = _validate_box_size(box_size) if box_size is not None else _box_extents(box)
    if sampling == "uniform":
        face_samples = uniform_face_samples((nx, ny))
    else:
        face_samples = commensurate_face_samples((nx, ny), box)

    res = integrate_box_faces_per_face(axis_lines, b_nodal, box, face_samples, mu_at=mu_at)
    face_extents: dict[str, tuple[float, float]] = {
        "z_min": (lx, ly),
        "z_max": (lx, ly),
        "x_min": (ly, lz),
        "x_max": (ly, lz),
        "y_min": (lx, lz),
        "y_max": (lx, lz),
    }
    max_spacing = max(
        max(
            face_extents[name][0] / face_samples[name][0],
            face_extents[name][1] / face_samples[name][1],
        )
        for name in FACE_ORDER
    )
    total_samples = sum(face_samples[name][0] * face_samples[name][1] for name in FACE_ORDER)
    max_face_abs_fz = max(abs(res["force_faces"][name]) for name in FACE_ORDER)

    return {
        "sampling": sampling,
        "samples": [nx, ny],
        "face_samples": {
            name: [face_samples[name][0], face_samples[name][1]] for name in FACE_ORDER
        },
        "samples_per_face_total": int(total_samples),
        "force_z": float(res["force_z"]),
        "force_n": list(res["force_n"]),
        "force_faces": dict(res["force_faces"]),
        "face_force_n": {name: list(res["face_force_n"][name]) for name in FACE_ORDER},
        "force_face_in_steel": dict(res["force_face_in_steel"]),
        "gap_faces_total": float(res["gap_faces_total"]),
        "sides_total": float(res["sides_total"]),
        "max_face_abs_force_z": float(max_face_abs_fz),
        "max_face_sample_spacing_m": float(max_spacing),
        "box": [list(b) for b in box],
    }


def evaluate_stress_sweep(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]],
    b_nodal: np.ndarray,
    rung: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all ``QUADRATURE_LIST`` settings in both uniform and commensurate modes."""
    _require_rung(rung)
    pairs = validate_quadrature_list()
    assert case.assembly is not None
    mw_box: BoxBounds = pole_force_box(case.assembly)
    box_size = _box_extents(mw_box)
    mu_at = steel_mu_lookup(case.assembly)

    uniform_entries: list[dict[str, Any]] = []
    commensurate_entries: list[dict[str, Any]] = []
    for pair in pairs:
        uniform_entries.append(
            make_sweep_entry(
                axis_lines,
                b_nodal,
                mw_box,
                mu_at,
                pair,
                "uniform",
                box_size=box_size,
            )
        )
        commensurate_entries.append(
            make_sweep_entry(
                axis_lines,
                b_nodal,
                mw_box,
                mu_at,
                pair,
                "commensurate",
                box_size=box_size,
            )
        )

    def _sort_key(item: Mapping[str, Any]) -> tuple[int, int, int]:
        s = item["samples"]
        return (int(s[0]) * int(s[1]), int(s[0]), int(s[1]))

    uniform_entries.sort(key=_sort_key)
    commensurate_entries.sort(key=_sort_key)
    return uniform_entries, commensurate_entries


# ------------------------------------------------ 2. variant guards & solve


def default_case_path(rung: str) -> Path:
    """Return the default variant case JSON path for ``rung``."""
    _require_rung(rung)
    return DEFAULT_OUT_DIR / f"{rung}-case.json"


def layer_overrides_for_rung(rung: str) -> tuple[tuple[int, float, float, int], ...]:
    """Return the ``assembly_layer_overrides`` tuple for ``rung``."""
    _require_rung(rung)
    return gl.layer_overrides_for_rung(rung)


def build_stress_variant_dict(
    rung: str,
    shipped_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the merged-coil round-17 variant case dict for ``rung`` without mutating inputs."""
    _require_rung(rung)
    return gl.build_gauge_variant_dict(rung, shipped_dict)


def validate_stress_case(
    rung: str,
    case_dict_or_text: Path | str | Mapping[str, Any],
    *,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> dict[str, Any]:
    """Validate a round-17 stress-quadrature case and pin its mesh identity without Docker."""
    _require_rung(rung)
    validate_quadrature_list()
    info = gl.validate_gauge_case(
        rung,
        case_dict_or_text,
        image=image,
        allow_pull=allow_pull,
        max_iterations=max_iterations,
    )
    mi = info["mesh_identity"]
    pinned_hexes, pinned_nodes = MESH_PINS[rung]
    if int(mi["elements"]) != pinned_hexes or int(mi["nodes"]) != pinned_nodes:
        raise ValueError(
            f"rung {rung!r} mesh pin mismatch: got ({mi['elements']}, {mi['nodes']}), "
            f"expected ({pinned_hexes}, {pinned_nodes})"
        )
    return {**info, "gauge": GAUGE}


def write_stress_case(
    *,
    rung: str,
    out_path: Path,
    shipped_path: Path = TEAM20_CASE_PATH,
) -> dict[str, Any]:
    """Write a validated round-17 variant case JSON outside ``examples/``."""
    _require_rung(rung)
    pairs = validate_quadrature_list()
    info = gl.write_gauge_case(rung=rung, out_path=out_path, shipped_path=shipped_path)
    variant_case: Case = info["case"]
    assert variant_case.assembly is not None
    mw_box = pole_force_box(variant_case.assembly)
    commensurate_map: dict[str, dict[str, Any]] = {}
    for pair in pairs:
        fmap = commensurate_face_samples(pair, mw_box)
        commensurate_map[f"({pair[0]},{pair[1]})"] = {
            "face_samples": {name: [fmap[name][0], fmap[name][1]] for name in FACE_ORDER},
            "total_samples": sum(fmap[name][0] * fmap[name][1] for name in FACE_ORDER),
        }
    return {
        **info,
        "gauge": GAUGE,
        "quadrature_list": [list(p) for p in pairs],
        "commensurate_map": commensurate_map,
        "box": [list(b) for b in mw_box],
    }


def _repo_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _force_remove_container(container_name: str) -> None:
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception:
        return


def _base_record(
    *,
    validated: Mapping[str, Any],
    max_iterations: int,
    wall_cap_s: float,
    ceiling_reason: str | None,
    digest: str,
    solver_version: str,
    wall_time_s: float,
    returncode: int | None,
    nl_converged: bool,
    nl_iters: int | None,
    nl_final_res: float | None,
    relc_history: list[float],
) -> dict[str, Any]:
    rung = str(validated["rung"])
    spec = validated["spec"]
    mi = validated["mesh_identity"]
    final_res_val = (
        float(nl_final_res)
        if (nl_final_res is not None and math.isfinite(float(nl_final_res)))
        else None
    )
    return {
        "study": STUDY,
        "kind": "team20",
        "tag": rung,
        "rung": rung,
        "side_cell_mm": spec["side_cell_mm"],
        "gap_layers": int(spec["gap_layers"]),
        "clearance_layers": int(mi["clearance_layers"]),
        "layer_overrides": [list(item) for item in validated["layer_overrides"]],
        "elements": int(mi["elements"]),
        "nodes": int(mi["nodes"]),
        "axis_line_counts": dict(mi["axis_line_counts"]),
        "coil_cells": int(mi["coil_cells"]),
        "coil_volume_m3": float(mi["coil_volume_m3"]),
        "cell_size_min": float(mi["cell_size_min"]),
        "cell_size_max": float(mi["cell_size_max"]),
        "pole_axial_cells": int(mi["pole_axial_cells"]),
        "pole_element_size": list(mi["pole_element_size"]),
        "iterations": int(nl_iters) if nl_iters is not None else None,
        "max_iterations": int(max_iterations),
        "final_relative_residual": final_res_val,
        "relc_history": relc_history,
        "converged": bool(nl_converged),
        "returncode": int(returncode) if returncode is not None else None,
        "wall_time_s": float(wall_time_s),
        "wall_cap_s": float(wall_cap_s),
        "ceiling_reason": ceiling_reason,
        "gauge": GAUGE,
        "piola": PIOLA,
        "boundary_form": "dirichlet",
        "mechanism": "coil",
        "current_model": cc.COIL_CURRENT_MODEL_DESC,
        "excitation_at": BASE_EXCITATION_AT,
        "geometry": GEOMETRY_DESC,
        "clearance_policy": CLEARANCE_POLICY_DESC,
        "device_diff_paths": [list(p) for p in validated["diff_paths"]],
        "containment_ok": bool(validated["containment"]["ok"]),
        "image_digest": str(digest),
        "solver_version": str(solver_version),
        "timestamp": datetime.now(UTC).isoformat(),
    }


def _ceiling_null_fields() -> dict[str, Any]:
    fields = dict(gl._ceiling_null_fields())
    fields.update(
        {
            "yoke_mean_bz_refined": None,
            "yoke_mean_bz_rel_delta": None,
            "maxwell_box": None,
            "maxwell_samples": None,
            "sweep_uniform": None,
            "sweep_commensurate": None,
            "sweep_wall_time_s": None,
            "vtu_path": None,
            "vtu_sha256": None,
            "cost_note": None,
        }
    )
    return fields


def _pin_delta_fields(
    rung: str,
    *,
    maxwell_force_z: float,
    pole_exact_bz: float,
    magnetic_field_energy_j: float,
    magnetic_coenergy_j: float,
    m_x: float,
    sym_mean_t: float,
) -> dict[str, float | None]:
    _require_rung(rung)
    ref = ROUND16_LAGRANGE_REF[rung]
    pinned = set(_RUNG_PIN_KEYS[rung])
    measured = {
        "maxwell_force_z": maxwell_force_z,
        "pole_exact_bz": pole_exact_bz,
        "magnetic_field_energy_j": magnetic_field_energy_j,
        "magnetic_coenergy_j": magnetic_coenergy_j,
        "m_x": m_x,
        "symmetry_mean_abs_bx_plus_mirror_t": sym_mean_t,
    }
    return {
        delta_key: (float(measured[rec_key] - float(ref[rec_key])) if rec_key in pinned else None)
        for rec_key, delta_key, _unit, _fmt in _PIN_SPEC
    }


def run_rung(
    *,
    rung: str,
    out_path: Path,
    case_path: Path | None = None,
    vtu_out: Path | None = None,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
    wall_cap_s: float = DEFAULT_WALL_CAP_S,
) -> int:
    """Validate and run one round-17 Lagrange-gauge solve, sweep once, and append one record."""
    try:
        _require_rung(rung)
        cl._require_int_ge(max_iterations, 1, "max_iterations")
        cap_s = cl._require_finite_float(wall_cap_s, "wall_cap_s")
        if cap_s <= 0.0:
            raise ValueError(f"wall_cap_s must be > 0, got {cap_s!r}")
        validate_quadrature_list()
        if case_path is None:
            variant_source: Path | Mapping[str, Any] = build_stress_variant_dict(rung)
        else:
            variant_source = case_path
        validated = validate_stress_case(
            rung,
            variant_source,
            image=image,
            allow_pull=allow_pull,
            max_iterations=max_iterations,
        )
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if os.environ.get("MAGWAVE_TEAM20_SOLVE") != "1":
        print(
            "SKIP: solve is env-gated; set MAGWAVE_TEAM20_SOLVE=1 "
            "to run the round-17 stress-quadrature solve"
        )
        return 3

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    variant_case: Case = validated["case"]
    engine: ElmerEngine = validated["engine"]
    mi = validated["mesh_identity"]
    guard_hexes = int(mi["elements"])
    guard_nodes = int(mi["nodes"])
    container_name = f"magwave-round17-{rung}-{os.getpid()}"
    assert variant_case.assembly is not None

    try:
        with tempfile.TemporaryDirectory(prefix="magwave-elmer-round17-") as tmp:
            workdir = Path(tmp)
            os.chmod(workdir, 0o777)  # noqa: S103
            mesh_dir = workdir / "mesh"
            mesh_dir.mkdir()
            os.chmod(mesh_dir, 0o777)  # noqa: S103

            mesh_info, sif_text, _kind = engine._prepare_assembly(variant_case, mesh_dir)
            study_sif = gl.gauge_sif(rung, sif_text)
            (workdir / "case.sif").write_text(study_sif, encoding="utf-8")

            script = (
                "trap 'rm -f /w/mesh/*.vtu; chmod 666 /w/solve.log /w/result.vtu 2>/dev/null' "
                "EXIT && cd /w && ElmerSolver case.sif > solve.log 2>&1; rc=$?; "
                "if [ -f /w/mesh/result_t0001.vtu ]; then cp /w/mesh/result_t0001.vtu "
                "/w/result.vtu; fi; echo SOLVED_RC=$rc; exit $rc"
            )
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    gl._docker_run_cmd(workdir, image, script, container_name),
                    capture_output=True,
                    text=True,
                    timeout=cap_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                _force_remove_container(container_name)
                ceiling_rec = _base_record(
                    validated=validated,
                    max_iterations=max_iterations,
                    wall_cap_s=cap_s,
                    ceiling_reason=f"wall_cap_{cap_s:g}s",
                    digest=digest,
                    solver_version="unknown",
                    wall_time_s=cap_s,
                    returncode=None,
                    nl_converged=False,
                    nl_iters=None,
                    nl_final_res=None,
                    relc_history=[],
                )
                ceiling_rec.update(_ceiling_null_fields())
                round3._append_record(out_path, ceiling_rec)
                print(format_record_block(ceiling_rec))
                return 0
            wall_time_s = time.perf_counter() - t0

            solve_log_path = workdir / "solve.log"
            if proc.returncode != 0 and not solve_log_path.exists():
                detail = _one_line(proc.stderr or proc.stdout)
                raise RuntimeError(
                    f"docker container failed with no solve.log (exit code {proc.returncode}, "
                    f"rung={rung}, hexes={guard_hexes}, nodes={guard_nodes}): {detail}"
                )

            log_text = (
                solve_log_path.read_text(encoding="utf-8", errors="replace")
                if solve_log_path.exists()
                else ""
            )
            solver_version = solver_version_from_log(log_text) or "unknown"
            nl_converged, nl_iters, nl_final_res, _nl_hist = nonlinear_convergence_from_log(
                log_text,
                tol=1e-5,
                max_iterations=max_iterations,
            )
            relc_history = cc._parse_relc_history(log_text)

            solver_failure = gl.solver_failure_from_log(log_text)
            if solver_failure is not None:
                ceiling_rec = _base_record(
                    validated=validated,
                    max_iterations=max_iterations,
                    wall_cap_s=cap_s,
                    ceiling_reason=solver_failure,
                    digest=digest,
                    solver_version=solver_version,
                    wall_time_s=wall_time_s,
                    returncode=proc.returncode,
                    nl_converged=False,
                    nl_iters=nl_iters,
                    nl_final_res=None,
                    relc_history=relc_history,
                )
                ceiling_rec.update(_ceiling_null_fields())
                round3._append_record(out_path, ceiling_rec)
                print(format_record_block(ceiling_rec))
                return 0

            vtu_path = workdir / "result.vtu"
            is_nl_abort = proc.returncode != 0 and (
                "nonlinear iteration did not converge" in log_text.lower()
            )
            if proc.returncode != 0 and not is_nl_abort:
                tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
                raise RuntimeError(
                    f"ElmerSolver failed with exit code {proc.returncode} "
                    f"(rung={rung}, hexes={guard_hexes}, nodes={guard_nodes}): {_one_line(tail)}"
                )

            if is_nl_abort and not vtu_path.exists():
                ceiling_rec = _base_record(
                    validated=validated,
                    max_iterations=max_iterations,
                    wall_cap_s=cap_s,
                    ceiling_reason="nonlinear_not_converged",
                    digest=digest,
                    solver_version=solver_version,
                    wall_time_s=wall_time_s,
                    returncode=proc.returncode,
                    nl_converged=False,
                    nl_iters=nl_iters,
                    nl_final_res=nl_final_res,
                    relc_history=relc_history,
                )
                ceiling_rec.update(_ceiling_null_fields())
                round3._append_record(out_path, ceiling_rec)
                print(format_record_block(ceiling_rec))
                return 0

            if not vtu_path.exists():
                tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
                raise RuntimeError(
                    f"ElmerSolver produced no result.vtu "
                    f"(exit code {proc.returncode}, rung={rung}, hexes={guard_hexes}, "
                    f"nodes={guard_nodes}): {_one_line(tail)}"
                )

            points, vectors = read_nodal_vectors(vtu_path)
            for required_array in (
                "magnetic flux density",
                "magnetic field strength",
                "nodal force",
            ):
                if required_array not in vectors:
                    raise RuntimeError(
                        f"VTU result missing {required_array!r} vector array "
                        f"(found {sorted(vectors)})"
                    )

            b_nodal = vectors["magnetic flux density"]
            if gl.is_null_field(b_nodal):
                ceiling_rec = _base_record(
                    validated=validated,
                    max_iterations=max_iterations,
                    wall_cap_s=cap_s,
                    ceiling_reason="zero_field_solution",
                    digest=digest,
                    solver_version=solver_version,
                    wall_time_s=wall_time_s,
                    returncode=proc.returncode,
                    nl_converged=False,
                    nl_iters=nl_iters,
                    nl_final_res=None,
                    relc_history=relc_history,
                )
                ceiling_rec.update(_ceiling_null_fields())
                round3._append_record(out_path, ceiling_rec)
                print(format_record_block(ceiling_rec))
                return 0

            dest_vtu = vtu_out if vtu_out is not None else out_path.parent / f"{rung}.vtu"
            dest_vtu.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vtu_path, dest_vtu)
            saved_vtu_rel = _repo_relative_path(dest_vtu)
            saved_vtu_sha256 = _file_sha256(dest_vtu)

            h_nodal = vectors["magnetic field strength"]
            nodal_force = vectors["nodal force"]
            axis_lines = mesh_info["axis_lines"]

            shipped_case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
            ship_merge = cc.coil_merge_info(shipped_case)
            j_cell = cc.cell_field_from_vtu(dest_vtu, "coilcurrent e", mesh_info)
            div = cc.cell_face_flux_divergence(axis_lines, j_cell)
            cuts = cc.mid_arm_cut_currents(axis_lines, j_cell, ship_merge)

            pole_metrics = cc.compute_pole_field_metrics(variant_case, axis_lines, b_nodal)
            yoke_bz, yoke_bz_refined, yoke_bz_rel_delta = cc.compute_yoke_mean_bz_metrics(
                variant_case, axis_lines, b_nodal
            )
            probe_metrics = cl.evaluate_probes(variant_case, axis_lines, b_nodal)

            t_sweep = time.perf_counter()
            sweep_uniform, sweep_commensurate = evaluate_stress_sweep(
                variant_case, axis_lines, b_nodal, rung
            )
            sweep_wall_time_s = time.perf_counter() - t_sweep

            entry_9x5 = next(
                (item for item in sweep_uniform if tuple(item["samples"]) == (9, 5)),
                None,
            )
            if entry_9x5 is None:
                raise RuntimeError("uniform sweep missing primary (9, 5) entry")
            entry_17x9 = next(
                (item for item in sweep_uniform if tuple(item["samples"]) == (17, 9)),
                None,
            )
            fz_9x5 = float(entry_9x5["force_z"])
            fz_17x9 = float(entry_17x9["force_z"]) if entry_17x9 is not None else fz_9x5
            quad_rel_delta = abs(fz_9x5 - fz_17x9) / max(abs(fz_17x9), 1e-30)

            steel_boxes = [
                box
                for reg in variant_case.assembly.regions
                if reg.role == "steel"
                for box in reg.boxes
            ]
            sym = cc.symmetry_diagnostic(axis_lines, b_nodal, steel_boxes=steel_boxes)
            moment_info = round13.dipole_moment(shipped_case, axis_lines, b_nodal, h_nodal)
            m_vec = [float(v) for v in moment_info["m"]]

            elmer_nodal_force = round4.parse_reduced_force(log_text, component_name="pole")
            electric_energy_j, magnetic_energy_j, magnetic_coenergy_j = round5.parse_energy_values(
                log_text
            )
            regions_by_name = {reg.name: reg for reg in variant_case.assembly.regions}
            px0, px1, py0, py1, pz0, pz1 = regions_by_name["pole"].boxes[0]
            pole_box: BoxBounds = ((px0, px1), (py0, py1), (pz0, pz1))
            vtu_nodal_sum = round4.sum_nodal_force_over_box(points, nodal_force, pole_box)

            pin_deltas = _pin_delta_fields(
                rung,
                maxwell_force_z=fz_9x5,
                pole_exact_bz=float(pole_metrics["pole_exact_bz"]),
                magnetic_field_energy_j=float(magnetic_energy_j),
                magnetic_coenergy_j=float(magnetic_coenergy_j),
                m_x=float(m_vec[0]),
                sym_mean_t=float(sym["mean_abs_bx_plus_mirror_t"]),
            )

            record = _base_record(
                validated=validated,
                max_iterations=max_iterations,
                wall_cap_s=cap_s,
                ceiling_reason=None,
                digest=digest,
                solver_version=solver_version,
                wall_time_s=wall_time_s,
                returncode=proc.returncode,
                nl_converged=nl_converged,
                nl_iters=nl_iters,
                nl_final_res=nl_final_res,
                relc_history=relc_history,
            )
            record.update(
                {
                    **pole_metrics,
                    "yoke_mean_bz": float(yoke_bz),
                    "yoke_mean_bz_refined": float(yoke_bz_refined),
                    "yoke_mean_bz_rel_delta": float(yoke_bz_rel_delta),
                    **probe_metrics,
                    "sweep_uniform": sweep_uniform,
                    "sweep_commensurate": sweep_commensurate,
                    "quadrature_sweep": sweep_uniform,
                    "sweep_wall_time_s": float(sweep_wall_time_s),
                    "cost_note": COST_NOTE,
                    "vtu_path": saved_vtu_rel,
                    "vtu_sha256": saved_vtu_sha256,
                    "maxwell_box": entry_9x5["box"],
                    "maxwell_samples": [9, 5],
                    "maxwell_force_n": entry_9x5["force_n"],
                    "maxwell_force_z": fz_9x5,
                    "maxwell_force_refined_z": fz_17x9,
                    "maxwell_quadrature_rel_delta": float(quad_rel_delta),
                    "maxwell_force_faces": entry_9x5["force_faces"],
                    "maxwell_force_face_in_steel": entry_9x5["force_face_in_steel"],
                    "elmer_nodal_force_n": [float(v) for v in elmer_nodal_force],
                    "elmer_nodal_force_z": float(elmer_nodal_force[2]),
                    "vtu_nodal_force_sum_n": [float(v) for v in vtu_nodal_sum],
                    "vtu_nodal_force_sum_z": float(vtu_nodal_sum[2]),
                    "electric_field_energy_j": float(electric_energy_j),
                    "magnetic_field_energy_j": float(magnetic_energy_j),
                    "magnetic_coenergy_j": float(magnetic_coenergy_j),
                    "m": m_vec,
                    "m_x": m_vec[0],
                    "m_y": m_vec[1],
                    "m_z": m_vec[2],
                    "m_coil": [float(v) for v in moment_info["m_coil"]],
                    "m_steel": [float(v) for v in moment_info["m_steel"]],
                    "symmetry_paired_nodes": sym["paired_nodes"],
                    "symmetry_mean_abs_bx_plus_mirror_t": sym["mean_abs_bx_plus_mirror_t"],
                    "symmetry_max_abs_bx_plus_mirror_t": sym["max_abs_bx_plus_mirror_t"],
                    "symmetry_round13_paired_nodes": sym["round13_paired_nodes"],
                    "symmetry_round13_mean_abs_bx_plus_mirror_t": sym[
                        "round13_mean_abs_bx_plus_mirror_t"
                    ],
                    "symmetry_round13_max_abs_bx_plus_mirror_t": sym[
                        "round13_max_abs_bx_plus_mirror_t"
                    ],
                    "steel_node_count": sym["steel_node_count"],
                    "steel_node_mean_b": sym["steel_node_mean_b"],
                    "div_max_abs_a_per_m3": div["max_abs_div_a_per_m3"],
                    "div_source_l1_a": div["source_l1_a"],
                    "div_net_source_a": div["net_source_a"],
                    "div_max_abs_cell_flux_a": div["max_abs_cell_flux_a"],
                    "div_face_jump_l1_a": div["face_jump_l1_a"],
                    "mid_arm_cut_currents": cuts,
                    "loop_current_a": cuts["loop_current_a"],
                    **pin_deltas,
                }
            )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    round3._append_record(out_path, record)
    print(format_record_block(record))
    return 0


# ------------------------------------------------ 3. offline analysis

is_completed_rung = gl.is_completed_rung
_ceiling_label = gl._ceiling_label


def _latest_by_rung(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    latest: dict[str, Mapping[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        if rec.get("study") != STUDY:
            continue
        tag = rec.get("tag") or rec.get("rung")
        if isinstance(tag, str) and tag in RUNG_ORDER:
            latest[tag] = rec
    return latest


def _extract_mx(record: Mapping[str, Any]) -> float | None:
    return cl._extract_mx(record)


def _safe_successive_rel(values: Sequence[float]) -> list[float | None]:
    if len(values) < 2:
        return [None] * len(values)
    if all(abs(v) > 0.0 for v in values[1:]):
        return [None, *cl.successive_relative_changes(values)]
    out: list[float | None] = [None]
    for idx in range(1, len(values)):
        denom = abs(values[idx])
        if denom == 0.0:
            out.append(None)
        else:
            out.append(abs(values[idx - 1] - values[idx]) / denom)
    return out


def _ordered_sweep_entries(entries: Any) -> tuple[list[Mapping[str, Any]], str | None]:
    if entries is None or isinstance(entries, str | bytes) or not isinstance(entries, Sequence):
        return [], "missing sweep entries"
    if not entries:
        return [], "empty sweep entries"
    parsed: list[tuple[tuple[int, int, int], Mapping[str, Any]]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, Mapping):
            return [], f"malformed entry at index {idx}"
        raw_samples = item.get("samples")
        try:
            n0, n1 = _validate_samples(raw_samples)
        except ValueError:
            return [], f"invalid samples at index {idx}"
        fz = cl._finite_number(item.get("force_z"))
        if fz is None:
            return [], f"non-finite force_z at index {idx}"
        parsed.append(((n0 * n1, n0, n1), item))
    parsed.sort(key=lambda pair: pair[0])
    return [item for _key, item in parsed], None


def pin_evaluation(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare round-17 records against ``ROUND16_LAGRANGE_REF`` per rung."""
    latest = _latest_by_rung(records)
    per_rung: dict[str, dict[str, Any]] = {}
    lines: list[str] = [
        "| rung | quantity | measured | round-16 ref | delta | tol | status |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    any_drift = False
    any_missing = False

    spec_by_key = {rec_key: (unit, fmt) for rec_key, _dk, unit, fmt in _PIN_SPEC}

    for rung in RUNG_ORDER:
        rec = latest.get(rung)
        ref = ROUND16_LAGRANGE_REF[rung]
        pin_keys = _RUNG_PIN_KEYS[rung]
        if rec is None:
            any_missing = True
            rows: dict[str, dict[str, Any]] = {}
            for key in pin_keys:
                unit, _fmt = spec_by_key[key]
                rows[key] = {
                    "value": None,
                    "reference": float(ref[key]),
                    "delta": None,
                    "tolerance": float(PIN_TOLS[key]),
                    "ok": False,
                    "status": "MISSING",
                    "unit": unit,
                }
            per_rung[rung] = {"status": "MISSING", "ok": False, "rows": rows}
            lines.append(f"| {rung} | (all) | n/a | n/a | n/a | n/a | MISSING |")
            continue

        if not is_completed_rung(rec):
            any_missing = True
            reason = _ceiling_label(rec)
            rows = {}
            for key in pin_keys:
                unit, _fmt = spec_by_key[key]
                rows[key] = {
                    "value": None,
                    "reference": float(ref[key]),
                    "delta": None,
                    "tolerance": float(PIN_TOLS[key]),
                    "ok": False,
                    "status": "MISSING",
                    "unit": unit,
                }
            per_rung[rung] = {
                "status": "MISSING",
                "ok": False,
                "ceiling_reason": reason,
                "rows": rows,
            }
            lines.append(f"| {rung} | (ceiling: {reason}) | n/a | n/a | n/a | n/a | MISSING |")
            continue

        rung_ok = True
        rows = {}
        for key in pin_keys:
            unit, fmt = spec_by_key[key]
            ref_val = float(ref[key])
            tol = float(PIN_TOLS[key])
            raw_val = _extract_mx(rec) if key == "m_x" else cl._finite_number(rec.get(key))
            if raw_val is None:
                delta: float | None = None
                ok = False
                status = "DRIFT"
                rung_ok = False
                any_drift = True
                lines.append(
                    f"| {rung} | {key} ({unit}) | n/a | {format(ref_val, fmt)} | n/a | "
                    f"{tol:.1e} | {status} |"
                )
            else:
                delta = float(raw_val - ref_val)
                ok = abs(delta) <= tol
                status = "PIN OK" if ok else "DRIFT"
                if not ok:
                    rung_ok = False
                    any_drift = True
                lines.append(
                    f"| {rung} | {key} ({unit}) | {format(raw_val, fmt)} | "
                    f"{format(ref_val, fmt)} | {delta:+.6e} | {tol:.1e} | {status} |"
                )
            rows[key] = {
                "value": raw_val,
                "reference": ref_val,
                "delta": delta,
                "tolerance": tol,
                "ok": bool(ok),
                "status": status,
                "unit": unit,
            }
        rung_status = "PIN OK" if rung_ok else "DRIFT"
        per_rung[rung] = {"status": rung_status, "ok": bool(rung_ok), "rows": rows}

    if any_drift:
        overall_status = "DRIFT"
    elif any_missing:
        overall_status = "MISSING"
    else:
        overall_status = "PIN OK"
    lines.append(f"overall pin status: {overall_status}")

    return {
        "per_rung": per_rung,
        "overall_ok": overall_status == "PIN OK",
        "status": overall_status,
        "lines": lines,
    }


def sweep_convergence(entries: Any) -> dict[str, Any]:
    """Evaluate monotonicity and <= 1 % finest-pair convergence on an ordered sweep."""
    ordered, err = _ordered_sweep_entries(entries)
    if err is not None:
        return {
            "valid": False,
            "reason": err,
            "samples": [],
            "values": [],
            "successive_rel": [],
            "finest_pair_rel": None,
            "finest_pair_delta_n": None,
            "finest_value": None,
            "next_finest_value": None,
            "monotone": False,
            "converged": False,
            "face_successive_rel": {name: [] for name in FACE_ORDER},
            "group_successive_rel": {"gap_faces_total": [], "sides_total": []},
        }

    samples = [[int(item["samples"][0]), int(item["samples"][1])] for item in ordered]
    values = [float(item["force_z"]) for item in ordered]
    if len(values) < 2:
        return {
            "valid": False,
            "reason": "need at least 2 sweep entries",
            "samples": samples,
            "values": values,
            "successive_rel": [None] * len(values),
            "finest_pair_rel": None,
            "finest_pair_delta_n": None,
            "finest_value": values[-1],
            "next_finest_value": None,
            "monotone": False,
            "converged": False,
            "face_successive_rel": {name: [None] * len(values) for name in FACE_ORDER},
            "group_successive_rel": {
                "gap_faces_total": [None] * len(values),
                "sides_total": [None] * len(values),
            },
        }

    succ_rel = _safe_successive_rel(values)
    finest_pair_rel = succ_rel[-1]
    finest_val = values[-1]
    prev_val = values[-2]
    finest_pair_delta_n = abs(finest_val - prev_val)
    monotone = bool(cl.is_monotone(values))
    converged = bool(monotone and finest_pair_rel is not None and finest_pair_rel <= CONVERGE_TOL)

    face_succ_rel: dict[str, list[float | None]] = {}
    for name in FACE_ORDER:
        fvals: list[float] = []
        all_ok = True
        for item in ordered:
            fmap = item.get("force_faces")
            fv = cl._finite_number(fmap.get(name)) if isinstance(fmap, Mapping) else None
            if fv is None:
                all_ok = False
                break
            fvals.append(fv)
        face_succ_rel[name] = _safe_successive_rel(fvals) if all_ok else [None] * len(ordered)

    group_succ_rel: dict[str, list[float | None]] = {}
    for gkey, gfaces in (("gap_faces_total", _GAP_FACES), ("sides_total", _SIDE_FACES)):
        gvals: list[float] = []
        all_ok = True
        for item in ordered:
            gv = cl._finite_number(item.get(gkey))
            if gv is None:
                fmap = item.get("force_faces")
                if isinstance(fmap, Mapping):
                    parts = [cl._finite_number(fmap.get(f)) for f in gfaces]
                    if all(p is not None for p in parts):
                        gv = float(sum(float(p) for p in parts if p is not None))
            if gv is None:
                all_ok = False
                break
            gvals.append(gv)
        group_succ_rel[gkey] = _safe_successive_rel(gvals) if all_ok else [None] * len(ordered)

    reason: str | None = None
    if not converged:
        if not monotone:
            reason = "non_monotone"
        elif finest_pair_rel is None:
            reason = "zero_finest_denominator"
        else:
            reason = (
                f"finest_pair_rel_{finest_pair_rel * 100.0:.4f}pct_gt_{CONVERGE_TOL * 100.0:g}pct"
            )

    return {
        "valid": True,
        "reason": reason,
        "samples": samples,
        "values": values,
        "successive_rel": succ_rel,
        "finest_pair_rel": finest_pair_rel,
        "finest_pair_delta_n": float(finest_pair_delta_n),
        "finest_value": finest_val,
        "next_finest_value": prev_val,
        "monotone": monotone,
        "converged": converged,
        "face_successive_rel": face_succ_rel,
        "group_successive_rel": group_succ_rel,
    }


def face_group_attribution(entries: Any) -> dict[str, Any]:
    """Attribute the change between the two finest entries to gap faces vs sides."""
    ordered, err = _ordered_sweep_entries(entries)
    if err is not None or len(ordered) < 2:
        return {
            "valid": False,
            "reason": err or "need at least 2 sweep entries",
            "prev_pair": None,
            "finest_pair": None,
            "face_deltas": {},
            "gap_group_delta": None,
            "sides_group_delta": None,
            "total_delta": None,
            "largest_face": None,
            "largest_face_delta": None,
            "finest_gap_total": None,
            "finest_sides_total": None,
        }

    prev = ordered[-2]
    finest = ordered[-1]
    prev_faces = prev.get("force_faces")
    finest_faces = finest.get("force_faces")
    if not isinstance(prev_faces, Mapping) or not isinstance(finest_faces, Mapping):
        return {
            "valid": False,
            "reason": "missing force_faces mapping in finest entries",
            "prev_pair": [int(prev["samples"][0]), int(prev["samples"][1])],
            "finest_pair": [int(finest["samples"][0]), int(finest["samples"][1])],
            "face_deltas": {},
            "gap_group_delta": None,
            "sides_group_delta": None,
            "total_delta": None,
            "largest_face": None,
            "largest_face_delta": None,
            "finest_gap_total": None,
            "finest_sides_total": None,
        }

    face_deltas: dict[str, float] = {}
    finest_vals: dict[str, float] = {}
    for name in FACE_ORDER:
        pv = cl._finite_number(prev_faces.get(name))
        fv = cl._finite_number(finest_faces.get(name))
        if pv is None or fv is None:
            return {
                "valid": False,
                "reason": f"missing or non-finite force_faces[{name!r}]",
                "prev_pair": [int(prev["samples"][0]), int(prev["samples"][1])],
                "finest_pair": [int(finest["samples"][0]), int(finest["samples"][1])],
                "face_deltas": {},
                "gap_group_delta": None,
                "sides_group_delta": None,
                "total_delta": None,
                "largest_face": None,
                "largest_face_delta": None,
                "finest_gap_total": None,
                "finest_sides_total": None,
            }
        face_deltas[name] = float(fv - pv)
        finest_vals[name] = float(fv)

    gap_delta = float(sum(face_deltas[name] for name in _GAP_FACES))
    sides_delta = float(sum(face_deltas[name] for name in _SIDE_FACES))
    total_delta = float(sum(face_deltas.values()))
    largest_face = max(FACE_ORDER, key=lambda name: abs(face_deltas[name]))
    finest_gap_total = float(sum(finest_vals[name] for name in _GAP_FACES))
    finest_sides_total = float(sum(finest_vals[name] for name in _SIDE_FACES))

    return {
        "valid": True,
        "reason": None,
        "prev_pair": [int(prev["samples"][0]), int(prev["samples"][1])],
        "finest_pair": [int(finest["samples"][0]), int(finest["samples"][1])],
        "face_deltas": face_deltas,
        "gap_group_delta": gap_delta,
        "sides_group_delta": sides_delta,
        "total_delta": total_delta,
        "largest_face": largest_face,
        "largest_face_delta": face_deltas[largest_face],
        "finest_gap_total": finest_gap_total,
        "finest_sides_total": finest_sides_total,
    }


def _fmt_opt_float(value: Any, fmt: str) -> str:
    return cc._fmt_opt_float(value, fmt)


def _fmt_opt_int(value: Any) -> str:
    return cc._fmt_opt_int(value)


def _fmt_opt_pct(value: Any) -> str:
    return cc._fmt_opt_pct(value)


def _fmt_vec(value: Any, unit: str) -> str:
    return cc._fmt_vec(value, unit)


def _fmt_face_counts(item: Mapping[str, Any]) -> str:
    fmap = item.get("face_samples")
    if isinstance(fmap, Mapping) and all(name in fmap for name in ("z_min", "x_min", "y_min")):
        z0, z1 = int(fmap["z_min"][0]), int(fmap["z_min"][1])
        x0, x1 = int(fmap["x_min"][0]), int(fmap["x_min"][1])
        y0, y1 = int(fmap["y_min"][0]), int(fmap["y_min"][1])
        return f"z:{z0}x{z1}, x:{x0}x{x1}, y:{y0}x{y1}"
    return "n/a"


def analyse_quadrature(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build uniform and commensurate quadrature tables, convergence, and attribution per rung."""
    latest = _latest_by_rung(records)
    per_rung: dict[str, dict[str, Any]] = {}
    uniform_lines: list[str] = []
    comm_lines: list[str] = []

    for rung in RUNG_ORDER:
        rec = latest.get(rung)
        if rec is None:
            uniform_lines.append(f"MISSING RUNG: {rung}")
            comm_lines.append(f"MISSING RUNG: {rung}")
            per_rung[rung] = {
                "present": False,
                "uniform": sweep_convergence(None),
                "commensurate": sweep_convergence(None),
                "uniform_attribution": face_group_attribution(None),
                "commensurate_attribution": face_group_attribution(None),
            }
            continue
        if not is_completed_rung(rec):
            reason = _ceiling_label(rec)
            uniform_lines.append(f"CEILING RUNG: {rung} ({reason})")
            comm_lines.append(f"CEILING RUNG: {rung} ({reason})")
            per_rung[rung] = {
                "present": True,
                "completed": False,
                "ceiling_reason": reason,
                "uniform": sweep_convergence(None),
                "commensurate": sweep_convergence(None),
                "uniform_attribution": face_group_attribution(None),
                "commensurate_attribution": face_group_attribution(None),
            }
            continue

        u_raw = rec.get("sweep_uniform")
        if u_raw is None:
            u_raw = rec.get("quadrature_sweep")
        c_raw = rec.get("sweep_commensurate")

        u_conv = sweep_convergence(u_raw)
        c_conv = sweep_convergence(c_raw)
        u_attr = face_group_attribution(u_raw)
        c_attr = face_group_attribution(c_raw)
        u_ordered, _ = _ordered_sweep_entries(u_raw)
        c_ordered, _ = _ordered_sweep_entries(c_raw)

        # Uniform table
        uniform_lines.append(f"#### {rung} (uniform)")
        if not u_ordered:
            uniform_lines.append("  MISSING RUNG: no uniform sweep entries")
        else:
            uniform_lines.append(
                "| gap | samples/face | total | Fz (N) | z_min | z_max | x_min | x_max | "
                "y_min | y_max | succ rel (%) |"
            )
            uniform_lines.append("| --- | ---: | ---: | ---: " + "| ---: " * 7 + "|")
            for idx, item in enumerate(u_ordered):
                s0, s1 = int(item["samples"][0]), int(item["samples"][1])
                total = int(item.get("samples_per_face_total", 6 * s0 * s1))
                fmap = (
                    item.get("force_faces") if isinstance(item.get("force_faces"), Mapping) else {}
                )
                rel = u_conv["successive_rel"][idx] if idx < len(u_conv["successive_rel"]) else None
                face_cells = " | ".join(
                    _fmt_opt_float(fmap.get(name), "+.6f") for name in FACE_ORDER
                )
                uniform_lines.append(
                    f"| ({s0},{s1}) | {s0 * s1} | {total} | "
                    f"{_fmt_opt_float(item.get('force_z'), '+.6f')} | {face_cells} | "
                    f"{_fmt_opt_pct(rel)} |"
                )
            uniform_lines.append(
                f"  monotone={u_conv['monotone']}; "
                f"finest_pair_rel={_fmt_opt_pct(u_conv['finest_pair_rel'])}; "
                f"converged={u_conv['converged']}"
                + (
                    f"; two-finest gap={_fmt_opt_float(u_attr['gap_group_delta'], '+.6f')} N, "
                    f"sides={_fmt_opt_float(u_attr['sides_group_delta'], '+.6f')} N, "
                    f"largest={u_attr['largest_face']} "
                    f"({_fmt_opt_float(u_attr['largest_face_delta'], '+.6f')} N)"
                    if u_attr["valid"]
                    else ""
                )
            )
        uniform_lines.append("")

        # Commensurate table
        comm_lines.append(f"#### {rung} (commensurate)")
        if not c_ordered:
            comm_lines.append("  MISSING RUNG: no commensurate sweep entries")
        else:
            comm_lines.append(
                "| gap | per-face counts | total | max spacing (mm) | Fz (N) | z_min | z_max | "
                "x_min | x_max | y_min | y_max | succ rel (%) |"
            )
            comm_lines.append("| --- | --- | ---: | ---: | ---: " + "| ---: " * 7 + "|")
            for idx, item in enumerate(c_ordered):
                s0, s1 = int(item["samples"][0]), int(item["samples"][1])
                total = item.get("samples_per_face_total")
                spacing_m = cl._finite_number(item.get("max_face_sample_spacing_m"))
                spacing_mm = (spacing_m * 1000.0) if spacing_m is not None else None
                fmap = (
                    item.get("force_faces") if isinstance(item.get("force_faces"), Mapping) else {}
                )
                rel = c_conv["successive_rel"][idx] if idx < len(c_conv["successive_rel"]) else None
                face_cells = " | ".join(
                    _fmt_opt_float(fmap.get(name), "+.6f") for name in FACE_ORDER
                )
                comm_lines.append(
                    f"| ({s0},{s1}) | {_fmt_face_counts(item)} | {_fmt_opt_int(total)} | "
                    f"{_fmt_opt_float(spacing_mm, '.4f')} | "
                    f"{_fmt_opt_float(item.get('force_z'), '+.6f')} | {face_cells} | "
                    f"{_fmt_opt_pct(rel)} |"
                )
            comm_lines.append(
                f"  monotone={c_conv['monotone']}; "
                f"finest_pair_rel={_fmt_opt_pct(c_conv['finest_pair_rel'])}; "
                f"converged={c_conv['converged']}"
                + (
                    f"; two-finest gap={_fmt_opt_float(c_attr['gap_group_delta'], '+.6f')} N, "
                    f"sides={_fmt_opt_float(c_attr['sides_group_delta'], '+.6f')} N, "
                    f"largest={c_attr['largest_face']} "
                    f"({_fmt_opt_float(c_attr['largest_face_delta'], '+.6f')} N)"
                    if c_attr["valid"]
                    else ""
                )
            )
        comm_lines.append("")

        per_rung[rung] = {
            "present": True,
            "completed": True,
            "uniform": u_conv,
            "commensurate": c_conv,
            "uniform_attribution": u_attr,
            "commensurate_attribution": c_attr,
        }

    return {
        "per_rung": per_rung,
        "uniform_lines": uniform_lines,
        "commensurate_lines": comm_lines,
    }


def verdicts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate the pre-declared round-17 stress-surface quadrature decision rule."""
    latest = _latest_by_rung(records)
    quad = analyse_quadrature(records)

    lines: list[str] = [PREDECLARED_RULE_TEXT, ""]
    nodal_lines: list[str] = [
        (
            "| rung | status | F_ref (N) | F_nodal (N) | gap (N) | gap (%) | agree (<=1%) | "
            "gap faces (N) | sides (N) | two-finest largest face |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    measured_lines: list[str] = [
        "| rung | Fc (N) | |Fc| (N) | vs 54.4 N (%) | in [51.68, 57.12] N |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    field_lines: list[str] = [
        "| rung | pole_exact_bz (T) | vs -1.75 T abs rel (%) | in [-1.82875, -1.67125] T |",
        "| --- | ---: | ---: | --- |",
    ]

    per_rung: dict[str, dict[str, Any]] = {}
    fc_values: dict[str, float] = {}

    for rung in RUNG_ORDER:
        rec = latest.get(rung)
        q_info = quad["per_rung"][rung]
        if rec is None:
            lines.append(f"- {rung}: MISSING RUNG")
            nodal_lines.append(
                f"| {rung} | MISSING | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
            )
            measured_lines.append(f"| {rung} | n/a | n/a | n/a | n/a |")
            field_lines.append(f"| {rung} | n/a | n/a | n/a |")
            per_rung[rung] = {
                "status": "missing_rung",
                "surface_converged": False,
                "fc": None,
                "estimators_agree": None,
                "gap_n": None,
                "gap_rel": None,
                "pct_vs_measured": None,
                "in_gate_band": None,
                "pole_exact_bz": None,
                "field_abs_rel": None,
                "field_in_band": None,
            }
            continue

        if not is_completed_rung(rec):
            reason = _ceiling_label(rec)
            lines.append(f"- {rung}: CEILING ({reason})")
            nodal_lines.append(
                f"| {rung} | CEILING | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
            )
            measured_lines.append(f"| {rung} | n/a | n/a | n/a | n/a |")
            field_lines.append(f"| {rung} | n/a | n/a | n/a |")
            per_rung[rung] = {
                "status": "ceiling",
                "ceiling_reason": reason,
                "surface_converged": False,
                "fc": None,
                "estimators_agree": None,
                "gap_n": None,
                "gap_rel": None,
                "pct_vs_measured": None,
                "in_gate_band": None,
                "pole_exact_bz": None,
                "field_abs_rel": None,
                "field_in_band": None,
            }
            continue

        u_conv = q_info["uniform"]
        c_conv = q_info["commensurate"]
        c_attr = q_info["commensurate_attribution"]

        surface_converged = bool(u_conv["converged"] and c_conv["converged"])
        if surface_converged:
            status = "converged"
            fc: float | None = float(c_conv["finest_value"])
            fc_values[rung] = fc
            lines.append(
                f"- {rung}: CONVERGED Fc={fc:+.6f} N "
                f"(uniform monotone={u_conv['monotone']}, "
                f"rel={_fmt_opt_pct(u_conv['finest_pair_rel'])}; "
                f"commensurate monotone={c_conv['monotone']}, "
                f"rel={_fmt_opt_pct(c_conv['finest_pair_rel'])})"
            )
        else:
            status = "not_converged"
            fc = None
            lines.append(
                f"- {rung}: NOT CONVERGED (ceiling recorded: "
                f"uniform finest={_fmt_opt_float(u_conv['finest_value'], '+.6f')} N "
                f"[monotone={u_conv['monotone']}, rel={_fmt_opt_pct(u_conv['finest_pair_rel'])}]; "
                f"commensurate finest={_fmt_opt_float(c_conv['finest_value'], '+.6f')} N "
                f"[monotone={c_conv['monotone']}, rel={_fmt_opt_pct(c_conv['finest_pair_rel'])}])"
            )

        f_nodal = cl._finite_number(rec.get("elmer_nodal_force_z"))
        ref_force = fc if fc is not None else c_conv["finest_value"]
        gap_n: float | None = None
        gap_rel: float | None = None
        estimators_agree: bool | None = None
        tentative = not surface_converged
        if ref_force is not None and f_nodal is not None and abs(f_nodal) > 0.0:
            gap_n = float(ref_force - f_nodal)
            gap_rel = float(abs(ref_force - f_nodal) / abs(f_nodal))
            if surface_converged:
                estimators_agree = bool(gap_rel <= AGREE_TOL)
                agree_str = "YES" if estimators_agree else "NO"
            else:
                agree_str = "n/a (not converged)"
        else:
            agree_str = "n/a"

        gap_faces_finest = c_attr["finest_gap_total"] if c_attr["valid"] else None
        sides_finest = c_attr["finest_sides_total"] if c_attr["valid"] else None
        largest_desc = (
            f"{c_attr['largest_face']} ({c_attr['largest_face_delta']:+.6f} N)"
            if c_attr["valid"]
            else "n/a"
        )
        nodal_label = "converged" if surface_converged else "tentative (not converged)"
        nodal_lines.append(
            f"| {rung} | {nodal_label} | {_fmt_opt_float(ref_force, '+.6f')} | "
            f"{_fmt_opt_float(f_nodal, '+.6f')} | {_fmt_opt_float(gap_n, '+.6f')} | "
            f"{_fmt_opt_pct(gap_rel)} | {agree_str} | "
            f"{_fmt_opt_float(gap_faces_finest, '+.6f')} | "
            f"{_fmt_opt_float(sides_finest, '+.6f')} | {largest_desc} |"
        )

        # Fc vs 54.4 N
        pct_vs_measured: float | None = None
        in_gate_band: bool | None = None
        if fc is not None:
            abs_fc = abs(fc)
            pct_vs_measured = float((abs_fc - MEASURED_FZ_MAG) / MEASURED_FZ_MAG * 100.0)
            in_gate_band = bool(FORCE_BAND_N[0] <= abs_fc <= FORCE_BAND_N[1])
            measured_lines.append(
                f"| {rung} | {fc:+.6f} | {abs_fc:.6f} | {pct_vs_measured:+.4f}% | {in_gate_band} |"
            )
        else:
            measured_lines.append(f"| {rung} | n/a (not converged) | n/a | n/a | n/a |")

        # Field gate reading
        bz = cl._finite_number(rec.get("pole_exact_bz"))
        if bz is not None and bz != 0.0:
            field_abs_rel = float(abs(bz - MEASURED_POLE_BZ) / abs(MEASURED_POLE_BZ))
            field_in_band = bool(FIELD_BAND_T[0] <= bz <= FIELD_BAND_T[1])
            field_lines.append(
                f"| {rung} | {bz:+.6f} | {field_abs_rel * 100.0:.4f}% | {field_in_band} |"
            )
        else:
            field_abs_rel = None
            field_in_band = None
            field_lines.append(f"| {rung} | n/a | n/a | n/a |")

        per_rung[rung] = {
            "status": status,
            "surface_converged": surface_converged,
            "fc": fc,
            "uniform_finest": u_conv["finest_value"],
            "uniform_finest_rel": u_conv["finest_pair_rel"],
            "uniform_monotone": u_conv["monotone"],
            "commensurate_finest": c_conv["finest_value"],
            "commensurate_finest_rel": c_conv["finest_pair_rel"],
            "commensurate_monotone": c_conv["monotone"],
            "elmer_nodal_force_z": f_nodal,
            "gap_n": gap_n,
            "gap_rel": gap_rel,
            "estimators_agree": estimators_agree,
            "tentative": tentative,
            "finest_gap_faces_total": gap_faces_finest,
            "finest_sides_total": sides_finest,
            "attribution": c_attr,
            "pct_vs_measured": pct_vs_measured,
            "in_gate_band": in_gate_band,
            "pole_exact_bz": bz if (bz is not None and bz != 0.0) else None,
            "field_abs_rel": field_abs_rel,
            "field_in_band": field_in_band,
        }

    # Rung-to-rung spread of Fc
    if len(fc_values) >= 2:
        ordered_fc = [fc_values[r] for r in RUNG_ORDER if r in fc_values]
        spread_n = float(max(ordered_fc) - min(ordered_fc))
        mean_abs = sum(abs(v) for v in ordered_fc) / len(ordered_fc)
        finest_abs = abs(ordered_fc[-1])
        spread_rel_mean = float(spread_n / mean_abs) if mean_abs > 0.0 else None
        spread_rel_finest = float(spread_n / finest_abs) if finest_abs > 0.0 else None
        spread = {
            "rungs": [r for r in RUNG_ORDER if r in fc_values],
            "spread_n": spread_n,
            "spread_rel_mean": spread_rel_mean,
            "spread_rel_finest": spread_rel_finest,
        }
        measured_lines.append(
            f"rung-to-rung spread of Fc ({', '.join(spread['rungs'])}): "
            f"{spread_n:.6f} N ({_fmt_opt_pct(spread_rel_mean)} of mean |Fc|, "
            f"{_fmt_opt_pct(spread_rel_finest)} of finest |Fc|)"
        )
    else:
        spread = {
            "rungs": [r for r in RUNG_ORDER if r in fc_values],
            "spread_n": None,
            "spread_rel_mean": None,
            "spread_rel_finest": None,
        }
        measured_lines.append("rung-to-rung spread of Fc: n/a (fewer than 2 converged rungs)")

    measured_lines.append(
        "The 5 % force gate [51.68, 57.12] N and the strict xfail on "
        "test_team20_force_gate_at_3000at stay unchanged whatever the numbers read "
        "(a pass inside the band is recorded, not applied)."
    )
    field_lines.append("The field gate (-1.75 T, 4.5 % band [-1.82875, -1.67125] T) is unchanged.")

    return {
        "rule_text": PREDECLARED_RULE_TEXT,
        "per_rung": per_rung,
        "spread": spread,
        "lines": lines,
        "nodal_lines": nodal_lines,
        "measured_lines": measured_lines,
        "field_lines": field_lines,
    }


def analyse(records: Sequence[Mapping[str, Any]]) -> str:
    """Emit the complete offline round-17 stress-surface quadrature analysis report."""
    if isinstance(records, str | bytes) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")

    pin = pin_evaluation(records)
    quad = analyse_quadrature(records)
    verd = verdicts(records)

    lines = [
        "## TEAM 20 round-17 stress-surface quadrature (Lagrange gauge, Piola = False)",
        "",
        "### Reproducibility pin (round-16 Lagrange records)",
        *pin["lines"],
        "",
        "### Uniform face-grid quadrature per rung",
        *quad["uniform_lines"],
        "",
        "### Commensurate per-face sampling per rung",
        *quad["commensurate_lines"],
        "",
        "### Convergence arithmetic and verdicts",
        *verd["lines"],
        "",
        "### Nodal-force comparison",
        *verd["nodal_lines"],
        "",
        "### Fc vs 54.4 N and rung-to-rung spread",
        *verd["measured_lines"],
        "",
        "### Field gate reading",
        *verd["field_lines"],
    ]
    return "\n".join(lines)


# ------------------------------------------------ 4. record formatter


def _format_sweep_lines(sweep_raw: Any, *, commensurate: bool) -> list[str]:
    if not isinstance(sweep_raw, Sequence) or isinstance(sweep_raw, str | bytes) or not sweep_raw:
        return ["    n/a"]
    lines: list[str] = []
    for entry in sweep_raw:
        if not isinstance(entry, Mapping):
            continue
        s = entry.get("samples", ["?", "?"])
        s0, s1 = int(s[0]), int(s[1])
        total = entry.get("samples_per_face_total")
        spacing_m = cl._finite_number(entry.get("max_face_sample_spacing_m"))
        spacing_mm = (spacing_m * 1000.0) if spacing_m is not None else None
        if commensurate:
            lines.append(
                f"    ({s0}, {s1}) [{_fmt_face_counts(entry)}] total={_fmt_opt_int(total)} : "
                f"Fz={_fmt_opt_float(entry.get('force_z'), '+.6f')} N, "
                f"max_spacing={_fmt_opt_float(spacing_mm, '.4f')} mm"
            )
        else:
            lines.append(
                f"    ({s0}, {s1}) [{s0 * s1}/face] total={_fmt_opt_int(total)} : "
                f"Fz={_fmt_opt_float(entry.get('force_z'), '+.6f')} N, "
                f"max_spacing={_fmt_opt_float(spacing_mm, '.4f')} mm"
            )
    return lines or ["    n/a"]


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for one round-17 stress-quadrature record."""
    tag = str(record.get("tag") or record.get("rung") or "n/a")
    side_mm = cl._finite_number(record.get("side_cell_mm"))
    side_s = "shipped (3.0 x 2.5 mm)" if side_mm is None else f"{side_mm:.6g} mm"

    faces_raw = record.get("maxwell_force_faces")
    in_steel_raw = record.get("maxwell_force_face_in_steel")
    face_lines: list[str] = []
    if isinstance(faces_raw, Mapping) and faces_raw:
        ordered = [name for name in FACE_ORDER if name in faces_raw]
        ordered.extend(name for name in faces_raw if name not in ordered)
        for name in ordered:
            fz_disp = _fmt_opt_float(faces_raw.get(name), "+.6f")
            steel_val = in_steel_raw.get(name) if isinstance(in_steel_raw, Mapping) else None
            steel_str = str(steel_val) if steel_val is not None else "n/a"
            face_lines.append(f"    {name:<6s} : {fz_disp} N (in_steel={steel_str})")
    else:
        face_lines.append("    n/a")

    cuts = record.get("mid_arm_cut_currents")
    if isinstance(cuts, Mapping):
        cuts_str = (
            f"top={_fmt_opt_float(cuts.get('top_a'), '+.3f')} A, "
            f"bottom={_fmt_opt_float(cuts.get('bottom_a'), '+.3f')} A, "
            f"right={_fmt_opt_float(cuts.get('right_a'), '+.3f')} A, "
            f"left={_fmt_opt_float(cuts.get('left_a'), '+.3f')} A"
        )
    else:
        cuts_str = "n/a"

    lc = cl.check_loop_current(record.get("loop_current_a"))
    lc_status = "n/a" if not lc["valid"] else ("PASS" if lc["passed"] else "FAIL")

    pin_lines: list[str] = []
    for rec_key, delta_key, unit, _fmt in _PIN_SPEC:
        tol = float(PIN_TOLS[rec_key])
        delta_val = cl._finite_number(record.get(delta_key))
        if delta_val is None:
            pin_lines.append(f"    {delta_key:<28s} : n/a")
        else:
            status = "PIN OK" if abs(delta_val) <= tol else "DRIFT"
            pin_lines.append(
                f"    {delta_key:<28s} : {delta_val:+.6e} {unit} (tol {tol:.1e}) [{status}]"
            )

    ceiling_reason = record.get("ceiling_reason")
    ceiling_str = "none" if ceiling_reason is None else f"CEILING ({ceiling_reason})"
    piola_val = record.get("piola")
    piola_str = "n/a" if piola_val is None else str(piola_val)
    vtu_path = record.get("vtu_path")
    vtu_sha = record.get("vtu_sha256")

    lines = [
        f"=== TEAM 20 Round-17 Stress Quadrature [{tag}] (lagrange, Piola = False) ===",
        f"  rung / side_cell_mm      : {tag} / {side_s}",
        f"  gauge / piola            : {record.get('gauge', 'n/a')} / {piola_str}",
        (
            f"  wall_cap_s / ceiling     : {_fmt_opt_float(record.get('wall_cap_s'), '.1f')} s / "
            f"{ceiling_str}"
        ),
        (
            f"  mesh                     : {_fmt_opt_int(record.get('elements'))} hexes, "
            f"{_fmt_opt_int(record.get('nodes'))} nodes, "
            f"coil_cells={_fmt_opt_int(record.get('coil_cells'))}, "
            f"coil_volume={_fmt_opt_float(record.get('coil_volume_m3'), '.6e')} m^3"
        ),
        (
            f"  convergence              : converged={record.get('converged', 'n/a')} "
            f"iterations={_fmt_opt_int(record.get('iterations'))} "
            f"residual={_fmt_opt_float(record.get('final_relative_residual'), '.3e')} "
            f"wall={_fmt_opt_float(record.get('wall_time_s'), '.2f')} s"
        ),
        f"  pole_exact_bz            : {_fmt_opt_float(record.get('pole_exact_bz'), '+.6f')} T",
        (
            f"  probe P1 (0,0,0.02575)   : Bz={_fmt_opt_float(record.get('probe_p1_bz'), '+.6f')} T, "
            f"|Bz|={_fmt_opt_float(record.get('probe_p1_bz_magnitude'), '.6f')} T"
        ),
        (
            f"  probe P2 (12.5,5,25.75mm): Bz={_fmt_opt_float(record.get('probe_p2_bz'), '+.6f')} T, "
            f"|Bz|={_fmt_opt_float(record.get('probe_p2_bz_magnitude'), '.6f')} T"
        ),
        (
            f"  maxwell_force (9,5)      : Fz={_fmt_opt_float(record.get('maxwell_force_z'), '+.6f')} N, "
            f"refined={_fmt_opt_float(record.get('maxwell_force_refined_z'), '+.6f')} N, "
            f"rel_delta={_fmt_opt_pct(record.get('maxwell_quadrature_rel_delta'))}"
        ),
        "  maxwell_force_faces      :",
        *face_lines,
        "  sweep_uniform            :",
        *_format_sweep_lines(record.get("sweep_uniform"), commensurate=False),
        "  sweep_commensurate       :",
        *_format_sweep_lines(record.get("sweep_commensurate"), commensurate=True),
        f"  elmer_nodal_force_z      : {_fmt_opt_float(record.get('elmer_nodal_force_z'), '+.6f')} N",
        (
            f"  energies                 : "
            f"U={_fmt_opt_float(record.get('magnetic_field_energy_j'), '.6E')} J, "
            f"W'={_fmt_opt_float(record.get('magnetic_coenergy_j'), '.6E')} J, "
            f"E={_fmt_opt_float(record.get('electric_field_energy_j'), '.6E')} J"
        ),
        f"  dipole_moment m          : {_fmt_vec(record.get('m'), 'A m^2')}",
        (
            f"  symmetry (all nodes)     : "
            f"mean={_fmt_opt_float(record.get('symmetry_mean_abs_bx_plus_mirror_t'), '.6e')} T, "
            f"max={_fmt_opt_float(record.get('symmetry_max_abs_bx_plus_mirror_t'), '.6e')} T, "
            f"paired={_fmt_opt_int(record.get('symmetry_paired_nodes'))}"
        ),
        f"  loop_current_a           : {_fmt_opt_float(record.get('loop_current_a'), '.6f')} A [{lc_status}]",
        f"  mid_arm_cut_currents     : {cuts_str}",
        (
            f"  divergence               : "
            f"max|div|={_fmt_opt_float(record.get('div_max_abs_a_per_m3'), '.6e')} A/m^3, "
            f"L1={_fmt_opt_float(record.get('div_source_l1_a'), '.3f')} A, "
            f"net={_fmt_opt_float(record.get('div_net_source_a'), '.3e')} A, "
            f"max|div*V|={_fmt_opt_float(record.get('div_max_abs_cell_flux_a'), '.3f')} A, "
            f"face_jump_L1={_fmt_opt_float(record.get('div_face_jump_l1_a'), '.3f')} A"
        ),
        "  pin vs round-16 lagrange :",
        *pin_lines,
        f"  vtu_path                 : {vtu_path if vtu_path is not None else 'n/a'}",
        f"  vtu_sha256               : {vtu_sha if vtu_sha is not None else 'n/a'}",
        (
            f"  sweep_wall_time_s        : "
            f"{_fmt_opt_float(record.get('sweep_wall_time_s'), '.3f')} s"
        ),
        f"  image_digest             : {record.get('image_digest', 'n/a')}",
        f"  solver_version           : {record.get('solver_version', 'n/a')}",
    ]
    return "\n".join(lines)


# ------------------------------------------------ 5. CLI


def run_build(*, tag: str, out_path: Path | None) -> int:
    """Build, write, and validate one round-17 stress-quadrature variant case JSON."""
    try:
        dest = out_path if out_path is not None else default_case_path(tag)
        info = write_stress_case(rung=tag, out_path=dest)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mi = info["mesh_identity"]
    print(f"Wrote round-17 stress-quadrature variant {info['rung']} case: {info['path']}")
    print(f"  gauge                   : {info['gauge']} (Piola = {PIOLA})")
    print(
        f"  mesh_identity           : elements={mi['elements']}, nodes={mi['nodes']}, "
        f"axis_line_counts={mi['axis_line_counts']}, coil_cells={mi['coil_cells']}, "
        f"clearance_layers={mi['clearance_layers']}, "
        f"cell_size=[{mi['cell_size_min']:.6g}, {mi['cell_size_max']:.6g}] m"
    )
    print(f"  quadrature_list         : {info['quadrature_list']}")
    print("  commensurate_map        :")
    for key, val in info["commensurate_map"].items():
        print(f"    {key}: {val['face_samples']} (total={val['total_samples']})")
    return 0


def run_analyse(*, records_path: Path) -> int:
    """Load saved JSON records and print the round-17 stress-quadrature analysis."""
    try:
        records = round3._load_records(records_path)
        matches = [rec for rec in records if isinstance(rec, Mapping) and rec.get("study") == STUDY]
        if not matches:
            raise ValueError(f"no {STUDY!r} records found in {records_path}")
        print(analyse(matches))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-17 TEAM 20 stress-quadrature runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build",
        help="write a round-17 stress-quadrature variant case JSON outside examples/",
    )
    p_build.add_argument("--tag", required=True, choices=RUNG_ORDER)
    p_build.add_argument("--out", type=Path, default=None)

    p_run = subparsers.add_parser(
        "run",
        help="run one env-gated TEAM 20 round-17 stress-quadrature solve",
    )
    p_run.add_argument("--tag", required=True, choices=RUNG_ORDER)
    p_run.add_argument("--case", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=DEFAULT_RECORD_PATH)
    p_run.add_argument("--vtu", type=Path, default=None)
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--allow-pull", action="store_true")
    p_run.add_argument("--max-iterations", type=int, default=40, metavar="INT")
    p_run.add_argument(
        "--wall-cap-seconds",
        type=float,
        default=DEFAULT_WALL_CAP_S,
        metavar="FLOAT",
    )

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved round-17 stress-quadrature records without Docker",
    )
    p_analyse.add_argument("--records", required=True, type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-17 TEAM 20 stress-quadrature study."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        return run_build(tag=args.tag, out_path=args.out)
    if args.command == "run":
        return run_rung(
            rung=args.tag,
            out_path=args.out,
            case_path=args.case,
            vtu_out=args.vtu,
            image=args.image,
            allow_pull=args.allow_pull,
            max_iterations=args.max_iterations,
            wall_cap_s=args.wall_cap_seconds,
        )
    if args.command == "analyse":
        return run_analyse(records_path=args.records)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
