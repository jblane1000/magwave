"""Maxwell stress tensor force post-processor over a converged 3D Elmer field.

This is a post-processor over a converged field; it is not wired into
``Engine.force``, and ``Capabilities.force_methods`` for :class:`ElmerEngine`
stays ``()`` because a separate protocol call would re-run a 3-minute solve.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...cases import AssemblySpec, Box
from ...materials import load_library
from ...materials.nonlinear import validate_bh_table
from ...units import MU0

BoxBounds = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class FaceForce:
    """Maxwell stress force integrated over a single planar face of the force box."""

    name: str
    normal: tuple[float, float, float]
    area: float
    samples: tuple[int, int]
    force_n: tuple[float, float, float]
    in_steel: bool


@dataclass(frozen=True)
class ForceReport:
    """Closed-surface Maxwell stress force report and quadrature convergence check."""

    force_n: tuple[float, float, float]
    force_z: float
    faces: tuple[FaceForce, ...]
    box: BoxBounds
    samples: tuple[int, int]
    samples_refined: tuple[int, int]
    force_refined_n: tuple[float, float, float]
    quadrature_rel_delta: float
    mu_model: str


def _validate_positive_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _validate_samples(samples: Any) -> tuple[int, int]:
    if isinstance(samples, str | bytes) or not isinstance(samples, Sequence) or len(samples) != 2:
        raise ValueError(f"samples must be a 2-tuple of integers >= 3, got {samples!r}")
    out: list[int] = []
    for idx, val in enumerate(samples):
        if isinstance(val, bool) or not isinstance(val, int | np.integer):
            raise ValueError(f"samples[{idx}] must be an integer >= 3, got {val!r}")
        ival = int(val)
        if ival < 3:
            raise ValueError(f"samples[{idx}] must be >= 3, got {ival}")
        out.append(ival)
    return (out[0], out[1])


def maxwell_traction(
    b: np.ndarray,
    normals: np.ndarray,
    *,
    mu: float | np.ndarray = MU0,
) -> np.ndarray:
    """Compute Maxwell stress traction ``T = (1/mu) [ B (B . n) - 0.5 |B|^2 n ]`` in Pa."""
    b_arr = np.asarray(b, dtype=np.float64)
    n_arr = np.asarray(normals, dtype=np.float64)
    if b_arr.ndim < 1 or b_arr.shape[-1] != 3:
        raise ValueError(f"b must have shape (..., 3), got {b_arr.shape}")
    if n_arr.shape != b_arr.shape:
        raise ValueError(f"normals must have shape {b_arr.shape} matching b, got {n_arr.shape}")
    if not np.all(np.isfinite(b_arr)):
        raise ValueError("b contains non-finite values")
    if not np.all(np.isfinite(n_arr)):
        raise ValueError("normals contains non-finite values")

    mu_arr = np.asarray(mu, dtype=np.float64)
    if not np.all(np.isfinite(mu_arr)) or np.any(mu_arr <= 0.0):
        raise ValueError("mu must be finite and strictly positive")
    if mu_arr.ndim > 0:
        try:
            np.broadcast_shapes(mu_arr.shape, b_arr.shape[:-1])
        except ValueError as exc:
            raise ValueError(
                f"mu shape {mu_arr.shape} is not broadcastable to {b_arr.shape[:-1]}"
            ) from exc

    b_dot_n = np.sum(b_arr * n_arr, axis=-1, keepdims=True)
    b_sq = np.sum(b_arr * b_arr, axis=-1, keepdims=True)
    inv_mu = (1.0 / mu_arr)[..., np.newaxis]
    return np.asarray(inv_mu * (b_arr * b_dot_n - 0.5 * b_sq * n_arr), dtype=np.float64)


def pole_force_box(
    assembly: AssemblySpec,
    *,
    region: str = "pole",
    standoff: float = 2.0e-3,
    bottom_standoff: float = 8.0e-4,
) -> BoxBounds:
    """Derive the fixed closed integration box enclosing the named single-box steel region."""
    s_side = _validate_positive_float(standoff, "standoff")
    s_bot = _validate_positive_float(bottom_standoff, "bottom_standoff")

    target = next((reg for reg in assembly.regions if reg.name == region), None)
    if target is None:
        raise ValueError(f"region {region!r} not found in assembly")
    if target.role != "steel":
        raise ValueError(
            f"region {region!r} has role {target.role!r}; pole_force_box requires role='steel'"
        )
    if len(target.boxes) != 1:
        raise ValueError(
            f"region {region!r} has {len(target.boxes)} boxes; pole_force_box requires a single box"
        )

    x0, x1, y0, y1, z0, z1 = target.boxes[0]
    return (
        (float(x0) - s_side, float(x1) + s_side),
        (float(y0) - s_side, float(y1) + s_side),
        (float(z0) - s_bot, float(z1) + s_side),
    )


def _point_in_box_strict(point: tuple[float, float, float], box: Box) -> bool:
    px, py, pz = point
    return box[0] < px < box[1] and box[2] < py < box[3] and box[4] < pz < box[5]


def steel_mu_lookup(
    assembly: AssemblySpec,
) -> Callable[[tuple[float, float, float], float], float]:
    """Build a local permeability lookup ``mu_at(point, |B|)`` from steel regions in ``assembly``."""
    library = load_library()
    steel_entries: list[
        tuple[tuple[Box, ...], str, np.ndarray | None, np.ndarray | None, float]
    ] = []
    mat_names: list[str] = []
    has_bh = False
    has_linear = False

    for reg in assembly.regions:
        if reg.role != "steel":
            continue
        assert reg.material is not None
        mat = library.get(reg.material)
        mat_names.append(mat.name)
        if mat.bh_table is not None:
            validated = validate_bh_table(mat.bh_table, mat.name)
            h_tab = np.asarray([pt[0] for pt in validated], dtype=np.float64)
            b_tab = np.asarray([pt[1] for pt in validated], dtype=np.float64)
            steel_entries.append((reg.boxes, mat.name, b_tab, h_tab, float(mat.mu_r)))
            has_bh = True
        else:
            steel_entries.append((reg.boxes, mat.name, None, None, float(mat.mu_r)))
            has_linear = True

    unique_names = sorted(set(mat_names))
    names_str = ", ".join(unique_names) if unique_names else "none"
    if not steel_entries:
        mu_model = "mu0 in air (no steel regions)"
    elif has_bh and not has_linear:
        mu_model = f"mu0 in air; secant B/H from {names_str}"
    elif has_linear and not has_bh:
        mu_model = f"mu0 in air; linear mu_r from {names_str}"
    else:
        mu_model = f"mu0 in air; secant B/H and linear mu_r from {names_str}"

    def _is_in_steel(point: tuple[float, float, float]) -> bool:
        return any(
            _point_in_box_strict(point, box) for boxes, _, _, _, _ in steel_entries for box in boxes
        )

    def _lookup(point: tuple[float, float, float], b_mag: float) -> float:
        b_val = float(b_mag)
        if not math.isfinite(b_val) or b_val < 0.0:
            raise ValueError(f"|B| must be finite and >= 0, got {b_mag!r}")

        for boxes, _name, b_tab, h_tab, mu_r in steel_entries:
            if any(_point_in_box_strict(point, box) for box in boxes):
                if b_val == 0.0:
                    return MU0
                if b_tab is not None and h_tab is not None:
                    b_clamped = min(b_val, float(b_tab[-1]))
                    h_val = float(np.interp(b_clamped, b_tab, h_tab))
                    if h_val <= 0.0:
                        return MU0
                    return b_clamped / h_val
                return mu_r * MU0
        return MU0

    _lookup.is_in_steel = _is_in_steel  # type: ignore[attr-defined]
    _lookup.mu_model = mu_model  # type: ignore[attr-defined]
    return _lookup


def _extract_axes(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(axis_lines, Mapping):
        for key in ("x", "y", "z"):
            if key not in axis_lines:
                raise ValueError(f"axis_lines missing key {key!r}")
        raw_axes = (axis_lines["x"], axis_lines["y"], axis_lines["z"])
    elif isinstance(axis_lines, Sequence) and len(axis_lines) == 3:
        raw_axes = (axis_lines[0], axis_lines[1], axis_lines[2])
    else:
        raise ValueError("axis_lines must be a mapping with 'x'/'y'/'z' or a 3-sequence")

    parsed: list[np.ndarray] = []
    for axis_name, raw in zip(("x", "y", "z"), raw_axes, strict=True):
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1 or arr.size < 2:
            raise ValueError(f"axis_lines[{axis_name!r}] must have at least 2 grid lines")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"axis_lines[{axis_name!r}] contains non-finite values")
        if np.any(np.diff(arr) <= 0.0):
            raise ValueError(f"axis_lines[{axis_name!r}] must be strictly increasing")
        parsed.append(arr)
    return parsed[0], parsed[1], parsed[2]


def _validate_box(
    box: BoxBounds,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
) -> BoxBounds:
    if isinstance(box, str | bytes) or not isinstance(box, Sequence) or len(box) != 3:
        raise ValueError(f"box must be ((x0, x1), (y0, y1), (z0, z1)), got {box!r}")

    bounds: list[tuple[float, float]] = []
    for axis_name, pair, grid in zip(("x", "y", "z"), box, (gx, gy, gz), strict=True):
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
        g_min = float(grid[0])
        g_max = float(grid[-1])
        if lo <= g_min or hi >= g_max:
            raise ValueError(
                f"box[{axis_name}]=[{lo:g}, {hi:g}] is not strictly inside "
                f"axis_lines extent ({g_min:g}, {g_max:g})"
            )
        bounds.append((lo, hi))
    return (bounds[0], bounds[1], bounds[2])


def _integrate_box_faces(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray,
    box: BoxBounds,
    samples: tuple[int, int],
    mu_at: Callable[[tuple[float, float, float], float], float] | None,
) -> tuple[tuple[FaceForce, ...], tuple[float, float, float]]:
    from .engine import _trilinear_sample

    n0, n1 = samples
    (x0, x1), (y0, y1), (z0, z1) = box

    # (name, fixed_axis_idx, fixed_val, normal, u_axis_idx, (u0, u1), v_axis_idx, (v0, v1))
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
    faces: list[FaceForce] = []
    total_fx = 0.0
    total_fy = 0.0
    total_fz = 0.0

    for name, fixed_idx, fixed_val, normal, u_idx, (u0, u1), v_idx, (v0, v1) in face_specs:
        area = (u1 - u0) * (v1 - v0)
        du = (u1 - u0) / n0
        dv = (v1 - v0) / n1
        weight = area / (n0 * n1)

        pts: list[tuple[float, float, float]] = []
        b_samples = np.empty((n0 * n1, 3), dtype=np.float64)
        mu_samples = np.empty(n0 * n1, dtype=np.float64)
        in_steel = False

        idx = 0
        for i in range(n0):
            u_val = u0 + (i + 0.5) * du
            for j in range(n1):
                v_val = v0 + (j + 0.5) * dv
                coords = [0.0, 0.0, 0.0]
                coords[fixed_idx] = fixed_val
                coords[u_idx] = u_val
                coords[v_idx] = v_val
                pt = (coords[0], coords[1], coords[2])
                pts.append(pt)

                b_vec = _trilinear_sample(axis_lines, b_nodal, pt)
                b_samples[idx] = b_vec
                b_mag = float(np.linalg.norm(b_vec))
                if mu_at is None:
                    mu_val = MU0
                else:
                    mu_val = _validate_positive_float(mu_at(pt, b_mag), "mu_at(point, |B|)")
                    if callable(is_in_steel_fn):
                        if is_in_steel_fn(pt):
                            in_steel = True
                    elif abs(mu_val - MU0) > 1e-12 * MU0:
                        in_steel = True
                mu_samples[idx] = mu_val
                idx += 1

        normals_arr = np.broadcast_to(np.asarray(normal, dtype=np.float64), b_samples.shape)
        traction = maxwell_traction(b_samples, normals_arr, mu=mu_samples)
        f_face = np.sum(traction, axis=0) * weight
        fx, fy, fz = float(f_face[0]), float(f_face[1]), float(f_face[2])
        total_fx += fx
        total_fy += fy
        total_fz += fz
        faces.append(
            FaceForce(
                name=name,
                normal=normal,
                area=float(area),
                samples=(n0, n1),
                force_n=(fx, fy, fz),
                in_steel=in_steel,
            )
        )

    return tuple(faces), (total_fx, total_fy, total_fz)


def box_force(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray,
    box: BoxBounds,
    *,
    samples: tuple[int, int] = (9, 5),
    mu_at: Callable[[tuple[float, float, float], float], float] | None = None,
    refine: bool = True,
) -> ForceReport:
    """Integrate Maxwell stress over the 6 faces of ``box`` using ``_trilinear_sample``."""
    gx, gy, gz = _extract_axes(axis_lines)
    n_expected = gx.size * gy.size * gz.size
    b_arr = np.asarray(b_nodal, dtype=np.float64)
    if b_arr.shape not in ((n_expected, 3), (gx.size, gy.size, gz.size, 3)):
        raise ValueError(
            f"b_nodal shape {b_arr.shape} does not match axis_lines grid ({gx.size}, {gy.size}, {gz.size}, 3)"
        )
    if not np.all(np.isfinite(b_arr)):
        raise ValueError("b_nodal contains non-finite values")

    validated_box = _validate_box(box, gx, gy, gz)
    validated_samples = _validate_samples(samples)

    faces, force_n = _integrate_box_faces(
        axis_lines, b_arr, validated_box, validated_samples, mu_at
    )
    force_z = force_n[2]

    if refine:
        samples_refined = (2 * validated_samples[0] - 1, 2 * validated_samples[1] - 1)
        _, force_refined_n = _integrate_box_faces(
            axis_lines, b_arr, validated_box, samples_refined, mu_at
        )
        quadrature_rel_delta = abs(force_z - force_refined_n[2]) / max(
            abs(force_refined_n[2]), 1e-30
        )
    else:
        samples_refined = validated_samples
        force_refined_n = force_n
        quadrature_rel_delta = 0.0

    if mu_at is None:
        mu_model = "mu0 in air (uniform)"
    else:
        mu_model = str(getattr(mu_at, "mu_model", "custom mu_at callable"))

    return ForceReport(
        force_n=force_n,
        force_z=force_z,
        faces=faces,
        box=validated_box,
        samples=validated_samples,
        samples_refined=samples_refined,
        force_refined_n=force_refined_n,
        quadrature_rel_delta=float(quadrature_rel_delta),
        mu_model=mu_model,
    )
