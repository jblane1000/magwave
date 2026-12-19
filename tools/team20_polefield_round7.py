#!/usr/bin/env python3
"""M7 Phase B3b round-7 TEAM 20 study runner and analyser.

Computes the sampling-converged exact plane reduction of the nodal ``Bz`` field
over the ``pole_mean_Bz`` rectangle on the round-6 pole-field mesh family (pole
region x/y element sizes scaled by ``scale``, ratio 0.8 per level from the
shipped 3.0 / 2.5 mm, fixed clearance policy, 3000 AT), alongside the previous
declared (9x5) and refined (17x9) sampled values, round-4 nodal force, and
round-5 coenergy/energy totals from the same converged solve.

1. ``level``: runs one nonlinear 3000 AT Elmer solve on the TEAM 20 assembly
   with only the pole region's x/y element sizes scaled by ``--scale``, with
   both ``Calculate Nodal Forces = Logical True`` and
   ``Separate Magnetic Energy = Logical True`` enabled on Solver 2.
2. ``analyse``: reads saved JSON record lists without running Docker, prints
   the mesh-family summary table, evaluates coarse-to-fine convergence of
   ``pole_exact_bz``, and reports sampled-sequence comparisons.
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
from collections.abc import Mapping, Sequence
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

import team20_force_round3 as round3  # noqa: E402
import team20_force_round4 as round4  # noqa: E402
import team20_force_round5 as round5  # noqa: E402
import team20_polefield_round6 as round6  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.elmer.engine import _AXIS_INDEX, ElmerEngine  # noqa: E402
from magwave.engines.elmer.force import BoxBounds  # noqa: E402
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

STUDY: str = "polefield7"
QUADRATURE_REL_BOUND: float = 1e-9
QUADRATURE_ORDERS: tuple[int, ...] = (1, 2, 3, 4)
EXACT_METHOD_DESC: str = (
    "Exact cell-wise integration of the trilinear nodal Bz interpolant over the "
    "pole_mean_Bz rectangle at z = 0.075 m (linear slice in z, exact bilinear "
    "integral per x/y grid cell), with Gauss-Legendre quadrature orders 1-4 "
    "verifying the reduction to 1e-9 relative."
)

BASE_EXCITATION_AT: float = round6.BASE_EXCITATION_AT
FAMILY_RATIO: float = round6.FAMILY_RATIO
FAMILY_SCALES: tuple[float, ...] = round6.FAMILY_SCALES
SHIPPED_POLE_X_MM: float = round6.SHIPPED_POLE_X_MM
SHIPPED_POLE_Y_MM: float = round6.SHIPPED_POLE_Y_MM
CLEARANCE_POLICY_DESC: str = round6.CLEARANCE_POLICY_DESC
REFINEMENT_DESC: str = round6.REFINEMENT_DESC
NODAL_METHOD_DESC: str = round6.NODAL_METHOD_DESC
ENERGY_METHOD_DESC: str = round6.ENERGY_METHOD_DESC

scale_pole_element_size = round6.scale_pole_element_size
decorate_study_sif = round6.decorate_study_sif

_DOMAIN_TOL: float = 1e-12
_OVERLAP_TOL: float = 1e-14


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _parse_axis_lines(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(axis_lines, Mapping):
        raw_axes: list[Any] = []
        for key in ("x", "y", "z"):
            if key not in axis_lines:
                raise ValueError(f"axis_lines is missing required axis {key!r}")
            raw_axes.append(axis_lines[key])
    elif (
        not isinstance(axis_lines, str | bytes)
        and isinstance(axis_lines, Sequence)
        and len(axis_lines) == 3
    ):
        raw_axes = list(axis_lines)
    else:
        raise ValueError("axis_lines must be a mapping with keys 'x', 'y', 'z' or a 3-sequence")

    arrays: list[np.ndarray] = []
    for name, raw in zip(("x", "y", "z"), raw_axes, strict=True):
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"axis_lines[{name!r}] must be numeric") from exc
        if arr.ndim != 1 or arr.size < 2:
            raise ValueError(
                f"axis_lines[{name!r}] must be a 1D sequence with at least 2 grid lines"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"axis_lines[{name!r}] contains non-finite values")
        if not np.all(np.diff(arr) > 0.0):
            raise ValueError(f"axis_lines[{name!r}] must be strictly increasing")
        arrays.append(arr)
    return (arrays[0], arrays[1], arrays[2])


def _overlapping_intervals(
    coords: np.ndarray,
    lo: float,
    hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices: list[int] = []
    spans: list[float] = []
    t_as: list[float] = []
    t_bs: list[float] = []
    for idx in range(coords.size - 1):
        c0 = float(coords[idx])
        c1 = float(coords[idx + 1])
        ov0 = max(c0, lo)
        ov1 = min(c1, hi)
        if ov1 <= ov0:
            continue
        dc = c1 - c0
        ta = max(0.0, min(1.0, (ov0 - c0) / dc))
        tb = max(0.0, min(1.0, (ov1 - c0) / dc))
        if tb - ta > _OVERLAP_TOL:
            indices.append(idx)
            spans.append(dc)
            t_as.append(ta)
            t_bs.append(tb)
    if not indices:
        raise ValueError(f"rectangle interval [{lo!r}, {hi!r}] overlaps no grid cells")
    return (
        np.asarray(indices, dtype=np.intp),
        np.asarray(spans, dtype=np.float64),
        np.asarray(t_as, dtype=np.float64),
        np.asarray(t_bs, dtype=np.float64),
    )


def exact_surface_mean(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    nodal_values: np.ndarray | Sequence[Any],
    *,
    axis: str,
    at: float,
    extent: Sequence[Sequence[float]],
    component: str,
    max_quad_order: int = 4,
) -> dict[str, Any]:
    """Compute the exact plane reduction of a trilinear nodal field over a rectangle.

    Slices the tensor-product nodal field linearly at ``at`` along ``axis``,
    integrates the resulting piecewise-bilinear patch exactly over the
    clipped cells overlapping ``extent``, and verifies the reduction with
    tensor-product Gauss-Legendre quadrature of orders ``1..max_quad_order``.
    """
    if not isinstance(axis, str) or axis not in _AXIS_INDEX:
        raise ValueError(f"axis must be one of {sorted(_AXIS_INDEX)}, got {axis!r}")
    if not isinstance(component, str) or component not in _AXIS_INDEX:
        raise ValueError(f"component must be one of {sorted(_AXIS_INDEX)}, got {component!r}")
    at_f = _require_finite_float(at, "at")
    if isinstance(max_quad_order, bool) or not isinstance(max_quad_order, int):
        raise ValueError(f"max_quad_order must be an int >= 2, got {max_quad_order!r}")
    if max_quad_order < 2:
        raise ValueError(f"max_quad_order must be >= 2, got {max_quad_order!r}")

    gx, gy, gz = _parse_axis_lines(axis_lines)
    axes_arrays = (gx, gy, gz)
    nx, ny, nz = gx.size, gy.size, gz.size

    try:
        raw_field = np.asarray(nodal_values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("nodal_values must be numeric") from exc
    if raw_field.shape == (nx * ny * nz, 3):
        field = raw_field.reshape((nx, ny, nz, 3))
    elif raw_field.shape == (nx, ny, nz, 3):
        field = raw_field
    else:
        raise ValueError(
            f"nodal_values must have shape ({nx * ny * nz}, 3) or ({nx}, {ny}, {nz}, 3), "
            f"got {raw_field.shape}"
        )
    if not np.all(np.isfinite(field)):
        raise ValueError("nodal_values contains non-finite values")

    if isinstance(extent, str | bytes) or not isinstance(extent, Sequence) or len(extent) != 2:
        raise ValueError(f"extent must be a 2-sequence of (lo, hi) pairs, got {extent!r}")
    bounds: list[tuple[float, float]] = []
    for pair_idx, pair in enumerate(extent):
        if isinstance(pair, str | bytes) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f"extent[{pair_idx}] must be a (lo, hi) pair, got {pair!r}")
        lo = _require_finite_float(pair[0], f"extent[{pair_idx}][0]")
        hi = _require_finite_float(pair[1], f"extent[{pair_idx}][1]")
        if hi <= lo:
            raise ValueError(f"extent[{pair_idx}] must satisfy lo < hi, got ({lo!r}, {hi!r})")
        bounds.append((lo, hi))
    (u0, u1), (v0, v1) = bounds

    ax_idx = _AXIS_INDEX[axis]
    comp_idx = _AXIS_INDEX[component]
    rem_axes = [idx for idx in (0, 1, 2) if idx != ax_idx]
    slice_coords = axes_arrays[ax_idx]
    u_coords = axes_arrays[rem_axes[0]]
    v_coords = axes_arrays[rem_axes[1]]

    if at_f < float(slice_coords[0]) - _DOMAIN_TOL or at_f > float(slice_coords[-1]) + _DOMAIN_TOL:
        raise ValueError(
            f"plane coordinate at={at_f!r} is outside grid {axis!r} domain "
            f"[{float(slice_coords[0])!r}, {float(slice_coords[-1])!r}]"
        )
    if u0 < float(u_coords[0]) - _DOMAIN_TOL or u1 > float(u_coords[-1]) + _DOMAIN_TOL:
        raise ValueError(
            f"extent[0]=({u0!r}, {u1!r}) is outside grid domain "
            f"[{float(u_coords[0])!r}, {float(u_coords[-1])!r}]"
        )
    if v0 < float(v_coords[0]) - _DOMAIN_TOL or v1 > float(v_coords[-1]) + _DOMAIN_TOL:
        raise ValueError(
            f"extent[1]=({v0!r}, {v1!r}) is outside grid domain "
            f"[{float(v_coords[0])!r}, {float(v_coords[-1])!r}]"
        )

    # Slice linearly along axis matching _trilinear_sample._bracket.
    s_idx = int(np.searchsorted(slice_coords, at_f, side="right")) - 1
    s_idx = max(0, min(s_idx, slice_coords.size - 2))
    span = float(slice_coords[s_idx + 1] - slice_coords[s_idx])
    frac = (at_f - float(slice_coords[s_idx])) / span if span > 0.0 else 0.0
    frac = max(0.0, min(1.0, frac))

    comp_field = field[:, :, :, comp_idx]
    # np.take along ax_idx preserves the remaining two axes in increasing order.
    plane_2d = (
        np.take(comp_field, s_idx, axis=ax_idx) * (1.0 - frac)
        + np.take(comp_field, s_idx + 1, axis=ax_idx) * frac
    )

    u_idx, du, ta, tb = _overlapping_intervals(u_coords, u0, u1)
    v_idx, dv, sa, sb = _overlapping_intervals(v_coords, v0, v1)
    n_cells = int(u_idx.size * v_idx.size)
    area = (u1 - u0) * (v1 - v0)

    f00 = plane_2d[np.ix_(u_idx, v_idx)]
    f10 = plane_2d[np.ix_(u_idx + 1, v_idx)]
    f01 = plane_2d[np.ix_(u_idx, v_idx + 1)]
    f11 = plane_2d[np.ix_(u_idx + 1, v_idx + 1)]

    dt = tb - ta
    ds = sb - sa
    ix0 = dt * (1.0 - 0.5 * (ta + tb))
    ix1 = dt * (0.5 * (ta + tb))
    iy0 = ds * (1.0 - 0.5 * (sa + sb))
    iy1 = ds * (0.5 * (sa + sb))

    cell_integrals = (du[:, None] * dv[None, :]) * (
        (ix0[:, None] * iy0[None, :]) * f00
        + (ix1[:, None] * iy0[None, :]) * f10
        + (ix0[:, None] * iy1[None, :]) * f01
        + (ix1[:, None] * iy1[None, :]) * f11
    )
    exact_mean = float(np.sum(cell_integrals) / area)

    quadrature_values: dict[int, float] = {}
    for order in range(1, max_quad_order + 1):
        xi, wi = np.polynomial.legendre.leggauss(order)
        # Map [-1, 1] -> [ta, tb] per u-cell and [sa, sb] per v-cell.
        t_nodes = 0.5 * (ta[:, None] + tb[:, None]) + 0.5 * dt[:, None] * xi[None, :]
        s_nodes = 0.5 * (sa[:, None] + sb[:, None]) + 0.5 * ds[:, None] * xi[None, :]
        wu = (0.5 * dt * du)[:, None] * wi[None, :]
        wv = (0.5 * ds * dv)[:, None] * wi[None, :]

        # Evaluate bilinear patch at (t_nodes[i, p], s_nodes[j, q]).
        # For each cell (i, j): sum_{p,q} wu[i,p] * wv[j,q] * B(t_{i,p}, s_{j,q}).
        wt0 = np.sum(wu * (1.0 - t_nodes), axis=1)
        wt1 = np.sum(wu * t_nodes, axis=1)
        ws0 = np.sum(wv * (1.0 - s_nodes), axis=1)
        ws1 = np.sum(wv * s_nodes, axis=1)
        q_integral = float(
            np.sum(
                (wt0[:, None] * ws0[None, :]) * f00
                + (wt1[:, None] * ws0[None, :]) * f10
                + (wt0[:, None] * ws1[None, :]) * f01
                + (wt1[:, None] * ws1[None, :]) * f11
            )
        )
        quadrature_values[order] = q_integral / area

    denom = max(abs(exact_mean), 1e-30)
    quad_max_rel_delta = max(
        abs(quadrature_values[n] - exact_mean) / denom for n in range(2, max_quad_order + 1)
    )
    if not math.isfinite(quad_max_rel_delta) or quad_max_rel_delta > QUADRATURE_REL_BOUND:
        raise ValueError(
            f"exact_surface_mean quadrature failed to converge: "
            f"max_rel_delta={quad_max_rel_delta:.3e} > bound={QUADRATURE_REL_BOUND:.3e}"
        )

    return {
        "value": exact_mean,
        "quadrature_values": quadrature_values,
        "quadrature_max_rel_delta": float(quad_max_rel_delta),
        "quadrature_bound": QUADRATURE_REL_BOUND,
        "n_cells": n_cells,
    }


def compute_pole_field_metrics(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray | Sequence[Any],
) -> dict[str, Any]:
    """Compute exact plane reduction and legacy sampled metrics for ``pole_mean_Bz``."""
    avg = next((item for item in case.averages if item.name == "pole_mean_Bz"), None)
    if avg is None:
        raise ValueError(f"{case.name}: missing 'pole_mean_Bz' surface average")

    b_arr = np.asarray(b_nodal, dtype=np.float64)
    exact = exact_surface_mean(
        axis_lines,
        b_arr,
        axis=avg.axis,
        at=avg.at,
        extent=avg.extent,
        component=avg.component,
        max_quad_order=max(QUADRATURE_ORDERS),
    )

    if isinstance(axis_lines, Mapping):
        sampled_axes: Mapping[str, Sequence[float]] = axis_lines
    else:
        sampled_axes = {"x": axis_lines[0], "y": axis_lines[1], "z": axis_lines[2]}

    pole_mean_bz, pole_mean_bz_refined, pole_mean_bz_rel_delta = round4._compute_pole_mean_bz(
        case, sampled_axes, b_arr
    )

    exact_val = float(exact["value"])
    denom = max(abs(exact_val), 1e-30)
    vs_sampled = abs(exact_val - pole_mean_bz) / denom
    vs_refined = abs(exact_val - pole_mean_bz_refined) / denom
    quad_vals = [float(exact["quadrature_values"][n]) for n in QUADRATURE_ORDERS]

    return {
        "pole_mean_bz": float(pole_mean_bz),
        "pole_mean_bz_refined": float(pole_mean_bz_refined),
        "pole_mean_bz_rel_delta": float(pole_mean_bz_rel_delta),
        "pole_exact_bz": exact_val,
        "pole_exact_quadrature_orders": list(QUADRATURE_ORDERS),
        "pole_exact_quadrature_values": quad_vals,
        "pole_exact_quadrature_max_rel_delta": float(exact["quadrature_max_rel_delta"]),
        "pole_exact_quadrature_bound": float(exact["quadrature_bound"]),
        "pole_exact_vs_sampled_rel_delta": float(vs_sampled),
        "pole_exact_vs_refined_rel_delta": float(vs_refined),
        "exact_method": EXACT_METHOD_DESC,
    }


def _fmt_opt_float(value: Any, fmt: str) -> str:
    if value is None:
        return "n/a"
    return format(float(value), fmt)


def _fmt_opt_int(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(int(value))


def _fmt_opt_pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100.0:.4f}"


def _fmt_pole_xy_mm(record: Mapping[str, Any]) -> str:
    pole_es = record.get("pole_element_size_m")
    if isinstance(pole_es, Sequence) and not isinstance(pole_es, str | bytes) and len(pole_es) >= 2:
        return f"{float(pole_es[0]) * 1000.0:.6g} / {float(pole_es[1]) * 1000.0:.6g}"
    return "n/a"


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for a round-7 pole-field study record."""
    study = str(record.get("study", "unknown"))
    tag = str(record["tag"])
    level_str = _fmt_opt_int(record.get("level"))
    scale_val = record.get("scale")
    scale_str = f"{float(scale_val):.6g}" if scale_val is not None else "n/a"

    pole_es = record.get("pole_element_size_m")
    if isinstance(pole_es, Sequence) and not isinstance(pole_es, str | bytes) and len(pole_es) == 3:
        pole_es_str = (
            f"{float(pole_es[0]) * 1000.0:.6g} / {float(pole_es[1]) * 1000.0:.6g} mm "
            f"(z = {float(pole_es[2]) * 1000.0:.6g} mm)"
        )
    else:
        pole_es_str = "n/a"

    lines = [
        f"=== TEAM 20 Round-7 Study [{study}]: {tag} ===",
        f"  level                           : {level_str}",
        f"  scale                           : {scale_str}",
        f"  pole_element_size               : {pole_es_str}",
    ]
    if record.get("excitation_at") is not None:
        lines.append(f"  excitation_at                   : {float(record['excitation_at']):g} AT")

    elements_str = _fmt_opt_int(record.get("elements"))
    nodes_str = _fmt_opt_int(record.get("nodes"))
    axial_str = _fmt_opt_int(record.get("pole_axial_cells"))
    lines.append(
        f"  mesh                            : {elements_str} hexes, {nodes_str} nodes "
        f"(cell range {round4._cell_range_mm_str(record)} mm, pole_axial_cells={axial_str})"
    )
    wall_raw = record.get("wall_time_s")
    lines.append(
        f"  wall_time_s                     : "
        f"{f'{float(wall_raw):.2f} s' if wall_raw is not None else 'n/a'}"
    )

    conv_val = record.get("converged", "n/a")
    iters_str = _fmt_opt_int(record.get("iterations"))
    res_raw = record.get("final_relative_residual")
    res_str = f"{float(res_raw):.3e}" if res_raw is not None else "n/a"
    lines.append(
        f"  convergence                     : converged={conv_val} iterations={iters_str} "
        f"final_relative_residual={res_str}"
    )
    lines.append(
        f"  max_iterations                  : {_fmt_opt_int(record.get('max_iterations'))}"
    )

    exact_raw = record.get("pole_exact_bz")
    exact_str = f"{float(exact_raw):+.6f} T" if exact_raw is not None else "n/a"
    q_max_raw = record.get("pole_exact_quadrature_max_rel_delta")
    q_max_str = f"{float(q_max_raw):.3e}" if q_max_raw is not None else "n/a"
    q_bound_raw = record.get("pole_exact_quadrature_bound")
    q_bound_str = f"{float(q_bound_raw):.3e}" if q_bound_raw is not None else "n/a"
    lines.append(
        f"  pole_exact_bz                   : {exact_str} "
        f"(quad_max_rel_delta={q_max_str}, bound={q_bound_str})"
    )

    q_orders = record.get("pole_exact_quadrature_orders")
    q_values = record.get("pole_exact_quadrature_values")
    if (
        isinstance(q_orders, Sequence)
        and not isinstance(q_orders, str | bytes)
        and isinstance(q_values, Sequence)
        and not isinstance(q_values, str | bytes)
        and len(q_orders) == len(q_values)
        and q_orders
    ):
        q_pairs = ", ".join(
            f"n={int(o)}: {float(v):+.6f} T" for o, v in zip(q_orders, q_values, strict=True)
        )
        lines.append(f"  pole_exact_quadrature           : {q_pairs}")
    else:
        lines.append("  pole_exact_quadrature           : n/a")

    bz_raw = record.get("pole_mean_bz")
    bz_ref_raw = record.get("pole_mean_bz_refined")
    bz_delta_raw = record.get("pole_mean_bz_rel_delta")
    bz_str = f"{float(bz_raw):+.6f} T" if bz_raw is not None else "n/a"
    bz_ref_str = f"{float(bz_ref_raw):+.6f} T" if bz_ref_raw is not None else "n/a"
    bz_delta_str = f"{float(bz_delta_raw) * 100.0:.4f}%" if bz_delta_raw is not None else "n/a"
    lines.append(
        f"  pole_mean_Bz                    : {bz_str} "
        f"(refined={bz_ref_str}, rel_delta={bz_delta_str})"
    )

    vs_samp_raw = record.get("pole_exact_vs_sampled_rel_delta")
    vs_ref_raw = record.get("pole_exact_vs_refined_rel_delta")
    vs_samp_str = f"{float(vs_samp_raw) * 100.0:.4f}%" if vs_samp_raw is not None else "n/a"
    vs_ref_str = f"{float(vs_ref_raw) * 100.0:.4f}%" if vs_ref_raw is not None else "n/a"
    lines.append(
        f"  exact_vs_sampled                : sampled_9x5={vs_samp_str}, refined_17x9={vs_ref_str}"
    )

    elmer_fz_raw = record.get("elmer_nodal_force_z")
    elmer_fz_str = f"{float(elmer_fz_raw):+.6f} N" if elmer_fz_raw is not None else "n/a"
    elmer_vec = record.get("elmer_nodal_force_n")
    if (
        isinstance(elmer_vec, Sequence)
        and not isinstance(elmer_vec, str | bytes)
        and len(elmer_vec) == 3
    ):
        fx, fy, fz = (float(v) for v in elmer_vec)
        lines.append(
            f"  elmer_nodal_force               : {elmer_fz_str} ([{fx:+.6f}, {fy:+.6f}, {fz:+.6f}] N)"
        )
    else:
        lines.append(f"  elmer_nodal_force               : {elmer_fz_str}")

    vtu_fz_raw = record.get("vtu_nodal_force_sum_z")
    vtu_fz_str = f"{float(vtu_fz_raw):+.6f} N" if vtu_fz_raw is not None else "n/a"
    vtu_vec = record.get("vtu_nodal_force_sum_n")
    if isinstance(vtu_vec, Sequence) and not isinstance(vtu_vec, str | bytes) and len(vtu_vec) == 3:
        vx, vy, vz = (float(v) for v in vtu_vec)
        lines.append(
            f"  vtu_nodal_force_sum             : {vtu_fz_str} ([{vx:+.6f}, {vy:+.6f}, {vz:+.6f}] N)"
        )
    else:
        lines.append(f"  vtu_nodal_force_sum             : {vtu_fz_str}")

    lines.append(
        f"  Magnetic Field Energy           : "
        f"{_fmt_opt_float(record.get('magnetic_field_energy_j'), '.6E')} J"
    )
    lines.append(
        f"  Magnetic Coenergy               : "
        f"{_fmt_opt_float(record.get('magnetic_coenergy_j'), '.6E')} J"
    )
    lines.append(
        f"  Electric Field Energy           : "
        f"{_fmt_opt_float(record.get('electric_field_energy_j'), '.6E')} J"
    )
    if "refinement" in record:
        lines.append(f"  refinement                      : {record['refinement']}")
    if "clearance_policy" in record:
        lines.append(f"  clearance_policy                : {record['clearance_policy']}")
    if "exact_method" in record:
        lines.append(f"  exact_method                    : {record['exact_method']}")
    if "energy_method" in record:
        lines.append(f"  energy_method                   : {record['energy_method']}")
    if "nodal_method" in record:
        lines.append(f"  nodal_method                    : {record['nodal_method']}")
    return "\n".join(lines)


def _format_sampled_sequence_lines(
    label: str,
    conv_records: Sequence[Mapping[str, Any]],
    hs: Sequence[float],
    field_key: str,
) -> list[str]:
    out = [f"{label} (comparison only, no Richardson):"]
    if any(rec.get(field_key) is None for rec in conv_records):
        out.append("  n/a (missing value on one or more records)")
        return out

    vs = [float(rec[field_key]) for rec in conv_records]
    if len(vs) >= 2:
        for idx in range(len(vs) - 1):
            d_i = vs[idx + 1] - vs[idx]
            r_i = hs[idx] / hs[idx + 1]
            out.append(
                f"  d_{idx} ({hs[idx] * 1000.0:.6g} -> {hs[idx + 1] * 1000.0:.6g} mm, "
                f"r={r_i:.6f}): {d_i:+.6f} T"
            )
    spread_t = max(vs) - min(vs)
    denom_abs = max(abs(vs[-1]), 1e-30)
    spread_pct = spread_t / denom_abs * 100.0
    out.append(f"  Observed field spread: {spread_t:.6f} T ({spread_pct:.4f}% of |v_finest|)")
    return out


def analyse_family(records: Sequence[Mapping[str, Any]]) -> str:
    """Analyse saved round-7 pole-field mesh family records without running Docker."""
    filtered = round4._filter_study_records(records, STUDY)
    if not filtered:
        return "POLE-FIELD ROUND-7 FAMILY: no polefield7 records found"

    ordered = sorted(
        filtered,
        key=lambda rec: (
            -round6._pole_hx_m(rec),
            -float(rec.get("scale", 0.0)),
            str(rec.get("tag", "")),
        ),
    )

    lines = [
        "## Pole-field round-7 mesh family study (exact plane reduction, 3000 AT)",
        (
            "| tag | level | scale | pole x/y (mm) | hexes | nodes | cell range (mm) | "
            "pole_axial_cells | iterations | final residual | wall (s) | pole_exact_bz (T) | "
            "quad_max_rel_delta | pole_mean_bz (T) | pole_mean_bz_refined (T) | "
            "pole_mean_bz_rel_delta (%) | pole_exact_vs_sampled_rel_delta (%) | "
            "pole_exact_vs_refined_rel_delta (%) | elmer_nodal_force_z (N) | "
            "vtu_nodal_force_sum_z (N) | magnetic_field_energy_j (J) | magnetic_coenergy_j (J) |"
        ),
        (
            "| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        ),
    ]

    for rec in ordered:
        scale_val = rec.get("scale")
        scale_str = f"{float(scale_val):.6g}" if scale_val is not None else "n/a"
        res_raw = rec.get("final_relative_residual")
        res_str = f"{float(res_raw):.3e}" if res_raw is not None else "n/a"
        lines.append(
            f"| {rec.get('tag', 'n/a')} | {_fmt_opt_int(rec.get('level'))} | {scale_str} | "
            f"{_fmt_pole_xy_mm(rec)} | {_fmt_opt_int(rec.get('elements'))} | "
            f"{_fmt_opt_int(rec.get('nodes'))} | {round4._cell_range_mm_str(rec)} | "
            f"{_fmt_opt_int(rec.get('pole_axial_cells'))} | {_fmt_opt_int(rec.get('iterations'))} | "
            f"{res_str} | {_fmt_opt_float(rec.get('wall_time_s'), '.2f')} | "
            f"{_fmt_opt_float(rec.get('pole_exact_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('pole_exact_quadrature_max_rel_delta'), '.3e')} | "
            f"{_fmt_opt_float(rec.get('pole_mean_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('pole_mean_bz_refined'), '+.6f')} | "
            f"{_fmt_opt_pct(rec.get('pole_mean_bz_rel_delta'))} | "
            f"{_fmt_opt_pct(rec.get('pole_exact_vs_sampled_rel_delta'))} | "
            f"{_fmt_opt_pct(rec.get('pole_exact_vs_refined_rel_delta'))} | "
            f"{_fmt_opt_float(rec.get('elmer_nodal_force_z'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('vtu_nodal_force_sum_z'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('magnetic_field_energy_j'), '.6E')} | "
            f"{_fmt_opt_float(rec.get('magnetic_coenergy_j'), '.6E')} |"
        )

    # Deduplicate by unique scale (keep lowest level, tie-break by last tag) for convergence.
    buckets: dict[float, list[Mapping[str, Any]]] = {}
    for rec in ordered:
        scale_key = round(float(rec["scale"]), 12)
        buckets.setdefault(scale_key, []).append(rec)

    duplicate_notes: list[str] = []
    conv_records: list[Mapping[str, Any]] = []
    for scale_key in sorted(buckets, reverse=True):
        bucket = buckets[scale_key]
        if len(bucket) == 1:
            conv_records.append(bucket[0])
        else:
            chosen = max(
                bucket,
                key=lambda r: (
                    -int(r["level"]) if r.get("level") is not None else -(10**9),
                    str(r.get("tag", "")),
                ),
            )
            conv_records.append(chosen)
            all_tags = ", ".join(str(r.get("tag", "n/a")) for r in bucket)
            duplicate_notes.append(
                f"Duplicate scale {scale_key:g} ({all_tags}): using {chosen.get('tag', 'n/a')} "
                "for convergence sequence (lowest level, then last tag)."
            )

    conv_records.sort(
        key=lambda r: (-round6._pole_hx_m(r), -float(r["scale"]), str(r.get("tag", "")))
    )

    lines.append("")
    lines.append("### Convergence analysis (pole_exact_bz, coarse to fine)")
    lines.extend(duplicate_notes)

    hs = [round6._pole_hx_m(rec) for rec in conv_records]
    vs = [float(rec["pole_exact_bz"]) for rec in conv_records]
    n_levels = len(conv_records)

    diffs: list[float] = []
    ratios: list[float] = []
    if n_levels >= 2:
        lines.append("Successive differences (fine minus coarse):")
        for idx in range(n_levels - 1):
            d_i = vs[idx + 1] - vs[idx]
            r_i = hs[idx] / hs[idx + 1]
            diffs.append(d_i)
            ratios.append(r_i)
            lines.append(
                f"  d_{idx} ({hs[idx] * 1000.0:.6g} -> {hs[idx + 1] * 1000.0:.6g} mm, "
                f"r={r_i:.6f}): {d_i:+.6f} T"
            )

    spread_t = max(vs) - min(vs)
    v_finest = vs[-1]
    denom_abs = max(abs(v_finest), 1e-30)
    spread_pct = spread_t / denom_abs * 100.0
    lines.append(f"Observed field spread: {spread_t:.6f} T ({spread_pct:.4f}% of |v_finest|)")

    if n_levels < 3:
        lines.append("Observed order needs at least three levels.")
    else:
        same_sign = all(d > 0.0 for d in diffs) or all(d < 0.0 for d in diffs)
        contracts = abs(diffs[-1]) < abs(diffs[-2])
        r_fine = ratios[-1]

        if same_sign and contracts and r_fine > 1.0:
            d_prev = diffs[-2]
            d_last = diffs[-1]
            order_p = math.log(abs(d_prev) / abs(d_last)) / math.log(r_fine)
            denom = r_fine**order_p - 1.0
            # d_{n-1} = v_finest - v_{n-2} (fine minus coarse), so v_extrap = v_finest + d_{n-1} / (r^p - 1).
            v_extrap = v_finest + d_last / denom
            corr_t = v_finest - v_extrap
            corr_pct = abs(corr_t) / denom_abs * 100.0
            gci_pct = 1.25 * abs(corr_t) / denom_abs * 100.0

            lines.append(f"Observed order p = {order_p:.6f} (spacing ratio r = {r_fine:.6f})")
            lines.append(
                f"Richardson estimate v_extrap = {v_extrap:+.6f} T "
                "[formula: v_extrap = v_finest + d_{n-1} / (r^p - 1), where d_{n-1} = v_finest - v_{n-2}]"
            )
            lines.append(
                f"Extrapolation correction (v_finest - v_extrap): {corr_t:+.6f} T "
                f"({corr_pct:.4f}% of |v_finest|)"
            )
            lines.append(f"Relative GCI = {gci_pct:.4f}%")
        else:
            if any(a * b < 0.0 for a, b in zip(diffs, diffs[1:], strict=False)):
                reason = "the signs alternate"
            elif not same_sign:
                reason = "a successive difference is zero"
            elif not contracts:
                reason = "magnitudes do not contract"
            else:
                reason = f"spacing ratio r={r_fine:.6f} <= 1"
            lines.append(f"no observed order ({reason})")

    lines.append("")
    lines.append("### Sampled-sequence comparison")
    lines.extend(
        _format_sampled_sequence_lines("pole_mean_bz (9x5)", conv_records, hs, "pole_mean_bz")
    )
    lines.extend(
        _format_sampled_sequence_lines(
            "pole_mean_bz_refined (17x9)", conv_records, hs, "pole_mean_bz_refined"
        )
    )
    return "\n".join(lines)


def run_level(
    *,
    tag: str,
    scale: float,
    out_path: Path,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> int:
    """Run one 3000 AT solve on the pole-field mesh family at the given ``scale``."""
    try:
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")
        base_case = Case.from_json(round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))
        case = scale_pole_element_size(base_case, scale)
        scale_f = float(scale)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    assert case.assembly is not None
    pole_reg = next(reg for reg in case.assembly.regions if reg.name == "pole")
    assert isinstance(pole_reg.element_size, tuple)
    pole_es_list = [
        float(pole_reg.element_size[0]),
        float(pole_reg.element_size[1]),
        float(pole_reg.element_size[2]),
    ]
    px0, px1, py0, py1, pz0, pz1 = pole_reg.boxes[0]
    pole_box: BoxBounds = ((px0, px1), (py0, py1), (pz0, pz1))

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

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

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-polefield7-") as tmp:
        workdir = Path(tmp)
        os.chmod(workdir, 0o777)  # noqa: S103
        mesh_dir = workdir / "mesh"
        mesh_dir.mkdir()
        os.chmod(mesh_dir, 0o777)  # noqa: S103

        mesh_info, sif_text, _kind = engine._prepare_assembly(case, mesh_dir)
        study_sif = decorate_study_sif(sif_text)
        (workdir / "case.sif").write_text(study_sif, encoding="utf-8")

        script = (
            "trap 'rm -f /w/mesh/*.vtu; chmod 666 /w/solve.log /w/result.vtu 2>/dev/null' EXIT && "
            "cd /w && "
            "ElmerSolver case.sif > solve.log 2>&1 && "
            "cp /w/mesh/result_t0001.vtu /w/result.vtu && "
            "echo SOLVED"
        )
        docker_cmd = [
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
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=7200,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print("ERROR: ElmerSolver timed out after 7200 s", file=sys.stderr)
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
        nl_converged, nl_iters, nl_final_res, _nl_history = nonlinear_convergence_from_log(
            log_text,
            tol=1e-5,
            max_iterations=max_iterations,
        )
        if not nl_converged:
            print(
                "ERROR: Elmer nonlinear solver did not converge "
                f"(iterations={nl_iters}, final_relative_residual={nl_final_res:.6e})",
                file=sys.stderr,
            )
            return 1

        vtu_path = workdir / "result.vtu"
        if "SOLVED" not in proc.stdout or not vtu_path.exists():
            tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
            print(f"ERROR: ElmerSolver failed: {_one_line(tail)}", file=sys.stderr)
            return 1

        solver_version = solver_version_from_log(log_text) or "unknown"
        try:
            elmer_nodal_force = round4.parse_reduced_force(log_text, component_name="pole")
            electric_energy_j, magnetic_energy_j, magnetic_coenergy_j = round5.parse_energy_values(
                log_text
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        points, vectors = read_nodal_vectors(vtu_path)
        for required_array in ("magnetic flux density", "nodal force"):
            if required_array not in vectors:
                print(
                    f"ERROR: VTU result missing {required_array!r} vector array "
                    f"(found {sorted(vectors)})",
                    file=sys.stderr,
                )
                return 1

    b_nodal = vectors["magnetic flux density"]
    nodal_force = vectors["nodal force"]

    try:
        pole_metrics = compute_pole_field_metrics(case, mesh_info["axis_lines"], b_nodal)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    vtu_nodal_sum = round4.sum_nodal_force_over_box(points, nodal_force, pole_box)
    mesh_stats = round3.measure_mesh_stats(mesh_info)

    record: dict[str, Any] = {
        "study": STUDY,
        "tag": tag,
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "level": round6._family_level(scale_f),
        "scale": scale_f,
        "pole_element_size_m": pole_es_list,
        "refinement": REFINEMENT_DESC,
        "clearance_policy": CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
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
        "image_digest": str(digest),
        "solver_version": str(solver_version),
        **pole_metrics,
    }
    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def run_analyse(*, kind: str, out_path: Path) -> int:
    """Read saved round-7 JSON records and print the requested analysis."""
    del kind
    try:
        records = round3._load_records(out_path)
        print(analyse_family(records))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-7 TEAM 20 studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_level = subparsers.add_parser(
        "level",
        help="run one 3000 AT solve on the pole-field mesh family at a given x/y scale",
    )
    p_level.add_argument("--tag", required=True, help="record tag")
    p_level.add_argument(
        "--scale",
        required=True,
        type=float,
        help="positive scale factor applied to pole region x and y element sizes",
    )
    p_level.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_level.add_argument(
        "--max-iterations",
        type=int,
        default=40,
        metavar="INT",
        help="maximum nonlinear solver iterations (default: 40)",
    )
    p_level.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_level.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved round-7 JSON records without running Docker",
    )
    p_analyse.add_argument(
        "--kind",
        required=True,
        choices=(STUDY,),
        help="study kind to analyse",
    )
    p_analyse.add_argument("--out", required=True, type=Path, help="JSON record list path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-7 TEAM 20 study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "level":
        return run_level(
            tag=args.tag,
            scale=args.scale,
            out_path=args.out,
            image=args.image,
            allow_pull=args.allow_pull,
            max_iterations=args.max_iterations,
        )
    if args.command == "analyse":
        return run_analyse(kind=args.kind, out_path=args.out)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
