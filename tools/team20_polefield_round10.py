#!/usr/bin/env python3
"""M7 Phase B3b round-10 TEAM 20 study runner and analyser.

Measures the joint pole x/y by pole+coil z resolution factorial under the
round-7 exact plane reduction of the nodal ``Bz`` field over the
``pole_mean_Bz`` rectangle by composing the round-6 helper (pole region x/y
element sizes scaled by ``scale_xy`` from the shipped 3.0 / 2.5 mm) and the
round-9 helper (pole plus four coil regions' z element sizes scaled together
by ``scale_z`` from the shipped 6.0 mm pole / 4.0 mm coil), with coil x/y held
at 4.0 / 4.0 mm, fixed clearance policy, and 3000 AT, alongside the previous
declared (9x5) and refined (17x9) sampled values, round-4 nodal force, and
round-5 coenergy/energy totals from the same converged solve.

1. ``level``: validates ``--scale-xy``, ``--scale-z``, and ``--max-iterations``,
   runs a pre-Docker unchanged-mesh guard (refusing non-1.0 scales when the
   scaled case yields axis lines identical to the shipped case unless
   ``--allow-unchanged-mesh`` is set), and runs one nonlinear 3000 AT Elmer
   solve on the TEAM 20 assembly with both
   ``Calculate Nodal Forces = Logical True`` and
   ``Separate Magnetic Energy = Logical True`` enabled on Solver 2.
2. ``analyse``: reads saved JSON record lists without running Docker, prints
   the factorial summary table, evaluates coarse-to-fine convergence of
   ``pole_exact_bz`` on the joint ladder with geometric-mean pole spacing
   ``h = (hx * hy * hz) ** (1/3)``, reports sampled-sequence comparisons, and
   prints the single-level 2x2 factorial decomposition at the 0.64 spacing
   level.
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
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
import team20_polefield_round7 as round7  # noqa: E402
import team20_polefield_round9 as round9  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.base import EngineError  # noqa: E402
from magwave.engines.elmer.engine import ElmerEngine  # noqa: E402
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

STUDY: str = "polefield10"
FAMILY_RATIO: float = 0.8
FAMILY_SCALES: tuple[float, ...] = (1.0, 0.8, 0.64, 0.512)
CROSS_LEVEL: float = 0.64
SHIPPED_POLE_X_MM: float = round6.SHIPPED_POLE_X_MM
SHIPPED_POLE_Y_MM: float = round6.SHIPPED_POLE_Y_MM
SHIPPED_POLE_Z_MM: float = round9.SHIPPED_POLE_Z_MM
SHIPPED_COIL_Z_MM: float = round9.SHIPPED_COIL_Z_MM
COIL_REGION_NAMES: tuple[str, ...] = round9.COIL_REGION_NAMES

BASE_EXCITATION_AT: float = round6.BASE_EXCITATION_AT
CLEARANCE_POLICY_DESC: str = round6.CLEARANCE_POLICY_DESC
REFINEMENT_DESC: str = (
    "Pole region x/y element sizes scaled by scale_xy from the shipped 3.0 / 2.5 mm "
    "and pole plus four coil regions z element sizes scaled together by scale_z from "
    "the shipped 6.0 mm pole / 4.0 mm coil; coil x/y (4.0 / 4.0 mm), box geometry, "
    "other regions, and clearance policy unchanged."
)
NODAL_METHOD_DESC: str = round6.NODAL_METHOD_DESC
ENERGY_METHOD_DESC: str = round6.ENERGY_METHOD_DESC
QUADRATURE_REL_BOUND: float = round7.QUADRATURE_REL_BOUND
QUADRATURE_ORDERS: tuple[int, ...] = round7.QUADRATURE_ORDERS
EXACT_METHOD_DESC: str = round7.EXACT_METHOD_DESC

exact_surface_mean = round7.exact_surface_mean
compute_pole_field_metrics = round7.compute_pole_field_metrics
decorate_study_sif = round6.decorate_study_sif
_require_finite_positive = round6._require_finite_positive

_AXIS_TOL: float = 1e-12
_SCALE_TOL: float = 1e-9


def _joint_level(scale_xy: float, scale_z: float) -> int:
    if abs(scale_xy - scale_z) > _SCALE_TOL:
        return -1
    for idx, fam_scale in enumerate(FAMILY_SCALES):
        if abs(scale_xy - fam_scale) <= _SCALE_TOL and abs(scale_z - fam_scale) <= _SCALE_TOL:
            return idx
    return -1


def scale_polefield_element_sizes(
    case: Case,
    scale_xy: float = 1.0,
    scale_z: float = 1.0,
) -> Case:
    """Return a copy of ``case`` with pole x/y and pole+coil z element sizes scaled."""
    s_xy = _require_finite_positive(scale_xy, "scale_xy")
    s_z = _require_finite_positive(scale_z, "scale_z")
    return round9.scale_pole_and_coil_z_element_size(
        round6.scale_pole_element_size(case, s_xy),
        s_z,
    )


def mesh_unchanged_from_shipped(base_case: Case, case: Case, engine: ElmerEngine) -> bool:
    """Return True when ``case`` produces the same tensor-grid axis lines as ``base_case``."""
    base_lines = round9.mesh_axis_lines(base_case, engine)
    scaled_lines = round9.mesh_axis_lines(case, engine)
    for axis in ("x", "y", "z"):
        a = base_lines[axis]
        b = scaled_lines[axis]
        if len(a) != len(b):
            return False
        if any(abs(x - y) > _AXIS_TOL for x, y in zip(a, b, strict=True)):
            return False
    return True


def _combined_pole_h_m(record: Mapping[str, Any]) -> float:
    tag = record.get("tag")
    pole_es = record.get("pole_element_size_m")
    if isinstance(pole_es, Sequence) and not isinstance(pole_es, str | bytes) and len(pole_es) == 3:
        hx = _require_finite_positive(pole_es[0], f"record[{tag!r}].pole_element_size_m[0]")
        hy = _require_finite_positive(pole_es[1], f"record[{tag!r}].pole_element_size_m[1]")
        hz = _require_finite_positive(pole_es[2], f"record[{tag!r}].pole_element_size_m[2]")
        return (hx * hy * hz) ** (1.0 / 3.0)
    raise ValueError(f"record[{tag!r}] is missing a 3-element pole_element_size_m")


def _refined_bz(rec: Mapping[str, Any]) -> Any:
    val = rec.get("pole_mean_bz_refined")
    if val is not None:
        return val
    return rec.get("pole_refined_bz")


def _exact_vs_refined(rec: Mapping[str, Any]) -> Any:
    val = rec.get("pole_exact_vs_refined_rel_delta")
    if val is not None:
        return val
    exact = rec.get("pole_exact_bz")
    refined = _refined_bz(rec)
    if exact is not None and refined is not None:
        exact_f = float(exact)
        return abs(exact_f - float(refined)) / max(abs(exact_f), 1e-30)
    return None


def _coil_xyz_m(record: Mapping[str, Any]) -> tuple[float, float, float] | None:
    coil_map = record.get("coil_element_size_m")
    if not isinstance(coil_map, Mapping):
        return None
    for name in COIL_REGION_NAMES:
        es = coil_map.get(name)
        if isinstance(es, Sequence) and not isinstance(es, str | bytes) and len(es) == 3:
            if any(isinstance(v, bool) or not isinstance(v, int | float) for v in es):
                continue
            vals = (float(es[0]), float(es[1]), float(es[2]))
            if all(math.isfinite(v) for v in vals):
                return vals
    return None


def _fmt_pole_xyz_mm(record: Mapping[str, Any]) -> str:
    pole_es = record.get("pole_element_size_m")
    if isinstance(pole_es, Sequence) and not isinstance(pole_es, str | bytes) and len(pole_es) == 3:
        return (
            f"{float(pole_es[0]) * 1000.0:.6g} / "
            f"{float(pole_es[1]) * 1000.0:.6g} / "
            f"{float(pole_es[2]) * 1000.0:.6g}"
        )
    return "n/a"


def _fmt_coil_xyz_mm(record: Mapping[str, Any]) -> str:
    coil_xyz = _coil_xyz_m(record)
    if coil_xyz is None:
        return "n/a"
    return f"{coil_xyz[0] * 1000.0:.6g} / {coil_xyz[1] * 1000.0:.6g} / {coil_xyz[2] * 1000.0:.6g}"


def _fmt_opt_scale(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "n/a"
    val = float(value)
    return f"{val:.6g}" if math.isfinite(val) else "n/a"


def _choose_representative(bucket: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    return max(
        bucket,
        key=lambda r: (
            -int(r["level"]) if r.get("level") is not None else -(10**9),
            str(r.get("tag", "")),
        ),
    )


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for a round-10 pole-field study record."""
    study = str(record.get("study", "unknown"))
    tag = str(record.get("tag", "n/a"))
    level_str = round7._fmt_opt_int(record.get("level"))
    scale_xy_str = _fmt_opt_scale(record.get("scale_xy"))
    scale_z_str = _fmt_opt_scale(record.get("scale_z"))

    pole_xyz = _fmt_pole_xyz_mm(record)
    pole_es_str = f"{pole_xyz} mm" if pole_xyz != "n/a" else "n/a"
    coil_xyz = _fmt_coil_xyz_mm(record)
    coil_es_str = f"{coil_xyz} mm" if coil_xyz != "n/a" else "n/a"

    exc_raw = record.get("excitation_at")
    exc_str = f"{float(exc_raw):g} AT" if exc_raw is not None else "n/a"

    elements_str = round7._fmt_opt_int(record.get("elements"))
    nodes_str = round7._fmt_opt_int(record.get("nodes"))
    axial_str = round7._fmt_opt_int(record.get("pole_axial_cells"))
    wall_raw = record.get("wall_time_s")
    wall_str = f"{float(wall_raw):.2f} s" if wall_raw is not None else "n/a"

    conv_val = record.get("converged", "n/a")
    iters_str = round7._fmt_opt_int(record.get("iterations"))
    res_raw = record.get("final_relative_residual")
    res_str = f"{float(res_raw):.3e}" if res_raw is not None else "n/a"

    exact_raw = record.get("pole_exact_bz")
    exact_str = f"{float(exact_raw):+.6f} T" if exact_raw is not None else "n/a"
    q_max_raw = record.get("pole_exact_quadrature_max_rel_delta")
    q_max_str = f"{float(q_max_raw):.3e}" if q_max_raw is not None else "n/a"
    q_bound_raw = record.get("pole_exact_quadrature_bound")
    q_bound_str = f"{float(q_bound_raw):.3e}" if q_bound_raw is not None else "n/a"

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
    else:
        q_pairs = "n/a"

    bz_raw = record.get("pole_mean_bz")
    bz_ref_raw = _refined_bz(record)
    bz_delta_raw = record.get("pole_mean_bz_rel_delta")
    bz_str = f"{float(bz_raw):+.6f} T" if bz_raw is not None else "n/a"
    bz_ref_str = f"{float(bz_ref_raw):+.6f} T" if bz_ref_raw is not None else "n/a"
    bz_delta_str = f"{float(bz_delta_raw) * 100.0:.4f}%" if bz_delta_raw is not None else "n/a"

    vs_samp_raw = record.get("pole_exact_vs_sampled_rel_delta")
    vs_ref_raw = _exact_vs_refined(record)
    vs_samp_str = f"{float(vs_samp_raw) * 100.0:.4f}%" if vs_samp_raw is not None else "n/a"
    vs_ref_str = f"{float(vs_ref_raw) * 100.0:.4f}%" if vs_ref_raw is not None else "n/a"

    elmer_fz_raw = record.get("elmer_nodal_force_z")
    elmer_fz_str = f"{float(elmer_fz_raw):+.6f} N" if elmer_fz_raw is not None else "n/a"
    elmer_vec = record.get("elmer_nodal_force_n")
    if (
        isinstance(elmer_vec, Sequence)
        and not isinstance(elmer_vec, str | bytes)
        and len(elmer_vec) == 3
    ):
        fx, fy, fz = (float(v) for v in elmer_vec)
        elmer_line = f"{elmer_fz_str} ([{fx:+.6f}, {fy:+.6f}, {fz:+.6f}] N)"
    else:
        elmer_line = elmer_fz_str

    vtu_fz_raw = record.get("vtu_nodal_force_sum_z")
    vtu_fz_str = f"{float(vtu_fz_raw):+.6f} N" if vtu_fz_raw is not None else "n/a"
    vtu_vec = record.get("vtu_nodal_force_sum_n")
    if isinstance(vtu_vec, Sequence) and not isinstance(vtu_vec, str | bytes) and len(vtu_vec) == 3:
        vx, vy, vz = (float(v) for v in vtu_vec)
        vtu_line = f"{vtu_fz_str} ([{vx:+.6f}, {vy:+.6f}, {vz:+.6f}] N)"
    else:
        vtu_line = vtu_fz_str

    lines = [
        f"=== TEAM 20 Round-10 Study [{study}]: {tag} ===",
        f"  level                           : {level_str}",
        f"  scale_xy                        : {scale_xy_str}",
        f"  scale_z                         : {scale_z_str}",
        f"  pole_element_size               : x / y / z = {pole_es_str}",
        f"  coil_element_size               : x / y / z = {coil_es_str}",
        f"  excitation_at                   : {exc_str}",
        (
            f"  mesh                            : {elements_str} hexes, {nodes_str} nodes "
            f"(cell range {round4._cell_range_mm_str(record)} mm, pole_axial_cells={axial_str})"
        ),
        f"  wall_time_s                     : {wall_str}",
        (
            f"  convergence                     : converged={conv_val} iterations={iters_str} "
            f"final_relative_residual={res_str}"
        ),
        f"  max_iterations                  : {round7._fmt_opt_int(record.get('max_iterations'))}",
        (
            f"  pole_exact_bz                   : {exact_str} "
            f"(quad_max_rel_delta={q_max_str}, bound={q_bound_str})"
        ),
        f"  pole_exact_quadrature           : {q_pairs}",
        (
            f"  pole_mean_Bz                    : declared_9x5={bz_str}, refined_17x9={bz_ref_str} "
            f"(grid rel_delta={bz_delta_str})"
        ),
        f"  exact_vs_sampled                : sampled_9x5={vs_samp_str}, refined_17x9={vs_ref_str}",
        f"  elmer_nodal_force               : {elmer_line}",
        f"  vtu_nodal_force_sum             : {vtu_line}",
        (
            f"  Magnetic Field Energy           : "
            f"{round7._fmt_opt_float(record.get('magnetic_field_energy_j'), '.6E')} J"
        ),
        (
            f"  Magnetic Coenergy               : "
            f"{round7._fmt_opt_float(record.get('magnetic_coenergy_j'), '.6E')} J"
        ),
        (
            f"  Electric Field Energy           : "
            f"{round7._fmt_opt_float(record.get('electric_field_energy_j'), '.6E')} J"
        ),
        f"  mesh_unchanged_from_shipped     : {record.get('mesh_unchanged_from_shipped', 'n/a')}",
        f"  refinement                      : {record.get('refinement', 'n/a')}",
        f"  clearance_policy                : {record.get('clearance_policy', 'n/a')}",
        f"  exact_method                    : {record.get('exact_method', 'n/a')}",
        f"  energy_method                   : {record.get('energy_method', 'n/a')}",
        f"  nodal_method                    : {record.get('nodal_method', 'n/a')}",
    ]
    return "\n".join(lines)


def _sampled_lines(
    label: str,
    conv_records: Sequence[Mapping[str, Any]],
    hs: Sequence[float],
    getter: Callable[[Mapping[str, Any]], Any],
) -> list[str]:
    out = [f"{label} (comparison only, no Richardson):"]
    if not conv_records:
        out.append("  n/a (no joint-ladder records)")
        return out
    raw_vals = [getter(rec) for rec in conv_records]
    if any(val is None for val in raw_vals):
        out.append("  n/a (missing value on one or more records)")
        return out

    vs = [float(val) for val in raw_vals]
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


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _match_factorial_cell(
    records: Sequence[Mapping[str, Any]],
    target_xy: float,
    target_z: float,
) -> Mapping[str, Any] | None:
    matches: list[Mapping[str, Any]] = []
    for rec in records:
        s_xy = _finite_number(rec.get("scale_xy"))
        s_z = _finite_number(rec.get("scale_z"))
        if s_xy is None or s_z is None:
            continue
        if abs(s_xy - target_xy) <= _SCALE_TOL and abs(s_z - target_z) <= _SCALE_TOL:
            matches.append(rec)
    if not matches:
        return None
    return _choose_representative(matches)


def analyse_family(records: Sequence[Mapping[str, Any]]) -> str:
    """Analyse saved round-10 joint x/y by z factorial records without running Docker."""
    filtered = round4._filter_study_records(records, STUDY)
    if not filtered:
        return "POLE-FIELD ROUND-10 FACTORIAL: no polefield10 records found"

    ordered = sorted(
        filtered,
        key=lambda rec: (
            -_combined_pole_h_m(rec),
            str(rec.get("tag", "")),
        ),
    )

    lines = [
        "## Pole-field round-10 joint x/y by z factorial study (exact plane reduction, 3000 AT)",
        (
            "| tag | level | scale_xy | scale_z | pole x/y/z (mm) | coil x/y/z (mm) | hexes | "
            "nodes | cell range (mm) | pole_axial_cells | iterations | final residual | wall (s) | "
            "pole_exact_bz (T) | quad_max_rel_delta | pole_mean_bz (T, 9x5) | "
            "pole_mean_bz_refined (T, 17x9) | pole_mean_bz_rel_delta (%) | "
            "pole_exact_vs_sampled_rel_delta (%) | pole_exact_vs_refined_rel_delta (%) | "
            "elmer_nodal_force_z (N) | vtu_nodal_force_sum_z (N) | magnetic_field_energy_j (J) | "
            "magnetic_coenergy_j (J) |"
        ),
        (
            "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        ),
    ]

    for rec in ordered:
        res_raw = rec.get("final_relative_residual")
        res_str = f"{float(res_raw):.3e}" if res_raw is not None else "n/a"
        lines.append(
            f"| {rec.get('tag', 'n/a')} | {round7._fmt_opt_int(rec.get('level'))} | "
            f"{_fmt_opt_scale(rec.get('scale_xy'))} | {_fmt_opt_scale(rec.get('scale_z'))} | "
            f"{_fmt_pole_xyz_mm(rec)} | {_fmt_coil_xyz_mm(rec)} | "
            f"{round7._fmt_opt_int(rec.get('elements'))} | "
            f"{round7._fmt_opt_int(rec.get('nodes'))} | {round4._cell_range_mm_str(rec)} | "
            f"{round7._fmt_opt_int(rec.get('pole_axial_cells'))} | "
            f"{round7._fmt_opt_int(rec.get('iterations'))} | {res_str} | "
            f"{round7._fmt_opt_float(rec.get('wall_time_s'), '.2f')} | "
            f"{round7._fmt_opt_float(rec.get('pole_exact_bz'), '+.6f')} | "
            f"{round7._fmt_opt_float(rec.get('pole_exact_quadrature_max_rel_delta'), '.3e')} | "
            f"{round7._fmt_opt_float(rec.get('pole_mean_bz'), '+.6f')} | "
            f"{round7._fmt_opt_float(_refined_bz(rec), '+.6f')} | "
            f"{round7._fmt_opt_pct(rec.get('pole_mean_bz_rel_delta'))} | "
            f"{round7._fmt_opt_pct(rec.get('pole_exact_vs_sampled_rel_delta'))} | "
            f"{round7._fmt_opt_pct(_exact_vs_refined(rec))} | "
            f"{round7._fmt_opt_float(rec.get('elmer_nodal_force_z'), '+.6f')} | "
            f"{round7._fmt_opt_float(rec.get('vtu_nodal_force_sum_z'), '+.6f')} | "
            f"{round7._fmt_opt_float(rec.get('magnetic_field_energy_j'), '.6E')} | "
            f"{round7._fmt_opt_float(rec.get('magnetic_coenergy_j'), '.6E')} |"
        )

    # Select only joint-ladder records (scale_xy == scale_z on FAMILY_SCALES) for convergence.
    buckets: dict[tuple[float, float], list[Mapping[str, Any]]] = {}
    for rec in ordered:
        s_xy = _finite_number(rec.get("scale_xy"))
        s_z = _finite_number(rec.get("scale_z"))
        if s_xy is None or s_z is None:
            continue
        if _joint_level(s_xy, s_z) < 0:
            continue
        scale_key = (round(s_xy, 12), round(s_z, 12))
        buckets.setdefault(scale_key, []).append(rec)

    duplicate_notes: list[str] = []
    conv_records: list[Mapping[str, Any]] = []
    for scale_key in sorted(buckets, reverse=True):
        bucket = buckets[scale_key]
        if len(bucket) == 1:
            conv_records.append(bucket[0])
        else:
            chosen = _choose_representative(bucket)
            conv_records.append(chosen)
            all_tags = ", ".join(str(r.get("tag", "n/a")) for r in bucket)
            duplicate_notes.append(
                f"Duplicate scale_xy/scale_z ({scale_key[0]:g}, {scale_key[1]:g}) ({all_tags}): "
                f"using {chosen.get('tag', 'n/a')} for convergence sequence "
                "(lowest level, then last tag)."
            )

    conv_records.sort(key=lambda r: (-_combined_pole_h_m(r), str(r.get("tag", ""))))

    lines.append("")
    lines.append("### Joint-ladder convergence analysis (pole_exact_bz, coarse to fine)")
    lines.extend(duplicate_notes)

    hs = [_combined_pole_h_m(rec) for rec in conv_records]
    vs = [float(rec["pole_exact_bz"]) for rec in conv_records]
    n_levels = len(conv_records)

    if n_levels == 0:
        lines.append("No joint-ladder records found.")
    else:
        diffs: list[float] = []
        ratios: list[float] = []
        if n_levels >= 2:
            lines.append("Successive differences (fine minus coarse):")
            for idx in range(n_levels - 1):
                d_i = vs[idx + 1] - vs[idx]
                r_i = hs[idx] / hs[idx + 1]
                diffs.append(d_i)
                ratios.append(r_i)
                tag_i = conv_records[idx].get("tag", "n/a")
                tag_next = conv_records[idx + 1].get("tag", "n/a")
                lines.append(
                    f"  d_{idx} ({tag_i} -> {tag_next}, "
                    f"{hs[idx] * 1000.0:.6g} -> {hs[idx + 1] * 1000.0:.6g} mm, "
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
        _sampled_lines(
            "pole_mean_bz (declared 9x5)", conv_records, hs, lambda r: r.get("pole_mean_bz")
        )
    )
    lines.extend(_sampled_lines("pole_mean_bz_refined (17x9)", conv_records, hs, _refined_bz))

    lines.append("")
    lines.append(
        "### Factorial decomposition at the 0.64 spacing level (single-level 2x2, no error bar)"
    )
    lines.append("This is a single-level 2x2 factorial with no error bar.")
    cells = {
        "J0": _match_factorial_cell(ordered, 1.0, 1.0),
        "X": _match_factorial_cell(ordered, CROSS_LEVEL, 1.0),
        "Y": _match_factorial_cell(ordered, 1.0, CROSS_LEVEL),
        "J2": _match_factorial_cell(ordered, CROSS_LEVEL, CROSS_LEVEL),
    }
    lines.append("| quantity | f(J0) | f(X) | f(Y) | f(J2) | main xy | main z | interaction |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    quantities = (
        ("pole_exact_bz", "pole_exact_bz (T)", "+.6f"),
        ("elmer_nodal_force_z", "nodal Fz (N)", "+.6f"),
        ("magnetic_field_energy_j", "U (J)", ".6f"),
        ("magnetic_coenergy_j", "W' (J)", ".6f"),
    )
    for field_key, label, fmt in quantities:
        vals: dict[str, float | None] = {}
        missing_cells: list[str] = []
        for cell_name in ("J0", "X", "Y", "J2"):
            rec = cells[cell_name]
            val = _finite_number(rec.get(field_key)) if rec is not None else None
            vals[cell_name] = val
            if val is None:
                missing_cells.append(cell_name)

        cell_strs = [
            f"{vals[name]:{fmt}}" if vals[name] is not None else "n/a"
            for name in ("J0", "X", "Y", "J2")
        ]
        if missing_cells:
            na_msg = f"n/a (missing {', '.join(missing_cells)})"
            lines.append(
                f"| {label} | {cell_strs[0]} | {cell_strs[1]} | {cell_strs[2]} | "
                f"{cell_strs[3]} | {na_msg} | {na_msg} | {na_msg} |"
            )
        else:
            v_j0 = vals["J0"]
            v_x = vals["X"]
            v_y = vals["Y"]
            v_j2 = vals["J2"]
            assert v_j0 is not None and v_x is not None and v_y is not None and v_j2 is not None
            main_xy = v_x - v_j0
            main_z = v_y - v_j0
            interaction = v_j2 - v_x - v_y + v_j0
            lines.append(
                f"| {label} | {cell_strs[0]} | {cell_strs[1]} | {cell_strs[2]} | "
                f"{cell_strs[3]} | {main_xy:+.6f} | {main_z:+.6f} | {interaction:+.6f} |"
            )

    return "\n".join(lines)


def run_level(
    *,
    tag: str,
    scale_xy: float,
    scale_z: float,
    out_path: Path,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
    allow_unchanged_mesh: bool = False,
) -> int:
    """Run one 3000 AT solve on the joint pole x/y by pole+coil z factorial."""
    try:
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")
        base_case = Case.from_json(round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))
        case = scale_polefield_element_sizes(base_case, scale_xy, scale_z)
        scale_xy_f = float(scale_xy)
        scale_z_f = float(scale_z)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    assert case.assembly is not None
    regions_by_name = {reg.name: reg for reg in case.assembly.regions}
    pole_reg = regions_by_name["pole"]
    assert isinstance(pole_reg.element_size, tuple)
    pole_es_list = [
        float(pole_reg.element_size[0]),
        float(pole_reg.element_size[1]),
        float(pole_reg.element_size[2]),
    ]
    coil_es_map: dict[str, list[float]] = {}
    for coil_name in COIL_REGION_NAMES:
        coil_reg = regions_by_name[coil_name]
        assert isinstance(coil_reg.element_size, tuple)
        coil_es_map[coil_name] = [float(v) for v in coil_reg.element_size]

    px0, px1, py0, py1, pz0, pz1 = pole_reg.boxes[0]
    pole_box: BoxBounds = ((px0, px1), (py0, py1), (pz0, pz1))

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

    if scale_xy_f != 1.0 or scale_z_f != 1.0:
        try:
            unchanged = mesh_unchanged_from_shipped(base_case, case, engine)
        except (EngineError, ValueError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if unchanged and not allow_unchanged_mesh:
            non_unit: list[str] = []
            if scale_xy_f != 1.0:
                non_unit.append(f"scale_xy={scale_xy_f:g}")
            if scale_z_f != 1.0:
                non_unit.append(f"scale_z={scale_z_f:g}")
            scales_desc = ", ".join(non_unit)
            print(
                f"ERROR: {scales_desc} leaves the TEAM 20 mesh unchanged "
                f"(axis lines identical to scale_xy=1, scale_z=1, so this level "
                "would repeat J0); pass --allow-unchanged-mesh to run it anyway",
                file=sys.stderr,
            )
            return 1
    else:
        unchanged = True

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-polefield10-") as tmp:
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
        "level": _joint_level(scale_xy_f, scale_z_f),
        "scale_xy": scale_xy_f,
        "scale_z": scale_z_f,
        "pole_element_size_m": pole_es_list,
        "coil_element_size_m": coil_es_map,
        "refinement": REFINEMENT_DESC,
        "clearance_policy": CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
        "mesh_unchanged_from_shipped": bool(unchanged),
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
        "pole_refined_bz": pole_metrics["pole_mean_bz_refined"],
    }
    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def run_analyse(*, kind: str, out_path: Path) -> int:
    """Read saved round-10 JSON records and print the requested analysis."""
    del kind
    try:
        records = round3._load_records(out_path)
        print(analyse_family(records))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-10 TEAM 20 studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_level = subparsers.add_parser(
        "level",
        help="run one 3000 AT solve on the joint pole x/y by pole+coil z factorial",
    )
    p_level.add_argument("--tag", required=True, help="record tag")
    p_level.add_argument(
        "--scale-xy",
        required=True,
        type=float,
        dest="scale_xy",
        help="positive factor applied to the pole region's x and y element sizes",
    )
    p_level.add_argument(
        "--scale-z",
        required=True,
        type=float,
        dest="scale_z",
        help="positive factor applied to the pole and four coil regions' z element sizes",
    )
    p_level.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_level.add_argument(
        "--max-iterations",
        type=int,
        default=40,
        metavar="INT",
        help="maximum nonlinear solver iterations (default: 40)",
    )
    p_level.add_argument(
        "--allow-unchanged-mesh",
        action="store_true",
        help="allow running non-1.0 scales even when the tensor grid matches (1.0, 1.0)",
    )
    p_level.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_level.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved round-10 JSON records without running Docker",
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
    """CLI entrypoint for the round-10 TEAM 20 study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "level":
        return run_level(
            tag=args.tag,
            scale_xy=args.scale_xy,
            scale_z=args.scale_z,
            out_path=args.out,
            image=args.image,
            allow_pull=args.allow_pull,
            max_iterations=args.max_iterations,
            allow_unchanged_mesh=args.allow_unchanged_mesh,
        )
    if args.command == "analyse":
        return run_analyse(kind=args.kind, out_path=args.out)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
