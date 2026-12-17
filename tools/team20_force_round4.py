#!/usr/bin/env python3
"""M7 Phase B3b round-4 TEAM 20 study runner and analyser.

Supports two independent checks for ADR 0019 round 4:

1. ``nodal``: runs Elmer's ``MagnetoDynamicsCalcFields`` nodal-force
   (volume virtual-work) calculation on the shipped 3000 AT mesh alongside
   Maxwell-stress ``box_force`` quadrature evaluations on the same converged field.
2. ``saturated``: runs scaled-excitation solves (for example 6000 AT in the
   saturated regime) on the shipped or resolved-clearance mesh family with
   optional same-solve quadrature sweeps, reporting ``pole_mean_Bz``,
   incremental relative permeability, saturation fraction, and Maxwell force.
3. ``analyse``: reads saved JSON record lists without running Docker.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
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
from magwave.cases import Case  # noqa: E402
from magwave.engines.base import EngineError  # noqa: E402
from magwave.engines.elmer.engine import (  # noqa: E402
    E_ELMER_UNAVAILABLE,
    ElmerEngine,
    _surface_average_grid,
    _surface_average_points,
    _trilinear_sample,
)
from magwave.engines.elmer.force import (  # noqa: E402
    BoxBounds,
    box_force,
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
from magwave.materials import load_library  # noqa: E402
from magwave.materials.nonlinear import validate_bh_table  # noqa: E402
from magwave.units import MU0  # noqa: E402

BASE_EXCITATION_AT: float = 3000.0
DEFAULT_ROUND4_SAMPLES: tuple[int, int] = (33, 17)
DEFAULT_SATURATION_B: float = 2.16
NODAL_METHOD_DESC: str = "Elmer MagnetoDynamicsCalcFields nodal force (volume virtual work, Component Master Bodies=2 pole)"

_MAX_OUTPUT_RE = re.compile(r"^([ \t]*)Max Output Level\s*=\s*5[ \t]*$", re.MULTILINE)
_MGDYN_CALC_RE = re.compile(
    r'^(?P<indent>[ \t]*)Equation\s*=\s*"MGDynamicsCalc"[ \t]*$', re.MULTILINE
)
_NODAL_FORCES_RE = re.compile(r"^\s*Calculate Nodal Forces\s*=\s*Logical\s+True\s*$", re.MULTILINE)
_COMPONENT_RE = re.compile(r"^\s*Component\b", re.MULTILINE)
_END_LINE_RE = re.compile(r"^\s*End[ \t]*$", re.MULTILINE)
_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$")


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def decorate_nodal_sif(
    sif_text: str,
    *,
    body_id: int = 2,
    component_name: str = "pole",
) -> str:
    """Enable Elmer nodal-force output and add a ``Component`` block for ``body_id``."""
    if isinstance(body_id, bool) or not isinstance(body_id, int) or body_id < 1:
        raise ValueError(f"body_id must be an integer >= 1, got {body_id!r}")
    if not isinstance(component_name, str) or not component_name.strip():
        raise ValueError(f"component_name must be a non-empty string, got {component_name!r}")
    clean_name = component_name.strip()

    if _COMPONENT_RE.search(sif_text) is not None:
        raise ValueError("SIF already contains a Component block")

    if _MAX_OUTPUT_RE.search(sif_text) is None:
        raise ValueError("SIF is missing 'Max Output Level = 5'")
    out = _MAX_OUTPUT_RE.sub(r"\g<1>Max Output Level = 10", sif_text, count=1)

    calc_match = _MGDYN_CALC_RE.search(out)
    if calc_match is None:
        raise ValueError("SIF is missing Solver 2 marker 'Equation = \"MGDynamicsCalc\"'")

    end_match = _END_LINE_RE.search(out, calc_match.end())
    solver2_slice = out[calc_match.start() : (end_match.start() if end_match else len(out))]
    if _NODAL_FORCES_RE.search(solver2_slice) is None:
        indent = calc_match.group("indent")
        insert_pos = calc_match.end()
        out = (
            out[:insert_pos] + f"\n{indent}Calculate Nodal Forces = Logical True" + out[insert_pos:]
        )

    component_block = (
        f"Component 1\n"
        f'  Name = "{clean_name}"\n'
        f"  Master Bodies(1) = {body_id}\n"
        f"  Calculate Magnetic Force = Logical True\n"
        f"End\n"
    )
    return out.rstrip("\n") + "\n\n" + component_block


def parse_reduced_force(
    log_text: str,
    component_name: str = "pole",
) -> tuple[float, float, float]:
    """Parse Elmer's ``Magnetic force reduced: > name < : fx fy fz`` line."""
    if not isinstance(component_name, str) or not component_name.strip():
        raise ValueError(f"component_name must be a non-empty string, got {component_name!r}")
    pattern = re.compile(
        rf"Magnetic\s+force\s+reduced\s*:\s*>\s*{re.escape(component_name.strip())}\s*<\s*:\s*(.*)$",
        re.MULTILINE,
    )
    matches = list(pattern.finditer(log_text))
    if not matches:
        raise ValueError(
            f"log does not contain 'Magnetic force reduced: > {component_name.strip()} < :'"
        )

    payload = matches[-1].group(1).strip()
    tokens = payload.split()
    if len(tokens) != 3:
        raise ValueError(
            f"expected 3 force components for {component_name.strip()!r}, got {len(tokens)}: {payload!r}"
        )

    values: list[float] = []
    for tok in tokens:
        if _FLOAT_TOKEN_RE.match(tok) is None:
            raise ValueError(f"malformed reduced force token {tok!r} in {payload!r}")
        val = float(tok.replace("D", "E").replace("d", "E"))
        if not math.isfinite(val):
            raise ValueError(f"non-finite reduced force value {tok!r} in {payload!r}")
        values.append(val)
    return (values[0], values[1], values[2])


def scale_case_at(case: Case, at: float) -> Case:
    """Return a copy of ``case`` with coil current densities scaled to ``at`` ampere-turns."""
    at_val = _require_finite_number(at, "at")
    if at_val <= 0.0:
        raise ValueError(f"at must be > 0, got {at!r}")
    if case.assembly is None:
        raise ValueError(f"{case.name}: expected an assembly case")

    if at_val == BASE_EXCITATION_AT:
        updated_regions = tuple(case.assembly.regions)
    else:
        scale = at_val / BASE_EXCITATION_AT
        updated_regions = tuple(
            replace(
                reg,
                current_density=(
                    float(reg.current_density[0]) * scale,
                    float(reg.current_density[1]) * scale,
                    float(reg.current_density[2]) * scale,
                ),
            )
            if reg.role == "coil" and reg.current_density is not None
            else reg
            for reg in case.assembly.regions
        )
    return replace(case, assembly=replace(case.assembly, regions=updated_regions))


def incremental_mu_r(bh_table: Sequence[Sequence[float]], b_mag: float) -> float:
    """Compute incremental relative permeability ``1 / (MU0 * dH/dB)`` at ``|b_mag|``."""
    b_val = _require_finite_number(b_mag, "b_mag")
    if b_val < 0.0:
        raise ValueError(f"b_mag must be >= 0, got {b_mag!r}")

    validated = validate_bh_table(bh_table, "bh_table")
    h_tab = np.asarray([pt[0] for pt in validated], dtype=np.float64)
    b_tab = np.asarray([pt[1] for pt in validated], dtype=np.float64)

    n_pts = b_tab.size
    dh_db = np.empty(n_pts, dtype=np.float64)
    dh_db[0] = (h_tab[1] - h_tab[0]) / (b_tab[1] - b_tab[0])
    for idx in range(1, n_pts - 1):
        dh_db[idx] = (h_tab[idx + 1] - h_tab[idx - 1]) / (b_tab[idx + 1] - b_tab[idx - 1])
    dh_db[-1] = (h_tab[-1] - h_tab[-2]) / (b_tab[-1] - b_tab[-2])

    b_clamped = min(b_val, float(b_tab[-1]))
    slope = float(np.interp(b_clamped, b_tab, dh_db))
    return float(1.0 / (MU0 * slope))


def sum_nodal_force_over_box(
    points: np.ndarray,
    nodal_force: np.ndarray,
    box: BoxBounds,
    tol: float = 1e-9,
) -> tuple[float, float, float]:
    """Sum nodal force vectors over nodes inside the closed ``box`` (within ``tol``)."""
    pts = np.asarray(points, dtype=np.float64)
    nf = np.asarray(nodal_force, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if nf.shape != pts.shape:
        raise ValueError(f"nodal_force must have shape {pts.shape}, got {nf.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points contains non-finite values")
    if not np.all(np.isfinite(nf)):
        raise ValueError("nodal_force contains non-finite values")

    tol_val = _require_finite_number(tol, "tol")
    if tol_val < 0.0:
        raise ValueError(f"tol must be >= 0, got {tol!r}")

    (x0, x1), (y0, y1), (z0, z1) = box
    for axis_name, lo, hi in (("x", x0, x1), ("y", y0, y1), ("z", z0, z1)):
        lo_f = _require_finite_number(lo, f"box[{axis_name}][0]")
        hi_f = _require_finite_number(hi, f"box[{axis_name}][1]")
        if hi_f < lo_f:
            raise ValueError(f"box[{axis_name}] has upper bound {hi_f} < lower bound {lo_f}")

    mask = (
        (pts[:, 0] >= float(x0) - tol_val)
        & (pts[:, 0] <= float(x1) + tol_val)
        & (pts[:, 1] >= float(y0) - tol_val)
        & (pts[:, 1] <= float(y1) + tol_val)
        & (pts[:, 2] >= float(z0) - tol_val)
        & (pts[:, 2] <= float(z1) + tol_val)
    )
    if not np.any(mask):
        return (0.0, 0.0, 0.0)
    total = np.sum(nf[mask], axis=0)
    return (float(total[0]), float(total[1]), float(total[2]))


def _filter_study_records(
    records: Sequence[Mapping[str, Any]],
    study: str,
) -> list[Mapping[str, Any]]:
    if any("study" in rec for rec in records):
        return [rec for rec in records if rec.get("study") == study]
    return list(records)


def _cell_range_mm_str(rec: Mapping[str, Any]) -> str:
    cmin = rec.get("cell_size_min")
    cmax = rec.get("cell_size_max")
    if cmin is None or cmax is None:
        return "n/a"
    return f"{float(cmin) * 1000.0:.3f}-{float(cmax) * 1000.0:.3f}"


def _resolve_samples_label(
    rec: Mapping[str, Any],
    samples: tuple[int, int] | None,
    from_sweep: bool,
) -> str:
    if samples is not None and from_sweep:
        return f"({samples[0]}, {samples[1]})"
    raw = rec.get("samples")
    if isinstance(raw, Sequence) and len(raw) == 2:
        return f"({int(raw[0])}, {int(raw[1])})"
    return "n/a"


def _steel_table_and_ms() -> tuple[tuple[tuple[float, float], ...], float]:
    mat = load_library().get("steel-team20")
    assert mat.bh_table is not None
    sat_b = DEFAULT_SATURATION_B if mat.saturation_B is None else float(mat.saturation_B)
    return validate_bh_table(mat.bh_table, mat.name), sat_b


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for a round-4 study record."""
    study = str(record.get("study", "unknown"))
    tag = str(record["tag"])
    fz = float(record["force_z"])

    lines = [f"=== TEAM 20 Round-4 Study [{study}]: {tag} ==="]
    if "excitation_at" in record:
        lines.append(f"  excitation_at           : {float(record['excitation_at']):g} AT")
    if "samples" in record:
        s0, s1 = record["samples"]
        lines.append(
            f"  samples                 : ({int(s0)}, {int(s1)}) [{int(s0) * int(s1)}/face]"
        )
    if "side_cell_m" in record:
        side_mm = float(record["side_cell_m"]) * 1000.0
        lines.append(
            f"  side_cell_mm            : {side_mm:.6g} mm ({float(record['side_cell_m']):.6g} m)"
        )
    if "gap_layers" in record:
        lines.append(f"  gap_layers              : {int(record['gap_layers'])}")
    if "cell_size_min" in record and "cell_size_max" in record:
        lines.append(
            f"  cell_size_range         : [{float(record['cell_size_min']):.6g}, "
            f"{float(record['cell_size_max']):.6g}] m"
        )
    if "surface_z" in record:
        lines.append(f"  surface_z               : {float(record['surface_z']):.6f} m")
    lines.append(
        f"  mesh                    : {int(record['elements'])} hexes, {int(record['nodes'])} nodes"
    )
    lines.append(f"  wall_time_s             : {float(record['wall_time_s']):.2f} s")
    lines.append(
        f"  convergence             : converged={record['converged']} "
        f"iterations={record['iterations']} "
        f"final_relative_residual={float(record['final_relative_residual']):.3e}"
    )

    bz = float(record["pole_mean_bz"])
    bz_delta = record.get("pole_mean_bz_rel_delta")
    if bz_delta is not None:
        lines.append(
            f"  pole_mean_Bz            : {bz:+.6f} T (quad_rel_delta={float(bz_delta):.4%})"
        )
    else:
        lines.append(f"  pole_mean_Bz            : {bz:+.6f} T")

    if "incremental_mu_r" in record:
        lines.append(f"  incremental_mu_r        : {float(record['incremental_mu_r']):.3f}")
    if "saturation_frac" in record:
        lines.append(f"  saturation_frac         : {float(record['saturation_frac']):.4%}")

    lines.append(f"  Maxwell_Fz              : {fz:+.6f} N (|Fz| = {abs(fz):.6f} N)")
    quad_rel_delta = record.get("quadrature_rel_delta")
    force_refined_z = record.get("force_refined_z")
    if quad_rel_delta is not None and force_refined_z is not None:
        lines.append(
            f"  quadrature_check        : rel_delta={float(quad_rel_delta):.4%} "
            f"force_refined_z={float(force_refined_z):+.6f} N"
        )

    if "elmer_nodal_force_z" in record:
        nodal_fz = float(record["elmer_nodal_force_z"])
        diff_n = nodal_fz - fz
        diff_pct = abs(diff_n) / max(abs(fz), 1e-30)
        lines.append(
            f"  elmer_nodal_Fz          : {nodal_fz:+.6f} N "
            f"(nodal - maxwell = {diff_n:+.6f} N, {diff_pct:.2%} of |maxwell|)"
        )
    if "elmer_nodal_force_n" in record:
        fx, fy, fz_n = (float(v) for v in record["elmer_nodal_force_n"])
        lines.append(f"  elmer_nodal_force_n     : [{fx:+.6f}, {fy:+.6f}, {fz_n:+.6f}] N")
    if "vtu_nodal_force_sum_z" in record:
        vtu_fz = float(record["vtu_nodal_force_sum_z"])
        lines.append(f"  vtu_nodal_force_sum_Fz  : {vtu_fz:+.6f} N")
    if "nodal_method" in record:
        lines.append(f"  nodal_method            : {record['nodal_method']}")

    lines.append("  force_faces_Fz          :")
    for face_name, fz_val in record["force_faces"].items():
        lines.append(f"    {face_name:<6s} = {float(fz_val):+.6f} N")

    sweep_entries = record.get("quadrature_sweep") or []
    if sweep_entries:
        lines.append("  quadrature_sweep        :")
        for entry in sweep_entries:
            s0, s1 = int(entry["samples"][0]), int(entry["samples"][1])
            lines.append(
                f"    ({s0}, {s1}) [{s0 * s1}/face] -> Fz={float(entry['force_z']):+.6f} N "
                f"(rel_delta={float(entry['quadrature_rel_delta']):.4%})"
            )
    return "\n".join(lines)


def analyse_nodal(
    records: Sequence[Mapping[str, Any]],
    samples: tuple[int, int] | None = None,
) -> str:
    """Compare Elmer nodal-force virtual work against Maxwell-stress integration."""
    filtered = _filter_study_records(records, "nodal")
    if not filtered:
        return "NODAL STUDY: no nodal records found"

    lines = [
        "## Elmer nodal-force vs Maxwell-stress comparison",
        (
            "| tag | hexes | nodes | cell min-max (mm) | quadrature | Maxwell Fz (N) | "
            "Elmer nodal Fz (N) | nodal - maxwell (N) | diff (% of |maxwell|) | quad_rel_delta |"
        ),
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    self_check_lines: list[str] = []
    diffs_abs: list[float] = []
    diffs_rel: list[float] = []
    last_summary_vals: tuple[str, float, float, float, float] | None = None

    for rec in filtered:
        maxwell_fz, q_delta, from_sweep = round3.select_record_force(rec, samples)
        nodal_fz = float(rec["elmer_nodal_force_z"])
        diff_n = nodal_fz - maxwell_fz
        diff_pct = abs(diff_n) / max(abs(maxwell_fz), 1e-30)
        diffs_abs.append(abs(diff_n))
        diffs_rel.append(diff_pct)
        last_summary_vals = (str(rec["tag"]), maxwell_fz, nodal_fz, diff_n, diff_pct)

        q_str = f"{float(q_delta):.4%}" if q_delta is not None else "n/a"
        quad_label = _resolve_samples_label(rec, samples, from_sweep)
        lines.append(
            f"| {rec['tag']} | {int(rec['elements'])} | {int(rec['nodes'])} | "
            f"{_cell_range_mm_str(rec)} | {quad_label} | {maxwell_fz:+.6f} | "
            f"{nodal_fz:+.6f} | {diff_n:+.6f} | {diff_pct:.2%} | {q_str} |"
        )

        vtu_fz = rec.get("vtu_nodal_force_sum_z")
        if vtu_fz is not None:
            vtu_fz_val = float(vtu_fz)
            vtu_diff = nodal_fz - vtu_fz_val
            self_check_lines.append(
                f"VTU self-check [{rec['tag']}]: elmer_log_Fz = {nodal_fz:+.6f} N, "
                f"vtu_sum_Fz = {vtu_fz_val:+.6f} N, diff (log - vtu) = {vtu_diff:+.6e} N"
            )
        else:
            self_check_lines.append(
                f"VTU self-check [{rec['tag']}]: elmer_log_Fz = {nodal_fz:+.6f} N, vtu_sum_Fz = n/a"
            )

    lines.append("")
    lines.extend(self_check_lines)
    if len(filtered) == 1 and last_summary_vals is not None:
        tag, maxwell_fz, nodal_fz, diff_n, diff_pct = last_summary_vals
        lines.append(
            f"ESTIMATOR DIFFERENCE [{tag}]: |nodal - maxwell| = {abs(diff_n):.6f} N "
            f"({diff_pct:.2%} of |maxwell|; nodal={nodal_fz:+.6f} N, maxwell={maxwell_fz:+.6f} N)"
        )
    else:
        lines.append(
            f"ESTIMATOR DIFFERENCE ({len(filtered)} records): "
            f"max |nodal - maxwell| = {max(diffs_abs):.6f} N, "
            f"max rel diff = {max(diffs_rel):.2%} of |maxwell|"
        )
    return "\n".join(lines)


def analyse_saturated(
    records: Sequence[Mapping[str, Any]],
    samples: tuple[int, int] | None = None,
) -> str:
    """Analyse saturated-point runs across meshes and quadratures without external reference."""
    filtered = _filter_study_records(records, "saturated")
    if not filtered:
        return "SATURATED SELF-CONSISTENCY: no saturated records found"

    bh_table: tuple[tuple[float, float], ...] | None = None
    sat_b_ref: float | None = None

    ordered = sorted(
        filtered,
        key=lambda rec: (
            float(rec.get("excitation_at", 0.0)),
            int(rec.get("elements", 0)),
            str(rec["tag"]),
        ),
    )
    selected = [round3.select_record_force(rec, samples) for rec in ordered]

    lines = [
        "## Saturated operating-point study",
        (
            "| tag | AT | hexes | nodes | cell min-max (mm) | pole_mean_Bz (T) | "
            "Bz quad_rel_delta | mu_r_inc | |Bz|/Ms | Fz (N) | Fz quad_rel_delta |"
        ),
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    bz_vals: list[float] = []
    bz_qdeltas: list[float] = []
    fz_vals: list[float] = []
    fz_qdeltas: list[float] = []
    mu_vals: list[float] = []

    for rec, (fz, f_qdelta, _from_sweep) in zip(ordered, selected, strict=True):
        bz = float(rec["pole_mean_bz"])
        bz_qd = rec.get("pole_mean_bz_rel_delta")
        bz_qd_str = f"{float(bz_qd):.4%}" if bz_qd is not None else "n/a"
        if bz_qd is not None:
            bz_qdeltas.append(float(bz_qd))

        if rec.get("incremental_mu_r") is not None:
            mu_inc = float(rec["incremental_mu_r"])
        else:
            if bh_table is None:
                bh_table, sat_b_ref = _steel_table_and_ms()
            mu_inc = incremental_mu_r(bh_table, abs(bz))

        if rec.get("saturation_frac") is not None:
            sat_frac = float(rec["saturation_frac"])
        else:
            if sat_b_ref is None:
                bh_table, sat_b_ref = _steel_table_and_ms()
            sat_frac = abs(bz) / sat_b_ref

        f_qd_str = f"{float(f_qdelta):.4%}" if f_qdelta is not None else "n/a"
        if f_qdelta is not None:
            fz_qdeltas.append(float(f_qdelta))

        bz_vals.append(bz)
        fz_vals.append(fz)
        mu_vals.append(mu_inc)

        at_val = float(rec.get("excitation_at", 0.0))
        lines.append(
            f"| {rec['tag']} | {at_val:g} | {int(rec['elements'])} | {int(rec['nodes'])} | "
            f"{_cell_range_mm_str(rec)} | {bz:+.6f} | {bz_qd_str} | {mu_inc:.3f} | "
            f"{sat_frac:.4%} | {fz:+.6f} | {f_qd_str} |"
        )

    if any(rec.get("quadrature_sweep") for rec in ordered):
        lines.extend(
            [
                "",
                "### Available quadrature sweep per record",
                "| tag | setting | samples/face | Fz (N) | quad_rel_delta |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for rec in ordered:
            sweep_entries = rec.get("quadrature_sweep") or ()
            sorted_entries = sorted(
                sweep_entries,
                key=lambda item: (
                    int(item["samples"][0]) * int(item["samples"][1]),
                    int(item["samples"][0]),
                    int(item["samples"][1]),
                ),
            )
            for entry in sorted_entries:
                n0, n1 = int(entry["samples"][0]), int(entry["samples"][1])
                qd = entry.get("quadrature_rel_delta")
                qd_str = f"{float(qd):.4%}" if qd is not None else "n/a"
                lines.append(
                    f"| {rec['tag']} | ({n0}, {n1}) | {n0 * n1} | "
                    f"{float(entry['force_z']):+.6f} | {qd_str} |"
                )

    bz_spread_t = max(bz_vals) - min(bz_vals)
    bz_mean_abs = sum(abs(v) for v in bz_vals) / len(bz_vals)
    bz_spread_rel = bz_spread_t / max(bz_mean_abs, 1e-30)
    bz_max_qd_str = f"{max(bz_qdeltas):.4%}" if bz_qdeltas else "n/a"

    fz_spread_n = max(fz_vals) - min(fz_vals)
    fz_mean_abs = sum(abs(v) for v in fz_vals) / len(fz_vals)
    fz_spread_rel = fz_spread_n / max(fz_mean_abs, 1e-30)
    fz_max_qd_str = f"{max(fz_qdeltas):.4%}" if fz_qdeltas else "n/a"
    samples_note = f" at ({samples[0]}, {samples[1]})" if samples is not None else ""

    lines.extend(
        [
            "",
            f"pole_mean_Bz spread : {bz_spread_t:.6f} T ({bz_spread_rel:.4%}), "
            f"max quad_rel_delta = {bz_max_qd_str}",
            f"Fz spread{samples_note} : {fz_spread_n:.6f} N ({fz_spread_rel:.4%}), "
            f"max quad_rel_delta = {fz_max_qd_str}",
        ]
    )

    if len(ordered) == 1:
        lines.append(
            f"SATURATED SELF-CONSISTENCY: single record ({ordered[0]['tag']}), "
            f"pole_mean_Bz={bz_vals[0]:+.6f} T (mu_r_inc={mu_vals[0]:.3f}), "
            f"Fz={fz_vals[0]:+.6f} N, Bz_quad_rel_delta={bz_max_qd_str}, "
            f"Fz_quad_rel_delta={fz_max_qd_str}; add another mesh/setting to measure mesh spread."
        )
    else:
        field_status = "stabilises" if bz_spread_rel <= 0.02 else "varies"
        force_status = "stabilises" if fz_spread_rel <= 0.02 else "varies"
        lines.append(
            f"SATURATED SELF-CONSISTENCY: across {len(ordered)} runs, "
            f"pole_mean_Bz {field_status} within {bz_spread_t:.6f} T ({bz_spread_rel:.4%}, "
            f"max quad_rel_delta={bz_max_qd_str}; mu_r_inc=[{min(mu_vals):.3f}, {max(mu_vals):.3f}]) "
            f"and Fz {force_status} within {fz_spread_n:.6f} N ({fz_spread_rel:.4%}, "
            f"max quad_rel_delta={fz_max_qd_str})."
        )
    return "\n".join(lines)


def _compute_pole_mean_bz(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]],
    b_nodal: np.ndarray,
) -> tuple[float, float, float]:
    avg = next(item for item in case.averages if item.name == "pole_mean_Bz")
    _, _, avg_pts = _surface_average_grid(avg)
    b_vecs = np.array(
        [_trilinear_sample(axis_lines, b_nodal, pt) for pt in avg_pts],
        dtype=np.float64,
    )
    value = float(np.mean(b_vecs[:, 2]))

    n0, n1 = avg.samples
    ref_n0, ref_n1 = 2 * n0 - 1, 2 * n1 - 1
    _, _, ref_pts = _surface_average_points(avg, ref_n0, ref_n1)
    ref_vecs = np.array(
        [_trilinear_sample(axis_lines, b_nodal, pt) for pt in ref_pts],
        dtype=np.float64,
    )
    value_refined = float(np.mean(ref_vecs[:, 2]))
    rel_delta = abs(value - value_refined) / max(abs(value_refined), 1e-30)
    return value, value_refined, float(rel_delta)


def run_nodal(
    *,
    out_path: Path,
    tag: str = "shipped_nodal",
    samples: tuple[int, int] = DEFAULT_ROUND4_SAMPLES,
    sweep: tuple[tuple[int, int], ...] = (),
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run one shipped 3000 AT solve with Elmer nodal forces enabled."""
    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    case = Case.from_json(round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    assert case.assembly is not None
    engine = ElmerEngine(
        image=image,
        allow_pull=allow_pull,
        material_model="nonlinear",
        solve_timeout_s=7200,
        assembly_linear_tolerance=1e-3,
        assembly_linear_max_iterations=4000,
        max_iterations=40,
        nonlinear_tolerance=1e-5,
    )

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-nodal-") as tmp:
        workdir = Path(tmp)
        os.chmod(workdir, 0o777)  # noqa: S103
        mesh_dir = workdir / "mesh"
        mesh_dir.mkdir()
        os.chmod(mesh_dir, 0o777)  # noqa: S103

        mesh_info, sif_text, _mesh_kind = engine._prepare_assembly(case, mesh_dir)
        nodal_sif = decorate_nodal_sif(sif_text, body_id=2, component_name="pole")
        (workdir / "case.sif").write_text(nodal_sif, encoding="utf-8")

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
            max_iterations=40,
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
        elmer_nodal_force = parse_reduced_force(log_text, component_name="pole")
        points, vectors = read_nodal_vectors(vtu_path)
        if "nodal force" not in vectors:
            print(
                f"ERROR: VTU result missing 'nodal force' vector array (found {sorted(vectors)})",
                file=sys.stderr,
            )
            return 1

    b_nodal = vectors["magnetic flux density"]
    nodal_force = vectors["nodal force"]

    pole_mean_bz, pole_mean_bz_refined, pole_mean_bz_rel_delta = _compute_pole_mean_bz(
        case, mesh_info["axis_lines"], b_nodal
    )

    box = pole_force_box(case.assembly)
    mu_at = steel_mu_lookup(case.assembly)
    ordered_settings: list[tuple[int, int]] = [(int(samples[0]), int(samples[1]))]
    for pair in sweep:
        norm_pair = (int(pair[0]), int(pair[1]))
        if norm_pair not in ordered_settings:
            ordered_settings.append(norm_pair)

    evaluations: dict[tuple[int, int], dict[str, Any]] = {}
    primary_rep = None
    for pair in ordered_settings:
        rep = box_force(
            mesh_info["axis_lines"],
            b_nodal,
            box,
            samples=pair,
            mu_at=mu_at,
            refine=True,
        )
        evaluations[pair] = round3._sweep_entry_from_report(pair, rep)
        if pair == ordered_settings[0]:
            primary_rep = rep
    assert primary_rep is not None
    sweep_entries = round3.build_sweep_entries(evaluations)

    pole_reg = next(reg for reg in case.assembly.regions if reg.name == "pole")
    px0, px1, py0, py1, pz0, pz1 = pole_reg.boxes[0]
    pole_box: BoxBounds = ((px0, px1), (py0, py1), (pz0, pz1))
    vtu_nodal_sum = sum_nodal_force_over_box(points, nodal_force, pole_box)

    mesh_stats = round3.measure_mesh_stats(mesh_info)
    force_faces = {face.name: float(face.force_n[2]) for face in primary_rep.faces}

    record: dict[str, Any] = {
        "study": "nodal",
        "tag": tag,
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "elements": mesh_stats["elements"],
        "nodes": mesh_stats["nodes"],
        "cell_size_min": mesh_stats["cell_size_min"],
        "cell_size_max": mesh_stats["cell_size_max"],
        "wall_time_s": float(wall_time_s),
        "iterations": int(nl_iters),
        "final_relative_residual": float(nl_final_res),
        "converged": bool(nl_converged),
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_refined": pole_mean_bz_refined,
        "pole_mean_bz_rel_delta": pole_mean_bz_rel_delta,
        "samples": [int(samples[0]), int(samples[1])],
        "force_z": float(primary_rep.force_z),
        "force_refined_z": float(primary_rep.force_refined_n[2]),
        "quadrature_rel_delta": float(primary_rep.quadrature_rel_delta),
        "quadrature_sweep": sweep_entries,
        "force_faces": force_faces,
        "elmer_nodal_force_n": [float(v) for v in elmer_nodal_force],
        "elmer_nodal_force_z": float(elmer_nodal_force[2]),
        "vtu_nodal_force_sum_n": [float(v) for v in vtu_nodal_sum],
        "vtu_nodal_force_sum_z": float(vtu_nodal_sum[2]),
        "nodal_method": NODAL_METHOD_DESC,
        "box": [list(pair) for pair in box],
        "surface_z": float(box[2][0]),
        "layer_overrides": [],
        "image_digest": str(digest),
        "solver_version": str(solver_version),
    }
    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def run_saturated(
    *,
    tag: str,
    at: float,
    out_path: Path,
    resolved: bool = False,
    side_cell_mm: float | None = None,
    gap_layers: int | None = None,
    samples: tuple[int, int] = DEFAULT_ROUND4_SAMPLES,
    sweep: tuple[tuple[int, int], ...] = (),
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run one scaled-excitation solve on the shipped or resolved-clearance mesh."""
    try:
        ensure_docker_image(image, allow_pull=allow_pull)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    base_case = Case.from_json(round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    use_resolved = bool(resolved or side_cell_mm is not None or gap_layers is not None)
    if use_resolved:
        eff_side_mm = float(
            side_cell_mm if side_cell_mm is not None else round3.DEFAULT_SIDE_CELL_MM
        )
        eff_gap_layers = int(gap_layers if gap_layers is not None else round3.DEFAULT_GAP_LAYERS)
        mesh_case = round3.build_resolved_case(base_case, side_cell_mm=eff_side_mm)
        overrides = round3.build_gap_overrides(eff_gap_layers, 0, 0)
    else:
        eff_side_mm = None
        eff_gap_layers = None
        mesh_case = base_case
        overrides = ()

    case = scale_case_at(mesh_case, at)
    assert case.assembly is not None
    engine = round3._make_engine(
        image=image,
        allow_pull=allow_pull,
        layer_overrides=overrides,
    )
    box = pole_force_box(case.assembly)
    mesh_stats = round3.inspect_mesh(case, engine)

    try:
        rep, sweep_entries = round3.run_with_force_sweep(engine, case, box, samples, sweep)
    except EngineError as exc:
        if any(prob.code == E_ELMER_UNAVAILABLE for prob in exc.problems):
            msg = "; ".join(prob.message for prob in exc.problems)
            print(f"SKIP: {_one_line(msg)}")
            return 3
        raise

    pole_avg = next(item for item in rep["averages"] if item["name"] == "pole_mean_Bz")
    pole_mean_bz = float(pole_avg["value"])
    pole_mean_bz_refined = float(pole_avg["value_refined"])
    pole_mean_bz_rel_delta = float(pole_avg["rel_delta"])

    bh_table, sat_b = _steel_table_and_ms()
    mu_inc = incremental_mu_r(bh_table, abs(pole_mean_bz))
    sat_frac = abs(pole_mean_bz) / sat_b

    force_rep = rep["force"]
    force_faces = {str(face["name"]): float(face["force_n"][2]) for face in force_rep["faces"]}

    record: dict[str, Any] = {
        "study": "saturated",
        "tag": tag,
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": float(at),
        "elements": mesh_stats["elements"],
        "nodes": mesh_stats["nodes"],
        "cell_size_min": mesh_stats["cell_size_min"],
        "cell_size_max": mesh_stats["cell_size_max"],
        "wall_time_s": float(rep["wall_time_s"]),
        "iterations": int(rep["iterations"]),
        "final_relative_residual": float(rep["final_relative_residual"]),
        "converged": bool(rep["converged"]),
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_refined": pole_mean_bz_refined,
        "pole_mean_bz_rel_delta": pole_mean_bz_rel_delta,
        "incremental_mu_r": mu_inc,
        "saturation_frac": sat_frac,
        "samples": [int(samples[0]), int(samples[1])],
        "force_z": float(force_rep["force_z"]),
        "force_refined_z": float(force_rep["force_refined_z"]),
        "quadrature_rel_delta": float(force_rep["quadrature_rel_delta"]),
        "quadrature_sweep": sweep_entries,
        "force_faces": force_faces,
        "box": [list(pair) for pair in box],
        "surface_z": float(box[2][0]),
        "layer_overrides": [list(item) for item in rep.get("layer_overrides", [])],
        "image_digest": str(rep["image_digest"]),
        "solver_version": str(rep["solver_version"]),
    }
    if use_resolved:
        assert eff_side_mm is not None and eff_gap_layers is not None
        record["side_cell_m"] = eff_side_mm / 1000.0
        record["gap_layers"] = eff_gap_layers

    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def run_analyse(
    *,
    kind: str,
    out_path: Path,
    samples: tuple[int, int] | None = None,
) -> int:
    """Read saved JSON records and print the requested round-4 analysis."""
    try:
        records = round3._load_records(out_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    filtered = _filter_study_records(records, kind)
    if kind == "nodal":
        print(analyse_nodal(filtered, samples=samples))
    else:
        print(analyse_saturated(filtered, samples=samples))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-4 TEAM 20 studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_nodal = subparsers.add_parser(
        "nodal",
        help="run a 3000 AT shipped-mesh solve with Elmer nodal forces enabled",
    )
    p_nodal.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_nodal.add_argument(
        "--tag", default="shipped_nodal", help="record tag (default shipped_nodal)"
    )
    p_nodal.add_argument(
        "--samples",
        type=round3.parse_samples,
        default=DEFAULT_ROUND4_SAMPLES,
        help="face samples 'N0,N1' (default 33,17)",
    )
    p_nodal.add_argument(
        "--sweep",
        type=round3.parse_sweep,
        default=None,
        help="semicolon-separated quadrature sweep settings 'N0,N1;...' evaluated on the same solve",
    )
    p_nodal.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_nodal.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_sat = subparsers.add_parser(
        "saturated",
        help="run a scaled-excitation solve on the shipped or resolved-clearance mesh",
    )
    p_sat.add_argument("--tag", required=True, help="rung tag (e.g. sat_shipped, sat_resolved)")
    p_sat.add_argument(
        "--at",
        required=True,
        type=round3._positive_float,
        help="coil excitation in ampere-turns (> 0)",
    )
    p_sat.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_sat.add_argument(
        "--resolved",
        action="store_true",
        help="use the round-3 resolved-clearance mesh family",
    )
    p_sat.add_argument(
        "--side-cell-mm",
        type=round3._positive_float,
        default=None,
        help=f"pole x/y element size in mm (implies --resolved; default {round3.DEFAULT_SIDE_CELL_MM})",
    )
    p_sat.add_argument(
        "--gap-layers",
        type=round3._positive_int,
        default=None,
        help=f"clearance layers across [0.025, 0.0266] (implies --resolved; default {round3.DEFAULT_GAP_LAYERS})",
    )
    p_sat.add_argument(
        "--samples",
        type=round3.parse_samples,
        default=DEFAULT_ROUND4_SAMPLES,
        help="face samples 'N0,N1' (default 33,17)",
    )
    p_sat.add_argument(
        "--sweep",
        type=round3.parse_sweep,
        default=None,
        help="semicolon-separated quadrature sweep settings 'N0,N1;...' evaluated on the same solve",
    )
    p_sat.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_sat.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved round-4 JSON records without running Docker",
    )
    p_analyse.add_argument(
        "--kind",
        required=True,
        choices=("nodal", "saturated"),
        help="study kind to analyse",
    )
    p_analyse.add_argument("--out", required=True, type=Path, help="JSON record list path")
    p_analyse.add_argument(
        "--samples",
        type=round3.parse_samples,
        default=None,
        help="select matching quadrature_sweep setting 'N0,N1'",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-4 TEAM 20 study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "nodal":
        return run_nodal(
            out_path=args.out,
            tag=args.tag,
            samples=args.samples,
            sweep=args.sweep or (),
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "saturated":
        return run_saturated(
            tag=args.tag,
            at=args.at,
            out_path=args.out,
            resolved=args.resolved,
            side_cell_mm=args.side_cell_mm,
            gap_layers=args.gap_layers,
            samples=args.samples,
            sweep=args.sweep or (),
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "analyse":
        return run_analyse(
            kind=args.kind,
            out_path=args.out,
            samples=args.samples,
        )
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
