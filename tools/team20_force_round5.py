#!/usr/bin/env python3
"""M7 Phase B3b round-5 TEAM 20 study runner and analyser.

Measures force on the TEAM 20 centre pole as the derivative of Elmer's total
magnetic coenergy with respect to pole axial displacement across a step-size
ladder and across two meshes:

1. ``energy``: runs one nonlinear 3000 AT Elmer solve at a displaced pole
   air-gap face (``z_min = 0.0266 + delta_m``, ``z_max = 0.125`` fixed) with
   ``Separate Magnetic Energy = Logical True`` enabled on Solver 2, recording
   total magnetic field energy, magnetic coenergy, electric field energy,
   ``pole_mean_Bz``, mesh stats, and convergence provenance.
2. ``analyse``: reads saved JSON record lists without running Docker, pairs
   ``+delta`` and ``-delta`` runs per mesh group, evaluates central-difference
   forces and ES15.6 round-off bounds, and checks step-size stability.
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
import team20_force_round4 as round4  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.elmer.engine import ElmerEngine  # noqa: E402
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

BASE_EXCITATION_AT: float = 3000.0
POLE_BOTTOM_Z_M: float = 0.0266
POLE_TOP_Z_M: float = 0.125
BOTTOM_PLATE_TOP_Z_M: float = 0.025
INITIAL_CLEARANCE_M: float = 0.0016
DEFAULT_SIDE_CELL_MM: float = round3.DEFAULT_SIDE_CELL_MM
DEFAULT_GAP_LAYERS: int = round3.DEFAULT_GAP_LAYERS

DISPLACEMENT_DESC: str = (
    "Pole air-gap face z_min shifted to 0.0266 + delta_m with pole z_max fixed at 0.125 m "
    "(air clearance 0.0016 + delta_m; pole stays fused to top yoke plate)."
)
ENERGY_METHOD_DESC: str = (
    "Elmer MagnetoDynamicsCalcFields 'Separate Magnetic Energy = Logical True' total magnetic "
    "coenergy (coenergy W', fixed-current potential; Magnetic Field Energy U reported alongside)"
)

_MAX_OUTPUT_5_RE = re.compile(r"^([ \t]*)Max Output Level\s*=\s*5[ \t]*$", re.MULTILINE)
_MAX_OUTPUT_10_RE = re.compile(r"^([ \t]*)Max Output Level\s*=\s*10[ \t]*$", re.MULTILINE)
_MGDYN_CALC_RE = re.compile(
    r'^(?P<indent>[ \t]*)Equation\s*=\s*"MGDynamicsCalc"[ \t]*$', re.MULTILINE
)
_SEPARATE_ENERGY_RE = re.compile(
    r"^\s*Separate Magnetic Energy\s*=\s*Logical\s+True[ \t]*$", re.MULTILINE
)
_END_LINE_RE = re.compile(r"^\s*End[ \t]*$", re.MULTILINE)
_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$")


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def decorate_energy_sif(sif_text: str) -> str:
    """Enable total magnetic energy/coenergy logging in Solver 2 of an Elmer SIF deck."""
    if _MAX_OUTPUT_5_RE.search(sif_text) is not None:
        out = _MAX_OUTPUT_5_RE.sub(r"\g<1>Max Output Level = 10", sif_text, count=1)
    elif _MAX_OUTPUT_10_RE.search(sif_text) is not None:
        out = sif_text
    else:
        raise ValueError("SIF is missing 'Max Output Level = 5'")

    calc_match = _MGDYN_CALC_RE.search(out)
    if calc_match is None:
        raise ValueError("SIF is missing Solver 2 marker 'Equation = \"MGDynamicsCalc\"'")

    end_match = _END_LINE_RE.search(out, calc_match.end())
    solver2_slice = out[calc_match.start() : (end_match.start() if end_match else len(out))]
    if _SEPARATE_ENERGY_RE.search(solver2_slice) is None:
        indent = calc_match.group("indent")
        insert_pos = calc_match.end()
        out = (
            out[:insert_pos]
            + f"\n{indent}Separate Magnetic Energy = Logical True"
            + out[insert_pos:]
        )
    return out


def _parse_energy_line(log_text: str, label: str, *, required: bool) -> float:
    label_re = r"\s+".join(re.escape(part) for part in label.split())
    pattern = re.compile(
        rf"MagnetoDynamicsCalcFields\s*:\s*{label_re}\s*:\s*(.*)$",
        re.MULTILINE,
    )
    matches = list(pattern.finditer(log_text))
    if not matches:
        if required:
            raise ValueError(f"log does not contain 'MagnetoDynamicsCalcFields: {label}:'")
        return 0.0

    payload = matches[-1].group(1).strip()
    tokens = payload.split()
    if len(tokens) != 1:
        raise ValueError(f"expected 1 numeric value for {label!r}, got {len(tokens)}: {payload!r}")
    tok = tokens[0]
    if _FLOAT_TOKEN_RE.match(tok) is None:
        raise ValueError(f"malformed energy token {tok!r} for {label!r}")
    val = float(tok.replace("D", "E").replace("d", "E"))
    if not math.isfinite(val):
        raise ValueError(f"non-finite energy value {tok!r} for {label!r}")
    return val


def parse_energy_values(log_text: str) -> tuple[float, float, float]:
    """Parse Elmer's electric energy, magnetic field energy, and magnetic coenergy (J)."""
    electric_energy = _parse_energy_line(log_text, "Electric Field Energy", required=False)
    magnetic_energy = _parse_energy_line(log_text, "Magnetic Field Energy", required=True)
    magnetic_coenergy = _parse_energy_line(log_text, "Magnetic Coenergy", required=True)
    return (electric_energy, magnetic_energy, magnetic_coenergy)


def displace_pole_axial(case: Case, delta_m: float) -> Case:
    """Shift only the pole region's air-gap face ``z_min`` by ``delta_m`` metres."""
    delta = _require_finite_number(delta_m, "delta_m")
    if case.assembly is None:
        raise ValueError(f"{case.name}: expected an assembly case")

    pole_regions = [reg for reg in case.assembly.regions if reg.name == "pole"]
    if len(pole_regions) != 1 or len(pole_regions[0].boxes) != 1:
        raise ValueError(f"{case.name}: expected a single 'pole' region with exactly one box")

    pole_reg = pole_regions[0]
    x0, x1, y0, y1, z0, z1 = pole_reg.boxes[0]
    if INITIAL_CLEARANCE_M + delta <= 0.0:
        raise ValueError(
            f"delta_m={delta!r} yields non-positive clearance "
            f"{INITIAL_CLEARANCE_M + delta!r} m (must be > 0)"
        )

    new_z0 = z0 if delta == 0.0 else z0 + delta
    if new_z0 <= BOTTOM_PLATE_TOP_Z_M:
        raise ValueError(
            f"delta_m={delta!r} moves pole z_min to {new_z0!r} m "
            f"(must be > {BOTTOM_PLATE_TOP_Z_M!r} m)"
        )
    if new_z0 >= POLE_TOP_Z_M or new_z0 >= z1:
        raise ValueError(
            f"delta_m={delta!r} moves pole z_min to {new_z0!r} m "
            f"(must be < {min(POLE_TOP_Z_M, z1)!r} m)"
        )

    updated_regions = tuple(
        replace(reg, boxes=((x0, x1, y0, y1, new_z0, z1),)) if reg.name == "pole" else reg
        for reg in case.assembly.regions
    )
    return replace(case, assembly=replace(case.assembly, regions=updated_regions))


def build_displaced_case(
    base_case: Case,
    delta_m: float,
    *,
    resolved: bool = False,
    side_cell_mm: float | None = None,
    gap_layers: int | None = None,
) -> tuple[Case, tuple[tuple[int, float, float, int], ...]]:
    """Build a displaced TEAM 20 case and any required gap ``layer_overrides``."""
    use_resolved = bool(resolved or side_cell_mm is not None or gap_layers is not None)
    if not use_resolved:
        return (displace_pole_axial(base_case, delta_m), ())

    if side_cell_mm is None:
        eff_side_mm = DEFAULT_SIDE_CELL_MM
    else:
        eff_side_mm = _require_finite_number(side_cell_mm, "side_cell_mm")
        if eff_side_mm <= 0.0:
            raise ValueError(f"side_cell_mm must be > 0, got {side_cell_mm!r}")

    if gap_layers is None:
        eff_gap_layers = DEFAULT_GAP_LAYERS
    else:
        if isinstance(gap_layers, bool) or not isinstance(gap_layers, int) or gap_layers < 1:
            raise ValueError(f"gap_layers must be an integer >= 1, got {gap_layers!r}")
        eff_gap_layers = gap_layers

    resolved_case = round3.build_resolved_case(base_case, side_cell_mm=eff_side_mm)
    displaced = displace_pole_axial(resolved_case, delta_m)
    assert displaced.assembly is not None

    z_faces_above = [
        float(z_val)
        for reg in displaced.assembly.regions
        for box in reg.boxes
        for z_val in (box[4], box[5])
        if float(z_val) > BOTTOM_PLATE_TOP_Z_M + 1e-12
    ]
    if not z_faces_above:
        raise ValueError("displaced assembly has no box face above bottom plate top z=0.025 m")
    next_face = min(z_faces_above)
    return (displaced, ((2, BOTTOM_PLATE_TOP_Z_M, next_face, eff_gap_layers),))


def roundoff_force_bound(coenergy_j: float, delta_m: float) -> float:
    """Upper bound on central-difference force error from ES15.6 log rounding."""
    w = _require_finite_number(coenergy_j, "coenergy_j")
    d = _require_finite_number(delta_m, "delta_m")
    if d <= 0.0:
        raise ValueError(f"delta_m must be > 0, got {delta_m!r}")
    if w == 0.0:
        return 0.0
    step = 10.0 ** (math.floor(math.log10(abs(w))) - 6)
    return float(step / (2.0 * d))


def _record_energy(record: Mapping[str, Any], key: str, label: str) -> float:
    if key not in record:
        raise ValueError(f"{label} is missing required key {key!r}")
    return _require_finite_number(record[key], f"{label}[{key!r}]")


def central_difference_force(
    plus_record: Mapping[str, Any],
    minus_record: Mapping[str, Any],
    delta_m: float,
) -> dict[str, float]:
    """Compute central-difference coenergy force ``+dW'/dz`` and energy ``-dU/dz``."""
    d = _require_finite_number(delta_m, "delta_m")
    if d <= 0.0:
        raise ValueError(f"delta_m must be > 0, got {delta_m!r}")

    w_plus = _record_energy(plus_record, "magnetic_coenergy_j", "plus_record")
    w_minus = _record_energy(minus_record, "magnetic_coenergy_j", "minus_record")
    u_plus = _record_energy(plus_record, "magnetic_field_energy_j", "plus_record")
    u_minus = _record_energy(minus_record, "magnetic_field_energy_j", "minus_record")

    return {
        "delta_m": d,
        "fz_coenergy_n": float((w_plus - w_minus) / (2.0 * d)),
        "fz_energy_n": float(-(u_plus - u_minus) / (2.0 * d)),
        "roundoff_bound_n": roundoff_force_bound(max(abs(w_plus), abs(w_minus)), d),
    }


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for a round-5 energy study record."""
    study = str(record.get("study", "unknown"))
    tag = str(record["tag"])
    delta_m = float(record["delta_m"])
    delta_mm = float(record.get("delta_mm", delta_m * 1000.0))
    clearance_m = float(record.get("clearance_m", INITIAL_CLEARANCE_M + delta_m))

    lines = [
        f"=== TEAM 20 Round-5 Study [{study}]: {tag} ===",
        f"  delta_mm                : {delta_mm:+.6g} mm ({delta_m:+.6g} m)",
        f"  clearance_mm            : {clearance_m * 1000.0:.6g} mm ({clearance_m:.6g} m)",
    ]
    if "excitation_at" in record:
        lines.append(f"  excitation_at           : {float(record['excitation_at']):g} AT")
    if "side_cell_m" in record:
        side_mm = float(record["side_cell_m"]) * 1000.0
        lines.append(
            f"  side_cell_mm            : {side_mm:.6g} mm ({float(record['side_cell_m']):.6g} m)"
        )
    if "gap_layers" in record:
        lines.append(f"  gap_layers              : {int(record['gap_layers'])}")
    if "pole_axial_cells" in record:
        lines.append(f"  pole_axial_cells        : {int(record['pole_axial_cells'])}")
    lines.append(
        f"  mesh                    : {int(record['elements'])} hexes, "
        f"{int(record['nodes'])} nodes "
        f"(cell range {round4._cell_range_mm_str(record)} mm)"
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

    lines.append(f"  Magnetic Field Energy   : {float(record['magnetic_field_energy_j']):.6E} J")
    lines.append(f"  Magnetic Coenergy       : {float(record['magnetic_coenergy_j']):.6E} J")
    lines.append(
        f"  Electric Field Energy   : {float(record.get('electric_field_energy_j', 0.0)):.6E} J"
    )
    if "energy_method" in record:
        lines.append(f"  energy_method           : {record['energy_method']}")
    if "displacement" in record:
        lines.append(f"  displacement            : {record['displacement']}")
    return "\n".join(lines)


def _mesh_group_key_and_label(rec: Mapping[str, Any]) -> tuple[tuple[int, float, int], str]:
    is_resolved = bool(
        rec.get("resolved")
        or rec.get("side_cell_m") is not None
        or rec.get("gap_layers") is not None
    )
    if not is_resolved:
        return ((0, 0.0, 0), "shipped")
    side_m = (
        float(rec["side_cell_m"])
        if rec.get("side_cell_m") is not None
        else DEFAULT_SIDE_CELL_MM / 1000.0
    )
    gap = int(rec["gap_layers"]) if rec.get("gap_layers") is not None else DEFAULT_GAP_LAYERS
    return ((1, round(side_m, 12), gap), f"resolved(side={side_m * 1000.0:g}mm,gap={gap})")


def _format_provenance_line(rec: Mapping[str, Any]) -> str:
    delta_mm = float(rec.get("delta_mm", float(rec["delta_m"]) * 1000.0))
    bz = float(rec["pole_mean_bz"]) if rec.get("pole_mean_bz") is not None else float("nan")
    iters = rec.get("iterations", "n/a")
    res_raw = rec.get("final_relative_residual")
    res_str = f"{float(res_raw):.3e}" if res_raw is not None else "n/a"
    wall_raw = rec.get("wall_time_s")
    wall_str = f"{float(wall_raw):.2f} s" if wall_raw is not None else "n/a"
    return (
        f"  provenance [{rec['tag']}]: delta={delta_mm:+.6g} mm, "
        f"{int(rec['elements'])} hexes, {int(rec['nodes'])} nodes, "
        f"W'={float(rec['magnetic_coenergy_j']):.6E} J, "
        f"U={float(rec['magnetic_field_energy_j']):.6E} J, "
        f"pole_mean_Bz={bz:+.6f} T, iterations={iters}, "
        f"residual={res_str}, wall={wall_str}"
    )


def analyse_energy(
    records: Sequence[Mapping[str, Any]],
    delta_m: float | None = None,
) -> str:
    """Analyse saved round-5 energy-derivative records across meshes and step sizes."""
    target_delta: float | None = None
    if delta_m is not None:
        target_delta = _require_finite_number(delta_m, "delta_m")
        if target_delta <= 0.0:
            raise ValueError(f"delta_m must be > 0, got {delta_m!r}")

    if any("study" in rec for rec in records):
        filtered = [rec for rec in records if rec.get("study") == "energy"]
    else:
        filtered = list(records)

    if not filtered:
        return "ENERGY STUDY: no energy records found"

    groups: dict[tuple[int, float, int], tuple[str, list[Mapping[str, Any]]]] = {}
    for rec in filtered:
        key, label = _mesh_group_key_and_label(rec)
        if key not in groups:
            groups[key] = (label, [])
        groups[key][1].append(rec)

    sections: list[str] = ["## Energy-derivative force study (coenergy W', fixed current)"]
    for key in sorted(groups):
        label, group_records = groups[key]
        sections.append("")
        sections.append(f"### Mesh group: {label}")

        pos_by_step: dict[float, list[Mapping[str, Any]]] = {}
        neg_by_step: dict[float, list[Mapping[str, Any]]] = {}
        unpaired: list[Mapping[str, Any]] = []
        for rec in group_records:
            d_val = _require_finite_number(rec["delta_m"], f"record[{rec.get('tag')!r}].delta_m")
            if abs(d_val) <= 1e-15:
                unpaired.append(rec)
                continue
            bucket_key = round(abs(d_val), 12)
            if d_val > 0.0:
                pos_by_step.setdefault(bucket_key, []).append(rec)
            else:
                neg_by_step.setdefault(bucket_key, []).append(rec)

        paired_rows: list[tuple[float, Mapping[str, Any], Mapping[str, Any], dict[str, float]]] = []
        for step_key in sorted(set(pos_by_step) | set(neg_by_step)):
            pos_list = pos_by_step.get(step_key, [])
            neg_list = neg_by_step.get(step_key, [])
            if pos_list and neg_list:
                plus_rec = pos_list[0]
                minus_rec = neg_list[0]
                step_m = 0.5 * (abs(float(plus_rec["delta_m"])) + abs(float(minus_rec["delta_m"])))
                diff_res = central_difference_force(plus_rec, minus_rec, step_m)
                paired_rows.append((step_m, plus_rec, minus_rec, diff_res))
                unpaired.extend(pos_list[1:])
                unpaired.extend(neg_list[1:])
            else:
                unpaired.extend(pos_list)
                unpaired.extend(neg_list)

        if paired_rows:
            sections.extend(
                [
                    (
                        "| delta (mm) | +delta tag | +delta hexes/nodes | -delta tag | "
                        "-delta hexes/nodes | W'(+delta) (J) | W'(-delta) (J) | "
                        "Fz coenergy (N) | Fz energy (N) | round-off bound (N) |"
                    ),
                    "| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for step_m, plus_rec, minus_rec, diff_res in paired_rows:
                sections.append(
                    f"| {step_m * 1000.0:.6g} | {plus_rec['tag']} | "
                    f"{int(plus_rec['elements'])}/{int(plus_rec['nodes'])} | {minus_rec['tag']} | "
                    f"{int(minus_rec['elements'])}/{int(minus_rec['nodes'])} | "
                    f"{float(plus_rec['magnetic_coenergy_j']):.6E} | "
                    f"{float(minus_rec['magnetic_coenergy_j']):.6E} | "
                    f"{diff_res['fz_coenergy_n']:+.6f} | {diff_res['fz_energy_n']:+.6f} | "
                    f"{diff_res['roundoff_bound_n']:.6f} |"
                )
        else:
            sections.append("No paired (+/-) displacement records in this mesh group.")

        if unpaired:
            sections.append("")
            sections.append("Unpaired records:")
            for rec in sorted(unpaired, key=lambda r: (float(r["delta_m"]), str(r["tag"]))):
                sections.append(_format_provenance_line(rec))

        if paired_rows:
            deltas_asc = [row[0] for row in paired_rows]
            forces_asc = [row[3]["fz_coenergy_n"] for row in paired_rows]
            sections.append("")
            sections.append(
                f"Measured delta window: [{deltas_asc[0] * 1000.0:.6g}, "
                f"{deltas_asc[-1] * 1000.0:.6g}] mm ({len(paired_rows)} pair(s))"
            )

            # Successive differences from coarsest to finest: F(d_{j+1}) - F(d_j)
            diffs_c2f = [
                forces_asc[idx] - forces_asc[idx - 1] for idx in range(len(forces_asc) - 1, 0, -1)
            ]
            if diffs_c2f:
                diff_items = [
                    f"d({deltas_asc[idx] * 1000.0:.6g}->{deltas_asc[idx - 1] * 1000.0:.6g} mm)="
                    f"{forces_asc[idx] - forces_asc[idx - 1]:+.6f} N"
                    for idx in range(len(forces_asc) - 1, 0, -1)
                ]
                sections.append("Successive differences (coarse -> fine): " + ", ".join(diff_items))

            monotone_contracting = (
                len(paired_rows) >= 3
                and all(abs(d) > 0.0 for d in diffs_c2f)
                and all(d * diffs_c2f[0] > 0.0 for d in diffs_c2f[1:])
                and all(
                    abs(diffs_c2f[idx + 1]) < abs(diffs_c2f[idx])
                    for idx in range(len(diffs_c2f) - 1)
                )
            )
            if monotone_contracting:
                d0, d1 = deltas_asc[0], deltas_asc[1]
                f0, f1, f2 = forces_asc[0], forces_asc[1], forces_asc[2]
                d_mid = f2 - f1
                d_fine = f1 - f0
                ratio = d_mid / d_fine
                r_step = d1 / d0
                if r_step > 1.0 and ratio > 1.0:
                    order_p = math.log(ratio) / math.log(r_step)
                    denom = r_step**order_p - 1.0
                    fz_extrap = f0 + (f0 - f1) / denom
                    sections.append(
                        f"Observed order p = {order_p:.6f} "
                        "[formula: p = ln((F(d2) - F(d1)) / (F(d1) - F(d0))) / ln(d1 / d0)]"
                    )
                    sections.append(
                        f"Richardson estimate Fz_extrap = {fz_extrap:+.6f} N "
                        "[formula: Fz_extrap = F(d0) + (F(d0) - F(d1)) / ((d1 / d0)^p - 1)]"
                    )
                    sections.append(
                        f"Finest-pair difference F(d1) - F(d0) = {d_fine:+.6f} N "
                        f"(d0={d0 * 1000.0:.6g} mm, d1={d1 * 1000.0:.6g} mm)"
                    )
                else:
                    spread_n = max(forces_asc) - min(forces_asc)
                    mean_abs = sum(abs(v) for v in forces_asc) / len(forces_asc)
                    spread_pct = spread_n / max(mean_abs, 1e-30) * 100.0
                    sections.append(
                        "Step-size stability: no observed order "
                        f"(ratio={ratio:.6f}, spacing ratio={r_step:.6f}); "
                        f"observed spread = {spread_n:.6f} N ({spread_pct:.4f}% of mean |Fz|)"
                    )
            else:
                spread_n = max(forces_asc) - min(forces_asc)
                mean_abs = sum(abs(v) for v in forces_asc) / len(forces_asc)
                spread_pct = spread_n / max(mean_abs, 1e-30) * 100.0
                sections.append(
                    "Step-size stability: no observed order; "
                    f"observed spread = {spread_n:.6f} N ({spread_pct:.4f}% of mean |Fz|)"
                )

            if target_delta is not None:
                match = next(
                    (row for row in paired_rows if abs(row[0] - target_delta) <= 1e-12),
                    None,
                )
                if match is not None:
                    step_m, _p_rec, _m_rec, diff_res = match
                    sections.append(
                        f"SELECTED [{label}]: delta = {step_m * 1000.0:.6g} mm, "
                        f"Fz coenergy = {diff_res['fz_coenergy_n']:+.6f} N, "
                        f"Fz energy = {diff_res['fz_energy_n']:+.6f} N, "
                        f"round-off bound = {diff_res['roundoff_bound_n']:.6f} N"
                    )

    return "\n".join(sections)


def run_energy(
    *,
    tag: str,
    delta_mm: float,
    out_path: Path,
    resolved: bool = False,
    side_cell_mm: float | None = None,
    gap_layers: int | None = None,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run one displaced-pole 3000 AT Elmer solve and record total energy/coenergy."""
    try:
        delta_m = _require_finite_number(delta_mm, "delta_mm") / 1000.0
        base_case = Case.from_json(round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))
        use_resolved = bool(resolved or side_cell_mm is not None or gap_layers is not None)
        case, overrides = build_displaced_case(
            base_case,
            delta_m,
            resolved=resolved,
            side_cell_mm=side_cell_mm,
            gap_layers=gap_layers,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    eff_side_mm = (
        float(side_cell_mm if side_cell_mm is not None else DEFAULT_SIDE_CELL_MM)
        if use_resolved
        else None
    )
    eff_gap_layers = (
        int(gap_layers if gap_layers is not None else DEFAULT_GAP_LAYERS) if use_resolved else None
    )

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
        max_iterations=40,
        nonlinear_tolerance=1e-5,
        assembly_layer_overrides=overrides,
    )

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-energy-") as tmp:
        workdir = Path(tmp)
        os.chmod(workdir, 0o777)  # noqa: S103
        mesh_dir = workdir / "mesh"
        mesh_dir.mkdir()
        os.chmod(mesh_dir, 0o777)  # noqa: S103

        mesh_info, sif_text, _kind = engine._prepare_assembly(case, mesh_dir)
        energy_sif = decorate_energy_sif(sif_text)
        (workdir / "case.sif").write_text(energy_sif, encoding="utf-8")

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
        try:
            electric_energy_j, magnetic_energy_j, magnetic_coenergy_j = parse_energy_values(
                log_text
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        _points, vectors = read_nodal_vectors(vtu_path)

    b_nodal = vectors["magnetic flux density"]
    pole_mean_bz, pole_mean_bz_refined, pole_mean_bz_rel_delta = round4._compute_pole_mean_bz(
        case, mesh_info["axis_lines"], b_nodal
    )
    mesh_stats = round3.measure_mesh_stats(mesh_info)

    record: dict[str, Any] = {
        "study": "energy",
        "tag": tag,
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "delta_m": float(delta_m),
        "delta_mm": float(delta_mm),
        "clearance_m": float(INITIAL_CLEARANCE_M + delta_m),
        "resolved": bool(use_resolved),
        "layer_overrides": [list(item) for item in overrides],
        "elements": mesh_stats["elements"],
        "nodes": mesh_stats["nodes"],
        "cell_size_min": mesh_stats["cell_size_min"],
        "cell_size_max": mesh_stats["cell_size_max"],
        "pole_axial_cells": mesh_stats["pole_axial_cells"],
        "wall_time_s": float(wall_time_s),
        "iterations": int(nl_iters),
        "final_relative_residual": float(nl_final_res),
        "converged": bool(nl_converged),
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_refined": pole_mean_bz_refined,
        "pole_mean_bz_rel_delta": pole_mean_bz_rel_delta,
        "electric_field_energy_j": float(electric_energy_j),
        "magnetic_field_energy_j": float(magnetic_energy_j),
        "magnetic_coenergy_j": float(magnetic_coenergy_j),
        "energy_method": ENERGY_METHOD_DESC,
        "displacement": DISPLACEMENT_DESC,
        "image_digest": str(digest),
        "solver_version": str(solver_version),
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
    delta_mm: float | None = None,
) -> int:
    """Read saved round-5 JSON records and print the requested analysis."""
    del kind
    try:
        records = round3._load_records(out_path)
        delta_m = None if delta_mm is None else float(delta_mm) / 1000.0
        print(analyse_energy(records, delta_m=delta_m))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-5 TEAM 20 studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_energy = subparsers.add_parser(
        "energy",
        help="run a displaced-pole 3000 AT solve with total magnetic energy/coenergy logging",
    )
    p_energy.add_argument("--tag", required=True, help="record tag")
    p_energy.add_argument(
        "--delta-mm",
        required=True,
        type=float,
        help="signed pole air-gap face displacement in mm (positive increases clearance)",
    )
    p_energy.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_energy.add_argument(
        "--resolved",
        action="store_true",
        help="use the round-3 resolved-clearance mesh family",
    )
    p_energy.add_argument(
        "--side-cell-mm",
        type=round3._positive_float,
        default=None,
        help=f"pole x/y element size in mm (implies --resolved; default {DEFAULT_SIDE_CELL_MM})",
    )
    p_energy.add_argument(
        "--gap-layers",
        type=round3._positive_int,
        default=None,
        help=f"clearance layers across the gap (implies --resolved; default {DEFAULT_GAP_LAYERS})",
    )
    p_energy.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_energy.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved round-5 JSON records without running Docker",
    )
    p_analyse.add_argument(
        "--kind",
        required=True,
        choices=("energy",),
        help="study kind to analyse",
    )
    p_analyse.add_argument("--out", required=True, type=Path, help="JSON record list path")
    p_analyse.add_argument(
        "--delta-mm",
        type=round3._positive_float,
        default=None,
        help="optional positive step size in mm to highlight with a SELECTED line",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-5 TEAM 20 study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "energy":
        return run_energy(
            tag=args.tag,
            delta_mm=args.delta_mm,
            out_path=args.out,
            resolved=args.resolved,
            side_cell_mm=args.side_cell_mm,
            gap_layers=args.gap_layers,
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "analyse":
        return run_analyse(
            kind=args.kind,
            out_path=args.out,
            delta_mm=args.delta_mm,
        )
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
