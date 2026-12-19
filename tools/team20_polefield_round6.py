#!/usr/bin/env python3
"""M7 Phase B3b round-6 TEAM 20 study runner and analyser.

Measures the pole-field mesh family at fixed clearance policy and 3000 AT:
whether ``pole_mean_Bz`` converges as the pole region's x and y element sizes
are scaled by ``scale`` (ratio 0.8 per level from the shipped 3.0 / 2.5 mm),
recording both the round-4 nodal force and the round-5 coenergy/energy totals
from the same converged solve.

1. ``level``: runs one nonlinear 3000 AT Elmer solve on the TEAM 20 assembly
   with only the pole region's x/y element sizes scaled by ``--scale``, with
   both ``Calculate Nodal Forces = Logical True`` and
   ``Separate Magnetic Energy = Logical True`` enabled on Solver 2.
2. ``analyse``: reads saved JSON record lists without running Docker, prints
   the mesh-family summary table, and evaluates coarse-to-fine convergence of
   ``pole_mean_Bz``.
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
import team20_force_round5 as round5  # noqa: E402
from magwave.cases import Case  # noqa: E402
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

BASE_EXCITATION_AT: float = 3000.0
FAMILY_RATIO: float = 0.8
FAMILY_SCALES: tuple[float, ...] = (1.0, 0.8, 0.64, 0.512, 0.4096)
SHIPPED_POLE_X_MM: float = 3.0
SHIPPED_POLE_Y_MM: float = 2.5

CLEARANCE_POLICY_DESC: str = (
    "Shipped default clearance policy: no layer overrides, one 1.6 mm layer "
    "across [0.025, 0.0266] m."
)
REFINEMENT_DESC: str = (
    "Pole region x and y element sizes scaled by scale from the shipped (3.0, 2.5) mm "
    "(ratio 0.8 per level); box geometry, pole z size, other regions, and clearance "
    "policy unchanged."
)
NODAL_METHOD_DESC: str = round4.NODAL_METHOD_DESC
ENERGY_METHOD_DESC: str = round5.ENERGY_METHOD_DESC

_MAX_OUTPUT_5_RE = re.compile(r"^([ \t]*)Max Output Level\s*=\s*5[ \t]*$", re.MULTILINE)
_MAX_OUTPUT_10_RE = re.compile(r"^([ \t]*)Max Output Level\s*=\s*10[ \t]*$", re.MULTILINE)
_MGDYN_CALC_RE = re.compile(
    r'^(?P<indent>[ \t]*)Equation\s*=\s*"MGDynamicsCalc"[ \t]*$', re.MULTILINE
)
_SEPARATE_ENERGY_RE = re.compile(
    r"^\s*Separate Magnetic Energy\s*=\s*Logical\s+True[ \t]*$", re.MULTILINE
)
_NODAL_FORCES_RE = re.compile(
    r"^\s*Calculate Nodal Forces\s*=\s*Logical\s+True[ \t]*$", re.MULTILINE
)
_COMPONENT_RE = re.compile(r"^[ \t]*Component\b.*$", re.MULTILINE)
_END_LINE_RE = re.compile(r"^\s*End[ \t]*$", re.MULTILINE)


def _require_finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def _family_level(scale: float) -> int:
    for idx, fam_scale in enumerate(FAMILY_SCALES):
        if abs(scale - fam_scale) <= 1e-9:
            return idx
    return -1


def scale_pole_element_size(case: Case, scale: float) -> Case:
    """Return a copy of ``case`` with only the pole region's x and y element sizes scaled."""
    s = _require_finite_positive(scale, "scale")
    if case.assembly is None:
        raise ValueError(f"{case.name}: expected an assembly case")

    pole_regions = [reg for reg in case.assembly.regions if reg.name == "pole"]
    if len(pole_regions) != 1:
        raise ValueError(
            f"{case.name}: expected exactly one 'pole' region, found {len(pole_regions)}"
        )

    pole_es = pole_regions[0].element_size
    if isinstance(pole_es, str | bytes) or not isinstance(pole_es, Sequence) or len(pole_es) != 3:
        raise ValueError(
            f"{case.name}: pole region element_size must be a 3-sequence of positive numbers, "
            f"got {pole_es!r}"
        )
    ex = _require_finite_positive(pole_es[0], "pole.element_size[0]")
    ey = _require_finite_positive(pole_es[1], "pole.element_size[1]")
    ez = _require_finite_positive(pole_es[2], "pole.element_size[2]")

    new_es = (ex, ey, ez) if s == 1.0 else (ex * s, ey * s, ez)
    updated_regions = tuple(
        replace(reg, element_size=new_es) if reg.name == "pole" else reg
        for reg in case.assembly.regions
    )
    return replace(case, assembly=replace(case.assembly, regions=updated_regions))


def decorate_study_sif(
    sif_text: str,
    *,
    body_id: int = 2,
    component_name: str = "pole",
) -> str:
    """Enable both Solver 2 energy logging and nodal-force output in an Elmer SIF deck."""
    if isinstance(body_id, bool) or not isinstance(body_id, int) or body_id < 1:
        raise ValueError(f"body_id must be an integer >= 1, got {body_id!r}")
    if not isinstance(component_name, str) or not component_name.strip():
        raise ValueError(f"component_name must be a non-empty string, got {component_name!r}")
    clean_name = component_name.strip()

    if _MAX_OUTPUT_5_RE.search(sif_text) is not None:
        out = _MAX_OUTPUT_5_RE.sub(r"\g<1>Max Output Level = 10", sif_text, count=1)
    elif _MAX_OUTPUT_10_RE.search(sif_text) is not None:
        out = sif_text
    else:
        raise ValueError("SIF is missing 'Max Output Level = 5' or 'Max Output Level = 10'")

    calc_match = _MGDYN_CALC_RE.search(out)
    if calc_match is None:
        raise ValueError("SIF is missing Solver 2 marker 'Equation = \"MGDynamicsCalc\"'")

    end_match = _END_LINE_RE.search(out, calc_match.end())
    solver2_slice = out[calc_match.start() : (end_match.start() if end_match else len(out))]
    indent = calc_match.group("indent")
    to_insert: list[str] = []
    if _SEPARATE_ENERGY_RE.search(solver2_slice) is None:
        to_insert.append(f"\n{indent}Separate Magnetic Energy = Logical True")
    if _NODAL_FORCES_RE.search(solver2_slice) is None:
        to_insert.append(f"\n{indent}Calculate Nodal Forces = Logical True")
    if to_insert:
        insert_pos = calc_match.end()
        out = out[:insert_pos] + "".join(to_insert) + out[insert_pos:]

    expected_lines = [
        "Component 1",
        f'Name = "{clean_name}"',
        f"Master Bodies(1) = {body_id}",
        "Calculate Magnetic Force = Logical True",
        "End",
    ]
    component_block = (
        "Component 1\n"
        f'  Name = "{clean_name}"\n'
        f"  Master Bodies(1) = {body_id}\n"
        "  Calculate Magnetic Force = Logical True\n"
        "End\n"
    )

    comp_matches = list(_COMPONENT_RE.finditer(out))
    if not comp_matches:
        return out.rstrip("\n") + "\n\n" + component_block
    if len(comp_matches) > 1:
        raise ValueError("SIF already contains multiple Component blocks")

    comp_start = comp_matches[0].start()
    comp_end_match = _END_LINE_RE.search(out, comp_matches[0].end())
    if comp_end_match is None:
        raise ValueError("SIF contains an unterminated Component block")
    existing_lines = [
        line.strip() for line in out[comp_start : comp_end_match.end()].splitlines() if line.strip()
    ]
    if existing_lines != expected_lines:
        raise ValueError("SIF already contains a different Component block")
    return out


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
    """Format a human-readable summary block for a round-6 pole-field study record."""
    study = str(record.get("study", "unknown"))
    tag = str(record["tag"])
    level_val = record.get("level")
    level_str = str(int(level_val)) if level_val is not None else "n/a"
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
        f"=== TEAM 20 Round-6 Study [{study}]: {tag} ===",
        f"  level                   : {level_str}",
        f"  scale                   : {scale_str}",
        f"  pole_element_size       : {pole_es_str}",
    ]
    if record.get("excitation_at") is not None:
        lines.append(f"  excitation_at           : {float(record['excitation_at']):g} AT")

    elements_str = _fmt_opt_int(record.get("elements"))
    nodes_str = _fmt_opt_int(record.get("nodes"))
    axial_str = _fmt_opt_int(record.get("pole_axial_cells"))
    lines.append(
        f"  mesh                    : {elements_str} hexes, {nodes_str} nodes "
        f"(cell range {round4._cell_range_mm_str(record)} mm, pole_axial_cells={axial_str})"
    )
    wall_raw = record.get("wall_time_s")
    lines.append(
        f"  wall_time_s             : {f'{float(wall_raw):.2f} s' if wall_raw is not None else 'n/a'}"
    )

    conv_val = record.get("converged", "n/a")
    iters_str = _fmt_opt_int(record.get("iterations"))
    res_raw = record.get("final_relative_residual")
    res_str = f"{float(res_raw):.3e}" if res_raw is not None else "n/a"
    lines.append(
        f"  convergence             : converged={conv_val} iterations={iters_str} "
        f"final_relative_residual={res_str}"
    )
    lines.append(f"  max_iterations          : {_fmt_opt_int(record.get('max_iterations'))}")

    bz_raw = record.get("pole_mean_bz")
    bz_ref_raw = record.get("pole_mean_bz_refined")
    bz_delta_raw = record.get("pole_mean_bz_rel_delta")
    bz_str = f"{float(bz_raw):+.6f} T" if bz_raw is not None else "n/a"
    bz_ref_str = f"{float(bz_ref_raw):+.6f} T" if bz_ref_raw is not None else "n/a"
    bz_delta_str = f"{float(bz_delta_raw) * 100.0:.4f}%" if bz_delta_raw is not None else "n/a"
    lines.append(
        f"  pole_mean_Bz            : {bz_str} (refined={bz_ref_str}, rel_delta={bz_delta_str})"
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
            f"  elmer_nodal_force       : {elmer_fz_str} ([{fx:+.6f}, {fy:+.6f}, {fz:+.6f}] N)"
        )
    else:
        lines.append(f"  elmer_nodal_force       : {elmer_fz_str}")

    vtu_fz_raw = record.get("vtu_nodal_force_sum_z")
    vtu_fz_str = f"{float(vtu_fz_raw):+.6f} N" if vtu_fz_raw is not None else "n/a"
    vtu_vec = record.get("vtu_nodal_force_sum_n")
    if isinstance(vtu_vec, Sequence) and not isinstance(vtu_vec, str | bytes) and len(vtu_vec) == 3:
        vx, vy, vz = (float(v) for v in vtu_vec)
        lines.append(
            f"  vtu_nodal_force_sum     : {vtu_fz_str} ([{vx:+.6f}, {vy:+.6f}, {vz:+.6f}] N)"
        )
    else:
        lines.append(f"  vtu_nodal_force_sum     : {vtu_fz_str}")

    lines.append(
        f"  Magnetic Field Energy   : "
        f"{_fmt_opt_float(record.get('magnetic_field_energy_j'), '.6E')} J"
    )
    lines.append(
        f"  Magnetic Coenergy       : {_fmt_opt_float(record.get('magnetic_coenergy_j'), '.6E')} J"
    )
    lines.append(
        f"  Electric Field Energy   : "
        f"{_fmt_opt_float(record.get('electric_field_energy_j'), '.6E')} J"
    )
    if "refinement" in record:
        lines.append(f"  refinement              : {record['refinement']}")
    if "clearance_policy" in record:
        lines.append(f"  clearance_policy        : {record['clearance_policy']}")
    if "energy_method" in record:
        lines.append(f"  energy_method           : {record['energy_method']}")
    if "nodal_method" in record:
        lines.append(f"  nodal_method            : {record['nodal_method']}")
    return "\n".join(lines)


def _pole_hx_m(rec: Mapping[str, Any]) -> float:
    pole_es = rec.get("pole_element_size_m")
    if isinstance(pole_es, Sequence) and not isinstance(pole_es, str | bytes) and len(pole_es) >= 1:
        return _require_finite_positive(
            pole_es[0], f"record[{rec.get('tag')!r}].pole_element_size_m[0]"
        )
    raise ValueError(f"record[{rec.get('tag')!r}] is missing pole_element_size_m")


def analyse_family(records: Sequence[Mapping[str, Any]]) -> str:
    """Analyse saved round-6 pole-field mesh family records without running Docker."""
    filtered = round4._filter_study_records(records, "polefield")
    if not filtered:
        return "POLE-FIELD FAMILY: no polefield records found"

    ordered = sorted(
        filtered,
        key=lambda rec: (
            -_pole_hx_m(rec),
            -float(rec.get("scale", 0.0)),
            str(rec.get("tag", "")),
        ),
    )

    lines = [
        "## Pole-field mesh family study (fixed clearance policy, 3000 AT)",
        (
            "| tag | level | scale | pole x/y (mm) | hexes | nodes | cell range (mm) | "
            "pole_axial_cells | iterations | final residual | wall (s) | pole_mean_Bz (T) | "
            "pole_mean_Bz_refined (T) | pole_mean_Bz_rel_delta (%) | elmer_nodal_force_z (N) | "
            "vtu_nodal_force_sum_z (N) | magnetic_field_energy_j (J) | magnetic_coenergy_j (J) |"
        ),
        (
            "| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: | ---: |"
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
            f"{_fmt_opt_float(rec.get('pole_mean_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('pole_mean_bz_refined'), '+.6f')} | "
            f"{_fmt_opt_pct(rec.get('pole_mean_bz_rel_delta'))} | "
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

    conv_records.sort(key=lambda r: (-_pole_hx_m(r), -float(r["scale"]), str(r.get("tag", ""))))

    lines.append("")
    lines.append("### Convergence analysis (pole_mean_Bz, coarse to fine)")
    lines.extend(duplicate_notes)

    hs = [_pole_hx_m(rec) for rec in conv_records]
    vs = [float(rec["pole_mean_bz"]) for rec in conv_records]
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
        return "\n".join(lines)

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

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-polefield-") as tmp:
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

    pole_mean_bz, pole_mean_bz_refined, pole_mean_bz_rel_delta = round4._compute_pole_mean_bz(
        case, mesh_info["axis_lines"], b_nodal
    )
    vtu_nodal_sum = round4.sum_nodal_force_over_box(points, nodal_force, pole_box)
    mesh_stats = round3.measure_mesh_stats(mesh_info)

    record: dict[str, Any] = {
        "study": "polefield",
        "tag": tag,
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "level": _family_level(scale_f),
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
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_refined": pole_mean_bz_refined,
        "pole_mean_bz_rel_delta": pole_mean_bz_rel_delta,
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
    }
    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def run_analyse(*, kind: str, out_path: Path) -> int:
    """Read saved round-6 JSON records and print the requested analysis."""
    del kind
    try:
        records = round3._load_records(out_path)
        print(analyse_family(records))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-6 TEAM 20 studies."""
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
        help="analyse saved round-6 JSON records without running Docker",
    )
    p_analyse.add_argument(
        "--kind",
        required=True,
        choices=("polefield",),
        help="study kind to analyse",
    )
    p_analyse.add_argument("--out", required=True, type=Path, help="JSON record list path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-6 TEAM 20 study runner."""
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
