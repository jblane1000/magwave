#!/usr/bin/env python3
"""M7 Phase B3b round-16 TEAM 20 gauge test (clearance ladder in the Lagrange gauge).

Re-runs the round-15 clearance ladder (r0..r3, the same round-2 meshes and round-14 merged closed
coil ``CoilSolver`` current model, Dirichlet 0.5 m outer wall, nonlinear tolerance 1e-5, max
iterations 40) in the Lagrange gauge with ``Use Piola Transform = Logical False``.

Subcommands:

1. ``build``: writes a ladder rung variant case JSON outside ``examples/`` and validates diffs,
   containment, mesh identity, and the Lagrange-gauge CoilSolver SIF transform.
2. ``run``: validates the rung, case, iteration cap, and wall-time cap before the
   ``MAGWAVE_TEAM20_SOLVE=1`` env gate and Docker, then runs one nonlinear 3000 AT Elmer solve
   (recording a ceiling record on wall-cap timeout or nonlinear non-convergence abort) and appends
   one record to the JSON list (analysis uses the last record per rung).
3. ``analyse``: reads saved JSON record lists without running Docker and prints the Stage 1
   reproducibility pin check, Stage 1 face quadrature comparison (Lagrange vs round-15 tree),
   Stage 2 clearance ladder tables, tree-vs-Lagrange contrast per rung, and the pre-declared
   decision-rule arithmetic and verdicts.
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
import team20_open_boundary as round13  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.elmer.engine import (  # noqa: E402
    ElmerEngine,
)
from magwave.engines.elmer.engine import (  # noqa: E402
    _trilinear_sample as _trilinear_sample,
)
from magwave.engines.elmer.force import (  # noqa: E402
    BoxBounds,
    box_force,
    pole_force_box,
    steel_mu_lookup,
)
from magwave.engines.elmer.mesh import (  # noqa: E402
    write_assembly_mesh as write_assembly_mesh,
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

STUDY: str = "gaugeladder"
RUNG_ORDER: tuple[str, ...] = cl.RUNG_ORDER
GAUGE: str = "lagrange"
PIOLA: bool = False
DEFAULT_WALL_CAP_S: float = 5400.0

DEFAULT_OUT_DIR: Path = ROOT / "build" / "team20-round16"
DEFAULT_RECORD_PATH: Path = DEFAULT_OUT_DIR / "records.json"
TEAM20_CASE_PATH: Path = round3.TEAM20_CASE_PATH

LADDER_RUNGS: dict[str, dict[str, Any]] = cl.LADDER_RUNGS
QUADRATURE_LIST: tuple[tuple[int, int], ...] = cl.QUADRATURE_LIST
RECORD_QUADRATURE_LIST: tuple[tuple[int, int], ...] = ((9, 5), (17, 9), (33, 17), (65, 33))
CLEARANCE_MM: float = cl.CLEARANCE_MM
SHIPPED_COIL_VOLUME_M3: float = cc.SHIPPED_COIL_VOLUME_M3

BASE_EXCITATION_AT: float = cl.BASE_EXCITATION_AT
TARGET_COIL_CURRENT_AT: float = cl.TARGET_COIL_CURRENT_AT

MEASURED_POLE_BZ: float = -1.75
FIELD_GATE_TOL: float = 0.045
FIELD_BAND_T: tuple[float, float] = (-1.82875, -1.67125)
MEASURED_YOKE_BZ: float = 0.36
MEASURED_FZ_MAG: float = 54.4
FORCE_GATE_TOL: float = 0.05
FORCE_BAND_N: tuple[float, float] = (51.68, 57.12)

MEASURED_PROBE_P1_BZ: float = 0.84
MEASURED_PROBE_P2_BZ: float = 0.63
PROBE_TOL: float = 0.05
PROBE_P1_BAND_T: tuple[float, float] = (0.798, 0.882)
PROBE_P2_BAND_T: tuple[float, float] = (0.5985, 0.6615)

QUADRATURE_SETTLE_TOL: float = 0.01
LADDER_FINEST_PAIR_TOL: float = 0.05
FIELD_SPREAD_TOL: float = 0.05
LOOP_CURRENT_TOL_A: float = 1e-3
LOOP_CURRENT_BAND_A: tuple[float, float] = (2999.999, 3000.001)
SYM_MACHINE_TOL_T: float = 1e-3
SYM_MX_MAX: float = 1.0

ROUND14_B0_LAGRANGE_REF: dict[str, float | int] = {
    "maxwell_force_z": -82.41777916693293,
    "pole_exact_bz": -1.768113336133054,
    "magnetic_field_energy_j": 0.4752628,
    "magnetic_coenergy_j": 1.147218,
    "m_x": 2.1714878159495576e-13,
    "symmetry_mean_abs_bx_plus_mirror_t": 1.2749028437724169e-14,
    "iterations": 7,
    "final_relative_residual": 3.7833236e-06,
    "wall_time_s": 596.6,
    "loop_current_a": 3000.00000000049,
}

ROUND15_TREE_REF: dict[str, dict[str, Any]] = {
    "r0": {
        "maxwell_force_z": -82.62630692883515,
        "maxwell_force_z_65x33": -88.41466134023892,
        "pole_exact_bz": -1.7682175555482644,
        "elements": 68850,
        "nodes": 74060,
        "symmetry_mean_abs_bx_plus_mirror_t": 6.837264e-04,
        "m_x": 0.002564,
    },
    "r1": {
        "maxwell_force_z": -69.99589828127749,
        "maxwell_force_z_65x33": -75.19005194393137,
        "pole_exact_bz": -1.8365251096683963,
        "elements": 99640,
        "nodes": 106272,
    },
    "r2": {
        "maxwell_force_z": -84.60623538625313,
        "maxwell_force_z_65x33": -97.90493447707904,
        "pole_exact_bz": -1.8757506335277039,
        "elements": 147392,
        "nodes": 156000,
    },
    "r3": {
        "maxwell_force_z": -68.78561133807581,
        "maxwell_force_z_65x33": -79.82610195542009,
        "pole_exact_bz": -1.7617689201586166,
        "elements": 235467,
        "nodes": 247312,
        "symmetry_mean_abs_bx_plus_mirror_t": 5.450271e-02,
        "symmetry_max_abs_bx_plus_mirror_t": 2.755609,
        "m_x": -3.705779,
    },
}

ROUND15_TREE_SUMMARY: dict[str, float] = {
    "ratio": -0.923499,
    "two_finest_rel": 0.229999,
    "r3_sym_mean_t": 5.450271e-02,
    "r3_sym_max_t": 2.755609,
    "r3_m_x": -3.705779,
}

ROUND15_TREE_QUADRATURE: dict[tuple[int, int], float] = {
    (9, 5): -82.62630692883515,
    (13, 7): -79.85897575567904,
    (17, 9): -80.13851983162908,
    (21, 11): -82.63724439107527,
    (25, 13): -84.8505602681043,
    (33, 17): -87.9441012231171,
    (65, 33): -88.41466134023892,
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

GEOMETRY_DESC: str = (
    "TEAM 20 round-16 gauge test: round-15 clearance ladder under the round-14 divergence-free "
    "coil current (one merged closed coil body 'coil', CoilSolver 3000 A, Lagrange gauge, "
    "Use Piola Transform = Logical False, Dirichlet AV = 0 outer wall on the shipped 0.5 m box) "
    "over the round-2 clearance ladder and round-3 face quadrature list."
)
CLEARANCE_POLICY_DESC: str = (
    "Round-2 clearance ladder in the Lagrange gauge (Piola = False): r0 shipped (1 layer, no "
    "override); r1/r2/r3 pole x/y 1.75 / 1.1667 / 0.7778 mm with z clearance [0.025, 0.0266] "
    "overridden to 3 / 5 / 7 layers."
)

PREDECLARED_RULE_TEXT: str = (
    "The tree gauge was the cause of the ladder non-convergence if the Lagrange ladder is monotone or "
    "shows an observed order (convergence ratio > 0, order >= 1) with the two finest rungs <= 5 % of "
    "the finest value apart (Richardson limit F_inf reported against 54.4 N) - the round-15 tree ladder "
    "being non-monotone (ratio -0.923499). The gauge is not the cause if the Lagrange ladder is also "
    "non-monotone (ratio <= 0) or the two finest rungs differ by more than 5 % - record ratio, spread "
    "and finest value. Also report the tree-vs-Lagrange contrast per rung (r0 0.25 % in Fz known from "
    "round 14): does the gauge gap grow with refinement? And report the Lagrange field per rung: "
    "pole_exact_bz vs -1.75 T, probes P1/P2 vs 0.84 / 0.63 T, symmetry mean and max, and m_x (expect "
    "machine precision; if r3 loses symmetry in the Lagrange gauge too, the symmetry loss is not the "
    "gauge). The 5 % force gate [51.68, 57.12] N and the strict xfail stay unchanged whatever the "
    "numbers read; a pass inside the band is recorded, not applied."
)

_FACE_ORDER: tuple[str, ...] = ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max")
_BODY_BLOCK_RE = re.compile(r"(?ms)^Body\s+\d+[ \t]*\n.*?^End[ \t]*$")
_COIL_NAME_RE = re.compile(r'^[ \t]*Name\s*=\s*"coil"[ \t]*$', re.MULTILINE)
_EQ1_LINE_RE = re.compile(r"^[ \t]*Equation\s*=\s*1[ \t]*$", re.MULTILINE)
_EQ2_LINE_RE = re.compile(r"^[ \t]*Equation\s*=\s*2[ \t]*$", re.MULTILINE)

_REQUIRED_SIF_MARKERS: tuple[str, ...] = (
    "Solver 4",
    'Procedure = "CoilSolver" "CoilSolver"',
    "Desired Coil Current = Real 3000.0",
    "Coil Closed = Logical True",
    "Coil Normal(3) = Real 0.0 0.0 1.0",
    "Normalize Coil Current = Logical False",
    "Calculate Coil Current = Logical True",
    "Calculate Elemental Fields = Logical True",
    "Use Elemental CoilCurrent = Logical True",
    "Equation 2\n  Active Solvers(4) = 1 2 3 4\nEnd",
    "Fix Input Current Density = Logical false",
    "Use Tree Gauge = Logical False",
    "Use Lagrange Gauge = Logical True",
    "Use Piola Transform = Logical False",
)

_FORBIDDEN_SIF_MARKERS: tuple[str, ...] = (
    "Use Tree Gauge = Logical True",
    "Use Lagrange Gauge = Logical False",
    "Use Piola Transform = Logical True",
    "Piola = Logical True",
    "Body Force",
)


# ------------------------------------------------ 1. variant composition & SIF


def default_case_path(rung: str) -> Path:
    """Return the default variant case JSON path for ``rung``."""
    cl._require_rung(rung)
    return DEFAULT_OUT_DIR / f"{rung}-case.json"


layer_overrides_for_rung = cl.layer_overrides_for_rung


def build_gauge_variant_dict(
    rung: str,
    shipped_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the merged-coil round-16 variant case dict for ``rung`` without mutating inputs."""
    return cl.build_ladder_variant_dict(rung, shipped_dict)


def validate_gauge_case(
    rung: str,
    case_dict_or_text: Path | str | Mapping[str, Any],
    *,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> dict[str, Any]:
    """Validate a round-16 gauge-ladder case and pin its mesh identity without Docker."""
    info = cl.validate_ladder_case(
        rung,
        case_dict_or_text,
        image=image,
        allow_pull=allow_pull,
        max_iterations=max_iterations,
    )
    return {**info, "gauge": GAUGE}


def validate_gauge_sif(sif_text: str) -> dict[str, bool]:
    """Verify CoilSolver, Equation 2, Lagrange-gauge, Piola-False, and no-Body-Force markers."""
    if not isinstance(sif_text, str):
        raise ValueError(f"sif_text must be a str, got {type(sif_text).__name__}")
    for marker in _REQUIRED_SIF_MARKERS:
        if marker not in sif_text:
            raise ValueError(f"transformed SIF is missing required marker {marker!r}")
    for forbidden in _FORBIDDEN_SIF_MARKERS:
        if forbidden in sif_text:
            raise ValueError(f"transformed SIF contains forbidden marker {forbidden!r}")

    body_matches = [
        m for m in _BODY_BLOCK_RE.finditer(sif_text) if _COIL_NAME_RE.search(m.group(0))
    ]
    if len(body_matches) != 1:
        raise ValueError(
            f'expected exactly 1 Body block with Name = "coil", found {len(body_matches)}'
        )
    coil_block = body_matches[0].group(0)
    if _EQ2_LINE_RE.search(coil_block) is None:
        raise ValueError('coil Body block is missing "Equation = 2"')
    if _EQ1_LINE_RE.search(coil_block) is not None:
        raise ValueError('coil Body block must not retain "Equation = 1"')

    return {
        "has_coil_solver": True,
        "has_equation_2": True,
        "has_elemental_coilcurrent": True,
        "has_lagrange_gauge": True,
        "piola_false": True,
        "body_force_removed": True,
    }


def gauge_sif(rung: str, sif_text: str) -> str:
    """Apply the round-14 CoilSolver/Lagrange-gauge SIF transform via round-14 helpers."""
    cl._require_rung(rung)
    if not isinstance(sif_text, str):
        raise ValueError(f"sif_text must be a str, got {type(sif_text).__name__}")
    transformed = cc.coil_current_sif(
        cc.decorate_study_sif(sif_text),
        mechanism="coil",
        gauge=GAUGE,
    )
    validate_gauge_sif(transformed)
    return transformed


def write_gauge_case(
    *,
    rung: str,
    out_path: Path,
    shipped_path: Path = TEAM20_CASE_PATH,
) -> dict[str, Any]:
    """Write a validated round-16 gauge-ladder variant case JSON outside ``examples/``."""
    info = cl.write_ladder_case(rung=rung, out_path=out_path, shipped_path=shipped_path)
    variant_case: Case = info["case"]
    engine: ElmerEngine = info["engine"]
    with tempfile.TemporaryDirectory(prefix="magwave-round16-deckcheck-") as tmp:
        _mesh_info, sif_text, _kind = engine._prepare_assembly(variant_case, Path(tmp) / "mesh")
    transformed = gauge_sif(rung, sif_text)
    deck_summary = validate_gauge_sif(transformed)
    return {
        **info,
        "gauge": GAUGE,
        "deck_summary": deck_summary,
    }


# ------------------------------------------------ 2. quadrature, Docker & run


def evaluate_quadrature_sweep(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]],
    b_nodal: np.ndarray,
    rung: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate Maxwell ``pole_force_box`` across the rung's round-16 quadrature list."""
    cl._require_rung(rung)
    if rung == "r0":
        return cl.evaluate_quadrature_sweep(case, axis_lines, b_nodal, rung)

    assert case.assembly is not None
    mw_box: BoxBounds = pole_force_box(case.assembly)
    mu_at = steel_mu_lookup(case.assembly)

    entries: list[dict[str, Any]] = []
    entry_9x5: dict[str, Any] | None = None
    for pair in RECORD_QUADRATURE_LIST:
        rep = box_force(axis_lines, b_nodal, mw_box, samples=pair, mu_at=mu_at, refine=True)
        entry = {
            "samples": [int(pair[0]), int(pair[1])],
            "force_z": float(rep.force_z),
            "force_n": [float(v) for v in rep.force_n],
            "force_refined_z": float(rep.force_refined_n[2]),
            "quadrature_rel_delta": float(rep.quadrature_rel_delta),
            "force_faces": {face.name: float(face.force_n[2]) for face in rep.faces},
            "force_face_in_steel": {face.name: bool(face.in_steel) for face in rep.faces},
            "mu_model": str(rep.mu_model),
            "box": [list(b) for b in mw_box],
        }
        entries.append(entry)
        if pair == (9, 5):
            entry_9x5 = entry

    entries.sort(
        key=lambda item: (
            int(item["samples"][0]) * int(item["samples"][1]),
            int(item["samples"][0]),
            int(item["samples"][1]),
        )
    )
    assert entry_9x5 is not None
    return entries, entry_9x5


_INFO2_LINE_RE = re.compile(r"^\s*\*\*\s*INFO\(2\)\s*=\s*([+-]?\d+)\s*$")


def solver_failure_from_log(log_text: str) -> str | None:
    """Return a single-line reason if ``log_text`` reports a linear solver error return."""
    if not isinstance(log_text, str):
        raise ValueError(f"log_text must be a str, got {type(log_text).__name__}")
    lines = log_text.splitlines()
    for idx, line in enumerate(lines):
        if "** ERROR RETURN ** FROM" not in line:
            continue
        first = " ".join(line.split())
        info2: str | None = None
        for nxt in lines[idx + 1 :]:
            if not nxt.strip():
                continue
            match = _INFO2_LINE_RE.match(nxt)
            if match is not None:
                info2 = match.group(1)
            break
        if info2 is not None:
            return f"linear_solver_failed: {first} (INFO(2)= {info2})"
        return f"linear_solver_failed: {first}"
    return None


def is_null_field(b_nodal: Any) -> bool:
    """Return True when the nodal magnetic flux density array is identically zero."""
    try:
        arr = np.asarray(b_nodal, dtype=np.float64)
    except TypeError as exc:
        raise ValueError(f"b_nodal must be numeric array-like: {exc}") from exc
    if arr.ndim not in (2, 4) or arr.shape[-1] != 3:
        raise ValueError(f"b_nodal must have shape (n, 3) or (nx, ny, nz, 3), got {arr.shape}")
    if arr.size == 0:
        raise ValueError("b_nodal must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("b_nodal contains non-finite values")
    return bool(np.max(np.abs(arr)) == 0.0)


def _docker_run_cmd(workdir: Path, image: str, script: str, container_name: str) -> list[str]:
    cmd = list(cc._docker_run_cmd(workdir, image, script))
    rm_idx = cmd.index("--rm")
    cmd[rm_idx + 1 : rm_idx + 1] = ["--name", container_name]
    return cmd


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
    fields = dict(cl._ceiling_null_fields())
    fields.pop("repro_maxwell_force_z_delta_n", None)
    fields.pop("repro_pole_exact_bz_delta_t", None)
    for _rec_key, delta_key, _unit, _fmt in _PIN_SPEC:
        fields[delta_key] = None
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
    if rung != "r0":
        return {delta_key: None for _rec_key, delta_key, _unit, _fmt in _PIN_SPEC}
    measured = {
        "maxwell_force_z": maxwell_force_z,
        "pole_exact_bz": pole_exact_bz,
        "magnetic_field_energy_j": magnetic_field_energy_j,
        "magnetic_coenergy_j": magnetic_coenergy_j,
        "m_x": m_x,
        "symmetry_mean_abs_bx_plus_mirror_t": sym_mean_t,
    }
    return {
        delta_key: float(measured[rec_key] - float(ROUND14_B0_LAGRANGE_REF[rec_key]))
        for rec_key, delta_key, _unit, _fmt in _PIN_SPEC
    }


def run_rung(
    *,
    rung: str,
    out_path: Path,
    case_path: Path | None = None,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
    wall_cap_s: float = DEFAULT_WALL_CAP_S,
) -> int:
    """Validate and run one round-16 Lagrange-gauge ladder solve, appending one record."""
    try:
        cl._require_rung(rung)
        cl._require_int_ge(max_iterations, 1, "max_iterations")
        cap_s = cl._require_finite_float(wall_cap_s, "wall_cap_s")
        if cap_s <= 0.0:
            raise ValueError(f"wall_cap_s must be > 0, got {cap_s!r}")
        if case_path is None:
            variant_source: Path | Mapping[str, Any] = build_gauge_variant_dict(rung)
        else:
            variant_source = case_path
        validated = validate_gauge_case(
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
            "to run the round-16 gauge-ladder solve"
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
    container_name = f"magwave-round16-{rung}-{os.getpid()}"
    assert variant_case.assembly is not None

    try:
        with tempfile.TemporaryDirectory(prefix="magwave-elmer-round16-") as tmp:
            workdir = Path(tmp)
            os.chmod(workdir, 0o777)  # noqa: S103
            mesh_dir = workdir / "mesh"
            mesh_dir.mkdir()
            os.chmod(mesh_dir, 0o777)  # noqa: S103

            mesh_info, sif_text, _kind = engine._prepare_assembly(variant_case, mesh_dir)
            study_sif = gauge_sif(rung, sif_text)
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
                    _docker_run_cmd(workdir, image, script, container_name),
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

            solver_failure = solver_failure_from_log(log_text)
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
            if is_null_field(b_nodal):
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
            h_nodal = vectors["magnetic field strength"]
            nodal_force = vectors["nodal force"]
            axis_lines = mesh_info["axis_lines"]

            shipped_case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
            ship_merge = cc.coil_merge_info(shipped_case)
            j_cell = cc.cell_field_from_vtu(vtu_path, "coilcurrent e", mesh_info)
            div = cc.cell_face_flux_divergence(axis_lines, j_cell)
            cuts = cc.mid_arm_cut_currents(axis_lines, j_cell, ship_merge)

            pole_metrics = cc.compute_pole_field_metrics(variant_case, axis_lines, b_nodal)
            yoke_bz, yoke_bz_refined, yoke_bz_rel_delta = cc.compute_yoke_mean_bz_metrics(
                variant_case, axis_lines, b_nodal
            )
            probe_metrics = cl.evaluate_probes(variant_case, axis_lines, b_nodal)
            sweep_entries, entry_9x5 = evaluate_quadrature_sweep(
                variant_case, axis_lines, b_nodal, rung
            )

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
                maxwell_force_z=float(entry_9x5["force_z"]),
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
                    "quadrature_sweep": sweep_entries,
                    "maxwell_box": entry_9x5["box"],
                    "maxwell_samples": [9, 5],
                    "maxwell_force_n": entry_9x5["force_n"],
                    "maxwell_force_z": entry_9x5["force_z"],
                    "maxwell_force_refined_z": entry_9x5["force_refined_z"],
                    "maxwell_quadrature_rel_delta": entry_9x5["quadrature_rel_delta"],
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

successive_relative_changes = cl.successive_relative_changes
is_monotone = cl.is_monotone
richardson_estimate = cl.richardson_estimate
probe_evaluation = cl.probe_evaluation
check_loop_current = cl.check_loop_current


def is_completed_rung(record: Mapping[str, Any] | None) -> bool:
    """Return True when ``record`` represents a completed, non-ceiling solve."""
    if record is None or not isinstance(record, Mapping):
        return False
    if record.get("ceiling_reason"):
        return False
    if record.get("converged") is False:
        return False
    return cl._finite_number(record.get("maxwell_force_z")) is not None


def _ceiling_label(record: Mapping[str, Any]) -> str:
    reason = record.get("ceiling_reason")
    if reason:
        return str(reason)
    if record.get("converged") is False:
        return "not_converged"
    return "incomplete"


def _latest_by_rung(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    latest: dict[str, Mapping[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        if rec.get("study") != STUDY:
            continue
        tag = rec.get("tag") or rec.get("rung")
        if isinstance(tag, str) and tag in LADDER_RUNGS:
            latest[tag] = rec
    return latest


def pin_evaluation(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compare an r0 Lagrange record against ``ROUND14_B0_LAGRANGE_REF`` without raising."""
    quantities: dict[str, dict[str, Any]] = {}
    lines: list[str] = []
    if record is None:
        lines.append("MISSING RUNG: r0 record not present for Stage 1 reproducibility pin check.")
        for rec_key, _delta_key, unit, _fmt in _PIN_SPEC:
            quantities[rec_key] = {
                "value": None,
                "reference": float(ROUND14_B0_LAGRANGE_REF[rec_key]),
                "delta": None,
                "tolerance": float(PIN_TOLS[rec_key]),
                "ok": False,
                "status": "n/a",
                "unit": unit,
            }
        return {
            **quantities,
            "quantities": quantities,
            "overall_ok": False,
            "status": "MISSING",
            "lines": lines,
        }

    overall_ok = True
    lines.extend(
        [
            "| quantity | measured | round-14 ref | delta | tol | status |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for rec_key, _delta_key, unit, fmt in _PIN_SPEC:
        ref = float(ROUND14_B0_LAGRANGE_REF[rec_key])
        tol = float(PIN_TOLS[rec_key])
        raw_val = (
            _extract_mx(record) if rec_key == "m_x" else cl._finite_number(record.get(rec_key))
        )
        if raw_val is None:
            delta: float | None = None
            ok = False
            status = "DRIFT"
            overall_ok = False
            lines.append(
                f"| {rec_key} ({unit}) | n/a | {format(ref, fmt)} | n/a | {tol:.1e} | {status} |"
            )
        else:
            delta = float(raw_val - ref)
            ok = abs(delta) <= tol
            status = "PIN OK" if ok else "DRIFT"
            if not ok:
                overall_ok = False
            lines.append(
                f"| {rec_key} ({unit}) | {format(raw_val, fmt)} | {format(ref, fmt)} | "
                f"{delta:+.6e} | {tol:.1e} | {status} |"
            )
        quantities[rec_key] = {
            "value": raw_val,
            "reference": ref,
            "delta": delta,
            "tolerance": tol,
            "ok": bool(ok),
            "status": status,
            "unit": unit,
        }

    overall_status = "PIN OK" if overall_ok else "DRIFT"
    lines.append(f"overall pin status: {overall_status}")
    return {
        **quantities,
        "quantities": quantities,
        "overall_ok": bool(overall_ok),
        "status": overall_status,
        "lines": lines,
    }


def _extract_mx(record: Mapping[str, Any]) -> float | None:
    return cl._extract_mx(record)


def _sweep_map(record: Mapping[str, Any] | None) -> dict[tuple[int, int], Mapping[str, Any]]:
    return cl._sweep_map(record)


def _sweep_force_z(record: Mapping[str, Any], pair: tuple[int, int]) -> float | None:
    return cl._sweep_force_z(record, pair)


def tree_lagrange_contrast(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare Lagrange records against the round-15 tree-gauge ladder record per rung."""
    latest = _latest_by_rung(records)
    present_rungs = [r for r in RUNG_ORDER if r in latest]
    completed_rungs = [r for r in present_rungs if is_completed_rung(latest[r])]
    ceiling_rungs = {
        r: _ceiling_label(latest[r]) for r in present_rungs if not is_completed_rung(latest[r])
    }
    lines: list[str] = []

    if not present_rungs:
        lines.append("MISSING RUNG: no round-16 records present for tree-vs-Lagrange contrast.")
        return {
            "per_rung": {},
            "ceiling_rungs": {},
            "force_rel_grows": None,
            "field_rel_grows": None,
            "lines": lines,
        }

    lines.extend(
        [
            "Known round-14 r0 gap (Lagrange vs tree): 0.25% in Fz and 0.006% in pole field.",
            "",
            (
                "| rung | tree Fz (9,5) (N) | Lagrange Fz (9,5) (N) | L - T (N) | "
                "force_rel (%) | tree pole Bz (T) | Lagrange pole Bz (T) | L - T (T) | "
                "field_rel (%) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    per_rung: dict[str, dict[str, Any]] = {}
    for rung in present_rungs:
        rec = latest[rung]
        ref = ROUND15_TREE_REF[rung]
        fz_t = float(ref["maxwell_force_z"])
        pole_t = float(ref["pole_exact_bz"])
        if rung not in completed_rungs:
            per_rung[rung] = {
                "tree_fz": fz_t,
                "lagrange_fz": None,
                "force_diff_n": None,
                "force_rel": None,
                "tree_pole_bz": pole_t,
                "lagrange_pole_bz": None,
                "field_diff_t": None,
                "field_rel": None,
                "ceiling_reason": ceiling_rungs[rung],
            }
            lines.append(
                f"| {rung} | {fz_t:+.6f} | n/a | n/a | n/a | {pole_t:+.6f} | n/a | n/a | n/a |"
            )
            continue

        fz_l = cl._finite_number(rec.get("maxwell_force_z"))
        pole_l_raw = cl._finite_number(rec.get("pole_exact_bz"))
        pole_l = None if (pole_l_raw is None or pole_l_raw == 0.0) else pole_l_raw

        fz_diff = (fz_l - fz_t) if fz_l is not None else None
        force_rel = (abs(abs(fz_l) - abs(fz_t)) / abs(fz_t)) if fz_l is not None else None
        pole_diff = (pole_l - pole_t) if pole_l is not None else None
        field_rel = (abs(pole_l - pole_t) / abs(pole_t)) if pole_l is not None else None

        per_rung[rung] = {
            "tree_fz": fz_t,
            "lagrange_fz": fz_l,
            "force_diff_n": fz_diff,
            "force_rel": force_rel,
            "tree_pole_bz": pole_t,
            "lagrange_pole_bz": pole_l,
            "field_diff_t": pole_diff,
            "field_rel": field_rel,
        }
        lines.append(
            f"| {rung} | {fz_t:+.6f} | {_fmt_opt_float(fz_l, '+.6f')} | "
            f"{_fmt_opt_float(fz_diff, '+.6f')} | {_fmt_opt_pct(force_rel)} | "
            f"{pole_t:+.6f} | {_fmt_opt_float(pole_l, '+.6f')} | "
            f"{_fmt_opt_float(pole_diff, '+.6f')} | {_fmt_opt_pct(field_rel)} |"
        )

    for rung, reason in ceiling_rungs.items():
        lines.append(f"CEILING: {rung} ({reason}) — excluded from numeric contrast and trend")

    finer_force = [
        r
        for r in ("r1", "r2", "r3")
        if r in completed_rungs and per_rung[r]["force_rel"] is not None
    ]
    finer_field = [
        r
        for r in ("r1", "r2", "r3")
        if r in completed_rungs and per_rung[r]["field_rel"] is not None
    ]

    force_rel_grows: bool | None = None
    if "r0" in completed_rungs and per_rung["r0"]["force_rel"] is not None and finer_force:
        finest_f = finer_force[-1]
        force_rel_grows = bool(per_rung[finest_f]["force_rel"] > per_rung["r0"]["force_rel"])
        lines.append(
            f"force_rel trend (r0 -> {finest_f}): "
            f"{per_rung['r0']['force_rel'] * 100.0:.4f}% -> "
            f"{per_rung[finest_f]['force_rel'] * 100.0:.4f}% "
            f"(force_rel_grows={force_rel_grows})"
        )

    field_rel_grows: bool | None = None
    if "r0" in completed_rungs and per_rung["r0"]["field_rel"] is not None and finer_field:
        finest_b = finer_field[-1]
        field_rel_grows = bool(per_rung[finest_b]["field_rel"] > per_rung["r0"]["field_rel"])
        lines.append(
            f"field_rel trend (r0 -> {finest_b}): "
            f"{per_rung['r0']['field_rel'] * 100.0:.4f}% -> "
            f"{per_rung[finest_b]['field_rel'] * 100.0:.4f}% "
            f"(field_rel_grows={field_rel_grows})"
        )

    # Symmetry contrast (highlighting tree r3 loss vs Lagrange r3)
    lines.extend(["", "#### Symmetry contrast (tree round-15 vs Lagrange round-16)"])
    lines.append(
        "| rung | tree sym mean (T) | tree sym max (T) | tree m_x (A m^2) | "
        "Lagrange sym mean (T) | Lagrange sym max (T) | Lagrange m_x (A m^2) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rung in present_rungs:
        rec = latest[rung]
        ref = ROUND15_TREE_REF[rung]
        if rung not in completed_rungs:
            lines.append(
                f"| {rung} | "
                f"{_fmt_opt_float(ref.get('symmetry_mean_abs_bx_plus_mirror_t'), '.6e')} | "
                f"{_fmt_opt_float(ref.get('symmetry_max_abs_bx_plus_mirror_t'), '.6e')} | "
                f"{_fmt_opt_float(ref.get('m_x'), '+.6e')} | n/a | n/a | n/a |"
            )
            continue
        lines.append(
            f"| {rung} | "
            f"{_fmt_opt_float(ref.get('symmetry_mean_abs_bx_plus_mirror_t'), '.6e')} | "
            f"{_fmt_opt_float(ref.get('symmetry_max_abs_bx_plus_mirror_t'), '.6e')} | "
            f"{_fmt_opt_float(ref.get('m_x'), '+.6e')} | "
            f"{_fmt_opt_float(rec.get('symmetry_mean_abs_bx_plus_mirror_t'), '.6e')} | "
            f"{_fmt_opt_float(rec.get('symmetry_max_abs_bx_plus_mirror_t'), '.6e')} | "
            f"{_fmt_opt_float(_extract_mx(rec), '+.6e')} |"
        )
    if "r3" in ceiling_rungs:
        lines.append(
            f"Tree r3 reference: sym mean = {ROUND15_TREE_SUMMARY['r3_sym_mean_t']:.6e} T, "
            f"sym max = {ROUND15_TREE_SUMMARY['r3_sym_max_t']:.6f} T, "
            f"m_x = {ROUND15_TREE_SUMMARY['r3_m_x']:+.6f} A m^2 "
            f"(Lagrange r3 CEILING: {ceiling_rungs['r3']})"
        )
    elif "r3" not in latest:
        lines.append(
            f"Tree r3 reference: sym mean = {ROUND15_TREE_SUMMARY['r3_sym_mean_t']:.6e} T, "
            f"sym max = {ROUND15_TREE_SUMMARY['r3_sym_max_t']:.6f} T, "
            f"m_x = {ROUND15_TREE_SUMMARY['r3_m_x']:+.6f} A m^2 (Lagrange r3 missing)"
        )

    return {
        "per_rung": per_rung,
        "ceiling_rungs": ceiling_rungs,
        "force_rel_grows": force_rel_grows,
        "field_rel_grows": field_rel_grows,
        "lines": lines,
    }


def analyse_quadrature(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Analyse the Stage 1 r0 face quadrature sweep beside the round-15 tree values."""
    latest = _latest_by_rung(records)
    r0 = latest.get("r0")
    lines: list[str] = []

    tree_vals = [ROUND15_TREE_QUADRATURE[p] for p in QUADRATURE_LIST]
    tree_q33_65 = successive_relative_changes(
        [ROUND15_TREE_QUADRATURE[(33, 17)], ROUND15_TREE_QUADRATURE[(65, 33)]]
    )[0]
    tree_mono = is_monotone(tree_vals)

    if r0 is None:
        lines.append("MISSING RUNG: r0 record not present for Stage 1 quadrature comparison.")
        lines.append(
            f"Round-15 tree reference: (33,17)->(65,33) = {tree_q33_65 * 100.0:.4f}%, "
            f"monotone={tree_mono}"
        )
        return {
            "present": False,
            "monotone": None,
            "f_33x17": None,
            "f_65x33": None,
            "q33_to_65_rel": None,
            "finest_successive_rel": None,
            "settled": None,
            "tree_q33_to_65_rel": tree_q33_65,
            "tree_monotone": tree_mono,
            "lines": lines,
        }

    smap = _sweep_map(r0)
    if not smap:
        lines.append("MISSING RUNG: r0 record has no quadrature_sweep entries.")
        lines.append(
            f"Round-15 tree reference: (33,17)->(65,33) = {tree_q33_65 * 100.0:.4f}%, "
            f"monotone={tree_mono}"
        )
        return {
            "present": False,
            "monotone": None,
            "f_33x17": None,
            "f_65x33": None,
            "q33_to_65_rel": None,
            "finest_successive_rel": None,
            "settled": None,
            "tree_q33_to_65_rel": tree_q33_65,
            "tree_monotone": tree_mono,
            "lines": lines,
        }

    ordered_pairs = sorted(smap.keys(), key=lambda p: (p[0] * p[1], p[0], p[1]))
    lag_vals: list[float] = []
    all_finite = True
    for p in ordered_pairs:
        v = cl._finite_number(smap[p].get("force_z"))
        if v is None:
            all_finite = False
        else:
            lag_vals.append(v)

    succ_rel: list[float | None] = [None] * len(ordered_pairs)
    if all_finite and len(lag_vals) >= 2 and all(abs(v) > 0.0 for v in lag_vals[1:]):
        for idx, rel in enumerate(successive_relative_changes(lag_vals), start=1):
            succ_rel[idx] = rel

    lines.extend(
        [
            (
                "| samples | samples/face | tree (round 15) Fz (N) | Lagrange Fz (N) | "
                "Lagrange - tree (N) | succ rel chg (%) | quad_rel_delta (%) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for idx, pair in enumerate(ordered_pairs):
        entry = smap[pair]
        tree_v = ROUND15_TREE_QUADRATURE.get(pair)
        lag_v = cl._finite_number(entry.get("force_z"))
        diff_v = (lag_v - tree_v) if (lag_v is not None and tree_v is not None) else None
        q_delta = cl._finite_number(entry.get("quadrature_rel_delta"))
        lines.append(
            f"| ({pair[0]},{pair[1]}) | {pair[0] * pair[1]} | "
            f"{_fmt_opt_float(tree_v, '+.6f')} | {_fmt_opt_float(lag_v, '+.6f')} | "
            f"{_fmt_opt_float(diff_v, '+.6f')} | {_fmt_opt_pct(succ_rel[idx])} | "
            f"{_fmt_opt_pct(q_delta)} |"
        )

    monotone = is_monotone(lag_vals) if (all_finite and len(lag_vals) >= 2) else False
    f_33 = cl._finite_number(smap[(33, 17)].get("force_z")) if (33, 17) in smap else None
    f_65 = cl._finite_number(smap[(65, 33)].get("force_z")) if (65, 33) in smap else None
    q33_to_65_rel = (
        abs(f_33 - f_65) / abs(f_65)
        if (f_33 is not None and f_65 is not None and abs(f_65) > 0.0)
        else None
    )
    finest_succ = succ_rel[-1] if succ_rel else None
    settled = bool(
        monotone and q33_to_65_rel is not None and q33_to_65_rel <= QUADRATURE_SETTLE_TOL
    )

    lines.extend(
        [
            "",
            (
                f"Lagrange sequence monotone: {monotone}; "
                f"(33,17)={_fmt_opt_float(f_33, '+.6f')} N; "
                f"(65,33)={_fmt_opt_float(f_65, '+.6f')} N; "
                f"(33,17)->(65,33)={_fmt_opt_pct(q33_to_65_rel)}; "
                f"finest successive={_fmt_opt_pct(finest_succ)}; "
                f"settled={settled} (<= {QUADRATURE_SETTLE_TOL * 100.0:.1f}% and monotone)"
            ),
            (
                f"Round-15 tree reference: (33,17)->(65,33) = {tree_q33_65 * 100.0:.4f}% "
                f"(monotone={tree_mono})"
            ),
        ]
    )

    return {
        "present": True,
        "monotone": monotone,
        "f_33x17": f_33,
        "f_65x33": f_65,
        "q33_to_65_rel": q33_to_65_rel,
        "finest_successive_rel": finest_succ,
        "settled": settled,
        "tree_q33_to_65_rel": tree_q33_65,
        "tree_monotone": tree_mono,
        "lines": lines,
    }


def analyse_ladder(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Analyse the Stage 2 Lagrange-gauge clearance ladder records r0..r3."""
    latest = _latest_by_rung(records)
    present_rungs = [r for r in RUNG_ORDER if r in latest]
    missing_rungs = [r for r in RUNG_ORDER if r not in latest]
    completed_rungs = [r for r in present_rungs if is_completed_rung(latest[r])]
    ceiling_rungs = {
        r: _ceiling_label(latest[r]) for r in present_rungs if not is_completed_rung(latest[r])
    }
    lines: list[str] = []

    if missing_rungs:
        lines.append(f"MISSING RUNG: {', '.join(missing_rungs)}")

    lines.extend(
        [
            (
                "| rung | side mm | gap | hexes | nodes | wall (s) | iter | residual | conv | "
                "pole_exact_bz | pole 9x5 | pole 17x9 | yoke Bz | P1 Bz | P2 Bz | "
                "Fz (9,5) | Fz (17,9) | Fz (33,17) | Fz (65,33) | nodal Fz | U (J) | W' (J) | "
                "sym mean | sym max | m_x | loop A | div L1 | div net | div max|div| |"
            ),
            "| --- " * 29 + "|",
        ]
    )

    ceiling_notes: list[str] = []
    for rung in present_rungs:
        rec = latest[rung]
        side_mm = cl._finite_number(rec.get("side_cell_mm"))
        side_s = "shipped" if side_mm is None else f"{side_mm:.4f}"
        if rung in ceiling_rungs:
            reason = ceiling_rungs[rung]
            ceiling_notes.append(f"CEILING RUNG: {rung} ({reason})")
            na_cols = " | ".join(["n/a"] * 20)
            lines.append(
                f"| {rung} | {side_s} | {_fmt_opt_int(rec.get('gap_layers'))} | "
                f"{_fmt_opt_int(rec.get('elements'))} | {_fmt_opt_int(rec.get('nodes'))} | "
                f"{_fmt_opt_float(rec.get('wall_time_s'), '.2f')} | "
                f"{_fmt_opt_int(rec.get('iterations'))} | "
                f"{_fmt_opt_float(rec.get('final_relative_residual'), '.3e')} | "
                f"{rec.get('converged', 'n/a')} | {na_cols} |"
            )
            continue
        lines.append(
            f"| {rung} | {side_s} | {_fmt_opt_int(rec.get('gap_layers'))} | "
            f"{_fmt_opt_int(rec.get('elements'))} | {_fmt_opt_int(rec.get('nodes'))} | "
            f"{_fmt_opt_float(rec.get('wall_time_s'), '.2f')} | "
            f"{_fmt_opt_int(rec.get('iterations'))} | "
            f"{_fmt_opt_float(rec.get('final_relative_residual'), '.3e')} | "
            f"{rec.get('converged', 'n/a')} | "
            f"{_fmt_opt_float(rec.get('pole_exact_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('pole_mean_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('pole_mean_bz_refined'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('yoke_mean_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('probe_p1_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('probe_p2_bz'), '+.6f')} | "
            f"{_fmt_opt_float(_sweep_force_z(rec, (9, 5)), '+.6f')} | "
            f"{_fmt_opt_float(_sweep_force_z(rec, (17, 9)), '+.6f')} | "
            f"{_fmt_opt_float(_sweep_force_z(rec, (33, 17)), '+.6f')} | "
            f"{_fmt_opt_float(_sweep_force_z(rec, (65, 33)), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('elmer_nodal_force_z'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('magnetic_field_energy_j'), '.6f')} | "
            f"{_fmt_opt_float(rec.get('magnetic_coenergy_j'), '.6f')} | "
            f"{_fmt_opt_float(rec.get('symmetry_mean_abs_bx_plus_mirror_t'), '.3e')} | "
            f"{_fmt_opt_float(rec.get('symmetry_max_abs_bx_plus_mirror_t'), '.3e')} | "
            f"{_fmt_opt_float(_extract_mx(rec), '+.4e')} | "
            f"{_fmt_opt_float(rec.get('loop_current_a'), '.3f')} | "
            f"{_fmt_opt_float(rec.get('div_source_l1_a'), '.3f')} | "
            f"{_fmt_opt_float(rec.get('div_net_source_a'), '.3e')} | "
            f"{_fmt_opt_float(rec.get('div_max_abs_a_per_m3'), '.3e')} |"
        )
    if ceiling_notes:
        lines.extend(["", *ceiling_notes])

    # Per-face Maxwell breakdown for all four RECORD_QUADRATURE_LIST pairs
    lines.extend(["", "#### Maxwell per-face breakdown"])
    face_cols: list[tuple[str, tuple[int, int], Mapping[str, Any] | None]] = []
    for rung in completed_rungs:
        rec = latest[rung]
        smap = _sweep_map(rec)
        for pair in RECORD_QUADRATURE_LIST:
            if pair in smap:
                faces = smap[pair].get("force_faces")
                face_cols.append((rung, pair, faces if isinstance(faces, Mapping) else None))
            elif pair == (9, 5) and isinstance(rec.get("maxwell_force_faces"), Mapping):
                face_cols.append((rung, pair, rec["maxwell_force_faces"]))
    if not face_cols:
        lines.append("per-face breakdown: n/a")
    else:
        header = [f"{r} ({p[0]},{p[1]})" for r, p, _f in face_cols]
        lines.append("| face | " + " | ".join(header) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in header) + " |")
        for fname in _FACE_ORDER:
            cells = [
                _fmt_opt_float(fmap.get(fname) if fmap is not None else None, "+.6f")
                for _r, _p, fmap in face_cols
            ]
            lines.append(f"| {fname} | " + " | ".join(cells) + " |")
        totals: list[str] = []
        for _r, _p, fmap in face_cols:
            if fmap is None:
                totals.append("n/a")
                continue
            vals = [cl._finite_number(fmap.get(fname)) for fname in _FACE_ORDER]
            if all(v is not None for v in vals):
                totals.append(f"{sum(float(v) for v in vals if v is not None):+.6f}")
            else:
                totals.append("n/a")
        lines.append("| total | " + " | ".join(totals) + " |")

    # Ratio and Richardson on r1, r2, r3
    r_h_gap = (CLEARANCE_MM / 5.0) / (CLEARANCE_MM / 7.0)
    r_h_side = 1.1666666666666667 / 0.7777777777777778

    completed_fz_pairs: list[tuple[str, float]] = []
    for rung in completed_rungs:
        fz = cl._finite_number(latest[rung].get("maxwell_force_z"))
        if fz is not None:
            completed_fz_pairs.append((rung, fz))
    ladder_monotone = (
        is_monotone([fz for _r, fz in completed_fz_pairs])
        if len(completed_fz_pairs) >= 2
        else False
    )
    finest_completed_rung = completed_fz_pairs[-1][0] if completed_fz_pairs else None
    finest_completed_fz = completed_fz_pairs[-1][1] if completed_fz_pairs else None
    prev_finest_completed_rung = completed_fz_pairs[-2][0] if len(completed_fz_pairs) >= 2 else None
    prev_finest_completed_fz = completed_fz_pairs[-2][1] if len(completed_fz_pairs) >= 2 else None

    f1 = cl._finite_number(latest["r1"].get("maxwell_force_z")) if "r1" in completed_rungs else None
    f2 = cl._finite_number(latest["r2"].get("maxwell_force_z")) if "r2" in completed_rungs else None
    f3 = cl._finite_number(latest["r3"].get("maxwell_force_z")) if "r3" in completed_rungs else None
    completed_r13_items = [
        (tag, val) for tag, val in (("r1", f1), ("r2", f2), ("r3", f3)) if val is not None
    ]
    completed_r13_tags = [tag for tag, _val in completed_r13_items]

    ratio: float | None = None
    two_finest_rel: float | None = None
    spread_r1_r3_n: float | None = None
    spread_r1_r3_rel: float | None = None
    est_gap: dict[str, Any] | None = None
    est_side: dict[str, Any] | None = None

    lines.extend(["", "#### Convergence ratio and Richardson estimates (r1, r2, r3)"])
    if f1 is not None and f2 is not None and f3 is not None:
        d12 = f1 - f2
        d23 = f2 - f3
        ratio = None if d23 == 0.0 else d12 / d23
        ratio_s = "undefined (F2 - F3 == 0)" if ratio is None else f"{ratio:.6f}"
        mean_r13 = (f1 + f2 + f3) / 3.0
        spread_r1_r3_n = max(f1, f2, f3) - min(f1, f2, f3)
        spread_r1_r3_rel = spread_r1_r3_n / abs(mean_r13) if abs(mean_r13) > 0.0 else None
        two_finest_rel = abs(f2 - f3) / abs(f3) if abs(f3) > 0.0 else None
        lines.append(
            f"d12 = F(r1)-F(r2) = {d12:+.6f} N; d23 = F(r2)-F(r3) = {d23:+.6f} N; ratio = {ratio_s}"
        )
        lines.append(
            f"ladder monotone = {ladder_monotone}; "
            f"two_finest_rel = {_fmt_opt_pct(two_finest_rel)}; "
            f"spread(r1..r3) = {spread_r1_r3_n:.6f} N ({_fmt_opt_pct(spread_r1_r3_rel)} of mean)"
        )
        est_gap = richardson_estimate(
            f2=f2,
            f3=f3,
            ratio=ratio,
            r_h=r_h_gap,
            label="Gap-layer thickness ratio (1.6/5 vs 1.6/7 mm)",
        )
        est_side = richardson_estimate(
            f2=f2,
            f3=f3,
            ratio=ratio,
            r_h=r_h_side,
            label="Side-cell ratio (1.1667 vs 0.7778 mm)",
        )
        lines.extend(est_gap["lines"])
        lines.extend(est_side["lines"])
    else:
        missing_desc: list[str] = []
        for tag, val in (("r1", f1), ("r2", f2), ("r3", f3)):
            if val is not None:
                continue
            if tag in ceiling_rungs:
                missing_desc.append(f"{tag} (CEILING: {ceiling_rungs[tag]})")
            else:
                missing_desc.append(tag)
        lines.append(f"MISSING RUNG for ratio/Richardson: {', '.join(missing_desc)}")
        if len(completed_fz_pairs) >= 2:
            prev_rung, f_prev = completed_fz_pairs[-2]
            finest_rung, f_finest = completed_fz_pairs[-1]
            two_finest_rel = abs(f_finest - f_prev) / abs(f_finest) if abs(f_finest) > 0.0 else None
            lines.append(
                f"ladder monotone = {ladder_monotone}; "
                f"two_finest_rel ({prev_rung} vs {finest_rung}) = {_fmt_opt_pct(two_finest_rel)}"
            )
        if completed_r13_items:
            vals = [v for _t, v in completed_r13_items]
            mean_r13 = sum(vals) / len(vals)
            spread_r1_r3_n = max(vals) - min(vals)
            spread_r1_r3_rel = spread_r1_r3_n / abs(mean_r13) if abs(mean_r13) > 0.0 else None
            lines.append(
                f"spread({','.join(completed_r13_tags)}) = {spread_r1_r3_n:.6f} N "
                f"({_fmt_opt_pct(spread_r1_r3_rel)} of mean)"
            )

    # Field summary
    lines.extend(["", "#### Pole field per rung vs -1.75 T"])
    lines.append("| rung | pole_exact_bz (T) | signed err (%) | abs rel err (%) |")
    lines.append("| --- | ---: | ---: | ---: |")
    bz_values: dict[str, float] = {}
    for rung in present_rungs:
        if rung not in completed_rungs:
            lines.append(f"| {rung} | n/a | n/a | n/a |")
            continue
        bz = cl._finite_number(latest[rung].get("pole_exact_bz"))
        if bz is None or bz == 0.0:
            lines.append(f"| {rung} | n/a | n/a | n/a |")
            continue
        bz_values[rung] = bz
        signed_err = (bz + 1.75) / 1.75
        abs_err = abs(bz - MEASURED_POLE_BZ) / abs(MEASURED_POLE_BZ)
        lines.append(
            f"| {rung} | {bz:+.6f} | {signed_err * 100.0:+.4f}% | {abs_err * 100.0:.4f}% |"
        )

    field_spread: float | None = None
    field_max_dev: float | None = None
    bz_finest_rung = next((r for r in reversed(completed_rungs) if r in bz_values), None)
    bz_finest = bz_values.get(bz_finest_rung) if bz_finest_rung is not None else None
    if bz_finest is not None and abs(bz_finest) > 0.0 and bz_values:
        all_bz = list(bz_values.values())
        field_spread = (max(all_bz) - min(all_bz)) / abs(bz_finest)
        field_max_dev = max(abs(v - bz_finest) for v in all_bz) / abs(bz_finest)
        lines.append(
            f"finest completed rung = {bz_finest_rung}; "
            f"field_spread_about_finest = {field_spread * 100.0:.4f}%; "
            f"max_dev_from_finest = {field_max_dev * 100.0:.4f}%"
        )

    # Probe table
    lines.extend(
        [
            "",
            "#### Gap-field probes: model Bz vs measured magnitudes 0.84 / 0.63 T",
            "The statement tabulates P1/P2 as magnitudes; the model's gap Bz is signed negative "
            "(flux from the upper pole to the lower plate). The 5% test is on |Bz|.",
        ]
    )
    lines.append(
        "| rung | P1 Bz (T) | |P1| (T) | |P1| dev (T) | |P1| rel (%) | "
        "P2 Bz (T) | |P2| (T) | |P2| dev (T) | |P2| rel (%) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rung in present_rungs:
        if rung not in completed_rungs:
            lines.append(f"| {rung} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        rec = latest[rung]
        pe = probe_evaluation(rec.get("probe_p1_bz"), rec.get("probe_p2_bz"))
        p1, p2 = pe["p1"], pe["p2"]
        lines.append(
            f"| {rung} | {_fmt_opt_float(p1['value'], '+.6f')} | "
            f"{_fmt_opt_float(p1['magnitude'], '.6f')} | "
            f"{_fmt_opt_float(p1['signed_deviation'], '+.6f')} | "
            f"{_fmt_opt_pct(p1['rel_signed_deviation'])} | "
            f"{_fmt_opt_float(p2['value'], '+.6f')} | "
            f"{_fmt_opt_float(p2['magnitude'], '.6f')} | "
            f"{_fmt_opt_float(p2['signed_deviation'], '+.6f')} | "
            f"{_fmt_opt_pct(p2['rel_signed_deviation'])} |"
        )

    # Loop current and divergence checks
    lines.extend(["", "#### Loop current (3000.0 +/- 1e-3 A) and divergence checks"])
    loop_results: dict[str, dict[str, Any]] = {}
    completed_passed = 0
    completed_failed = 0
    for rung in present_rungs:
        rec = latest[rung]
        if rung not in completed_rungs:
            reason = ceiling_rungs[rung]
            loop_results[rung] = {
                "value": None,
                "valid": False,
                "passed": None,
                "skipped": True,
                "ceiling_reason": reason,
            }
            lines.append(f"  {rung}: skipped (ceiling) [{reason}]")
            continue
        lc = check_loop_current(rec.get("loop_current_a"))
        loop_results[rung] = lc
        if lc["passed"]:
            completed_passed += 1
        else:
            completed_failed += 1
        status = "PASS" if lc["passed"] else "FAIL"
        lines.append(
            f"  {rung}: loop_current_a={_fmt_opt_float(lc['value'], '.6f')} A [{status}], "
            f"div_max|div|={_fmt_opt_float(rec.get('div_max_abs_a_per_m3'), '.6e')} A/m^3, "
            f"div_L1={_fmt_opt_float(rec.get('div_source_l1_a'), '.3f')} A, "
            f"div_net={_fmt_opt_float(rec.get('div_net_source_a'), '.3e')} A, "
            f"max|div*V|={_fmt_opt_float(rec.get('div_max_abs_cell_flux_a'), '.3f')} A, "
            f"face_jump_L1={_fmt_opt_float(rec.get('div_face_jump_l1_a'), '.3f')} A"
        )
    all_loop_ok = completed_passed >= 1 and completed_failed == 0
    overall_loop = "PASS" if all_loop_ok else "FAIL"
    lines.append(f"  overall loop current check: {overall_loop}")

    return {
        "latest": latest,
        "present_rungs": present_rungs,
        "missing_rungs": missing_rungs,
        "completed_rungs": completed_rungs,
        "ceiling_rungs": ceiling_rungs,
        "completed_fz_pairs": completed_fz_pairs,
        "finest_completed_rung": finest_completed_rung,
        "finest_completed_fz": finest_completed_fz,
        "prev_finest_completed_rung": prev_finest_completed_rung,
        "prev_finest_completed_fz": prev_finest_completed_fz,
        "completed_r13_tags": completed_r13_tags,
        "ladder_monotone": ladder_monotone,
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "ratio": ratio,
        "r_h_gap": r_h_gap,
        "r_h_side": r_h_side,
        "est_gap": est_gap,
        "est_side": est_side,
        "two_finest_rel": two_finest_rel,
        "spread_r1_r3_n": spread_r1_r3_n,
        "spread_r1_r3_rel": spread_r1_r3_rel,
        "bz_values": bz_values,
        "bz_finest_rung": bz_finest_rung,
        "bz_finest": bz_finest,
        "field_spread_about_finest": field_spread,
        "field_max_dev_from_finest": field_max_dev,
        "loop_results": loop_results,
        "loop_all_passed": all_loop_ok,
        "lines": lines,
    }


def verdicts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate the pre-declared round-16 decision-rule clauses."""
    lad = analyse_ladder(records)
    latest = lad["latest"]
    completed_rungs: list[str] = lad["completed_rungs"]
    ceiling_rungs: dict[str, str] = lad["ceiling_rungs"]
    ceiling_desc = ", ".join(f"{r}: {reason}" for r, reason in ceiling_rungs.items())
    lines: list[str] = [PREDECLARED_RULE_TEXT, ""]

    # 1. Gauge cause
    f1, f2, f3 = lad["f1"], lad["f2"], lad["f3"]
    ratio = lad["ratio"]
    two_finest_rel = lad["two_finest_rel"]
    est_gap = lad["est_gap"]
    est_side = lad["est_side"]
    if f1 is not None and f2 is not None and f3 is not None:
        p_gap = est_gap["p"] if (est_gap and est_gap["valid"]) else None
        p_side = est_side["p"] if (est_side and est_side["valid"]) else None
        order_ok = (
            ratio is not None
            and math.isfinite(ratio)
            and ratio > 0.0
            and ((p_gap is not None and p_gap >= 1.0) or (p_side is not None and p_side >= 1.0))
        )
        finest_ok = two_finest_rel is not None and two_finest_rel <= LADDER_FINEST_PAIR_TOL
        cause: bool | None = bool((lad["ladder_monotone"] or order_ok) and finest_ok)
        ratio_s = "undef" if ratio is None else f"{ratio:.6f}"
        if cause:
            gauge_status = "tree_gauge_was_cause"
            gap_ext = _fmt_opt_float(est_gap["fz_extrap"] if est_gap else None, "+.6f")
            side_ext = _fmt_opt_float(est_side["fz_extrap"] if est_side else None, "+.6f")
            gap_err = _fmt_opt_pct(est_gap["rel_vs_measured"] if est_gap else None)
            side_err = _fmt_opt_pct(est_side["rel_vs_measured"] if est_side else None)
            lines.append(
                f"1. Gauge cause: The tree gauge was the cause of the ladder non-convergence "
                f"(ratio={ratio_s}, monotone={lad['ladder_monotone']}, order_ok={order_ok}, "
                f"two_finest_rel={_fmt_opt_pct(two_finest_rel)}, "
                f"F_inf_gap={gap_ext} N [{gap_err} vs 54.4 N], "
                f"F_inf_side={side_ext} N [{side_err} vs 54.4 N])"
            )
        else:
            gauge_status = "not_the_cause"
            finest_pair_diff = abs(f2 - f3)
            lines.append(
                f"1. Gauge cause: The gauge is not the cause "
                f"(ratio={ratio_s}, monotone={lad['ladder_monotone']}, "
                f"spread_r1_r3={_fmt_opt_float(lad['spread_r1_r3_n'], '.6f')} N "
                f"[{_fmt_opt_pct(lad['spread_r1_r3_rel'])} of mean], "
                f"finest_pair_diff={finest_pair_diff:.6f} N "
                f"[{_fmt_opt_pct(two_finest_rel)}], finest={f3:+.6f} N)"
            )
    elif not ceiling_rungs:
        gauge_status = "missing_rung"
        cause = None
        lines.append("1. Gauge cause: MISSING RUNG (need r1, r2, r3 maxwell_force_z)")
    else:
        monotone_completed = bool(lad["ladder_monotone"])
        two_finest_completed_rel = two_finest_rel
        ratio = None
        est_gap = None
        est_side = None
        cause = bool(
            monotone_completed
            and two_finest_completed_rel is not None
            and two_finest_completed_rel <= LADDER_FINEST_PAIR_TOL
        )
        finest_fz = lad["finest_completed_fz"]
        prev_fz = lad["prev_finest_completed_fz"]
        finest_pair_diff = (
            abs(finest_fz - prev_fz) if (finest_fz is not None and prev_fz is not None) else None
        )
        finest_tag = lad["finest_completed_rung"] or "n/a"
        r13_label = ",".join(lad["completed_r13_tags"]) if lad["completed_r13_tags"] else "none"
        if cause:
            gauge_status = "tree_gauge_was_cause"
            lines.append(
                f"1. Gauge cause: The tree gauge was the cause of the ladder non-convergence "
                f"(ratio=n/a, monotone={monotone_completed}, "
                f"two_finest_rel={_fmt_opt_pct(two_finest_completed_rel)}, "
                f"finest({finest_tag})={_fmt_opt_float(finest_fz, '+.6f')} N; "
                f"convergence ratio/Richardson not computable: r1,r2,r3 not all completed; "
                f"ceiling: {ceiling_desc})"
            )
        else:
            gauge_status = "not_the_cause"
            lines.append(
                f"1. Gauge cause: The gauge is not the cause "
                f"(ratio=n/a, monotone={monotone_completed}, "
                f"spread({r13_label})={_fmt_opt_float(lad['spread_r1_r3_n'], '.6f')} N "
                f"[{_fmt_opt_pct(lad['spread_r1_r3_rel'])} of mean], "
                f"finest_pair_diff={_fmt_opt_float(finest_pair_diff, '.6f')} N "
                f"[{_fmt_opt_pct(two_finest_completed_rel)}], "
                f"finest({finest_tag})={_fmt_opt_float(finest_fz, '+.6f')} N; "
                f"convergence ratio/Richardson not computable: r1,r2,r3 not all completed; "
                f"ceiling: {ceiling_desc})"
            )

    # 2. Field
    bz_finest_rung = lad["bz_finest_rung"]
    bz_finest = lad["bz_finest"]
    field_spread = lad["field_spread_about_finest"]
    if bz_finest is None or bz_finest == 0.0 or bz_finest_rung is None or field_spread is None:
        field_status = "missing_rung"
        field_converges: bool | None = None
        ceiling_suffix = f" (ceiling: {ceiling_desc})" if ceiling_rungs else ""
        lines.append(f"2. Field: MISSING RUNG (no completed pole_exact_bz){ceiling_suffix}")
    else:
        finest_in_band = FIELD_BAND_T[0] <= bz_finest <= FIELD_BAND_T[1]
        spread_ok = field_spread <= FIELD_SPREAD_TOL
        field_converges = bool(finest_in_band and spread_ok)
        field_status = "converges" if field_converges else "not_converged"
        finest_rel = abs(bz_finest - MEASURED_POLE_BZ) / abs(MEASURED_POLE_BZ)
        per_rung_bz = ", ".join(
            f"{r}={bz:+.6f} T ({abs(bz - MEASURED_POLE_BZ) / abs(MEASURED_POLE_BZ) * 100.0:.4f}%)"
            for r, bz in lad["bz_values"].items()
        )
        ceiling_suffix = f"; ceiling: {ceiling_desc}" if ceiling_rungs else ""
        lines.append(
            f"2. Field: {'converges' if field_converges else 'not converged'} "
            f"({bz_finest_rung}={bz_finest:+.6f} T, rel_err={finest_rel * 100.0:.4f}% vs 4.5%, "
            f"spread_about_finest={field_spread * 100.0:.4f}% vs 5.0%; {per_rung_bz}"
            f"{ceiling_suffix})"
        )

    # 3. Probes
    probe_rec = next(
        (
            latest[r]
            for r in reversed(completed_rungs)
            if cl._finite_number(latest[r].get("probe_p1_bz")) is not None
            and cl._finite_number(latest[r].get("probe_p2_bz")) is not None
        ),
        None,
    )
    p_tag: str | None = None
    if probe_rec is None:
        probe_status = "missing_rung"
        probes_match: bool | None = None
        probe_eval: dict[str, Any] | None = None
        ceiling_suffix = f" (ceiling: {ceiling_desc})" if ceiling_rungs else ""
        lines.append(
            f"3. Probes: MISSING RUNG (need finite probe_p1_bz and probe_p2_bz){ceiling_suffix}"
        )
    else:
        probe_eval = probe_evaluation(probe_rec.get("probe_p1_bz"), probe_rec.get("probe_p2_bz"))
        probes_match = bool(probe_eval["matches"])
        probe_status = "matches" if probes_match else "does_not_match"
        p1, p2 = probe_eval["p1"], probe_eval["p2"]
        p_tag = str(probe_rec.get("tag") or probe_rec.get("rung"))
        ceiling_suffix = f"; ceiling: {ceiling_desc}" if ceiling_rungs else ""
        lines.append(
            f"3. Probes ({p_tag}): "
            f"{'match measurement' if probes_match else 'do not match measurement'} "
            f"(P1: Bz={p1['value']:+.6f} T, |Bz|={p1['magnitude']:.6f} T, "
            f"dev={p1['signed_deviation']:+.6f} T [{p1['rel_signed_deviation'] * 100.0:+.4f}% "
            f"vs 0.84 T]; P2: Bz={p2['value']:+.6f} T, |Bz|={p2['magnitude']:.6f} T, "
            f"dev={p2['signed_deviation']:+.6f} T [{p2['rel_signed_deviation'] * 100.0:+.4f}% "
            f"vs 0.63 T]{ceiling_suffix})"
        )

    # 4. Symmetry
    per_rung_sym: dict[str, dict[str, Any]] = {}
    per_rung_ok: dict[str, bool] = {}
    sym_details: list[str] = []
    for rung in completed_rungs:
        rec = latest[rung]
        s_mean = cl._finite_number(rec.get("symmetry_mean_abs_bx_plus_mirror_t"))
        s_max = cl._finite_number(rec.get("symmetry_max_abs_bx_plus_mirror_t"))
        mx = _extract_mx(rec)
        if s_mean is None or mx is None:
            ok = False
        else:
            ok = bool(s_mean <= SYM_MACHINE_TOL_T and abs(mx) <= SYM_MX_MAX)
        per_rung_sym[rung] = {"mean": s_mean, "max": s_max, "m_x": mx, "ok": ok}
        per_rung_ok[rung] = ok
        sym_details.append(
            f"{rung}: mean={_fmt_opt_float(s_mean, '.3e')} T, "
            f"max={_fmt_opt_float(s_max, '.3e')} T, "
            f"m_x={_fmt_opt_float(mx, '+.3e')} A m^2 [{'OK' if ok else 'LOST'}]"
        )

    if not completed_rungs:
        symmetry_status = "missing_rung"
        symmetry_holds_all_rungs: bool | None = None
        r3_symmetry_lost: bool | None = None if "r3" in ceiling_rungs else False
        ceiling_suffix = f" (ceiling: {ceiling_desc})" if ceiling_rungs else ""
        lines.append(f"4. Symmetry: MISSING RUNG (no completed records present){ceiling_suffix}")
    else:
        symmetry_holds_all_rungs = all(per_rung_ok.values())
        finest_sym_rung = completed_rungs[-1]
        if "r3" in ceiling_rungs:
            r3_symmetry_lost = None
            symmetry_status = "holds" if symmetry_holds_all_rungs else "partial"
            note = (
                f"r3 symmetry not measured in the Lagrange gauge (CEILING: {ceiling_rungs['r3']})"
            )
        elif "r3" in per_rung_ok:
            r3_symmetry_lost = bool(not per_rung_ok["r3"])
            if not per_rung_ok[finest_sym_rung]:
                symmetry_status = "lost"
                note = "symmetry loss is not the gauge"
            else:
                symmetry_status = "holds" if symmetry_holds_all_rungs else "partial"
                note = "tree-gauge r3 symmetry loss is gauge-specific"
        else:
            r3_symmetry_lost = False
            if not per_rung_ok[finest_sym_rung]:
                symmetry_status = "lost"
                note = "symmetry loss is not the gauge"
            else:
                symmetry_status = "holds" if symmetry_holds_all_rungs else "partial"
                note = "r3 not present"
        lines.append(
            f"4. Symmetry: holds_all={symmetry_holds_all_rungs} "
            f"(tol mean <= {SYM_MACHINE_TOL_T:.1e} T, |m_x| <= {SYM_MX_MAX:.1f} A m^2) — {note} "
            f"({'; '.join(sym_details)})"
        )

    return {
        "rule_text": PREDECLARED_RULE_TEXT,
        "gauge_cause": {
            "status": gauge_status,
            "cause": cause,
            "ratio": ratio,
            "two_finest_rel": two_finest_rel,
            "est_gap": est_gap,
            "est_side": est_side,
            "ceiling_rungs": dict(ceiling_rungs),
        },
        "field": {
            "status": field_status,
            "converges": field_converges,
            "rung": bz_finest_rung,
            "bz_finest": bz_finest,
            "field_spread_about_finest": field_spread,
            "ceiling_rungs": dict(ceiling_rungs),
        },
        "probes": {
            "status": probe_status,
            "probes_match": probes_match,
            "rung": p_tag,
            "evaluation": probe_eval,
        },
        "symmetry": {
            "status": symmetry_status,
            "symmetry_holds_all_rungs": symmetry_holds_all_rungs,
            "r3_symmetry_lost": r3_symmetry_lost,
            "per_rung": per_rung_sym,
        },
        "lines": lines,
    }


def analyse(records: Sequence[Mapping[str, Any]]) -> str:
    """Emit the complete offline round-16 gauge-ladder analysis report."""
    if isinstance(records, str | bytes) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")

    latest = _latest_by_rung(records)
    pin = pin_evaluation(latest.get("r0"))
    quad = analyse_quadrature(records)
    lad = analyse_ladder(records)
    contrast = tree_lagrange_contrast(records)
    verd = verdicts(records)

    lines = [
        "## TEAM 20 round-16 gauge ladder (Lagrange gauge, Piola = False)",
        "",
        "### Stage 1 reproducibility pin (r0 vs round-14 Lagrange record)",
        *pin["lines"],
        "",
        "### Stage 1 face quadrature (Lagrange vs round-15 tree)",
        *quad["lines"],
        "",
        "### Stage 2 clearance ladder (Lagrange gauge)",
        *lad["lines"],
        "",
        "### Tree-vs-Lagrange contrast per rung",
        *contrast["lines"],
        "",
        "### Decision-rule arithmetic and verdicts",
        *verd["lines"],
    ]
    return "\n".join(lines)


# ------------------------------------------------ 4. record formatter


def _fmt_opt_float(value: Any, fmt: str) -> str:
    return cc._fmt_opt_float(value, fmt)


def _fmt_opt_int(value: Any) -> str:
    return cc._fmt_opt_int(value)


def _fmt_opt_pct(value: Any) -> str:
    return cc._fmt_opt_pct(value)


def _fmt_vec(value: Any, unit: str) -> str:
    return cc._fmt_vec(value, unit)


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for one round-16 gauge-ladder record."""
    tag = str(record.get("tag") or record.get("rung") or "n/a")
    side_mm = cl._finite_number(record.get("side_cell_mm"))
    side_s = "shipped (3.0 x 2.5 mm)" if side_mm is None else f"{side_mm:.6g} mm"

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

    sweep_raw = record.get("quadrature_sweep")
    sweep_lines: list[str] = []
    if isinstance(sweep_raw, Sequence) and not isinstance(sweep_raw, str | bytes) and sweep_raw:
        for entry in sweep_raw:
            if not isinstance(entry, Mapping):
                continue
            s = entry.get("samples", ["?", "?"])
            s0, s1 = int(s[0]), int(s[1])
            sweep_lines.append(
                f"    ({s0}, {s1}) [{s0 * s1}/face] : "
                f"Fz={_fmt_opt_float(entry.get('force_z'), '+.6f')} N, "
                f"refined={_fmt_opt_float(entry.get('force_refined_z'), '+.6f')} N, "
                f"rel_delta={_fmt_opt_pct(entry.get('quadrature_rel_delta'))}"
            )
    else:
        sweep_lines.append("    n/a")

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

    lc = check_loop_current(record.get("loop_current_a"))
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

    lines = [
        f"=== TEAM 20 Round-16 Gauge Ladder [{tag}] (lagrange, Piola = False) ===",
        f"  rung / side_cell_mm      : {tag} / {side_s}",
        f"  gauge / piola            : {record.get('gauge', 'n/a')} / {piola_str}",
        (
            f"  wall_cap_s / ceiling     : {_fmt_opt_float(record.get('wall_cap_s'), '.1f')} s / "
            f"{ceiling_str}"
        ),
        (
            f"  clearance layers         : requested={_fmt_opt_int(record.get('gap_layers'))}, "
            f"actual={_fmt_opt_int(record.get('clearance_layers'))}"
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
            f"  pole_mean_Bz             : "
            f"9x5={_fmt_opt_float(record.get('pole_mean_bz'), '+.6f')} T, "
            f"17x9={_fmt_opt_float(record.get('pole_mean_bz_refined'), '+.6f')} T"
        ),
        f"  yoke_mean_Bz             : {_fmt_opt_float(record.get('yoke_mean_bz'), '+.6f')} T",
        (
            f"  probe P1 (0,0,0.02575)   : Bz={_fmt_opt_float(record.get('probe_p1_bz'), '+.6f')} T, "
            f"|Bz|={_fmt_opt_float(record.get('probe_p1_bz_magnitude'), '.6f')} T "
            f"(dev={_fmt_opt_float(record.get('probe_p1_signed_deviation'), '+.6f')} T, "
            f"rel={_fmt_opt_pct(record.get('probe_p1_rel_signed_deviation'))}, "
            f"vs 0.84 T abs_err={_fmt_opt_pct(record.get('probe_p1_rel_error'))})"
        ),
        (
            f"  probe P2 (12.5,5,25.75mm): Bz={_fmt_opt_float(record.get('probe_p2_bz'), '+.6f')} T, "
            f"|Bz|={_fmt_opt_float(record.get('probe_p2_bz_magnitude'), '.6f')} T "
            f"(dev={_fmt_opt_float(record.get('probe_p2_signed_deviation'), '+.6f')} T, "
            f"rel={_fmt_opt_pct(record.get('probe_p2_rel_signed_deviation'))}, "
            f"vs 0.63 T abs_err={_fmt_opt_pct(record.get('probe_p2_rel_error'))})"
        ),
        (
            f"  maxwell_force (9,5)      : Fz={_fmt_opt_float(record.get('maxwell_force_z'), '+.6f')} N, "
            f"refined={_fmt_opt_float(record.get('maxwell_force_refined_z'), '+.6f')} N, "
            f"rel_delta={_fmt_opt_pct(record.get('maxwell_quadrature_rel_delta'))}"
        ),
        "  maxwell_force_faces      :",
        *face_lines,
        "  quadrature_sweep         :",
        *sweep_lines,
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
        "  r0 pin vs round-14 lagr  :",
        *pin_lines,
        f"  image_digest             : {record.get('image_digest', 'n/a')}",
        f"  solver_version           : {record.get('solver_version', 'n/a')}",
    ]
    return "\n".join(lines)


# ------------------------------------------------ 5. CLI


def run_build(*, tag: str, out_path: Path | None) -> int:
    """Build, write, and validate one round-16 gauge-ladder variant case JSON."""
    try:
        dest = out_path if out_path is not None else default_case_path(tag)
        info = write_gauge_case(rung=tag, out_path=dest)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mi = info["mesh_identity"]
    print(f"Wrote round-16 gauge-ladder variant {info['rung']} case: {info['path']}")
    print(f"  gauge                   : {info['gauge']} (Piola = {PIOLA})")
    print(f"  diff_paths              : {info['diff_paths']}")
    print(f"  layer_overrides         : {info['layer_overrides']}")
    print(
        f"  mesh_identity           : elements={mi['elements']}, nodes={mi['nodes']}, "
        f"axis_line_counts={mi['axis_line_counts']}, coil_cells={mi['coil_cells']}, "
        f"clearance_layers={mi['clearance_layers']}, "
        f"cell_size=[{mi['cell_size_min']:.6g}, {mi['cell_size_max']:.6g}] m"
    )
    print(f"  deck_summary            : {info['deck_summary']}")
    return 0


def run_analyse(*, records_path: Path) -> int:
    """Load saved JSON records and print the round-16 gauge-ladder analysis."""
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
    """Build the CLI argument parser for round-16 TEAM 20 gauge-ladder runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build",
        help="write a round-16 gauge-ladder variant case JSON outside examples/",
    )
    p_build.add_argument("--tag", required=True, choices=RUNG_ORDER)
    p_build.add_argument("--out", type=Path, default=None)

    p_run = subparsers.add_parser(
        "run",
        help="run one env-gated TEAM 20 round-16 Lagrange-gauge ladder solve",
    )
    p_run.add_argument("--tag", required=True, choices=RUNG_ORDER)
    p_run.add_argument("--case", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=DEFAULT_RECORD_PATH)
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
        help="analyse saved round-16 gauge-ladder records without Docker",
    )
    p_analyse.add_argument("--records", required=True, type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-16 TEAM 20 gauge-ladder study."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        return run_build(tag=args.tag, out_path=args.out)
    if args.command == "run":
        return run_rung(
            rung=args.tag,
            out_path=args.out,
            case_path=args.case,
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
