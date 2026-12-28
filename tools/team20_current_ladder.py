#!/usr/bin/env python3
"""M7 Phase B3b round-15 TEAM 20 convergence re-check under the divergence-free current.

Re-measures the round-2 clearance ladder (r0..r3) and the round-3 face quadrature
sweep on the round-14 corrected current model (one merged closed coil body ``coil``,
``CoilSolver``, Desired Coil Current 3000 A, tree gauge, shipped Dirichlet outer wall,
nonlinear tolerance 1e-5, max iterations 40), and records the statement field probes
P1 (0, 0, 0.02575) and P2 (0.0125, 0.005, 0.02575) against the measured 0.84 T / 0.63 T.

Subcommands:

1. ``build``: writes a ladder rung variant case JSON outside ``examples/`` and
   validates diffs, containment, mesh identity, and the CoilSolver SIF transform.
2. ``run``: validates the rung and case before the ``MAGWAVE_TEAM20_SOLVE=1`` env
   gate and Docker, then runs one nonlinear 3000 AT Elmer solve and appends one
   record to the JSON list (analysis uses the last record per rung).
3. ``analyse``: reads saved JSON record lists without running Docker and prints
   the Stage 1 face quadrature comparison (corrected vs old current), Stage 2
   clearance ladder tables, probe table, loop-current and divergence checks,
   and the pre-declared decision-rule arithmetic and verdicts.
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

import team20_box_family as boxfamily  # noqa: E402
import team20_coil_current as cc  # noqa: E402
import team20_force_round3 as round3  # noqa: E402
import team20_force_round4 as round4  # noqa: E402
import team20_force_round5 as round5  # noqa: E402
import team20_open_boundary as round13  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.elmer.engine import (  # noqa: E402
    _AXIS_INDEX,
    ElmerEngine,
    _trilinear_sample,
)
from magwave.engines.elmer.force import (  # noqa: E402
    BoxBounds,
    box_force,
    pole_force_box,
    steel_mu_lookup,
)
from magwave.engines.elmer.mesh import write_assembly_mesh  # noqa: E402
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

STUDY: str = "currentladder"
RUNG_ORDER: tuple[str, ...] = ("r0", "r1", "r2", "r3")

DEFAULT_OUT_DIR: Path = ROOT / "build" / "team20-round15"
DEFAULT_RECORD_PATH: Path = DEFAULT_OUT_DIR / "records.json"
TEAM20_CASE_PATH: Path = round3.TEAM20_CASE_PATH

CLEARANCE_LO: float = 0.025
CLEARANCE_HI: float = 0.0266
CLEARANCE_MM: float = 1.6
POLE_Z_SIZE_M: float = 0.006
SHIPPED_POLE_ELEMENT_SIZE: tuple[float, float, float] = (0.003, 0.0025, 0.006)
SHIPPED_COIL_VOLUME_M3: float = cc.SHIPPED_COIL_VOLUME_M3

BASE_EXCITATION_AT: float = 3000.0
TARGET_COIL_CURRENT_AT: float = 3000.0
LOOP_CURRENT_TOL_A: float = 1e-3
LOOP_CURRENT_BAND_A: tuple[float, float] = (2999.999, 3000.001)

MEASURED_POLE_BZ: float = -1.75
FIELD_GATE_TOL: float = 0.045
FIELD_BAND_T: tuple[float, float] = (-1.82875, -1.67125)
MEASURED_YOKE_BZ: float = 0.36
MEASURED_FZ_MAG: float = 54.4
FORCE_GATE_TOL: float = 0.05

PROBE_P1_POINT: tuple[float, float, float] = (0.0, 0.0, 0.02575)
MEASURED_PROBE_P1_BZ: float = 0.84
PROBE_P1_BAND_T: tuple[float, float] = (0.798, 0.882)
PROBE_P2_POINT: tuple[float, float, float] = (0.0125, 0.005, 0.02575)
MEASURED_PROBE_P2_BZ: float = 0.63
PROBE_P2_BAND_T: tuple[float, float] = (0.5985, 0.6615)

PROBE_TOL: float = 0.05
QUADRATURE_SETTLE_TOL: float = 0.01
LADDER_FINEST_PAIR_TOL: float = 0.05
FIELD_SPREAD_TOL: float = 0.05

ROUND14_B0_REF: dict[str, float] = {
    "maxwell_force_z": -82.62630692883515,
    "maxwell_force_refined_z": -80.13851983162908,
    "maxwell_quadrature_rel_delta": 0.03104358680985004,
    "pole_exact_bz": -1.7682175555482644,
    "pole_mean_bz": -1.7682164326884604,
    "pole_mean_bz_refined": -1.7683877203668863,
    "yoke_mean_bz": 0.3974042434422967,
    "elmer_nodal_force_z": -97.3524,
    "magnetic_field_energy_j": 0.4757447,
    "magnetic_coenergy_j": 1.146884,
    "symmetry_mean_abs_bx_plus_mirror_t": 6.837264e-04,
    "symmetry_max_abs_bx_plus_mirror_t": 0.0855505,
    "m_x": 0.002564,
    "loop_current_a": 3000.0,
    "div_max_abs_a_per_m3": 2.435722e08,
    "div_source_l1_a": 6409.050,
    "div_net_source_a": 3.375e-14,
    "div_max_abs_cell_flux_a": 7.906,
    "div_face_jump_l1_a": 37727.111,
}

LADDER_RUNGS: dict[str, dict[str, Any]] = {
    "r0": {
        "side_cell_mm": None,
        "gap_layers": 1,
        "elements": 68850,
        "nodes": 74060,
        "axis_line_counts": {"x": 46, "y": 35, "z": 46},
        "coil_cells": 9750,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "clearance_layers": 1,
        "pole_element_size": SHIPPED_POLE_ELEMENT_SIZE,
    },
    "r1": {
        "side_cell_mm": 1.75,
        "gap_layers": 3,
        "elements": 99640,
        "nodes": 106272,
        "axis_line_counts": {"x": 54, "y": 41, "z": 48},
        "coil_cells": 13250,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "clearance_layers": 3,
        "pole_element_size": (0.00175, 0.00175, POLE_Z_SIZE_M),
    },
    "r2": {
        "side_cell_mm": 1.1666666666666667,
        "gap_layers": 5,
        "elements": 147392,
        "nodes": 156000,
        "axis_line_counts": {"x": 65, "y": 48, "z": 50},
        "coil_cells": 17750,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "clearance_layers": 5,
        "pole_element_size": (
            1.1666666666666667 / 1000.0,
            1.1666666666666667 / 1000.0,
            POLE_Z_SIZE_M,
        ),
    },
    "r3": {
        "side_cell_mm": 0.7777777777777778,
        "gap_layers": 7,
        "elements": 235467,
        "nodes": 247312,
        "axis_line_counts": {"x": 82, "y": 58, "z": 52},
        "coil_cells": 24500,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "clearance_layers": 7,
        "pole_element_size": (
            0.7777777777777778 / 1000.0,
            0.7777777777777778 / 1000.0,
            POLE_Z_SIZE_M,
        ),
    },
}

QUADRATURE_LIST: tuple[tuple[int, int], ...] = (
    (9, 5),
    (13, 7),
    (17, 9),
    (21, 11),
    (25, 13),
    (33, 17),
    (65, 33),
)
LADDER_QUADRATURE_LIST: tuple[tuple[int, int], ...] = ((9, 5), (17, 9), (33, 17))

OLD_CURRENT_QUADRATURE: dict[tuple[int, int], float] = {
    (9, 5): -77.22145167876631,
    (13, 7): -74.62711278137321,
    (17, 9): -74.94461170721422,
    (21, 11): -77.30664888561432,
    (25, 13): -79.42716332663974,
    (33, 17): -81.9720143053803,
    (65, 33): -82.6270611827929,
}

GEOMETRY_DESC: str = (
    "TEAM 20 round-15 convergence re-check under the round-14 divergence-free coil current "
    "(one merged closed coil body 'coil', CoilSolver 3000 A, tree gauge, Dirichlet AV = 0 "
    "outer wall on the shipped 0.5 m box) over the round-2 clearance ladder and round-3 "
    "face quadrature list."
)
CLEARANCE_POLICY_DESC: str = (
    "Round-2 clearance ladder: r0 shipped (1 layer, no override); r1/r2/r3 pole x/y "
    "1.75 / 1.1667 / 0.7778 mm with z clearance [0.025, 0.0266] overridden to 3 / 5 / 7 layers."
)

PREDECLARED_RULE_TEXT: str = (
    "1. Force converges if (monotone(ladder Fz) OR (ratio > 0 and finite and p >= 1.0 for "
    "gap or side refinement ratio)) AND two_finest_rel <= 5% (inclusive); report Richardson "
    "F_inf against 54.4 N for both ratios. Else still not converged, reporting ratio, spread "
    "over r1..r3 mean, finest-pair difference, and finest value. "
    "2. Field converges if |pole_exact_bz_finest - (-1.75)| / 1.75 <= 4.5% AND "
    "field_spread_about_finest <= 5% (inclusive). "
    "3. Quadrature settled if corrected (33,17)->(65,33) relative change <= 1% (inclusive) "
    "AND the corrected quadrature sequence is monotone. "
    "4. Gap field matches the measurement if |P1 - 0.84| / 0.84 <= 5% AND "
    "|P2 - 0.63| / 0.63 <= 5% (inclusive); else record signed deviations."
)

_AXIS_TOL: float = 1e-12
_CELL_SIZE_TOL: float = 1e-9
_VOL_REL_TOL: float = 1e-12
_FACE_ORDER: tuple[str, ...] = ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max")
_BODY_BLOCK_RE = re.compile(r"(?ms)^Body\s+\d+[ \t]*\n.*?^End[ \t]*$")
_COIL_NAME_RE = re.compile(r'^[ \t]*Name\s*=\s*"coil"[ \t]*$', re.MULTILINE)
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
    "Use Tree Gauge = Logical True",
    "Use Lagrange Gauge = Logical False",
)


def _require_rung(rung: str) -> dict[str, Any]:
    if not isinstance(rung, str) or rung not in LADDER_RUNGS:
        raise ValueError(f"unknown rung {rung!r}; expected one of {RUNG_ORDER}")
    return LADDER_RUNGS[rung]


def default_case_path(rung: str) -> Path:
    """Return the default variant case JSON path for ``rung``."""
    _require_rung(rung)
    return DEFAULT_OUT_DIR / f"{rung}-case.json"


def layer_overrides_for_rung(rung: str) -> tuple[tuple[int, float, float, int], ...]:
    """Return the ``assembly_layer_overrides`` tuple for ``rung``."""
    spec = _require_rung(rung)
    if rung == "r0":
        return ()
    return ((2, CLEARANCE_LO, CLEARANCE_HI, int(spec["gap_layers"])),)


def _refuse_examples_path(path: Path, *, shipped_path: Path = TEAM20_CASE_PATH) -> None:
    resolved = path.resolve()
    shipped_resolved = shipped_path.resolve()
    examples_dir = shipped_resolved.parent
    if resolved == shipped_resolved:
        raise ValueError(f"refusing to use or overwrite shipped example case: {path}")
    if resolved.parent == examples_dir or examples_dir in resolved.parents:
        raise ValueError(f"refusing path inside example directory {examples_dir}: {path}")


def _coil_box_volume(boxes: Sequence[Sequence[float]]) -> float:
    return float(
        sum(
            (float(b[1]) - float(b[0])) * (float(b[3]) - float(b[2])) * (float(b[5]) - float(b[4]))
            for b in boxes
        )
    )


def _measure_clearance_layers(axis_lines: Mapping[str, Sequence[float]]) -> int:
    gz = [float(z) for z in axis_lines["z"]]
    gap_z = [z for z in gz if CLEARANCE_LO - _AXIS_TOL <= z <= CLEARANCE_HI + _AXIS_TOL]
    if len(gap_z) < 2:
        raise ValueError(
            f"clearance interval [{CLEARANCE_LO}, {CLEARANCE_HI}] produced insufficient z lines: {gap_z}"
        )
    return len(gap_z) - 1


def _is_real_number(value: Any) -> bool:
    return cc._is_real_number(value)


def _finite_number(value: Any) -> float | None:
    return cc._finite_number(value)


def _require_finite_float(value: Any, name: str) -> float:
    return cc._require_finite_float(value, name)


def _require_int_ge(value: Any, minimum: int, name: str) -> int:
    return cc._require_int_ge(value, minimum, name)


# ------------------------------------------------ 1. variant case and guards


def build_ladder_variant_dict(
    rung: str,
    shipped_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the merged-coil round-15 variant case dict for ``rung`` without mutating inputs."""
    spec = _require_rung(rung)
    if shipped_dict is None:
        base_dict: Mapping[str, Any] = json.loads(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    elif isinstance(shipped_dict, Mapping):
        base_dict = shipped_dict
    else:
        raise ValueError(
            f"shipped_dict must be a mapping or None, got {type(shipped_dict).__name__}"
        )

    result = cc.build_variant_case_dict(base_dict, "B0")
    regions = result["assembly"]["regions"]

    if rung != "r0":
        target_es = [float(v) for v in spec["pole_element_size"]]
        pole_hits = [reg for reg in regions if reg.get("name") == "pole"]
        if len(pole_hits) != 1:
            raise ValueError(f"expected exactly 1 'pole' region, found {len(pole_hits)}")
        pole_hits[0]["element_size"] = target_es

    coil_hits = [reg for reg in regions if reg.get("role") == "coil"]
    if len(coil_hits) != 1:
        raise ValueError(f"expected exactly 1 merged coil region, found {len(coil_hits)}")
    coil_vol = _coil_box_volume(coil_hits[0]["boxes"])
    if abs(coil_vol - SHIPPED_COIL_VOLUME_M3) / SHIPPED_COIL_VOLUME_M3 > _VOL_REL_TOL:
        raise ValueError(
            f"merged coil volume {coil_vol:.12e} m^3 differs from shipped "
            f"{SHIPPED_COIL_VOLUME_M3:.12e} m^3"
        )

    containment = boxfamily.check_containment(result["assembly"]["outer_box"], regions)
    if not containment["ok"]:
        raise ValueError(
            f"ladder variant {rung!r} fails strict containment: "
            f"{'; '.join(containment['violations'])}"
        )
    return result


def validate_ladder_case(
    rung: str,
    case_dict_or_text: Path | str | Mapping[str, Any],
    *,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> dict[str, Any]:
    """Validate a round-15 ladder case and pin its mesh identity without Docker."""
    spec = _require_rung(rung)
    _require_int_ge(max_iterations, 1, "max_iterations")

    if isinstance(case_dict_or_text, Path):
        _refuse_examples_path(case_dict_or_text)
        if not case_dict_or_text.exists():
            raise ValueError(f"case file not found: {case_dict_or_text}")
        cand_text = case_dict_or_text.read_text(encoding="utf-8")
        cand_dict = json.loads(cand_text)
    elif isinstance(case_dict_or_text, str):
        cand_text = case_dict_or_text
        cand_dict = json.loads(cand_text)
    elif isinstance(case_dict_or_text, Mapping):
        cand_dict = dict(case_dict_or_text)
        cand_text = json.dumps(cand_dict)
    else:
        raise ValueError(
            f"case_dict_or_text must be a Path, JSON str, or mapping, "
            f"got {type(case_dict_or_text).__name__}"
        )

    if not isinstance(cand_dict, Mapping):
        raise ValueError("variant case JSON must be an object")

    shipped_dict = json.loads(TEAM20_CASE_PATH.read_text(encoding="utf-8"))

    shipped_top_keys = set(shipped_dict.keys()) - {"assembly"}
    cand_top_keys = set(cand_dict.keys()) - {"assembly"}
    if shipped_top_keys != cand_top_keys:
        raise ValueError(
            f"variant top-level keys differ from shipped: "
            f"missing={sorted(shipped_top_keys - cand_top_keys)}, "
            f"extra={sorted(cand_top_keys - shipped_top_keys)}"
        )
    for key in sorted(shipped_top_keys):
        if not boxfamily._json_equal(shipped_dict[key], cand_dict[key]):
            raise ValueError(f"variant top-level key {key!r} differs from shipped case")

    shipped_asm = shipped_dict["assembly"]
    cand_asm = cand_dict.get("assembly")
    if not isinstance(cand_asm, Mapping):
        raise ValueError("variant case is missing 'assembly' mapping")
    shipped_asm_keys = set(shipped_asm.keys()) - {"regions"}
    cand_asm_keys = set(cand_asm.keys()) - {"regions"}
    if shipped_asm_keys != cand_asm_keys:
        raise ValueError(
            f"variant assembly keys differ from shipped: "
            f"missing={sorted(shipped_asm_keys - cand_asm_keys)}, "
            f"extra={sorted(cand_asm_keys - shipped_asm_keys)}"
        )
    for key in sorted(shipped_asm_keys):
        if not boxfamily._json_equal(shipped_asm[key], cand_asm[key]):
            raise ValueError(f"variant assembly.{key!r} differs from shipped case")

    paths = boxfamily.diff_paths(shipped_dict, cand_dict)
    if paths != [("assembly", "regions")]:
        raise ValueError(f"variant diff_paths {paths!r} must be exactly [('assembly', 'regions')]")

    shipped_regions = shipped_asm["regions"]
    cand_regions = cand_asm["regions"]
    if isinstance(cand_regions, str | bytes) or not isinstance(cand_regions, Sequence):
        raise ValueError("variant 'assembly.regions' must be a sequence")

    shipped_non_coil = [reg for reg in shipped_regions if reg.get("role") != "coil"]
    cand_non_coil = [
        reg for reg in cand_regions if isinstance(reg, Mapping) and reg.get("role") != "coil"
    ]
    if len(cand_non_coil) != len(shipped_non_coil):
        raise ValueError(
            f"variant non-coil region count {len(cand_non_coil)} != shipped {len(shipped_non_coil)}"
        )

    expected_pole_es = tuple(float(v) for v in spec["pole_element_size"])
    for idx, (s_reg, c_reg) in enumerate(zip(shipped_non_coil, cand_non_coil, strict=True)):
        if s_reg.get("name") == "pole":
            if c_reg.get("name") != "pole":
                raise ValueError(
                    f"variant non-coil region[{idx}] expected 'pole', got {c_reg.get('name')!r}"
                )
            s_other = {k: v for k, v in s_reg.items() if k != "element_size"}
            c_other = {k: v for k, v in c_reg.items() if k != "element_size"}
            if not boxfamily._json_equal(s_other, c_other):
                raise ValueError("variant 'pole' region differs from shipped outside element_size")
            cand_pole_es = cc._normalize_element_size(c_reg.get("element_size"), "variant pole")
            if any(
                abs(ca - ea) > _AXIS_TOL
                for ca, ea in zip(cand_pole_es, expected_pole_es, strict=True)
            ):
                raise ValueError(
                    f"variant {rung!r} pole element_size {cand_pole_es!r} != expected {expected_pole_es!r}"
                )
        elif not boxfamily._json_equal(s_reg, c_reg):
            raise ValueError(
                f"variant non-coil region[{idx}] ({s_reg.get('name')!r}) differs from shipped case"
            )

    shipped_merge = cc.coil_merge_info(shipped_regions)
    cand_coils = [
        reg for reg in cand_regions if isinstance(reg, Mapping) and reg.get("role") == "coil"
    ]
    if len(cand_coils) != 1:
        raise ValueError(f"variant must have exactly 1 coil region, found {len(cand_coils)}")
    cand_coil = cand_coils[0]
    if cand_coil.get("name") != "coil":
        raise ValueError(f"variant coil region must be named 'coil', got {cand_coil.get('name')!r}")

    cand_raw_boxes = cand_coil.get("boxes")
    if (
        isinstance(cand_raw_boxes, str | bytes)
        or not isinstance(cand_raw_boxes, Sequence)
        or len(cand_raw_boxes) != 4
    ):
        raise ValueError("variant 'coil' region must contain exactly 4 boxes")
    cand_boxes = [boxfamily._validate_box(b, f"coil[{i}]") for i, b in enumerate(cand_raw_boxes)]
    shipped_boxes = [tuple(float(v) for v in b) for b in shipped_merge["boxes"]]
    unmatched = list(shipped_boxes)
    for idx, c_box in enumerate(cand_boxes):
        hit = next((j for j, s_box in enumerate(unmatched) if cc._boxes_close(c_box, s_box)), None)
        if hit is None:
            raise ValueError(
                f"variant coil box[{idx}] {c_box!r} does not match any shipped coil box"
            )
        unmatched.pop(hit)

    cand_es = cc._normalize_element_size(cand_coil.get("element_size"), "variant coil")
    shipped_es = tuple(float(v) for v in shipped_merge["element_size"])
    if any(abs(ca - sa) > _AXIS_TOL for ca, sa in zip(cand_es, shipped_es, strict=True)):
        raise ValueError(f"variant coil element_size {cand_es!r} != shipped {shipped_es!r}")

    cand_j = round13.validate_moment_vector(
        cand_coil.get("current_density"), "variant coil.current_density"
    )
    if not np.allclose(cand_j, 0.0, atol=0.0, rtol=0.0):
        raise ValueError(
            f"variant coil current_density must be [0.0, 0.0, 0.0], got {cand_j.tolist()!r}"
        )

    cand_vol = _coil_box_volume(cand_boxes)
    if abs(cand_vol - SHIPPED_COIL_VOLUME_M3) / SHIPPED_COIL_VOLUME_M3 > _VOL_REL_TOL:
        raise ValueError(
            f"variant coil volume {cand_vol:.12e} m^3 != shipped {SHIPPED_COIL_VOLUME_M3:.12e} m^3"
        )

    containment = boxfamily.check_containment(cand_asm["outer_box"], cand_regions)
    if not containment["ok"]:
        raise ValueError(
            f"variant {rung!r} containment guard failed: {'; '.join(containment['violations'])}"
        )

    cand_case = Case.from_json(cand_text)
    assert cand_case.assembly is not None
    layer_overrides = layer_overrides_for_rung(rung)

    with tempfile.TemporaryDirectory(prefix="magwave-round15-meshcheck-") as tmp:
        mesh_info = write_assembly_mesh(
            Path(tmp) / "mesh",
            regions=cand_case.assembly.regions,
            outer_box=cand_case.assembly.outer_box,
            element_size=float(cand_case.assembly.element_size),
            layer_overrides=layer_overrides,
        )

    mesh_stats = round3.measure_mesh_stats(mesh_info)
    actual_elements = int(mesh_info["elements"])
    actual_nodes = int(mesh_info["nodes"])
    actual_axis_counts = {ax: len(mesh_info["axis_lines"][ax]) for ax in ("x", "y", "z")}
    actual_coil_cells = int(mesh_info["region_elements"]["coil"])
    actual_coil_vol = float(mesh_info["region_volumes"]["coil"])
    actual_cell_min = float(mesh_stats["cell_size_min"])
    actual_cell_max = float(mesh_stats["cell_size_max"])
    actual_clearance = _measure_clearance_layers(mesh_info["axis_lines"])

    mismatches: list[str] = []
    if actual_elements != int(spec["elements"]):
        mismatches.append(f"elements {actual_elements} != pinned {spec['elements']}")
    if actual_nodes != int(spec["nodes"]):
        mismatches.append(f"nodes {actual_nodes} != pinned {spec['nodes']}")
    if actual_axis_counts != spec["axis_line_counts"]:
        mismatches.append(
            f"axis_line_counts {actual_axis_counts} != pinned {spec['axis_line_counts']}"
        )
    if actual_coil_cells != int(spec["coil_cells"]):
        mismatches.append(f"coil_cells {actual_coil_cells} != pinned {spec['coil_cells']}")
    if abs(actual_cell_min - float(spec["cell_size_min"])) > _CELL_SIZE_TOL:
        mismatches.append(
            f"cell_size_min {actual_cell_min:.12g} != pinned {spec['cell_size_min']:.12g}"
        )
    if abs(actual_cell_max - float(spec["cell_size_max"])) > _CELL_SIZE_TOL:
        mismatches.append(
            f"cell_size_max {actual_cell_max:.12g} != pinned {spec['cell_size_max']:.12g}"
        )
    if abs(actual_coil_vol - SHIPPED_COIL_VOLUME_M3) / SHIPPED_COIL_VOLUME_M3 > _VOL_REL_TOL:
        mismatches.append(
            f"coil_volume_m3 {actual_coil_vol:.12e} != pinned {SHIPPED_COIL_VOLUME_M3:.12e}"
        )
    if actual_clearance != int(spec["gap_layers"]):
        mismatches.append(
            f"clearance_layers {actual_clearance} != pinned gap_layers {spec['gap_layers']}"
        )
    if mismatches:
        raise ValueError(f"rung {rung!r} mesh identity mismatch: {'; '.join(mismatches)}")

    mesh_identity = {
        "elements": actual_elements,
        "nodes": actual_nodes,
        "axis_line_counts": actual_axis_counts,
        "coil_cells": actual_coil_cells,
        "coil_volume_m3": actual_coil_vol,
        "cell_size_min": actual_cell_min,
        "cell_size_max": actual_cell_max,
        "clearance_layers": actual_clearance,
        "pole_axial_cells": int(mesh_stats["pole_axial_cells"]),
        "pole_element_size": list(expected_pole_es),
    }

    engine = ElmerEngine(
        image=image,
        allow_pull=allow_pull,
        material_model="nonlinear",
        solve_timeout_s=7200,
        assembly_linear_tolerance=1e-3,
        assembly_linear_max_iterations=4000,
        max_iterations=max_iterations,
        nonlinear_tolerance=1e-5,
        assembly_layer_overrides=layer_overrides,
    )
    return {
        "tag": rung,
        "rung": rung,
        "spec": spec,
        "case": cand_case,
        "engine": engine,
        "diff_paths": paths,
        "containment": containment,
        "merge": shipped_merge,
        "layer_overrides": layer_overrides,
        "mesh_identity": mesh_identity,
    }


def validate_ladder_sif(sif_text: str) -> dict[str, bool]:
    """Verify required CoilSolver, Equation 2, tree-gauge, and no-Body-Force SIF markers."""
    if not isinstance(sif_text, str):
        raise ValueError(f"sif_text must be a str, got {type(sif_text).__name__}")
    for marker in _REQUIRED_SIF_MARKERS:
        if marker not in sif_text:
            raise ValueError(f"transformed SIF is missing required marker {marker!r}")
    if "Body Force" in sif_text:
        raise ValueError("transformed SIF must not contain any 'Body Force' reference or block")

    body_matches = [
        m for m in _BODY_BLOCK_RE.finditer(sif_text) if _COIL_NAME_RE.search(m.group(0))
    ]
    if len(body_matches) != 1:
        raise ValueError(
            f'expected exactly 1 Body block with Name = "coil", found {len(body_matches)}'
        )
    if _EQ2_LINE_RE.search(body_matches[0].group(0)) is None:
        raise ValueError('coil Body block is missing "Equation = 2"')

    return {
        "has_coil_solver": True,
        "has_equation_2": True,
        "has_elemental_coilcurrent": True,
        "has_tree_gauge": True,
        "body_force_removed": True,
    }


def ladder_sif(rung: str, sif_text: str) -> str:
    """Apply the round-14 CoilSolver/tree-gauge SIF transform via round-14 helpers."""
    _require_rung(rung)
    if not isinstance(sif_text, str):
        raise ValueError(f"sif_text must be a str, got {type(sif_text).__name__}")
    transformed = cc.coil_current_sif(
        cc.decorate_study_sif(sif_text),
        mechanism="coil",
        gauge="tree",
    )
    validate_ladder_sif(transformed)
    return transformed


def write_ladder_case(
    *,
    rung: str,
    out_path: Path,
    shipped_path: Path = TEAM20_CASE_PATH,
) -> dict[str, Any]:
    """Write a validated round-15 ladder variant case JSON outside ``examples/``."""
    _require_rung(rung)
    _refuse_examples_path(out_path, shipped_path=shipped_path)

    shipped_bytes = shipped_path.read_bytes()
    shipped_dict = json.loads(shipped_bytes.decode("utf-8"))
    if not isinstance(shipped_dict, Mapping):
        raise ValueError(f"{shipped_path} must contain a JSON object")

    variant_dict = build_ladder_variant_dict(rung, shipped_dict)
    payload = json.dumps(variant_dict, indent=2, sort_keys=True) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")

    if shipped_path.read_bytes() != shipped_bytes:
        raise RuntimeError(f"shipped example bytes changed unexpectedly: {shipped_path}")

    info = validate_ladder_case(rung, out_path)
    variant_case: Case = info["case"]
    engine: ElmerEngine = info["engine"]
    with tempfile.TemporaryDirectory(prefix="magwave-round15-deckcheck-") as tmp:
        _mesh_info, sif_text, _kind = engine._prepare_assembly(variant_case, Path(tmp) / "mesh")
    transformed = ladder_sif(rung, sif_text)
    deck_summary = validate_ladder_sif(transformed)
    return {
        "path": str(out_path),
        **info,
        "deck_summary": deck_summary,
    }


# ------------------------------------------------ 2. probes, quadrature & solve


def _probe_deviation_fields(value: float | None, measured: float) -> dict[str, float | None]:
    """Compare a probe Bz against the measured magnitude.

    The TEAM 20 statement tabulates P1/P2 as magnitudes (0.84 T / 0.63 T) while the model's gap
    Bz is signed negative (flux runs from the upper pole to the lower plate). The decision rule is
    evaluated on the magnitude |Bz|; the raw signed Bz and its deviation are recorded alongside.
    """
    if value is None or not math.isfinite(value):
        return {
            "value": None,
            "magnitude": None,
            "measured": measured,
            "signed_deviation": None,
            "rel_signed_deviation": None,
            "rel_error": None,
            "raw_signed_deviation": None,
            "raw_rel_signed_deviation": None,
        }
    magnitude = abs(float(value))
    signed = magnitude - measured
    raw_signed = float(value) - measured
    return {
        "value": float(value),
        "magnitude": float(magnitude),
        "measured": measured,
        "signed_deviation": float(signed),
        "rel_signed_deviation": float(signed / measured),
        "rel_error": float(abs(signed) / abs(measured)),
        "raw_signed_deviation": float(raw_signed),
        "raw_rel_signed_deviation": float(raw_signed / measured),
    }


def evaluate_probes(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]],
    b_nodal: np.ndarray,
) -> dict[str, Any]:
    """Sample ``case.probes`` via trilinear interpolation without snapping to grid nodes."""
    entries: list[dict[str, Any]] = []
    for idx, probe in enumerate(case.probes):
        if probe.quantity != "B":
            raise ValueError(f"probe[{idx}] expected quantity 'B', got {probe.quantity!r}")
        comp_idx = _AXIS_INDEX[probe.component]
        vec = _trilinear_sample(axis_lines, b_nodal, probe.point)
        val = float(vec[comp_idx])
        entries.append(
            {
                "name": f"P{idx + 1}",
                "point": [float(v) for v in probe.point],
                "quantity": str(probe.quantity),
                "component": str(probe.component),
                "value": val,
            }
        )

    p1_val = entries[0]["value"] if len(entries) >= 1 else None
    p2_val = entries[1]["value"] if len(entries) >= 2 else None
    p1 = _probe_deviation_fields(p1_val, MEASURED_PROBE_P1_BZ)
    p2 = _probe_deviation_fields(p2_val, MEASURED_PROBE_P2_BZ)

    return {
        "probes": entries,
        "probe_p1_bz": p1["value"],
        "probe_p2_bz": p2["value"],
        "probe_p1_bz_magnitude": p1["magnitude"],
        "probe_p2_bz_magnitude": p2["magnitude"],
        "probe_p1_rel_error": p1["rel_error"],
        "probe_p2_rel_error": p2["rel_error"],
        "probe_p1_signed_deviation": p1["signed_deviation"],
        "probe_p2_signed_deviation": p2["signed_deviation"],
        "probe_p1_rel_signed_deviation": p1["rel_signed_deviation"],
        "probe_p2_rel_signed_deviation": p2["rel_signed_deviation"],
        "probe_p1_raw_signed_deviation": p1["raw_signed_deviation"],
        "probe_p2_raw_signed_deviation": p2["raw_signed_deviation"],
        "probe_p1_raw_rel_signed_deviation": p1["raw_rel_signed_deviation"],
        "probe_p2_raw_rel_signed_deviation": p2["raw_rel_signed_deviation"],
    }


def evaluate_quadrature_sweep(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]],
    b_nodal: np.ndarray,
    rung: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate Maxwell ``pole_force_box`` across the rung's quadrature list on one solve."""
    _require_rung(rung)
    assert case.assembly is not None
    mw_box: BoxBounds = pole_force_box(case.assembly)
    mu_at = steel_mu_lookup(case.assembly)
    pairs = QUADRATURE_LIST if rung == "r0" else LADDER_QUADRATURE_LIST

    entries: list[dict[str, Any]] = []
    entry_9x5: dict[str, Any] | None = None
    for pair in pairs:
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


def _base_record(
    *,
    validated: Mapping[str, Any],
    max_iterations: int,
    digest: str,
    solver_version: str,
    wall_time_s: float,
    returncode: int,
    nl_converged: bool,
    nl_iters: int,
    nl_final_res: float,
    relc_history: list[float],
) -> dict[str, Any]:
    rung = str(validated["rung"])
    spec = validated["spec"]
    mi = validated["mesh_identity"]
    final_res_val = float(nl_final_res) if math.isfinite(float(nl_final_res)) else None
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
        "iterations": int(nl_iters),
        "max_iterations": int(max_iterations),
        "final_relative_residual": final_res_val,
        "relc_history": relc_history,
        "converged": bool(nl_converged),
        "returncode": int(returncode),
        "wall_time_s": float(wall_time_s),
        "gauge": "tree",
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
    return {
        "pole_exact_bz": None,
        "pole_mean_bz": None,
        "pole_mean_bz_refined": None,
        "yoke_mean_bz": None,
        "probes": None,
        "probe_p1_bz": None,
        "probe_p2_bz": None,
        "probe_p1_bz_magnitude": None,
        "probe_p2_bz_magnitude": None,
        "probe_p1_rel_error": None,
        "probe_p2_rel_error": None,
        "probe_p1_signed_deviation": None,
        "probe_p2_signed_deviation": None,
        "probe_p1_rel_signed_deviation": None,
        "probe_p2_rel_signed_deviation": None,
        "probe_p1_raw_signed_deviation": None,
        "probe_p2_raw_signed_deviation": None,
        "probe_p1_raw_rel_signed_deviation": None,
        "probe_p2_raw_rel_signed_deviation": None,
        "quadrature_sweep": None,
        "maxwell_force_n": None,
        "maxwell_force_z": None,
        "maxwell_force_refined_z": None,
        "maxwell_quadrature_rel_delta": None,
        "maxwell_force_faces": None,
        "maxwell_force_face_in_steel": None,
        "elmer_nodal_force_n": None,
        "elmer_nodal_force_z": None,
        "vtu_nodal_force_sum_n": None,
        "vtu_nodal_force_sum_z": None,
        "electric_field_energy_j": None,
        "magnetic_field_energy_j": None,
        "magnetic_coenergy_j": None,
        "m": None,
        "m_x": None,
        "m_y": None,
        "m_z": None,
        "m_coil": None,
        "m_steel": None,
        "symmetry_paired_nodes": None,
        "symmetry_mean_abs_bx_plus_mirror_t": None,
        "symmetry_max_abs_bx_plus_mirror_t": None,
        "symmetry_round13_paired_nodes": None,
        "symmetry_round13_mean_abs_bx_plus_mirror_t": None,
        "symmetry_round13_max_abs_bx_plus_mirror_t": None,
        "steel_node_count": None,
        "steel_node_mean_b": None,
        "div_max_abs_a_per_m3": None,
        "div_source_l1_a": None,
        "div_net_source_a": None,
        "div_max_abs_cell_flux_a": None,
        "div_face_jump_l1_a": None,
        "mid_arm_cut_currents": None,
        "loop_current_a": None,
        "repro_maxwell_force_z_delta_n": None,
        "repro_pole_exact_bz_delta_t": None,
    }


def run_rung(
    *,
    rung: str,
    out_path: Path,
    case_path: Path | None = None,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> int:
    """Validate and run one round-15 TEAM 20 ladder solve, appending one record to ``out_path``."""
    try:
        _require_rung(rung)
        _require_int_ge(max_iterations, 1, "max_iterations")
        if case_path is None:
            variant_source: Path | Mapping[str, Any] = build_ladder_variant_dict(rung)
        else:
            variant_source = case_path
        validated = validate_ladder_case(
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
            "to run the round-15 current-ladder solve"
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
    assert variant_case.assembly is not None

    try:
        with tempfile.TemporaryDirectory(prefix="magwave-elmer-round15-") as tmp:
            workdir = Path(tmp)
            os.chmod(workdir, 0o777)  # noqa: S103
            mesh_dir = workdir / "mesh"
            mesh_dir.mkdir()
            os.chmod(mesh_dir, 0o777)  # noqa: S103

            mesh_info, sif_text, _kind = engine._prepare_assembly(variant_case, mesh_dir)
            study_sif = ladder_sif(rung, sif_text)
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
                    cc._docker_run_cmd(workdir, image, script),
                    capture_output=True,
                    text=True,
                    timeout=7200,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"ElmerSolver timed out after 7200 s "
                    f"(rung={rung}, hexes={guard_hexes}, nodes={guard_nodes})"
                ) from exc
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
            probe_metrics = evaluate_probes(variant_case, axis_lines, b_nodal)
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

            repro_fz_delta = (
                float(entry_9x5["force_z"] - ROUND14_B0_REF["maxwell_force_z"])
                if rung == "r0"
                else None
            )
            repro_bz_delta = (
                float(pole_metrics["pole_exact_bz"] - ROUND14_B0_REF["pole_exact_bz"])
                if rung == "r0"
                else None
            )

            record = _base_record(
                validated=validated,
                max_iterations=max_iterations,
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
                    "repro_maxwell_force_z_delta_n": repro_fz_delta,
                    "repro_pole_exact_bz_delta_t": repro_bz_delta,
                }
            )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    round3._append_record(out_path, record)
    print(format_record_block(record))
    return 0


# ------------------------------------------------ 3. offline analysis


def successive_relative_changes(values: Sequence[float]) -> list[float]:
    """Return ``|v[i] - v[i+1]| / |v[i+1]|`` for each adjacent pair."""
    if isinstance(values, str | bytes) or not isinstance(values, Sequence) or not values:
        raise ValueError("values must be a non-empty sequence of finite numbers")
    nums = [_require_finite_float(v, f"values[{i}]") for i, v in enumerate(values)]
    out: list[float] = []
    for i in range(len(nums) - 1):
        denom = abs(nums[i + 1])
        if denom == 0.0:
            raise ValueError(f"zero denominator at values[{i + 1}]")
        out.append(abs(nums[i] - nums[i + 1]) / denom)
    return out


def is_monotone(values: Sequence[float]) -> bool:
    """Return True iff ``values`` is strictly increasing or strictly decreasing."""
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise ValueError("values must be a sequence of finite numbers")
    nums = [_require_finite_float(v, f"values[{i}]") for i, v in enumerate(values)]
    if len(nums) < 2:
        return False
    diffs = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
    return all(d > 0.0 for d in diffs) or all(d < 0.0 for d in diffs)


def richardson_estimate(
    *,
    f2: float,
    f3: float,
    ratio: float | None,
    r_h: float,
    label: str,
) -> dict[str, Any]:
    """Compute observed order, Richardson extrapolation, disc error, and GCI."""
    lines: list[str] = [f"### {label} (r_h = {r_h:.6f})"]
    if not math.isfinite(r_h) or r_h <= 1.0:
        reason = f"{label}: refinement ratio r_h={r_h:.6f} <= 1.0"
        lines.append(f"  status: invalid ({reason})")
        return {
            "valid": False,
            "label": label,
            "r_h": r_h,
            "p": None,
            "fz_extrap": None,
            "rel_vs_measured": None,
            "disc_err": None,
            "gci": None,
            "reason": reason,
            "lines": lines,
        }
    if ratio is None or not math.isfinite(ratio) or ratio <= 1.0:
        ratio_str = "undef" if ratio is None else f"{ratio:.6f}"
        reason = (
            f"{label}: convergence ratio (F1-F2)/(F2-F3) = {ratio_str} <= 1.0 (not contracting)"
        )
        lines.append(f"  status: invalid ({reason})")
        return {
            "valid": False,
            "label": label,
            "r_h": r_h,
            "p": None,
            "fz_extrap": None,
            "rel_vs_measured": None,
            "disc_err": None,
            "gci": None,
            "reason": reason,
            "lines": lines,
        }

    order_p = math.log(ratio) / math.log(r_h)
    denom = r_h**order_p - 1.0
    if not math.isfinite(order_p) or denom <= 0.0:
        reason = f"{label}: non-positive Richardson denominator for p={order_p:.6f}"
        lines.append(f"  status: invalid ({reason})")
        return {
            "valid": False,
            "label": label,
            "r_h": r_h,
            "p": None,
            "fz_extrap": None,
            "rel_vs_measured": None,
            "disc_err": None,
            "gci": None,
            "reason": reason,
            "lines": lines,
        }

    fz_extrap = f3 + (f3 - f2) / denom
    rel_vs_measured = abs(abs(fz_extrap) - MEASURED_FZ_MAG) / MEASURED_FZ_MAG
    disc_err = abs(fz_extrap - f3) / max(abs(fz_extrap), 1e-30)
    gci = 1.25 * disc_err
    lines.extend(
        [
            f"  observed_order_p         : {order_p:.6f}",
            f"  Fz_extrap                : {fz_extrap:+.6f} N (|Fz_extrap| = {abs(fz_extrap):.6f} N)",
            f"  |Fz_extrap - 54.4| / 54.4: {rel_vs_measured:.4%}",
            f"  finest_disc_error_pct    : {disc_err * 100.0:.4f}%",
            f"  finest_GCI_pct           : {gci * 100.0:.4f}%  (Roache factor 1.25)",
        ]
    )
    return {
        "valid": True,
        "label": label,
        "r_h": r_h,
        "p": order_p,
        "fz_extrap": fz_extrap,
        "rel_vs_measured": rel_vs_measured,
        "disc_err": disc_err,
        "gci": gci,
        "reason": None,
        "lines": lines,
    }


def probe_evaluation(p1_bz: float | None, p2_bz: float | None) -> dict[str, Any]:
    """Evaluate P1/P2 gap-field magnitudes against 0.84 / 0.63 T (5% inclusive).

    The measured statement values are magnitudes; the model's gap Bz is signed negative. The rule
    is applied to |Bz| and the raw signed Bz is reported alongside.
    """
    p1_num = _finite_number(p1_bz)
    p2_num = _finite_number(p2_bz)
    p1 = _probe_deviation_fields(p1_num, MEASURED_PROBE_P1_BZ)
    p2 = _probe_deviation_fields(p2_num, MEASURED_PROBE_P2_BZ)

    p1_mag = p1["magnitude"]
    p2_mag = p2["magnitude"]
    p1_ok = None if p1_mag is None else (PROBE_P1_BAND_T[0] <= p1_mag <= PROBE_P1_BAND_T[1])
    p2_ok = None if p2_mag is None else (PROBE_P2_BAND_T[0] <= p2_mag <= PROBE_P2_BAND_T[1])
    p1["within_tol"] = p1_ok
    p2["within_tol"] = p2_ok
    matches = None if (p1_ok is None or p2_ok is None) else bool(p1_ok and p2_ok)
    return {"p1": p1, "p2": p2, "matches": matches}


def check_loop_current(loop_current_a: Any) -> dict[str, Any]:
    """Check whether ``loop_current_a`` is within 3000.0 +/- 1e-3 A (inclusive)."""
    val = _finite_number(loop_current_a)
    if val is None:
        return {"valid": False, "passed": False, "value": None, "deviation_a": None}
    passed = LOOP_CURRENT_BAND_A[0] <= val <= LOOP_CURRENT_BAND_A[1]
    return {
        "valid": True,
        "passed": bool(passed),
        "value": val,
        "deviation_a": val - TARGET_COIL_CURRENT_AT,
    }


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


def _sweep_map(record: Mapping[str, Any] | None) -> dict[tuple[int, int], Mapping[str, Any]]:
    if record is None:
        return {}
    raw = record.get("quadrature_sweep")
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return {}
    out: dict[tuple[int, int], Mapping[str, Any]] = {}
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        samples = entry.get("samples")
        if (
            isinstance(samples, Sequence)
            and not isinstance(samples, str | bytes)
            and len(samples) == 2
        ):
            out[(int(samples[0]), int(samples[1]))] = entry
    return out


def analyse_quadrature(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Analyse the Stage 1 r0 face quadrature sweep beside the round-3 old-current values."""
    latest = _latest_by_rung(records)
    r0 = latest.get("r0")
    lines: list[str] = []

    old_pairs = list(QUADRATURE_LIST)
    old_vals = [OLD_CURRENT_QUADRATURE[p] for p in old_pairs]
    old_q33_65 = successive_relative_changes(
        [OLD_CURRENT_QUADRATURE[(33, 17)], OLD_CURRENT_QUADRATURE[(65, 33)]]
    )[0]
    old_mono = is_monotone(old_vals)

    if r0 is None:
        lines.append("MISSING RUNG: r0 record not present for Stage 1 quadrature comparison.")
        lines.append(
            f"Old-current (round 3) reference: (33,17)->(65,33) = {old_q33_65 * 100.0:.4f}%, "
            f"monotone={old_mono}"
        )
        return {
            "present": False,
            "monotone": None,
            "f_33x17": None,
            "f_65x33": None,
            "q33_to_65_rel": None,
            "finest_successive_rel": None,
            "settled": None,
            "old_q33_to_65_rel": old_q33_65,
            "old_monotone": old_mono,
            "lines": lines,
        }

    smap = _sweep_map(r0)
    if not smap:
        lines.append("MISSING RUNG: r0 record has no quadrature_sweep entries.")
        lines.append(
            f"Old-current (round 3) reference: (33,17)->(65,33) = {old_q33_65 * 100.0:.4f}%, "
            f"monotone={old_mono}"
        )
        return {
            "present": False,
            "monotone": None,
            "f_33x17": None,
            "f_65x33": None,
            "q33_to_65_rel": None,
            "finest_successive_rel": None,
            "settled": None,
            "old_q33_to_65_rel": old_q33_65,
            "old_monotone": old_mono,
            "lines": lines,
        }

    ordered_pairs = sorted(smap.keys(), key=lambda p: (p[0] * p[1], p[0], p[1]))
    corr_vals: list[float] = []
    all_finite = True
    for p in ordered_pairs:
        v = _finite_number(smap[p].get("force_z"))
        if v is None:
            all_finite = False
        else:
            corr_vals.append(v)

    succ_rel: list[float | None] = [None] * len(ordered_pairs)
    if all_finite and len(corr_vals) >= 2 and all(abs(v) > 0.0 for v in corr_vals[1:]):
        computed = successive_relative_changes(corr_vals)
        for idx, rel in enumerate(computed, start=1):
            succ_rel[idx] = rel

    lines.extend(
        [
            (
                "| samples | samples/face | old Fz (N) | corrected Fz (N) | "
                "corr - old (N) | succ rel chg (%) | quad_rel_delta (%) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for idx, pair in enumerate(ordered_pairs):
        entry = smap[pair]
        old_v = OLD_CURRENT_QUADRATURE.get(pair)
        corr_v = _finite_number(entry.get("force_z"))
        diff_v = (corr_v - old_v) if (corr_v is not None and old_v is not None) else None
        q_delta = _finite_number(entry.get("quadrature_rel_delta"))
        rel_s = _fmt_opt_pct(succ_rel[idx])
        qd_s = _fmt_opt_pct(q_delta)
        lines.append(
            f"| ({pair[0]},{pair[1]}) | {pair[0] * pair[1]} | "
            f"{_fmt_opt_float(old_v, '+.6f')} | {_fmt_opt_float(corr_v, '+.6f')} | "
            f"{_fmt_opt_float(diff_v, '+.6f')} | {rel_s} | {qd_s} |"
        )

    monotone = is_monotone(corr_vals) if (all_finite and len(corr_vals) >= 2) else False
    f_33 = _finite_number(smap[(33, 17)].get("force_z")) if (33, 17) in smap else None
    f_65 = _finite_number(smap[(65, 33)].get("force_z")) if (65, 33) in smap else None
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
                f"Corrected sequence monotone: {monotone}; "
                f"(33,17)={_fmt_opt_float(f_33, '+.6f')} N; "
                f"(65,33)={_fmt_opt_float(f_65, '+.6f')} N; "
                f"(33,17)->(65,33)={_fmt_opt_pct(q33_to_65_rel)}; "
                f"finest successive={_fmt_opt_pct(finest_succ)}; "
                f"settled={settled} (<= {QUADRATURE_SETTLE_TOL * 100.0:.1f}% and monotone)"
            ),
            (
                f"Old-current (round 3) reference: (33,17)->(65,33) = {old_q33_65 * 100.0:.4f}% "
                f"(non-monotone: monotone={old_mono})"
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
        "old_q33_to_65_rel": old_q33_65,
        "old_monotone": old_mono,
        "lines": lines,
    }


def _extract_mx(record: Mapping[str, Any]) -> float | None:
    mx = _finite_number(record.get("m_x"))
    if mx is not None:
        return mx
    m_raw = record.get("m")
    if isinstance(m_raw, Sequence) and not isinstance(m_raw, str | bytes) and len(m_raw) == 3:
        return _finite_number(m_raw[0])
    return None


def _sweep_force_z(record: Mapping[str, Any], pair: tuple[int, int]) -> float | None:
    smap = _sweep_map(record)
    if pair in smap:
        return _finite_number(smap[pair].get("force_z"))
    if pair == (9, 5):
        return _finite_number(record.get("maxwell_force_z"))
    if pair == (17, 9):
        return _finite_number(record.get("maxwell_force_refined_z"))
    return None


def analyse_ladder(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Analyse the Stage 2 clearance ladder records r0..r3."""
    latest = _latest_by_rung(records)
    present_rungs = [r for r in RUNG_ORDER if r in latest]
    missing_rungs = [r for r in RUNG_ORDER if r not in latest]
    lines: list[str] = []

    if missing_rungs:
        lines.append(f"MISSING RUNG: {', '.join(missing_rungs)}")

    lines.extend(
        [
            (
                "| rung | side mm | gap | hexes | nodes | wall (s) | iter | residual | conv | "
                "pole_exact_bz | pole 9x5 | pole 17x9 | yoke Bz | P1 Bz | P2 Bz | "
                "Fz (9,5) | Fz (17,9) | Fz (33,17) | nodal Fz | U (J) | W' (J) | "
                "sym mean | sym max | m_x | loop A | div L1 | div net | div max|div| |"
            ),
            "| --- " * 28 + "|",
        ]
    )

    for rung in present_rungs:
        rec = latest[rung]
        side_mm = _finite_number(rec.get("side_cell_mm"))
        side_s = "shipped" if side_mm is None else f"{side_mm:.4f}"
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

    # Per-face Maxwell breakdown for (9,5), (17,9), (33,17)
    lines.extend(["", "#### Maxwell per-face breakdown"])
    face_cols: list[tuple[str, tuple[int, int], Mapping[str, Any] | None]] = []
    for rung in present_rungs:
        rec = latest[rung]
        smap = _sweep_map(rec)
        for pair in LADDER_QUADRATURE_LIST:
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
            vals = [_finite_number(fmap.get(fname)) for fname in _FACE_ORDER]
            if all(v is not None for v in vals):
                totals.append(f"{sum(float(v) for v in vals if v is not None):+.6f}")
            else:
                totals.append("n/a")
        lines.append("| total | " + " | ".join(totals) + " |")

    # Ratio and Richardson on r1, r2, r3
    r_h_gap = (CLEARANCE_MM / 5.0) / (CLEARANCE_MM / 7.0)
    r_h_side = (1.1666666666666667) / (0.7777777777777778)

    ladder_fz_seq: list[float] = []
    for rung in present_rungs:
        fz = _finite_number(latest[rung].get("maxwell_force_z"))
        if fz is not None:
            ladder_fz_seq.append(fz)
    ladder_monotone = is_monotone(ladder_fz_seq) if len(ladder_fz_seq) >= 2 else False

    f1 = _finite_number(latest["r1"].get("maxwell_force_z")) if "r1" in latest else None
    f2 = _finite_number(latest["r2"].get("maxwell_force_z")) if "r2" in latest else None
    f3 = _finite_number(latest["r3"].get("maxwell_force_z")) if "r3" in latest else None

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
        missing_f = [tag for tag, val in (("r1", f1), ("r2", f2), ("r3", f3)) if val is None]
        lines.append(f"MISSING RUNG for ratio/Richardson: {', '.join(missing_f)}")
        if f2 is not None and f3 is not None and abs(f3) > 0.0:
            two_finest_rel = abs(f2 - f3) / abs(f3)
            lines.append(f"two_finest_rel (r2 vs r3) = {two_finest_rel * 100.0:.4f}%")

    # Field summary
    lines.extend(["", "#### Pole field per rung vs -1.75 T"])
    lines.append("| rung | pole_exact_bz (T) | signed err (%) | abs rel err (%) |")
    lines.append("| --- | ---: | ---: | ---: |")
    bz_values: dict[str, float] = {}
    for rung in present_rungs:
        bz = _finite_number(latest[rung].get("pole_exact_bz"))
        if bz is None:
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
    bz_finest = bz_values.get("r3")
    if bz_finest is not None and abs(bz_finest) > 0.0 and bz_values:
        all_bz = list(bz_values.values())
        field_spread = (max(all_bz) - min(all_bz)) / abs(bz_finest)
        field_max_dev = max(abs(v - bz_finest) for v in all_bz) / abs(bz_finest)
        lines.append(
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
    all_loop_ok = bool(present_rungs)
    for rung in present_rungs:
        rec = latest[rung]
        lc = check_loop_current(rec.get("loop_current_a"))
        loop_results[rung] = lc
        if not lc["passed"]:
            all_loop_ok = False
        status = "PASS" if lc["passed"] else "FAIL"
        lines.append(
            f"  {rung}: loop_current_a={_fmt_opt_float(lc['value'], '.6f')} A [{status}], "
            f"div_max|div|={_fmt_opt_float(rec.get('div_max_abs_a_per_m3'), '.6e')} A/m^3, "
            f"div_L1={_fmt_opt_float(rec.get('div_source_l1_a'), '.3f')} A, "
            f"div_net={_fmt_opt_float(rec.get('div_net_source_a'), '.3e')} A, "
            f"max|div*V|={_fmt_opt_float(rec.get('div_max_abs_cell_flux_a'), '.3f')} A, "
            f"face_jump_L1={_fmt_opt_float(rec.get('div_face_jump_l1_a'), '.3f')} A"
        )
    overall_loop = "PASS" if all_loop_ok else "FAIL"
    lines.append(f"  overall loop current check: {overall_loop}")

    return {
        "latest": latest,
        "present_rungs": present_rungs,
        "missing_rungs": missing_rungs,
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
        "bz_finest": bz_finest,
        "field_spread_about_finest": field_spread,
        "field_max_dev_from_finest": field_max_dev,
        "loop_results": loop_results,
        "loop_all_passed": all_loop_ok,
        "lines": lines,
    }


def verdicts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate all four pre-declared round-15 decision-rule clauses."""
    quad = analyse_quadrature(records)
    lad = analyse_ladder(records)
    latest = lad["latest"]
    lines: list[str] = [PREDECLARED_RULE_TEXT, ""]

    # 1. Force convergence
    f1, f2, f3 = lad["f1"], lad["f2"], lad["f3"]
    ratio = lad["ratio"]
    two_finest_rel = lad["two_finest_rel"]
    est_gap = lad["est_gap"]
    est_side = lad["est_side"]
    if f1 is None or f2 is None or f3 is None:
        force_status = "missing_rung"
        force_converges: bool | None = None
        lines.append("1. Force: MISSING RUNG (need r1, r2, r3 maxwell_force_z)")
    else:
        p_gap = est_gap["p"] if (est_gap and est_gap["valid"]) else None
        p_side = est_side["p"] if (est_side and est_side["valid"]) else None
        order_ok = (
            ratio is not None
            and math.isfinite(ratio)
            and ratio > 0.0
            and ((p_gap is not None and p_gap >= 1.0) or (p_side is not None and p_side >= 1.0))
        )
        finest_ok = two_finest_rel is not None and two_finest_rel <= LADDER_FINEST_PAIR_TOL
        force_converges = bool((lad["ladder_monotone"] or order_ok) and finest_ok)
        if force_converges:
            force_status = "converges"
            gap_ext = _fmt_opt_float(est_gap["fz_extrap"] if est_gap else None, "+.6f")
            side_ext = _fmt_opt_float(est_side["fz_extrap"] if est_side else None, "+.6f")
            gap_err = _fmt_opt_pct(est_gap["rel_vs_measured"] if est_gap else None)
            side_err = _fmt_opt_pct(est_side["rel_vs_measured"] if est_side else None)
            lines.append(
                f"1. Force: converges "
                f"(monotone={lad['ladder_monotone']}, order_ok={order_ok}, "
                f"two_finest_rel={_fmt_opt_pct(two_finest_rel)}, "
                f"F_inf_gap={gap_ext} N [{gap_err} vs 54.4 N], "
                f"F_inf_side={side_ext} N [{side_err} vs 54.4 N])"
            )
        else:
            force_status = "not_converged"
            ratio_s = "undef" if ratio is None else f"{ratio:.6f}"
            lines.append(
                f"1. Force: still not converged "
                f"(ratio={ratio_s}, monotone={lad['ladder_monotone']}, "
                f"spread_r1_r3={_fmt_opt_float(lad['spread_r1_r3_n'], '.6f')} N "
                f"[{_fmt_opt_pct(lad['spread_r1_r3_rel'])} of mean], "
                f"two_finest_rel={_fmt_opt_pct(two_finest_rel)}, "
                f"finest={f3:+.6f} N)"
            )

    # 2. Field convergence
    bz_finest = lad["bz_finest"]
    field_spread = lad["field_spread_about_finest"]
    if bz_finest is None or field_spread is None:
        field_status = "missing_rung"
        field_converges: bool | None = None
        lines.append("2. Field: MISSING RUNG (need r3 pole_exact_bz)")
    else:
        finest_in_band = FIELD_BAND_T[0] <= bz_finest <= FIELD_BAND_T[1]
        spread_ok = field_spread <= FIELD_SPREAD_TOL
        field_converges = bool(finest_in_band and spread_ok)
        field_status = "converges" if field_converges else "not_converged"
        finest_rel = abs(bz_finest - MEASURED_POLE_BZ) / abs(MEASURED_POLE_BZ)
        lines.append(
            f"2. Field: {'converges' if field_converges else 'not converged'} "
            f"(r3={bz_finest:+.6f} T, rel_err={finest_rel * 100.0:.4f}% vs 4.5%, "
            f"spread_about_finest={field_spread * 100.0:.4f}% vs 5.0%)"
        )

    # 3. Quadrature settled
    if not quad["present"]:
        quad_status = "missing_rung"
        quad_settled: bool | None = None
        lines.append("3. Quadrature: MISSING RUNG (need r0 quadrature_sweep)")
    else:
        quad_settled = bool(quad["settled"])
        quad_status = "settled" if quad_settled else "not_settled"
        lines.append(
            f"3. Quadrature: {'settled' if quad_settled else 'not settled'} "
            f"((33,17)->(65,33)={_fmt_opt_pct(quad['q33_to_65_rel'])} vs 1.0%, "
            f"monotone={quad['monotone']})"
        )

    # 4. Gap field probes
    probe_rec = next(
        (
            latest[r]
            for r in reversed(RUNG_ORDER)
            if r in latest
            and _finite_number(latest[r].get("probe_p1_bz")) is not None
            and _finite_number(latest[r].get("probe_p2_bz")) is not None
        ),
        None,
    )
    if probe_rec is None:
        probe_status = "missing_rung"
        probe_matches: bool | None = None
        probe_eval: dict[str, Any] | None = None
        lines.append("4. Gap field: MISSING RUNG (need finite probe_p1_bz and probe_p2_bz)")
    else:
        probe_eval = probe_evaluation(probe_rec.get("probe_p1_bz"), probe_rec.get("probe_p2_bz"))
        probe_matches = bool(probe_eval["matches"])
        probe_status = "matches" if probe_matches else "does_not_match"
        p1, p2 = probe_eval["p1"], probe_eval["p2"]
        p_tag = probe_rec.get("tag") or probe_rec.get("rung")
        lines.append(
            f"4. Gap field ({p_tag}): {'matches measurement' if probe_matches else 'does not match measurement'} "
            f"(P1: Bz={p1['value']:+.6f} T, |Bz|={p1['magnitude']:.6f} T, "
            f"|Bz| dev={p1['signed_deviation']:+.6f} T [{p1['rel_signed_deviation'] * 100.0:+.4f}% "
            f"vs 0.84 T]; P2: Bz={p2['value']:+.6f} T, |Bz|={p2['magnitude']:.6f} T, "
            f"|Bz| dev={p2['signed_deviation']:+.6f} T [{p2['rel_signed_deviation'] * 100.0:+.4f}% "
            f"vs 0.63 T])"
        )

    return {
        "rule_text": PREDECLARED_RULE_TEXT,
        "force": {
            "status": force_status,
            "converges": force_converges,
            "ratio": ratio,
            "two_finest_rel": two_finest_rel,
            "est_gap": est_gap,
            "est_side": est_side,
        },
        "field": {
            "status": field_status,
            "converges": field_converges,
            "bz_finest": bz_finest,
            "field_spread_about_finest": field_spread,
        },
        "quadrature": {
            "status": quad_status,
            "settled": quad_settled,
            "q33_to_65_rel": quad["q33_to_65_rel"],
            "monotone": quad["monotone"],
        },
        "gap_field": {
            "status": probe_status,
            "matches": probe_matches,
            "evaluation": probe_eval,
        },
        "lines": lines,
    }


def analyse(records: Sequence[Mapping[str, Any]]) -> str:
    """Emit the complete offline round-15 analysis report."""
    if isinstance(records, str | bytes) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")

    quad = analyse_quadrature(records)
    lad = analyse_ladder(records)
    verd = verdicts(records)

    lines = [
        "## TEAM 20 round-15 current ladder",
        "",
        "### Stage 1 face quadrature (corrected vs old current)",
        *quad["lines"],
        "",
        "### Stage 2 clearance ladder (corrected current)",
        *lad["lines"],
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
    """Format a human-readable summary block for one round-15 current-ladder record."""
    tag = str(record.get("tag") or record.get("rung") or "n/a")
    side_mm = _finite_number(record.get("side_cell_mm"))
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

    lines = [
        f"=== TEAM 20 Round-15 Current Ladder [{tag}] ===",
        f"  rung / side_cell_mm      : {tag} / {side_s}",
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
        (
            f"  r0 repro vs round-14 B0  : "
            f"dFz={_fmt_opt_float(record.get('repro_maxwell_force_z_delta_n'), '+.6e')} N, "
            f"dBz={_fmt_opt_float(record.get('repro_pole_exact_bz_delta_t'), '+.6e')} T"
        ),
        f"  image_digest             : {record.get('image_digest', 'n/a')}",
        f"  solver_version           : {record.get('solver_version', 'n/a')}",
    ]
    return "\n".join(lines)


# ------------------------------------------------ 5. CLI


def run_build(*, tag: str, out_path: Path | None) -> int:
    """Build, write, and validate one round-15 ladder variant case JSON."""
    try:
        dest = out_path if out_path is not None else default_case_path(tag)
        info = write_ladder_case(rung=tag, out_path=dest)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mi = info["mesh_identity"]
    print(f"Wrote round-15 ladder variant {info['rung']} case: {info['path']}")
    print(f"  diff_paths              : {info['diff_paths']}")
    print(f"  layer_overrides         : {info['layer_overrides']}")
    print(
        f"  mesh_identity           : elements={mi['elements']}, nodes={mi['nodes']}, "
        f"axis_line_counts={mi['axis_line_counts']}, coil_cells={mi['coil_cells']}, "
        f"clearance_layers={mi['clearance_layers']}, "
        f"cell_size=[{mi['cell_size_min']:.6g}, {mi['cell_size_max']:.6g}] m"
    )
    return 0


def run_analyse(*, records_path: Path) -> int:
    """Load saved JSON records and print the round-15 current-ladder analysis."""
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
    """Build the CLI argument parser for round-15 TEAM 20 current-ladder runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build",
        help="write a round-15 ladder variant case JSON outside examples/",
    )
    p_build.add_argument("--tag", required=True, choices=RUNG_ORDER)
    p_build.add_argument("--out", type=Path, default=None)

    p_run = subparsers.add_parser(
        "run",
        help="run one env-gated TEAM 20 round-15 current-ladder solve",
    )
    p_run.add_argument("--tag", required=True, choices=RUNG_ORDER)
    p_run.add_argument("--case", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=DEFAULT_RECORD_PATH)
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--allow-pull", action="store_true")
    p_run.add_argument("--max-iterations", type=int, default=40, metavar="INT")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved round-15 current-ladder records without Docker",
    )
    p_analyse.add_argument("--records", required=True, type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-15 TEAM 20 current-ladder study."""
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
        )
    if args.command == "analyse":
        return run_analyse(records_path=args.records)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
