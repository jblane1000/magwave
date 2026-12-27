#!/usr/bin/env python3
"""M7 Phase B3b round-14 TEAM 20 divergence-free coil current runner and analyser.

Investigates whether the piecewise-constant four-box coil current density in the
shipped TEAM 20 case (whose normal component jumps across the four internal
arm-junction faces and four outer corner faces, 24 000.0 A total face-normal jump
and 21 600.0 A volume-weighted L1 cell-face-flux divergence on B0) drives the
tree-gauge asymmetry and gauge sensitivity measured in round 13.

Stage 0 findings encoded here (pinned image ``scimulate/elmer:latest``, Elmer 9.0):

- Mechanism (a) ``jfix`` (``Fix Input Current Density = Logical true`` in
  ``WhitneyAVSolver``): solves once for ``jfix`` (J_fixed = J_input - grad(jfix)),
  but the nonlinear loop hits a convergence ceiling at tolerance 1e-5 / cap 40 in
  both gauges (tree RELC band ~6.5e-3 to 2.3e-2, exit 1; lagrange RELC band ~7e-5
  to 1e-3). Supported offline for transform and ceiling recording; not used for
  Stage 1.
- Mechanism (b) ``coil`` (``CoilSolver`` on one merged closed coil body ``coil``):
  chosen Stage 1 mechanism. Keeps the exact tensor grid (B0: 68 850 hexes / 74 060
  nodes; B2: 59 168 / 63 888) and coil volume (3.964464e-4 m^3, 9 750 cells).
  Uses ``Coil Normal(3) = Real 0.0 0.0 1.0``, ``Normalize Coil Current = Logical
  False``, ``Use Unity Conductivity = Logical True``, ``Calculate Elemental Fields
  = Logical True``, and ``Use Elemental CoilCurrent = Logical True``.

Subcommands:

1. ``build``: writes a merged-coil variant case JSON outside ``examples/`` and
   verifies diffs, containment, mesh identity, and the CoilSolver SIF transform.
2. ``run``: validates the variant case before the ``MAGWAVE_TEAM20_SOLVE=1`` env
   gate and Docker, then runs one nonlinear 3000 AT Elmer solve and records field,
   force, energy, moment, symmetry, and current diagnostics.
3. ``analyse``: reads saved JSON record lists without running Docker and prints
   the records table, Maxwell per-face table, B0/B2 box spread arithmetic,
   pre-declared decision rule, and gauge sensitivity.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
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
import team20_open_boundary as round13  # noqa: E402
import team20_polefield_round6 as round6  # noqa: E402
import team20_polefield_round7 as round7  # noqa: E402
from magwave.cases import AssemblyRegion, Case  # noqa: E402
from magwave.engines.elmer.engine import ElmerEngine  # noqa: E402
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
from magwave.units import MU0 as MU0  # noqa: E402

STUDY: str = "coilcurrent"
BASELINE_RUNG_TAG: str = "B0"
SECOND_RUNG_TAG: str = "B2"
RUNG_SCALES: dict[str, float] = boxfamily.RUNG_SCALES
RUNG_TAGS: tuple[str, ...] = boxfamily.RUNG_TAGS
RUNG_ARMS: dict[str, str] = boxfamily.RUNG_ARMS

DEFAULT_OUT_DIR: Path = ROOT / "build" / "team20-round14"
DEFAULT_RECORD_PATH: Path = DEFAULT_OUT_DIR / "coilcurrent.json"

BASE_EXCITATION_AT: float = 3000.0
MEASURED_POLE_BZ: float = -1.75
MEASURED_FZ_MAG: float = 54.4
FORCE_GATE_TOL: float = 0.05

TARGET_COIL_CURRENT_AT: float = 3000.0
COIL_CURRENT_MECHANISMS: tuple[str, ...] = ("coil", "jfix")
DEFAULT_MECHANISM: str = "coil"

COMMON_MODE_SYM_MEAN_MAX: float = 1e-3
COMMON_MODE_MX_MAX: float = 1.0
FORCE_BAND_N: tuple[float, float] = (51.68, 57.12)
FIELD_BAND_T: tuple[float, float] = (-1.82875, -1.67125)
BASELINE_TREE_FZ: float = -77.221452
BASELINE_TREE_SYM_MEAN: float = 0.045196
BASELINE_TREE_MX: float = 28.0266
BASELINE_TREE_POLE: float = -1.744407
BASELINE_LAGRANGE_FZ: float = -106.048451
BASELINE_LAGRANGE_POLE: float = -1.975015
BASELINE_LAGRANGE_SYM_MEAN: float = 5.2e-7
BASELINE_LAGRANGE_MX: float = 1.2e-6
SYM_ASYM_SURVIVES_T: float = 0.022598
FORCE_MOVE_MIN_N: float = 0.05 * 77.221452
GAUGE_FORCE_TOL: float = 0.05
GAUGE_FIELD_TOL: float = 0.005
ROUND12_DIRICHLET_FORCE_SPREAD_FRAC: float = round13.ROUND12_DIRICHLET_FORCE_SPREAD_FRAC
ROUND12_DIRICHLET_FIELD_SPREAD_FRAC: float = round13.ROUND12_DIRICHLET_FIELD_SPREAD_FRAC

VERDICT_COMMON_MODE: str = "The current model is the common-mode cause"
VERDICT_LIVE_CONTRIBUTOR: str = "A live contributor"
VERDICT_NOT_CAUSE: str = "Not the cause"
VERDICT_NO_RULE: str = "No pre-declared rule fired"
GAUGE_VERDICT_GONE: str = "Gauge sensitivity disappears"
GAUGE_VERDICT_SURVIVES: str = "Gauge sensitivity survives"

SHIPPED_COIL_VOLUME_M3: float = 3.964464e-4

GEOMETRY_DESC: str = (
    "TEAM 20 round-14 divergence-free coil current study on the shipped tensor grid: "
    "the four coil boxes are merged into one closed coil body 'coil' with CoilSolver "
    "(or kept with WhitneyAVSolver Fix Input Current Density = Logical true) under "
    "Dirichlet AV = 0 outer boundary conditions."
)
CLEARANCE_POLICY_DESC: str = round6.CLEARANCE_POLICY_DESC
NODAL_METHOD_DESC: str = round6.NODAL_METHOD_DESC
ENERGY_METHOD_DESC: str = round5.ENERGY_METHOD_DESC
EXACT_METHOD_DESC: str = round7.EXACT_METHOD_DESC

COIL_CURRENT_MODEL_DESC: str = (
    "CoilSolver closed merged square annulus, Desired Coil Current 3000 A, "
    "Normalize Coil Current False, Use Elemental CoilCurrent"
)
JFIX_CURRENT_MODEL_DESC: str = (
    "WhitneyAVSolver Fix Input Current Density True, J = J_input - grad(Jfix)"
)

COIL_SOLVER_BLOCK: str = """Solver 4
  Exec Solver = Before Simulation
  Equation = "coil"
  Procedure = "CoilSolver" "CoilSolver"
  Desired Coil Current = Real 3000.0
  Coil Closed = Logical True
  Coil Normal(3) = Real 0.0 0.0 1.0
  Normalize Coil Current = Logical False
  Calculate Coil Current = Logical True
  Calculate Elemental Fields = Logical True
  Fix Input Current Density = Logical False
  Use Unity Conductivity = Logical True
  Linear System Solver = direct
  Linear System Direct Method = mumps
End"""

exact_surface_mean = round7.exact_surface_mean
compute_pole_field_metrics = round7.compute_pole_field_metrics
decorate_study_sif = round6.decorate_study_sif
compute_yoke_mean_bz_metrics = boxfamily.compute_yoke_mean_bz_metrics
gate_arithmetic = boxfamily.gate_arithmetic
write_rung = boxfamily.write_rung
check_containment = boxfamily.check_containment
diff_paths = boxfamily.diff_paths
_load_records = round3._load_records
_append_record = round3._append_record

_AXIS_TOL: float = 1e-12
_SYM_AXIS_TOL: float = 1e-9
_VOL_REL_TOL: float = 1e-12
_FACE_ORDER: tuple[str, ...] = ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max")
_VALID_GAUGES: tuple[str, ...] = ("tree", "lagrange")
_TREE_TRUE_MARKER: str = "Use Tree Gauge = Logical True"
_TREE_FALSE_MARKER: str = "Use Tree Gauge = Logical False"
_LAGRANGE_FALSE_MARKER: str = "Use Lagrange Gauge = Logical False"
_LAGRANGE_TRUE_MARKER: str = "Use Lagrange Gauge = Logical True"
_FIX_FALSE_MARKER: str = "Fix Input Current Density = Logical false"
_FIX_TRUE_MARKER: str = "Fix Input Current Density = Logical true"
_EQ1_BLOCK_MARKER: str = "Equation 1\n  Active Solvers(3) = 1 2 3\nEnd\n"
_EQ2_BLOCK_TEXT: str = "Equation 1\n  Active Solvers(3) = 1 2 3\nEnd\n\nEquation 2\n  Active Solvers(4) = 1 2 3 4\nEnd\n"
_BODY_BLOCK_RE = re.compile(r"(?ms)^Body\s+\d+[ \t]*\n.*?^End[ \t]*$")
_COIL_NAME_RE = re.compile(r'^[ \t]*Name\s*=\s*"coil"[ \t]*$', re.MULTILINE)
_EQ1_LINE_RE = re.compile(r"^([ \t]*)Equation\s*=\s*1[ \t]*$", re.MULTILINE)
_BODY_FORCE_REF_RE = re.compile(r"(?m)^[ \t]*Body Force\s*=\s*\d+[ \t]*\n")
_BODY_FORCE_BLOCK_RE = re.compile(r"(?ms)^Body Force\s+\d+[ \t]*\n.*?^End[ \t]*\n?")
_SOLVER4_RE = re.compile(r"(?m)^\s*Solver\s+4\b")
_NONLIN_ITER_MGDYN_RE = re.compile(
    r"ComputeChange:\s*NS\s*\(\s*ITER\s*=\s*(\d+)\s*\)\s*"
    r"\(\s*NRM\s*,\s*RELC\s*\)\s*:\s*"
    r"\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)\s*\)\s*::\s*mgdyn\b"
)


def default_case_path(tag: str) -> Path:
    """Return the default merged-coil variant case JSON path for ``tag``."""
    boxfamily.rung_half_extent(tag)
    return DEFAULT_OUT_DIR / f"team20-field-3000at-{tag.lower()}-coil.json"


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


def _extract_regions_flexible(regions_or_case: Any) -> list[Any]:
    if isinstance(regions_or_case, Case):
        if regions_or_case.assembly is None:
            raise ValueError(f"{regions_or_case.name}: expected an assembly case")
        return list(regions_or_case.assembly.regions)
    if isinstance(regions_or_case, Mapping):
        if "assembly" in regions_or_case:
            assembly = regions_or_case["assembly"]
            if not isinstance(assembly, Mapping) or "regions" not in assembly:
                raise ValueError("case mapping is missing 'assembly.regions'")
            raw_regions = assembly["regions"]
        elif "regions" in regions_or_case:
            raw_regions = regions_or_case["regions"]
        else:
            raise ValueError("mapping must contain 'regions' or 'assembly.regions'")
        if isinstance(raw_regions, str | bytes) or not isinstance(raw_regions, Iterable):
            raise ValueError("'regions' must be an iterable")
        return list(raw_regions)
    if isinstance(regions_or_case, str | bytes):
        raise ValueError(
            f"expected a Case, mapping, or iterable of regions, got {type(regions_or_case).__name__}"
        )
    if isinstance(regions_or_case, Iterable):
        return list(regions_or_case)
    raise ValueError(
        f"expected a Case, mapping, or iterable of regions, got {type(regions_or_case).__name__}"
    )


def _region_attr(region: Any, name: str) -> Any:
    if isinstance(region, Mapping):
        return region.get(name)
    if isinstance(region, AssemblyRegion) or hasattr(region, name):
        return getattr(region, name)
    return None


def _normalize_element_size(raw_es: Any, label: str) -> tuple[float, float, float]:
    if _is_real_number(raw_es):
        val = float(raw_es)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{label}.element_size must be finite and > 0, got {raw_es!r}")
        return (val, val, val)
    if isinstance(raw_es, str | bytes) or not isinstance(raw_es, Sequence) or len(raw_es) != 3:
        raise ValueError(
            f"{label}.element_size must be a positive scalar or 3-sequence, got {raw_es!r}"
        )
    vals: list[float] = []
    for idx in range(3):
        val = _require_finite_float(raw_es[idx], f"{label}.element_size[{idx}]")
        if val <= 0.0:
            raise ValueError(f"{label}.element_size[{idx}] must be > 0, got {raw_es[idx]!r}")
        vals.append(val)
    return (vals[0], vals[1], vals[2])


def _boxes_close(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    tol: float = _AXIS_TOL,
) -> bool:
    return all(abs(va - vb) <= tol for va, vb in zip(a, b, strict=True))


# ------------------------------------------------ 1. variant case and guards


def coil_merge_info(regions_or_case: Any) -> dict[str, Any]:
    """Inspect the four coil regions and return merged geometry and arm-band metadata."""
    regions = _extract_regions_flexible(regions_or_case)
    coil_regions = [reg for reg in regions if _region_attr(reg, "role") == "coil"]
    if len(coil_regions) != 4:
        raise ValueError(f"expected exactly 4 coil regions, found {len(coil_regions)}")

    source_names: list[str] = []
    boxes: list[tuple[float, float, float, float, float, float]] = []
    element_sizes: list[tuple[float, float, float]] = []
    volumes: dict[str, float] = {}
    current_densities: dict[str, list[float]] = {}

    for idx, reg in enumerate(coil_regions):
        name = _region_attr(reg, "name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"coil region[{idx}] is missing a non-empty string 'name'")
        if name in volumes:
            raise ValueError(f"duplicate coil region name {name!r}")

        raw_boxes = _region_attr(reg, "boxes")
        if (
            isinstance(raw_boxes, str | bytes)
            or not isinstance(raw_boxes, Sequence)
            or len(raw_boxes) != 1
        ):
            raise ValueError(
                f"coil region {name!r} must have exactly 1 box, got "
                f"{len(raw_boxes) if isinstance(raw_boxes, Sequence) and not isinstance(raw_boxes, str | bytes) else raw_boxes!r}"
            )
        box = boxfamily._validate_box(raw_boxes[0], f"coil {name!r}[0]")
        j_vec = round13.validate_moment_vector(
            _region_attr(reg, "current_density"), f"coil {name!r}.current_density"
        )
        es = _normalize_element_size(_region_attr(reg, "element_size"), f"coil {name!r}")

        vol = (box[1] - box[0]) * (box[3] - box[2]) * (box[5] - box[4])
        source_names.append(name)
        boxes.append(box)
        element_sizes.append(es)
        volumes[name] = float(vol)
        current_densities[name] = [float(v) for v in j_vec]

    ref_es = element_sizes[0]
    for name, es in zip(source_names[1:], element_sizes[1:], strict=True):
        if es != ref_es:
            raise ValueError(
                f"coil region {name!r} element_size {es!r} does not match "
                f"{source_names[0]!r} element_size {ref_es!r}"
            )

    full_x_span = max(b[1] for b in boxes) - min(b[0] for b in boxes)
    long_arms = [
        (name, b)
        for name, b in zip(source_names, boxes, strict=True)
        if abs((b[1] - b[0]) - full_x_span) <= _AXIS_TOL
    ]
    short_arms = [
        (name, b)
        for name, b in zip(source_names, boxes, strict=True)
        if (b[1] - b[0]) < full_x_span - _AXIS_TOL
    ]
    if len(long_arms) != 2 or len(short_arms) != 2:
        raise ValueError(
            f"expected 2 long-arm and 2 short-arm coil boxes, found "
            f"{len(long_arms)} long and {len(short_arms)} short"
        )

    long_arms.sort(key=lambda item: 0.5 * (item[1][2] + item[1][3]))
    bottom_box, top_box = long_arms[0][1], long_arms[1][1]
    if abs(0.5 * (top_box[2] + top_box[3]) - 0.5 * (bottom_box[2] + bottom_box[3])) <= _AXIS_TOL:
        raise ValueError("long-arm coil boxes must have distinct y centres")

    short_arms.sort(key=lambda item: 0.5 * (item[1][0] + item[1][1]))
    left_box, right_box = short_arms[0][1], short_arms[1][1]
    if abs(0.5 * (right_box[0] + right_box[1]) - 0.5 * (left_box[0] + left_box[1])) <= _AXIS_TOL:
        raise ValueError("short-arm coil boxes must have distinct x centres")

    total_volume = float(sum(volumes.values()))
    return {
        "source_regions": source_names,
        "boxes": [list(b) for b in boxes],
        "element_size": list(ref_es),
        "volumes": volumes,
        "total_volume_m3": total_volume,
        "top_y_band": [float(top_box[2]), float(top_box[3])],
        "bottom_y_band": [float(bottom_box[2]), float(bottom_box[3])],
        "right_x_band": [float(right_box[0]), float(right_box[1])],
        "left_x_band": [float(left_box[0]), float(left_box[1])],
        "current_densities": current_densities,
    }


def build_variant_case_dict(shipped_dict: Mapping[str, Any], tag: str) -> dict[str, Any]:
    """Return a deep copy of ``shipped_dict`` with merged coil body and ``tag`` outer box."""
    if not isinstance(shipped_dict, Mapping):
        raise ValueError(f"shipped_dict must be a mapping, got {type(shipped_dict).__name__}")
    expected_box = boxfamily.expected_outer_box(tag)
    result = copy.deepcopy(dict(shipped_dict))
    assembly = result.get("assembly")
    if (
        not isinstance(assembly, Mapping)
        or "outer_box" not in assembly
        or "regions" not in assembly
    ):
        raise ValueError("shipped_dict must contain 'assembly.outer_box' and 'assembly.regions'")

    raw_regions = assembly["regions"]
    if isinstance(raw_regions, str | bytes) or not isinstance(raw_regions, Sequence):
        raise ValueError("shipped_dict 'assembly.regions' must be a sequence")

    merge = coil_merge_info(raw_regions)
    rel_vol_err = abs(merge["total_volume_m3"] - SHIPPED_COIL_VOLUME_M3) / SHIPPED_COIL_VOLUME_M3
    if rel_vol_err > _VOL_REL_TOL:
        raise ValueError(
            f"merged coil volume {merge['total_volume_m3']:.12e} m^3 differs from shipped "
            f"{SHIPPED_COIL_VOLUME_M3:.12e} m^3 (rel error {rel_vol_err:.3e} > {_VOL_REL_TOL:.1e})"
        )

    non_coil = [reg for reg in raw_regions if reg.get("role") != "coil"]
    merged_coil: dict[str, Any] = {
        "name": "coil",
        "role": "coil",
        "boxes": [list(box) for box in merge["boxes"]],
        "element_size": list(merge["element_size"]),
        "current_density": [0.0, 0.0, 0.0],
    }
    assembly["regions"] = [*non_coil, merged_coil]
    assembly["outer_box"] = expected_box

    containment = check_containment(expected_box, assembly["regions"])
    if not containment["ok"]:
        raise ValueError(
            f"variant {tag!r} fails strict containment: {'; '.join(containment['violations'])}"
        )
    return result


def validate_variant_case(
    case_path: Path,
    tag: str,
    *,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> dict[str, Any]:
    """Validate a merged-coil variant case JSON and verify mesh identity without Docker."""
    h = boxfamily.rung_half_extent(tag)
    expected_box = boxfamily.expected_outer_box(tag)
    _require_int_ge(max_iterations, 1, "max_iterations")
    if not case_path.exists():
        raise ValueError(f"case file not found: {case_path}")
    if case_path.resolve() == round3.TEAM20_CASE_PATH.resolve():
        raise ValueError(f"refusing to run shipped example case directly: {case_path}")

    shipped_text = round3.TEAM20_CASE_PATH.read_text(encoding="utf-8")
    shipped_dict = json.loads(shipped_text)
    cand_text = case_path.read_text(encoding="utf-8")
    cand_dict = json.loads(cand_text)
    if not isinstance(cand_dict, Mapping):
        raise ValueError(f"{case_path} must contain a JSON object")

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
        raise ValueError(f"{case_path}: missing 'assembly' mapping")
    shipped_asm_keys = set(shipped_asm.keys()) - {"outer_box", "regions"}
    cand_asm_keys = set(cand_asm.keys()) - {"outer_box", "regions"}
    if shipped_asm_keys != cand_asm_keys:
        raise ValueError(
            f"variant assembly keys differ from shipped: "
            f"missing={sorted(shipped_asm_keys - cand_asm_keys)}, "
            f"extra={sorted(cand_asm_keys - shipped_asm_keys)}"
        )
    for key in sorted(shipped_asm_keys):
        if not boxfamily._json_equal(shipped_asm[key], cand_asm[key]):
            raise ValueError(f"variant assembly.{key!r} differs from shipped case")

    if "outer_box" not in cand_asm or "regions" not in cand_asm:
        raise ValueError(f"{case_path}: missing 'assembly.outer_box' or 'assembly.regions'")

    paths = diff_paths(shipped_dict, cand_dict)
    allowed_paths = {("assembly", "regions"), ("assembly", "outer_box")}
    if not set(paths).issubset(allowed_paths) or ("assembly", "regions") not in paths:
        raise ValueError(
            f"variant diff_paths {paths!r} must be a subset of {sorted(allowed_paths)!r} "
            "and contain ('assembly', 'regions')"
        )

    if not boxfamily._outer_boxes_close(cand_asm["outer_box"], expected_box, tol=_AXIS_TOL):
        raise ValueError(
            f"variant {tag!r} outer_box {cand_asm['outer_box']!r} does not match "
            f"expected {expected_box!r}"
        )

    shipped_regions = shipped_asm["regions"]
    cand_regions = cand_asm["regions"]
    if isinstance(cand_regions, str | bytes) or not isinstance(cand_regions, Sequence):
        raise ValueError(f"{case_path}: 'assembly.regions' must be a sequence")

    shipped_non_coil = [reg for reg in shipped_regions if reg.get("role") != "coil"]
    cand_non_coil = [
        reg for reg in cand_regions if isinstance(reg, Mapping) and reg.get("role") != "coil"
    ]
    if len(cand_non_coil) != len(shipped_non_coil):
        raise ValueError(
            f"variant non-coil region count {len(cand_non_coil)} != shipped {len(shipped_non_coil)}"
        )
    for idx, (s_reg, c_reg) in enumerate(zip(shipped_non_coil, cand_non_coil, strict=True)):
        if not boxfamily._json_equal(s_reg, c_reg):
            raise ValueError(f"variant non-coil region[{idx}] differs from shipped case")

    shipped_merge = coil_merge_info(shipped_regions)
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
        hit = next((j for j, s_box in enumerate(unmatched) if _boxes_close(c_box, s_box)), None)
        if hit is None:
            raise ValueError(
                f"variant coil box[{idx}] {c_box!r} does not match any shipped coil box"
            )
        unmatched.pop(hit)

    cand_es = _normalize_element_size(cand_coil.get("element_size"), "variant coil")
    shipped_es = tuple(float(v) for v in shipped_merge["element_size"])
    if any(abs(ca - sa) > _AXIS_TOL for ca, sa in zip(cand_es, shipped_es, strict=True)):
        raise ValueError(
            f"variant coil element_size {cand_es!r} does not match shipped {shipped_es!r}"
        )

    cand_j = round13.validate_moment_vector(
        cand_coil.get("current_density"), "variant coil.current_density"
    )
    if not np.allclose(cand_j, 0.0, atol=0.0, rtol=0.0):
        raise ValueError(
            f"variant coil current_density must be [0.0, 0.0, 0.0], got {cand_j.tolist()!r}"
        )

    cand_vol = sum((b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]) for b in cand_boxes)
    if abs(cand_vol - SHIPPED_COIL_VOLUME_M3) / SHIPPED_COIL_VOLUME_M3 > _VOL_REL_TOL:
        raise ValueError(
            f"variant coil volume {cand_vol:.12e} m^3 does not match shipped "
            f"{SHIPPED_COIL_VOLUME_M3:.12e} m^3"
        )

    containment = check_containment(cand_asm["outer_box"], cand_regions)
    if not containment["ok"]:
        raise ValueError(
            f"variant {tag!r} containment guard failed: {'; '.join(containment['violations'])}"
        )

    cand_case = Case.from_json(cand_text)
    if cand_case.assembly is None or not boxfamily._outer_boxes_close(
        cand_case.assembly.outer_box, expected_box, tol=_AXIS_TOL
    ):
        raise ValueError(
            f"variant {tag!r} parsed outer_box does not match expected {expected_box!r}"
        )

    if tag == BASELINE_RUNG_TAG:
        ref_case = Case.from_json(shipped_text)
    else:
        ref_case = Case.from_json(json.dumps(boxfamily.build_case_dict(shipped_dict, tag)))
    assert ref_case.assembly is not None

    with tempfile.TemporaryDirectory(prefix="magwave-coilcurrent-meshcheck-") as tmp:
        ref_dir = Path(tmp) / "ref_mesh"
        cand_dir = Path(tmp) / "cand_mesh"
        ref_info = write_assembly_mesh(
            ref_dir,
            regions=ref_case.assembly.regions,
            outer_box=ref_case.assembly.outer_box,
            element_size=float(ref_case.assembly.element_size),
        )
        cand_info = write_assembly_mesh(
            cand_dir,
            regions=cand_case.assembly.regions,
            outer_box=cand_case.assembly.outer_box,
            element_size=float(cand_case.assembly.element_size),
        )

    if not boxfamily._axis_lines_equal(
        ref_info["axis_lines"], cand_info["axis_lines"], tol=_AXIS_TOL
    ):
        raise ValueError(f"variant {tag!r} mesh axis_lines differ from reference mesh")
    if int(cand_info["elements"]) != int(ref_info["elements"]):
        raise ValueError(
            f"variant {tag!r} element count {cand_info['elements']} != reference {ref_info['elements']}"
        )
    if int(cand_info["nodes"]) != int(ref_info["nodes"]):
        raise ValueError(
            f"variant {tag!r} node count {cand_info['nodes']} != reference {ref_info['nodes']}"
        )

    coil_cells = int(cand_info["region_elements"]["coil"])
    ref_coil_cells = sum(
        int(ref_info["region_elements"][name]) for name in shipped_merge["source_regions"]
    )
    if coil_cells != ref_coil_cells:
        raise ValueError(
            f"variant {tag!r} coil cell count {coil_cells} != reference {ref_coil_cells}"
        )

    mesh_coil_vol = float(cand_info["region_volumes"]["coil"])
    ref_coil_vol = sum(
        float(ref_info["region_volumes"][name]) for name in shipped_merge["source_regions"]
    )
    if abs(mesh_coil_vol - SHIPPED_COIL_VOLUME_M3) / SHIPPED_COIL_VOLUME_M3 > _VOL_REL_TOL:
        raise ValueError(
            f"variant {tag!r} mesh coil volume {mesh_coil_vol:.12e} m^3 differs from shipped "
            f"{SHIPPED_COIL_VOLUME_M3:.12e} m^3"
        )
    if abs(mesh_coil_vol - ref_coil_vol) / max(ref_coil_vol, 1e-30) > _VOL_REL_TOL:
        raise ValueError(
            f"variant {tag!r} mesh coil volume {mesh_coil_vol:.12e} m^3 differs from reference "
            f"{ref_coil_vol:.12e} m^3"
        )

    mesh_identity = {
        "near_window_identical": True,
        "mesh_unchanged_from_shipped": bool(tag == BASELINE_RUNG_TAG),
        "elements": int(cand_info["elements"]),
        "nodes": int(cand_info["nodes"]),
        "axis_line_counts": {ax: len(cand_info["axis_lines"][ax]) for ax in ("x", "y", "z")},
        "coil_cells": coil_cells,
        "coil_volume_m3": mesh_coil_vol,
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
    )
    return {
        "tag": tag,
        "arm": RUNG_ARMS[tag],
        "scale": float(RUNG_SCALES[tag]),
        "half_extent_m": h,
        "outer_box": expected_box,
        "diff_paths": paths,
        "containment": containment,
        "merge": shipped_merge,
        "mesh_identity": mesh_identity,
        "case": cand_case,
        "engine": engine,
    }


# ------------------------------------------------ 2. deck transform


def coil_current_sif(
    sif_text: str,
    *,
    mechanism: str = DEFAULT_MECHANISM,
    gauge: str = "tree",
) -> str:
    """Transform a shipped assembly SIF string for ``coil`` (CoilSolver) or ``jfix``."""
    if not isinstance(sif_text, str):
        raise ValueError(f"sif_text must be a str, got {type(sif_text).__name__}")
    if mechanism not in COIL_CURRENT_MECHANISMS:
        raise ValueError(f"mechanism must be one of {COIL_CURRENT_MECHANISMS}, got {mechanism!r}")
    if gauge not in _VALID_GAUGES:
        raise ValueError(f"gauge must be one of {_VALID_GAUGES}, got {gauge!r}")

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

    out = sif_text
    if gauge == "lagrange":
        out = out.replace(_TREE_TRUE_MARKER, _TREE_FALSE_MARKER, 1)
        out = out.replace(_LAGRANGE_FALSE_MARKER, _LAGRANGE_TRUE_MARKER, 1)

    fix_count = out.count(_FIX_FALSE_MARKER)
    if fix_count != 1:
        raise ValueError(
            f"expected {_FIX_FALSE_MARKER!r} exactly once in SIF text, found {fix_count}"
        )

    if mechanism == "jfix":
        return out.replace(_FIX_FALSE_MARKER, _FIX_TRUE_MARKER, 1)

    # mechanism == "coil"
    out = out.replace(
        _FIX_FALSE_MARKER,
        f"{_FIX_FALSE_MARKER}\n  Use Elemental CoilCurrent = Logical True",
        1,
    )

    body_matches = [m for m in _BODY_BLOCK_RE.finditer(out) if _COIL_NAME_RE.search(m.group(0))]
    if len(body_matches) != 1:
        raise ValueError(
            f'expected exactly one Body block with Name = "coil", found {len(body_matches)}'
        )
    coil_match = body_matches[0]
    coil_block = coil_match.group(0)
    eq1_matches = list(_EQ1_LINE_RE.finditer(coil_block))
    if len(eq1_matches) != 1:
        raise ValueError(
            f"expected exactly one 'Equation = 1' line in coil Body block, found {len(eq1_matches)}"
        )
    new_coil_block = _EQ1_LINE_RE.sub(r"\g<1>Equation = 2", coil_block, count=1)
    out = out[: coil_match.start()] + new_coil_block + out[coil_match.end() :]

    out, _n_refs = _BODY_FORCE_REF_RE.subn("", out)
    out, n_blocks = _BODY_FORCE_BLOCK_RE.subn("", out)
    if n_blocks < 1:
        raise ValueError("expected at least one 'Body Force' block to remove for mechanism='coil'")
    if "Body Force" in out:
        raise ValueError("unexpected 'Body Force' text remained after transformation")

    eq1_block_count = out.count(_EQ1_BLOCK_MARKER)
    if eq1_block_count != 1:
        raise ValueError(
            f"expected Equation 1 Active Solvers(3) block exactly once, found {eq1_block_count}"
        )
    out = out.replace(_EQ1_BLOCK_MARKER, _EQ2_BLOCK_TEXT, 1)

    if _SOLVER4_RE.search(out) is not None:
        raise ValueError("SIF text already contains a 'Solver 4' block")

    return out.rstrip("\n") + "\n\n" + COIL_SOLVER_BLOCK + "\n"


# ------------------------------------------------ 3. VTU readers & diagnostics


def _parse_vtu_header(path: Path | str) -> tuple[bytes, int, ET.Element, Path]:
    vtu_path = Path(path)
    raw = vtu_path.read_bytes()
    marker = raw.find(b"<AppendedData")
    if marker < 0:
        raise RuntimeError(f"VTU file {vtu_path} does not contain <AppendedData>")

    header_bytes = raw[:marker]
    if b"<!DOCTYPE" in header_bytes or b"<!ENTITY" in header_bytes:
        raise RuntimeError(f"VTU file {vtu_path} contains forbidden XML DTD/entity declarations")

    xml_text = header_bytes.decode("utf-8") + "</VTKFile>"
    # Local Elmer VTU XML header; DTD/entity declarations were rejected above.
    root = ET.fromstring(xml_text)  # noqa: S314

    underscore = raw.find(b"_", marker)
    if underscore < 0:
        raise RuntimeError(f"VTU file {vtu_path} has malformed <AppendedData> without '_' marker")
    app_start = underscore + 1

    piece = root.find(".//Piece")
    if piece is None:
        raise RuntimeError(f"VTU file {vtu_path} is missing <Piece>")
    return raw, app_start, piece, vtu_path


def _read_appended_float64(
    raw: bytes,
    app_start: int,
    offset: int,
    n_tuples: int,
    n_comp: int,
    label: str,
) -> np.ndarray:
    pos = app_start + offset
    if pos < app_start or pos + 4 > len(raw):
        raise RuntimeError(f"VTU array {label!r} offset {offset} is out of bounds")
    nbytes = struct.unpack_from("<I", raw, pos)[0]
    expected_bytes = n_tuples * n_comp * 8
    if nbytes != expected_bytes:
        raise RuntimeError(
            f"VTU array {label!r} byte length {nbytes} does not match expected {expected_bytes}"
        )
    data_start = pos + 4
    data_end = data_start + nbytes
    if data_end > len(raw):
        raise RuntimeError(f"VTU array {label!r} payload extends past end of file")
    arr = np.frombuffer(raw, dtype="<f8", count=n_tuples * n_comp, offset=data_start).astype(
        np.float64, copy=True
    )
    if n_comp > 1:
        return arr.reshape((n_tuples, n_comp))
    return arr


def _read_vtu_array(
    path: Path | str,
    name: str,
    *,
    section: str,
    expected_components: int,
) -> np.ndarray:
    raw, app_start, piece, vtu_path = _parse_vtu_header(path)
    if section == "either":
        sections: tuple[tuple[str, str], ...] = (
            ("PointData", "NumberOfPoints"),
            ("CellData", "NumberOfCells"),
        )
    elif section == "PointData":
        sections = (("PointData", "NumberOfPoints"),)
    elif section == "CellData":
        sections = (("CellData", "NumberOfCells"),)
    else:
        raise ValueError(f"unknown VTU section {section!r}")

    for sec_name, count_attr in sections:
        n_tuples_raw = piece.attrib.get(count_attr)
        if n_tuples_raw is None:
            continue
        n_tuples = int(n_tuples_raw)
        for da in piece.findall(f"./{sec_name}/DataArray"):
            if da.attrib.get("Name", "") != name:
                continue
            fmt = da.attrib.get("format")
            dtype = da.attrib.get("type")
            n_comp = int(da.attrib.get("NumberOfComponents", "1"))
            if fmt != "appended" or dtype != "Float64":
                raise RuntimeError(
                    f"VTU array {name!r} in {vtu_path} uses unsupported "
                    f"format={fmt!r}, type={dtype!r}"
                )
            if n_comp != expected_components:
                raise RuntimeError(
                    f"VTU array {name!r} in {vtu_path} has {n_comp} components, "
                    f"expected {expected_components}"
                )
            return _read_appended_float64(
                raw, app_start, int(da.attrib["offset"]), n_tuples, n_comp, name
            )

    raise RuntimeError(
        f"VTU file {vtu_path} is missing {expected_components}-component Float64 "
        f"array {name!r} in {section}"
    )


def read_vtu_vector_array(path: Path | str, name: str) -> np.ndarray:
    """Read a named Float64 3-component array from PointData (preferred) or CellData."""
    return _read_vtu_array(path, name, section="either", expected_components=3)


def read_vtu_scalar_array(path: Path | str, name: str) -> np.ndarray:
    """Read a named Float64 scalar array from PointData."""
    return _read_vtu_array(path, name, section="PointData", expected_components=1)


def cell_field_from_vtu(
    path: Path | str,
    name: str,
    mesh_info: Mapping[str, Any],
) -> np.ndarray:
    """Read a CellData vector array, slice volume hexes, and reshape to ``(nx, ny, nz, 3)``."""
    gx, gy, gz = round13._parse_axis_lines(mesh_info["axis_lines"])
    nx, ny, nz = gx.size - 1, gy.size - 1, gz.size - 1
    n_elements = _require_int_ge(mesh_info["elements"], 1, "mesh_info['elements']")
    if n_elements != nx * ny * nz:
        raise ValueError(
            f"mesh_info['elements']={n_elements} does not match axis cell count "
            f"{nx}*{ny}*{nz}={nx * ny * nz}"
        )

    raw_arr = _read_vtu_array(path, name, section="CellData", expected_components=3)
    if raw_arr.shape[0] < n_elements:
        raise RuntimeError(
            f"VTU CellData array {name!r} has {raw_arr.shape[0]} tuples, fewer than {n_elements}"
        )
    vol_arr = raw_arr[:n_elements].astype(np.float64, copy=True)
    if not np.all(np.isfinite(vol_arr)):
        raise ValueError(f"VTU CellData array {name!r} contains non-finite values")
    return vol_arr.reshape((nx, ny, nz, 3))


def _validate_j_cell(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    j_cell: Any,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    gx, gy, gz = round13._parse_axis_lines(axis_lines)
    nx, ny, nz = gx.size - 1, gy.size - 1, gz.size - 1
    arr = np.asarray(j_cell, dtype=np.float64)
    if arr.shape != (nx, ny, nz, 3):
        raise ValueError(f"j_cell must have shape ({nx}, {ny}, {nz}, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("j_cell contains non-finite values")
    return (gx, gy, gz), arr


def shipped_coil_j_cell(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    regions_or_case: Any,
) -> np.ndarray:
    """Build cell-centred current density ``(nx, ny, nz, 3)`` from shipped coil regions."""
    gx, gy, gz = round13._parse_axis_lines(axis_lines)
    nx, ny, nz = gx.size - 1, gy.size - 1, gz.size - 1
    cx = 0.5 * (gx[:-1] + gx[1:])
    cy = 0.5 * (gy[:-1] + gy[1:])
    cz = 0.5 * (gz[:-1] + gz[1:])
    j_cell = np.zeros((nx, ny, nz, 3), dtype=np.float64)

    regions = _extract_regions_flexible(regions_or_case)
    for r_idx, reg in enumerate(regions):
        if _region_attr(reg, "role") != "coil":
            continue
        reg_name = _region_attr(reg, "name") or f"region[{r_idx}]"
        j_vec = round13.validate_moment_vector(
            _region_attr(reg, "current_density"), f"coil {reg_name!r}.current_density"
        )
        boxes = _region_attr(reg, "boxes")
        if isinstance(boxes, str | bytes) or not isinstance(boxes, Sequence):
            raise ValueError(f"coil {reg_name!r} boxes must be a sequence")
        for b_idx, raw_box in enumerate(boxes):
            box = boxfamily._validate_box(raw_box, f"coil {reg_name!r}[{b_idx}]")
            round13._assert_box_aligned(box, (gx, gy, gz), f"coil {reg_name!r}[{b_idx}]")
            x0, x1, y0, y1, z0, z1 = box
            mx = (cx >= x0 + _AXIS_TOL) & (cx < x1 - _AXIS_TOL)
            my = (cy >= y0 + _AXIS_TOL) & (cy < y1 - _AXIS_TOL)
            mz = (cz >= z0 + _AXIS_TOL) & (cz < z1 - _AXIS_TOL)
            mask = mx[:, None, None] & my[None, :, None] & mz[None, None, :]
            j_cell[mask] = j_vec

    return j_cell


def cell_face_flux_divergence(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    j_cell: Any,
) -> dict[str, Any]:
    """Compute cell-face-flux divergence and normal-flux jump L1 diagnostics for ``j_cell``."""
    (gx, gy, gz), j_arr = _validate_j_cell(axis_lines, j_cell)
    nx, ny, nz = gx.size - 1, gy.size - 1, gz.size - 1
    dx = np.diff(gx)
    dy = np.diff(gy)
    dz = np.diff(gz)

    ax_area = dy[None, :, None] * dz[None, None, :]
    ay_area = dx[:, None, None] * dz[None, None, :]
    az_area = dx[:, None, None] * dy[None, :, None]

    fx = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    fx[0] = j_arr[0, :, :, 0] * ax_area[0]
    fx[-1] = j_arr[-1, :, :, 0] * ax_area[0]
    if nx > 1:
        fx[1:-1] = 0.5 * (j_arr[:-1, :, :, 0] + j_arr[1:, :, :, 0]) * ax_area

    fy = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    fy[:, 0, :] = j_arr[:, 0, :, 1] * ay_area[:, 0, :]
    fy[:, -1, :] = j_arr[:, -1, :, 1] * ay_area[:, 0, :]
    if ny > 1:
        fy[:, 1:-1, :] = 0.5 * (j_arr[:, :-1, :, 1] + j_arr[:, 1:, :, 1]) * ay_area

    fz = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    fz[:, :, 0] = j_arr[:, :, 0, 2] * az_area[:, :, 0]
    fz[:, :, -1] = j_arr[:, :, -1, 2] * az_area[:, :, 0]
    if nz > 1:
        fz[:, :, 1:-1] = 0.5 * (j_arr[:, :, :-1, 2] + j_arr[:, :, 1:, 2]) * az_area

    cell_flux = (fx[1:] - fx[:-1]) + (fy[:, 1:, :] - fy[:, :-1, :]) + (fz[:, :, 1:] - fz[:, :, :-1])
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    div_cell = cell_flux / vol

    jump_x = float(
        np.sum(np.abs(j_arr[0, :, :, 0]) * ax_area[0])
        + np.sum(np.abs(j_arr[-1, :, :, 0]) * ax_area[0])
    )
    if nx > 1:
        jump_x += float(np.sum(np.abs(j_arr[:-1, :, :, 0] - j_arr[1:, :, :, 0]) * ax_area))

    jump_y = float(
        np.sum(np.abs(j_arr[:, 0, :, 1]) * ay_area[:, 0, :])
        + np.sum(np.abs(j_arr[:, -1, :, 1]) * ay_area[:, 0, :])
    )
    if ny > 1:
        jump_y += float(np.sum(np.abs(j_arr[:, :-1, :, 1] - j_arr[:, 1:, :, 1]) * ay_area))

    jump_z = float(
        np.sum(np.abs(j_arr[:, :, 0, 2]) * az_area[:, :, 0])
        + np.sum(np.abs(j_arr[:, :, -1, 2]) * az_area[:, :, 0])
    )
    if nz > 1:
        jump_z += float(np.sum(np.abs(j_arr[:, :, :-1, 2] - j_arr[:, :, 1:, 2]) * az_area))

    return {
        "max_abs_div_a_per_m3": float(np.max(np.abs(div_cell))),
        "source_l1_a": float(np.sum(np.abs(cell_flux))),
        "net_source_a": float(np.sum(cell_flux)),
        "max_abs_cell_flux_a": float(np.max(np.abs(cell_flux))),
        "face_jump_l1_a": float(jump_x + jump_y + jump_z),
        "div_cell": div_cell,
    }


def _validate_band(raw_band: Any, name: str) -> tuple[float, float]:
    if (
        isinstance(raw_band, str | bytes)
        or not isinstance(raw_band, Sequence)
        or len(raw_band) != 2
    ):
        raise ValueError(f"arm_geometry[{name!r}] must be a (lo, hi) pair, got {raw_band!r}")
    lo = _require_finite_float(raw_band[0], f"arm_geometry[{name!r}][0]")
    hi = _require_finite_float(raw_band[1], f"arm_geometry[{name!r}][1]")
    if hi <= lo:
        raise ValueError(f"arm_geometry[{name!r}] must satisfy lo < hi, got ({lo!r}, {hi!r})")
    return (lo, hi)


def mid_arm_cut_currents(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    j_cell: Any,
    arm_geometry: Mapping[str, Any],
) -> dict[str, Any]:
    """Integrate ``J . n dA`` through interior mid-arm cross-sections near x=0 and y=0."""
    (gx, gy, gz), j_arr = _validate_j_cell(axis_lines, j_cell)
    nx, ny = gx.size - 1, gy.size - 1
    if nx < 2 or ny < 2:
        raise ValueError("mid_arm_cut_currents requires at least 2 cells along both x and y")
    if not isinstance(arm_geometry, Mapping):
        raise ValueError("arm_geometry must be a mapping")

    top_lo, top_hi = _validate_band(arm_geometry.get("top_y_band"), "top_y_band")
    bot_lo, bot_hi = _validate_band(arm_geometry.get("bottom_y_band"), "bottom_y_band")
    right_lo, right_hi = _validate_band(arm_geometry.get("right_x_band"), "right_x_band")
    left_lo, left_hi = _validate_band(arm_geometry.get("left_x_band"), "left_x_band")

    kx = min(range(1, nx), key=lambda k: (round(abs(float(gx[k])), 12), -float(gx[k])))
    ky = min(range(1, ny), key=lambda k: (round(abs(float(gy[k])), 12), -float(gy[k])))

    dx = np.diff(gx)
    dy = np.diff(gy)
    dz = np.diff(gz)
    cx = 0.5 * (gx[:-1] + gx[1:])
    cy = 0.5 * (gy[:-1] + gy[1:])

    fx_face = 0.5 * (j_arr[kx - 1, :, :, 0] + j_arr[kx, :, :, 0]) * (dy[:, None] * dz[None, :])
    fy_face = 0.5 * (j_arr[:, ky - 1, :, 1] + j_arr[:, ky, :, 1]) * (dx[:, None] * dz[None, :])

    top_mask = (cy >= top_lo + _AXIS_TOL) & (cy < top_hi - _AXIS_TOL)
    bot_mask = (cy >= bot_lo + _AXIS_TOL) & (cy < bot_hi - _AXIS_TOL)
    right_mask = (cx >= right_lo + _AXIS_TOL) & (cx < right_hi - _AXIS_TOL)
    left_mask = (cx >= left_lo + _AXIS_TOL) & (cx < left_hi - _AXIS_TOL)

    top_a = float(np.sum(fx_face[top_mask, :]))
    bottom_a = float(np.sum(fx_face[bot_mask, :]))
    right_a = float(np.sum(fy_face[right_mask, :]))
    left_a = float(np.sum(fy_face[left_mask, :]))
    loop_current_a = 0.25 * (abs(top_a) + abs(bottom_a) + abs(right_a) + abs(left_a))

    return {
        "x_plane_m": float(gx[kx]),
        "y_plane_m": float(gy[ky]),
        "top_a": top_a,
        "bottom_a": bottom_a,
        "right_a": right_a,
        "left_a": left_a,
        "loop_current_a": float(loop_current_a),
        "plane_x_net_a": float(np.sum(fx_face)),
        "plane_y_net_a": float(np.sum(fy_face)),
    }


def symmetry_diagnostic(
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: Any,
    *,
    steel_boxes: Sequence[Sequence[float]] = (),
) -> dict[str, Any]:
    """Measure 180-degree rotational symmetry about z on nodal ``Bx`` and mean B in steel."""
    gx, gy, gz = round13._parse_axis_lines(axis_lines)
    if not np.allclose(gx, -gx[::-1], atol=_SYM_AXIS_TOL, rtol=0.0):
        raise ValueError("axis_lines['x'] is not symmetric about x=0 within 1e-9 m")
    if not np.allclose(gy, -gy[::-1], atol=_SYM_AXIS_TOL, rtol=0.0):
        raise ValueError("axis_lines['y'] is not symmetric about y=0 within 1e-9 m")

    nx1, ny1, nz1 = gx.size, gy.size, gz.size
    n_nodes = nx1 * ny1 * nz1
    b_raw = np.asarray(b_nodal, dtype=np.float64)
    if b_raw.shape == (n_nodes, 3):
        b_grid = b_raw.reshape((nx1, ny1, nz1, 3))
    elif b_raw.shape == (nx1, ny1, nz1, 3):
        b_grid = b_raw
    else:
        raise ValueError(
            f"b_nodal must have shape ({n_nodes}, 3) or ({nx1}, {ny1}, {nz1}, 3), got {b_raw.shape}"
        )
    if not np.all(np.isfinite(b_grid)):
        raise ValueError("b_nodal contains non-finite values")

    bx = b_grid[:, :, :, 0]
    residual = np.abs(bx + bx[::-1, ::-1, :])

    x_mask = np.abs(gx) >= 0.005 - _AXIS_TOL
    sub = residual[x_mask, :, :]
    r13_count = int(sub.size)
    r13_mean = float(np.mean(sub)) if r13_count > 0 else 0.0
    r13_max = float(np.max(sub)) if r13_count > 0 else 0.0

    if isinstance(steel_boxes, str | bytes) or not isinstance(steel_boxes, Sequence):
        raise ValueError("steel_boxes must be a sequence of 6-tuples")
    steel_mask = np.zeros((nx1, ny1, nz1), dtype=bool)
    for idx, raw_box in enumerate(steel_boxes):
        x0, x1, y0, y1, z0, z1 = boxfamily._validate_box(raw_box, f"steel_boxes[{idx}]")
        mx = (gx >= x0 - _AXIS_TOL) & (gx <= x1 + _AXIS_TOL)
        my = (gy >= y0 - _AXIS_TOL) & (gy <= y1 + _AXIS_TOL)
        mz = (gz >= z0 - _AXIS_TOL) & (gz <= z1 + _AXIS_TOL)
        steel_mask |= mx[:, None, None] & my[None, :, None] & mz[None, None, :]

    steel_count = int(np.sum(steel_mask))
    if steel_count > 0:
        steel_mean = [float(v) for v in np.mean(b_grid[steel_mask], axis=0)]
    else:
        steel_mean = [0.0, 0.0, 0.0]

    return {
        "paired_nodes": int(residual.size),
        "mean_abs_bx_plus_mirror_t": float(np.mean(residual)),
        "max_abs_bx_plus_mirror_t": float(np.max(residual)),
        "round13_paired_nodes": r13_count,
        "round13_mean_abs_bx_plus_mirror_t": r13_mean,
        "round13_max_abs_bx_plus_mirror_t": r13_max,
        "steel_node_count": steel_count,
        "steel_node_mean_b": steel_mean,
    }


def jfix_reconstructed_field(
    path: Path | str,
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    shipped_regions: Any,
) -> np.ndarray:
    """Reconstruct cell-centred ``J_fixed = J_input - grad(jfix)`` from PointData ``jfix``."""
    gx, gy, gz = round13._parse_axis_lines(axis_lines)
    nx, ny, nz = gx.size - 1, gy.size - 1, gz.size - 1
    phi_flat = read_vtu_scalar_array(path, "jfix")
    expected_nodes = (nx + 1) * (ny + 1) * (nz + 1)
    if phi_flat.shape != (expected_nodes,):
        raise ValueError(f"PointData 'jfix' length {phi_flat.size} != expected {expected_nodes}")
    if not np.all(np.isfinite(phi_flat)):
        raise ValueError("PointData 'jfix' contains non-finite values")
    phi = phi_flat.reshape((nx + 1, ny + 1, nz + 1))

    dx = np.diff(gx)[:, None, None]
    dy = np.diff(gy)[None, :, None]
    dz = np.diff(gz)[None, None, :]

    dphi_dx = (
        (phi[1:, :-1, :-1] - phi[:-1, :-1, :-1])
        + (phi[1:, 1:, :-1] - phi[:-1, 1:, :-1])
        + (phi[1:, :-1, 1:] - phi[:-1, :-1, 1:])
        + (phi[1:, 1:, 1:] - phi[:-1, 1:, 1:])
    ) / (4.0 * dx)
    dphi_dy = (
        (phi[:-1, 1:, :-1] - phi[:-1, :-1, :-1])
        + (phi[1:, 1:, :-1] - phi[1:, :-1, :-1])
        + (phi[:-1, 1:, 1:] - phi[:-1, :-1, 1:])
        + (phi[1:, 1:, 1:] - phi[1:, :-1, 1:])
    ) / (4.0 * dy)
    dphi_dz = (
        (phi[:-1, :-1, 1:] - phi[:-1, :-1, :-1])
        + (phi[1:, :-1, 1:] - phi[1:, :-1, :-1])
        + (phi[:-1, 1:, 1:] - phi[:-1, 1:, :-1])
        + (phi[1:, 1:, 1:] - phi[1:, 1:, :-1])
    ) / (4.0 * dz)

    grad_phi = np.stack((dphi_dx, dphi_dy, dphi_dz), axis=-1)
    j_input = shipped_coil_j_cell(axis_lines, shipped_regions)
    return j_input - grad_phi


# ------------------------------------------------ 4. solve runner & formatting


def _parse_relc_history(log_text: str) -> list[float]:
    return [
        float(m.group(3).replace("D", "E").replace("d", "E"))
        for m in _NONLIN_ITER_MGDYN_RE.finditer(log_text)
    ]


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


def _base_record(
    *,
    validated: Mapping[str, Any],
    mechanism: str,
    gauge: str,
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
    mi = validated["mesh_identity"]
    current_model = COIL_CURRENT_MODEL_DESC if mechanism == "coil" else JFIX_CURRENT_MODEL_DESC
    cell_j_source = "coilcurrent e" if mechanism == "coil" else "jfix"
    final_res_val = float(nl_final_res) if math.isfinite(float(nl_final_res)) else None
    return {
        "study": STUDY,
        "kind": "team20",
        "tag": validated["tag"],
        "arm": validated["arm"],
        "scale": validated["scale"],
        "half_extent_m": validated["half_extent_m"],
        "outer_box": validated["outer_box"],
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "gauge": gauge,
        "boundary_form": "dirichlet",
        "mechanism": mechanism,
        "current_model": current_model,
        "coil_body_merged": bool(mechanism == "coil"),
        "cell_j_source": cell_j_source,
        "iterations": int(nl_iters),
        "max_iterations": int(max_iterations),
        "final_relative_residual": final_res_val,
        "relc_history": relc_history,
        "converged": bool(nl_converged),
        "wall_time_s": float(wall_time_s),
        "returncode": int(returncode),
        "geometry": GEOMETRY_DESC,
        "clearance_policy": CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
        "device_diff_paths": [list(p) for p in validated["diff_paths"]],
        "containment_ok": bool(validated["containment"]["ok"]),
        "near_window_identical": bool(mi["near_window_identical"]),
        "mesh_unchanged_from_shipped": bool(mi["mesh_unchanged_from_shipped"]),
        "axis_line_counts": dict(mi["axis_line_counts"]),
        "elements": int(mi["elements"]),
        "nodes": int(mi["nodes"]),
        "coil_cells": int(mi["coil_cells"]),
        "coil_volume_m3": float(mi["coil_volume_m3"]),
        "image_digest": str(digest),
        "solver_version": str(solver_version),
    }


def run_solve(
    *,
    tag: str,
    case_path: Path,
    out_path: Path,
    gauge: str = "tree",
    mechanism: str = DEFAULT_MECHANISM,
    max_iterations: int = 40,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Validate and run one TEAM 20 round-14 divergence-free coil-current solve."""
    try:
        if tag not in RUNG_TAGS:
            raise ValueError(f"unknown rung tag {tag!r}; expected one of {RUNG_TAGS}")
        if gauge not in _VALID_GAUGES:
            raise ValueError(f"gauge must be one of {_VALID_GAUGES}, got {gauge!r}")
        if mechanism not in COIL_CURRENT_MECHANISMS:
            raise ValueError(
                f"mechanism must be one of {COIL_CURRENT_MECHANISMS}, got {mechanism!r}"
            )
        _require_int_ge(max_iterations, 1, "max_iterations")
        validated = validate_variant_case(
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
        print("SKIP: solve is env-gated; set MAGWAVE_TEAM20_SOLVE=1 to run the coil-current solve")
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
        with tempfile.TemporaryDirectory(prefix="magwave-elmer-coilcurrent-") as tmp:
            workdir = Path(tmp)
            os.chmod(workdir, 0o777)  # noqa: S103
            mesh_dir = workdir / "mesh"
            mesh_dir.mkdir()
            os.chmod(mesh_dir, 0o777)  # noqa: S103

            mesh_info, sif_text, _kind = engine._prepare_assembly(variant_case, mesh_dir)
            decorated = decorate_study_sif(sif_text)
            study_sif = coil_current_sif(decorated, mechanism=mechanism, gauge=gauge)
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
                    _docker_run_cmd(workdir, image, script),
                    capture_output=True,
                    text=True,
                    timeout=7200,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"ElmerSolver timed out after 7200 s "
                    f"(tag={tag}, mechanism={mechanism}, gauge={gauge}, "
                    f"hexes={guard_hexes}, nodes={guard_nodes})"
                ) from exc
            wall_time_s = time.perf_counter() - t0

            solve_log_path = workdir / "solve.log"
            if proc.returncode != 0 and not solve_log_path.exists():
                detail = _one_line(proc.stderr or proc.stdout)
                raise RuntimeError(
                    f"docker container failed with no solve.log (exit code {proc.returncode}, "
                    f"hexes={guard_hexes}, nodes={guard_nodes}): {detail}"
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
            relc_history = _parse_relc_history(log_text)

            vtu_path = workdir / "result.vtu"
            is_nl_abort = proc.returncode != 0 and (
                "nonlinear iteration did not converge" in log_text.lower()
            )
            if proc.returncode != 0 and not is_nl_abort:
                tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
                raise RuntimeError(
                    f"ElmerSolver failed with exit code {proc.returncode} "
                    f"(tag={tag}, mechanism={mechanism}, gauge={gauge}, "
                    f"hexes={guard_hexes}, nodes={guard_nodes}): {_one_line(tail)}"
                )

            if is_nl_abort and not vtu_path.exists():
                mesh_stats = round3.measure_mesh_stats(mesh_info)
                ceiling_rec = _base_record(
                    validated=validated,
                    mechanism=mechanism,
                    gauge=gauge,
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
                ceiling_rec.update(
                    {
                        "cell_size_min": mesh_stats["cell_size_min"],
                        "cell_size_max": mesh_stats["cell_size_max"],
                        "pole_axial_cells": mesh_stats["pole_axial_cells"],
                        "pole_axial_mean_m": mesh_stats["pole_axial_mean_m"],
                        "pole_exact_bz": None,
                        "pole_mean_bz": None,
                        "pole_mean_bz_refined": None,
                        "yoke_mean_bz": None,
                        "maxwell_force_z": None,
                        "maxwell_force_refined_z": None,
                        "maxwell_quadrature_rel_delta": None,
                        "maxwell_force_faces": None,
                        "elmer_nodal_force_z": None,
                        "electric_field_energy_j": None,
                        "magnetic_field_energy_j": None,
                        "magnetic_coenergy_j": None,
                        "m": None,
                        "m_computed": None,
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
                        "j_nonzero_cells": None,
                        "j_min_abs_a_per_m2": None,
                        "j_median_abs_a_per_m2": None,
                        "j_max_abs_a_per_m2": None,
                    }
                )
                round3._append_record(out_path, ceiling_rec)
                print(format_record_block(ceiling_rec))
                return 0

            if not vtu_path.exists():
                tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
                raise RuntimeError(
                    f"ElmerSolver produced no result.vtu "
                    f"(exit code {proc.returncode}, hexes={guard_hexes}, nodes={guard_nodes}): "
                    f"{_one_line(tail)}"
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

            # Use the shipped case (with non-zero coil current_density) for coil moment,
            # arm geometry, and jfix J_fixed reconstruction.
            shipped_case = Case.from_json(round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))
            arm_geometry = coil_merge_info(shipped_case)
            if mechanism == "coil":
                j_cell = cell_field_from_vtu(vtu_path, "coilcurrent e", mesh_info)
            else:
                j_cell = jfix_reconstructed_field(vtu_path, axis_lines, shipped_case)

            elmer_nodal_force = round4.parse_reduced_force(log_text, component_name="pole")
            electric_energy_j, magnetic_energy_j, magnetic_coenergy_j = round5.parse_energy_values(
                log_text
            )

            moment_info = round13.dipole_moment(shipped_case, axis_lines, b_nodal, h_nodal)
            pole_metrics = compute_pole_field_metrics(variant_case, axis_lines, b_nodal)
            yoke_bz, yoke_bz_refined, yoke_bz_rel_delta = compute_yoke_mean_bz_metrics(
                variant_case, axis_lines, b_nodal
            )

            regions_by_name = {reg.name: reg for reg in variant_case.assembly.regions}
            px0, px1, py0, py1, pz0, pz1 = regions_by_name["pole"].boxes[0]
            pole_box: BoxBounds = ((px0, px1), (py0, py1), (pz0, pz1))
            vtu_nodal_sum = round4.sum_nodal_force_over_box(points, nodal_force, pole_box)
            mesh_stats = round3.measure_mesh_stats(mesh_info)

            mw_box = pole_force_box(variant_case.assembly)
            mu_at = steel_mu_lookup(variant_case.assembly)
            mw_rep = box_force(
                axis_lines, b_nodal, mw_box, samples=(9, 5), mu_at=mu_at, refine=True
            )
            maxwell_force_faces = {face.name: float(face.force_n[2]) for face in mw_rep.faces}
            maxwell_force_face_in_steel = {face.name: bool(face.in_steel) for face in mw_rep.faces}

            steel_boxes = [
                box
                for reg in variant_case.assembly.regions
                if reg.role == "steel"
                for box in reg.boxes
            ]
            sym = symmetry_diagnostic(axis_lines, b_nodal, steel_boxes=steel_boxes)
            div = cell_face_flux_divergence(axis_lines, j_cell)
            cuts = mid_arm_cut_currents(axis_lines, j_cell, arm_geometry)

            j_mag = np.linalg.norm(j_cell, axis=-1)
            nz_mask = j_mag > 0.0
            j_nz = j_mag[nz_mask]
            j_nonzero_cells = int(j_nz.size)
            if j_nonzero_cells > 0:
                j_min_abs: float | None = float(np.min(j_nz))
                j_median_abs: float | None = float(np.median(j_nz))
                j_max_abs: float | None = float(np.max(j_nz))
            else:
                j_min_abs = j_median_abs = j_max_abs = None

            record = _base_record(
                validated=validated,
                mechanism=mechanism,
                gauge=gauge,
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
                    "cell_size_min": mesh_stats["cell_size_min"],
                    "cell_size_max": mesh_stats["cell_size_max"],
                    "pole_axial_cells": mesh_stats["pole_axial_cells"],
                    "pole_axial_mean_m": mesh_stats["pole_axial_mean_m"],
                    "m": list(moment_info["m"]),
                    "m_computed": list(moment_info["m"]),
                    "m_coil": list(moment_info["m_coil"]),
                    "m_steel": list(moment_info["m_steel"]),
                    "m_steel_refined": moment_info["m_steel_refined"],
                    "m_steel_quadrature_rel_delta": moment_info["m_steel_quadrature_rel_delta"],
                    "coil_moment_cross_check_rel_delta": moment_info[
                        "coil_moment_cross_check_rel_delta"
                    ],
                    "steel_volume_m3": moment_info["steel_volume_m3"],
                    "steel_cells": moment_info["steel_cells"],
                    "moment_method": moment_info["method"],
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
                    "j_nonzero_cells": j_nonzero_cells,
                    "j_min_abs_a_per_m2": j_min_abs,
                    "j_median_abs_a_per_m2": j_median_abs,
                    "j_max_abs_a_per_m2": j_max_abs,
                    **pole_metrics,
                }
            )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    round3._append_record(out_path, record)
    print(format_record_block(record))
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
    """Format a human-readable summary block for a round-14 coil-current record."""
    study = str(record.get("study", "unknown"))
    tag = str(record.get("tag", "n/a"))
    mechanism = str(record.get("mechanism", "n/a"))
    gauge = str(record.get("gauge", "n/a"))
    m_comp = record.get("m_computed") if record.get("m_computed") is not None else record.get("m")
    wall_num = _finite_number(record.get("wall_time_s"))
    wall_str = f"{wall_num:.2f} s" if wall_num is not None else "n/a"

    relc_raw = record.get("relc_history")
    if isinstance(relc_raw, Sequence) and not isinstance(relc_raw, str | bytes) and relc_raw:
        tail = relc_raw[-6:]
        relc_str = ", ".join(_fmt_opt_float(v, ".3e") for v in tail)
        if len(relc_raw) > len(tail):
            relc_str = f"... ({len(relc_raw)} pts) {relc_str}"
    else:
        relc_str = "n/a"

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

    cuts = record.get("mid_arm_cut_currents")
    if isinstance(cuts, Mapping):
        cuts_str = (
            f"x_plane={_fmt_opt_float(cuts.get('x_plane_m'), '.6f')} m, "
            f"y_plane={_fmt_opt_float(cuts.get('y_plane_m'), '.6f')} m, "
            f"top={_fmt_opt_float(cuts.get('top_a'), '+.3f')} A, "
            f"bottom={_fmt_opt_float(cuts.get('bottom_a'), '+.3f')} A, "
            f"right={_fmt_opt_float(cuts.get('right_a'), '+.3f')} A, "
            f"left={_fmt_opt_float(cuts.get('left_a'), '+.3f')} A"
        )
    else:
        cuts_str = "n/a"

    lines = [
        f"=== TEAM 20 Round-14 Coil-Current Study [{study}]: {tag} {mechanism} {gauge} ===",
        f"  tag                             : {tag}",
        f"  mechanism                       : {mechanism}",
        f"  gauge                           : {gauge}",
        f"  current_model                   : {record.get('current_model', 'n/a')}",
        f"  coil_body_merged                : {record.get('coil_body_merged', 'n/a')}",
        f"  cell_j_source                   : {record.get('cell_j_source', 'n/a')}",
        (
            f"  convergence                     : converged={record.get('converged', 'n/a')} "
            f"iterations={_fmt_opt_int(record.get('iterations'))} "
            f"max_iterations={_fmt_opt_int(record.get('max_iterations'))} "
            f"final_relative_residual={_fmt_opt_float(record.get('final_relative_residual'), '.3e')}"
        ),
        f"  relc_history                    : {relc_str}",
        f"  wall_time_s                     : {wall_str}",
        (
            f"  mesh                            : {_fmt_opt_int(record.get('elements'))} hexes, "
            f"{_fmt_opt_int(record.get('nodes'))} nodes "
            f"(pole_axial_cells={_fmt_opt_int(record.get('pole_axial_cells'))})"
        ),
        (
            f"  guards                          : "
            f"device_diff_paths={record.get('device_diff_paths', 'n/a')}, "
            f"containment_ok={record.get('containment_ok', 'n/a')}, "
            f"near_window_identical={record.get('near_window_identical', 'n/a')}, "
            f"mesh_unchanged_from_shipped={record.get('mesh_unchanged_from_shipped', 'n/a')}"
        ),
        (
            f"  coil_merge                      : "
            f"coil_cells={_fmt_opt_int(record.get('coil_cells'))}, "
            f"coil_volume_m3={_fmt_opt_float(record.get('coil_volume_m3'), '.6e')}"
        ),
        f"  pole_exact_bz                   : {_fmt_opt_float(record.get('pole_exact_bz'), '+.6f')} T",
        (
            f"  pole_mean_Bz                    : "
            f"declared_9x5={_fmt_opt_float(record.get('pole_mean_bz'), '+.6f')} T, "
            f"refined_17x9={_fmt_opt_float(record.get('pole_mean_bz_refined'), '+.6f')} T"
        ),
        f"  yoke_mean_Bz                    : {_fmt_opt_float(record.get('yoke_mean_bz'), '+.6f')} T",
        (
            "  elmer_nodal_force               : "
            f"{_fmt_force_line(record.get('elmer_nodal_force_z'), record.get('elmer_nodal_force_n'))}"
        ),
        (
            f"  maxwell_force                   : "
            f"z={_fmt_opt_float(record.get('maxwell_force_z'), '+.6f')} N, "
            f"refined_z={_fmt_opt_float(record.get('maxwell_force_refined_z'), '+.6f')} N, "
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
        f"  m                               : {_fmt_vec(m_comp, 'A m^2')}",
        f"  m_coil                          : {_fmt_vec(record.get('m_coil'), 'A m^2')}",
        f"  m_steel                         : {_fmt_vec(record.get('m_steel'), 'A m^2')}",
        (
            f"  symmetry (all nodes)            : "
            f"mean={_fmt_opt_float(record.get('symmetry_mean_abs_bx_plus_mirror_t'), '.6e')} T, "
            f"max={_fmt_opt_float(record.get('symmetry_max_abs_bx_plus_mirror_t'), '.6e')} T, "
            f"paired={_fmt_opt_int(record.get('symmetry_paired_nodes'))}"
        ),
        (
            f"  symmetry (round13 |x|>=5mm)     : "
            f"mean={_fmt_opt_float(record.get('symmetry_round13_mean_abs_bx_plus_mirror_t'), '.6e')} T, "
            f"max={_fmt_opt_float(record.get('symmetry_round13_max_abs_bx_plus_mirror_t'), '.6e')} T, "
            f"paired={_fmt_opt_int(record.get('symmetry_round13_paired_nodes'))}"
        ),
        (
            f"  steel_node_mean_b               : "
            f"{_fmt_vec(record.get('steel_node_mean_b'), 'T')} "
            f"(count={_fmt_opt_int(record.get('steel_node_count'))})"
        ),
        (
            f"  divergence                      : "
            f"max|div|={_fmt_opt_float(record.get('div_max_abs_a_per_m3'), '.6e')} A/m^3, "
            f"L1={_fmt_opt_float(record.get('div_source_l1_a'), '.3f')} A, "
            f"net={_fmt_opt_float(record.get('div_net_source_a'), '.3e')} A, "
            f"max|div*V|={_fmt_opt_float(record.get('div_max_abs_cell_flux_a'), '.3f')} A, "
            f"face_jump_L1={_fmt_opt_float(record.get('div_face_jump_l1_a'), '.3f')} A"
        ),
        f"  mid_arm_cut_currents            : {cuts_str}",
        f"  loop_current_a                  : {_fmt_opt_float(record.get('loop_current_a'), '.3f')} A",
        f"  image_digest                    : {record.get('image_digest', 'n/a')}",
        f"  solver_version                  : {record.get('solver_version', 'n/a')}",
    ]
    return "\n".join(lines)


# ------------------------------------------------ 5. offline analysis


def _extract_mx(record: Mapping[str, Any], label: str) -> float:
    m_raw = record.get("m")
    if m_raw is None:
        m_raw = record.get("m_computed")
    if isinstance(m_raw, str | bytes) or not isinstance(m_raw, Sequence) or len(m_raw) != 3:
        raise ValueError(f"{label} is missing 3-vector 'm' / 'm_computed'")
    return _require_finite_float(m_raw[0], f"{label}.m[0]")


def decision_rule(record: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate the pre-declared round-14 decision rule on one B0 tree record."""
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    sym_mean = _require_non_negative_finite(
        record.get("symmetry_mean_abs_bx_plus_mirror_t"),
        "record.symmetry_mean_abs_bx_plus_mirror_t",
    )
    sym_mx = _extract_mx(record, "record")
    fz = _require_finite_float(record.get("maxwell_force_z"), "record.maxwell_force_z")
    pole = _require_finite_float(record.get("pole_exact_bz"), "record.pole_exact_bz")

    symmetry_restored = (sym_mean <= COMMON_MODE_SYM_MEAN_MAX) and (
        abs(sym_mx) <= COMMON_MODE_MX_MAX
    )
    asymmetry_survives = sym_mean >= SYM_ASYM_SURVIVES_T
    abs_fz = abs(fz)
    fz_in_band = FORCE_BAND_N[0] <= abs_fz <= FORCE_BAND_N[1]
    pole_in_band = FIELD_BAND_T[0] <= pole <= FIELD_BAND_T[1]
    force_move_toward_54p4_n = abs(abs(BASELINE_TREE_FZ) - MEASURED_FZ_MAG) - abs(
        abs_fz - MEASURED_FZ_MAG
    )
    moved_toward_ge_5pct = force_move_toward_54p4_n >= FORCE_MOVE_MIN_N
    abs_fz_change_n = abs_fz - abs(BASELINE_TREE_FZ)

    if symmetry_restored and fz_in_band and pole_in_band:
        rule, text = "common_mode", VERDICT_COMMON_MODE
    elif (symmetry_restored and (not fz_in_band or not pole_in_band)) or moved_toward_ge_5pct:
        rule, text = "live_contributor", VERDICT_LIVE_CONTRIBUTOR
    elif asymmetry_survives or (not moved_toward_ge_5pct):
        rule, text = "not_the_cause", VERDICT_NOT_CAUSE
    else:
        rule, text = "no_rule", VERDICT_NO_RULE

    return {
        "rule": rule,
        "text": text,
        "sym_mean": sym_mean,
        "sym_mx": sym_mx,
        "abs_fz": abs_fz,
        "pole_exact_bz": pole,
        "symmetry_restored": bool(symmetry_restored),
        "asymmetry_survives": bool(asymmetry_survives),
        "fz_in_band": bool(fz_in_band),
        "pole_in_band": bool(pole_in_band),
        "force_move_toward_54p4_n": float(force_move_toward_54p4_n),
        "moved_toward_ge_5pct": bool(moved_toward_ge_5pct),
        "abs_fz_change_n": float(abs_fz_change_n),
    }


def gauge_sensitivity(
    record_tree: Mapping[str, Any],
    record_lagrange: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare tree-gauge and Lagrange-gauge records at the same tag and mechanism."""
    if not isinstance(record_tree, Mapping) or not isinstance(record_lagrange, Mapping):
        raise ValueError("gauge_sensitivity expects two record mappings")
    tag_t = record_tree.get("tag")
    tag_l = record_lagrange.get("tag")
    if not isinstance(tag_t, str) or not tag_t or tag_t != tag_l:
        raise ValueError(f"gauge_sensitivity tag mismatch: {tag_t!r} vs {tag_l!r}")
    mech_t = record_tree.get("mechanism")
    mech_l = record_lagrange.get("mechanism")
    if not isinstance(mech_t, str) or not mech_t or mech_t != mech_l:
        raise ValueError(f"gauge_sensitivity mechanism mismatch: {mech_t!r} vs {mech_l!r}")

    fz_t = _require_finite_float(record_tree.get("maxwell_force_z"), "record_tree.maxwell_force_z")
    fz_l = _require_finite_float(
        record_lagrange.get("maxwell_force_z"), "record_lagrange.maxwell_force_z"
    )
    pole_t = _require_finite_float(record_tree.get("pole_exact_bz"), "record_tree.pole_exact_bz")
    pole_l = _require_finite_float(
        record_lagrange.get("pole_exact_bz"), "record_lagrange.pole_exact_bz"
    )
    if abs(fz_t) == 0.0:
        raise ValueError("record_tree.maxwell_force_z must be non-zero")
    if abs(pole_t) == 0.0:
        raise ValueError("record_tree.pole_exact_bz must be non-zero")

    force_rel = abs(abs(fz_t) - abs(fz_l)) / abs(fz_t)
    field_rel = abs(pole_t - pole_l) / abs(pole_t)
    force_within = force_rel <= GAUGE_FORCE_TOL
    field_within = field_rel <= GAUGE_FIELD_TOL
    verdict = GAUGE_VERDICT_GONE if (force_within and field_within) else GAUGE_VERDICT_SURVIVES

    return {
        "force_rel": float(force_rel),
        "field_rel": float(field_rel),
        "force_within": bool(force_within),
        "field_within": bool(field_within),
        "verdict": verdict,
    }


def box_spread_arithmetic(
    record_b0: Mapping[str, Any],
    record_b2: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute B0-vs-B2 force and pole-field spreads normalised by ``|B0|``."""
    if not isinstance(record_b0, Mapping) or not isinstance(record_b2, Mapping):
        raise ValueError("box_spread_arithmetic expects two record mappings")
    fz_b0 = _require_finite_float(record_b0.get("maxwell_force_z"), "record_b0.maxwell_force_z")
    fz_b2 = _require_finite_float(record_b2.get("maxwell_force_z"), "record_b2.maxwell_force_z")
    bz_b0 = _require_finite_float(record_b0.get("pole_exact_bz"), "record_b0.pole_exact_bz")
    bz_b2 = _require_finite_float(record_b2.get("pole_exact_bz"), "record_b2.pole_exact_bz")

    force_denom = abs(fz_b0)
    field_denom = abs(bz_b0)
    if force_denom == 0.0:
        raise ValueError("B0 maxwell_force_z denominator must be non-zero")
    if field_denom == 0.0:
        raise ValueError("B0 pole_exact_bz denominator must be non-zero")

    f_max, f_min = max(fz_b0, fz_b2), min(fz_b0, fz_b2)
    f_spread = f_max - f_min
    b_max, b_min = max(bz_b0, bz_b2), min(bz_b0, bz_b2)
    b_spread = b_max - b_min

    return {
        "force": {
            "values": {"B0": fz_b0, "B2": fz_b2},
            "max": f_max,
            "min": f_min,
            "spread_n": f_spread,
            "spread_frac": f_spread / force_denom,
            "denom_n": force_denom,
        },
        "field": {
            "values": {"B0": bz_b0, "B2": bz_b2},
            "max": b_max,
            "min": b_min,
            "spread_t": b_spread,
            "spread_frac": b_spread / field_denom,
            "denom_t": field_denom,
        },
    }


def analyse(records: Sequence[Mapping[str, Any]]) -> str:
    """Analyse saved round-14 coil-current records offline without Docker."""
    if isinstance(records, str | bytes) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping")

    study_recs = [rec for rec in records if rec.get("study") == STUDY]
    lines: list[str] = ["## TEAM 20 round-14 divergence-free coil current", "", "### Records"]

    if not study_recs:
        lines.append("records: none")
    else:
        lines.extend(
            [
                (
                    "| tag | mechanism | gauge | converged | iterations | residual | wall (s) | "
                    "Fz 9x5 (N) | Fz 17x9 (N) | pole_exact_bz (T) | pole 9x5 (T) | pole 17x9 (T) | "
                    "yoke_mean_Bz (T) | nodal Fz (N) | U (J) | W' (J) | symmetry mean (T) | "
                    "symmetry max (T) | paired nodes | steel Bx | steel Bz | m_x | m_y | m_z (A m^2) | "
                    "loop current (A) | div max |div| | div L1 (A) |"
                ),
                "| --- " * 27 + "|",
            ]
        )
        for rec in study_recs:
            steel_b = rec.get("steel_node_mean_b")
            if (
                isinstance(steel_b, Sequence)
                and not isinstance(steel_b, str | bytes)
                and len(steel_b) == 3
            ):
                sbx = _fmt_opt_float(steel_b[0], "+.3e")
                sbz = _fmt_opt_float(steel_b[2], "+.6f")
            else:
                sbx = sbz = "n/a"

            m_raw = rec.get("m") if rec.get("m") is not None else rec.get("m_computed")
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

            lines.append(
                f"| {rec.get('tag', 'n/a')} | {rec.get('mechanism', 'n/a')} | "
                f"{rec.get('gauge', 'n/a')} | {rec.get('converged', 'n/a')} | "
                f"{_fmt_opt_int(rec.get('iterations'))} | "
                f"{_fmt_opt_float(rec.get('final_relative_residual'), '.3e')} | "
                f"{_fmt_opt_float(rec.get('wall_time_s'), '.2f')} | "
                f"{_fmt_opt_float(rec.get('maxwell_force_z'), '+.6f')} | "
                f"{_fmt_opt_float(rec.get('maxwell_force_refined_z'), '+.6f')} | "
                f"{_fmt_opt_float(rec.get('pole_exact_bz'), '+.6f')} | "
                f"{_fmt_opt_float(rec.get('pole_mean_bz'), '+.6f')} | "
                f"{_fmt_opt_float(rec.get('pole_mean_bz_refined'), '+.6f')} | "
                f"{_fmt_opt_float(rec.get('yoke_mean_bz'), '+.6f')} | "
                f"{_fmt_opt_float(rec.get('elmer_nodal_force_z'), '+.6f')} | "
                f"{_fmt_opt_float(rec.get('magnetic_field_energy_j'), '.6f')} | "
                f"{_fmt_opt_float(rec.get('magnetic_coenergy_j'), '.6f')} | "
                f"{_fmt_opt_float(rec.get('symmetry_mean_abs_bx_plus_mirror_t'), '.6e')} | "
                f"{_fmt_opt_float(rec.get('symmetry_max_abs_bx_plus_mirror_t'), '.6e')} | "
                f"{_fmt_opt_int(rec.get('symmetry_paired_nodes'))} | "
                f"{sbx} | {sbz} | {mx_s} | {my_s} | {mz_s} | "
                f"{_fmt_opt_float(rec.get('loop_current_a'), '.2f')} | "
                f"{_fmt_opt_float(rec.get('div_max_abs_a_per_m3'), '.3e')} | "
                f"{_fmt_opt_float(rec.get('div_source_l1_a'), '.3f')} |"
            )

    latest: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for rec in study_recs:
        key = (
            str(rec.get("tag", "")),
            str(rec.get("mechanism", "")),
            str(rec.get("gauge", "")),
        )
        latest[key] = rec

    lines.extend(["", "### Maxwell pole_force_box per-face contributions"])
    if not latest:
        lines.append("per-face contributions: not run")
    else:
        col_keys = list(latest.keys())
        col_labels = [f"{t}/{m}/{g}" for t, m, g in col_keys]
        lines.append("| face | " + " | ".join(col_labels) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in col_labels) + " |")
        for face_name in _FACE_ORDER:
            cells: list[str] = []
            for key in col_keys:
                faces_raw = latest[key].get("maxwell_force_faces")
                val = faces_raw.get(face_name) if isinstance(faces_raw, Mapping) else None
                cells.append(_fmt_opt_float(val, "+.6f"))
            lines.append(f"| {face_name} | " + " | ".join(cells) + " |")
        totals: list[str] = []
        for key in col_keys:
            faces_raw = latest[key].get("maxwell_force_faces")
            if not isinstance(faces_raw, Mapping):
                totals.append("n/a")
                continue
            vals = [_finite_number(faces_raw.get(name)) for name in _FACE_ORDER]
            if all(v is not None for v in vals):
                totals.append(f"{sum(float(v) for v in vals if v is not None):+.6f}")
            else:
                totals.append("n/a")
        lines.append("| total | " + " | ".join(totals) + " |")

    lines.extend(["", "### Box spread arithmetic (B0 vs B2)"])
    mech_gauge_pairs = sorted({(m, g) for _t, m, g in latest})
    spread_printed = False
    for mech, gauge in mech_gauge_pairs:
        rec_b0 = latest.get((BASELINE_RUNG_TAG, mech, gauge))
        rec_b2 = latest.get((SECOND_RUNG_TAG, mech, gauge))
        if rec_b0 is None or rec_b2 is None:
            continue
        try:
            sp = box_spread_arithmetic(rec_b0, rec_b2)
        except ValueError:
            continue
        spread_printed = True
        fa, ba = sp["force"], sp["field"]
        lines.append(
            f"- {mech}/{gauge} force: B0={fa['values']['B0']:+.6f} N, "
            f"B2={fa['values']['B2']:+.6f} N, spread={fa['spread_n']:.6f} N, "
            f"denom={fa['denom_n']:.6f} N, spread={fa['spread_frac'] * 100.0:.4f}%"
        )
        lines.append(
            f"- {mech}/{gauge} field: B0={ba['values']['B0']:+.6f} T, "
            f"B2={ba['values']['B2']:+.6f} T, spread={ba['spread_t']:.6f} T, "
            f"denom={ba['denom_t']:.6f} T, spread={ba['spread_frac'] * 100.0:.4f}%"
        )
    if not spread_printed:
        lines.append("box spread: not run")
    lines.append(
        "Round-12 tree-gauge Dirichlet reference spreads: "
        f"force={ROUND12_DIRICHLET_FORCE_SPREAD_FRAC * 100.0:.4f}% "
        f"({ROUND12_DIRICHLET_FORCE_SPREAD_FRAC:.6f}), "
        f"field={ROUND12_DIRICHLET_FIELD_SPREAD_FRAC * 100.0:.4f}% "
        f"({ROUND12_DIRICHLET_FIELD_SPREAD_FRAC:.6f})"
    )

    lines.extend(
        [
            "",
            "### Pre-declared decision rule",
            (
                "Common-mode cause: symmetry mean <= 1e-3 T AND |m_x| <= 1 A m^2 AND "
                "|Fz| in [51.68, 57.12] N AND pole_exact_bz in [-1.82875, -1.67125] T. "
                "Live contributor: symmetry restored with |Fz| or pole_exact_bz outside band, "
                "OR tree |Fz| moves >= 3.861 N (5% of 77.221452 N) toward 54.4 N. "
                "Not the cause: asymmetry survives (mean >= 0.022598 T) OR tree |Fz| moves "
                "< 5% of 77.221452 N toward 54.4 N."
            ),
        ]
    )
    b0_tree_coil = latest.get((BASELINE_RUNG_TAG, DEFAULT_MECHANISM, "tree"))
    if b0_tree_coil is None:
        lines.append("decision rule: not run")
    else:
        try:
            dr = decision_rule(b0_tree_coil)
        except ValueError:
            lines.append("decision rule: not run")
        else:
            lines.append(
                f"B0/coil/tree: sym_mean={dr['sym_mean']:.6e} T, m_x={dr['sym_mx']:+.6f} A m^2, "
                f"|Fz|={dr['abs_fz']:.6f} N, pole_exact_bz={dr['pole_exact_bz']:+.6f} T, "
                f"move_toward_54.4={dr['force_move_toward_54p4_n']:+.6f} N, "
                f"abs_fz_change={dr['abs_fz_change_n']:+.6f} N"
            )
            lines.append(
                f"flags: symmetry_restored={dr['symmetry_restored']}, "
                f"asymmetry_survives={dr['asymmetry_survives']}, "
                f"fz_in_band={dr['fz_in_band']}, pole_in_band={dr['pole_in_band']}, "
                f"moved_toward_ge_5pct={dr['moved_toward_ge_5pct']}"
            )
            lines.append(f"verdict: {dr['text']}")

    lines.extend(["", "### Gauge sensitivity"])
    tags_present = list(dict.fromkeys(t for t, m, _g in latest if m == DEFAULT_MECHANISM))
    ordered_tags = [t for t in (BASELINE_RUNG_TAG, *RUNG_TAGS) if t in tags_present]
    ordered_tags = list(dict.fromkeys(ordered_tags))
    gauge_printed = False
    for tag in ordered_tags:
        rec_t = latest.get((tag, DEFAULT_MECHANISM, "tree"))
        rec_l = latest.get((tag, DEFAULT_MECHANISM, "lagrange"))
        if rec_t is None or rec_l is None:
            continue
        try:
            gs = gauge_sensitivity(rec_t, rec_l)
        except ValueError:
            continue
        gauge_printed = True
        lines.append(
            f"- {tag}/{DEFAULT_MECHANISM}: force_rel={gs['force_rel'] * 100.0:.4f}% "
            f"(threshold {GAUGE_FORCE_TOL * 100.0:.1f}%, within={gs['force_within']}), "
            f"field_rel={gs['field_rel'] * 100.0:.4f}% "
            f"(threshold {GAUGE_FIELD_TOL * 100.0:.1f}%, within={gs['field_within']}), "
            f"verdict: {gs['verdict']}"
        )
    if not gauge_printed:
        lines.append("gauge sensitivity: not run")

    return "\n".join(lines)


# ------------------------------------------------ 6. CLI


def write_variant_case(
    out_path: Path,
    tag: str,
    *,
    shipped_path: Path = round3.TEAM20_CASE_PATH,
) -> dict[str, Any]:
    """Write a merged-coil variant case JSON outside ``examples/`` and validate it."""
    boxfamily.rung_half_extent(tag)
    out_resolved = out_path.resolve()
    shipped_resolved = shipped_path.resolve()
    examples_dir = shipped_resolved.parent
    if out_resolved == shipped_resolved:
        raise ValueError(f"refusing to overwrite shipped example case: {out_path}")
    if out_resolved.parent == examples_dir or examples_dir in out_resolved.parents:
        raise ValueError(f"refusing to write variant inside example directory: {examples_dir}")

    shipped_bytes = shipped_path.read_bytes()
    shipped_dict = json.loads(shipped_bytes.decode("utf-8"))
    if not isinstance(shipped_dict, Mapping):
        raise ValueError(f"{shipped_path} must contain a JSON object")

    variant_dict = build_variant_case_dict(shipped_dict, tag)
    payload = json.dumps(variant_dict, indent=2, sort_keys=True) + "\n"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")

    if shipped_path.read_bytes() != shipped_bytes:
        raise RuntimeError(f"shipped example bytes changed unexpectedly: {shipped_path}")

    info = validate_variant_case(out_path, tag)
    variant_case: Case = info["case"]
    engine: ElmerEngine = info["engine"]
    with tempfile.TemporaryDirectory(prefix="magwave-coilcurrent-deckcheck-") as tmp:
        _mesh_info, sif_text, _kind = engine._prepare_assembly(variant_case, Path(tmp) / "mesh")
    decorated = decorate_study_sif(sif_text)
    transformed = coil_current_sif(decorated, mechanism="coil", gauge="tree")
    deck_summary = {
        "has_elemental_coilcurrent": "Use Elemental CoilCurrent = Logical True" in transformed,
        "has_equation_2": "Equation 2\n  Active Solvers(4) = 1 2 3 4\nEnd" in transformed,
        "body_force_removed": "Body Force" not in transformed,
        "has_solver_4": "Solver 4" in transformed,
        "solver_4_lines": len(COIL_SOLVER_BLOCK.splitlines()),
    }
    return {
        "path": str(out_path),
        **info,
        "deck_summary": deck_summary,
    }


def run_build(*, tag: str, out_path: Path | None) -> int:
    """Build, write, and validate a merged-coil variant case JSON."""
    try:
        dest = out_path if out_path is not None else default_case_path(tag)
        info = write_variant_case(dest, tag)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cont = info["containment"]
    merge = info["merge"]
    mi = info["mesh_identity"]
    ds = info["deck_summary"]
    print(f"Wrote merged-coil variant {info['tag']} case: {info['path']}")
    print(
        f"  arm / s / h             : {info['arm']} / {info['scale']:g} / "
        f"{info['half_extent_m']:.4g} m"
    )
    print(f"  outer_box               : {info['outer_box']}")
    print(f"  diff_paths              : {info['diff_paths']}")
    print(f"  containment_margin_min  : {cont['margin_min_m']:.6g} m (ok={cont['ok']})")
    print(
        f"  coil_merge              : sources={merge['source_regions']}, "
        f"boxes={len(merge['boxes'])}, total_volume_m3={merge['total_volume_m3']:.12e}, "
        f"element_size={merge['element_size']}"
    )
    print(
        f"  mesh_identity           : elements={mi['elements']}, nodes={mi['nodes']}, "
        f"axis_line_counts={mi['axis_line_counts']}, coil_cells={mi['coil_cells']}, "
        f"mesh_unchanged_from_shipped={mi['mesh_unchanged_from_shipped']}"
    )
    print(
        f"  deck_transform (coil)   : Use Elemental CoilCurrent={ds['has_elemental_coilcurrent']}, "
        f"Equation 2={ds['has_equation_2']}, body_force_removed={ds['body_force_removed']}, "
        f"Solver 4 lines={ds['solver_4_lines']}"
    )
    return 0


def run_analyse(*, records_path: Path) -> int:
    """Load saved JSON records and print the round-14 coil-current analysis."""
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
    """Build the CLI argument parser for round-14 TEAM 20 coil-current studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build",
        help="write a merged-coil TEAM 20 variant case JSON outside examples/",
    )
    p_build.add_argument("--tag", required=True, choices=RUNG_TAGS)
    p_build.add_argument("--out", type=Path, default=None)

    p_run = subparsers.add_parser(
        "run",
        help="run one env-gated TEAM 20 coil-current solve",
    )
    p_run.add_argument("--tag", required=True, choices=RUNG_TAGS)
    p_run.add_argument("--case", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=DEFAULT_RECORD_PATH)
    p_run.add_argument("--gauge", choices=list(_VALID_GAUGES), default="tree")
    p_run.add_argument(
        "--mechanism", choices=list(COIL_CURRENT_MECHANISMS), default=DEFAULT_MECHANISM
    )
    p_run.add_argument("--max-iterations", type=int, default=40, metavar="INT")
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--allow-pull", action="store_true")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved coil-current records without Docker",
    )
    p_analyse.add_argument("--records", required=True, type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-14 TEAM 20 coil-current study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        return run_build(tag=args.tag, out_path=args.out)
    if args.command == "run":
        case_path = args.case if args.case is not None else default_case_path(args.tag)
        return run_solve(
            tag=args.tag,
            case_path=case_path,
            out_path=args.out,
            gauge=args.gauge,
            mechanism=args.mechanism,
            max_iterations=args.max_iterations,
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "analyse":
        return run_analyse(records_path=args.records)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
