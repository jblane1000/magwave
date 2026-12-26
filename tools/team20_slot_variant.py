#!/usr/bin/env python3
"""M7 Phase B3b round-11 TEAM 20 top-yoke slot variant (V1) runner and analyser.

Builds, runs (env-gated behind ``MAGWAVE_TEAM20_SOLVE=1``), and reports the
single V1 top-yoke slot variant of the shipped 3000 AT TEAM 20 case: the
single top-plate box ``[-0.0635, 0.0635] x [-0.0125, 0.0125] x [0.125, 0.150]``
in the ``yoke`` region is replaced with two boxes leaving a 27 mm central slot
(1 mm air each side of the pole at ``x = +/-12.5 mm``) through the full
top-plate thickness, with every other region, excitation, element size,
average, probe, and clearance policy unchanged.

1. ``build``: writes the V1 variant case JSON outside ``examples/`` without
   modifying the shipped example, verifying the single structural diff path and
   the volume decomposition.
2. ``run``: validates inputs and variant geometry before Docker, respects the
   ``MAGWAVE_TEAM20_SOLVE=1`` environment gate, and runs one nonlinear 3000 AT
   Elmer solve with both ``Calculate Nodal Forces = Logical True`` and
   ``Separate Magnetic Energy = Logical True`` enabled on Solver 2.
3. ``report`` (alias ``compare``): reads saved JSON records without running
   Docker, compares V1 against the recorded shipped baseline, prints the
   Maxwell ``pole_force_box`` face breakdown, gate arithmetic, and pre-declared
   decision verdict.
"""

from __future__ import annotations

import argparse
import copy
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
import team20_polefield_round7 as round7  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.elmer.engine import (  # noqa: E402
    _AXIS_INDEX,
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

STUDY: str = "slotvariant"
VARIANT: str = "V1"
DEFAULT_VARIANT_PATH: Path = ROOT / "build" / "team20-round11" / "team20-field-3000at-slot-v1.json"
DEFAULT_RECORD_PATH: Path = ROOT / "build" / "team20-round11" / "slot.json"

TOP_PLATE_BOX: tuple[float, float, float, float, float, float] = (
    -0.0635,
    0.0635,
    -0.0125,
    0.0125,
    0.125,
    0.15,
)
SLOT_X_LO: float = -0.0135
SLOT_X_HI: float = 0.0135
SLOT_WIDTH_M: float = 0.027
SLOT_BOXES: tuple[
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
] = (
    (-0.0635, -0.0135, -0.0125, 0.0125, 0.125, 0.15),
    (0.0135, 0.0635, -0.0125, 0.0125, 0.125, 0.15),
)

_BOTTOM_PLATE_BOX: tuple[float, float, float, float, float, float] = (
    -0.0635,
    0.0635,
    -0.0125,
    0.0125,
    0.0,
    0.025,
)
_RIGHT_LEG_BOX: tuple[float, float, float, float, float, float] = (
    0.0385,
    0.0635,
    -0.0125,
    0.0125,
    0.025,
    0.125,
)
_LEFT_LEG_BOX: tuple[float, float, float, float, float, float] = (
    -0.0635,
    -0.0385,
    -0.0125,
    0.0125,
    0.025,
    0.125,
)
_BOX_TOL: float = 1e-12
_VOL_REL_TOL: float = 1e-9
_EXPECTED_SHIPPED_TOP_PLATE_MM3: float = 79375.0
_EXPECTED_VARIANT_TOP_PLATES_MM3: float = 62500.0
_EXPECTED_REMOVED_SLOT_MM3: float = 16875.0
_FACE_ORDER: tuple[str, ...] = ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max")

exact_surface_mean = round7.exact_surface_mean
compute_pole_field_metrics = round7.compute_pole_field_metrics
decorate_study_sif = round6.decorate_study_sif
_require_finite_positive = round6._require_finite_positive


def _box_volume_mm3(box: Sequence[float]) -> float:
    """Return the volume of an ``(x0, x1, y0, y1, z0, z1)`` metre box in mm^3."""
    if isinstance(box, str | bytes) or not isinstance(box, Sequence) or len(box) != 6:
        raise ValueError(f"box must be a 6-sequence (x0, x1, y0, y1, z0, z1), got {box!r}")
    coords: list[float] = []
    for idx, val in enumerate(box):
        if isinstance(val, bool) or not isinstance(val, int | float | np.integer | np.floating):
            raise ValueError(f"box[{idx}] must be a number, got {type(val).__name__}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"box[{idx}] must be finite, got {val!r}")
        coords.append(fval)
    x0, x1, y0, y1, z0, z1 = coords
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError(
            f"box must satisfy x1 > x0, y1 > y0, z1 > z0; got spans ({dx!r}, {dy!r}, {dz!r})"
        )
    vol = dx * dy * dz * 1e9
    return _require_finite_positive(vol, "box_volume_mm3")


SHIPPED_TOP_PLATE_MM3: float = _box_volume_mm3(TOP_PLATE_BOX)
VARIANT_TOP_PLATES_MM3: float = sum(_box_volume_mm3(box) for box in SLOT_BOXES)
REMOVED_SLOT_MM3: float = SHIPPED_TOP_PLATE_MM3 - VARIANT_TOP_PLATES_MM3

BASE_EXCITATION_AT: float = 3000.0
MEASURED_POLE_BZ: float = -1.75
MEASURED_FZ_MAG: float = 54.4
FORCE_GATE_TOL: float = 0.05
MODERN_PUBLISHED_BAND_N: tuple[float, float] = (52.2, 55.9)
MOVES_NOT_ENOUGH_MAX_N: float = 66.0
NOT_CAUSE_REL_FRAC: float = 0.05
BASELINE_FZ_MAG: float = 77.2215

BASELINE: dict[str, Any] = {
    "elements": 68850,
    "nodes": 74060,
    "pole_axial_cells": 25,
    "pole_exact_bz": -1.744407,
    "pole_mean_bz": -1.744406,
    "pole_mean_bz_refined": -1.744575,
    "yoke_mean_bz": None,
    "elmer_nodal_force_z": -90.781160,
    "magnetic_field_energy_j": 4.881562,
    "magnetic_coenergy_j": 6.250035,
    "iterations": 7,
    "final_relative_residual": 4.783e-06,
    "maxwell_force_z": -77.221452,
    "gate_fz_mag": 77.2215,
    "gate_rel_error": 0.4195,
    "maxwell_force_faces": {
        "z_min": -78.5179,
        "z_max": 0.4562,
        "x_min": 0.92,
        "x_max": 1.03,
        "y_min": -0.54,
        "y_max": -0.57,
    },
}

GEOMETRY_DESC: str = (
    "V1 top-yoke slot variant: top plate split into [-0.0635, -0.0135] and [0.0135, 0.0635] m "
    "leaving a 27 mm central slot through the full top-plate thickness (z in [0.125, 0.150] m), "
    "with 1 mm air each side of the pole at x = +/-12.5 mm and the pole top exposed at "
    "z = 0.125 m; all other regions, excitations, element sizes, averages, probes, and "
    "clearance policy identical to the shipped case."
)
CLEARANCE_POLICY_DESC: str = round6.CLEARANCE_POLICY_DESC
NODAL_METHOD_DESC: str = round6.NODAL_METHOD_DESC
ENERGY_METHOD_DESC: str = round6.ENERGY_METHOD_DESC
EXACT_METHOD_DESC: str = round7.EXACT_METHOD_DESC
QUADRATURE_REL_BOUND: float = round7.QUADRATURE_REL_BOUND
QUADRATURE_ORDERS: tuple[int, ...] = round7.QUADRATURE_ORDERS


def _boxes_close(a: Sequence[float], b: Sequence[float], tol: float = _BOX_TOL) -> bool:
    if isinstance(a, str | bytes) or isinstance(b, str | bytes):
        return False
    if not isinstance(a, Sequence) or not isinstance(b, Sequence):
        return False
    if len(a) != 6 or len(b) != 6:
        return False
    for va, vb in zip(a, b, strict=True):
        if isinstance(va, bool) or isinstance(vb, bool):
            return False
        if not isinstance(va, int | float | np.integer | np.floating):
            return False
        if not isinstance(vb, int | float | np.integer | np.floating):
            return False
        if not (math.isfinite(float(va)) and math.isfinite(float(vb))):
            return False
        if abs(float(va) - float(vb)) > tol:
            return False
    return True


def _require_non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _rel_close(a: float, b: float, rel_tol: float = _VOL_REL_TOL) -> bool:
    return abs(a - b) <= rel_tol * max(abs(a), abs(b), 1e-30)


def decomposition_volumes_mm3() -> dict[str, Any]:
    """Compute and verify the top-plate / split-plate / slot volume decomposition (mm^3)."""
    if abs((SLOT_X_HI - SLOT_X_LO) - SLOT_WIDTH_M) > _BOX_TOL:
        raise ValueError(
            f"slot width mismatch: SLOT_X_HI - SLOT_X_LO = {SLOT_X_HI - SLOT_X_LO!r} "
            f"!= SLOT_WIDTH_M = {SLOT_WIDTH_M!r}"
        )

    left_box, right_box = SLOT_BOXES
    expected_left = (
        TOP_PLATE_BOX[0],
        SLOT_X_LO,
        TOP_PLATE_BOX[2],
        TOP_PLATE_BOX[3],
        TOP_PLATE_BOX[4],
        TOP_PLATE_BOX[5],
    )
    expected_right = (
        SLOT_X_HI,
        TOP_PLATE_BOX[1],
        TOP_PLATE_BOX[2],
        TOP_PLATE_BOX[3],
        TOP_PLATE_BOX[4],
        TOP_PLATE_BOX[5],
    )
    if not _boxes_close(left_box, expected_left):
        raise ValueError(f"left split box {left_box!r} does not match expected {expected_left!r}")
    if not _boxes_close(right_box, expected_right):
        raise ValueError(
            f"right split box {right_box!r} does not match expected {expected_right!r}"
        )

    shipped = _box_volume_mm3(TOP_PLATE_BOX)
    variant = sum(_box_volume_mm3(box) for box in SLOT_BOXES)
    removed = shipped - variant
    slot_box = (
        SLOT_X_LO,
        SLOT_X_HI,
        TOP_PLATE_BOX[2],
        TOP_PLATE_BOX[3],
        TOP_PLATE_BOX[4],
        TOP_PLATE_BOX[5],
    )
    slot = _box_volume_mm3(slot_box)

    if not _rel_close(shipped, SHIPPED_TOP_PLATE_MM3) or not _rel_close(
        shipped, _EXPECTED_SHIPPED_TOP_PLATE_MM3
    ):
        raise ValueError(
            f"shipped top plate volume {shipped!r} mm^3 does not match expected "
            f"{_EXPECTED_SHIPPED_TOP_PLATE_MM3!r} mm^3"
        )
    if not _rel_close(variant, VARIANT_TOP_PLATES_MM3) or not _rel_close(
        variant, _EXPECTED_VARIANT_TOP_PLATES_MM3
    ):
        raise ValueError(
            f"variant top plates volume {variant!r} mm^3 does not match expected "
            f"{_EXPECTED_VARIANT_TOP_PLATES_MM3!r} mm^3"
        )
    if not _rel_close(removed, REMOVED_SLOT_MM3) or not _rel_close(
        removed, _EXPECTED_REMOVED_SLOT_MM3
    ):
        raise ValueError(
            f"removed slot volume {removed!r} mm^3 does not match expected "
            f"{_EXPECTED_REMOVED_SLOT_MM3!r} mm^3"
        )

    removed_equals_slot = _rel_close(removed, slot)
    if not removed_equals_slot:
        raise ValueError(
            f"removed volume {removed!r} mm^3 does not equal slot volume {slot!r} mm^3"
        )

    return {
        "shipped_top_plate_mm3": float(shipped),
        "variant_top_plates_mm3": float(variant),
        "removed_mm3": float(removed),
        "slot_mm3": float(slot),
        "removed_equals_slot": bool(removed_equals_slot),
    }


def _find_yoke_index_in_dict(data: Mapping[str, Any]) -> int:
    assembly = data.get("assembly")
    if not isinstance(assembly, Mapping):
        raise ValueError("case JSON is missing an 'assembly' mapping")
    regions = assembly.get("regions")
    if not isinstance(regions, list):
        raise ValueError("case JSON 'assembly.regions' must be a list")
    matches = [
        idx
        for idx, reg in enumerate(regions)
        if isinstance(reg, Mapping) and reg.get("name") == "yoke"
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one 'yoke' region, found {len(matches)}")
    return matches[0]


def build_variant_case_dict(shipped: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep-copied case dict with the top yoke plate split into ``SLOT_BOXES``."""
    variant = copy.deepcopy(dict(shipped))
    yoke_idx = _find_yoke_index_in_dict(variant)
    yoke_reg = variant["assembly"]["regions"][yoke_idx]
    boxes = yoke_reg.get("boxes")
    if not isinstance(boxes, list):
        raise ValueError("'yoke' region 'boxes' must be a list")

    plate_indices = [idx for idx, box in enumerate(boxes) if _boxes_close(box, TOP_PLATE_BOX)]
    if len(plate_indices) != 1:
        raise ValueError(
            f"expected exactly one top-plate box matching {TOP_PLATE_BOX!r} in 'yoke', "
            f"found {len(plate_indices)}"
        )

    replace_idx = plate_indices[0]
    yoke_reg["boxes"] = [
        *boxes[:replace_idx],
        *[list(box) for box in SLOT_BOXES],
        *boxes[replace_idx + 1 :],
    ]
    return variant


def diff_paths(a: Any, b: Any, path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Return key/index paths where two JSON-like objects differ structurally."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        paths: list[tuple[Any, ...]] = []
        keys: list[Any] = list(dict.fromkeys([*a.keys(), *b.keys()]))
        for key in keys:
            if key not in a or key not in b:
                paths.append((*path, key))
            else:
                paths.extend(diff_paths(a[key], b[key], (*path, key)))
        return paths

    is_seq_a = isinstance(a, list | tuple)
    is_seq_b = isinstance(b, list | tuple)
    if is_seq_a and is_seq_b:
        if len(a) != len(b):
            return [path]
        paths = []
        for idx, (va, vb) in enumerate(zip(a, b, strict=True)):
            paths.extend(diff_paths(va, vb, (*path, idx)))
        return paths

    if type(a) is bool or type(b) is bool:
        return [] if (type(a) is type(b) and a == b) else [path]
    return [] if a == b else [path]


def validate_variant_case(case: Case) -> dict[str, Any]:
    """Validate that ``case`` matches the V1 top-yoke slot geometry and return volumes."""
    if case.assembly is None:
        raise ValueError(f"{case.name}: expected an assembly case")

    yoke_regions = [reg for reg in case.assembly.regions if reg.name == "yoke"]
    if len(yoke_regions) != 1:
        raise ValueError(
            f"{case.name}: expected exactly one 'yoke' region, found {len(yoke_regions)}"
        )
    yoke = yoke_regions[0]
    if yoke.role != "steel":
        raise ValueError(f"{case.name}: 'yoke' region must have role 'steel', got {yoke.role!r}")

    if len(yoke.boxes) != 5:
        raise ValueError(
            f"{case.name}: V1 'yoke' region must have exactly 5 boxes, found {len(yoke.boxes)}"
        )

    if any(_boxes_close(box, TOP_PLATE_BOX) for box in yoke.boxes):
        raise ValueError(f"{case.name}: unsplit shipped top-plate box is still present in 'yoke'")

    expected_boxes = (
        ("bottom plate", _BOTTOM_PLATE_BOX),
        ("left split top plate", SLOT_BOXES[0]),
        ("right split top plate", SLOT_BOXES[1]),
        ("right leg", _RIGHT_LEG_BOX),
        ("left leg", _LEFT_LEG_BOX),
    )
    remaining = list(range(len(yoke.boxes)))
    for label, expected in expected_boxes:
        hit = next((i for i in remaining if _boxes_close(yoke.boxes[i], expected)), None)
        if hit is None:
            raise ValueError(
                f"{case.name}: missing expected {label} box {expected!r} in 'yoke' "
                f"(got {list(yoke.boxes)!r})"
            )
        remaining.remove(hit)

    return decomposition_volumes_mm3()


def _assert_single_yoke_boxes_diff(
    shipped_dict: Mapping[str, Any],
    variant_dict: Mapping[str, Any],
) -> list[tuple[Any, ...]]:
    yoke_idx = _find_yoke_index_in_dict(shipped_dict)
    expected_path = ("assembly", "regions", yoke_idx, "boxes")
    paths = diff_paths(shipped_dict, variant_dict)
    if paths != [expected_path]:
        raise ValueError(f"variant diff must contain only {expected_path!r}, found {paths!r}")
    return paths


def build_variant_case(shipped_json_text: str) -> Case:
    """Build and validate the V1 variant ``Case`` from shipped case JSON text."""
    shipped_dict = json.loads(shipped_json_text)
    if not isinstance(shipped_dict, Mapping):
        raise ValueError("shipped case JSON must decode to a JSON object")
    variant_dict = build_variant_case_dict(shipped_dict)
    _assert_single_yoke_boxes_diff(shipped_dict, variant_dict)
    decomposition_volumes_mm3()
    case = Case.from_json(json.dumps(variant_dict))
    validate_variant_case(case)
    return case


def write_variant(
    out_path: Path,
    *,
    shipped_path: Path = round3.TEAM20_CASE_PATH,
) -> dict[str, Any]:
    """Write the V1 variant JSON to ``out_path``, refusing to touch ``shipped_path`` or its directory."""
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

    variant_dict = build_variant_case_dict(shipped_dict)
    paths = _assert_single_yoke_boxes_diff(shipped_dict, variant_dict)
    volumes = decomposition_volumes_mm3()

    payload = json.dumps(variant_dict, indent=2, sort_keys=True) + "\n"
    case = Case.from_json(payload)
    validate_variant_case(case)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")

    after_bytes = shipped_path.read_bytes()
    if after_bytes != shipped_bytes:
        raise RuntimeError(f"shipped example bytes changed unexpectedly: {shipped_path}")

    return {
        "path": str(out_path),
        "volumes": volumes,
        "diff_paths": paths,
        "boxes": [list(box) for box in SLOT_BOXES],
    }


def compute_yoke_mean_bz(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray | Sequence[Any],
) -> float:
    """Compute the declared ``yoke_mean_Bz`` surface average over its sampling grid."""
    avg = next((item for item in case.averages if item.name == "yoke_mean_Bz"), None)
    if avg is None:
        raise ValueError(f"{case.name}: missing 'yoke_mean_Bz' surface average")

    b_arr = np.asarray(b_nodal, dtype=np.float64)
    _, _, avg_pts = _surface_average_grid(avg)
    comp_idx = _AXIS_INDEX[avg.component]
    b_vecs = np.array(
        [_trilinear_sample(axis_lines, b_arr, pt) for pt in avg_pts],
        dtype=np.float64,
    )
    return float(np.mean(b_vecs[:, comp_idx]))


def _compute_yoke_mean_bz_metrics(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray | Sequence[Any],
) -> tuple[float, float, float]:
    avg = next((item for item in case.averages if item.name == "yoke_mean_Bz"), None)
    if avg is None:
        raise ValueError(f"{case.name}: missing 'yoke_mean_Bz' surface average")

    b_arr = np.asarray(b_nodal, dtype=np.float64)
    comp_idx = _AXIS_INDEX[avg.component]
    _, _, avg_pts = _surface_average_grid(avg)
    b_vecs = np.array(
        [_trilinear_sample(axis_lines, b_arr, pt) for pt in avg_pts],
        dtype=np.float64,
    )
    value = float(np.mean(b_vecs[:, comp_idx]))

    n0, n1 = avg.samples
    ref_n0, ref_n1 = 2 * n0 - 1, 2 * n1 - 1
    _, _, ref_pts = _surface_average_points(avg, ref_n0, ref_n1)
    ref_vecs = np.array(
        [_trilinear_sample(axis_lines, b_arr, pt) for pt in ref_pts],
        dtype=np.float64,
    )
    value_refined = float(np.mean(ref_vecs[:, comp_idx]))
    rel_delta = abs(value - value_refined) / max(abs(value_refined), 1e-30)
    return value, value_refined, float(rel_delta)


def decision_verdict(fz_mag: float) -> dict[str, Any]:
    """Apply the pre-declared V1 decision rules to Maxwell ``pole_force_box`` ``|Fz|``."""
    val = _require_non_negative_finite(fz_mag, "fz_mag")
    change_n = abs(val - BASELINE_FZ_MAG)
    change_frac = change_n / BASELINE_FZ_MAG
    band_lo, band_hi = MODERN_PUBLISHED_BAND_N

    if band_lo <= val <= band_hi:
        rule, text = "slot_explains", "Slot explains it"
    elif val <= MOVES_NOT_ENOUGH_MAX_N:
        rule, text = "moves_not_enough", "Moves it, not enough"
    elif change_frac < NOT_CAUSE_REL_FRAC:
        rule, text = "not_cause", "Slot is not the cause"
    else:
        rule, text = "no_rule", "No pre-declared rule fired"

    return {
        "rule": rule,
        "text": text,
        "fz_mag": val,
        "change_n": change_n,
        "change_frac": change_frac,
    }


def gate_arithmetic(fz_mag: float) -> dict[str, Any]:
    """Compute force-gate arithmetic against the 54.4 N +/- 5 % reference."""
    val = _require_non_negative_finite(fz_mag, "fz_mag")
    band_lo = MEASURED_FZ_MAG * (1.0 - FORCE_GATE_TOL)
    band_hi = MEASURED_FZ_MAG * (1.0 + FORCE_GATE_TOL)
    signed_error_n = val - MEASURED_FZ_MAG
    abs_error_n = abs(signed_error_n)
    rel_error = abs_error_n / MEASURED_FZ_MAG
    within_gate = band_lo <= val <= band_hi
    return {
        "fz_mag": val,
        "reference_n": MEASURED_FZ_MAG,
        "tolerance": FORCE_GATE_TOL,
        "band_n": (band_lo, band_hi),
        "signed_error_n": signed_error_n,
        "abs_error_n": abs_error_n,
        "rel_error": rel_error,
        "within_gate": bool(within_gate),
    }


def _fmt_opt_float(value: Any, fmt: str) -> str:
    num = _finite_number(value)
    if num is None:
        return "n/a"
    return format(num, fmt)


def _fmt_opt_int(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        return "n/a"
    if not math.isfinite(float(value)):
        return "n/a"
    return str(int(value))


def _fmt_opt_pct(value: Any) -> str:
    num = _finite_number(value)
    if num is None:
        return "n/a"
    return f"{num * 100.0:.4f}%"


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
    if v_str == "n/a":
        return f"{s_str} N"
    return f"{s_str} N ({v_str})"


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for a round-11 slot-variant record."""
    study = str(record.get("study", "unknown"))
    tag = str(record.get("tag", "n/a"))
    exc_num = _finite_number(record.get("excitation_at"))
    exc_str = f"{exc_num:g} AT" if exc_num is not None else "n/a"
    pole_axial_mean = _finite_number(record.get("pole_axial_mean_m"))
    pole_axial_mean_str = f"{pole_axial_mean:.6f} m" if pole_axial_mean is not None else "n/a"
    wall_num = _finite_number(record.get("wall_time_s"))
    wall_str = f"{wall_num:.2f} s" if wall_num is not None else "n/a"
    res_str = _fmt_opt_float(record.get("final_relative_residual"), ".3e")

    exact_str = _fmt_opt_float(record.get("pole_exact_bz"), "+.6f")
    exact_disp = f"{exact_str} T" if exact_str != "n/a" else "n/a"
    q_max_str = _fmt_opt_float(record.get("pole_exact_quadrature_max_rel_delta"), ".3e")
    q_bound_str = _fmt_opt_float(record.get("pole_exact_quadrature_bound"), ".3e")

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

    bz_str = _fmt_opt_float(record.get("pole_mean_bz"), "+.6f")
    bz_disp = f"{bz_str} T" if bz_str != "n/a" else "n/a"
    bz_ref_raw = record.get("pole_mean_bz_refined")
    if bz_ref_raw is None:
        bz_ref_raw = record.get("pole_refined_bz")
    bz_ref_str = _fmt_opt_float(bz_ref_raw, "+.6f")
    bz_ref_disp = f"{bz_ref_str} T" if bz_ref_str != "n/a" else "n/a"

    yoke_str = _fmt_opt_float(record.get("yoke_mean_bz"), "+.6f")
    yoke_disp = f"{yoke_str} T" if yoke_str != "n/a" else "n/a"

    mw_z = _fmt_opt_float(record.get("maxwell_force_z"), "+.6f")
    mw_z_disp = f"{mw_z} N" if mw_z != "n/a" else "n/a"
    mw_ref_z = _fmt_opt_float(record.get("maxwell_force_refined_z"), "+.6f")
    mw_ref_disp = f"{mw_ref_z} N" if mw_ref_z != "n/a" else "n/a"
    mw_q_delta = _fmt_opt_pct(record.get("maxwell_quadrature_rel_delta"))

    faces_raw = record.get("maxwell_force_faces")
    in_steel_raw = record.get("maxwell_force_face_in_steel")
    face_lines: list[str] = []
    if isinstance(faces_raw, Mapping) and faces_raw:
        ordered_faces = [name for name in _FACE_ORDER if name in faces_raw]
        ordered_faces.extend(name for name in faces_raw if name not in ordered_faces)
        for name in ordered_faces:
            fz_disp = _fmt_opt_float(faces_raw.get(name), "+.6f")
            steel_val = in_steel_raw.get(name) if isinstance(in_steel_raw, Mapping) else None
            steel_str = str(steel_val) if steel_val is not None else "n/a"
            face_lines.append(f"    {name:<6s} : {fz_disp} N (in_steel={steel_str})")
    else:
        face_lines.append("    n/a")

    lines = [
        f"=== TEAM 20 Round-11 Study [{study}]: {tag} ===",
        f"  variant                         : {record.get('variant', 'n/a')}",
        f"  geometry                        : {record.get('geometry', 'n/a')}",
        f"  excitation_at                   : {exc_str}",
        (
            f"  mesh                            : {_fmt_opt_int(record.get('elements'))} hexes, "
            f"{_fmt_opt_int(record.get('nodes'))} nodes "
            f"(cell range {round4._cell_range_mm_str(record)} mm, "
            f"pole_axial_cells={_fmt_opt_int(record.get('pole_axial_cells'))}, "
            f"pole_axial_mean_m={pole_axial_mean_str})"
        ),
        f"  wall_time_s                     : {wall_str}",
        (
            f"  convergence                     : converged={record.get('converged', 'n/a')} "
            f"iterations={_fmt_opt_int(record.get('iterations'))} "
            f"max_iterations={_fmt_opt_int(record.get('max_iterations'))} "
            f"final_relative_residual={res_str}"
        ),
        (
            f"  pole_exact_bz                   : {exact_disp} "
            f"(quad_max_rel_delta={q_max_str}, bound={q_bound_str})"
        ),
        f"  pole_exact_quadrature           : {q_pairs}",
        (
            f"  pole_mean_Bz                    : declared_9x5={bz_disp}, refined_17x9={bz_ref_disp} "
            f"(grid rel_delta={_fmt_opt_pct(record.get('pole_mean_bz_rel_delta'))})"
        ),
        (
            f"  exact_vs_sampled                : "
            f"sampled_9x5={_fmt_opt_pct(record.get('pole_exact_vs_sampled_rel_delta'))}, "
            f"refined_17x9={_fmt_opt_pct(record.get('pole_exact_vs_refined_rel_delta'))}"
        ),
        f"  yoke_mean_Bz                    : {yoke_disp}",
        (
            "  elmer_nodal_force               : "
            f"{_fmt_force_line(record.get('elmer_nodal_force_z'), record.get('elmer_nodal_force_n'))}"
        ),
        (
            "  vtu_nodal_force_sum             : "
            f"{_fmt_force_line(record.get('vtu_nodal_force_sum_z'), record.get('vtu_nodal_force_sum_n'))}"
        ),
        (
            f"  maxwell_force                   : z={mw_z_disp}, refined_z={mw_ref_disp}, "
            f"quadrature_rel_delta={mw_q_delta}"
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
        f"  clearance_policy                : {record.get('clearance_policy', 'n/a')}",
        f"  exact_method                    : {record.get('exact_method', 'n/a')}",
        f"  energy_method                   : {record.get('energy_method', 'n/a')}",
        f"  nodal_method                    : {record.get('nodal_method', 'n/a')}",
        f"  image_digest                    : {record.get('image_digest', 'n/a')}",
        f"  solver_version                  : {record.get('solver_version', 'n/a')}",
    ]
    return "\n".join(lines)


def _comparison_row(
    label: str,
    base_val: Any,
    v1_val: Any,
    fmt: str,
) -> str:
    b_num = _finite_number(base_val)
    v_num = _finite_number(v1_val)
    b_str = format(b_num, fmt) if b_num is not None else "n/a"
    v_str = format(v_num, fmt) if v_num is not None else "n/a"
    if b_num is None or v_num is None:
        return f"| {label} | {b_str} | {v_str} | n/a | n/a |"
    delta = v_num - b_num
    delta_str = format(delta, fmt if fmt.startswith("+") else f"+{fmt}")
    rel_str = "n/a" if abs(b_num) <= 1e-30 else f"{(delta / abs(b_num)) * 100.0:+.4f}%"
    return f"| {label} | {b_str} | {v_str} | {delta_str} | {rel_str} |"


def analyse_record(record: Mapping[str, Any]) -> str:
    """Compare a saved round-11 V1 record against the recorded shipped baseline."""
    v1_refined = record.get("pole_mean_bz_refined")
    if v1_refined is None:
        v1_refined = record.get("pole_refined_bz")

    lines = [
        "## TEAM 20 round-11 top-yoke slot variant (V1) vs shipped baseline (3000 AT)",
        "",
        (
            "| quantity | shipped baseline | V1 | delta (V1 - baseline) | "
            "relative change (% of baseline magnitude) |"
        ),
        "| --- | ---: | ---: | ---: | ---: |",
        _comparison_row("hexes", BASELINE["elements"], record.get("elements"), ".0f"),
        _comparison_row("nodes", BASELINE["nodes"], record.get("nodes"), ".0f"),
        _comparison_row(
            "pole_axial_cells", BASELINE["pole_axial_cells"], record.get("pole_axial_cells"), ".0f"
        ),
        _comparison_row(
            "pole_exact_bz (T)", BASELINE["pole_exact_bz"], record.get("pole_exact_bz"), "+.6f"
        ),
        _comparison_row(
            "pole_mean_bz 9x5 (T)", BASELINE["pole_mean_bz"], record.get("pole_mean_bz"), "+.6f"
        ),
        _comparison_row(
            "pole_mean_bz_refined 17x9 (T)", BASELINE["pole_mean_bz_refined"], v1_refined, "+.6f"
        ),
        _comparison_row(
            "yoke_mean_bz (T)", BASELINE["yoke_mean_bz"], record.get("yoke_mean_bz"), "+.6f"
        ),
        _comparison_row(
            "elmer_nodal_force_z (N)",
            BASELINE["elmer_nodal_force_z"],
            record.get("elmer_nodal_force_z"),
            "+.6f",
        ),
        _comparison_row(
            "maxwell_force_z (N)",
            BASELINE["maxwell_force_z"],
            record.get("maxwell_force_z"),
            "+.6f",
        ),
        _comparison_row(
            "U (J)",
            BASELINE["magnetic_field_energy_j"],
            record.get("magnetic_field_energy_j"),
            ".6f",
        ),
        _comparison_row(
            "W' (J)", BASELINE["magnetic_coenergy_j"], record.get("magnetic_coenergy_j"), ".6f"
        ),
        _comparison_row("iterations", BASELINE["iterations"], record.get("iterations"), ".0f"),
        _comparison_row(
            "final_relative_residual",
            BASELINE["final_relative_residual"],
            record.get("final_relative_residual"),
            ".3e",
        ),
        _comparison_row("wall_time_s", None, record.get("wall_time_s"), ".2f"),
    ]

    lines.extend(
        [
            "",
            "### Maxwell pole_force_box per-face contributions (V1)",
            "| face | in_steel | Fz (N) | percent of |Fz| |",
            "| --- | --- | ---: | ---: |",
        ]
    )

    faces_raw = record.get("maxwell_force_faces")
    in_steel_raw = record.get("maxwell_force_face_in_steel")
    mw_fz_num = _finite_number(record.get("maxwell_force_z"))
    if isinstance(faces_raw, Mapping) and faces_raw:
        total_fz = 0.0
        total_ok = True
        ordered_faces = [name for name in _FACE_ORDER if name in faces_raw]
        ordered_faces.extend(name for name in faces_raw if name not in ordered_faces)
        denom = abs(mw_fz_num) if (mw_fz_num is not None and abs(mw_fz_num) > 1e-30) else None
        if denom is None:
            vals = [_finite_number(faces_raw.get(name)) for name in ordered_faces]
            if all(v is not None for v in vals):
                s = sum(float(v) for v in vals if v is not None)
                denom = abs(s) if abs(s) > 1e-30 else None
        for name in ordered_faces:
            fz_val = _finite_number(faces_raw.get(name))
            steel_val = in_steel_raw.get(name) if isinstance(in_steel_raw, Mapping) else None
            steel_str = str(steel_val) if steel_val is not None else "n/a"
            if fz_val is None:
                total_ok = False
                lines.append(f"| {name} | {steel_str} | n/a | n/a |")
            else:
                total_fz += fz_val
                pct_str = f"{(fz_val / denom) * 100.0:+.2f}%" if denom is not None else "n/a"
                lines.append(f"| {name} | {steel_str} | {fz_val:+.6f} | {pct_str} |")
        if total_ok:
            tot_pct = f"{(total_fz / denom) * 100.0:+.2f}%" if denom is not None else "n/a"
            lines.append(f"| total | - | {total_fz:+.6f} | {tot_pct} |")
        else:
            lines.append("| total | - | n/a | n/a |")
    else:
        for name in _FACE_ORDER:
            lines.append(f"| {name} | n/a | n/a | n/a |")
        lines.append("| total | - | n/a | n/a |")

    lines.extend(["", "### Gate arithmetic"])
    base_gate_pct = BASELINE["gate_rel_error"] * 100.0
    if mw_fz_num is None:
        lines.append("V1 maxwell_force_z: n/a")
        lines.append(f"baseline gate value: {BASELINE['gate_fz_mag']:.4f} N ({base_gate_pct:.2f}%)")
        lines.append("reference: 54.4 N, 5% gate band: [51.68, 57.12] N")
        lines.append(
            f"modern published band: {MODERN_PUBLISHED_BAND_N[0]:.1f}-{MODERN_PUBLISHED_BAND_N[1]:.1f} N"
        )
    else:
        fz_mag = abs(mw_fz_num)
        gate = gate_arithmetic(fz_mag)
        band_lo, band_hi = gate["band_n"]
        lines.append(
            f"|Fz| = {fz_mag:.6f} N, reference = {gate['reference_n']:.1f} N, "
            f"signed error = {gate['signed_error_n']:+.6f} N, "
            f"abs error = {gate['abs_error_n']:.6f} N ({gate['rel_error'] * 100.0:.2f}%)"
        )
        lines.append(
            f"5% gate band: [{band_lo:.2f}, {band_hi:.2f}] N, within_gate = {gate['within_gate']}"
        )
        lines.append(
            f"modern published band: {MODERN_PUBLISHED_BAND_N[0]:.1f}-{MODERN_PUBLISHED_BAND_N[1]:.1f} N; "
            f"baseline gate value: {BASELINE['gate_fz_mag']:.4f} N ({base_gate_pct:.2f}%)"
        )

    lines.extend(
        [
            "",
            "### Decision rule",
            (
                'Pre-declared rule (one variant only): "Slot explains it" if |Fz| is inside '
                '52.2-55.9 N; "Moves it, not enough" if |Fz| <= 66.0 N; "Slot is not the cause" '
                "if the change is < 5% of 77.2215 N."
            ),
            (
                "Applied to the Maxwell stress pole_force_box |Fz| "
                f"(the {BASELINE_FZ_MAG:.4f} N gate value)."
            ),
        ]
    )
    if mw_fz_num is None:
        lines.append("change_n = n/a, change_frac = n/a")
        lines.append("verdict: n/a")
    else:
        verdict = decision_verdict(abs(mw_fz_num))
        lines.append(
            f"change_n = {verdict['change_n']:.6f} N, "
            f"change_frac = {verdict['change_frac'] * 100.0:.4f}%"
        )
        lines.append(f"verdict: {verdict['text']}")

    return "\n".join(lines)


def run_variant(
    *,
    tag: str,
    case_path: Path,
    out_path: Path,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> int:
    """Validate and run one 3000 AT solve on the V1 top-yoke slot variant."""
    try:
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError("tag must be a non-empty string")
        if not case_path.exists():
            raise ValueError(f"case file not found: {case_path}")
        if case_path.resolve() == round3.TEAM20_CASE_PATH.resolve():
            raise ValueError(f"refusing to run shipped example case directly: {case_path}")
        case = Case.from_json(case_path.read_text(encoding="utf-8"))
        volumes = validate_variant_case(case)
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if os.environ.get("MAGWAVE_TEAM20_SOLVE") != "1":
        print("SKIP: solve is env-gated; set MAGWAVE_TEAM20_SOLVE=1 to run the V1 solve")
        return 3

    assert case.assembly is not None
    regions_by_name = {reg.name: reg for reg in case.assembly.regions}
    pole_reg = regions_by_name["pole"]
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

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-slot-") as tmp:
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
    axis_lines = mesh_info["axis_lines"]

    try:
        pole_metrics = compute_pole_field_metrics(case, axis_lines, b_nodal)
        yoke_bz, yoke_bz_refined, yoke_bz_rel_delta = _compute_yoke_mean_bz_metrics(
            case, axis_lines, b_nodal
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    vtu_nodal_sum = round4.sum_nodal_force_over_box(points, nodal_force, pole_box)
    mesh_stats = round3.measure_mesh_stats(mesh_info)

    mw_box = pole_force_box(case.assembly)
    mu_at = steel_mu_lookup(case.assembly)
    mw_rep = box_force(axis_lines, b_nodal, mw_box, samples=(9, 5), mu_at=mu_at, refine=True)
    maxwell_force_faces = {face.name: float(face.force_n[2]) for face in mw_rep.faces}
    maxwell_force_face_in_steel = {face.name: bool(face.in_steel) for face in mw_rep.faces}

    record: dict[str, Any] = {
        "study": STUDY,
        "tag": tag.strip(),
        "variant": VARIANT,
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "geometry": GEOMETRY_DESC,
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
        "image_digest": str(digest),
        "solver_version": str(solver_version),
        **pole_metrics,
        "pole_refined_bz": pole_metrics["pole_mean_bz_refined"],
        "top_plate_volume_shipped_mm3": float(volumes["shipped_top_plate_mm3"]),
        "top_plate_volume_variant_mm3": float(volumes["variant_top_plates_mm3"]),
        "removed_slot_volume_mm3": float(volumes["removed_mm3"]),
    }
    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def run_build(*, out_path: Path) -> int:
    """Build and write the V1 top-yoke slot variant JSON file."""
    try:
        info = write_variant(out_path)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    vols = info["volumes"]
    print(f"Wrote V1 variant case: {info['path']}")
    print(f"  slot boxes       : {info['boxes']}")
    print(
        f"  volumes (mm^3)   : shipped={vols['shipped_top_plate_mm3']:.6g}, "
        f"variant={vols['variant_top_plates_mm3']:.6g}, "
        f"removed={vols['removed_mm3']:.6g}, "
        f"slot={vols['slot_mm3']:.6g}, "
        f"match={vols['removed_equals_slot']}"
    )
    print(f"  diff_paths       : {info['diff_paths']}")
    return 0


def run_report(*, records_path: Path, tag: str | None = None) -> int:
    """Load saved JSON records and print the V1 vs baseline analysis."""
    try:
        records = round3._load_records(records_path)
        matches = [rec for rec in records if rec.get("study") == STUDY]
        if tag is not None:
            matches = [rec for rec in matches if rec.get("tag") == tag]
        if not matches:
            tag_note = f" with tag {tag!r}" if tag is not None else ""
            raise ValueError(f"no {STUDY!r} records found{tag_note} in {records_path}")
        selected = matches[-1]
        print(analyse_record(selected))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-11 TEAM 20 slot-variant studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build",
        help="write the V1 top-yoke slot variant case JSON outside examples/",
    )
    p_build.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_VARIANT_PATH,
        help=f"output path for V1 variant JSON (default: {DEFAULT_VARIANT_PATH})",
    )

    p_run = subparsers.add_parser(
        "run",
        help="run one env-gated 3000 AT solve on the V1 top-yoke slot variant",
    )
    p_run.add_argument("--tag", default=VARIANT, help=f"record tag (default: {VARIANT})")
    p_run.add_argument(
        "--case",
        type=Path,
        default=DEFAULT_VARIANT_PATH,
        help=f"V1 variant case JSON path (default: {DEFAULT_VARIANT_PATH})",
    )
    p_run.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RECORD_PATH,
        help=f"output JSON record list path (default: {DEFAULT_RECORD_PATH})",
    )
    p_run.add_argument(
        "--max-iterations",
        type=int,
        default=40,
        metavar="INT",
        help="maximum nonlinear solver iterations (default: 40)",
    )
    p_run.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_run.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_report = subparsers.add_parser(
        "report",
        aliases=("compare",),
        help="compare a saved V1 record against the recorded shipped baseline",
    )
    p_report.add_argument(
        "--records",
        required=True,
        type=Path,
        help="path to JSON record list",
    )
    p_report.add_argument(
        "--tag",
        default=None,
        help="select a specific record tag (default: latest matching record)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-11 TEAM 20 slot-variant study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        return run_build(out_path=args.out)
    if args.command == "run":
        return run_variant(
            tag=args.tag,
            case_path=args.case,
            out_path=args.out,
            image=args.image,
            allow_pull=args.allow_pull,
            max_iterations=args.max_iterations,
        )
    if args.command in ("report", "compare"):
        return run_report(records_path=args.records, tag=args.tag)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
