#!/usr/bin/env python3
"""M7 Phase B3b round-12 TEAM 20 box-truncation family runner and analyser.

Builds, runs (env-gated behind ``MAGWAVE_TEAM20_SOLVE=1``), and analyses the
TEAM 20 box-truncation family at fixed near mesh: the shipped 3000 AT case is
copied and only ``assembly.outer_box`` is replaced by
``[[-h, h], [-h, h], [-h, h]]`` with ``h = 0.25 * s`` (metres):

- ``B0`` (``s = 1.0``,  ``h = 0.250 m``, baseline reproduction)
- ``B1`` (``s = 0.8``,  ``h = 0.200 m``, shrink)
- ``B2`` (``s = 0.64``, ``h = 0.160 m``, shrink)
- ``G1`` (``s = 1.2``,  ``h = 0.300 m``, growth)
- ``G2`` (``s = 1.6``,  ``h = 0.400 m``, growth)

1. ``build``: writes a rung case JSON outside ``examples/`` without modifying
   the shipped example, verifying the structural diff path, strict containment,
   and near-window mesh identity.
2. ``run``: validates case identity, outer box, containment, and near-window
   mesh identity before the env gate and Docker, then runs one nonlinear
   3000 AT Elmer solve with both ``Calculate Nodal Forces = Logical True`` and
   ``Separate Magnetic Energy = Logical True`` enabled on Solver 2.
3. ``analyse``: reads saved JSON record lists without running Docker, prints
   the family table, gate table, Maxwell ``pole_force_box`` face breakdown,
   B0 reproduction check, spread arithmetic / pre-declared verdict, and growth
   arm direction.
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
import team20_polefield_round9 as round9  # noqa: E402
from magwave.cases import AssemblySpec, Case  # noqa: E402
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

STUDY: str = "boxfamily"
BASE_HALF_EXTENT_M: float = 0.25
SHRINK_SCALES: tuple[float, ...] = (1.0, 0.8, 0.64)
GROWTH_SCALES: tuple[float, ...] = (1.2, 1.6)
RUNG_SCALES: dict[str, float] = {
    "B0": 1.0,
    "B1": 0.8,
    "B2": 0.64,
    "G1": 1.2,
    "G2": 1.6,
}
RUNG_TAGS: tuple[str, ...] = ("B0", "B1", "B2", "G1", "G2")
SHRINK_TAGS: tuple[str, ...] = ("B0", "B1", "B2")
GROWTH_TAGS: tuple[str, ...] = ("G1", "G2")
RUNG_ARMS: dict[str, str] = {
    "B0": "baseline",
    "B1": "shrink",
    "B2": "shrink",
    "G1": "growth",
    "G2": "growth",
}

DEFAULT_OUT_DIR: Path = ROOT / "build" / "team20-round12"
DEFAULT_RECORD_PATH: Path = ROOT / "build" / "team20-round12" / "boxfamily.json"

BASE_EXCITATION_AT: float = 3000.0
MEASURED_POLE_BZ: float = -1.75
MEASURED_FZ_MAG: float = 54.4
FORCE_GATE_TOL: float = 0.05

FORCE_SPREAD_RULED_OUT: float = 0.02
FORCE_SPREAD_LIVE: float = 0.05
FIELD_SPREAD_RULED_OUT: float = 0.005

VERDICT_RULED_OUT: str = "Truncation ruled out as the common-mode cause"
VERDICT_PARTIAL: str = "Partial"
VERDICT_LIVE: str = "Truncation is a live contributor"
VERDICT_NO_RULE: str = "No pre-declared rule fired"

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
    "TEAM 20 box-truncation family at fixed near mesh: shipped TEAM 20 device and all case keys "
    "unchanged; only the cube air outer box half-extent varies as h = 0.25 * s m with Dirichlet "
    "AV = 0 on the six box faces; scale s and arm recorded per rung."
)
CLEARANCE_POLICY_DESC: str = round6.CLEARANCE_POLICY_DESC
NODAL_METHOD_DESC: str = round6.NODAL_METHOD_DESC
ENERGY_METHOD_DESC: str = round6.ENERGY_METHOD_DESC
EXACT_METHOD_DESC: str = round7.EXACT_METHOD_DESC
QUADRATURE_REL_BOUND: float = round7.QUADRATURE_REL_BOUND
QUADRATURE_ORDERS: tuple[int, ...] = round7.QUADRATURE_ORDERS

exact_surface_mean = round7.exact_surface_mean
compute_pole_field_metrics = round7.compute_pole_field_metrics
decorate_study_sif = round6.decorate_study_sif
_require_finite_positive = round6._require_finite_positive
_AXIS_TOL: float = 1e-12
_FACE_ORDER: tuple[str, ...] = ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max")
_EXPECTED_POLE_AXIAL_CELLS: int = 25
_AXES: tuple[str, str, str] = ("x", "y", "z")


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _require_non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def rung_half_extent(tag: str) -> float:
    """Return the outer air-box half-extent ``h = 0.25 * s`` (m) for ``tag``."""
    if not isinstance(tag, str) or not tag or tag not in RUNG_SCALES:
        raise ValueError(f"unknown rung tag {tag!r}; expected one of {RUNG_TAGS}")
    h = BASE_HALF_EXTENT_M * float(RUNG_SCALES[tag])
    return _require_finite_positive(h, "half_extent_m")


def expected_outer_box(tag: str) -> list[list[float]]:
    """Return ``[[-h, h], [-h, h], [-h, h]]`` (m) for ``tag``."""
    h = rung_half_extent(tag)
    return [[-h, h], [-h, h], [-h, h]]


def default_case_path(tag: str) -> Path:
    """Return the default case JSON path for ``tag`` under ``build/team20-round12``."""
    rung_half_extent(tag)
    return DEFAULT_OUT_DIR / f"team20-field-3000at-{tag.lower()}.json"


def _contains_mapping(value: Any) -> bool:
    if isinstance(value, Mapping):
        return True
    if isinstance(value, list | tuple):
        return any(_contains_mapping(item) for item in value)
    return False


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if a.keys() != b.keys():
            return False
        return all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        if len(a) != len(b):
            return False
        return all(_json_equal(va, vb) for va, vb in zip(a, b, strict=True))
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    return bool(a == b)


def diff_paths(a: Any, b: Any, path: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Return key/index paths where two JSON-like objects differ structurally.

    Sequences that contain no nested mappings (for example ``outer_box``,
    ``boxes``, ``element_size``, or ``point``) are compared as single leaf
    values so replacing numeric coordinates reports one path for that field.
    """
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
        if _contains_mapping(a) or _contains_mapping(b):
            paths = []
            for idx, (va, vb) in enumerate(zip(a, b, strict=True)):
                paths.extend(diff_paths(va, vb, (*path, idx)))
            return paths
        return [] if _json_equal(a, b) else [path]

    if type(a) is bool or type(b) is bool:
        return [] if (type(a) is type(b) and a == b) else [path]
    return [] if a == b else [path]


def _validate_box(raw_box: Any, where: str) -> tuple[float, float, float, float, float, float]:
    if isinstance(raw_box, str | bytes) or not isinstance(raw_box, Sequence) or len(raw_box) != 6:
        raise ValueError(f"{where} must be a 6-sequence (x0, x1, y0, y1, z0, z1), got {raw_box!r}")
    vals = tuple(_require_finite_float(raw_box[i], f"{where}[{i}]") for i in range(6))
    x0, x1, y0, y1, z0, z1 = vals
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        raise ValueError(f"{where} must satisfy lo < hi on all three axes, got {raw_box!r}")
    return (x0, x1, y0, y1, z0, z1)


def _validate_outer_box(
    outer_box: Any,
    where: str = "outer_box",
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    if (
        isinstance(outer_box, str | bytes)
        or not isinstance(outer_box, Sequence)
        or len(outer_box) != 3
    ):
        raise ValueError(f"{where} must be a 3-sequence of (lo, hi) pairs, got {outer_box!r}")
    pairs: list[tuple[float, float]] = []
    for idx, pair in enumerate(outer_box):
        if isinstance(pair, str | bytes) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f"{where}[{idx}] must be a (lo, hi) pair, got {pair!r}")
        lo = _require_finite_float(pair[0], f"{where}[{idx}][0]")
        hi = _require_finite_float(pair[1], f"{where}[{idx}][1]")
        if hi <= lo:
            raise ValueError(f"{where}[{idx}] must satisfy lo < hi, got ({lo!r}, {hi!r})")
        pairs.append((lo, hi))
    return (pairs[0], pairs[1], pairs[2])


def _outer_boxes_close(a: Any, b: Any, tol: float = _AXIS_TOL) -> bool:
    try:
        pa = _validate_outer_box(a, "outer_box_a")
        pb = _validate_outer_box(b, "outer_box_b")
    except ValueError:
        return False
    return all(
        abs(lo_a - lo_b) <= tol and abs(hi_a - hi_b) <= tol
        for (lo_a, hi_a), (lo_b, hi_b) in zip(pa, pb, strict=True)
    )


def _iter_region_boxes(
    regions_or_dict: Any,
) -> list[tuple[str, int, tuple[float, float, float, float, float, float]]]:
    raw_regions: Any
    if isinstance(regions_or_dict, AssemblySpec):
        raw_regions = regions_or_dict.regions
    elif isinstance(regions_or_dict, Mapping):
        if "assembly" in regions_or_dict:
            assembly = regions_or_dict["assembly"]
            if not isinstance(assembly, Mapping) or "regions" not in assembly:
                raise ValueError("case dict 'assembly.regions' is missing")
            raw_regions = assembly["regions"]
        elif "regions" in regions_or_dict:
            raw_regions = regions_or_dict["regions"]
        else:
            raise ValueError("mapping must contain 'regions' or 'assembly.regions'")
    elif not isinstance(regions_or_dict, str | bytes) and isinstance(regions_or_dict, Sequence):
        raw_regions = regions_or_dict
    else:
        raise ValueError(
            f"expected AssemblySpec, mapping, or regions sequence, got {type(regions_or_dict).__name__}"
        )

    if isinstance(raw_regions, str | bytes) or not isinstance(raw_regions, Sequence):
        raise ValueError("regions must be a sequence")

    result: list[tuple[str, int, tuple[float, float, float, float, float, float]]] = []
    for r_idx, reg in enumerate(raw_regions):
        if isinstance(reg, Mapping):
            name = reg.get("name", f"region[{r_idx}]")
            if not isinstance(name, str) or not name:
                raise ValueError(f"regions[{r_idx}].name must be a non-empty string")
            boxes = reg.get("boxes")
        elif hasattr(reg, "name") and hasattr(reg, "boxes"):
            name = reg.name
            if not isinstance(name, str) or not name:
                raise ValueError(f"regions[{r_idx}].name must be a non-empty string")
            boxes = reg.boxes
        else:
            raise ValueError(f"regions[{r_idx}] must be a region object or mapping")

        if isinstance(boxes, str | bytes) or not isinstance(boxes, Sequence):
            raise ValueError(f"region {name!r} boxes must be a sequence")
        for b_idx, raw_box in enumerate(boxes):
            box = _validate_box(raw_box, f"region {name!r} box[{b_idx}]")
            result.append((name, b_idx, box))

    if not result:
        raise ValueError("regions contain no boxes")
    return result


def device_window(
    regions_or_dict: Any,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return the bounding ``((x0, x1), (y0, y1), (z0, z1))`` of all device boxes."""
    entries = _iter_region_boxes(regions_or_dict)
    xs_lo = [box[0] for _, _, box in entries]
    xs_hi = [box[1] for _, _, box in entries]
    ys_lo = [box[2] for _, _, box in entries]
    ys_hi = [box[3] for _, _, box in entries]
    zs_lo = [box[4] for _, _, box in entries]
    zs_hi = [box[5] for _, _, box in entries]
    return (
        (min(xs_lo), max(xs_hi)),
        (min(ys_lo), max(ys_hi)),
        (min(zs_lo), max(zs_hi)),
    )


def check_containment(outer_box: Any, regions_or_dict: Any) -> dict[str, Any]:
    """Verify every device box lies strictly inside ``outer_box`` (tolerance 0)."""
    outer = _validate_outer_box(outer_box, "outer_box")
    entries = _iter_region_boxes(regions_or_dict)

    margin_min: float = math.inf
    violations: list[str] = []
    for region_name, b_idx, box in entries:
        for ax_idx, ax_name in enumerate(_AXES):
            outer_lo, outer_hi = outer[ax_idx]
            box_lo = box[2 * ax_idx]
            box_hi = box[2 * ax_idx + 1]
            lo_margin = box_lo - outer_lo
            hi_margin = outer_hi - box_hi
            margin_min = min(margin_min, lo_margin, hi_margin)
            if not (outer_lo < box_lo):
                violations.append(
                    f"region {region_name!r} box[{b_idx}] axis {ax_name}: "
                    f"lo={box_lo:g} <= outer_lo={outer_lo:g}"
                )
            if not (box_hi < outer_hi):
                violations.append(
                    f"region {region_name!r} box[{b_idx}] axis {ax_name}: "
                    f"hi={box_hi:g} >= outer_hi={outer_hi:g}"
                )

    return {
        "ok": len(violations) == 0,
        "margin_min_m": float(margin_min),
        "violations": violations,
    }


def _expected_diff_paths(tag: str) -> list[tuple[Any, ...]]:
    rung_half_extent(tag)
    return [] if tag == "B0" else [("assembly", "outer_box")]


def build_case_dict(shipped: Mapping[str, Any], tag: str) -> dict[str, Any]:
    """Return a deep copy of ``shipped`` with only ``assembly.outer_box`` set for ``tag``."""
    if not isinstance(shipped, Mapping):
        raise ValueError(f"shipped case must be a mapping, got {type(shipped).__name__}")
    new_box = expected_outer_box(tag)
    result = copy.deepcopy(dict(shipped))
    assembly = result.get("assembly")
    if not isinstance(assembly, Mapping) or "outer_box" not in assembly:
        raise ValueError("shipped case dict is missing 'assembly.outer_box'")
    if "regions" not in assembly:
        raise ValueError("shipped case dict is missing 'assembly.regions'")

    assembly["outer_box"] = new_box
    paths = diff_paths(shipped, result)
    expected_paths = _expected_diff_paths(tag)
    if paths != expected_paths:
        raise ValueError(f"rung {tag!r} diff paths {paths!r} != expected {expected_paths!r}")

    containment = check_containment(new_box, assembly["regions"])
    if not containment["ok"]:
        raise ValueError(
            f"rung {tag!r} fails strict containment: {'; '.join(containment['violations'])}"
        )
    return result


def build_case(shipped_json_text: str, tag: str) -> Case:
    """Build and verify the rung ``Case`` from shipped case JSON text."""
    shipped_dict = json.loads(shipped_json_text)
    if not isinstance(shipped_dict, Mapping):
        raise ValueError("shipped case JSON must decode to a JSON object")
    rung_dict = build_case_dict(shipped_dict, tag)
    case = Case.from_json(json.dumps(rung_dict))
    expected_box = expected_outer_box(tag)
    if case.assembly is None:
        raise ValueError(f"{case.name}: expected an assembly case")
    if not _outer_boxes_close(case.assembly.outer_box, expected_box, tol=_AXIS_TOL):
        raise ValueError(
            f"{case.name}: parsed outer_box {case.assembly.outer_box!r} does not match "
            f"expected {expected_box!r}"
        )
    return case


def near_window_lines(
    axis_lines: Mapping[str, Sequence[float]],
    window: Sequence[Sequence[float]],
    tol: float = _AXIS_TOL,
) -> dict[str, list[float]]:
    """Return sorted grid lines lying within ``window`` (expanded by ``tol``) per axis."""
    win = _validate_outer_box(window, "window")
    out: dict[str, list[float]] = {}
    for ax_idx, ax_name in enumerate(_AXES):
        if ax_name not in axis_lines:
            raise ValueError(f"axis_lines is missing required axis {ax_name!r}")
        lo, hi = win[ax_idx]
        coords = sorted(float(v) for v in axis_lines[ax_name])
        out[ax_name] = [v for v in coords if lo - tol <= v <= hi + tol]
    return out


def _compare_near_window_lines(
    base_near: Mapping[str, Sequence[float]],
    rung_near: Mapping[str, Sequence[float]],
    tol: float = _AXIS_TOL,
) -> None:
    for ax_name in _AXES:
        a = [float(v) for v in base_near[ax_name]]
        b = [float(v) for v in rung_near[ax_name]]
        for idx, (va, vb) in enumerate(zip(a, b, strict=False)):
            if abs(va - vb) > tol:
                raise ValueError(
                    f"near-window axis {ax_name!r} differs at index {idx}: "
                    f"base={va:.12g} vs rung={vb:.12g}"
                )
        if len(a) != len(b):
            first_extra = a[len(b)] if len(a) > len(b) else b[len(a)]
            raise ValueError(
                f"near-window axis {ax_name!r} line count differs "
                f"(base={len(a)} vs rung={len(b)}); first extra line={first_extra:.12g}"
            )


def _axis_lines_equal(
    a: Mapping[str, Sequence[float]],
    b: Mapping[str, Sequence[float]],
    tol: float = _AXIS_TOL,
) -> bool:
    for ax_name in _AXES:
        la = a[ax_name]
        lb = b[ax_name]
        if len(la) != len(lb):
            return False
        if any(abs(float(va) - float(vb)) > tol for va, vb in zip(la, lb, strict=True)):
            return False
    return True


def mesh_identity_guard(base_case: Case, case: Case, engine: ElmerEngine) -> dict[str, Any]:
    """Verify near-window grid lines and pole axial cell count match without running Docker."""
    if base_case.assembly is None or case.assembly is None:
        raise ValueError("mesh_identity_guard requires assembly cases")

    window = device_window(base_case.assembly)
    base_lines = round9.mesh_axis_lines(base_case, engine)
    rung_lines = round9.mesh_axis_lines(case, engine)

    base_near = near_window_lines(base_lines, window)
    rung_near = near_window_lines(rung_lines, window)
    _compare_near_window_lines(base_near, rung_near)

    with tempfile.TemporaryDirectory(prefix="magwave-boxfamily-meshcheck-") as tmp:
        base_dir = Path(tmp) / "base_mesh"
        rung_dir = Path(tmp) / "rung_mesh"
        base_dir.mkdir()
        rung_dir.mkdir()
        base_info, _base_sif, _base_kind = engine._prepare_assembly(base_case, base_dir)
        rung_info, _rung_sif, _rung_kind = engine._prepare_assembly(case, rung_dir)

    base_stats = round3.measure_mesh_stats(base_info)
    rung_stats = round3.measure_mesh_stats(rung_info)

    base_axial = int(base_stats["pole_axial_cells"])
    rung_axial = int(rung_stats["pole_axial_cells"])
    if rung_axial != _EXPECTED_POLE_AXIAL_CELLS or rung_axial != base_axial:
        raise ValueError(
            f"pole_axial_cells mismatch: rung={rung_axial}, base={base_axial}, "
            f"expected={_EXPECTED_POLE_AXIAL_CELLS}"
        )

    return {
        "near_window_identical": True,
        "pole_axial_cells": rung_axial,
        "base_pole_axial_cells": base_axial,
        "window": [[lo, hi] for lo, hi in window],
        "near_line_counts": {ax: len(rung_near[ax]) for ax in _AXES},
        "axis_line_counts": {ax: len(rung_lines[ax]) for ax in _AXES},
        "mesh_unchanged_from_shipped": _axis_lines_equal(base_lines, rung_lines),
        "base_elements": int(base_stats["elements"]),
        "base_nodes": int(base_stats["nodes"]),
        "elements": int(rung_stats["elements"]),
        "nodes": int(rung_stats["nodes"]),
    }


def write_rung(
    out_path: Path,
    tag: str,
    *,
    shipped_path: Path = round3.TEAM20_CASE_PATH,
) -> dict[str, Any]:
    """Write the rung case JSON to ``out_path``, refusing to touch ``shipped_path`` or its directory."""
    h = rung_half_extent(tag)
    out_resolved = out_path.resolve()
    shipped_resolved = shipped_path.resolve()
    examples_dir = shipped_resolved.parent
    if out_resolved == shipped_resolved:
        raise ValueError(f"refusing to overwrite shipped example case: {out_path}")
    if out_resolved.parent == examples_dir or examples_dir in out_resolved.parents:
        raise ValueError(f"refusing to write rung inside example directory: {examples_dir}")

    shipped_bytes = shipped_path.read_bytes()
    shipped_text = shipped_bytes.decode("utf-8")
    shipped_dict = json.loads(shipped_text)
    if not isinstance(shipped_dict, Mapping):
        raise ValueError(f"{shipped_path} must contain a JSON object")

    rung_dict = build_case_dict(shipped_dict, tag)
    paths = diff_paths(shipped_dict, rung_dict)
    containment = check_containment(
        rung_dict["assembly"]["outer_box"], rung_dict["assembly"]["regions"]
    )

    payload = json.dumps(rung_dict, indent=2, sort_keys=True) + "\n"
    base_case = Case.from_json(shipped_text)
    case = Case.from_json(payload)
    expected_box = expected_outer_box(tag)
    if case.assembly is None or not _outer_boxes_close(case.assembly.outer_box, expected_box):
        raise ValueError(f"parsed outer_box does not match expected {expected_box!r}")

    mesh_identity = mesh_identity_guard(base_case, case, ElmerEngine())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")

    after_bytes = shipped_path.read_bytes()
    if after_bytes != shipped_bytes:
        raise RuntimeError(f"shipped example bytes changed unexpectedly: {shipped_path}")

    return {
        "path": str(out_path),
        "tag": tag,
        "scale": float(RUNG_SCALES[tag]),
        "arm": RUNG_ARMS[tag],
        "half_extent_m": h,
        "outer_box": expected_box,
        "diff_paths": paths,
        "containment": containment,
        "mesh_identity": mesh_identity,
    }


def compute_yoke_mean_bz_metrics(
    case: Case,
    axis_lines: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    b_nodal: np.ndarray | Sequence[Any],
) -> tuple[float, float, float]:
    """Compute declared 9x9, refined 17x17, and relative delta for ``yoke_mean_Bz``."""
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


def _records_by_tag(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    if isinstance(records, Mapping):
        out: dict[str, Mapping[str, Any]] = {}
        for tag, rec in records.items():
            if not isinstance(rec, Mapping):
                raise ValueError(f"record for tag {tag!r} must be a mapping")
            out[str(tag)] = rec
        return out
    if isinstance(records, str | bytes) or not isinstance(records, Sequence):
        raise ValueError("records must be a tag->record mapping or a sequence of records")
    out = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            raise ValueError("each record must be a mapping")
        tag = rec.get("tag")
        if isinstance(tag, str) and tag:
            out[tag] = rec
    return out


def spread_arithmetic(records: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute shrink-arm (B0, B1, B2) spread arithmetic for force and pole field."""
    by_tag = _records_by_tag(records)
    missing_tags = [tag for tag in SHRINK_TAGS if tag not in by_tag]
    if missing_tags:
        raise ValueError(f"missing required shrink-arm record(s): {', '.join(missing_tags)}")

    force_values: dict[str, float] = {}
    field_values: dict[str, float] = {}
    for tag in SHRINK_TAGS:
        rec = by_tag[tag]
        fz = _finite_number(rec.get("maxwell_force_z"))
        if fz is None:
            raise ValueError(f"record {tag!r} is missing finite 'maxwell_force_z'")
        bz = _finite_number(rec.get("pole_exact_bz"))
        if bz is None:
            raise ValueError(f"record {tag!r} is missing finite 'pole_exact_bz'")
        force_values[tag] = fz
        field_values[tag] = bz

    force_denom = abs(force_values["B0"])
    if not math.isfinite(force_denom) or force_denom == 0.0:
        raise ValueError(
            f"B0 maxwell_force_z denominator must be finite and non-zero, got {force_denom!r}"
        )
    field_denom = abs(field_values["B0"])
    if not math.isfinite(field_denom) or field_denom == 0.0:
        raise ValueError(
            f"B0 pole_exact_bz denominator must be finite and non-zero, got {field_denom!r}"
        )

    f_max = max(force_values.values())
    f_min = min(force_values.values())
    f_spread = f_max - f_min
    f_frac = f_spread / force_denom

    b_max = max(field_values.values())
    b_min = min(field_values.values())
    b_spread = b_max - b_min
    b_frac = b_spread / field_denom

    return {
        "force": {
            "values": force_values,
            "max": f_max,
            "min": f_min,
            "spread_n": f_spread,
            "spread_frac": f_frac,
            "denom_n": force_denom,
        },
        "field": {
            "values": field_values,
            "max": b_max,
            "min": b_min,
            "spread_t": b_spread,
            "spread_frac": b_frac,
            "denom_t": field_denom,
        },
    }


def family_verdict(records: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply the pre-declared box-truncation decision rule to B0, B1, and B2."""
    spread = spread_arithmetic(records)
    f_frac = spread["force"]["spread_frac"]
    b_frac = spread["field"]["spread_frac"]

    if f_frac >= FORCE_SPREAD_LIVE:
        rule, text = "live_contributor", VERDICT_LIVE
    elif f_frac >= FORCE_SPREAD_RULED_OUT:
        rule, text = "partial", VERDICT_PARTIAL
    elif b_frac < FIELD_SPREAD_RULED_OUT:
        rule, text = "ruled_out", VERDICT_RULED_OUT
    else:
        rule, text = "no_rule", VERDICT_NO_RULE

    return {
        "rule": rule,
        "text": text,
        "force_spread_frac": f_frac,
        "field_spread_frac": b_frac,
        "force_spread_n": spread["force"]["spread_n"],
        "field_spread_t": spread["field"]["spread_t"],
        "force_spread_arithmetic": spread["force"],
        "field_spread_arithmetic": spread["field"],
    }


def growth_direction(records: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare growth-arm rungs (G1, and G2 if present) against B0."""
    by_tag = _records_by_tag(records)
    if "G1" not in by_tag:
        return {"run": False, "text": "growth arm: not run"}
    if "B0" not in by_tag:
        raise ValueError("missing required baseline record 'B0' for growth_direction")

    fz_b0 = _finite_number(by_tag["B0"].get("maxwell_force_z"))
    if fz_b0 is None:
        raise ValueError("record 'B0' is missing finite 'maxwell_force_z'")
    fz_mag_b0 = abs(fz_b0)
    bz_b0 = _finite_number(by_tag["B0"].get("pole_exact_bz"))

    rungs_out: dict[str, dict[str, Any]] = {}
    summary_parts: list[str] = []
    for tag in GROWTH_TAGS:
        if tag not in by_tag:
            continue
        rec = by_tag[tag]
        fz = _finite_number(rec.get("maxwell_force_z"))
        if fz is None:
            raise ValueError(f"record {tag!r} is missing finite 'maxwell_force_z'")
        fz_mag = abs(fz)
        fz_delta_n = fz_mag - fz_mag_b0
        if abs(fz_delta_n) <= _AXIS_TOL:
            direction = "unchanged"
        elif fz_delta_n < 0.0:
            direction = "closes"
        else:
            direction = "widens"

        bz = _finite_number(rec.get("pole_exact_bz"))
        field_delta_t = (bz - bz_b0) if (bz is not None and bz_b0 is not None) else None

        rungs_out[tag] = {
            "fz_mag": fz_mag,
            "fz_mag_b0": fz_mag_b0,
            "fz_delta_n": fz_delta_n,
            "pole_exact_bz": bz,
            "pole_exact_bz_b0": bz_b0,
            "field_delta_t": field_delta_t,
            "direction": direction,
        }
        summary_parts.append(f"{tag}: |Fz|={fz_mag:.6f} N ({fz_delta_n:+.6f} N vs B0, {direction})")

    return {
        "run": True,
        "rungs": rungs_out,
        "text": "growth arm: " + "; ".join(summary_parts),
    }


def b0_reproduction_check(record: Mapping[str, Any]) -> dict[str, Any]:
    """Compare a B0 record against the recorded shipped ``BASELINE`` values."""
    exact_keys = ("elements", "nodes", "pole_axial_cells", "iterations")
    tol_specs: tuple[tuple[str, float], ...] = (
        ("pole_exact_bz", 1e-6),
        ("pole_mean_bz", 1e-6),
        ("pole_mean_bz_refined", 1e-6),
        ("elmer_nodal_force_z", 1e-6),
        ("magnetic_field_energy_j", 1e-6),
        ("magnetic_coenergy_j", 1e-6),
        ("final_relative_residual", 1e-9),
        ("maxwell_force_z", 1e-5),
    )

    rows: list[dict[str, Any]] = []
    mismatches: list[str] = []

    for key in exact_keys:
        recorded = BASELINE[key]
        actual = record.get(key)
        ok = (
            not isinstance(actual, bool)
            and isinstance(actual, int | np.integer)
            and int(actual) == int(recorded)
        )
        rows.append({"quantity": key, "recorded": recorded, "b0": actual, "ok": bool(ok)})
        if not ok:
            mismatches.append(key)

    for key, tol in tol_specs:
        recorded = float(BASELINE[key])
        actual_num = _finite_number(record.get(key))
        ok = actual_num is not None and abs(actual_num - recorded) <= tol
        rows.append({"quantity": key, "recorded": recorded, "b0": actual_num, "ok": bool(ok)})
        if not ok:
            mismatches.append(key)

    faces_raw = record.get("maxwell_force_faces")
    faces_map = faces_raw if isinstance(faces_raw, Mapping) else {}
    # Recorded baseline faces carry mixed precision: z faces are quoted to 4 decimals,
    # the four side faces to 2 decimals (audit values 0.92 / 1.03 / -0.54 / -0.57 N).
    face_tols = {
        "z_min": 1e-4,
        "z_max": 1e-4,
        "x_min": 1e-2,
        "x_max": 1e-2,
        "y_min": 1e-2,
        "y_max": 1e-2,
    }
    for face_name in _FACE_ORDER:
        qty = f"maxwell_force_faces.{face_name}"
        recorded = float(BASELINE["maxwell_force_faces"][face_name])
        actual_num = _finite_number(faces_map.get(face_name))
        ok = actual_num is not None and abs(actual_num - recorded) <= face_tols[face_name]
        rows.append({"quantity": qty, "recorded": recorded, "b0": actual_num, "ok": bool(ok)})
        if not ok:
            mismatches.append(qty)

    return {
        "match": len(mismatches) == 0,
        "rows": rows,
        "mismatches": mismatches,
    }


def _fmt_opt_float(value: Any, fmt: str) -> str:
    num = _finite_number(value)
    return "n/a" if num is None else format(num, fmt)


def _fmt_opt_int(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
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
    """Format a human-readable summary block for a round-12 box-family record."""
    study = str(record.get("study", "unknown"))
    tag = str(record.get("tag", "n/a"))
    exc_num = _finite_number(record.get("excitation_at"))
    exc_str = f"{exc_num:g} AT" if exc_num is not None else "n/a"
    h_num = _finite_number(record.get("half_extent_m"))
    h_str = f"{h_num:.4g} m" if h_num is not None else "n/a"
    s_num = _finite_number(record.get("scale"))
    s_str = f"{s_num:g}" if s_num is not None else "n/a"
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

    axis_counts = record.get("axis_line_counts")
    axis_counts_str = (
        f", axis_line_counts={dict(axis_counts)}" if isinstance(axis_counts, Mapping) else ""
    )

    lines = [
        f"=== TEAM 20 Round-12 Study [{study}]: {tag} ===",
        f"  tag                             : {tag}",
        f"  arm                             : {record.get('arm', 'n/a')}",
        f"  scale                           : {s_str}",
        f"  half_extent_m                   : {h_str}",
        f"  outer_box                       : {record.get('outer_box', 'n/a')}",
        f"  geometry                        : {record.get('geometry', 'n/a')}",
        f"  excitation_at                   : {exc_str}",
        (
            f"  mesh                            : {_fmt_opt_int(record.get('elements'))} hexes, "
            f"{_fmt_opt_int(record.get('nodes'))} nodes "
            f"(cell range {round4._cell_range_mm_str(record)} mm, "
            f"pole_axial_cells={_fmt_opt_int(record.get('pole_axial_cells'))}, "
            f"pole_axial_mean_m={pole_axial_mean_str}{axis_counts_str})"
        ),
        (
            f"  guards                          : "
            f"device_diff_paths={record.get('device_diff_paths', 'n/a')}, "
            f"containment_ok={record.get('containment_ok', 'n/a')}, "
            f"near_window_identical={record.get('near_window_identical', 'n/a')}, "
            f"mesh_unchanged_from_shipped={record.get('mesh_unchanged_from_shipped', 'n/a')}"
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


def _fmt_check_val(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int | np.integer):
        return str(int(value))
    num = _finite_number(value)
    if num is None:
        return "n/a"
    if num != 0.0 and abs(num) < 1e-3:
        return f"{num:.3e}"
    return f"{num:.6f}"


def analyse_family(records: Sequence[Mapping[str, Any]]) -> str:
    """Analyse saved round-12 box-truncation family records without running Docker."""
    by_tag = _records_by_tag(records)
    missing_tags = [tag for tag in SHRINK_TAGS if tag not in by_tag]
    if missing_tags:
        raise ValueError(f"missing required shrink-arm record(s): {', '.join(missing_tags)}")

    # Validates finite maxwell_force_z / pole_exact_bz on B0, B1, B2 and computes verdict.
    spread = spread_arithmetic(by_tag)
    verdict = family_verdict(by_tag)
    b0_check = b0_reproduction_check(by_tag["B0"])
    growth = growth_direction(by_tag)

    present_tags = [tag for tag in RUNG_TAGS if tag in by_tag]

    lines = [
        "## TEAM 20 round-12 box-truncation family at fixed near mesh (3000 AT)",
        "",
        "### Family table",
        (
            "| tag | arm | s | h (m) | hexes | nodes | pole_axial_cells | iterations | "
            "final_relative_residual | wall_time_s | pole_exact_bz (T) | "
            "pole_mean_bz 9x5 (T) | pole_mean_bz_refined 17x9 (T) | yoke_mean_bz (T) | "
            "elmer_nodal_force_z (N) | maxwell_force_z (N) | maxwell_force_refined_z (N) | "
            "maxwell_quadrature_rel_delta | U (J) | W' (J) |"
        ),
        (
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        ),
    ]

    for tag in present_tags:
        rec = by_tag[tag]
        bz_ref_raw = rec.get("pole_mean_bz_refined")
        if bz_ref_raw is None:
            bz_ref_raw = rec.get("pole_refined_bz")
        lines.append(
            f"| {tag} | {rec.get('arm', RUNG_ARMS[tag])} | "
            f"{_fmt_opt_float(rec.get('scale', RUNG_SCALES[tag]), 'g')} | "
            f"{_fmt_opt_float(rec.get('half_extent_m', rung_half_extent(tag)), '.3f')} | "
            f"{_fmt_opt_int(rec.get('elements'))} | "
            f"{_fmt_opt_int(rec.get('nodes'))} | "
            f"{_fmt_opt_int(rec.get('pole_axial_cells'))} | "
            f"{_fmt_opt_int(rec.get('iterations'))} | "
            f"{_fmt_opt_float(rec.get('final_relative_residual'), '.3e')} | "
            f"{_fmt_opt_float(rec.get('wall_time_s'), '.2f')} | "
            f"{_fmt_opt_float(rec.get('pole_exact_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('pole_mean_bz'), '+.6f')} | "
            f"{_fmt_opt_float(bz_ref_raw, '+.6f')} | "
            f"{_fmt_opt_float(rec.get('yoke_mean_bz'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('elmer_nodal_force_z'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('maxwell_force_z'), '+.6f')} | "
            f"{_fmt_opt_float(rec.get('maxwell_force_refined_z'), '+.6f')} | "
            f"{_fmt_opt_pct(rec.get('maxwell_quadrature_rel_delta'))} | "
            f"{_fmt_opt_float(rec.get('magnetic_field_energy_j'), '.6f')} | "
            f"{_fmt_opt_float(rec.get('magnetic_coenergy_j'), '.6f')} |"
        )

    lines.extend(
        [
            "",
            "| tag | |Fz| (N) | error vs 54.4 N (%) | within 5% gate [51.68, 57.12] |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for tag in present_tags:
        rec = by_tag[tag]
        fz_num = _finite_number(rec.get("maxwell_force_z"))
        if fz_num is None:
            lines.append(f"| {tag} | n/a | n/a | n/a |")
        else:
            gate = gate_arithmetic(abs(fz_num))
            err_pct = gate["signed_error_n"] / gate["reference_n"] * 100.0
            lines.append(
                f"| {tag} | {gate['fz_mag']:.6f} | {err_pct:+.2f}% | {gate['within_gate']} |"
            )

    lines.extend(
        [
            "",
            "### Maxwell pole_force_box per-face contributions",
            "| face | " + " | ".join(present_tags) + " |",
            "| --- | " + " | ".join("---:" for _ in present_tags) + " |",
        ]
    )
    for face_name in _FACE_ORDER:
        cells: list[str] = []
        for tag in present_tags:
            faces_raw = by_tag[tag].get("maxwell_force_faces")
            val = faces_raw.get(face_name) if isinstance(faces_raw, Mapping) else None
            cells.append(_fmt_opt_float(val, "+.6f"))
        lines.append(f"| {face_name} | " + " | ".join(cells) + " |")

    total_cells: list[str] = []
    for tag in present_tags:
        faces_raw = by_tag[tag].get("maxwell_force_faces")
        if not isinstance(faces_raw, Mapping):
            total_cells.append("n/a")
            continue
        vals = [_finite_number(faces_raw.get(name)) for name in _FACE_ORDER]
        if all(v is not None for v in vals):
            total_cells.append(f"{sum(float(v) for v in vals if v is not None):+.6f}")
        else:
            total_cells.append("n/a")
    lines.append("| total | " + " | ".join(total_cells) + " |")

    lines.extend(
        [
            "",
            "### B0 reproduction check",
            "| quantity | recorded | B0 | ok |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in b0_check["rows"]:
        lines.append(
            f"| {row['quantity']} | {_fmt_check_val(row['recorded'])} | "
            f"{_fmt_check_val(row['b0'])} | {row['ok']} |"
        )
    if b0_check["match"]:
        lines.append("B0 reproduction: PASS")
    else:
        lines.append(f"B0 reproduction: FAIL ({', '.join(b0_check['mismatches'])})")

    f_art = spread["force"]
    b_art = spread["field"]
    f_vals_str = ", ".join(f"{tag}={f_art['values'][tag]:+.6f} N" for tag in SHRINK_TAGS)
    b_vals_str = ", ".join(f"{tag}={b_art['values'][tag]:+.6f} T" for tag in SHRINK_TAGS)

    lines.extend(
        [
            "",
            "### Spread arithmetic and decision rule",
            (
                "Pre-declared rule: force spread = (max - min) / |Fz(B0)| over B0, B1, B2 on the "
                "Maxwell pole_force_box, field spread = same over pole_exact_bz; "
                "< 2 % force and < 0.5 % field = ruled out; 2-5 % = partial; "
                ">= 5 % force = live contributor."
            ),
            (
                f"Force ({f_vals_str}): max={f_art['max']:+.6f} N, min={f_art['min']:+.6f} N, "
                f"spread={f_art['spread_n']:.6f} N, denom |Fz(B0)|={f_art['denom_n']:.6f} N, "
                f"spread={f_art['spread_frac'] * 100.0:.4f}%"
            ),
            (
                f"Field ({b_vals_str}): max={b_art['max']:+.6f} T, min={b_art['min']:+.6f} T, "
                f"spread={b_art['spread_t']:.6f} T, denom |pole_exact_bz(B0)|={b_art['denom_t']:.6f} T, "
                f"spread={b_art['spread_frac'] * 100.0:.4f}%"
            ),
            f"verdict: {verdict['text']}",
            "",
            "### Growth arm",
        ]
    )

    if not growth["run"]:
        lines.append("growth arm: not run")
    else:
        for tag, info in growth["rungs"].items():
            field_part = (
                f"pole_exact_bz={info['pole_exact_bz']:+.6f} T "
                f"(delta={info['field_delta_t']:+.6f} T vs B0)"
                if info["pole_exact_bz"] is not None and info["field_delta_t"] is not None
                else "pole_exact_bz=n/a"
            )
            lines.append(
                f"- {tag}: |Fz|={info['fz_mag']:.6f} N vs B0={info['fz_mag_b0']:.6f} N "
                f"(delta={info['fz_delta_n']:+.6f} N), {field_part}, direction={info['direction']}"
            )
        lines.append(growth["text"])

    return "\n".join(lines)


def run_rung(
    *,
    tag: str,
    case_path: Path,
    out_path: Path,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    max_iterations: int = 40,
) -> int:
    """Validate and run one 3000 AT solve on a TEAM 20 box-truncation rung."""
    try:
        h = rung_half_extent(tag)
        s = float(RUNG_SCALES[tag])
        arm = RUNG_ARMS[tag]
        expected_box = expected_outer_box(tag)
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")
        if not case_path.exists():
            raise ValueError(f"case file not found: {case_path}")
        if case_path.resolve() == round3.TEAM20_CASE_PATH.resolve():
            raise ValueError(f"refusing to run shipped example case directly: {case_path}")

        shipped_text = round3.TEAM20_CASE_PATH.read_text(encoding="utf-8")
        shipped_dict = json.loads(shipped_text)
        case_text = case_path.read_text(encoding="utf-8")
        case_dict = json.loads(case_text)
        if not isinstance(case_dict, Mapping):
            raise ValueError(f"{case_path} must contain a JSON object")

        # (a) device diff guard
        paths = diff_paths(shipped_dict, case_dict)
        expected_paths = _expected_diff_paths(tag)
        if paths != expected_paths:
            raise ValueError(
                f"rung {tag!r} device diff guard failed: diff_paths={paths!r} "
                f"!= expected {expected_paths!r}"
            )

        case_assembly = case_dict.get("assembly")
        if not isinstance(case_assembly, Mapping) or "outer_box" not in case_assembly:
            raise ValueError(f"{case_path}: missing 'assembly.outer_box'")

        # (c) containment guard (checked before Case.from_json so violations are reported verbatim)
        containment = check_containment(case_assembly["outer_box"], case_assembly["regions"])
        if not containment["ok"]:
            raise ValueError(
                f"rung {tag!r} containment guard failed: {'; '.join(containment['violations'])}"
            )

        # (b) expected outer box guard
        if not _outer_boxes_close(case_assembly["outer_box"], expected_box, tol=_AXIS_TOL):
            raise ValueError(
                f"rung {tag!r} outer_box {case_assembly['outer_box']!r} does not match "
                f"expected {expected_box!r}"
            )

        shipped_case = Case.from_json(shipped_text)
        case = Case.from_json(case_text)
        if case.assembly is None or not _outer_boxes_close(
            case.assembly.outer_box, expected_box, tol=_AXIS_TOL
        ):
            raise ValueError(
                f"rung {tag!r} parsed outer_box does not match expected {expected_box!r}"
            )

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

        # (d) near-mesh guard (pure Python meshing, no Docker)
        mesh_identity = mesh_identity_guard(shipped_case, case, engine)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if os.environ.get("MAGWAVE_TEAM20_SOLVE") != "1":
        print("SKIP: solve is env-gated; set MAGWAVE_TEAM20_SOLVE=1 to run the box-family solve")
        return 3

    guard_hexes = int(mesh_identity["elements"])
    guard_nodes = int(mesh_identity["nodes"])

    assert case.assembly is not None
    regions_by_name = {reg.name: reg for reg in case.assembly.regions}
    pole_reg = regions_by_name["pole"]
    px0, px1, py0, py1, pz0, pz1 = pole_reg.boxes[0]
    pole_box: BoxBounds = ((px0, px1), (py0, py1), (pz0, pz1))

    try:
        ensure_docker_image(image, allow_pull=allow_pull)
        digest = image_digest(image)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    with tempfile.TemporaryDirectory(prefix="magwave-elmer-boxfamily-") as tmp:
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
            print(
                f"ERROR: ElmerSolver timed out after 7200 s "
                f"(tag={tag}, hexes={guard_hexes}, nodes={guard_nodes})",
                file=sys.stderr,
            )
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
        if proc.returncode != 0:
            tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
            print(
                f"ERROR: ElmerSolver failed with exit code {proc.returncode} "
                f"(tag={tag}, hexes={guard_hexes}, nodes={guard_nodes}): {_one_line(tail)}",
                file=sys.stderr,
            )
            return 1

        nl_converged, nl_iters, nl_final_res, _nl_history = nonlinear_convergence_from_log(
            log_text,
            tol=1e-5,
            max_iterations=max_iterations,
        )
        if not nl_converged:
            print(
                "ERROR: Elmer nonlinear solver did not converge "
                f"(iterations={nl_iters}, final_relative_residual={nl_final_res:.6e}, "
                f"hexes={guard_hexes}, nodes={guard_nodes})",
                file=sys.stderr,
            )
            return 1

        vtu_path = workdir / "result.vtu"
        if "SOLVED" not in proc.stdout or not vtu_path.exists():
            tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
            print(
                f"ERROR: ElmerSolver failed with exit code {proc.returncode} "
                f"(tag={tag}, hexes={guard_hexes}, nodes={guard_nodes}): {_one_line(tail)}",
                file=sys.stderr,
            )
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
        yoke_bz, yoke_bz_refined, yoke_bz_rel_delta = compute_yoke_mean_bz_metrics(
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
        "tag": tag,
        "arm": arm,
        "scale": s,
        "half_extent_m": h,
        "outer_box": expected_box,
        "timestamp": datetime.now(UTC).isoformat(),
        "excitation_at": BASE_EXCITATION_AT,
        "geometry": GEOMETRY_DESC,
        "clearance_policy": CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
        "device_diff_paths": [list(p) for p in paths],
        "containment_ok": bool(containment["ok"]),
        "near_window_identical": bool(mesh_identity["near_window_identical"]),
        "pole_axial_cells_guard": int(mesh_identity["pole_axial_cells"]),
        "mesh_unchanged_from_shipped": bool(mesh_identity["mesh_unchanged_from_shipped"]),
        "axis_line_counts": dict(mesh_identity["axis_line_counts"]),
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
    }
    print(format_record_block(record))
    round3._append_record(out_path, record)
    return 0


def run_build(*, tag: str, out_path: Path | None) -> int:
    """Build and write a box-truncation rung case JSON file."""
    try:
        dest = out_path if out_path is not None else default_case_path(tag)
        info = write_rung(dest, tag)
    except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cont = info["containment"]
    mi = info["mesh_identity"]
    print(f"Wrote rung {info['tag']} case: {info['path']}")
    print(
        f"  arm / s / h             : {info['arm']} / {info['scale']:g} / "
        f"{info['half_extent_m']:.4g} m"
    )
    print(f"  outer_box               : {info['outer_box']}")
    print(f"  diff_paths              : {info['diff_paths']}")
    print(f"  containment_margin_min  : {cont['margin_min_m']:.6g} m (ok={cont['ok']})")
    print(
        f"  mesh_identity           : near_window_identical={mi['near_window_identical']}, "
        f"hexes={mi['elements']}, nodes={mi['nodes']}, "
        f"pole_axial_cells={mi['pole_axial_cells']}, "
        f"mesh_unchanged_from_shipped={mi['mesh_unchanged_from_shipped']}"
    )
    return 0


def run_analyse(*, records_path: Path) -> int:
    """Load saved JSON records and print the box-truncation family analysis."""
    try:
        records = round3._load_records(records_path)
        matches = [rec for rec in records if rec.get("study") == STUDY]
        if not matches:
            raise ValueError(f"no {STUDY!r} records found in {records_path}")
        print(analyse_family(matches))
    except (FileNotFoundError, ValueError, json.JSONDecodeError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-12 TEAM 20 box-family studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build",
        help="write a box-truncation rung case JSON outside examples/",
    )
    p_build.add_argument(
        "--tag",
        required=True,
        choices=RUNG_TAGS,
        help=f"rung tag ({', '.join(RUNG_TAGS)})",
    )
    p_build.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output path for rung JSON (default: build/team20-round12/team20-field-3000at-<tag>.json)",
    )

    p_run = subparsers.add_parser(
        "run",
        help="run one env-gated 3000 AT solve on a box-truncation rung",
    )
    p_run.add_argument(
        "--tag",
        required=True,
        choices=RUNG_TAGS,
        help=f"rung tag ({', '.join(RUNG_TAGS)})",
    )
    p_run.add_argument(
        "--case",
        type=Path,
        default=None,
        help="rung case JSON path (default: build/team20-round12/team20-field-3000at-<tag>.json)",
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

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved box-truncation family records without Docker",
    )
    p_analyse.add_argument(
        "--records",
        required=True,
        type=Path,
        help="path to JSON record list",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-12 TEAM 20 box-family study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build":
        return run_build(tag=args.tag, out_path=args.out)
    if args.command == "run":
        case_path = args.case if args.case is not None else default_case_path(args.tag)
        return run_rung(
            tag=args.tag,
            case_path=case_path,
            out_path=args.out,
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
