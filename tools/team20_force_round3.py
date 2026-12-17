#!/usr/bin/env python3
"""M7 Phase B3b round-3 TEAM 20 force measurement study runner and analyser.

Executes ADR 0019's ordered next steps against the nonlinear 3000 AT TEAM 20
assembly case:

1. ``quadrature``: converge the closed-box face quadrature on the fixed shipped
   mesh (68 850 hexes / 74 060 nodes) with the default ``pole_force_box``
   surface rule unchanged (2 mm side/top standoff, 0.8 mm bottom standoff,
   ``z_min = 0.0258 m``).
2. ``axial``: refine the pole's axial cell count on the round-2 resolved-clearance
   mesh family (default pole x/y element size 1.75 mm, 3 clearance layers).
   Important mesher fact: the pole's requested ``element_size[2]`` (6 mm) is
   inert in the shipped case because the four coil boxes exactly span
   ``z = [0.0267, 0.1233]`` with a 4 mm size and ``write_assembly_mesh`` takes
   the minimum exact-box size; the actual pole axial spacing is ``0.0966 / N``
   metres. The axial ladder therefore applies a ``layer_override`` on the
   elementary z interval ``[0.0267, 0.1233]`` to realise ``N`` axial cells.
3. ``gaps``: resolve the remaining one-layer air gaps on the same resolved-
   clearance baseline: the two 1 mm coil-to-leg x intervals
   ``[-0.0385, -0.0375]`` and ``[0.0375, 0.0385]``, and the 1.7 mm top
   coil-to-plate z interval ``[0.1233, 0.125]``. Do NOT override
   ``[0.025, 0.0267]`` as one interval because it is not elementary (the pole
   bottom sits at ``z = 0.0266``): the bottom 1.7 mm coil-to-plate gap is already
   subdivided by the clearance override ``[0.025, 0.0266]`` plus the 0.1 mm
   pole-to-coil band ``[0.0266, 0.0267]``.
4. ``analyse``: inspect saved JSON record lists without running Docker.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import magwave.engines.elmer.force as elmer_force  # noqa: E402
from magwave.cases import Case  # noqa: E402
from magwave.engines.base import EngineError  # noqa: E402
from magwave.engines.elmer.engine import (  # noqa: E402
    E_ELMER_UNAVAILABLE,
    ElmerEngine,
)
from magwave.engines.elmer.force import BoxBounds, pole_force_box  # noqa: E402
from magwave.engines.elmer.runtime import (  # noqa: E402
    DEFAULT_IMAGE,
    ElmerUnavailableError,
    _one_line,
    ensure_docker_image,
)

TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
CLEARANCE_LO = 0.025
CLEARANCE_HI = 0.0266
POLE_AXIAL_LO = 0.0267
POLE_AXIAL_HI = 0.1233
POLE_AXIAL_SPAN_M = POLE_AXIAL_HI - POLE_AXIAL_LO
POLE_Z_SIZE_M = 0.006
COIL_LEG_NEG: tuple[float, float] = (-0.0385, -0.0375)
COIL_LEG_POS: tuple[float, float] = (0.0375, 0.0385)
COIL_PLATE_TOP: tuple[float, float] = (0.1233, 0.125)

MEASURED_POLE_BZ = -1.75
MEASURED_FZ_MAG = 54.4
FORCE_GATE_TOL = 0.05

DEFAULT_SIDE_CELL_MM = 1.75
DEFAULT_GAP_LAYERS = 3
DEFAULT_FORCE_SAMPLES: tuple[int, int] = (9, 5)


def parse_samples(raw: str) -> tuple[int, int]:
    """Parse ``'N0,N1'`` into a 2-tuple of integers ``>= 3``."""
    parts = [part.strip() for part in str(raw).split(",")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise argparse.ArgumentTypeError(f"samples must be 'N0,N1' with integers >= 3, got {raw!r}")
    try:
        n0 = int(parts[0])
        n1 = int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"samples must be 'N0,N1' with integers >= 3, got {raw!r}"
        ) from exc
    if n0 < 3 or n1 < 3:
        raise argparse.ArgumentTypeError(f"samples must each be >= 3, got {(n0, n1)!r}")
    return (n0, n1)


def parse_sweep(raw: str | None) -> tuple[tuple[int, int], ...]:
    """Parse semicolon-separated ``'N0,N1'`` pairs into a deduplicated tuple."""
    if raw is None:
        return ()
    text = str(raw).strip()
    if not text:
        return ()

    parsed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for part in text.split(";"):
        pair = parse_samples(part)
        if pair in seen:
            raise argparse.ArgumentTypeError(f"duplicate sweep setting {pair!r} in {raw!r}")
        seen.add(pair)
        parsed.append(pair)
    return tuple(parsed)


def _positive_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and > 0, got {raw!r}")
    return val


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {raw!r}")
    return val


def _non_negative_int(raw: str) -> int:
    val = int(raw)
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be an integer >= 0, got {raw!r}")
    return val


def build_resolved_case(base_case: Case, side_cell_mm: float = DEFAULT_SIDE_CELL_MM) -> Case:
    """Return a copy of ``base_case`` with only the pole x/y element sizes updated."""
    if base_case.assembly is None:
        raise ValueError(f"{base_case.name}: expected an assembly case")
    if not math.isfinite(float(side_cell_mm)) or float(side_cell_mm) <= 0.0:
        raise ValueError(f"side_cell_mm must be finite and > 0, got {side_cell_mm!r}")
    side_m = float(side_cell_mm) / 1000.0
    updated_regions = tuple(
        replace(reg, element_size=(side_m, side_m, POLE_Z_SIZE_M)) if reg.name == "pole" else reg
        for reg in base_case.assembly.regions
    )
    return replace(base_case, assembly=replace(base_case.assembly, regions=updated_regions))


def build_axial_overrides(
    gap_layers: int,
    axial_cells: int,
) -> tuple[tuple[int, float, float, int], ...]:
    """Return clearance and pole axial ``layer_overrides`` tuples."""
    if isinstance(gap_layers, bool) or not isinstance(gap_layers, int) or gap_layers < 1:
        raise ValueError(f"gap_layers must be an integer >= 1, got {gap_layers!r}")
    if isinstance(axial_cells, bool) or not isinstance(axial_cells, int) or axial_cells < 1:
        raise ValueError(f"axial_cells must be an integer >= 1, got {axial_cells!r}")
    return (
        (2, CLEARANCE_LO, CLEARANCE_HI, int(gap_layers)),
        (2, POLE_AXIAL_LO, POLE_AXIAL_HI, int(axial_cells)),
    )


def build_gap_overrides(
    gap_layers: int,
    coil_leg_layers: int = 0,
    coil_plate_layers: int = 0,
) -> tuple[tuple[int, float, float, int], ...]:
    """Return clearance and optional coil-leg / top coil-plate ``layer_overrides``."""
    if isinstance(gap_layers, bool) or not isinstance(gap_layers, int) or gap_layers < 1:
        raise ValueError(f"gap_layers must be an integer >= 1, got {gap_layers!r}")
    if (
        isinstance(coil_leg_layers, bool)
        or not isinstance(coil_leg_layers, int)
        or coil_leg_layers < 0
    ):
        raise ValueError(f"coil_leg_layers must be an integer >= 0, got {coil_leg_layers!r}")
    if (
        isinstance(coil_plate_layers, bool)
        or not isinstance(coil_plate_layers, int)
        or coil_plate_layers < 0
    ):
        raise ValueError(f"coil_plate_layers must be an integer >= 0, got {coil_plate_layers!r}")

    overrides: list[tuple[int, float, float, int]] = [
        (2, CLEARANCE_LO, CLEARANCE_HI, int(gap_layers)),
    ]
    if coil_leg_layers > 0:
        overrides.append((0, COIL_LEG_NEG[0], COIL_LEG_NEG[1], int(coil_leg_layers)))
        overrides.append((0, COIL_LEG_POS[0], COIL_LEG_POS[1], int(coil_leg_layers)))
    if coil_plate_layers > 0:
        overrides.append((2, COIL_PLATE_TOP[0], COIL_PLATE_TOP[1], int(coil_plate_layers)))
    return tuple(overrides)


def measure_mesh_stats(mesh_info: Mapping[str, Any]) -> dict[str, Any]:
    """Measure whole-mesh min/max cell sizes and pole axial spacing from ``axis_lines``."""
    axis_lines = mesh_info["axis_lines"]
    all_deltas: list[float] = []
    for axis_key in ("x", "y", "z"):
        coords = [float(val) for val in axis_lines[axis_key]]
        all_deltas.extend(coords[i + 1] - coords[i] for i in range(len(coords) - 1))
    if not all_deltas:
        raise RuntimeError("mesh_info['axis_lines'] produced no intervals")

    gz = [float(z) for z in axis_lines["z"]]
    tol = 1e-12
    pole_z = [z for z in gz if POLE_AXIAL_LO - tol <= z <= POLE_AXIAL_HI + tol]
    if (
        len(pole_z) < 2
        or abs(pole_z[0] - POLE_AXIAL_LO) > tol
        or abs(pole_z[-1] - POLE_AXIAL_HI) > tol
    ):
        raise RuntimeError(
            f"pole axial interval [{POLE_AXIAL_LO}, {POLE_AXIAL_HI}] not cleanly represented "
            f"in axis_lines['z']: {pole_z}"
        )
    pole_dz = [pole_z[i + 1] - pole_z[i] for i in range(len(pole_z) - 1)]

    return {
        "elements": int(mesh_info["elements"]),
        "nodes": int(mesh_info["nodes"]),
        "cell_size_min": float(min(all_deltas)),
        "cell_size_max": float(max(all_deltas)),
        "pole_axial_cells": len(pole_dz),
        "pole_axial_min_m": float(min(pole_dz)),
        "pole_axial_max_m": float(max(pole_dz)),
        "pole_axial_mean_m": float(sum(pole_dz) / len(pole_dz)),
    }


def inspect_mesh(case: Case, engine: ElmerEngine) -> dict[str, Any]:
    """Generate the assembly mesh in a temporary directory and return measured statistics."""
    with tempfile.TemporaryDirectory(prefix="magwave-team20-round3-") as tmp:
        mesh_info, _sif, _kind = engine._prepare_assembly(case, Path(tmp) / "mesh")
    return measure_mesh_stats(mesh_info)


def _make_engine(
    *,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
    layer_overrides: Sequence[tuple[int, float, float, int]] = (),
) -> ElmerEngine:
    return ElmerEngine(
        image=image,
        allow_pull=allow_pull,
        material_model="nonlinear",
        solve_timeout_s=7200,
        assembly_linear_tolerance=1.0e-3,
        assembly_linear_max_iterations=4000,
        max_iterations=40,
        nonlinear_tolerance=1.0e-5,
        assembly_layer_overrides=tuple(layer_overrides),
    )


def _append_record(out_path: Path, record: Mapping[str, Any]) -> None:
    if out_path.exists():
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"{out_path} must contain a JSON list of records")
        records = list(raw)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        records = []
    records.append(dict(record))
    out_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sweep_entry_from_report(samples_pair: tuple[int, int], force_rep: Any) -> dict[str, Any]:
    force_refined_z = (
        float(force_rep.force_refined_n[2])
        if hasattr(force_rep, "force_refined_n")
        else float(force_rep.force_refined_z)
    )
    return {
        "samples": [int(samples_pair[0]), int(samples_pair[1])],
        "force_z": float(force_rep.force_z),
        "force_n": [float(v) for v in force_rep.force_n],
        "force_refined_z": force_refined_z,
        "quadrature_rel_delta": float(force_rep.quadrature_rel_delta),
    }


def build_sweep_entries(
    evaluations: Mapping[tuple[int, int], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Normalise and sort sweep evaluations by ``n0 * n1`` then ``n0, n1``."""
    entries: list[dict[str, Any]] = []
    for pair, raw_entry in evaluations.items():
        raw_samples = raw_entry.get("samples", pair)
        n0, n1 = int(raw_samples[0]), int(raw_samples[1])
        entries.append(
            {
                "samples": [n0, n1],
                "force_z": float(raw_entry["force_z"]),
                "force_n": [float(v) for v in raw_entry["force_n"]],
                "force_refined_z": float(raw_entry["force_refined_z"]),
                "quadrature_rel_delta": float(raw_entry["quadrature_rel_delta"]),
            }
        )
    entries.sort(
        key=lambda item: (
            int(item["samples"][0]) * int(item["samples"][1]),
            int(item["samples"][0]),
            int(item["samples"][1]),
        )
    )
    return entries


@contextmanager
def _quadrature_sweep_patch(
    evaluations: dict[tuple[int, int], dict[str, Any]],
    sweep: Sequence[tuple[int, int]],
    primary: tuple[int, int] | None = None,
) -> Iterator[None]:
    """Temporarily wrap ``magwave.engines.elmer.force.box_force`` for same-solve sweeps."""
    real_box_force = elmer_force.box_force

    def _wrapped_box_force(
        axis_lines: Any,
        b_nodal: Any,
        box: BoxBounds,
        *,
        samples: tuple[int, int] = DEFAULT_FORCE_SAMPLES,
        mu_at: Any = None,
        refine: bool = True,
        **kwargs: Any,
    ) -> Any:
        requested = (int(samples[0]), int(samples[1]))
        ordered_settings: list[tuple[int, int]] = []
        for raw_pair in sweep:
            pair = (int(raw_pair[0]), int(raw_pair[1]))
            if pair not in ordered_settings:
                ordered_settings.append(pair)
        if primary is not None:
            prim = (int(primary[0]), int(primary[1]))
            if prim not in ordered_settings:
                ordered_settings.append(prim)
        if requested not in ordered_settings:
            ordered_settings.append(requested)

        requested_rep: Any = None
        for pair in ordered_settings:
            rep = real_box_force(
                axis_lines,
                b_nodal,
                box,
                samples=pair,
                mu_at=mu_at,
                refine=refine,
                **kwargs,
            )
            evaluations[pair] = _sweep_entry_from_report(pair, rep)
            if pair == requested:
                requested_rep = rep
        return requested_rep

    elmer_force.box_force = _wrapped_box_force
    try:
        yield
    finally:
        elmer_force.box_force = real_box_force


def run_with_force_sweep(
    engine: Any,
    case: Case,
    box: BoxBounds,
    samples: tuple[int, int],
    sweep: Sequence[tuple[int, int]] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run a single solve, optionally sweeping ``box_force`` across ``sweep`` settings."""
    sweep_pairs = tuple((int(pair[0]), int(pair[1])) for pair in sweep)
    if not sweep_pairs:
        _res, rep = engine.solve_with_report(
            case,
            force_box=box,
            force_samples=samples,
        )
        return rep, []

    evaluations: dict[tuple[int, int], dict[str, Any]] = {}
    with _quadrature_sweep_patch(evaluations, sweep_pairs, primary=samples):
        _res, rep = engine.solve_with_report(
            case,
            force_box=box,
            force_samples=samples,
        )
    return rep, build_sweep_entries(evaluations)


def _solve_and_extract(
    *,
    case: Case,
    engine: ElmerEngine,
    box: BoxBounds,
    samples: tuple[int, int],
    sweep: Sequence[tuple[int, int]] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    try:
        rep, sweep_entries = run_with_force_sweep(engine, case, box, samples, sweep)
    except EngineError as exc:
        if any(prob.code == E_ELMER_UNAVAILABLE for prob in exc.problems):
            msg = "; ".join(prob.message for prob in exc.problems)
            print(f"SKIP: {_one_line(msg)}")
            return {}, [], 3
        raise
    return rep, sweep_entries, 0


def _common_solve_fields(rep: Mapping[str, Any], box: BoxBounds) -> dict[str, Any]:
    pole_avg = next(item for item in rep["averages"] if item["name"] == "pole_mean_Bz")
    pole_mean_bz = float(pole_avg["value"])
    pole_mean_bz_rel_error = abs(pole_mean_bz - MEASURED_POLE_BZ) / abs(MEASURED_POLE_BZ)

    force_rep = rep["force"]
    force_z = float(force_rep["force_z"])
    force_faces = {str(face["name"]): float(face["force_n"][2]) for face in force_rep["faces"]}

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "elements": int(rep["elements"]),
        "nodes": int(rep["nodes"]),
        "wall_time_s": float(rep["wall_time_s"]),
        "iterations": int(rep["iterations"]),
        "final_relative_residual": float(rep["final_relative_residual"]),
        "converged": bool(rep["converged"]),
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_rel_error": pole_mean_bz_rel_error,
        "force_z": force_z,
        "force_refined_z": float(force_rep["force_refined_z"]),
        "quadrature_rel_delta": float(force_rep["quadrature_rel_delta"]),
        "force_faces": force_faces,
        "box": [list(pair) for pair in box],
        "surface_z": float(box[2][0]),
        "layer_overrides": [list(item) for item in rep.get("layer_overrides", [])],
        "image_digest": str(rep["image_digest"]),
        "solver_version": str(rep["solver_version"]),
    }


def format_record_block(record: Mapping[str, Any]) -> str:
    """Format a human-readable summary block for any round-3 study record."""
    study = str(record.get("study", "unknown"))
    tag = str(record["tag"])
    fz = float(record["force_z"])
    fz_err = abs(abs(fz) - MEASURED_FZ_MAG) / MEASURED_FZ_MAG

    lines = [f"=== TEAM 20 Round-3 Study [{study}]: {tag} ==="]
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
    if study == "axial":
        lines.append(
            f"  pole_axial              : requested={record.get('axial_cells')} "
            f"actual={record.get('pole_axial_cells')} "
            f"dz=[{float(record['pole_axial_min_m']) * 1000.0:.4f}, "
            f"{float(record['pole_axial_max_m']) * 1000.0:.4f}] mm "
            f"(mean {float(record['pole_axial_mean_m']) * 1000.0:.4f} mm)"
        )
    if study == "gaps":
        lines.append(
            f"  gap_overrides           : coil_leg_layers={int(record['coil_leg_layers'])} "
            f"coil_plate_layers={int(record['coil_plate_layers'])}"
        )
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
    lines.append(
        f"  pole_mean_Bz            : {float(record['pole_mean_bz']):+.6f} T "
        f"(rel_error vs {MEASURED_POLE_BZ:.2f} T: {float(record['pole_mean_bz_rel_error']):.4%})"
    )
    lines.append(
        f"  Fz                      : {fz:+.6f} N (|Fz| = {abs(fz):.6f} N, "
        f"err vs {MEASURED_FZ_MAG:.1f} N: {fz_err:.2%})"
    )

    quad_rel_delta = record.get("quadrature_rel_delta")
    force_refined_z = record.get("force_refined_z")
    if quad_rel_delta is not None and force_refined_z is not None:
        lines.append(
            f"  quadrature_check        : rel_delta={float(quad_rel_delta):.4%} "
            f"force_refined_z={float(force_refined_z):+.6f} N"
        )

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


def run_quadrature(
    *,
    samples: tuple[int, int],
    out_path: Path,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run one 3000 AT solve on the shipped mesh with ``force_samples=samples``."""
    try:
        ensure_docker_image(image, allow_pull=allow_pull)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    assert case.assembly is not None
    engine = _make_engine(image=image, allow_pull=allow_pull)
    box = pole_force_box(case.assembly)

    rep, _sweep_entries, status = _solve_and_extract(
        case=case,
        engine=engine,
        box=box,
        samples=samples,
    )
    if status != 0:
        return status

    record: dict[str, Any] = {
        "study": "quadrature",
        "tag": f"q{samples[0]}x{samples[1]}",
        "samples": [int(samples[0]), int(samples[1])],
        **_common_solve_fields(rep, box),
    }
    print(format_record_block(record))
    _append_record(out_path, record)
    return 0


def run_axial(
    *,
    tag: str,
    axial_cells: int,
    out_path: Path,
    side_cell_mm: float = DEFAULT_SIDE_CELL_MM,
    gap_layers: int = DEFAULT_GAP_LAYERS,
    samples: tuple[int, int] = DEFAULT_FORCE_SAMPLES,
    sweep: tuple[tuple[int, int], ...] = (),
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run one 3000 AT solve on the resolved-clearance mesh with pole axial override."""
    try:
        ensure_docker_image(image, allow_pull=allow_pull)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    base_case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    case = build_resolved_case(base_case, side_cell_mm=side_cell_mm)
    assert case.assembly is not None
    overrides = build_axial_overrides(gap_layers=gap_layers, axial_cells=axial_cells)
    engine = _make_engine(image=image, allow_pull=allow_pull, layer_overrides=overrides)
    box = pole_force_box(case.assembly)
    mesh_stats = inspect_mesh(case, engine)

    rep, sweep_entries, status = _solve_and_extract(
        case=case,
        engine=engine,
        box=box,
        samples=samples,
        sweep=sweep,
    )
    if status != 0:
        return status

    record: dict[str, Any] = {
        "study": "axial",
        "tag": tag,
        "axial_cells": int(axial_cells),
        "side_cell_m": float(side_cell_mm) / 1000.0,
        "gap_layers": int(gap_layers),
        "samples": [int(samples[0]), int(samples[1])],
        **_common_solve_fields(rep, box),
        "quadrature_sweep": sweep_entries,
        "pole_axial_cells": mesh_stats["pole_axial_cells"],
        "pole_axial_min_m": mesh_stats["pole_axial_min_m"],
        "pole_axial_max_m": mesh_stats["pole_axial_max_m"],
        "pole_axial_mean_m": mesh_stats["pole_axial_mean_m"],
        "cell_size_min": mesh_stats["cell_size_min"],
        "cell_size_max": mesh_stats["cell_size_max"],
    }
    print(format_record_block(record))
    _append_record(out_path, record)
    return 0


def run_gaps(
    *,
    tag: str,
    out_path: Path,
    side_cell_mm: float = DEFAULT_SIDE_CELL_MM,
    gap_layers: int = DEFAULT_GAP_LAYERS,
    coil_leg_layers: int = 0,
    coil_plate_layers: int = 0,
    samples: tuple[int, int] = DEFAULT_FORCE_SAMPLES,
    sweep: tuple[tuple[int, int], ...] = (),
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run one 3000 AT solve on the resolved-clearance mesh with optional air-gap overrides."""
    try:
        ensure_docker_image(image, allow_pull=allow_pull)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    base_case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    case = build_resolved_case(base_case, side_cell_mm=side_cell_mm)
    assert case.assembly is not None
    overrides = build_gap_overrides(
        gap_layers=gap_layers,
        coil_leg_layers=coil_leg_layers,
        coil_plate_layers=coil_plate_layers,
    )
    engine = _make_engine(image=image, allow_pull=allow_pull, layer_overrides=overrides)
    box = pole_force_box(case.assembly)
    mesh_stats = inspect_mesh(case, engine)

    rep, sweep_entries, status = _solve_and_extract(
        case=case,
        engine=engine,
        box=box,
        samples=samples,
        sweep=sweep,
    )
    if status != 0:
        return status

    record: dict[str, Any] = {
        "study": "gaps",
        "tag": tag,
        "side_cell_m": float(side_cell_mm) / 1000.0,
        "gap_layers": int(gap_layers),
        "coil_leg_layers": int(coil_leg_layers),
        "coil_plate_layers": int(coil_plate_layers),
        "samples": [int(samples[0]), int(samples[1])],
        **_common_solve_fields(rep, box),
        "quadrature_sweep": sweep_entries,
        "cell_size_min": mesh_stats["cell_size_min"],
        "cell_size_max": mesh_stats["cell_size_max"],
    }
    print(format_record_block(record))
    _append_record(out_path, record)
    return 0


def _richardson_estimate(
    *,
    label: str,
    f2: float,
    f3: float,
    ratio: float | None,
    r_h: float,
) -> tuple[dict[str, Any], list[str]]:
    lines: list[str] = [f"### {label} (r_h = {r_h:.6f})"]
    if not math.isfinite(r_h) or r_h <= 1.0:
        reason = f"{label}: refinement ratio r_h={r_h:.6f} <= 1.0"
        lines.append(f"  status: invalid ({reason})")
        return {"valid": False, "reason": reason}, lines
    if ratio is None or not math.isfinite(ratio) or ratio <= 1.0:
        reason = (
            f"{label}: convergence ratio (F1-F2)/(F2-F3) = "
            f"{'undef' if ratio is None else f'{ratio:.6f}'} <= 1.0 (not monotone contracting)"
        )
        lines.append(f"  status: invalid ({reason})")
        return {"valid": False, "reason": reason}, lines

    order_p = math.log(ratio) / math.log(r_h)
    denom = r_h**order_p - 1.0
    if not math.isfinite(order_p) or order_p <= 0.0 or denom <= 0.0:
        reason = f"{label}: non-positive Richardson order/denominator for p={order_p:.6f}"
        lines.append(f"  status: invalid ({reason})")
        return {"valid": False, "reason": reason}, lines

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
            (
                f"  finest_GCI_pct           : {gci * 100.0:.4f}%  "
                "(Roache safety factor 1.25 on the raw estimate)"
            ),
        ]
    )
    return {
        "valid": True,
        "p": order_p,
        "fz_extrap": fz_extrap,
        "rel_vs_measured": rel_vs_measured,
        "disc_err": disc_err,
        "gci": gci,
    }, lines


def analyse_quadrature(records: Sequence[Mapping[str, Any]]) -> str:
    """Analyse quadrature sweep records and report convergence against the 5 % gate."""
    if not records:
        return "QUADRATURE NOT CONVERGED: quadrature record list is empty"

    ordered = sorted(
        records,
        key=lambda rec: (
            int(rec["samples"][0]) * int(rec["samples"][1]),
            int(rec["samples"][0]),
            int(rec["samples"][1]),
        ),
    )

    lines = [
        "## Quadrature study",
        "| setting | samples/face | Fz (N) | |Fz| (N) | wall (s) | hexes | quad_rel_delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in ordered:
        n0, n1 = int(rec["samples"][0]), int(rec["samples"][1])
        fz = float(rec["force_z"])
        q_delta = rec.get("quadrature_rel_delta")
        q_str = f"{float(q_delta):.4%}" if q_delta is not None else "n/a"
        lines.append(
            f"| ({n0}, {n1}) | {n0 * n1} | {fz:+.6f} | {abs(fz):.6f} | "
            f"{float(rec['wall_time_s']):.2f} | {int(rec['elements'])} | {q_str} |"
        )

    if len(ordered) >= 2:
        lines.append("")
        lines.append("Successive relative differences (|F_curr - F_prev| / |F_curr|):")
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            p0, p1 = int(prev["samples"][0]), int(prev["samples"][1])
            c0, c1 = int(curr["samples"][0]), int(curr["samples"][1])
            f_prev = float(prev["force_z"])
            f_curr = float(curr["force_z"])
            rel_diff = abs(f_curr - f_prev) / max(abs(f_curr), 1e-30)
            lines.append(
                f"  ({p0}, {p1}) -> ({c0}, {c1}): dF = {f_curr - f_prev:+.6f} N ({rel_diff:.4%})"
            )

    rec_17x9 = next(
        (rec for rec in ordered if int(rec["samples"][0]) == 17 and int(rec["samples"][1]) == 9),
        None,
    )
    lines.append("")
    if rec_17x9 is None:
        lines.append("QUADRATURE NOT CONVERGED: (17, 9) setting is missing")
        return "\n".join(lines)

    finest = ordered[-1]
    finest_samples = (int(finest["samples"][0]), int(finest["samples"][1]))
    if finest_samples[0] * finest_samples[1] <= 17 * 9:
        lines.append("QUADRATURE NOT CONVERGED: no setting finer than (17, 9) is present")
        return "\n".join(lines)

    f_17x9 = float(rec_17x9["force_z"])
    f_finest = float(finest["force_z"])
    rel_17_to_finest = abs(f_finest - f_17x9) / max(abs(f_finest), 1e-30)
    lines.append(
        f"(17, 9) vs finest {finest_samples}: |F_finest - F_17x9| / |F_finest| = {rel_17_to_finest:.4%}"
    )
    if rel_17_to_finest < FORCE_GATE_TOL:
        lines.append(
            f"QUADRATURE CONVERGED: change {rel_17_to_finest:.4%} < {FORCE_GATE_TOL:.0%} gate"
        )
    else:
        lines.append(
            f"QUADRATURE NOT CONVERGED: change {rel_17_to_finest:.4%} >= {FORCE_GATE_TOL:.0%} gate"
        )
    return "\n".join(lines)


def _pole_axial_spacing_m(rec: Mapping[str, Any]) -> float:
    if rec.get("pole_axial_mean_m") is not None:
        return float(rec["pole_axial_mean_m"])
    if rec.get("pole_axial_cells") is not None:
        return POLE_AXIAL_SPAN_M / float(rec["pole_axial_cells"])
    return POLE_AXIAL_SPAN_M / float(rec["axial_cells"])


def select_record_force(
    record: Mapping[str, Any],
    samples: tuple[int, int] | None = None,
) -> tuple[float, float | None, bool]:
    """Return ``(force_z, quadrature_rel_delta, from_sweep)`` for ``record``."""
    if samples is not None:
        target = (int(samples[0]), int(samples[1]))
        for entry in record.get("quadrature_sweep") or ():
            entry_samples = entry.get("samples")
            if (
                isinstance(entry_samples, Sequence)
                and len(entry_samples) == 2
                and (int(entry_samples[0]), int(entry_samples[1])) == target
            ):
                q_delta = entry.get("quadrature_rel_delta")
                return (
                    float(entry["force_z"]),
                    None if q_delta is None else float(q_delta),
                    True,
                )

    q_delta = record.get("quadrature_rel_delta")
    return (
        float(record["force_z"]),
        None if q_delta is None else float(q_delta),
        False,
    )


def _sweep_selection_note(
    ordered: Sequence[Mapping[str, Any]],
    selected: Sequence[tuple[float, float | None, bool]],
    samples: tuple[int, int] | None,
) -> str | None:
    """Return a status note describing sweep vs primary ``force_z`` selection."""
    if samples is None:
        return None
    target = (int(samples[0]), int(samples[1]))
    sweep_hits = sum(1 for _fz, _qd, from_sweep in selected if from_sweep)
    if sweep_hits == len(ordered):
        return (
            f"Note: using quadrature_sweep values for samples=({target[0]}, {target[1]}) "
            f"for all {len(ordered)} rung(s)."
        )
    if sweep_hits > 0:
        fallback_tags = [
            str(rec["tag"])
            for rec, (_fz, _qd, from_sweep) in zip(ordered, selected, strict=True)
            if not from_sweep
        ]
        return (
            f"Note: using quadrature_sweep values for samples=({target[0]}, {target[1]}) "
            f"on {sweep_hits}/{len(ordered)} rung(s); falling back to primary force_z for: "
            f"{', '.join(fallback_tags)}."
        )
    return (
        f"Note: samples=({target[0]}, {target[1]}) not found in quadrature_sweep; "
        "falling back to primary force_z for all rungs."
    )


def analyse_axial(
    records: Sequence[Mapping[str, Any]],
    samples: tuple[int, int] | None = None,
) -> str:
    """Sort axial rungs coarsest-to-finest, compute Richardson estimate, and emit verdict."""
    if not records:
        return "VERDICT: NOT CLOSED (axial record list contains no records)"

    ordered = sorted(records, key=lambda rec: (-_pole_axial_spacing_m(rec), str(rec["tag"])))
    selected = [select_record_force(rec, samples) for rec in ordered]

    lines = ["## Pole axial refinement study"]
    note = _sweep_selection_note(ordered, selected, samples)
    if note is not None:
        lines.append(note)

    lines.extend(
        [
            (
                "| tag | axial cells | pole dz min-max (mm) | side (mm) | gap layers | "
                "hexes | nodes | wall (s) | Fz (N) | |Fz| (N) | err vs 54.4 N | quad_rel_delta |"
            ),
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rec, (fz, q_delta, _from_sweep) in zip(ordered, selected, strict=True):
        n_ax = int(rec.get("pole_axial_cells", rec["axial_cells"]))
        dz_mean = _pole_axial_spacing_m(rec)
        dz_min = float(rec.get("pole_axial_min_m", dz_mean)) * 1000.0
        dz_max = float(rec.get("pole_axial_max_m", dz_mean)) * 1000.0
        side_mm = float(rec["side_cell_m"]) * 1000.0
        gap_layers = int(rec["gap_layers"])
        err_meas = abs(abs(fz) - MEASURED_FZ_MAG) / MEASURED_FZ_MAG
        q_str = f"{float(q_delta):.4%}" if q_delta is not None else "n/a"
        lines.append(
            f"| {rec['tag']} | {n_ax} | {dz_min:.4f}-{dz_max:.4f} | {side_mm:.4f} | "
            f"{gap_layers} | {int(rec['elements'])} | {int(rec['nodes'])} | "
            f"{float(rec['wall_time_s']):.2f} | {fz:+.6f} | {abs(fz):.6f} | "
            f"{err_meas:.2%} | {q_str} |"
        )

    if any(rec.get("quadrature_sweep") for rec in ordered):
        lines.extend(
            [
                "",
                "### Available quadrature sweep per rung",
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

    if len(ordered) >= 2:
        lines.append("")
        lines.append("Successive differences (F_coarse - F_fine):")
        for (r_coarse, (f_coarse, _qc, _sc)), (r_fine, (f_fine, _qf, _sf)) in zip(
            zip(ordered, selected, strict=True),
            list(zip(ordered, selected, strict=True))[1:],
            strict=False,
        ):
            diff = f_coarse - f_fine
            lines.append(f"  {r_coarse['tag']} -> {r_fine['tag']}: dF = {diff:+.6f} N")

    if len(ordered) < 3:
        lines.append("")
        lines.append(
            f"VERDICT: NOT CLOSED (need at least 3 rungs for observed order and Richardson "
            f"extrapolation, found {len(ordered)})"
        )
        return "\n".join(lines)

    r1, r2, r3 = ordered[-3], ordered[-2], ordered[-1]
    f1, f2, f3 = selected[-3][0], selected[-2][0], selected[-1][0]
    d12 = f1 - f2
    d23 = f2 - f3

    lines.append("")
    if abs(d23) <= 1e-30:
        ratio: float | None = None
        lines.append(
            f"Convergence ratio (F1 - F2) / (F2 - F3) [{r1['tag']}, {r2['tag']}, {r3['tag']}]: "
            "undefined (F2 - F3 == 0)"
        )
    else:
        ratio = d12 / d23
        lines.append(
            f"Convergence ratio (F1 - F2) / (F2 - F3) [{r1['tag']}, {r2['tag']}, {r3['tag']}]: "
            f"{ratio:.6f}"
        )

    h1 = _pole_axial_spacing_m(r1)
    h2 = _pole_axial_spacing_m(r2)
    h3 = _pole_axial_spacing_m(r3)
    r_h_12 = h1 / h2
    r_h_23 = h2 / h3
    lines.append(f"Actual pole axial spacing ratios: h1/h2 = {r_h_12:.6f}, h2/h3 = {r_h_23:.6f}")

    lines.append("")
    est, est_lines = _richardson_estimate(
        label=f"Pole axial spacing ratio ({h2 * 1000.0:.4f} vs {h3 * 1000.0:.4f} mm)",
        f2=f2,
        f3=f3,
        ratio=ratio,
        r_h=r_h_23,
    )
    lines.extend(est_lines)

    lines.append("")
    if not est["valid"]:
        lines.append(f"VERDICT: NOT CLOSED ({est['reason']})")
    elif float(est["rel_vs_measured"]) > FORCE_GATE_TOL:
        lines.append(
            f"VERDICT: NOT CLOSED (|Fz_extrap - 54.4| / 54.4 = "
            f"{float(est['rel_vs_measured']):.4%} > {FORCE_GATE_TOL:.0%})"
        )
    else:
        lines.append(
            f"VERDICT: CLOSED (p = {float(est['p']):.4f}, "
            f"|Fz_extrap - 54.4| / 54.4 = {float(est['rel_vs_measured']):.4%} <= "
            f"{FORCE_GATE_TOL:.0%})"
        )
    return "\n".join(lines)


def analyse_gaps(
    records: Sequence[Mapping[str, Any]],
    samples: tuple[int, int] | None = None,
) -> str:
    """Sort air-gap refinement records baseline -> +coil-leg -> +coil-plate and report deltas."""
    if not records:
        return "GAPS STUDY: record list contains no records"

    ordered = sorted(
        records,
        key=lambda rec: (
            int(int(rec["coil_leg_layers"]) > 0) + int(int(rec["coil_plate_layers"]) > 0),
            int(int(rec["coil_plate_layers"]) > 0),
            int(rec["coil_leg_layers"]),
            int(rec["coil_plate_layers"]),
            str(rec["tag"]),
        ),
    )
    selected = [select_record_force(rec, samples) for rec in ordered]

    lines = ["## Remaining air-gap study"]
    note = _sweep_selection_note(ordered, selected, samples)
    if note is not None:
        lines.append(note)

    lines.extend(
        [
            (
                "| tag | coil-leg layers | coil-plate layers | hexes | wall (s) | "
                "Fz (N) | |Fz| (N) | err vs 54.4 N | quad_rel_delta | rel change vs prev |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    prev_fz: float | None = None
    prev_tag: str | None = None
    step_lines: list[str] = []
    for rec, (fz, q_delta, _from_sweep) in zip(ordered, selected, strict=True):
        cl = int(rec["coil_leg_layers"])
        cp = int(rec["coil_plate_layers"])
        err_meas = abs(abs(fz) - MEASURED_FZ_MAG) / MEASURED_FZ_MAG
        q_str = f"{float(q_delta):.4%}" if q_delta is not None else "n/a"
        if prev_fz is None or prev_tag is None:
            rel_str = "baseline"
        else:
            rel = (fz - prev_fz) / max(abs(prev_fz), 1e-30)
            rel_str = f"{rel:+.4%}"
            step_lines.append(
                f"  {prev_tag} -> {rec['tag']}: dF = {fz - prev_fz:+.6f} N ({rel:+.4%})"
            )
        prev_fz = fz
        prev_tag = str(rec["tag"])
        lines.append(
            f"| {rec['tag']} | {cl} | {cp} | {int(rec['elements'])} | "
            f"{float(rec['wall_time_s']):.2f} | {fz:+.6f} | {abs(fz):.6f} | "
            f"{err_meas:.2%} | {q_str} | {rel_str} |"
        )

    if step_lines:
        lines.append("")
        lines.append("Incremental changes:")
        lines.extend(step_lines)
    return "\n".join(lines)


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"record file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON list of records")
    return [dict(item) for item in raw]


def _filter_records_for_kind(
    records: Sequence[Mapping[str, Any]], kind: str
) -> list[Mapping[str, Any]]:
    if any("study" in rec for rec in records):
        return [rec for rec in records if rec.get("study") == kind]
    return list(records)


def run_analyse(
    *,
    kind: str,
    out_path: Path | None = None,
    quadrature_out: Path | None = None,
    axial_out: Path | None = None,
    gaps_out: Path | None = None,
    samples: tuple[int, int] | None = None,
) -> int:
    """Read saved round-3 JSON record list(s) and print the requested analysis."""
    kind_paths: dict[str, Path | None] = {
        "quadrature": quadrature_out or out_path,
        "axial": axial_out or out_path,
        "gaps": gaps_out or out_path,
    }
    kinds_to_run = ("quadrature", "axial", "gaps") if kind == "all" else (kind,)

    loaded: dict[Path, list[dict[str, Any]]] = {}
    sections: list[str] = []

    for k in kinds_to_run:
        target = kind_paths[k]
        if target is None:
            if kind == "all":
                continue
            print(f"ERROR: provide --out or --{k}-out for --kind {k}", file=sys.stderr)
            return 1
        if target not in loaded:
            try:
                loaded[target] = _load_records(target)
            except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
        recs = _filter_records_for_kind(loaded[target], k)
        if kind == "all" and out_path is not None and target == out_path and not recs:
            continue
        if k == "quadrature":
            sections.append(analyse_quadrature(recs))
        elif k == "axial":
            sections.append(analyse_axial(recs, samples=samples))
        else:
            sections.append(analyse_gaps(recs, samples=samples))

    if not sections:
        if out_path is None and not any(kind_paths.values()):
            print(
                "ERROR: provide --out or at least one of --quadrature-out/--axial-out/--gaps-out",
                file=sys.stderr,
            )
            return 1
        print("No matching records found for the requested study kind(s).")
        return 0

    print("\n\n".join(sections))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for round-3 TEAM 20 force studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_quad = subparsers.add_parser(
        "quadrature",
        help="run one 3000 AT solve on the shipped mesh at a given face-sample density",
    )
    p_quad.add_argument("--samples", required=True, type=parse_samples, help="face samples 'N0,N1'")
    p_quad.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_quad.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_quad.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_axial = subparsers.add_parser(
        "axial",
        help="run one 3000 AT solve with pole axial cell count overridden on [0.0267, 0.1233]",
    )
    p_axial.add_argument("--tag", required=True, help="rung tag (e.g. ax17, ax33, ax65)")
    p_axial.add_argument(
        "--axial-cells",
        required=True,
        type=_positive_int,
        help="axial cell count on [0.0267, 0.1233]",
    )
    p_axial.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_axial.add_argument(
        "--side-cell-mm",
        type=_positive_float,
        default=DEFAULT_SIDE_CELL_MM,
        help=f"pole x/y element size in mm (default {DEFAULT_SIDE_CELL_MM})",
    )
    p_axial.add_argument(
        "--gap-layers",
        type=_positive_int,
        default=DEFAULT_GAP_LAYERS,
        help=f"clearance layers across [0.025, 0.0266] (default {DEFAULT_GAP_LAYERS})",
    )
    p_axial.add_argument(
        "--samples",
        type=parse_samples,
        default=DEFAULT_FORCE_SAMPLES,
        help="face samples 'N0,N1' (default 9,5)",
    )
    p_axial.add_argument(
        "--sweep",
        type=parse_sweep,
        default=None,
        help="semicolon-separated quadrature sweep settings 'N0,N1;...' evaluated on the same solve",
    )
    p_axial.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_axial.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_gaps = subparsers.add_parser(
        "gaps",
        help="run one 3000 AT solve with optional coil-leg and top coil-plate gap overrides",
    )
    p_gaps.add_argument("--tag", required=True, help="rung tag (e.g. base, leg3, plate3, both3)")
    p_gaps.add_argument("--out", required=True, type=Path, help="path to JSON record list")
    p_gaps.add_argument(
        "--side-cell-mm",
        type=_positive_float,
        default=DEFAULT_SIDE_CELL_MM,
        help=f"pole x/y element size in mm (default {DEFAULT_SIDE_CELL_MM})",
    )
    p_gaps.add_argument(
        "--gap-layers",
        type=_positive_int,
        default=DEFAULT_GAP_LAYERS,
        help=f"clearance layers across [0.025, 0.0266] (default {DEFAULT_GAP_LAYERS})",
    )
    p_gaps.add_argument(
        "--coil-leg-layers",
        type=_non_negative_int,
        default=0,
        help="cell layers across each 1 mm coil-to-leg x gap (0 adds no override)",
    )
    p_gaps.add_argument(
        "--coil-plate-layers",
        type=_non_negative_int,
        default=0,
        help="cell layers across the 1.7 mm top coil-to-plate z gap [0.1233, 0.125] (0 adds none)",
    )
    p_gaps.add_argument(
        "--samples",
        type=parse_samples,
        default=DEFAULT_FORCE_SAMPLES,
        help="face samples 'N0,N1' (default 9,5)",
    )
    p_gaps.add_argument(
        "--sweep",
        type=parse_sweep,
        default=None,
        help="semicolon-separated quadrature sweep settings 'N0,N1;...' evaluated on the same solve",
    )
    p_gaps.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image ({DEFAULT_IMAGE})")
    p_gaps.add_argument("--allow-pull", action="store_true", help="allow pulling Docker image")

    p_analyse = subparsers.add_parser(
        "analyse",
        help="analyse saved JSON record list(s) without running Docker",
    )
    p_analyse.add_argument(
        "--kind",
        required=True,
        choices=("quadrature", "axial", "gaps", "all"),
        help="study kind to analyse",
    )
    p_analyse.add_argument("--out", type=Path, default=None, help="JSON record list path")
    p_analyse.add_argument(
        "--quadrature-out", type=Path, default=None, help="JSON record list for quadrature"
    )
    p_analyse.add_argument(
        "--axial-out", type=Path, default=None, help="JSON record list for axial"
    )
    p_analyse.add_argument("--gaps-out", type=Path, default=None, help="JSON record list for gaps")
    p_analyse.add_argument(
        "--samples",
        type=parse_samples,
        default=None,
        help="select matching quadrature_sweep setting 'N0,N1' when analysing axial or gaps records",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the round-3 TEAM 20 force study runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "quadrature":
        return run_quadrature(
            samples=args.samples,
            out_path=args.out,
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "axial":
        return run_axial(
            tag=args.tag,
            axial_cells=args.axial_cells,
            out_path=args.out,
            side_cell_mm=args.side_cell_mm,
            gap_layers=args.gap_layers,
            samples=args.samples,
            sweep=args.sweep or (),
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "gaps":
        return run_gaps(
            tag=args.tag,
            out_path=args.out,
            side_cell_mm=args.side_cell_mm,
            gap_layers=args.gap_layers,
            coil_leg_layers=args.coil_leg_layers,
            coil_plate_layers=args.coil_plate_layers,
            samples=args.samples,
            sweep=args.sweep or (),
            image=args.image,
            allow_pull=args.allow_pull,
        )
    if args.command == "analyse":
        return run_analyse(
            kind=args.kind,
            out_path=args.out,
            quadrature_out=args.quadrature_out,
            axial_out=args.axial_out,
            gaps_out=args.gaps_out,
            samples=args.samples,
        )
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
