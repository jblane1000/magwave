#!/usr/bin/env python3
"""M7 Phase B3b round-2 TEAM 20 force convergence ladder runner and analyser."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
CLEARANCE_MM = 1.6
POLE_Z_SIZE_M = 0.006
MEASURED_POLE_BZ = -1.75
MEASURED_FZ_MAG = 54.4
DEFAULT_FORCE_SAMPLES: tuple[int, int] = (9, 5)


def build_ladder_case(base_case: Case, side_cell_mm: float) -> Case:
    """Return a copy of ``base_case`` with only the pole x/y element sizes updated."""
    if base_case.assembly is None:
        raise ValueError(f"{base_case.name}: expected an assembly case")
    side_m = float(side_cell_mm) / 1000.0
    updated_regions = tuple(
        replace(reg, element_size=(side_m, side_m, POLE_Z_SIZE_M)) if reg.name == "pole" else reg
        for reg in base_case.assembly.regions
    )
    return replace(base_case, assembly=replace(base_case.assembly, regions=updated_regions))


def inspect_clearance_mesh(
    case: Case,
    engine: ElmerEngine,
    box: BoxBounds,
) -> tuple[int, float, float]:
    """Build the mesh in a temporary directory and return gap layers and surface/cell centres."""
    with tempfile.TemporaryDirectory(prefix="magwave-team20-inspect-") as tmp:
        mesh_info, _sif, _kind = engine._prepare_assembly(case, Path(tmp) / "mesh")
    gz = mesh_info["axis_lines"]["z"]
    gap_z = [float(z) for z in gz if CLEARANCE_LO - 1e-12 <= float(z) <= CLEARANCE_HI + 1e-12]
    if len(gap_z) < 2:
        raise RuntimeError(
            f"clearance interval [{CLEARANCE_LO}, {CLEARANCE_HI}] produced insufficient z lines: {gap_z}"
        )
    clearance_layers = len(gap_z) - 1
    mid_idx = clearance_layers // 2
    middle_layer_centre = 0.5 * (gap_z[mid_idx] + gap_z[mid_idx + 1])
    surface_z = float(box[2][0])
    return clearance_layers, surface_z, middle_layer_centre


def _format_rung_block(record: Mapping[str, Any]) -> str:
    side_mm = float(record["side_cell_m"]) * 1000.0
    quad_rel_delta = record.get("quadrature_rel_delta")
    force_refined_z = record.get("force_refined_z")
    if quad_rel_delta is not None and force_refined_z is not None:
        quad_line = (
            f"  quadrature              : (9,5) -> (17,9) rel_delta = {float(quad_rel_delta):.4%}  "
            f"force_refined_z = {float(force_refined_z):+.4f} N"
        )
    else:
        quad_line = "  quadrature              : n/a"

    lines = [
        f"=== TEAM 20 Force Ladder Rung: {record['tag']} ===",
        f"  side_cell_mm            : {side_mm:.6g} mm ({record['side_cell_m']:.6g} m)",
        f"  gap_layers_requested    : {record['gap_layers']}",
        f"  clearance_layers_actual : {record['clearance_layers']}",
        (
            f"  surface_z / mid_centre  : {record['surface_z']:.6f} m "
            f"(middle clearance cell centre: {record['middle_layer_centre']:.6f} m)"
        ),
        f"  mesh                    : {record['elements']} hexes, {record['nodes']} nodes",
        f"  wall_time_s             : {record['wall_time_s']:.2f} s",
        (
            f"  convergence             : converged={record['converged']} "
            f"iterations={record['iterations']} "
            f"final_relative_residual={record['final_relative_residual']:.3e}"
        ),
        (
            f"  pole_mean_Bz            : {record['pole_mean_bz']:+.6f} T "
            f"(rel_error vs {MEASURED_POLE_BZ:.2f} T: {record['pole_mean_bz_rel_error']:.4%})"
        ),
        f"  Fz                      : {record['force_z']:+.6f} N (|Fz| = {abs(record['force_z']):.6f} N)",
        quad_line,
        "  force_faces_Fz          :",
    ]
    for face_name, fz_val in record["force_faces"].items():
        lines.append(f"    {face_name:<6s} = {fz_val:+.6f} N")
    return "\n".join(lines)


def _append_record(out_path: Path, record: Mapping[str, Any]) -> None:
    if out_path.exists():
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"{out_path} must contain a JSON list of rung records")
        records = list(raw)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        records = []
    records.append(dict(record))
    out_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_rung(
    *,
    tag: str,
    side_cell_mm: float,
    gap_layers: int,
    out_path: Path,
    image: str = DEFAULT_IMAGE,
    allow_pull: bool = False,
) -> int:
    """Run one TEAM 20 force ladder rung in Docker, print summary, and append JSON record."""
    try:
        ensure_docker_image(image, allow_pull=allow_pull)
    except ElmerUnavailableError as exc:
        print(f"SKIP: {_one_line(str(exc))}")
        return 3

    base_case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    case = build_ladder_case(base_case, side_cell_mm)
    assert case.assembly is not None

    engine = ElmerEngine(
        image=image,
        allow_pull=allow_pull,
        material_model="nonlinear",
        solve_timeout_s=7200,
        assembly_linear_tolerance=1.0e-3,
        assembly_linear_max_iterations=4000,
        max_iterations=40,
        nonlinear_tolerance=1.0e-5,
        assembly_layer_overrides=((2, CLEARANCE_LO, CLEARANCE_HI, gap_layers),),
    )
    box = pole_force_box(case.assembly)
    clearance_layers, surface_z, middle_layer_centre = inspect_clearance_mesh(case, engine, box)

    try:
        _res, rep = engine.solve_with_report(
            case,
            force_box=box,
            force_samples=DEFAULT_FORCE_SAMPLES,
        )
    except EngineError as exc:
        if any(prob.code == E_ELMER_UNAVAILABLE for prob in exc.problems):
            msg = "; ".join(prob.message for prob in exc.problems)
            print(f"SKIP: {_one_line(msg)}")
            return 3
        raise

    pole_avg = next(item for item in rep["averages"] if item["name"] == "pole_mean_Bz")
    pole_mean_bz = float(pole_avg["value"])
    pole_mean_bz_rel_error = abs(pole_mean_bz - MEASURED_POLE_BZ) / abs(MEASURED_POLE_BZ)

    force_rep = rep["force"]
    force_z = float(force_rep["force_z"])
    force_faces = {str(face["name"]): float(face["force_n"][2]) for face in force_rep["faces"]}

    record: dict[str, Any] = {
        "tag": tag,
        "timestamp": datetime.now(UTC).isoformat(),
        "side_cell_m": float(side_cell_mm) / 1000.0,
        "gap_layers": int(gap_layers),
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
        "clearance_layers": int(clearance_layers),
        "surface_z": surface_z,
        "middle_layer_centre": middle_layer_centre,
        "image_digest": str(rep["image_digest"]),
        "solver_version": str(rep["solver_version"]),
    }

    print(_format_rung_block(record))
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
    if r_h <= 1.0:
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
    if not math.isfinite(order_p) or denom <= 0.0:
        reason = f"{label}: non-positive Richardson denominator for p={order_p:.6f}"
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


def analyse_ladder(records: Sequence[Mapping[str, Any]]) -> str:
    """Sort ladder records coarsest-first, compute Richardson estimates, and emit verdict."""
    if not records:
        return "NOT CONVERGED: ladder contains no records"

    ordered = sorted(
        records,
        key=lambda rec: (
            -float(rec["side_cell_m"]),
            int(rec.get("clearance_layers", rec["gap_layers"])),
        ),
    )

    lines: list[str] = [
        "| tag | side cell (mm) | gap layers | hexes | wall (s) | Fz (N) | |Fz| (N) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in ordered:
        side_mm = float(rec["side_cell_m"]) * 1000.0
        n_gap = int(rec.get("clearance_layers", rec["gap_layers"]))
        fz = float(rec["force_z"])
        lines.append(
            f"| {rec['tag']} | {side_mm:.4f} | {n_gap} | {int(rec['elements'])} | "
            f"{float(rec['wall_time_s']):.2f} | {fz:+.6f} | {abs(fz):.6f} |"
        )

    if len(ordered) < 2:
        lines.append("")
        lines.append(
            f"NOT CONVERGED: need at least 3 rungs for observed order and Richardson extrapolation "
            f"(found {len(ordered)})"
        )
        return "\n".join(lines)

    lines.append("")
    lines.append("Successive differences (F_coarse - F_fine):")
    diffs: list[float] = []
    for r_coarse, r_fine in zip(ordered, ordered[1:], strict=False):
        diff = float(r_coarse["force_z"]) - float(r_fine["force_z"])
        diffs.append(diff)
        lines.append(f"  {r_coarse['tag']} -> {r_fine['tag']}: dF = {diff:+.6f} N")

    if len(ordered) < 3:
        lines.append("")
        lines.append(
            f"NOT CONVERGED: need at least 3 rungs for observed order and Richardson extrapolation "
            f"(found {len(ordered)})"
        )
        return "\n".join(lines)

    r1, r2, r3 = ordered[-3], ordered[-2], ordered[-1]
    f1 = float(r1["force_z"])
    f2 = float(r2["force_z"])
    f3 = float(r3["force_z"])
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

    n_gap_2 = int(r2.get("clearance_layers", r2["gap_layers"]))
    n_gap_3 = int(r3.get("clearance_layers", r3["gap_layers"]))
    h_gap_2 = CLEARANCE_MM / float(n_gap_2)
    h_gap_3 = CLEARANCE_MM / float(n_gap_3)
    r_h_gap = h_gap_2 / h_gap_3
    r_h_side = float(r2["side_cell_m"]) / float(r3["side_cell_m"])

    lines.append("")
    est_gap, gap_lines = _richardson_estimate(
        label=f"Gap-layer thickness ratio (1.6/{n_gap_2} vs 1.6/{n_gap_3} mm)",
        f2=f2,
        f3=f3,
        ratio=ratio,
        r_h=r_h_gap,
    )
    lines.extend(gap_lines)

    lines.append("")
    est_side, side_lines = _richardson_estimate(
        label=(
            f"Side-cell ratio ({float(r2['side_cell_m']) * 1000.0:.4f} vs "
            f"{float(r3['side_cell_m']) * 1000.0:.4f} mm)"
        ),
        f2=f2,
        f3=f3,
        ratio=ratio,
        r_h=r_h_side,
    )
    lines.extend(side_lines)

    reasons: list[str] = []
    if not est_gap["valid"]:
        reasons.append(str(est_gap["reason"]))
    if not est_side["valid"]:
        reasons.append(str(est_side["reason"]))

    if est_gap["valid"] and est_side["valid"]:
        p_gap = float(est_gap["p"])
        p_side = float(est_side["p"])
        err_gap = float(est_gap["disc_err"])
        err_side = float(est_side["disc_err"])
        gci_gap = float(est_gap["gci"])
        gci_side = float(est_side["gci"])
        p_diff_rel = abs(p_gap - p_side) / max(abs(p_gap), abs(p_side))
        if gci_gap > 0.05:
            reasons.append(
                f"gap-ratio GCI {gci_gap * 100.0:.2f}% (raw {err_gap * 100.0:.2f}%) > 5%"
            )
        if gci_side > 0.05:
            reasons.append(
                f"side-ratio GCI {gci_side * 100.0:.2f}% (raw {err_side * 100.0:.2f}%) > 5%"
            )
        if p_diff_rel > 0.20:
            reasons.append(
                f"observed orders disagree by {p_diff_rel * 100.0:.2f}% > 20% "
                f"(p_gap={p_gap:.4f}, p_side={p_side:.4f})"
            )

    lines.append("")
    lines.append("gate: GCI (raw x 1.25) governs; observed orders must agree within 20%")
    if not reasons:
        lines.append("CONVERGED")
    else:
        lines.append(f"NOT CONVERGED: {'; '.join(reasons)}")
    return "\n".join(lines)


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analyse",
        action="store_true",
        help="analyse existing ladder JSON records without running Docker solves",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="path to ladder JSON record list",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="rung tag (e.g. r1, r2, r3); required when running a solve",
    )
    parser.add_argument(
        "--side-cell-mm",
        type=_positive_float,
        default=None,
        help="pole x/y element size in mm; required when running a solve",
    )
    parser.add_argument(
        "--gap-layers",
        type=_positive_int,
        default=None,
        help="number of z cell layers across the 1.6 mm clearance; required when running a solve",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Docker image (default {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--allow-pull",
        action="store_true",
        help="allow pulling the Docker image if absent locally",
    )
    args = parser.parse_args(argv)

    if args.analyse:
        if not args.out.exists():
            print(f"ERROR: ladder file not found: {args.out}", file=sys.stderr)
            return 1
        records = json.loads(args.out.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            print(f"ERROR: {args.out} must contain a JSON list", file=sys.stderr)
            return 1
        print(analyse_ladder(records))
        return 0

    missing = [
        flag
        for flag, val in (
            ("--tag", args.tag),
            ("--side-cell-mm", args.side_cell_mm),
            ("--gap-layers", args.gap_layers),
        )
        if val is None
    ]
    if missing:
        parser.error(
            f"the following arguments are required unless --analyse is set: {', '.join(missing)}"
        )

    return run_rung(
        tag=args.tag,
        side_cell_mm=args.side_cell_mm,
        gap_layers=args.gap_layers,
        out_path=args.out,
        image=args.image,
        allow_pull=args.allow_pull,
    )


if __name__ == "__main__":
    raise SystemExit(main())
