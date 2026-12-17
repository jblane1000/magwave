"""Command-line entry point (PRD FR-060).

Implemented:

* ``magwave bench [--engine magpylib] [--json PATH]`` — runs the benchmark corpus headless
  and exits 1 if any case fails. Without ``--engine`` the closed-form checks in
  ``benchmarks/checks.py`` produce the numbers; with ``--engine magpylib`` the same cases,
  expected values and tolerances are evaluated through the Tier 0 engine, and cases the
  engine cannot model are reported as ``SKIP: <CODE>: <reason>``.
* ``magwave validate CASE.json [--json PATH]`` — checks JSON syntax, ``magwave.case/2``
  schema, units/frame declarations, components, probes, expected values, tolerance gate,
  manifest roles, and mesh spec structurally only (no engine is checked; use
  ``magwave run CASE.json --engine ID --dry-run`` to pre-flight against an engine). Reports
  every defect found on stderr and exits 0 when valid or 1 when invalid.
* ``magwave run CASE.json [--engine magpylib|fem2d|elmer] [--element-size METRES] [--results-dir DIR] [--dry-run]`` —
  loads and validates the case, evaluates the case's own probes, writes the FR-002
  ``.results.json`` and ``.results.csv`` artefacts beside the case (or in ``DIR``), and
  prints a short human summary to stdout. With ``--dry-run``, checks whether the selected
  engine will accept the case without solving or writing artefacts. Exit 0 on success (or
  dry-run accepted), 1 when the case fails to load or validate, 2 when the engine refuses
  the case.
* ``magwave export CASE.json (--points SPEC | --grid SPEC) [--out PATH|-] [--format csv|json]`` —
  samples ``B`` on the requested points or grid with Tier 0 and writes CSV or JSON to
  ``PATH`` (or stdout by default / ``--out -``). Exit 0 on success, 1 on load/output-path
  error, 2 when the engine refuses the case.
* ``magwave solve CASE.json [--engine magpylib|fem2d|elmer] [--element-size METRES] ...`` —
  samples B on a grid/points with Tier 0 (FR-050), or evaluates the case probes with Tier 1
  ``fem2d`` or Tier 2 ``elmer``. Exit 2 on a malformed case or one the engine cannot model.
* ``magwave report CASE.json [--engine magpylib|fem2d|elmer] [--element-size METRES] [--out PATH|-] [--figures DIR]`` —
  evaluates a case and writes a deterministic Markdown report with provenance, probe table,
  corpus comparison, optional sidecar PNG figures, and a final JSON block (FR-053). Exit 1 if
  the case fails to load or the engine refuses it; exit 2 if ``--figures`` is requested on an
  engine without a point sampler.
* ``magwave converge CASE.json [--engine fem2d] [--sizes H1,H2,...] [--element-size METRES]`` —
  runs a mesh-refinement ladder on ``fem2d`` and reports observed order and Richardson error.
* ``magwave gui [CASE.json]`` — opens the optional PySide6 + PyVista desktop UI with an
  optional case JSON file (FR-061). Exit 1 with install instructions if the ``gui`` extra
  is not installed.
* ``magwave import PATH [--json MANIFEST.json] [--role INDEX=ROLE ...]`` — imports a STEP,
  IGES, or mesh file into a manifest, optionally assigns body roles, and exits 1 if any
  body remains unassigned or if any ``skipped_body`` defect occurred (FR-010/011/013).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import __version__

ENGINES = ("magpylib", "fem2d", "elmer")
FORMATS = ("csv", "json")
SAMPLES_SCHEMA = "magwave.samples/1"
#: Grid end points are inclusive when within this distance (metres) of the last step.
GRID_INCLUSIVE_TOL = 1e-12
E_OUTPUT_PATH = "E_OUTPUT_PATH"


class _OutputPathError(OSError):
    """Refusal for an unwritable or missing-directory ``--json`` output path."""

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"{E_OUTPUT_PATH}: {path}: {reason}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="magwave",
        description="MagWave magnetic field simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes:\n"
            "  validate: 0 valid, 1 invalid or unreadable case/output path\n"
            "  run:      0 success, 1 case fails to load or validate, 2 engine refuses the case\n"
            "            (with --dry-run: 0 engine would accept and nothing was solved, "
            "2 engine refuses the case)\n"
            "  export:   0 success, 1 case fails to load or --out cannot be opened, "
            "2 engine refuses the case"
        ),
    )
    parser.add_argument("--version", action="version", version=f"magwave {__version__}")
    parser.add_argument(
        "command",
        nargs="?",
        help="command to run (bench, validate, run, export, solve, report, converge, gui, import)",
    )
    parser.add_argument(
        "case",
        nargs="?",
        default=None,
        help="validate/run/export/solve/report/converge/gui/import: path to a case JSON or CAD file",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help=(
            "bench/validate/converge/import: write the results, validation report, or manifest "
            "as JSON to PATH"
        ),
    )
    parser.add_argument(
        "--role",
        action="append",
        metavar="INDEX=ROLE",
        default=[],
        help="import: assign body role by index or name (repeatable)",
    )
    parser.add_argument(
        "--defeature-below",
        metavar="MM",
        type=float,
        default=None,
        help="import: remove features smaller than MM (STEP/IGES only)",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default=None,
        help=(
            "bench/run/solve/report/converge: evaluate with this engine "
            "(default: magpylib, fem2d for converge)"
        ),
    )
    parser.add_argument(
        "--element-size",
        metavar="METRES",
        default=None,
        help="run/solve/report/converge --engine fem2d: override mesh element size in metres",
    )
    parser.add_argument(
        "--sizes",
        metavar="H1,H2,...",
        default=None,
        help="converge: comma-separated strictly decreasing element sizes in metres (at least 2)",
    )
    parser.add_argument(
        "--report-accuracy",
        action="store_true",
        help="bench --engine: also measure and report relative error on accuracy-gated cases",
    )
    parser.add_argument(
        "--max-iterations",
        metavar="N",
        type=int,
        default=None,
        help="bench/run/solve/report/converge --engine fem2d|elmer: maximum nonlinear iterations",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        default=None,
        help="report/export: write output to PATH or '-' for stdout (default '-')",
    )
    parser.add_argument(
        "--figures",
        metavar="DIR",
        default=None,
        help="report: render offscreen field figure PNGs into DIR and link them in the report",
    )
    parser.add_argument(
        "--format",
        choices=FORMATS,
        default=None,
        help="solve/export: output format (default csv)",
    )
    parser.add_argument(
        "--grid",
        metavar="SPEC",
        default=None,
        help='solve/export: "xmin,xmax,xstep:ymin,ymax,ystep:zmin,zmax,zstep" in metres, max inclusive',
    )
    parser.add_argument(
        "--points",
        metavar="SPEC",
        default=None,
        help='solve/export: explicit points "x,y,z; x,y,z; ..." in metres',
    )
    parser.add_argument(
        "--results-dir",
        metavar="DIR",
        default=None,
        help=(
            "solve/run: existing directory for .results.json and .results.csv "
            "(default: case directory; the directory must already exist)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "run: check whether the selected engine would accept the case without solving "
            "or writing artefacts"
        ),
    )
    parser.add_argument(
        "--allow-cad-defects",
        action="store_true",
        help=(
            "run/solve/report/converge/export: run a case whose CAD import manifest records "
            "defects (stamps the defects into the results artefacts)"
        ),
    )
    return parser


# --------------------------------------------------------------------------------------
# bench & output path validation
# --------------------------------------------------------------------------------------
def _validate_json_output_path(raw_path: str) -> None:
    """Validate that ``raw_path`` is writable before any command performs work."""
    if not raw_path or not raw_path.strip():
        raise _OutputPathError(raw_path, "path is empty (not writable)")
    seps = (os.sep,) if os.altsep is None else (os.sep, os.altsep)
    target = Path(raw_path)
    if raw_path.endswith(seps) or target.name in ("", ".", ".."):
        raise _OutputPathError(raw_path, "path is a directory (not writable as a file)")
    try:
        is_link = target.is_symlink()
    except OSError as exc:
        raise _OutputPathError(raw_path, f"not writable ({exc.strerror or exc})") from exc
    effective = target.resolve(strict=False) if is_link else target
    parent = effective.parent

    try:
        parent_stat = os.stat(parent)
    except FileNotFoundError as exc:
        raise _OutputPathError(raw_path, f"missing directory ({parent})") from exc
    except NotADirectoryError as exc:
        raise _OutputPathError(raw_path, f"parent is not a directory ({parent})") from exc
    except PermissionError as exc:
        raise _OutputPathError(raw_path, f"directory is not writable ({parent})") from exc
    except OSError as exc:
        raise _OutputPathError(raw_path, f"not writable ({exc.strerror or exc})") from exc
    if not stat.S_ISDIR(parent_stat.st_mode):
        raise _OutputPathError(raw_path, f"parent is not a directory ({parent})")

    try:
        target_stat = os.stat(effective)
    except FileNotFoundError:
        if not os.access(parent, os.W_OK | os.X_OK):
            raise _OutputPathError(raw_path, f"directory is not writable ({parent})") from None
        return
    except PermissionError as exc:
        raise _OutputPathError(raw_path, "not writable (permission denied)") from exc
    except OSError as exc:
        raise _OutputPathError(raw_path, f"not writable ({exc.strerror or exc})") from exc

    if stat.S_ISDIR(target_stat.st_mode):
        raise _OutputPathError(raw_path, "path is a directory (not writable as a file)")
    if not os.access(effective, os.W_OK):
        raise _OutputPathError(raw_path, "file is not writable")
    if stat.S_ISREG(target_stat.st_mode):
        try:
            fd = os.open(effective, os.O_WRONLY)
        except OSError as exc:
            raise _OutputPathError(
                raw_path, f"file is not writable ({exc.strerror or exc})"
            ) from exc
        os.close(fd)


def _write_json_text(path: str, text: str) -> None:
    try:
        Path(path).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise _OutputPathError(path, f"not writable ({exc.strerror or exc})") from exc


def _write_json(path: str, payload: dict) -> None:
    _write_json_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _validate_results_paths(case_path: str, results_dir: str | None) -> None:
    """Validate that both solve results artefact paths are writable before solving."""
    from .results import results_paths

    if results_dir is not None and (not results_dir or not results_dir.strip()):
        raise _OutputPathError(results_dir, "path is empty (not writable)")
    json_path, csv_path = results_paths(case_path, results_dir)
    _validate_json_output_path(str(json_path))
    _validate_json_output_path(str(csv_path))


def _write_solve_results(
    case_path: str,
    case,
    capabilities,
    samples,
    results_dir: str | None,
    *,
    allow_cad_defects: bool = False,
    convergence=None,
) -> None:
    """Write ``.results.json`` and ``.results.csv`` and announce both paths on stderr."""
    from .results import results_paths, write_results

    try:
        json_path, csv_path = write_results(
            case_path,
            case,
            capabilities,
            samples,
            results_dir=results_dir,
            allow_cad_defects=allow_cad_defects,
            convergence=convergence,
        )
    except OSError as exc:
        target = results_dir if results_dir is not None else str(results_paths(case_path, None)[0])
        raise _OutputPathError(target, f"not writable ({exc.strerror or exc})") from exc
    print(json_path, file=sys.stderr)
    print(csv_path, file=sys.stderr)


def _run_bench(json_path: str | None) -> int:
    from .benchmarks import all_passed, format_table, load_corpus, results_payload, run_benchmarks

    results = run_benchmarks(load_corpus())
    print(format_table(results))
    passed = sum(1 for result in results if result.passed)
    print(f"{passed}/{len(results)} PASS")
    if json_path is not None:
        payload = results_payload(results)
        _write_json(json_path, payload)
    return 0 if all_passed(results) else 1


def _run_engine_bench(
    engine_name: str,
    json_path: str | None,
    *,
    report_accuracy: bool = False,
    max_iterations: int | None = None,
) -> int:
    from .benchmarks import (
        engine_all_passed,
        engine_results_payload,
        engine_summary,
        format_accuracy_table,
        format_engine_table,
        load_corpus,
        measure_engine_accuracy,
        run_engine_benchmarks,
    )

    engine = _make_engine(engine_name, max_iterations=max_iterations)
    cases = load_corpus()
    rows = run_engine_benchmarks(cases, engine)
    print(format_engine_table(rows))
    if len(rows) != len(cases):
        # The corpus carries one expected value per case; anything else is a dropped or
        # duplicated row and must not be summarised as if it were a clean run.
        print(
            f"magwave: engine bench produced {len(rows)} row(s) for {len(cases)} case(s)",
            file=sys.stderr,
        )
        return 1
    summary = engine_summary(rows)
    print(f"{summary['passed']}/{summary['cross_checked']} PASS")
    print(f"{summary['cross_checked']} cross-checked, {summary['skipped']} skipped")
    if json_path is not None:
        _write_json(json_path, engine_results_payload(rows, engine))
    if report_accuracy:
        acc_rows = measure_engine_accuracy(cases, engine)
        print()
        print(format_accuracy_table(acc_rows))
        worst = max((row.rel_err for row in acc_rows), default=0.0)
        certified = float(getattr(engine, "certified_accuracy", 1e-2))
        print(
            f"measured: {len(acc_rows)} case(s), worst rel.err {worst:.2e}, certified {certified:.2e}"
        )
        return 0 if (len(acc_rows) > 0 and all(row.within for row in acc_rows)) else 1
    return 0 if engine_all_passed(rows) else 1


def _make_engine(
    name: str,
    *,
    element_size: float | None = None,
    max_iterations: int | None = None,
    material_model: str = "linear",
):
    if name == "magpylib":
        from .engines.magpylib_engine import MagpylibEngine

        return MagpylibEngine()
    if name == "fem2d":
        from .fem2d.engine import Fem2dEngine

        kwargs: dict[str, object] = {"material_model": material_model}
        if element_size is not None:
            kwargs["element_size"] = element_size
        if max_iterations is not None:
            kwargs["max_iterations"] = max_iterations
        return Fem2dEngine(**kwargs)  # type: ignore[arg-type]
    if name == "elmer":
        import importlib

        elmer_kwargs: dict[str, object] = {"material_model": material_model}
        if max_iterations is not None:
            elmer_kwargs["max_iterations"] = max_iterations
        return importlib.import_module(".engines.elmer", __package__).ElmerEngine(**elmer_kwargs)  # type: ignore[arg-type]
    raise ValueError(f"unknown engine {name!r}")  # pragma: no cover - argparse choices


def _detect_fem2d_material_model(case) -> str:
    """Return ``'nonlinear'`` when all permeable components carry B-H curves without overrides."""
    from .cases import Permeable

    permeables = [comp for comp in case.components if isinstance(comp, Permeable)]
    if permeables and all(comp.mu_r is None for comp in permeables):
        from .materials import load_library

        lib = load_library()
        if all(lib.get(comp.material).bh_table is not None for comp in permeables):
            return "nonlinear"
    return "linear"


def _resolve_element_size(case, cli_element_size: float | None) -> float | None:
    """Return ``--element-size`` if given, else ``case.mesh.element_size``, else ``None``."""
    if cli_element_size is not None:
        return cli_element_size
    if case.mesh is not None:
        return case.mesh.element_size
    return None


def _load_case_for_cli(case_path: str, command: str):
    """Read, parse, and validate manifest assignments for ``case_path``."""
    from .cases import Case, CaseError

    try:
        case = Case.from_json(Path(case_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, CaseError) as exc:
        print(f"magwave {command}: {case_path}: {_one_line(exc)}", file=sys.stderr)
        return None
    if case.manifest is not None:
        from .cad.roles import UnassignedBodiesError, require_all_assigned

        try:
            require_all_assigned(case.manifest)
        except UnassignedBodiesError as exc:
            print(f"magwave {command}: {_one_line(exc)}", file=sys.stderr)
            return None
    return case


def _refuse_manifest_defects(case, command: str, allow: bool) -> int | None:
    """Refuse (exit 1) a case whose manifest records blocking CAD import defects; None when clear."""
    if case.manifest is None or not case.manifest.defects:
        return None
    from .cad.manifest import DEFECT_BLOCKING_KINDS
    from .cad.roles import describe_defect

    blocking = [defect for defect in case.manifest.defects if defect.kind in DEFECT_BLOCKING_KINDS]
    advisory = [
        defect for defect in case.manifest.defects if defect.kind not in DEFECT_BLOCKING_KINDS
    ]
    if not blocking:
        return None
    if not allow:
        n = len(blocking)
        suffix = "" if n == 1 else "s"
        listing = ", ".join(describe_defect(case.manifest, defect) for defect in blocking)
        print(
            f"magwave {command}: case '{case.name}' carries {n} CAD import defect{suffix}: "
            f"{listing}. Nothing was solved. --allow-cad-defects overrides.",
            file=sys.stderr,
        )
        if advisory:
            print(
                f"magwave {command}: {len(advisory)} advisory CAD note(s) also recorded; "
                "see the artefacts.",
                file=sys.stderr,
            )
        return 1
    for defect in blocking:
        print(
            f"magwave {command}: allowed CAD defect: {describe_defect(case.manifest, defect)}",
            file=sys.stderr,
        )
    return None


def _case_for_engine(case, allow_cad_defects: bool):
    """Strip already-acknowledged blocking manifest defects from the engine copy when overridden."""
    if allow_cad_defects and case.manifest is not None and case.manifest.defects:
        from dataclasses import replace

        from .cad.manifest import DEFECT_BLOCKING_KINDS

        advisory = [
            defect for defect in case.manifest.defects if defect.kind not in DEFECT_BLOCKING_KINDS
        ]
        if len(advisory) != len(case.manifest.defects):
            return replace(case, manifest=replace(case.manifest, defects=advisory))
    return case


# --------------------------------------------------------------------------------------
# solve
# --------------------------------------------------------------------------------------
def _floats(text: str, count: int, what: str) -> list[float]:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != count:
        raise ValueError(f"{what}: expected {count} comma-separated numbers, got {text!r}")
    try:
        values = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"{what}: not a number in {text!r}") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{what}: values must be finite, got {text!r}")
    return values


def parse_grid(spec: str) -> np.ndarray:
    """``"xmin,xmax,xstep:ymin,ymax,ystep:zmin,zmax,zstep"`` -> ``(n, 3)`` points, metres.

    Each axis runs ``min, min+step, ...`` up to and including ``max`` (within 1e-12 m).
    Points are ordered with x slowest and z fastest.
    """
    axes_text = spec.split(":")
    if len(axes_text) != 3:
        raise ValueError(f"--grid: expected three ':'-separated axes, got {spec!r}")
    axes = []
    for label, text in zip("xyz", axes_text, strict=True):
        start, stop, step = _floats(text, 3, f"--grid {label} axis")
        if step <= 0.0:
            raise ValueError(f"--grid {label} axis: step must be positive, got {step!r}")
        if stop < start:
            raise ValueError(f"--grid {label} axis: max {stop!r} is below min {start!r}")
        count = math.floor((stop - start + GRID_INCLUSIVE_TOL) / step) + 1
        axes.append(start + step * np.arange(count, dtype=float))
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([axis.ravel() for axis in mesh], axis=1)


def parse_points(spec: str) -> np.ndarray:
    """``"x,y,z; x,y,z; ..."`` -> ``(n, 3)`` points, metres."""
    chunks = [chunk.strip() for chunk in spec.split(";")]
    chunks = [chunk for chunk in chunks if chunk]
    if not chunks:
        raise ValueError("--points: no points given")
    return np.array(
        [_floats(chunk, 3, f"--points #{i}") for i, chunk in enumerate(chunks)], dtype=float
    )


def _format_csv(
    points: np.ndarray,
    field: np.ndarray,
    magnitude: np.ndarray,
    engine,
    *,
    case=None,
    allow_cad_defects: bool = False,
) -> str:
    capabilities = engine.capabilities()
    lines = [
        "# magwave field samples",
        f"# engine: {capabilities.engine_id} {capabilities.engine_version}",
        f"# rung: {capabilities.rung}",
        "# units: position m, B T",
    ]
    if (
        allow_cad_defects
        and case is not None
        and case.manifest is not None
        and case.manifest.defects
    ):
        lines.append(
            f"# cad defects: {len(case.manifest.defects)} (allowed by --allow-cad-defects)"
        )
    lines.append("x_m,y_m,z_m,Bx_T,By_T,Bz_T,Bmag_T")
    for point, vector, size in zip(points, field, magnitude, strict=True):
        values = [*point.tolist(), *vector.tolist(), float(size)]
        lines.append(",".join(repr(float(value)) for value in values))
    return "\n".join(lines) + "\n"


def _format_json(
    points: np.ndarray,
    field: np.ndarray,
    magnitude: np.ndarray,
    engine,
    *,
    case=None,
    allow_cad_defects: bool = False,
) -> str:
    capabilities = engine.capabilities()
    payload: dict[str, object] = {
        "schema": SAMPLES_SCHEMA,
        "engine": {
            "id": capabilities.engine_id,
            "version": capabilities.engine_version,
            "rung": capabilities.rung,
        },
        "units": {"position": "m", "B": "T"},
        "samples": [
            {"point": point.tolist(), "B": vector.tolist(), "Bmag": float(size)}
            for point, vector, size in zip(points, field, magnitude, strict=True)
        ],
    }
    if (
        allow_cad_defects
        and case is not None
        and case.manifest is not None
        and case.manifest.defects
    ):
        attested = case.manifest.import_digest is not None
        payload["manifest"] = {
            "attestation": "defects_allowed_by_cli",
            "attested": attested,
            "defects": [defect.to_dict() for defect in case.manifest.defects],
        }
        payload["manifest_attested"] = attested
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _run_solve(
    case_path: str,
    points: np.ndarray,
    output_format: str,
    *,
    results_dir: str | None = None,
    allow_cad_defects: bool = False,
) -> int:
    from .cases import Case, CaseError
    from .engines.base import Sample, errors_in
    from .engines.magpylib_engine import MagpylibEngine, field_magnitude

    try:
        case = Case.from_json(Path(case_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, CaseError) as exc:
        print(f"magwave solve: {case_path}: {exc}", file=sys.stderr)
        return 2
    if case.manifest is not None:
        from .cad.roles import UnassignedBodiesError, require_all_assigned

        try:
            require_all_assigned(case.manifest)
        except UnassignedBodiesError as exc:
            print(f"magwave solve: {exc}", file=sys.stderr)
            return 2
    refused = _refuse_manifest_defects(case, "solve", allow=allow_cad_defects)
    if refused is not None:
        return refused

    engine_case = _case_for_engine(case, allow_cad_defects)
    engine = MagpylibEngine()
    problems = engine.validate(engine_case)
    errors = errors_in(problems)
    if errors:
        capabilities = engine.capabilities()
        print(
            f"magwave solve: engine {capabilities.engine_id} {capabilities.engine_version} "
            f"cannot solve case {case.name!r}:",
            file=sys.stderr,
        )
        for problem in errors:
            print(f"  {problem}", file=sys.stderr)
        return 2
    _validate_results_paths(case_path, results_dir)
    if case.manifest is not None and case.manifest.import_digest is None:
        print(
            f"magwave solve: case '{case.name}': manifest is unattested (no import digest); "
            "results carry manifest_attested: false",
            file=sys.stderr,
        )
    for problem in problems:
        print(f"magwave solve: {problem}", file=sys.stderr)
    field = engine.sample(engine_case, points)
    magnitude = field_magnitude(field)
    samples = tuple(
        Sample(
            point=(float(pt[0]), float(pt[1]), float(pt[2])),
            quantity="B",
            vector=(float(vec[0]), float(vec[1]), float(vec[2])),
            unit="T",
            component="magnitude",
        )
        for pt, vec in zip(points, field, strict=True)
    )
    _write_solve_results(
        case_path,
        case,
        engine.capabilities(),
        samples,
        results_dir,
        allow_cad_defects=allow_cad_defects,
    )
    formatter = _format_csv if output_format == "csv" else _format_json
    sys.stdout.write(formatter(points, field, magnitude, engine))
    return 0


def _run_solve_fem2d(
    case_path: str,
    *,
    element_size: float | None = None,
    max_iterations: int | None = None,
    results_dir: str | None = None,
    allow_cad_defects: bool = False,
) -> int:
    case = _load_case_for_cli(case_path, "solve")
    if case is None:
        return 2
    refused = _refuse_manifest_defects(case, "solve", allow=allow_cad_defects)
    if refused is not None:
        return refused
    _validate_results_paths(case_path, results_dir)
    engine_case = _case_for_engine(case, allow_cad_defects)
    material_model = _detect_fem2d_material_model(engine_case)
    effective_size = _resolve_element_size(engine_case, element_size)
    engine = _make_engine(
        "fem2d",
        element_size=effective_size,
        max_iterations=max_iterations,
        material_model=material_model,
    )
    result = engine.solve(engine_case)
    for problem in result.problems:
        print(f"magwave solve: {problem}", file=sys.stderr)
    _write_solve_results(
        case_path,
        case,
        engine.capabilities(),
        result.samples,
        results_dir,
        allow_cad_defects=allow_cad_defects,
    )
    for index, (probe, sample) in enumerate(zip(case.probes, result.samples, strict=True)):
        point_text = ", ".join(repr(float(coord)) for coord in probe.point)
        value = float(result.value(index, probe.component))
        print(
            f"probe #{index} ({point_text}) m  {probe.quantity}  {probe.component} = "
            f"{value!r} {sample.unit}"
        )
    return 0


def _run_solve_elmer(
    case_path: str,
    *,
    max_iterations: int | None = None,
    results_dir: str | None = None,
    allow_cad_defects: bool = False,
) -> int:
    from .engines.base import errors_in

    case = _load_case_for_cli(case_path, "solve")
    if case is None:
        return 2
    refused = _refuse_manifest_defects(case, "solve", allow=allow_cad_defects)
    if refused is not None:
        return refused
    engine_case = _case_for_engine(case, allow_cad_defects)
    material_model = _detect_fem2d_material_model(engine_case)
    engine = _make_engine(
        "elmer",
        max_iterations=max_iterations,
        material_model=material_model,
    )
    problems = engine.validate(engine_case)
    errors = errors_in(problems)
    if errors:
        capabilities = engine.capabilities()
        print(
            f"magwave solve: engine {capabilities.engine_id} {capabilities.engine_version} "
            f"cannot solve case {case.name!r}:",
            file=sys.stderr,
        )
        for problem in errors:
            print(f"  {problem}", file=sys.stderr)
        return 2
    _validate_results_paths(case_path, results_dir)
    result = engine.solve(engine_case)
    for problem in result.problems:
        print(f"magwave solve: {problem}", file=sys.stderr)
    nl_conv = result.convergence if material_model == "nonlinear" else None
    _write_solve_results(
        case_path,
        case,
        engine.capabilities(),
        result.samples,
        results_dir,
        allow_cad_defects=allow_cad_defects,
        convergence=nl_conv,
    )
    if nl_conv is not None:
        print(
            "convergence: converged=YES  "
            f"iterations={nl_conv.iterations}  "
            f"final_relative_residual={nl_conv.final_relative_residual:.6e}  "
            f"nodes={nl_conv.nodes}  elements={nl_conv.elements}"
        )
    for index, (probe, sample) in enumerate(zip(case.probes, result.samples, strict=True)):
        point_text = ", ".join(repr(float(coord)) for coord in probe.point)
        value = float(result.value(index, probe.component))
        print(
            f"probe #{index} ({point_text}) m  {probe.quantity}  {probe.component} = "
            f"{value!r} {sample.unit}"
        )
    return 0


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
def _one_line(text: object) -> str:
    return " ".join(str(text).splitlines())


def _run_report(
    case_path: str,
    engine_name: str,
    out_path: str | None,
    *,
    element_size: float | None = None,
    max_iterations: int | None = None,
    allow_cad_defects: bool = False,
    figures_dir: str | None = None,
) -> int:
    from .cases import CaseError
    from .engines.base import EngineError, raise_on_errors
    from .report import render_report

    case = _load_case_for_cli(case_path, "report")
    if case is None:
        return 1
    refused = _refuse_manifest_defects(case, "report", allow=allow_cad_defects)
    if refused is not None:
        return refused
    engine_case = _case_for_engine(case, allow_cad_defects)
    material_model = "linear"
    effective_size: float | None = None
    if engine_name == "fem2d":
        material_model = _detect_fem2d_material_model(engine_case)
        effective_size = _resolve_element_size(engine_case, element_size)
    elif engine_name == "elmer":
        material_model = _detect_fem2d_material_model(engine_case)
    engine = _make_engine(
        engine_name,
        element_size=effective_size,
        max_iterations=max_iterations,
        material_model=material_model,
    )

    fig_entries: list[tuple[str, str]] | None = None
    if figures_dir is not None:
        from .figures import FigureError, engine_supports_sampling, figure_links, render_figures

        if not engine_supports_sampling(engine):
            engine_id = engine.capabilities().engine_id
            print(
                f"magwave report: figures are not available on this engine "
                f"({engine_id}: no point sampler)",
                file=sys.stderr,
            )
            return 2

        if not figures_dir.strip():
            print("magwave report: --figures directory path is empty", file=sys.stderr)
            return 1
        fig_dir_path = Path(figures_dir)
        if fig_dir_path.exists() and not fig_dir_path.is_dir():
            print(
                f"magwave report: {figures_dir}: path is not a directory",
                file=sys.stderr,
            )
            return 1
        try:
            fig_dir_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"magwave report: {figures_dir}: {_one_line(exc)}", file=sys.stderr)
            return 1
        if not os.access(fig_dir_path, os.W_OK | os.X_OK):
            print(
                f"magwave report: {figures_dir}: directory is not writable",
                file=sys.stderr,
            )
            return 1
        if out_path is not None and out_path != "-":
            _validate_json_output_path(out_path)

        try:
            raise_on_errors(engine.capabilities().engine_id, engine.validate(engine_case))
            rendered_paths = render_figures(
                engine_case, engine, fig_dir_path, stem=engine_case.name
            )
        except (FigureError, OSError, ValueError, EngineError) as exc:
            print(f"magwave report: {_one_line(exc)}", file=sys.stderr)
            return 1

        report_dir = (
            Path.cwd() if (out_path is None or out_path == "-") else Path(out_path).resolve().parent
        )
        fig_entries = figure_links(rendered_paths, relative_to=report_dir)

    try:
        markdown = render_report(engine_case, engine, case_file=case_path, figures=fig_entries)
    except CaseError as exc:
        print(f"magwave report: {_one_line(exc)}", file=sys.stderr)
        return 1
    if out_path is None or out_path == "-":
        sys.stdout.write(markdown)
        return 0
    try:
        with Path(out_path).open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(markdown)
    except OSError as exc:
        print(f"magwave report: {out_path}: {_one_line(exc)}", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------------------
# converge
# --------------------------------------------------------------------------------------
def _run_converge(
    case_path: str,
    *,
    sizes: tuple[float, ...] | None = None,
    element_size: float | None = None,
    max_iterations: int | None = None,
    json_path: str | None = None,
    allow_cad_defects: bool = False,
) -> int:
    from .converge import (
        ConvergenceRung,
        analyse_ladder,
        convergence_payload,
        format_convergence_table,
        probe_column_header,
    )
    from .engines.base import raise_on_errors
    from .fem2d.engine import default_element_size

    case = _load_case_for_cli(case_path, "converge")
    if case is None:
        return 1
    refused = _refuse_manifest_defects(case, "converge", allow=allow_cad_defects)
    if refused is not None:
        return refused
    engine_case = _case_for_engine(case, allow_cad_defects)
    if sizes is None:
        base_h = (
            element_size
            if element_size is not None
            else (
                engine_case.mesh.element_size
                if engine_case.mesh is not None
                else default_element_size(engine_case)
            )
        )
        sizes = (4.0 * base_h, 2.0 * base_h, base_h)

    material_model = _detect_fem2d_material_model(engine_case)
    engines = [
        _make_engine(
            "fem2d",
            element_size=size,
            max_iterations=max_iterations,
            material_model=material_model,
        )
        for size in sizes
    ]
    for engine in engines:
        raise_on_errors(engine.capabilities().engine_id, engine.validate(engine_case))

    rungs: list[ConvergenceRung] = []
    probe_headers: tuple[str, ...] | None = None
    for size, engine in zip(sizes, engines, strict=True):
        result = engine.solve(engine_case)
        conv = result.convergence
        if conv is None:  # pragma: no cover - Fem2dEngine always populates convergence
            print("magwave converge: engine did not return mesh statistics", file=sys.stderr)
            return 1
        if probe_headers is None:
            probe_headers = tuple(
                probe_column_header(index, probe, sample.unit)
                for index, (probe, sample) in enumerate(
                    zip(case.probes, result.samples, strict=True)
                )
            )
        values = tuple(
            float(result.value(index, probe.component)) for index, probe in enumerate(case.probes)
        )
        units = tuple(sample.unit for sample in result.samples)
        rungs.append(
            ConvergenceRung(
                element_size=float(size),
                nodes=int(conv.nodes),
                elements=int(conv.elements),
                probe_values=values,
                probe_units=units,
            )
        )

    assert probe_headers is not None
    try:
        study = analyse_ladder(case.name, probe_headers, rungs)
    except ValueError as exc:
        print(f"magwave converge: {_one_line(exc)}", file=sys.stderr)
        return 1
    sys.stdout.write(format_convergence_table(study))
    if json_path is not None:
        _write_json(json_path, convergence_payload(study))
    return 0


# --------------------------------------------------------------------------------------
# gui
# --------------------------------------------------------------------------------------
def _run_gui(case_path: str | None) -> int:
    from .gui import MissingGuiError, launch_gui, require_gui

    try:
        require_gui()
    except MissingGuiError as exc:
        print(exc, file=sys.stderr)
        return 1
    if case_path is not None:
        case = _load_case_for_cli(case_path, "gui")
        if case is None:
            return 1
        refused = _refuse_manifest_defects(case, "gui", allow=False)
        if refused is not None:
            return refused
    return launch_gui(case_path)


# --------------------------------------------------------------------------------------
# import
# --------------------------------------------------------------------------------------
def _parse_role_specs(specs: list[str]) -> dict[int | str, str]:
    mapping: dict[int | str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--role: expected INDEX=ROLE, got {spec!r}")
        raw_key, raw_role = spec.split("=", 1)
        key_text = raw_key.strip()
        role_text = raw_role.strip()
        if not key_text or not role_text:
            raise ValueError(f"--role: expected INDEX=ROLE, got {spec!r}")
        key: int | str = int(key_text) if key_text.isdigit() else key_text
        mapping[key] = role_text
    return mapping


def _format_manifest_summary(manifest) -> str:
    lines = [
        f"path: {manifest.path}",
        f"format: {manifest.format}  units: {manifest.units}  bodies: {len(manifest.bodies)}",
    ]
    for body in manifest.bodies:
        role_text = body.role if body.role is not None else "<unassigned>"
        lines.append(
            f"  [{body.index}] {body.display_name}  role={role_text}  "
            f"solids={body.solids}  volume={body.volume_mm3:.4f} mm^3  source={body.source}"
        )
    if manifest.defeatures:
        lines.append(f"defeatures ({len(manifest.defeatures)}):")
        for record in manifest.defeatures:
            lines.append(
                f"  [{record.body_index}] threshold={record.threshold_mm:.4f} mm  "
                f"removed={record.features_removed}  "
                f"volume {record.volume_before_mm3:.4f} -> {record.volume_after_mm3:.4f} mm^3 "
                f"(delta {record.volume_delta_mm3:+.4f})"
            )
    if manifest.defects:
        lines.append(f"defects ({len(manifest.defects)}):")
        for defect in manifest.defects:
            target = f"body #{defect.body_index}" if defect.body_index is not None else "global"
            lines.append(f"  - {defect.kind} ({target}): {defect.detail}")
    if manifest.warnings:
        lines.append(f"warnings ({len(manifest.warnings)}):")
        for warning in manifest.warnings:
            lines.append(f"  - {warning}")
    return "\n".join(lines)


def _is_ocp_failure(exc: BaseException) -> bool:
    """True when *exc* originates in OpenCASCADE (Standard_Failure and its siblings)."""
    for cls in type(exc).__mro__:
        module = getattr(cls, "__module__", "") or ""
        if module == "OCP" or module.startswith("OCP."):
            return True
    return False


def _run_import(
    cad_path: str,
    json_path: str | None,
    mapping: dict[int | str, str],
    defeature_below: float | None = None,
) -> int:
    from .cad import MissingExtraError, assign, import_cad, unassigned

    try:
        manifest = import_cad(cad_path, defeature_below=defeature_below)
    except (MissingExtraError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"magwave import: {_one_line(exc)}", file=sys.stderr)
        return 1
    except Exception as exc:
        if _is_ocp_failure(exc):
            print(f"magwave import: {_one_line(exc)}", file=sys.stderr)
            return 1
        raise

    if mapping:
        try:
            assign(manifest, mapping)
        except (ValueError, TypeError) as exc:
            print(f"magwave import: {_one_line(exc)}", file=sys.stderr)
            return 1

    from .cad.manifest import stamp_import_digest

    source_sha256 = hashlib.sha256(Path(cad_path).read_bytes()).hexdigest()
    stamp_import_digest(manifest, source_sha256)

    print(_format_manifest_summary(manifest))

    if json_path is not None:
        _write_json_text(json_path, manifest.to_json() + "\n")

    has_skipped = any(defect.kind == "skipped_body" for defect in manifest.defects)
    if unassigned(manifest) or has_skipped:
        return 1
    return 0


# --------------------------------------------------------------------------------------
# validate / run / export
# --------------------------------------------------------------------------------------
def _run_validate(case_path: str, json_path: str | None) -> int:
    from .validate import validate_case_file

    report = validate_case_file(case_path)
    if json_path is not None:
        _write_json(json_path, report.to_dict())
    if report.valid:
        print(f"valid: true (schema: {report.schema}; structural only — no engine checked)")
        return 0
    for error in report.errors:
        print(f"{error.path}: {error.message}", file=sys.stderr)
    return 1


def _run_run(
    case_path: str,
    engine_name: str,
    *,
    element_size: float | None = None,
    max_iterations: int | None = None,
    results_dir: str | None = None,
    dry_run: bool = False,
    allow_cad_defects: bool = False,
) -> int:
    from .engines.base import EngineError, errors_in

    case = _load_case_for_cli(case_path, "run")
    if case is None:
        return 1
    refused = _refuse_manifest_defects(case, "run", allow=allow_cad_defects)
    if refused is not None:
        return refused

    engine_case = _case_for_engine(case, allow_cad_defects)
    material_model = "linear"
    effective_size: float | None = None
    if engine_name == "fem2d":
        material_model = _detect_fem2d_material_model(engine_case)
        effective_size = _resolve_element_size(engine_case, element_size)
    elif engine_name == "elmer":
        material_model = _detect_fem2d_material_model(engine_case)

    engine = _make_engine(
        engine_name,
        element_size=effective_size,
        max_iterations=max_iterations,
        material_model=material_model,
    )
    problems = engine.validate(engine_case)
    errors = errors_in(problems)
    if errors:
        capabilities = engine.capabilities()
        print(
            f"magwave run: engine {capabilities.engine_id} {capabilities.engine_version} "
            f"cannot solve case {case.name!r}:",
            file=sys.stderr,
        )
        for problem in errors:
            print(f"  {problem}", file=sys.stderr)
        return 2

    if dry_run:
        for problem in problems:
            print(f"magwave run: {problem}", file=sys.stderr)
        capabilities = engine.capabilities()
        print(
            f"{capabilities.engine_id} {capabilities.engine_version} would solve case "
            f"{case.name!r}; dry run, nothing was solved."
        )
        return 0

    _validate_results_paths(case_path, results_dir)
    try:
        result = engine.solve(engine_case)
    except EngineError as exc:
        print(f"magwave run: {_one_line(exc)}", file=sys.stderr)
        return 2

    for problem in result.problems:
        print(f"magwave run: {problem}", file=sys.stderr)
    nl_conv = (
        result.convergence if (engine_name == "elmer" and material_model == "nonlinear") else None
    )
    _write_solve_results(
        case_path,
        case,
        engine.capabilities(),
        result.samples,
        results_dir,
        allow_cad_defects=allow_cad_defects,
        convergence=nl_conv,
    )
    print(f"case: {case.name}  engine: {result.engine_id} {result.engine_version} ({result.rung})")
    if nl_conv is not None:
        print(
            "convergence: converged=YES  "
            f"iterations={nl_conv.iterations}  "
            f"final_relative_residual={nl_conv.final_relative_residual:.6e}  "
            f"nodes={nl_conv.nodes}  elements={nl_conv.elements}"
        )
    for index, (probe, sample) in enumerate(zip(case.probes, result.samples, strict=True)):
        point_text = ", ".join(repr(float(coord)) for coord in probe.point)
        value = float(result.value(index, probe.component))
        print(
            f"probe #{index} ({point_text}) m  {probe.quantity}  {probe.component} = "
            f"{value!r} {sample.unit}"
        )
    return 0


def _run_export(
    case_path: str,
    points: np.ndarray,
    output_format: str,
    out_path: str | None,
    *,
    allow_cad_defects: bool = False,
) -> int:
    from .engines.base import errors_in
    from .engines.magpylib_engine import MagpylibEngine, field_magnitude

    if out_path is not None and out_path != "-":
        _validate_json_output_path(out_path)

    case = _load_case_for_cli(case_path, "export")
    if case is None:
        return 1
    refused = _refuse_manifest_defects(case, "export", allow=allow_cad_defects)
    if refused is not None:
        return refused
    engine_case = _case_for_engine(case, allow_cad_defects)

    engine = MagpylibEngine()
    problems = engine.validate(engine_case)
    errors = errors_in(problems)
    if errors:
        capabilities = engine.capabilities()
        print(
            f"magwave export: engine {capabilities.engine_id} {capabilities.engine_version} "
            f"cannot solve case {case.name!r}:",
            file=sys.stderr,
        )
        for problem in errors:
            print(f"  {problem}", file=sys.stderr)
        return 2

    for problem in problems:
        print(f"magwave export: {problem}", file=sys.stderr)

    field = engine.sample(engine_case, points)
    magnitude = field_magnitude(field)
    formatter = _format_csv if output_format == "csv" else _format_json
    output_text = formatter(
        points, field, magnitude, engine, case=case, allow_cad_defects=allow_cad_defects
    )

    if out_path is None or out_path == "-":
        sys.stdout.write(output_text)
        return 0
    try:
        Path(out_path).write_text(output_text, encoding="utf-8", newline="\n")
    except OSError as exc:
        raise _OutputPathError(out_path, f"not writable ({exc.strerror or exc})") from exc
    return 0


# --------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------
def _attach_value_flags(argv: Sequence[str], flags: tuple[str, ...]) -> list[str]:
    """Rewrite ``['--flag', '-1']`` as ``['--flag=-1']`` so negative values reach validators."""
    out: list[str] = []
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token in flags and idx + 1 < len(argv):
            nxt = argv[idx + 1]
            if nxt.startswith("-") and not nxt.startswith("--") and nxt != "-h":
                out.append(f"{token}={nxt}")
                idx += 2
                continue
        out.append(token)
        idx += 1
    return out


def _parse_element_size(raw: object) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"--element-size: must be a finite number > 0, got {raw!r}")
    text = str(raw).strip()
    if not text or text.lower() in ("true", "false"):
        raise ValueError(f"--element-size: must be a finite number > 0, got {raw!r}")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"--element-size: must be a finite number > 0, got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"--element-size: must be a finite number > 0, got {raw!r}")
    return val


def _parse_sizes(spec: str) -> tuple[float, ...]:
    raw_parts = [part.strip() for part in spec.split(",")]
    if not raw_parts or any(not part for part in raw_parts):
        raise ValueError(f"--sizes: expected comma-separated positive numbers, got {spec!r}")
    values: list[float] = []
    for part in raw_parts:
        if part.lower() in ("true", "false"):
            raise ValueError(f"--sizes: must be a finite number > 0, got {part!r}")
        try:
            val = float(part)
        except ValueError as exc:
            raise ValueError(f"--sizes: not a number in {part!r} (from {spec!r})") from exc
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"--sizes: must be a finite number > 0, got {part!r}")
        values.append(val)
    if len(values) < 2:
        raise ValueError(f"--sizes: at least 2 element sizes are required, got {spec!r}")
    for prev, curr in zip(values, values[1:], strict=False):
        if curr >= prev:
            raise ValueError(
                f"--sizes: values must be strictly decreasing ({prev!r} followed by {curr!r})"
            )
    return tuple(values)


def _dispatch(
    args: argparse.Namespace,
    *,
    element_size: float | None,
    parser: argparse.ArgumentParser,
) -> int:
    if args.command == "bench":
        if args.json is not None:
            _validate_json_output_path(args.json)
        if args.engine is None:
            return _run_bench(args.json)
        return _run_engine_bench(
            args.engine,
            args.json,
            report_accuracy=args.report_accuracy,
            max_iterations=args.max_iterations,
        )
    if args.command == "validate":
        if args.engine:
            parser.error(
                "validate: --engine does not apply to validate (it checks the schema only); "
                "use `magwave run CASE --engine ID --dry-run` to pre-flight against an engine"
            )
        if args.case is None:
            parser.error("validate: a case JSON path is required")
        if args.json is not None:
            _validate_json_output_path(args.json)
        return _run_validate(args.case, args.json)
    if args.command == "run":
        if args.case is None:
            parser.error("run: a case JSON path is required")
        if args.json is not None:
            parser.error("run: --json applies to bench, validate, converge or import only")
        return _run_run(
            args.case,
            args.engine or "magpylib",
            element_size=element_size,
            max_iterations=args.max_iterations,
            results_dir=args.results_dir,
            dry_run=args.dry_run,
            allow_cad_defects=args.allow_cad_defects,
        )
    if args.command == "export":
        if args.case is None:
            parser.error("export: a case JSON path is required")
        if args.json is not None:
            parser.error("export: --json applies to bench, validate, converge or import only")
        export_engine = args.engine or "magpylib"
        if export_engine in ("fem2d", "elmer"):
            label = "Fem2dEngine" if export_engine == "fem2d" else "ElmerEngine"
            print(
                f"magwave export: --grid and --points are not supported with --engine {export_engine} "
                f"({label} has no point sampler)",
                file=sys.stderr,
            )
            return 2
        if (args.grid is None) == (args.points is None):
            parser.error("export: exactly one of --grid or --points is required")
        try:
            points = parse_grid(args.grid) if args.grid is not None else parse_points(args.points)
        except ValueError as exc:
            parser.error(str(exc))
        return _run_export(
            args.case,
            points,
            args.format or "csv",
            args.out,
            allow_cad_defects=args.allow_cad_defects,
        )
    if args.command == "solve":
        if args.case is None:
            parser.error("solve: a case JSON path is required")
        if args.json is not None:
            parser.error("solve: --json applies to bench or converge only")
        engine_name = args.engine or "magpylib"
        if engine_name == "fem2d":
            if args.grid is not None or args.points is not None:
                print(
                    "magwave solve: --grid and --points are not supported with --engine fem2d "
                    "(Fem2dEngine has no point sampler; omit --grid/--points to evaluate case probes)",
                    file=sys.stderr,
                )
                return 2
            if args.format is not None:
                print(
                    "magwave solve: --format is not supported with --engine fem2d",
                    file=sys.stderr,
                )
                return 2
            return _run_solve_fem2d(
                args.case,
                element_size=element_size,
                max_iterations=args.max_iterations,
                results_dir=args.results_dir,
                allow_cad_defects=args.allow_cad_defects,
            )
        if engine_name == "elmer":
            if args.grid is not None or args.points is not None:
                print(
                    "magwave solve: --grid and --points are not supported with --engine elmer "
                    "(ElmerEngine has no point sampler; omit --grid/--points to evaluate case probes)",
                    file=sys.stderr,
                )
                return 2
            if args.format is not None:
                print(
                    "magwave solve: --format is not supported with --engine elmer",
                    file=sys.stderr,
                )
                return 2
            return _run_solve_elmer(
                args.case,
                max_iterations=args.max_iterations,
                results_dir=args.results_dir,
                allow_cad_defects=args.allow_cad_defects,
            )
        if (args.grid is None) == (args.points is None):
            parser.error("solve: exactly one of --grid or --points is required")
        try:
            points = parse_grid(args.grid) if args.grid is not None else parse_points(args.points)
        except ValueError as exc:
            parser.error(str(exc))
        return _run_solve(
            args.case,
            points,
            args.format or "csv",
            results_dir=args.results_dir,
            allow_cad_defects=args.allow_cad_defects,
        )
    if args.command == "report":
        if args.json is not None or args.format or args.grid or args.points:
            parser.error("report: --json, --format, --grid and --points do not apply to report")
        if args.case is None:
            print("magwave report: a case JSON path is required", file=sys.stderr)
            return 1
        return _run_report(
            args.case,
            args.engine or "magpylib",
            args.out,
            element_size=element_size,
            max_iterations=args.max_iterations,
            allow_cad_defects=args.allow_cad_defects,
            figures_dir=args.figures,
        )
    if args.command == "converge":
        if args.engine in ("magpylib", "elmer"):
            detail = (
                "Tier 0 has no mesh"
                if args.engine == "magpylib"
                else "the Elmer adapter generates its own structured mesh"
            )
            parser.error(
                f"converge: --engine {args.engine} is not supported ({detail}); use --engine fem2d"
            )
        if args.case is None:
            parser.error("converge: a case JSON path is required")
        if args.sizes is not None and element_size is not None:
            parser.error("converge: --element-size and --sizes cannot be combined")
        parsed_sizes: tuple[float, ...] | None = None
        if args.sizes is not None:
            try:
                parsed_sizes = _parse_sizes(args.sizes)
            except ValueError as exc:
                print(f"magwave converge: {_one_line(exc)}", file=sys.stderr)
                return 1
        if args.json is not None:
            _validate_json_output_path(args.json)
        return _run_converge(
            args.case,
            sizes=parsed_sizes,
            element_size=element_size,
            max_iterations=args.max_iterations,
            json_path=args.json,
            allow_cad_defects=args.allow_cad_defects,
        )
    if args.command == "gui":
        if args.json is not None or args.engine:
            parser.error("gui: --json and --engine do not apply to gui")
        return _run_gui(args.case)
    if args.command == "import":
        if args.engine:
            parser.error("import: --engine does not apply to import")
        if args.case is None:
            parser.error("import: a CAD file path is required")
        try:
            mapping = _parse_role_specs(args.role)
        except ValueError as exc:
            print(f"magwave import: {_one_line(exc)}", file=sys.stderr)
            return 2
        if args.json is not None:
            _validate_json_output_path(args.json)
        return _run_import(args.case, args.json, mapping, args.defeature_below)
    print(
        f"magwave: unknown command {args.command!r} "
        "(expected one of: bench, validate, run, export, solve, report, converge, gui, import).",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    from .engines.base import EngineError

    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized_argv = _attach_value_flags(raw_argv, ("--element-size", "--sizes"))
    args = parser.parse_intermixed_args(normalized_argv)

    # Validate --element-size value first, before any command/engine coupling check.
    element_size: float | None = None
    if args.element_size is not None:
        try:
            element_size = _parse_element_size(args.element_size)
        except ValueError as exc:
            print(f"magwave: {_one_line(exc)}", file=sys.stderr)
            return 1

    if args.command is None:
        if element_size is not None or args.sizes is not None:
            parser.error("--element-size and --sizes require a command")
        if args.dry_run:
            parser.error("--dry-run requires a command")
        if args.allow_cad_defects:
            parser.error("--allow-cad-defects requires a command")
        if args.figures is not None:
            parser.error("--figures requires a command")
        print(f"magwave {__version__} — M1 skeleton. See docs/PRD.md.")
        return 0
    if args.out is not None and args.command not in ("report", "export"):
        parser.error(f"{args.command}: --out applies to report and export only")
    if args.figures is not None and args.command != "report":
        parser.error(f"{args.command}: --figures applies to report only")
    if (
        args.command
        not in ("validate", "run", "export", "solve", "report", "converge", "gui", "import")
        and args.case is not None
    ):
        parser.error(
            f"{args.command}: case path applies to validate, run, export, solve, report, "
            "converge, gui and import"
        )
    if args.command not in ("solve", "export") and (args.grid or args.points or args.format):
        if args.command == "run":
            parser.error(
                "run: --format, --grid and --points do not apply to run "
                "(run evaluates the case's own probes)"
            )
        parser.error(f"{args.command}: --format, --grid and --points apply to solve and export")
    if args.command not in ("solve", "run") and args.results_dir is not None:
        parser.error(f"{args.command}: --results-dir applies to solve and run")
    if args.command != "import" and args.role:
        parser.error(f"{args.command}: --role applies to import only")
    if args.command != "import" and args.defeature_below is not None:
        parser.error(f"{args.command}: --defeature-below applies to import only")
    if args.command != "converge" and args.sizes is not None:
        parser.error(f"{args.command}: --sizes applies to converge only")
    if args.command != "run" and args.dry_run:
        parser.error(f"{args.command}: --dry-run applies to run only")
    if (
        args.command not in ("run", "solve", "report", "converge", "export")
        and args.allow_cad_defects
    ):
        parser.error(
            f"{args.command}: --allow-cad-defects applies to run, solve, report, converge and "
            "export only"
        )
    if args.report_accuracy and (args.command != "bench" or args.engine is None):
        parser.error("--report-accuracy is valid only together with bench --engine")

    if element_size is not None:
        effective_engine = (args.engine or "fem2d") if args.command == "converge" else args.engine
        if effective_engine == "elmer":
            print(
                f"magwave {args.command}: --element-size does not apply to --engine elmer "
                "(the Elmer adapter generates its own structured mesh; the element size is an "
                "engine parameter)",
                file=sys.stderr,
            )
            return 1
        if (
            args.command not in ("run", "solve", "report", "converge")
            or effective_engine != "fem2d"
        ):
            parser.error(
                "--element-size applies only to run, solve, report and converge with --engine fem2d"
            )

    if args.max_iterations is not None:
        effective_engine = (args.engine or "fem2d") if args.command == "converge" else args.engine
        if (
            args.command not in ("bench", "run", "solve", "report", "converge")
            or effective_engine not in ("fem2d", "elmer")
            or (effective_engine == "elmer" and args.command not in ("run", "solve", "report"))
        ):
            parser.error(
                "--max-iterations is valid only with bench, run, solve, report or converge "
                "and --engine fem2d (or run, solve, report with --engine elmer)"
            )
        if args.max_iterations < 1:
            parser.error("--max-iterations must be a positive integer (>= 1)")

    try:
        return _dispatch(args, element_size=element_size, parser=parser)
    except (EngineError, _OutputPathError) as exc:
        print(f"magwave {args.command}: {_one_line(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
