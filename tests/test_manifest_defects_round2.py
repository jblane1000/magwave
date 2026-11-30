"""Acceptance checks for round two of the manifest-defect work.

Interface pinned by this file (implemented in ``src/magwave``):

* ``magwave.cad.manifest.DEFECT_BLOCKING_KINDS`` / ``DEFECT_ADVISORY_KINDS``
* the CLI gate refuses only on blocking kinds and notes advisory ones on a second line
* ``--allow-cad-defects`` keeps advisory defects in the engine copy
* ``ValidationReport.warnings`` and ``to_dict()["warnings"]``
* ``magwave export`` gated like ``run``/``solve``/``report``/``converge``
* ``Fem2dEngine`` engine version ``+m5.4d``
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from magwave import __version__
from magwave.cad.manifest import (
    DEFECT_ADVISORY_KINDS,
    DEFECT_BLOCKING_KINDS,
    DEFECT_KINDS,
    Body,
    Defect,
    Manifest,
)
from magwave.cases import Case
from magwave.cli import main
from magwave.engines import Fem2dEngine
from magwave.validate import validate_case_data, validate_case_file

ROOT = Path(__file__).resolve().parents[1]
DIPOLE_EXAMPLE = ROOT / "examples" / "solve-dipole.json"
FEM2D_EXAMPLE = ROOT / "examples" / "magnet-n42-air.json"

BLOCKING = Defect(kind="skipped_body", detail="no solids transferred", body_index=2)
ADVISORY = Defect(
    kind="unnamed_body", detail="generic placeholder name 'SOLID' in STEP metadata", body_index=2
)


def _body(index: int, name: str | None, role: str) -> Body:
    return Body(
        index=index,
        name=name,
        role=role,
        volume_mm3=1.0,
        solids=1,
        bbox=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        source="step",
    )


def _manifest(defects: list[Defect] | None = None) -> Manifest:
    return Manifest(
        path="assy.step",
        format="step",
        units="mm",
        bodies=[_body(0, "magnet_body", "permanent_magnet"), _body(2, "ghost_part", "air")],
        defects=list(defects or []),
        warnings=[],
    )


def _case_doc(manifest: Manifest | None) -> dict:
    doc = json.loads(DIPOLE_EXAMPLE.read_text(encoding="utf-8"))
    if manifest is not None:
        doc["manifest"] = manifest.to_dict()
    return doc


def _write(tmp_path: Path, doc: dict, name: str) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _results(tmp_path: Path, stem: str) -> tuple[Path, Path]:
    return (tmp_path / f"{stem}.results.json", tmp_path / f"{stem}.results.csv")


# --------------------------------------------------------------------------------------
# 1. the split
# --------------------------------------------------------------------------------------
def test_the_split_partitions_defect_kinds_exactly() -> None:
    assert set(DEFECT_KINDS) == DEFECT_BLOCKING_KINDS | DEFECT_ADVISORY_KINDS
    assert set() == DEFECT_BLOCKING_KINDS & DEFECT_ADVISORY_KINDS
    assert {"unnamed_body", "defeature_failed", "defeature_invalid"} == DEFECT_ADVISORY_KINDS
    assert {
        "skipped_body",
        "open_shell",
        "imported_as_shell",
        "interference",
        "merged_body",
        "non_manifold_edge",
    } == DEFECT_BLOCKING_KINDS


def test_unnamed_body_only_case_solves_with_exit_zero_and_no_defect_attestation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([ADVISORY])), "advisory_only")
    rc = main(["run", str(case_path)])
    cap = capsys.readouterr()

    assert rc == 0
    assert "carries" not in cap.err
    json_path, csv_path = _results(tmp_path, "advisory_only")
    assert json_path.exists() and csv_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "defects_allowed_by_cli" not in json.dumps(payload)
    assert "# cad defects" not in csv_path.read_text(encoding="utf-8")


def test_open_shell_only_case_refuses_with_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    open_shell = Defect(kind="open_shell", detail="shell is not closed")
    case_path = _write(tmp_path, _case_doc(_manifest([open_shell])), "blocking_only")
    rc = main(["run", str(case_path)])
    cap = capsys.readouterr()

    assert rc == 1
    assert (
        "magwave run: case 'dipole_axis_Bz' carries 1 CAD import defect: "
        "open_shell (global): shell is not closed. Nothing was solved. "
        "--allow-cad-defects overrides."
    ) in cap.err
    json_path, csv_path = _results(tmp_path, "blocking_only")
    assert not json_path.exists() and not csv_path.exists()


def test_mixed_case_refusal_names_only_the_blocking_defects_and_notes_advisory_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([BLOCKING, ADVISORY])), "mixed")
    rc = main(["run", str(case_path)])
    cap = capsys.readouterr()

    assert rc == 1
    assert (
        "magwave run: case 'dipole_axis_Bz' carries 1 CAD import defect: "
        "skipped_body (body #2 'ghost_part'): no solids transferred. Nothing was solved. "
        "--allow-cad-defects overrides."
    ) in cap.err
    assert "unnamed_body" not in next(
        line for line in cap.err.splitlines() if "carries 1 CAD import defect" in line
    )
    assert "magwave run: 1 advisory CAD note(s) also recorded; see the artefacts." in cap.err
    json_path, csv_path = _results(tmp_path, "mixed")
    assert not json_path.exists() and not csv_path.exists()


def test_validate_advisory_only_is_valid_and_reports_warnings(tmp_path: Path) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([ADVISORY])), "advisory_validate")
    report = validate_case_file(case_path)

    assert report.valid is True
    assert report.errors == ()
    assert len(report.warnings) == 1
    assert report.warnings[0].path == "case.manifest.defects[0]"
    assert "unnamed_body" in report.warnings[0].message
    assert report.to_dict()["warnings"] == [report.warnings[0].to_dict()]

    assert main(["validate", str(case_path)]) == 0


def test_validate_blocking_only_is_invalid_without_warnings(tmp_path: Path) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([BLOCKING])), "blocking_validate")
    report = validate_case_file(case_path)

    assert report.valid is False
    assert len(report.errors) == 1
    assert "skipped_body" in report.errors[0].message
    assert report.warnings == ()
    assert main(["validate", str(case_path)]) == 1


def test_validate_mixed_case_puts_each_defect_in_its_own_list(tmp_path: Path) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([BLOCKING, ADVISORY])), "mixed_validate")
    report = validate_case_file(case_path)

    assert report.valid is False
    assert [e.path for e in report.errors] == ["case.manifest.defects[0]"]
    assert "skipped_body" in report.errors[0].message
    assert [w.path for w in report.warnings] == ["case.manifest.defects[1]"]
    assert "unnamed_body" in report.warnings[0].message
    assert set(validate_case_data(_case_doc(_manifest())).to_dict()) == {
        "errors",
        "schema",
        "valid",
        "warnings",
    }


def test_allow_cad_defects_still_hands_advisory_defects_to_the_engine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([BLOCKING, ADVISORY])), "allowed_engine")
    rc = main(["run", str(case_path), "--allow-cad-defects", "--dry-run"])
    cap = capsys.readouterr()

    assert rc == 0
    assert "allowed CAD defect: skipped_body" in cap.err
    defect_lines = [line for line in cap.err.splitlines() if "E_CAD_MANIFEST_DEFECTS" in line]
    assert len(defect_lines) == 1
    assert "unnamed_body" in defect_lines[0]


# --------------------------------------------------------------------------------------
# 2. export is gated
# --------------------------------------------------------------------------------------
def test_export_refuses_a_blocking_defect_case_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([BLOCKING])), "export_blocked")
    out_csv = tmp_path / "blocked.csv"
    rc = main(["export", str(case_path), "--points", "0,0,0.5", "--out", str(out_csv)])
    cap = capsys.readouterr()

    assert rc == 1
    assert (
        "magwave export: case 'dipole_axis_Bz' carries 1 CAD import defect: "
        "skipped_body (body #2 'ghost_part'): no solids transferred. Nothing was solved. "
        "--allow-cad-defects overrides."
    ) in cap.err
    assert not out_csv.exists()


def test_export_advisory_only_runs_without_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([ADVISORY])), "export_advisory")
    out_csv = tmp_path / "advisory.csv"
    rc = main(["export", str(case_path), "--points", "0,0,0.5", "--out", str(out_csv)])
    _ = capsys.readouterr()

    assert rc == 0
    text = out_csv.read_text(encoding="utf-8")
    assert "# cad defects" not in text


def test_export_allow_cad_defects_stamps_both_formats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([BLOCKING])), "export_allowed")
    out_csv = tmp_path / "allowed.csv"
    rc = main(
        [
            "export",
            str(case_path),
            "--points",
            "0,0,0.5",
            "--format",
            "csv",
            "--out",
            str(out_csv),
            "--allow-cad-defects",
        ]
    )
    cap = capsys.readouterr()

    assert rc == 0
    assert "allowed CAD defect: skipped_body" in cap.err
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert "# cad defects: 1 (allowed by --allow-cad-defects)" in lines

    out_json = tmp_path / "allowed.json"
    assert (
        main(
            [
                "export",
                str(case_path),
                "--points",
                "0,0,0.5",
                "--format",
                "json",
                "--out",
                str(out_json),
                "--allow-cad-defects",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["manifest"]["attestation"] == "defects_allowed_by_cli"
    assert payload["manifest_attested"] is False
    assert [d["kind"] for d in payload["manifest"]["defects"]] == ["skipped_body"]


def test_allow_cad_defects_is_still_refused_where_it_does_not_apply(tmp_path: Path) -> None:
    case_path = _write(tmp_path, _case_doc(None), "plain")
    for argv in (
        ["validate", str(case_path)],
        ["bench"],
        ["import", str(case_path)],
        ["gui", str(case_path)],
    ):
        with pytest.raises(SystemExit):
            main([*argv, "--allow-cad-defects"])


# --------------------------------------------------------------------------------------
# 3. engine version
# --------------------------------------------------------------------------------------
def test_fem2d_engine_version_is_bumped_to_m54d() -> None:
    assert Fem2dEngine().capabilities().engine_version == f"{__version__}+m5.4d"


def test_a_fem2d_run_reports_the_new_engine_version(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["run", str(FEM2D_EXAMPLE), "--engine", "fem2d", "--dry-run"])
    cap = capsys.readouterr()

    assert rc == 0
    assert f"fem2d {__version__}+m5.4d" in cap.out


def test_case_from_dict_accepts_the_advisory_defect_unchanged() -> None:
    case = Case.from_dict(_case_doc(_manifest([ADVISORY])))
    assert case.manifest is not None
    assert [d.kind for d in case.manifest.defects] == ["unnamed_body"]
