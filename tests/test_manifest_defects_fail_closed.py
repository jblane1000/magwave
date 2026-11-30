"""Acceptance checks: CAD manifest defects fail closed (A), engine surfacing (B),
tamper evidence (C).

Interface pinned by this file (implemented in ``src/magwave``):

* ``magwave.cad.roles.defects_present(manifest) -> list[Defect]``
* ``magwave.cad.roles.require_no_defects(manifest_or_case) -> None`` raising
  ``ManifestDefectsError``
* ``magwave.cad.roles.describe_defect(manifest, defect) -> str``
  (``skipped_body (body #2 'ghost_part'): no solids transferred``)
* ``magwave.engines.base.E_CAD_MANIFEST_DEFECTS``
* ``magwave.cad.manifest.compute_import_digest`` / ``stamp_import_digest``
* CLI flag ``--allow-cad-defects`` on run/solve/report/converge
* results JSON/manifest stamping described in the tests below
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from magwave.cad.manifest import (
    DEFECT_KINDS,
    Body,
    Defect,
    Manifest,
    stamp_import_digest,
)
from magwave.cad.roles import (
    ManifestDefectsError,
    defects_present,
    describe_defect,
    require_no_defects,
)
from magwave.cases import Case, CaseError
from magwave.cli import main
from magwave.engines import Fem2dEngine, MagpylibEngine
from magwave.engines.base import E_CAD_MANIFEST_DEFECTS, EngineError
from magwave.engines.magpylib_engine import (
    E_UNSUPPORTED_FORCE_MANIFEST,
    E_UNSUPPORTED_FORCE_PERMEABLE,
    E_UNSUPPORTED_QUANTITY,
)

ROOT = Path(__file__).resolve().parents[1]
DIPOLE_EXAMPLE = ROOT / "examples" / "solve-dipole.json"

SOURCE_SHA = hashlib.sha256(b"fake step bytes for the digest test").hexdigest()

#: The brief's exact example defect and the sentence it must render as.
SKIPPED = Defect(kind="skipped_body", detail="no solids transferred", body_index=2)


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


def _manifest(
    defects: list[Defect] | None = None,
    *,
    roles: tuple[str, ...] = ("air", "air"),
) -> Manifest:
    return Manifest(
        path="assy.step",
        format="step",
        units="mm",
        bodies=[_body(0, "magnet_body", roles[0]), _body(2, "ghost_part", roles[1])],
        defects=list(defects or []),
        warnings=[],
    )


def _case_doc(manifest: Manifest | None, *, force_probe: bool = False) -> dict:
    doc = json.loads(DIPOLE_EXAMPLE.read_text(encoding="utf-8"))
    if manifest is not None:
        doc["manifest"] = manifest.to_dict()
    if force_probe:
        doc["probes"] = [{"point": [0.0, 0.0, 0.02], "quantity": "F", "component": "magnitude"}]
    return doc


def _write(tmp_path: Path, doc: dict, name: str) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _results(tmp_path: Path, stem: str) -> tuple[Path, Path]:
    return (tmp_path / f"{stem}.results.json", tmp_path / f"{stem}.results.csv")


# --------------------------------------------------------------------------------------
# A. the consumer boundary
# --------------------------------------------------------------------------------------
def test_describe_defect_names_kind_body_and_display_name() -> None:
    manifest = _manifest([SKIPPED])
    assert describe_defect(manifest, SKIPPED) == (
        "skipped_body (body #2 'ghost_part'): no solids transferred"
    )
    global_defect = Defect(kind="open_shell", detail="shell is not closed")
    assert describe_defect(manifest, global_defect) == "open_shell (global): shell is not closed"


def test_defects_present_and_require_no_defects_enumerate_the_manifest() -> None:
    clean = _manifest()
    assert defects_present(clean) == []
    assert require_no_defects(clean) is None

    dirty = _manifest([SKIPPED, Defect(kind="open_shell", detail="shell is not closed")])
    assert [d.kind for d in defects_present(dirty)] == ["skipped_body", "open_shell"]

    with pytest.raises(ManifestDefectsError) as excinfo:
        require_no_defects(dirty)
    assert [d.kind for d in excinfo.value.defects] == ["skipped_body", "open_shell"]
    message = str(excinfo.value)
    assert "skipped_body (body #2 'ghost_part'): no solids transferred" in message
    assert "open_shell (global): shell is not closed" in message

    # Same Manifest/None/TypeError shape as require_all_assigned.
    case = Case.from_dict(_case_doc(dirty))
    with pytest.raises(ManifestDefectsError):
        require_no_defects(case)
    with pytest.raises(TypeError):
        require_no_defects(object())


def test_validate_reports_one_error_per_defect_at_the_manifest_defect_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _forbid(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("validate must never invoke an engine")

    monkeypatch.setattr(MagpylibEngine, "solve", _forbid)
    monkeypatch.setattr(MagpylibEngine, "validate", _forbid)
    monkeypatch.setattr(Fem2dEngine, "solve", _forbid)
    monkeypatch.setattr(Fem2dEngine, "validate", _forbid)

    dirty = _manifest([SKIPPED, Defect(kind="merged_body", detail="solids merged", body_index=0)])
    case_path = _write(tmp_path, _case_doc(dirty), "dirty")
    assert main(["validate", str(case_path)]) == 1
    err = capsys.readouterr().err
    assert (
        "case.manifest.defects[0]: skipped_body (body #2 'ghost_part'): no solids transferred"
        in err
    )
    assert "case.manifest.defects[1]: merged_body (body #0 'magnet_body'): solids merged" in err

    clean_path = _write(tmp_path, _case_doc(_manifest()), "clean")
    assert main(["validate", str(clean_path)]) == 0


@pytest.mark.parametrize(
    "argv_tail",
    [
        ["run"],
        ["solve", "--points", "0,0,0.5"],
        ["report"],
        ["converge"],
    ],
    ids=["run", "solve", "report", "converge"],
)
def test_consumers_refuse_a_defect_case_with_exit_one_and_write_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv_tail: list[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest([SKIPPED])), "refused")
    rc = main([argv_tail[0], str(case_path), *argv_tail[1:]])
    cap = capsys.readouterr()

    assert rc == 1
    assert cap.out == ""
    assert (
        f"magwave {argv_tail[0]}: case 'dipole_axis_Bz' carries 1 CAD import defect: "
        "skipped_body (body #2 'ghost_part'): no solids transferred. Nothing was solved. "
        "--allow-cad-defects overrides."
    ) in cap.err
    json_path, csv_path = _results(tmp_path, "refused")
    assert not json_path.exists()
    assert not csv_path.exists()


def test_gui_refuses_a_defect_case_before_launching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("PySide6")
    import magwave.gui

    def _must_not_launch(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("gui must not launch for a defect case")

    monkeypatch.setattr(magwave.gui, "launch_gui", _must_not_launch)
    case_path = _write(tmp_path, _case_doc(_manifest([SKIPPED])), "gui_refused")
    rc = main(["gui", str(case_path)])
    cap = capsys.readouterr()
    assert rc == 1
    assert "carries 1 CAD import defect" in cap.err


def test_allow_cad_defects_permits_the_run_and_stamps_both_artefacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dirty = _manifest([SKIPPED, Defect(kind="merged_body", detail="solids merged", body_index=0)])
    case_path = _write(tmp_path, _case_doc(dirty), "allowed")
    rc = main(["run", str(case_path), "--allow-cad-defects"])
    cap = capsys.readouterr()

    assert rc == 0
    json_path, csv_path = _results(tmp_path, "allowed")
    assert json_path.exists() and csv_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["manifest"]["attestation"] == "defects_allowed_by_cli"
    assert payload["manifest_attested"] is False
    assert [d["kind"] for d in payload["manifest"]["defects"]] == ["skipped_body", "merged_body"]

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "# cad defects: 2 (allowed by --allow-cad-defects)" in csv_text.splitlines()

    defect_lines = [line for line in cap.err.splitlines() if "body #" in line]
    assert len(defect_lines) == 2
    assert any("skipped_body" in line for line in defect_lines)
    assert any("merged_body" in line for line in defect_lines)


def test_allow_cad_defects_is_refused_where_it_does_not_apply(tmp_path: Path) -> None:
    case_path = _write(tmp_path, _case_doc(None), "plain")
    for argv in (
        ["validate", str(case_path)],
        ["bench"],
        ["import", str(case_path)],
        ["gui", str(case_path)],
    ):
        with pytest.raises(SystemExit):
            main([*argv, "--allow-cad-defects"])


def test_clean_manifest_case_still_solves_with_unchanged_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _manifest(roles=("permanent_magnet", "air"))
    with_manifest = _write(tmp_path, _case_doc(manifest), "with_manifest")
    without = _write(tmp_path, _case_doc(None), "without_manifest")

    assert main(["run", str(with_manifest)]) == 0
    first = json.loads(_results(tmp_path, "with_manifest")[0].read_text(encoding="utf-8"))
    capsys.readouterr()
    assert main(["run", str(without)]) == 0
    second = json.loads(_results(tmp_path, "without_manifest")[0].read_text(encoding="utf-8"))
    capsys.readouterr()

    assert first["samples"] == second["samples"]
    assert first["engine"] == second["engine"]


# --------------------------------------------------------------------------------------
# B. the engine contract
# --------------------------------------------------------------------------------------
def test_every_defect_kind_surfaces_as_a_problem_in_every_engine() -> None:
    for kind in DEFECT_KINDS:
        manifest = _manifest([Defect(kind=kind, detail=f"{kind} detail", body_index=0)])
        case = Case.from_dict(_case_doc(manifest))
        for engine in (MagpylibEngine(), Fem2dEngine()):
            problems = [p for p in engine.validate(case) if p.code == E_CAD_MANIFEST_DEFECTS]
            assert len(problems) == 1, (kind, engine.capabilities().engine_id)
            assert kind in problems[0].message
            assert "body #0 'magnet_body'" in problems[0].message


def test_defect_severity_matches_the_brief() -> None:
    errors = {"skipped_body", "open_shell", "imported_as_shell"}
    warnings = {"merged_body", "non_manifold_edge"}
    for kind in errors | warnings:
        manifest = _manifest([Defect(kind=kind, detail=f"{kind} detail", body_index=0)])
        case = Case.from_dict(_case_doc(manifest))
        problems = [p for p in MagpylibEngine().validate(case) if p.code == E_CAD_MANIFEST_DEFECTS]
        assert problems[0].severity == ("error" if kind in errors else "warning"), kind

        fem_problems = [p for p in Fem2dEngine().validate(case) if p.code == E_CAD_MANIFEST_DEFECTS]
        assert fem_problems[0].severity == "warning", kind


def test_clean_manifest_case_has_no_defect_problems() -> None:
    case = Case.from_dict(_case_doc(_manifest(roles=("permanent_magnet", "air"))))
    for engine in (MagpylibEngine(), Fem2dEngine()):
        assert [p for p in engine.validate(case) if p.code == E_CAD_MANIFEST_DEFECTS] == []


@pytest.mark.parametrize("role", ["air", "permeable_solid", "coil_volume", "symmetry_plane"])
def test_force_probe_with_any_manifest_bodies_is_refused_regardless_of_role(role: str) -> None:
    manifest = _manifest(roles=("permanent_magnet", role))
    case = Case.from_dict(_case_doc(manifest, force_probe=True))

    codes = {p.code for p in MagpylibEngine().validate(case)}
    assert E_UNSUPPORTED_FORCE_MANIFEST in codes, role
    with pytest.raises(EngineError) as excinfo:
        MagpylibEngine().solve(case)
    assert E_UNSUPPORTED_FORCE_MANIFEST in str(excinfo.value)


def test_force_probe_permeable_refusals_are_unchanged() -> None:
    permeable = _manifest(roles=("permanent_magnet", "permeable_solid"))
    case = Case.from_dict(_case_doc(permeable, force_probe=True))
    codes = {p.code for p in MagpylibEngine().validate(case)}
    assert E_UNSUPPORTED_FORCE_PERMEABLE in codes
    assert E_UNSUPPORTED_FORCE_MANIFEST in codes


def test_force_probe_without_a_manifest_keeps_todays_refusal() -> None:
    case = Case.from_dict(_case_doc(None, force_probe=True))
    codes = {p.code for p in MagpylibEngine().validate(case)}
    assert E_UNSUPPORTED_QUANTITY in codes
    assert E_UNSUPPORTED_FORCE_MANIFEST not in codes


def test_cli_refuses_a_force_probe_over_a_manifest_labelled_air(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _manifest(roles=("permanent_magnet", "air"))
    case_path = _write(tmp_path, _case_doc(manifest, force_probe=True), "force_air")
    rc = main(["run", str(case_path)])
    cap = capsys.readouterr()
    assert rc == 2
    assert E_UNSUPPORTED_FORCE_MANIFEST in cap.err
    json_path, csv_path = _results(tmp_path, "force_air")
    assert not json_path.exists()
    assert not csv_path.exists()


# --------------------------------------------------------------------------------------
# C. tamper evidence
# --------------------------------------------------------------------------------------
def _attested_manifest(defects: list[Defect] | None = None) -> Manifest:
    return stamp_import_digest(_manifest(defects), SOURCE_SHA)


def test_stamped_manifest_round_trips_and_verifies() -> None:
    manifest = _attested_manifest([SKIPPED])
    payload = json.loads(manifest.to_json())
    assert len(payload["import_digest"]) == 64
    assert payload["source_sha256"] == SOURCE_SHA
    case = Case.from_dict(_case_doc(Manifest.from_dict(payload)))
    assert case.manifest is not None
    assert case.manifest.import_digest == payload["import_digest"]


def test_stamp_rejects_a_malformed_source_digest() -> None:
    with pytest.raises(ValueError):
        stamp_import_digest(_manifest(), "not-a-sha256")


def test_emptying_the_defects_of_an_imported_manifest_is_detected(tmp_path: Path) -> None:
    manifest = _attested_manifest([SKIPPED])
    doc = _case_doc(manifest)
    doc["manifest"]["defects"] = []

    with pytest.raises(CaseError) as excinfo:
        Case.from_dict(doc)
    message = str(excinfo.value)
    assert "case.manifest.import_digest" in message
    assert "manifest does not match its import (edited after import)" in message

    case_path = _write(tmp_path, doc, "tampered")
    assert main(["run", str(case_path)]) == 1
    json_path, csv_path = _results(tmp_path, "tampered")
    assert not json_path.exists()
    assert not csv_path.exists()


def test_editing_a_defect_detail_is_detected() -> None:
    doc = _case_doc(_attested_manifest([SKIPPED]))
    doc["manifest"]["defects"][0]["detail"] = "nothing to see here"
    with pytest.raises(CaseError, match="import_digest"):
        Case.from_dict(doc)


def test_untouched_imported_manifest_solves_and_carries_no_unattested_stamp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _attested_manifest()
    case_path = _write(tmp_path, _case_doc(manifest), "attested")
    assert main(["run", str(case_path)]) == 0
    capsys.readouterr()
    payload = json.loads(_results(tmp_path, "attested")[0].read_text(encoding="utf-8"))
    assert "manifest" not in payload
    assert "manifest_attested" not in payload


def test_hand_authored_manifest_still_solves_and_is_marked_unattested(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest()), "unattested")
    assert main(["run", str(case_path)]) == 0
    capsys.readouterr()
    json_path, _ = _results(tmp_path, "unattested")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["manifest_attested"] is False
    assert payload["manifest"]["attestation"] == "unattested"
    assert payload["manifest"]["defects"] == []


def test_solve_prints_one_line_for_an_unattested_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write(tmp_path, _case_doc(_manifest()), "handwritten_solve")
    assert main(["solve", str(case_path), "--points", "0,0,0.5"]) == 0
    err = capsys.readouterr().err
    assert sum("manifest is unattested" in line for line in err.splitlines()) == 1
