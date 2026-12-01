"""Results artefact manifest provenance checks (issue #45)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from magwave.cad.manifest import Body, Defect, Manifest, stamp_import_digest
from magwave.cli import main

ROOT = Path(__file__).resolve().parents[1]
DIPOLE_EXAMPLE = ROOT / "examples" / "solve-dipole.json"

SOURCE_SHA = hashlib.sha256(b"fake step bytes for manifest provenance tests").hexdigest()
ADVISORY = Defect(
    kind="unnamed_body",
    detail="generic placeholder name 'SOLID' in STEP metadata",
    body_index=2,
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


def _attested_manifest(defects: list[Defect] | None = None) -> Manifest:
    manifest = Manifest(
        path="assy.step",
        format="step",
        units="mm",
        bodies=[_body(0, "magnet_body", "permanent_magnet"), _body(2, None, "air")],
        defects=list(defects or []),
        warnings=[],
    )
    return stamp_import_digest(manifest, SOURCE_SHA)


def _write_case(tmp_path: Path, manifest: Manifest, name: str) -> Path:
    doc = json.loads(DIPOLE_EXAMPLE.read_text(encoding="utf-8"))
    doc["manifest"] = manifest.to_dict()
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _results(tmp_path: Path, stem: str) -> tuple[Path, Path]:
    return (tmp_path / f"{stem}.results.json", tmp_path / f"{stem}.results.csv")


def test_attested_advisory_case_records_the_defect_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write_case(tmp_path, _attested_manifest([ADVISORY]), "attested_advisory")
    rc = main(["run", str(case_path)])
    _ = capsys.readouterr()

    assert rc == 0
    json_path, _ = _results(tmp_path, "attested_advisory")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["manifest_attested"] is True
    assert payload["manifest"]["attestation"] is None
    assert payload["manifest"]["attested"] is True
    assert payload["manifest"]["defects"] == [ADVISORY.to_dict()]
    assert payload["manifest"]["defects"][0]["kind"] == "unnamed_body"
    assert payload["manifest"]["defects"][0]["body_index"] == 2


def test_allow_cad_defects_records_defects_as_before(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write_case(tmp_path, _attested_manifest([ADVISORY]), "attested_allowed")
    rc = main(["run", str(case_path), "--allow-cad-defects"])
    _ = capsys.readouterr()

    assert rc == 0
    json_path, csv_path = _results(tmp_path, "attested_allowed")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["manifest"]["attestation"] == "defects_allowed_by_cli"
    assert payload["manifest"]["attested"] is True
    assert payload["manifest_attested"] is True
    assert payload["manifest"]["defects"] == [ADVISORY.to_dict()]

    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert "# cad defects: 1 (allowed by --allow-cad-defects)" in csv_lines
    assert not any(line.startswith("# manifest_") for line in csv_lines)


def test_clean_attested_case_has_no_manifest_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write_case(tmp_path, _attested_manifest([]), "attested_clean")
    rc = main(["run", str(case_path)])
    _ = capsys.readouterr()

    assert rc == 0
    json_path, csv_path = _results(tmp_path, "attested_clean")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(payload) == {"app_version", "case", "engine", "samples", "schema", "units"}

    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert not any(line.startswith("# manifest_") for line in csv_lines)
    assert not any(line.startswith("# cad defects") for line in csv_lines)


def test_csv_records_the_same_decision_as_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case_path = _write_case(tmp_path, _attested_manifest([ADVISORY]), "attested_csv")
    rc = main(["run", str(case_path)])
    _ = capsys.readouterr()

    assert rc == 0
    json_path, csv_path = _results(tmp_path, "attested_csv")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()

    sha_index = next(i for i, line in enumerate(csv_lines) if line.startswith("# case_sha256: "))
    assert csv_lines[sha_index + 1] == "# manifest_attested: true"
    assert csv_lines[sha_index + 2] == "# manifest_defects: 1 (advisory: unnamed_body)"
    assert csv_lines[sha_index + 3] == "x_m,y_m,z_m,Bx_T,By_T,Bz_T,Bmag_T"
    assert not any(line.startswith("# cad defects") for line in csv_lines)

    assert payload["manifest_attested"] is True
    assert [defect["kind"] for defect in payload["manifest"]["defects"]] == ["unnamed_body"]
