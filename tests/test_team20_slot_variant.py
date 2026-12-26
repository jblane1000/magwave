"""Fast no-Docker unit tests for the TEAM 20 round-11 top-yoke slot variant (V1) tool."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_polefield_round6 as round6  # noqa: E402
import team20_polefield_round7 as round7  # noqa: E402
import team20_slot_variant as slot  # noqa: E402


def _shipped_path() -> Path:
    return slot.round3.TEAM20_CASE_PATH


def _load_shipped_text() -> str:
    return _shipped_path().read_text(encoding="utf-8")


def _load_shipped_dict() -> dict[str, Any]:
    return json.loads(_load_shipped_text())


def _make_record(
    *,
    tag: str = "V1",
    study: str = "slotvariant",
    variant: str = "V1",
    elements: int = 72000,
    nodes: int = 77500,
    pole_axial_cells: int = 25,
    pole_exact_bz: float = -1.730000,
    pole_mean_bz: float = -1.730100,
    pole_mean_bz_refined: float = -1.730050,
    yoke_mean_bz: float | None = 0.850000,
    elmer_nodal_force_z: float = -55.100000,
    vtu_nodal_force_sum_z: float = -55.101000,
    maxwell_force_z: float = -54.400000,
    maxwell_force_refined_z: float = -54.410000,
    maxwell_quadrature_rel_delta: float = 0.00018,
    maxwell_force_faces: dict[str, float] | None = None,
    maxwell_force_face_in_steel: dict[str, bool] | None = None,
    magnetic_field_energy_j: float = 4.600000,
    magnetic_coenergy_j: float = 5.950000,
    electric_field_energy_j: float = 0.0,
    iterations: int = 8,
    max_iterations: int = 40,
    final_relative_residual: float = 3.210e-6,
    wall_time_s: float = 142.35,
) -> dict[str, Any]:
    faces = (
        maxwell_force_faces
        if maxwell_force_faces is not None
        else {
            "z_min": maxwell_force_z - 1.2,
            "z_max": 0.4,
            "x_min": 0.6,
            "x_max": 0.7,
            "y_min": -0.25,
            "y_max": -0.25,
        }
    )
    in_steel = (
        maxwell_force_face_in_steel
        if maxwell_force_face_in_steel is not None
        else {
            "z_min": False,
            "z_max": False,
            "x_min": False,
            "x_max": False,
            "y_min": False,
            "y_max": False,
        }
    )
    return {
        "study": study,
        "tag": tag,
        "variant": variant,
        "timestamp": "2026-12-26T12:00:00+00:00",
        "excitation_at": slot.BASE_EXCITATION_AT,
        "geometry": slot.GEOMETRY_DESC,
        "clearance_policy": slot.CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
        "elements": elements,
        "nodes": nodes,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "pole_axial_cells": pole_axial_cells,
        "pole_axial_mean_m": 0.003864,
        "wall_time_s": wall_time_s,
        "iterations": iterations,
        "max_iterations": max_iterations,
        "final_relative_residual": final_relative_residual,
        "converged": True,
        "electric_field_energy_j": electric_field_energy_j,
        "magnetic_field_energy_j": magnetic_field_energy_j,
        "magnetic_coenergy_j": magnetic_coenergy_j,
        "energy_method": slot.ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [0.01, -0.02, elmer_nodal_force_z],
        "elmer_nodal_force_z": elmer_nodal_force_z,
        "vtu_nodal_force_sum_n": [0.01, -0.02, vtu_nodal_force_sum_z],
        "vtu_nodal_force_sum_z": vtu_nodal_force_sum_z,
        "nodal_method": slot.NODAL_METHOD_DESC,
        "maxwell_box": [[-0.0145, 0.0145], [-0.007, 0.007], [0.0258, 0.127]],
        "maxwell_samples": [9, 5],
        "maxwell_force_n": [0.05, -0.04, maxwell_force_z],
        "maxwell_force_z": maxwell_force_z,
        "maxwell_force_refined_z": maxwell_force_refined_z,
        "maxwell_quadrature_rel_delta": maxwell_quadrature_rel_delta,
        "maxwell_mu_model": "mu0 in air; secant B/H from steel-team20",
        "maxwell_force_faces": faces,
        "maxwell_force_face_in_steel": in_steel,
        "yoke_mean_bz": yoke_mean_bz,
        "yoke_mean_bz_refined": yoke_mean_bz,
        "yoke_mean_bz_rel_delta": 0.0,
        "pole_exact_bz": pole_exact_bz,
        "pole_exact_quadrature_orders": [1, 2, 3, 4],
        "pole_exact_quadrature_values": [
            pole_exact_bz + 1.0e-5,
            pole_exact_bz,
            pole_exact_bz,
            pole_exact_bz,
        ],
        "pole_exact_quadrature_max_rel_delta": 1.5e-15,
        "pole_exact_quadrature_bound": slot.QUADRATURE_REL_BOUND,
        "pole_exact_vs_sampled_rel_delta": 0.00006,
        "pole_exact_vs_refined_rel_delta": 0.00003,
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_refined": pole_mean_bz_refined,
        "pole_refined_bz": pole_mean_bz_refined,
        "pole_mean_bz_rel_delta": 0.00003,
        "exact_method": slot.EXACT_METHOD_DESC,
        "image_digest": "sha256:deadbeef",
        "solver_version": "Elmer 9.0",
        "top_plate_volume_shipped_mm3": slot.SHIPPED_TOP_PLATE_MM3,
        "top_plate_volume_variant_mm3": slot.VARIANT_TOP_PLATES_MM3,
        "removed_slot_volume_mm3": slot.REMOVED_SLOT_MM3,
    }


def test_reexports_and_constants() -> None:
    """Re-exported round-6/7 helpers and key constants match the study specification."""
    assert slot.exact_surface_mean is round7.exact_surface_mean
    assert slot.compute_pole_field_metrics is round7.compute_pole_field_metrics
    assert slot.decorate_study_sif is round6.decorate_study_sif
    assert slot._require_finite_positive is round6._require_finite_positive
    assert slot.STUDY == "slotvariant"
    assert slot.VARIANT == "V1"
    assert pytest.approx(0.027, abs=1e-12) == slot.SLOT_WIDTH_M
    assert pytest.approx(-0.0135, abs=1e-12) == slot.SLOT_X_LO
    assert pytest.approx(0.0135, abs=1e-12) == slot.SLOT_X_HI


def test_build_variant_dict_diff_and_volumes() -> None:
    """build_variant_case_dict alters only yoke boxes and preserves all other fields."""
    shipped = _load_shipped_dict()
    shipped_snapshot = copy.deepcopy(shipped)
    yoke_idx = next(
        idx for idx, reg in enumerate(shipped["assembly"]["regions"]) if reg["name"] == "yoke"
    )

    variant = slot.build_variant_case_dict(shipped)
    assert shipped == shipped_snapshot

    paths = slot.diff_paths(shipped, variant)
    assert paths == [("assembly", "regions", yoke_idx, "boxes")]

    expected_boxes = [
        [-0.0635, 0.0635, -0.0125, 0.0125, 0.0, 0.025],
        [-0.0635, -0.0135, -0.0125, 0.0125, 0.125, 0.15],
        [0.0135, 0.0635, -0.0125, 0.0125, 0.125, 0.15],
        [0.0385, 0.0635, -0.0125, 0.0125, 0.025, 0.125],
        [-0.0635, -0.0385, -0.0125, 0.0125, 0.025, 0.125],
    ]
    assert variant["assembly"]["regions"][yoke_idx]["boxes"] == expected_boxes

    for idx, (s_reg, v_reg) in enumerate(
        zip(shipped["assembly"]["regions"], variant["assembly"]["regions"], strict=True)
    ):
        if idx != yoke_idx:
            assert v_reg == s_reg
    for key in (
        "name",
        "description",
        "sources",
        "averages",
        "probes",
        "expected",
        "tolerance",
        "units",
        "frame",
        "schema",
    ):
        assert variant[key] == shipped[key]

    vols = slot.decomposition_volumes_mm3()
    assert vols["shipped_top_plate_mm3"] == pytest.approx(79375.0, rel=1e-9)
    assert vols["variant_top_plates_mm3"] == pytest.approx(62500.0, rel=1e-9)
    assert vols["removed_mm3"] == pytest.approx(16875.0, rel=1e-9)
    assert vols["slot_mm3"] == pytest.approx(16875.0, rel=1e-9)
    assert vols["removed_equals_slot"] is True


def test_validate_variant_case_and_failures() -> None:
    """validate_variant_case accepts V1 and rejects shipped or malformed variants."""
    shipped_text = _load_shipped_text()
    shipped_case = Case.from_json(shipped_text)
    variant_case = slot.build_variant_case(shipped_text)

    vols = slot.validate_variant_case(variant_case)
    assert vols["removed_equals_slot"] is True

    with pytest.raises(ValueError, match="5 boxes"):
        slot.validate_variant_case(shipped_case)

    assert variant_case.assembly is not None
    # One split top box still covering the slot -> must fail (bypass __post_init__ overlap check
    # so validate_variant_case itself exercises the unsplit-box guard).
    yoke_reg = next(reg for reg in variant_case.assembly.regions if reg.name == "yoke")
    bad_yoke = replace(yoke_reg)
    object.__setattr__(
        bad_yoke,
        "boxes",
        (
            yoke_reg.boxes[0],
            (-0.0635, 0.0635, -0.0125, 0.0125, 0.125, 0.15),
            yoke_reg.boxes[2],
            yoke_reg.boxes[3],
            yoke_reg.boxes[4],
        ),
    )
    bad_assembly = replace(variant_case.assembly)
    object.__setattr__(
        bad_assembly,
        "regions",
        tuple(bad_yoke if reg.name == "yoke" else reg for reg in variant_case.assembly.regions),
    )
    bad_covering = replace(variant_case, assembly=bad_assembly)
    with pytest.raises(ValueError, match="unsplit"):
        slot.validate_variant_case(bad_covering)

    # Wrong slot width -> must fail.
    bad_width = replace(
        variant_case,
        assembly=replace(
            variant_case.assembly,
            regions=tuple(
                replace(
                    reg,
                    boxes=(
                        reg.boxes[0],
                        (-0.0635, -0.0145, -0.0125, 0.0125, 0.125, 0.15),
                        (0.0145, 0.0635, -0.0125, 0.0125, 0.125, 0.15),
                        reg.boxes[3],
                        reg.boxes[4],
                    ),
                )
                if reg.name == "yoke"
                else reg
                for reg in variant_case.assembly.regions
            ),
        ),
    )
    with pytest.raises(ValueError, match="left split top plate"):
        slot.validate_variant_case(bad_width)

    # Missing yoke region -> must fail.
    no_yoke = replace(
        variant_case,
        assembly=replace(
            variant_case.assembly,
            regions=tuple(reg for reg in variant_case.assembly.regions if reg.name != "yoke"),
        ),
    )
    with pytest.raises(ValueError, match="yoke"):
        slot.validate_variant_case(no_yoke)


def test_write_variant_and_cli_build(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """write_variant and CLI build write V1 outside examples/ and refuse examples/."""
    shipped_path = _shipped_path()
    before_bytes = shipped_path.read_bytes()

    out_path = tmp_path / "nested" / "team20-v1.json"
    info = slot.write_variant(out_path)
    assert out_path.exists()
    assert info["volumes"]["removed_equals_slot"] is True
    loaded = Case.from_json(out_path.read_text(encoding="utf-8"))
    slot.validate_variant_case(loaded)
    assert shipped_path.read_bytes() == before_bytes

    # Refuse overwriting the shipped example file directly.
    with pytest.raises(ValueError, match="refusing"):
        slot.write_variant(shipped_path)
    assert shipped_path.read_bytes() == before_bytes

    # Refuse writing any file inside examples/.
    in_examples = shipped_path.parent / "should-not-be-created.json"
    with pytest.raises(ValueError, match="example directory"):
        slot.write_variant(in_examples)
    assert not in_examples.exists()
    assert shipped_path.read_bytes() == before_bytes

    # CLI build success.
    cli_out = tmp_path / "cli-v1.json"
    rc = slot.main(["build", "--out", str(cli_out)])
    out = capsys.readouterr().out
    assert rc == 0
    assert cli_out.exists()
    for token in ("79375", "62500", "16875"):
        assert token in out
    assert shipped_path.read_bytes() == before_bytes

    # CLI build refusal pointing at shipped example.
    rc_bad = slot.main(["build", "--out", str(shipped_path)])
    err = capsys.readouterr().err
    assert rc_bad == 1
    assert "ERROR:" in err
    assert shipped_path.read_bytes() == before_bytes


def test_compute_yoke_mean_bz() -> None:
    """compute_yoke_mean_bz samples the declared yoke_mean_Bz grid and z component."""
    case = slot.build_variant_case(_load_shipped_text())
    gx = np.array([-0.1, 0.0, 0.0385, 0.0635, 0.1], dtype=np.float64)
    gy = np.array([-0.05, -0.0125, 0.0125, 0.05], dtype=np.float64)
    gz = np.array([0.0, 0.05, 0.1, 0.2], dtype=np.float64)
    b_nodal = np.zeros((gx.size, gy.size, gz.size, 3), dtype=np.float64)
    b_nodal[:, :, :, 0] = 3.0
    b_nodal[:, :, :, 1] = -2.0
    # Linear in z: Bz(z) = 1.0 + 4.0 * z -> at z = 0.075 m, Bz = 1.3 T
    b_nodal[:, :, :, 2] = 1.0 + 4.0 * gz[None, None, :]

    val = slot.compute_yoke_mean_bz(case, {"x": gx, "y": gy, "z": gz}, b_nodal.reshape(-1, 3))
    assert val == pytest.approx(1.3, rel=1e-12)

    no_avg = replace(case, averages=tuple(a for a in case.averages if a.name != "yoke_mean_Bz"))
    with pytest.raises(ValueError, match="yoke_mean_Bz"):
        slot.compute_yoke_mean_bz(no_avg, {"x": gx, "y": gy, "z": gz}, b_nodal.reshape(-1, 3))


def test_decision_verdict_and_gate_arithmetic() -> None:
    """Decision rule boundaries, arithmetic, gate band, and validation behave as declared."""
    for fz in (52.2, 54.4, 55.9):
        res = slot.decision_verdict(fz)
        assert res["rule"] == "slot_explains"
        assert res["text"] == "Slot explains it"
        assert res["change_n"] == pytest.approx(abs(fz - 77.2215), abs=1e-9)
        assert res["change_frac"] == pytest.approx(abs(fz - 77.2215) / 77.2215, abs=1e-12)

    for fz in (51.9, 60.0, 66.0):
        res = slot.decision_verdict(fz)
        assert res["rule"] == "moves_not_enough"
        assert res["text"] == "Moves it, not enough"

    for fz in (76.0, 77.2215, 80.0):
        res = slot.decision_verdict(fz)
        assert res["rule"] == "not_cause"
        assert res["text"] == "Slot is not the cause"
        assert res["change_frac"] < 0.05

    for fz in (70.0, 90.0):
        res = slot.decision_verdict(fz)
        assert res["rule"] == "no_rule"
        assert res["text"] == "No pre-declared rule fired"
        assert res["change_frac"] >= 0.05

    for bad in (-1.0, float("nan"), float("inf"), True, "54.4"):
        with pytest.raises(ValueError):
            slot.decision_verdict(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            slot.gate_arithmetic(bad)  # type: ignore[arg-type]

    g_ref = slot.gate_arithmetic(54.4)
    assert g_ref["band_n"] == pytest.approx((51.68, 57.12), abs=1e-12)
    assert g_ref["rel_error"] == pytest.approx(0.0, abs=1e-12)
    assert g_ref["within_gate"] is True

    g_base = slot.gate_arithmetic(77.2215)
    assert g_base["rel_error"] == pytest.approx((77.2215 - 54.4) / 54.4, rel=1e-12)
    assert g_base["within_gate"] is False


def test_format_record_block() -> None:
    """format_record_block includes all required fields and prints n/a for missing keys."""
    rec = _make_record()
    block = slot.format_record_block(rec)
    for token in (
        "=== TEAM 20 Round-11 Study [slotvariant]: V1 ===",
        "variant",
        "V1",
        "geometry",
        "72000 hexes, 77500 nodes",
        "pole_axial_cells=25",
        "pole_axial_mean_m=0.003864 m",
        "converged=True",
        "iterations=8",
        "max_iterations=40",
        "3.210e-06",
        "-1.730000 T",
        "n=1:",
        "n=4:",
        "declared_9x5=-1.730100 T",
        "refined_17x9=-1.730050 T",
        "+0.850000 T",
        "-55.100000 N",
        "-55.101000 N",
        "z=-54.400000 N",
        "refined_z=-54.410000 N",
        "quadrature_rel_delta=0.0180%",
        "z_min",
        "z_max",
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "in_steel=False",
        "4.600000E+00 J",
        "5.950000E+00 J",
        "0.000000E+00 J",
        "clearance_policy",
        "exact_method",
        "energy_method",
        "nodal_method",
        "sha256:deadbeef",
        "Elmer 9.0",
    ):
        assert token in block

    minimal = slot.format_record_block({"study": "slotvariant", "tag": "min"})
    assert "=== TEAM 20 Round-11 Study [slotvariant]: min ===" in minimal
    assert "n/a" in minimal


def test_analyse_record_and_verdicts() -> None:
    """analyse_record prints baseline deltas, face table, gate arithmetic, and verdicts."""
    rec_in = _make_record(maxwell_force_z=-54.400000)
    report_in = slot.analyse_record(rec_in)
    assert (
        "## TEAM 20 round-11 top-yoke slot variant (V1) vs shipped baseline (3000 AT)" in report_in
    )
    assert "verdict: Slot explains it" in report_in
    assert "54.4 N" in report_in
    assert "51.68" in report_in
    assert "57.12" in report_in
    assert "52.2-55.9" in report_in
    assert "77.2215 N" in report_in
    assert "41.95%" in report_in
    for face in ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max", "total"):
        assert f"| {face} |" in report_in
    # Verify exact delta strings for key rows.
    assert f"{-1.730000 - (-1.744407):+.6f}" in report_in
    assert f"{-54.400000 - (-77.221452):+.6f}" in report_in
    assert f"{-55.100000 - (-90.781160):+.6f}" in report_in
    assert f"{4.600000 - 4.881562:+.6f}" in report_in
    assert f"{5.950000 - 6.250035:+.6f}" in report_in

    report_not_cause = slot.analyse_record(_make_record(maxwell_force_z=-77.0))
    assert "verdict: Slot is not the cause" in report_not_cause

    report_moves = slot.analyse_record(_make_record(maxwell_force_z=-60.0))
    assert "verdict: Moves it, not enough" in report_moves

    minimal_report = slot.analyse_record({"study": "slotvariant", "tag": "empty"})
    assert "n/a" in minimal_report
    assert "verdict: n/a" in minimal_report


def test_cli_help_and_report(tmp_path: Path) -> None:
    """CLI --help works for all subcommands; report handles valid, tag, missing, and bad JSON."""
    tool = str(TOOLS_DIR / "team20_slot_variant.py")
    for args in (["--help"], ["build", "--help"], ["run", "--help"], ["report", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"

    valid = tmp_path / "records.json"
    valid.write_text(
        json.dumps(
            [
                _make_record(tag="early", maxwell_force_z=-77.0),
                _make_record(tag="latest", maxwell_force_z=-54.4),
            ]
        ),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, tool, "report", "--records", str(valid)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert "verdict: Slot explains it" in proc_ok.stdout

    proc_tag = subprocess.run(
        [sys.executable, tool, "compare", "--records", str(valid), "--tag", "early"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tag.returncode == 0
    assert "verdict: Slot is not the cause" in proc_tag.stdout

    proc_missing_tag = subprocess.run(
        [sys.executable, tool, "report", "--records", str(valid), "--tag", "nope"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing_tag.returncode == 1
    assert "ERROR:" in proc_missing_tag.stderr

    proc_missing_file = subprocess.run(
        [sys.executable, tool, "report", "--records", str(tmp_path / "absent.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing_file.returncode == 1
    assert "ERROR:" in proc_missing_file.stderr

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, tool, "report", "--records", str(bad_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert "ERROR:" in proc_bad.stderr


def test_run_guards_without_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run validates inputs and env gate before Docker and never touches the shipped example."""
    shipped_path = _shipped_path()
    before_bytes = shipped_path.read_bytes()

    variant_path = tmp_path / "v1.json"
    slot.write_variant(variant_path)
    out_records = tmp_path / "slot.json"

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called")

    monkeypatch.setattr(slot, "ensure_docker_image", _forbid_docker)

    # Without MAGWAVE_TEAM20_SOLVE=1 -> SKIP (exit 3), Docker untouched.
    monkeypatch.delenv("MAGWAVE_TEAM20_SOLVE", raising=False)
    rc_skip = slot.main(["run", "--case", str(variant_path), "--out", str(out_records)])
    out = capsys.readouterr().out
    assert rc_skip == 3
    assert "SKIP:" in out

    # With MAGWAVE_TEAM20_SOLVE=1 -> invalid inputs fail with exit 1 before Docker.
    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")

    rc_shipped = slot.main(["run", "--case", str(shipped_path), "--out", str(out_records)])
    assert rc_shipped == 1
    assert "ERROR:" in capsys.readouterr().err

    absent_path = tmp_path / "missing.json"
    rc_absent = slot.main(["run", "--case", str(absent_path), "--out", str(out_records)])
    assert rc_absent == 1
    assert "ERROR:" in capsys.readouterr().err

    bad_case = tmp_path / "bad-case.json"
    bad_case.write_text("{not valid json", encoding="utf-8")
    rc_bad = slot.main(["run", "--case", str(bad_case), "--out", str(out_records)])
    assert rc_bad == 1
    assert "ERROR:" in capsys.readouterr().err

    rc_iters = slot.main(
        ["run", "--case", str(variant_path), "--out", str(out_records), "--max-iterations", "0"]
    )
    assert rc_iters == 1
    assert "ERROR:" in capsys.readouterr().err

    rc_tag = slot.main(
        ["run", "--case", str(variant_path), "--out", str(out_records), "--tag", "  "]
    )
    assert rc_tag == 1
    assert "ERROR:" in capsys.readouterr().err

    # ElmerUnavailableError -> SKIP (exit 3).
    def _unavailable(*_args: Any, **_kwargs: Any) -> None:
        raise slot.ElmerUnavailableError("no docker")

    monkeypatch.setattr(slot, "ensure_docker_image", _unavailable)
    rc_unavail = slot.main(["run", "--case", str(variant_path), "--out", str(out_records)])
    out_unavail = capsys.readouterr().out
    assert rc_unavail == 3
    assert "SKIP:" in out_unavail

    assert not out_records.exists()
    assert shipped_path.read_bytes() == before_bytes
