"""Fast no-Docker unit tests for the TEAM 20 round-5 energy-derivative study tool."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from magwave.cases import Case, Coil, ExpectedValue, FrameSpec, Probe, UnitSpec
from magwave.engines.elmer.deck import assembly_sif
from magwave.engines.elmer.mesh import write_assembly_mesh
from magwave.materials import load_library

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_force_round3 as round3  # noqa: E402
import team20_force_round5 as round5  # noqa: E402

FORBIDDEN_ANALYSIS_TOKENS = ("54.4", "pass", "fail", "closed", "gate")


def _load_team20_case() -> Case:
    return Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))


def _build_real_team20_sif() -> str:
    case = _load_team20_case()
    assert case.assembly is not None
    regions = [(1, "Air", "air", None)]
    for idx, reg in enumerate(case.assembly.regions, start=2):
        regions.append((idx, reg.name, reg.role, reg.current_density))
    mat = load_library().get("steel-team20")
    return assembly_sif(
        regions=regions,
        steel_material=mat.name,
        bh_table=mat.bh_table,
        saturation_B=mat.saturation_B,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
        mesh_dir="mesh",
        material_model="nonlinear",
        max_iterations=40,
        nonlinear_tol=1e-5,
        linear_tolerance=1e-3,
        linear_max_iterations=4000,
        linear_solver_type="direct",
        linear_direct_method="mumps",
    )


def _assert_no_forbidden_tokens(text: str) -> None:
    lowered = text.lower()
    for token in FORBIDDEN_ANALYSIS_TOKENS:
        assert token not in lowered, f"forbidden token {token!r} found in output:\n{text}"


def _make_energy_record(
    *,
    tag: str,
    delta_m: float,
    coenergy_j: float,
    field_energy_j: float,
    electric_energy_j: float = 0.0,
    resolved: bool = False,
    side_cell_m: float | None = None,
    gap_layers: int | None = None,
    elements: int = 68850,
    nodes: int = 74060,
    pole_mean_bz: float = -1.75,
    iterations: int = 7,
    final_relative_residual: float = 4.783e-6,
    wall_time_s: float = 123.4,
    study: str = "energy",
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "study": study,
        "tag": tag,
        "delta_m": delta_m,
        "delta_mm": delta_m * 1000.0,
        "clearance_m": round5.INITIAL_CLEARANCE_M + delta_m,
        "excitation_at": round5.BASE_EXCITATION_AT,
        "resolved": resolved,
        "elements": elements,
        "nodes": nodes,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "pole_axial_cells": 25,
        "wall_time_s": wall_time_s,
        "converged": True,
        "iterations": iterations,
        "final_relative_residual": final_relative_residual,
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_rel_delta": 0.001,
        "electric_field_energy_j": electric_energy_j,
        "magnetic_field_energy_j": field_energy_j,
        "magnetic_coenergy_j": coenergy_j,
        "energy_method": round5.ENERGY_METHOD_DESC,
        "displacement": round5.DISPLACEMENT_DESC,
    }
    if resolved:
        rec["side_cell_m"] = (
            side_cell_m if side_cell_m is not None else round5.DEFAULT_SIDE_CELL_MM / 1000.0
        )
        rec["gap_layers"] = gap_layers if gap_layers is not None else round5.DEFAULT_GAP_LAYERS
    return rec


def test_decorate_energy_sif_real_deck_and_errors() -> None:
    """decorate_energy_sif raises output level to 10, adds energy keyword once, is idempotent."""
    base_sif = _build_real_team20_sif()
    assert "Max Output Level = 5" in base_sif
    assert "Separate Magnetic Energy" not in base_sif

    decorated = round5.decorate_energy_sif(base_sif)
    assert "Max Output Level = 5" not in decorated
    assert "Max Output Level = 10" in decorated
    assert decorated.count("Separate Magnetic Energy = Logical True") == 1
    assert '  Equation = "MGDynamicsCalc"\n  Separate Magnetic Energy = Logical True\n' in decorated

    # Idempotent: calling twice produces the exact same deck with one occurrence.
    redecorated = round5.decorate_energy_sif(decorated)
    assert redecorated == decorated
    assert redecorated.count("Separate Magnetic Energy = Logical True") == 1

    with pytest.raises(ValueError, match="Max Output Level = 5"):
        round5.decorate_energy_sif(base_sif.replace("Max Output Level = 5", "Max Output Level = 4"))

    with pytest.raises(ValueError, match="MGDynamicsCalc"):
        round5.decorate_energy_sif(
            base_sif.replace('Equation = "MGDynamicsCalc"', 'Equation = "X"')
        )


def test_parse_energy_values_valid_and_invalid() -> None:
    """parse_energy_values parses Fortran E/D exponents with extra whitespace and validates lines."""
    log = (
        "INFO:: Solver 2 starting\n"
        "MagnetoDynamicsCalcFields: Magnetic Field Energy:     4.881562E+00   \n"
        "MagnetoDynamicsCalcFields: Magnetic Coenergy:    6.250035D+00\n"
        "MagnetoDynamicsCalcFields: Electric Field Energy:    -1.250000e-09  \n"
    )
    e_j, u_j, w_j = round5.parse_energy_values(log)
    assert e_j == pytest.approx(-1.25e-9, rel=1e-12)
    assert u_j == pytest.approx(4.881562, rel=1e-12)
    assert w_j == pytest.approx(6.250035, rel=1e-12)

    no_electric = (
        "MagnetoDynamicsCalcFields: Magnetic Field Energy: 4.881562E+00\n"
        "MagnetoDynamicsCalcFields: Magnetic Coenergy: 6.250035E+00\n"
    )
    assert round5.parse_energy_values(no_electric) == pytest.approx((0.0, 4.881562, 6.250035))

    for bad_log in (
        "no energy lines here",
        "MagnetoDynamicsCalcFields: Magnetic Field Energy: 4.881562E+00\n",
        "MagnetoDynamicsCalcFields: Magnetic Coenergy: 6.250035E+00\n",
        (
            "MagnetoDynamicsCalcFields: Magnetic Field Energy: notanumber\n"
            "MagnetoDynamicsCalcFields: Magnetic Coenergy: 6.250035E+00\n"
        ),
        (
            "MagnetoDynamicsCalcFields: Magnetic Field Energy: 4.881562E+00\n"
            "MagnetoDynamicsCalcFields: Magnetic Coenergy: 6.250035E+00 extra\n"
        ),
        (
            "MagnetoDynamicsCalcFields: Magnetic Field Energy: 4.881562E+00\n"
            "MagnetoDynamicsCalcFields: Magnetic Coenergy: NaN\n"
        ),
        (
            "MagnetoDynamicsCalcFields: Electric Field Energy: abc\n"
            "MagnetoDynamicsCalcFields: Magnetic Field Energy: 4.881562E+00\n"
            "MagnetoDynamicsCalcFields: Magnetic Coenergy: 6.250035E+00\n"
        ),
    ):
        with pytest.raises(ValueError):
            round5.parse_energy_values(bad_log)


def test_displace_pole_axial() -> None:
    """displace_pole_axial shifts only pole z_min, keeps z_max=0.125, round-trips, and validates."""
    base = _load_team20_case()
    base_dict = base.to_dict()

    same = round5.displace_pole_axial(base, 0.0)
    assert same.to_dict() == base_dict

    for delta in (5.0e-5, -5.0e-5):
        moved = round5.displace_pole_axial(base, delta)
        round_tripped = Case.from_json(moved.to_json())
        assert round_tripped.to_dict() == moved.to_dict()

        moved_dict = moved.to_dict()
        pole_idx = next(
            i for i, reg in enumerate(base_dict["assembly"]["regions"]) if reg["name"] == "pole"
        )
        orig_box = base_dict["assembly"]["regions"][pole_idx]["boxes"][0]
        moved_box = moved_dict["assembly"]["regions"][pole_idx]["boxes"][0]
        assert moved_box[4] == pytest.approx(0.0266 + delta, abs=1e-15)
        assert moved_box[5] == 0.125

        # Confirm strictly only pole box z_min changed across the entire case document.
        patched = json.loads(json.dumps(moved_dict))
        patched["assembly"]["regions"][pole_idx]["boxes"][0][4] = orig_box[4]
        assert patched == base_dict

    for bad_delta in (True, False, math.nan, math.inf, -math.inf, -0.0016, -0.002, 0.1):
        with pytest.raises(ValueError):
            round5.displace_pole_axial(base, bad_delta)  # type: ignore[arg-type]

    no_assembly_case = Case(
        name="loop_only",
        description="case without assembly",
        sources=["analytic"],
        components=(Coil(name="loop", kind="loop", dims={"radius": 0.05}, current=1.0, turns=1),),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=(
            ExpectedValue(
                check="c",
                quantity="Bz",
                value=1.0,
                unit="T",
                tolerance=0.01,
                source="analytic",
            ),
        ),
        tolerance=0.01,
        units=UnitSpec(),
        frame=FrameSpec(),
    )
    with pytest.raises(ValueError, match="assembly"):
        round5.displace_pole_axial(no_assembly_case, 1.0e-5)


def test_build_displaced_case_and_mesh(tmp_path: Path) -> None:
    """build_displaced_case builds valid gap overrides accepted by write_assembly_mesh."""
    base = _load_team20_case()

    shipped, shipped_overrides = round5.build_displaced_case(base, 5.0e-5)
    assert shipped_overrides == ()
    assert shipped.assembly is not None

    res0, ov0 = round5.build_displaced_case(base, 0.0, resolved=True)
    assert ov0 == round3.build_gap_overrides(3, 0, 0)
    assert res0.assembly is not None

    with pytest.raises(ValueError, match="gap_layers"):
        round5.build_displaced_case(base, 0.0, gap_layers=0)
    with pytest.raises(ValueError, match="gap_layers"):
        round5.build_displaced_case(base, 0.0, gap_layers=True)  # type: ignore[arg-type]

    for label, delta_m, expected_next_face in (
        ("plus_005mm", 5.0e-5, 0.02665),
        ("minus_005mm", -5.0e-5, 0.02655),
        ("plus_020mm", 2.0e-4, 0.0267),
    ):
        case, overrides = round5.build_displaced_case(base, delta_m, resolved=True)
        assert case.assembly is not None
        assert len(overrides) == 1
        axis, lo, hi, cells = overrides[0]
        assert axis == 2
        assert lo == pytest.approx(0.025, abs=1e-12)
        assert hi == pytest.approx(expected_next_face, abs=1e-12)
        assert cells == 3

        assert case.assembly.element_size is not None
        mesh_info = write_assembly_mesh(
            tmp_path / label,
            regions=case.assembly.regions,
            outer_box=case.assembly.outer_box,
            element_size=case.assembly.element_size,
            layer_overrides=overrides,
        )
        assert mesh_info["elements"] > 0
        gz = [float(z) for z in mesh_info["axis_lines"]["z"]]
        displaced_pole_z0 = 0.0266 + delta_m
        assert any(abs(z - displaced_pole_z0) <= 1e-12 for z in gz)
        gap_lines = [z for z in gz if 0.025 - 1e-12 <= z <= expected_next_face + 1e-12]
        assert len(gap_lines) - 1 == 3


def test_central_difference_force_and_roundoff_bound() -> None:
    """central_difference_force computes +dW'/dz and -dU/dz with exact round-off bounds."""
    d = 5.0e-5
    plus_rec = {
        "magnetic_coenergy_j": 10.0 - 80.0 * d,
        "magnetic_field_energy_j": 8.0 + 50.0 * d,
    }
    minus_rec = {
        "magnetic_coenergy_j": 10.0 + 80.0 * d,
        "magnetic_field_energy_j": 8.0 - 50.0 * d,
    }
    res = round5.central_difference_force(plus_rec, minus_rec, d)
    assert res["delta_m"] == d
    assert res["fz_coenergy_n"] == pytest.approx(-80.0, rel=1e-11)
    assert res["fz_energy_n"] == pytest.approx(-50.0, rel=1e-11)

    # max(|W+|, |W-|) > 10 -> floor(log10) = 1 -> step = 1e-5 -> bound = 1e-5 / (2*d) = 0.1 N
    assert res["roundoff_bound_n"] == pytest.approx(1.0e-5 / (2.0 * d), rel=1e-12)
    # W = 6.25 -> floor(log10) = 0 -> step = 1e-6 -> bound = 1e-6 / (2*d) = 0.01 N
    assert round5.roundoff_force_bound(6.25, d) == pytest.approx(1.0e-6 / (2.0 * d), rel=1e-12)

    for bad_d in (0.0, -1.0e-5, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            round5.central_difference_force(plus_rec, minus_rec, bad_d)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            round5.roundoff_force_bound(6.25, bad_d)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        round5.roundoff_force_bound(math.nan, d)
    with pytest.raises(ValueError):
        round5.central_difference_force({"magnetic_field_energy_j": 1.0}, minus_rec, d)
    with pytest.raises(ValueError):
        round5.central_difference_force(
            {"magnetic_coenergy_j": 1.0, "magnetic_field_energy_j": math.inf}, minus_rec, d
        )


def test_analyse_energy_monotone_nonmonotone_selection_and_filtering() -> None:
    """analyse_energy handles monotone/non-monotone ladders, provenance, selection, and hygiene."""
    # (a) Monotone contracting ladder: F(d) = -80 + 1000 * d^2 -> exact order p = 2, Fz_extrap = -80
    records_monotone: list[dict[str, Any]] = []
    for label, d_mm in (("d025", 0.025), ("d050", 0.05), ("d100", 0.1)):
        d_m = d_mm / 1000.0
        fz = -80.0 + 1.0e9 * d_m * d_m
        records_monotone.append(
            _make_energy_record(
                tag=f"ship_{label}_p",
                delta_m=d_m,
                coenergy_j=6.25 + fz * d_m,
                field_energy_j=4.88 + 60.0 * d_m,
            )
        )
        records_monotone.append(
            _make_energy_record(
                tag=f"ship_{label}_m",
                delta_m=-d_m,
                coenergy_j=6.25 - fz * d_m,
                field_energy_j=4.88 - 60.0 * d_m,
            )
        )
    # (c) Zero-displacement provenance record
    records_monotone.append(
        _make_energy_record(
            tag="ship_zero",
            delta_m=0.0,
            coenergy_j=6.250035,
            field_energy_j=4.881562,
            wall_time_s=99.5,
        )
    )
    # Second mesh group (resolved)
    d_res = 5.0e-5
    records_monotone.extend(
        [
            _make_energy_record(
                tag="res_p",
                delta_m=d_res,
                coenergy_j=6.25 - 78.0 * d_res,
                field_energy_j=4.88 + 58.0 * d_res,
                resolved=True,
                elements=99640,
                nodes=106272,
            ),
            _make_energy_record(
                tag="res_m",
                delta_m=-d_res,
                coenergy_j=6.25 + 78.0 * d_res,
                field_energy_j=4.88 - 58.0 * d_res,
                resolved=True,
                elements=99640,
                nodes=106272,
            ),
        ]
    )
    # (f) Record from another study must be ignored
    records_monotone.append(
        _make_energy_record(
            tag="ignore_other",
            delta_m=5.0e-5,
            coenergy_j=100.0,
            field_energy_j=100.0,
            study="other",
        )
    )

    out_mono = round5.analyse_energy(records_monotone, delta_m=5.0e-5)
    assert out_mono.index("### Mesh group: shipped") < out_mono.index(
        "### Mesh group: resolved(side=1.75mm,gap=3)"
    )
    assert "ignore_other" not in out_mono
    assert "ship_zero" in out_mono
    assert "6.250035E+00" in out_mono
    assert "99.50 s" in out_mono
    assert "Observed order p = 2.000000" in out_mono
    assert "Richardson estimate Fz_extrap = -80.000000 N" in out_mono
    assert "Finest-pair difference" in out_mono
    assert "SELECTED [shipped]: delta = 0.05 mm" in out_mono
    assert "SELECTED [resolved(side=1.75mm,gap=3)]: delta = 0.05 mm" in out_mono
    _assert_no_forbidden_tokens(out_mono)

    # (b) Non-monotone ladder -> no observed order + spread in N and %
    records_nonmono: list[dict[str, Any]] = []
    for label, d_mm, fz in (("d025", 0.025, -75.0), ("d050", 0.05, -85.0), ("d100", 0.1, -79.0)):
        d_m = d_mm / 1000.0
        records_nonmono.append(
            _make_energy_record(
                tag=f"nm_{label}_p",
                delta_m=d_m,
                coenergy_j=6.25 + fz * d_m,
                field_energy_j=4.88 + 60.0 * d_m,
            )
        )
        records_nonmono.append(
            _make_energy_record(
                tag=f"nm_{label}_m",
                delta_m=-d_m,
                coenergy_j=6.25 - fz * d_m,
                field_energy_j=4.88 - 60.0 * d_m,
            )
        )
    out_nonmono = round5.analyse_energy(records_nonmono)
    assert "no observed order" in out_nonmono
    assert "observed spread = 10.000000 N" in out_nonmono
    assert "Measured delta window: [0.025, 0.1] mm" in out_nonmono
    _assert_no_forbidden_tokens(out_nonmono)

    # Only non-energy records -> explicit empty message
    assert (
        round5.analyse_energy(
            [
                _make_energy_record(
                    tag="x", delta_m=5e-5, coenergy_j=1.0, field_energy_j=1.0, study="other"
                )
            ]
        )
        == "ENERGY STUDY: no energy records found"
    )


def test_format_record_block() -> None:
    """format_record_block displays tag, delta, coenergy, and displacement convention cleanly."""
    rec = _make_energy_record(
        tag="ship_d050_p",
        delta_m=5.0e-5,
        coenergy_j=6.250035,
        field_energy_j=4.881562,
        electric_energy_j=0.0,
    )
    block = round5.format_record_block(rec)
    assert "TEAM 20 Round-5 Study [energy]: ship_d050_p" in block
    assert "+0.05 mm" in block
    assert "6.250035E+00 J" in block
    assert "4.881562E+00 J" in block
    assert round5.DISPLACEMENT_DESC in block
    assert "54.4" not in block


def test_cli_help_negative_delta_and_analyse(tmp_path: Path) -> None:
    """CLI --help exits 0, accepts negative --delta-mm, and handles missing/bad JSON."""
    tool = str(TOOLS_DIR / "team20_force_round5.py")
    for args in (["--help"], ["energy", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"
        if args == ["energy", "--help"]:
            assert "--delta-mm" in proc.stdout

    parser = round5.build_parser()
    ns_eq = parser.parse_args(
        ["energy", "--tag", "m", "--delta-mm=-0.05", "--out", str(tmp_path / "o.json")]
    )
    ns_sp = parser.parse_args(
        ["energy", "--tag", "m", "--delta-mm", "-0.05", "--out", str(tmp_path / "o.json")]
    )
    assert ns_eq.delta_mm == pytest.approx(-0.05)
    assert ns_sp.delta_mm == pytest.approx(-0.05)

    valid_path = tmp_path / "energy.json"
    valid_path.write_text(
        json.dumps(
            [
                _make_energy_record(tag="p", delta_m=5.0e-5, coenergy_j=6.246, field_energy_j=4.88),
                _make_energy_record(
                    tag="m", delta_m=-5.0e-5, coenergy_j=6.254, field_energy_j=4.88
                ),
            ]
        ),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [
            sys.executable,
            tool,
            "analyse",
            "--kind",
            "energy",
            "--out",
            str(valid_path),
            "--delta-mm",
            "0.05",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "SELECTED [shipped]:" in proc_ok.stdout
    _assert_no_forbidden_tokens(proc_ok.stdout)

    proc_missing = subprocess.run(
        [
            sys.executable,
            tool,
            "analyse",
            "--kind",
            "energy",
            "--out",
            str(tmp_path / "missing.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 1
    assert "ERROR:" in proc_missing.stderr

    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "energy", "--out", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert "ERROR:" in proc_bad.stderr
