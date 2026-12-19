"""Fast no-Docker unit tests for the TEAM 20 round-6 pole-field mesh family study tool."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from magwave.cases import Case, Coil, ExpectedValue, FrameSpec, Probe, UnitSpec
from magwave.engines.elmer.deck import assembly_sif
from magwave.materials import load_library

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_polefield_round6 as round6  # noqa: E402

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


def _make_family_record(
    *,
    tag: str,
    level: int,
    scale: float,
    pole_mean_bz: float,
    elements: int = 68850,
    nodes: int = 74060,
    pole_axial_cells: int = 25,
    iterations: int = 7,
    max_iterations: int = 40,
    final_relative_residual: float = 4.783e-6,
    wall_time_s: float = 120.5,
    pole_mean_bz_refined: float | None = -1.7445,
    pole_mean_bz_rel_delta: float | None = 0.0005,
    elmer_nodal_force_z: float | None = -80.123,
    vtu_nodal_force_sum_z: float | None = -80.124,
    magnetic_field_energy_j: float | None = 4.881562,
    magnetic_coenergy_j: float | None = 6.250035,
    electric_field_energy_j: float | None = 0.0,
    study: str = "polefield",
) -> dict[str, Any]:
    return {
        "study": study,
        "tag": tag,
        "level": level,
        "scale": scale,
        "excitation_at": round6.BASE_EXCITATION_AT,
        "pole_element_size_m": [0.003 * scale, 0.0025 * scale, 0.006],
        "refinement": round6.REFINEMENT_DESC,
        "clearance_policy": round6.CLEARANCE_POLICY_DESC,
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
        "pole_mean_bz": pole_mean_bz,
        "pole_mean_bz_refined": pole_mean_bz_refined,
        "pole_mean_bz_rel_delta": pole_mean_bz_rel_delta,
        "electric_field_energy_j": electric_field_energy_j,
        "magnetic_field_energy_j": magnetic_field_energy_j,
        "magnetic_coenergy_j": magnetic_coenergy_j,
        "energy_method": round6.ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [0.0, 0.0, elmer_nodal_force_z]
        if elmer_nodal_force_z is not None
        else None,
        "elmer_nodal_force_z": elmer_nodal_force_z,
        "vtu_nodal_force_sum_n": [0.0, 0.0, vtu_nodal_force_sum_z]
        if vtu_nodal_force_sum_z is not None
        else None,
        "vtu_nodal_force_sum_z": vtu_nodal_force_sum_z,
        "nodal_method": round6.NODAL_METHOD_DESC,
    }


def _make_non_assembly_case() -> Case:
    return Case(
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


def test_scale_pole_element_size() -> None:
    """scale_pole_element_size scales only pole x/y, round-trips JSON, and validates inputs."""
    base = _load_team20_case()
    assert base.assembly is not None
    base_dict = base.to_dict()

    same = round6.scale_pole_element_size(base, 1.0)
    assert same.to_dict() == base_dict

    scaled = round6.scale_pole_element_size(base, 0.8)
    assert scaled.assembly is not None
    round_tripped = Case.from_json(scaled.to_json())
    assert round_tripped.to_dict() == scaled.to_dict()

    for orig_reg, new_reg in zip(base.assembly.regions, scaled.assembly.regions, strict=True):
        assert new_reg.boxes == orig_reg.boxes
        assert new_reg.role == orig_reg.role
        assert new_reg.material == orig_reg.material
        assert new_reg.current_density == orig_reg.current_density
        if orig_reg.name == "pole":
            assert isinstance(new_reg.element_size, tuple)
            assert new_reg.element_size[0] == pytest.approx(2.4e-3, rel=1e-15)
            assert new_reg.element_size[1] == pytest.approx(2.0e-3, rel=1e-15)
            assert new_reg.element_size[2] == 6.0e-3
        else:
            assert new_reg.element_size == orig_reg.element_size

    for bad_scale in (True, False, math.nan, math.inf, -math.inf, 0.0, -0.5):
        with pytest.raises(ValueError):
            round6.scale_pole_element_size(base, bad_scale)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="assembly"):
        round6.scale_pole_element_size(_make_non_assembly_case(), 0.8)

    no_pole_regions = tuple(reg for reg in base.assembly.regions if reg.name != "pole")
    no_pole_case = replace(base, assembly=replace(base.assembly, regions=no_pole_regions))
    with pytest.raises(ValueError, match="pole"):
        round6.scale_pole_element_size(no_pole_case, 0.8)

    pole_reg = next(reg for reg in base.assembly.regions if reg.name == "pole")
    scalar_pole_reg = replace(pole_reg)
    object.__setattr__(scalar_pole_reg, "element_size", 0.003)
    scalar_pole_regions = tuple(
        scalar_pole_reg if reg.name == "pole" else reg for reg in base.assembly.regions
    )
    scalar_pole_case = replace(base, assembly=replace(base.assembly, regions=scalar_pole_regions))
    with pytest.raises(ValueError, match="3-sequence"):
        round6.scale_pole_element_size(scalar_pole_case, 0.8)

    none_pole_regions = tuple(
        replace(reg, element_size=None) if reg.name == "pole" else reg
        for reg in base.assembly.regions
    )
    none_pole_case = replace(base, assembly=replace(base.assembly, regions=none_pole_regions))
    with pytest.raises(ValueError, match="3-sequence"):
        round6.scale_pole_element_size(none_pole_case, 0.8)


def test_decorate_study_sif_real_deck_and_errors() -> None:
    """decorate_study_sif enables energy + nodal force on a real deck and is idempotent."""
    base_sif = _build_real_team20_sif()
    assert "Max Output Level = 5" in base_sif
    assert "Separate Magnetic Energy" not in base_sif
    assert "Calculate Nodal Forces" not in base_sif

    decorated = round6.decorate_study_sif(base_sif)
    assert "Max Output Level = 5" not in decorated
    assert "Max Output Level = 10" in decorated
    assert decorated.count("Separate Magnetic Energy = Logical True") == 1
    assert decorated.count("Calculate Nodal Forces = Logical True") == 1

    calc_pos = decorated.index('Equation = "MGDynamicsCalc"')
    end_pos = decorated.index("\nEnd", calc_pos)
    solver2_block = decorated[calc_pos:end_pos]
    assert "Separate Magnetic Energy = Logical True" in solver2_block
    assert "Calculate Nodal Forces = Logical True" in solver2_block

    assert (
        'Component 1\n  Name = "pole"\n  Master Bodies(1) = 2\n'
        "  Calculate Magnetic Force = Logical True\nEnd\n" in decorated
    )
    assert decorated.count("\nComponent ") == 1

    redecorated = round6.decorate_study_sif(decorated)
    assert redecorated == decorated

    with pytest.raises(ValueError, match="Max Output Level"):
        round6.decorate_study_sif(base_sif.replace("Max Output Level = 5", "Max Output Level = 4"))

    with pytest.raises(ValueError, match="MGDynamicsCalc"):
        round6.decorate_study_sif(base_sif.replace('Equation = "MGDynamicsCalc"', 'Equation = "X"'))

    foreign_component = decorated.replace('Name = "pole"', 'Name = "other"')
    with pytest.raises(ValueError, match="Component"):
        round6.decorate_study_sif(foreign_component)

    other_body = decorated.replace("Master Bodies(1) = 2", "Master Bodies(1) = 3")
    with pytest.raises(ValueError, match="Component"):
        round6.decorate_study_sif(other_body)

    with pytest.raises(ValueError, match="body_id"):
        round6.decorate_study_sif(base_sif, body_id=0)
    with pytest.raises(ValueError, match="component_name"):
        round6.decorate_study_sif(base_sif, component_name="  ")


def test_analyse_family_convergence_branches_and_hygiene() -> None:
    """analyse_family verifies Richardson, non-monotone, <3 levels, duplicates, and hygiene."""
    scales = round6.FAMILY_SCALES

    # (a) Monotone contracting sequence from v(s) = -1.86 + 0.06 * s**1.5
    mono_records = [
        _make_family_record(
            tag=f"lv{idx}",
            level=idx,
            scale=s,
            pole_mean_bz=-1.86 + 0.06 * (s**1.5),
            elements=68850 + idx * 10000,
            nodes=74060 + idx * 10000,
        )
        for idx, s in enumerate(scales)
    ]
    # Add an unrelated study record to verify filtering
    mono_records.append(
        _make_family_record(
            tag="ignored_other",
            level=0,
            scale=1.0,
            pole_mean_bz=-9.99,
            study="other",
        )
    )
    out_mono = round6.analyse_family(mono_records)
    assert "ignored_other" not in out_mono
    assert "| lv0 | 0 | 1 | 3 / 2.5 |" in out_mono
    assert "| lv4 | 4 | 0.4096 | 1.2288 / 1.024 |" in out_mono

    p_match = re.search(r"Observed order p = ([0-9.]+)", out_mono)
    assert p_match is not None, out_mono
    assert float(p_match.group(1)) == pytest.approx(1.5, abs=1e-3)

    extrap_match = re.search(r"Richardson estimate v_extrap = ([+-]?[0-9.]+) T", out_mono)
    assert extrap_match is not None, out_mono
    assert float(extrap_match.group(1)) == pytest.approx(-1.86, abs=1e-6)

    assert "Extrapolation correction" in out_mono
    assert "Relative GCI =" in out_mono
    assert "Observed field spread:" in out_mono
    _assert_no_forbidden_tokens(out_mono)

    # (b) Alternating-sign sequence
    alt_vals = (-1.74, -1.75, -1.745, -1.748, -1.746)
    alt_records = [
        _make_family_record(tag=f"alt{idx}", level=idx, scale=s, pole_mean_bz=v)
        for idx, (s, v) in enumerate(zip(scales, alt_vals, strict=True))
    ]
    out_alt = round6.analyse_family(alt_records)
    assert "no observed order" in out_alt
    assert "signs alternate" in out_alt
    assert "Observed field spread:" in out_alt
    assert "Richardson" not in out_alt
    _assert_no_forbidden_tokens(out_alt)

    # (c) Same-sign growing-difference sequence
    grow_vals = (-1.74, -1.741, -1.743, -1.747, -1.755)
    grow_records = [
        _make_family_record(tag=f"grow{idx}", level=idx, scale=s, pole_mean_bz=v)
        for idx, (s, v) in enumerate(zip(scales, grow_vals, strict=True))
    ]
    out_grow = round6.analyse_family(grow_records)
    assert "no observed order" in out_grow
    assert "do not contract" in out_grow
    assert "Richardson" not in out_grow
    _assert_no_forbidden_tokens(out_grow)

    # (d) Two levels only
    two_records = [
        _make_family_record(tag="c0", level=0, scale=1.0, pole_mean_bz=-1.744),
        _make_family_record(tag="c1", level=1, scale=0.8, pole_mean_bz=-1.750),
    ]
    out_two = round6.analyse_family(two_records)
    assert "d_0 (" in out_two
    assert "at least three levels" in out_two
    assert "Richardson" not in out_two
    _assert_no_forbidden_tokens(out_two)

    # (e) Duplicate scale and missing optional fields
    dup_records = [
        _make_family_record(tag="lv0_a", level=0, scale=1.0, pole_mean_bz=-1.744),
        _make_family_record(
            tag="lv0_b",
            level=2,
            scale=1.0,
            pole_mean_bz=-1.999,
            pole_mean_bz_refined=None,
            pole_mean_bz_rel_delta=None,
            elmer_nodal_force_z=None,
            vtu_nodal_force_sum_z=None,
            magnetic_field_energy_j=None,
            magnetic_coenergy_j=None,
        ),
        _make_family_record(tag="lv1", level=1, scale=0.8, pole_mean_bz=-1.750),
    ]
    out_dup = round6.analyse_family(dup_records)
    assert "lv0_a" in out_dup
    assert "lv0_b" in out_dup
    assert "using lv0_a" in out_dup
    assert "n/a" in out_dup
    _assert_no_forbidden_tokens(out_dup)

    # (f) Empty and only-other records
    assert round6.analyse_family([]) == "POLE-FIELD FAMILY: no polefield records found"
    assert (
        round6.analyse_family(
            [_make_family_record(tag="x", level=0, scale=1.0, pole_mean_bz=-1.74, study="other")]
        )
        == "POLE-FIELD FAMILY: no polefield records found"
    )


def test_format_record_block() -> None:
    """format_record_block displays required fields and contains no forbidden tokens."""
    rec = _make_family_record(
        tag="lv1_s080",
        level=1,
        scale=0.8,
        pole_mean_bz=-1.748123,
        elmer_nodal_force_z=-79.5,
        vtu_nodal_force_sum_z=-79.501,
        magnetic_field_energy_j=4.881562,
        magnetic_coenergy_j=6.250035,
    )
    block = round6.format_record_block(rec)
    assert "lv1_s080" in block
    assert "0.8" in block
    assert "2.4 / 2 mm" in block
    assert "-1.748123 T" in block
    assert "-79.500000 N" in block
    assert "4.881562E+00 J" in block
    assert "6.250035E+00 J" in block
    _assert_no_forbidden_tokens(block)


def test_cli_help_validation_and_analyse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI --help exits 0, bad --scale never touches Docker, and analyse handles errors."""
    tool = str(TOOLS_DIR / "team20_polefield_round6.py")
    for args in (["--help"], ["level", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"
        if args == ["level", "--help"]:
            assert "--scale" in proc.stdout

    for bad_scale in ("0", "nan", "-1"):
        proc_bad = subprocess.run(
            [
                sys.executable,
                tool,
                "level",
                "--tag",
                "bad",
                "--scale",
                bad_scale,
                "--out",
                str(tmp_path / "unused.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 1
        assert "ERROR:" in proc_bad.stderr

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called for invalid scale")

    monkeypatch.setattr(round6, "ensure_docker_image", _forbid_docker)
    assert (
        round6.main(["level", "--tag", "z", "--scale", "0", "--out", str(tmp_path / "o.json")]) == 1
    )

    valid_path = tmp_path / "family.json"
    valid_path.write_text(
        json.dumps(
            [
                _make_family_record(tag="lv0", level=0, scale=1.0, pole_mean_bz=-1.744),
                _make_family_record(tag="lv1", level=1, scale=0.8, pole_mean_bz=-1.750),
                _make_family_record(tag="lv2", level=2, scale=0.64, pole_mean_bz=-1.754),
            ]
        ),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield", "--out", str(valid_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "Observed order p =" in proc_ok.stdout
    _assert_no_forbidden_tokens(proc_ok.stdout)

    proc_missing = subprocess.run(
        [
            sys.executable,
            tool,
            "analyse",
            "--kind",
            "polefield",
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
    proc_bad_json = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield", "--out", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_json.returncode == 1
    assert "ERROR:" in proc_bad_json.stderr


def test_max_iterations_cli_default_and_help() -> None:
    """level --help mentions --max-iterations and defaults to int 40."""
    tool = str(TOOLS_DIR / "team20_polefield_round6.py")
    proc = subprocess.run(
        [sys.executable, tool, "level", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--max-iterations" in proc.stdout

    ns_default = round6.build_parser().parse_args(
        ["level", "--tag", "x", "--scale", "1.0", "--out", "y"]
    )
    assert type(ns_default.max_iterations) is int
    assert ns_default.max_iterations == 40

    ns_custom = round6.build_parser().parse_args(
        ["level", "--tag", "x", "--scale", "1.0", "--out", "y", "--max-iterations", "80"]
    )
    assert type(ns_custom.max_iterations) is int
    assert ns_custom.max_iterations == 80


def test_max_iterations_validation_no_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid --max-iterations exits 1 with ERROR: on stderr without touching Docker."""
    tool = str(TOOLS_DIR / "team20_polefield_round6.py")
    for bad_budget in ("0", "-3"):
        proc_bad = subprocess.run(
            [
                sys.executable,
                tool,
                "level",
                "--tag",
                "bad",
                "--scale",
                "1.0",
                "--out",
                str(tmp_path / "unused.json"),
                "--max-iterations",
                bad_budget,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 1
        assert "ERROR:" in proc_bad.stderr

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called for invalid max_iterations")

    monkeypatch.setattr(round6, "ensure_docker_image", _forbid_docker)

    out_path = tmp_path / "o.json"
    for bad_budget in ("0", "-3"):
        assert (
            round6.main(
                [
                    "level",
                    "--tag",
                    "z",
                    "--scale",
                    "1.0",
                    "--out",
                    str(out_path),
                    "--max-iterations",
                    bad_budget,
                ]
            )
            == 1
        )
        assert "ERROR:" in capsys.readouterr().err

    for bad_bool in (True, False):
        assert round6.run_level(tag="z", scale=1.0, out_path=out_path, max_iterations=bad_bool) == 1
        assert "ERROR:" in capsys.readouterr().err


def test_format_record_block_includes_max_iterations() -> None:
    """format_record_block prints max_iterations (or n/a if absent) with no forbidden tokens."""
    rec_default = _make_family_record(tag="lv0", level=0, scale=1.0, pole_mean_bz=-1.744)
    block_default = round6.format_record_block(rec_default)
    assert "max_iterations          : 40" in block_default
    _assert_no_forbidden_tokens(block_default)

    rec_custom = _make_family_record(
        tag="lv3", level=3, scale=0.512, pole_mean_bz=-1.751, max_iterations=80
    )
    block_custom = round6.format_record_block(rec_custom)
    assert "max_iterations          : 80" in block_custom
    _assert_no_forbidden_tokens(block_custom)

    rec_missing = dict(rec_default)
    del rec_missing["max_iterations"]
    block_missing = round6.format_record_block(rec_missing)
    assert "max_iterations          : n/a" in block_missing
    _assert_no_forbidden_tokens(block_missing)
