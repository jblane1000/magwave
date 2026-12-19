"""Fast no-Docker unit tests for the TEAM 20 round-9 pole+coil axial-resolution study tool."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from magwave.cases import Case, Coil, ExpectedValue, FrameSpec, Probe, UnitSpec
from magwave.engines.elmer.deck import assembly_sif
from magwave.engines.elmer.engine import ElmerEngine
from magwave.materials import load_library

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_polefield_round6 as round6  # noqa: E402
import team20_polefield_round7 as round7  # noqa: E402
import team20_polefield_round8 as round8  # noqa: E402
import team20_polefield_round9 as round9  # noqa: E402

FORBIDDEN_ANALYSIS_TOKENS = ("54.4", "pass", "fail", "closed", "gate")


def _load_team20_case() -> Case:
    return Case.from_json(round9.round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))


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
    scale_z: float,
    pole_exact_bz: float,
    pole_mean_bz: float | None = -1.744,
    pole_mean_bz_refined: float | None = -1.7445,
    pole_refined_bz: float | None = None,
    pole_mean_bz_rel_delta: float | None = 0.0003,
    pole_exact_quadrature_max_rel_delta: float | None = 1.2e-15,
    pole_exact_vs_sampled_rel_delta: float | None = 0.0004,
    pole_exact_vs_refined_rel_delta: float | None = 0.0001,
    coil_element_size_m: dict[str, list[float]] | None = None,
    include_coil_size: bool = True,
    elements: int = 68850,
    nodes: int = 74060,
    pole_axial_cells: int = 25,
    iterations: int = 7,
    max_iterations: int = 40,
    final_relative_residual: float = 4.783e-6,
    wall_time_s: float = 120.5,
    elmer_nodal_force_z: float | None = -80.123,
    vtu_nodal_force_sum_z: float | None = -80.124,
    magnetic_field_energy_j: float | None = 4.881562,
    magnetic_coenergy_j: float | None = 6.250035,
    electric_field_energy_j: float | None = 0.0,
    mesh_unchanged_from_shipped: bool | None = False,
    study: str = "polefield9",
) -> dict[str, Any]:
    scaled_coil_z = float(f"{0.004 * scale_z:.15g}")
    record: dict[str, Any] = {
        "study": study,
        "tag": tag,
        "level": level,
        "scale_z": scale_z,
        "excitation_at": round9.BASE_EXCITATION_AT,
        "pole_element_size_m": [0.003, 0.0025, float(f"{0.006 * scale_z:.15g}")],
        "refinement": round9.REFINEMENT_DESC,
        "clearance_policy": round9.CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
        "mesh_unchanged_from_shipped": mesh_unchanged_from_shipped,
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
        "pole_exact_bz": pole_exact_bz,
        "pole_exact_quadrature_orders": [1, 2, 3, 4],
        "pole_exact_quadrature_values": [
            pole_exact_bz + 1.0e-5,
            pole_exact_bz,
            pole_exact_bz,
            pole_exact_bz,
        ],
        "pole_exact_quadrature_max_rel_delta": pole_exact_quadrature_max_rel_delta,
        "pole_exact_quadrature_bound": round9.QUADRATURE_REL_BOUND,
        "pole_exact_vs_sampled_rel_delta": pole_exact_vs_sampled_rel_delta,
        "pole_exact_vs_refined_rel_delta": pole_exact_vs_refined_rel_delta,
        "exact_method": round9.EXACT_METHOD_DESC,
        "electric_field_energy_j": electric_field_energy_j,
        "magnetic_field_energy_j": magnetic_field_energy_j,
        "magnetic_coenergy_j": magnetic_coenergy_j,
        "energy_method": round9.ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [0.0, 0.0, elmer_nodal_force_z]
        if elmer_nodal_force_z is not None
        else None,
        "elmer_nodal_force_z": elmer_nodal_force_z,
        "vtu_nodal_force_sum_n": [0.0, 0.0, vtu_nodal_force_sum_z]
        if vtu_nodal_force_sum_z is not None
        else None,
        "vtu_nodal_force_sum_z": vtu_nodal_force_sum_z,
        "nodal_method": round9.NODAL_METHOD_DESC,
    }
    if include_coil_size:
        record["coil_element_size_m"] = (
            coil_element_size_m
            if coil_element_size_m is not None
            else {name: [0.004, 0.004, scaled_coil_z] for name in round9.COIL_REGION_NAMES}
        )
    if pole_refined_bz is not None:
        record["pole_refined_bz"] = pole_refined_bz
    return record


def test_scale_pole_and_coil_z_element_size_and_validation() -> None:
    """Pole and four coil z element sizes scale together; other regions and input stay intact."""
    base = _load_team20_case()
    assert base.assembly is not None
    orig_sizes = {reg.name: reg.element_size for reg in base.assembly.regions}
    target_names = {"pole", *round9.COIL_REGION_NAMES}

    scaled_08 = round9.scale_pole_and_coil_z_element_size(base, 0.8)
    assert scaled_08.assembly is not None
    by_name_08 = {reg.name: reg.element_size for reg in scaled_08.assembly.regions}
    assert by_name_08["pole"] == (3.0e-3, 2.5e-3, 4.8e-3)
    for coil_name in round9.COIL_REGION_NAMES:
        assert by_name_08[coil_name] == (4.0e-3, 4.0e-3, 3.2e-3)
    for name, orig in orig_sizes.items():
        if name not in target_names:
            assert by_name_08[name] == orig

    scaled_064 = round9.scale_pole_and_coil_z_element_size(base, 0.64)
    assert scaled_064.assembly is not None
    by_name_064 = {reg.name: reg.element_size for reg in scaled_064.assembly.regions}
    assert by_name_064["pole"] == (3.0e-3, 2.5e-3, 3.84e-3)
    for coil_name in round9.COIL_REGION_NAMES:
        assert by_name_064[coil_name] == (4.0e-3, 4.0e-3, 2.56e-3)

    scaled_1 = round9.scale_pole_and_coil_z_element_size(base, 1.0)
    assert scaled_1.assembly is not None
    by_name_1 = {reg.name: reg.element_size for reg in scaled_1.assembly.regions}
    assert by_name_1["pole"] == (3.0e-3, 2.5e-3, 6.0e-3)
    for coil_name in round9.COIL_REGION_NAMES:
        assert by_name_1[coil_name] == (4.0e-3, 4.0e-3, 4.0e-3)

    # Original case object is unchanged.
    assert {reg.name: reg.element_size for reg in base.assembly.regions} == orig_sizes

    for bad_scale in (0, -1, float("nan"), float("inf"), True, "0.8"):
        with pytest.raises(ValueError):
            round9.scale_pole_and_coil_z_element_size(base, bad_scale)  # type: ignore[arg-type]

    no_assembly = Case(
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
        round9.scale_pole_and_coil_z_element_size(no_assembly, 0.8)

    renamed_pole = replace(
        base,
        assembly=replace(
            base.assembly,
            regions=tuple(
                replace(reg, name="core") if reg.name == "pole" else reg
                for reg in base.assembly.regions
            ),
        ),
    )
    with pytest.raises(ValueError, match="pole"):
        round9.scale_pole_and_coil_z_element_size(renamed_pole, 0.8)

    renamed_coil = replace(
        base,
        assembly=replace(
            base.assembly,
            regions=tuple(
                replace(reg, name="coil_other") if reg.name == "coil_mx" else reg
                for reg in base.assembly.regions
            ),
        ),
    )
    with pytest.raises(ValueError, match="coil_mx"):
        round9.scale_pole_and_coil_z_element_size(renamed_coil, 0.8)

    for target in ("pole", "coil_py"):
        target_reg = next(reg for reg in base.assembly.regions if reg.name == target)
        malformed_reg = replace(target_reg)
        object.__setattr__(malformed_reg, "element_size", (0.004, 0.004))
        malformed_case = replace(
            base,
            assembly=replace(
                base.assembly,
                regions=tuple(
                    malformed_reg if reg.name == target else reg for reg in base.assembly.regions
                ),
            ),
        )
        with pytest.raises(ValueError, match="3-sequence"):
            round9.scale_pole_and_coil_z_element_size(malformed_case, 0.8)


def test_reexports_and_refinement_desc() -> None:
    """Round-7/6 helpers are re-exported directly and REFINEMENT_DESC describes pole+coil z."""
    assert round9.compute_pole_field_metrics is round7.compute_pole_field_metrics
    assert round9.exact_surface_mean is round7.exact_surface_mean
    assert round9.decorate_study_sif is round6.decorate_study_sif
    assert round9.REFINEMENT_DESC != round8.REFINEMENT_DESC
    assert "pole" in round9.REFINEMENT_DESC.lower()
    assert "coil" in round9.REFINEMENT_DESC.lower()
    assert " z " in round9.REFINEMENT_DESC

    base_sif = _build_real_team20_sif()
    decorated = round9.decorate_study_sif(base_sif)
    assert decorated == round6.decorate_study_sif(base_sif)
    assert "Calculate Nodal Forces = Logical True" in decorated
    assert "Separate Magnetic Energy = Logical True" in decorated


def test_analyse_family_branches_ordering_and_hygiene() -> None:
    """analyse_family verifies Richardson, non-monotone, <3 levels, duplicates, ordering, hygiene."""
    scales = round9.FAMILY_SCALES_Z

    # (a) Monotone contracting exact sequence v(s) = -1.86 + 0.06 * s**1.5
    mono_records = [
        _make_family_record(
            tag=f"lv{idx}",
            level=idx,
            scale_z=s,
            pole_exact_bz=-1.86 + 0.06 * (s**1.5),
            pole_mean_bz=-1.75 + 0.02 * s,
            pole_mean_bz_refined=-1.752 + 0.015 * s,
        )
        for idx, s in enumerate(scales)
    ]
    # Shuffle input order to confirm coarse-to-fine ordering by pole_element_size_m[2].
    shuffled = [mono_records[2], mono_records[0], mono_records[3], mono_records[1]]
    out_mono = round9.analyse_family(shuffled)
    assert "## Pole-field round-9 axial-resolution family study" in out_mono
    assert "coil x/y/z (mm)" in out_mono
    assert "4 / 4 / 3.2" in out_mono
    assert "### Sampled-sequence comparison" in out_mono
    assert "Extrapolation correction" in out_mono
    assert "Relative GCI" in out_mono
    assert "Observed order p =" in out_mono
    assert "v_extrap = v_finest + d_{n-1} / (r^p - 1)" in out_mono
    positions = [out_mono.index(f"| lv{idx} |") for idx in range(4)]
    assert positions == sorted(positions)

    p_match = re.search(r"Observed order p = ([-\d.]+)", out_mono)
    v_match = re.search(r"Richardson estimate v_extrap = ([+-][\d.]+)", out_mono)
    assert p_match is not None and v_match is not None
    assert float(p_match.group(1)) == pytest.approx(1.5, abs=1e-3)
    assert float(v_match.group(1)) == pytest.approx(-1.86, abs=1e-6)
    _assert_no_forbidden_tokens(out_mono)

    # (b) Alternating-sign exact sequence
    alt_vals = (-1.80, -1.83, -1.81, -1.825)
    alt_records = [
        _make_family_record(tag=f"a{i}", level=i, scale_z=s, pole_exact_bz=v)
        for i, (s, v) in enumerate(zip(scales, alt_vals, strict=True))
    ]
    out_alt = round9.analyse_family(alt_records)
    assert "no observed order" in out_alt
    assert "Observed field spread:" in out_alt
    assert "Richardson estimate" not in out_alt
    _assert_no_forbidden_tokens(out_alt)

    # (c) Same-sign growing differences
    grow_vals = (-1.80, -1.81, -1.83, -1.87)
    grow_records = [
        _make_family_record(tag=f"g{i}", level=i, scale_z=s, pole_exact_bz=v)
        for i, (s, v) in enumerate(zip(scales, grow_vals, strict=True))
    ]
    out_grow = round9.analyse_family(grow_records)
    assert "no observed order" in out_grow
    assert "magnitudes do not contract" in out_grow
    assert "Richardson estimate" not in out_grow
    _assert_no_forbidden_tokens(out_grow)

    # (d) Two levels
    two_records = mono_records[:2]
    out_two = round9.analyse_family(two_records)
    assert "d_0 (" in out_two
    assert "at least three levels" in out_two
    assert "Richardson estimate" not in out_two
    _assert_no_forbidden_tokens(out_two)

    # (e) Empty and other study ignored
    assert round9.analyse_family([]) == "POLE-FIELD ROUND-9 FAMILY: no polefield9 records found"
    other = [_make_family_record(tag="o0", level=0, scale_z=1.0, pole_exact_bz=-1.8, study="other")]
    assert round9.analyse_family(other) == "POLE-FIELD ROUND-9 FAMILY: no polefield9 records found"

    # (f) Duplicate scale_z keeps lowest level, then last tag, and states which
    dup_records = [
        *mono_records[:3],
        _make_family_record(
            tag="lv2-retry", level=2, scale_z=0.64, pole_exact_bz=-1.83, pole_mean_bz_refined=None
        ),
        mono_records[3],
    ]
    out_dup = round9.analyse_family(dup_records)
    assert "Duplicate scale_z 0.64" in out_dup
    assert "using lv2-retry" in out_dup
    assert "n/a (missing value on one or more records)" in out_dup
    _assert_no_forbidden_tokens(out_dup)

    # Fallback to pole_refined_bz and missing coil sizing prints n/a rather than crashing.
    fallback_rec = _make_family_record(
        tag="fb0",
        level=0,
        scale_z=1.0,
        pole_exact_bz=-1.80,
        pole_mean_bz_refined=None,
        pole_refined_bz=-1.751234,
        pole_exact_vs_refined_rel_delta=None,
        include_coil_size=False,
    )
    missing_both = _make_family_record(
        tag="mb1",
        level=1,
        scale_z=0.8,
        pole_exact_bz=-1.81,
        pole_mean_bz_refined=None,
        pole_refined_bz=None,
        pole_exact_vs_refined_rel_delta=None,
        include_coil_size=False,
    )
    out_fb = round9.analyse_family([fallback_rec, missing_both])
    assert "-1.751234" in out_fb
    assert "| n/a |" in out_fb
    _assert_no_forbidden_tokens(out_fb)

    assert round9._family_level(0.64) == 2
    assert round9._family_level(0.7) == -1


def test_format_record_block() -> None:
    """format_record_block displays full metrics, prints n/a for missing keys, no forbidden tokens."""
    rec = _make_family_record(tag="r9-lv1", level=1, scale_z=0.8, pole_exact_bz=-1.745678)
    block = round9.format_record_block(rec)
    for expected in (
        "=== TEAM 20 Round-9 Study [polefield9]: r9-lv1 ===",
        "scale_z",
        "0.8",
        "3 / 2.5 / 4.8 mm",
        "4 / 4 / 3.2 mm",
        "pole_exact_bz",
        "-1.745678 T",
        "n=1:",
        "n=4:",
        "bound=",
        "pole_mean_Bz",
        "elmer_nodal_force",
        "-80.123000 N",
    ):
        assert expected in block
    _assert_no_forbidden_tokens(block)

    minimal = round9.format_record_block({"study": "polefield9", "tag": "min0"})
    assert "min0" in minimal
    assert "n/a" in minimal
    _assert_no_forbidden_tokens(minimal)


def test_mesh_unchanged_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Scaling pole and coils changes the mesh; guard refuses unchanged meshes unless overridden."""
    base = _load_team20_case()
    engine = ElmerEngine()

    scaled_08 = round9.scale_pole_and_coil_z_element_size(base, 0.8)
    assert round9.pole_coil_z_mesh_unchanged(base, scaled_08, engine) is False

    monkeypatch.setattr(round9, "pole_coil_z_mesh_unchanged", lambda *_a, **_k: True)

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called when guard rejects")

    monkeypatch.setattr(round9, "ensure_docker_image", _forbid_docker)
    out_file = tmp_path / "records.json"
    rc = round9.main(["level", "--tag", "z08", "--scale-z", "0.8", "--out", str(out_file)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "ERROR:" in err
    assert "leaves the TEAM 20 mesh unchanged" in err
    assert "--allow-unchanged-mesh" in err
    assert not out_file.exists()

    def _unavailable(*_args: Any, **_kwargs: Any) -> None:
        raise round9.ElmerUnavailableError("no docker")

    monkeypatch.setattr(round9, "ensure_docker_image", _unavailable)
    rc_override = round9.main(
        [
            "level",
            "--tag",
            "z08-override",
            "--scale-z",
            "0.8",
            "--allow-unchanged-mesh",
            "--out",
            str(out_file),
        ]
    )
    out = capsys.readouterr().out
    assert rc_override == 3
    assert "SKIP:" in out


def test_cli_help_validation_and_analyse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --help exits 0, bad --scale-z/--max-iterations never touch Docker, analyse validates JSON."""
    tool = str(TOOLS_DIR / "team20_polefield_round9.py")
    for args in (["--help"], ["level", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"
        if args == ["level", "--help"]:
            assert "--scale-z" in proc.stdout
            assert "--max-iterations" in proc.stdout

    ns_default = round9.build_parser().parse_args(
        ["level", "--tag", "x", "--scale-z", "1.0", "--out", "y"]
    )
    assert type(ns_default.max_iterations) is int
    assert ns_default.max_iterations == 40

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called for invalid arguments")

    monkeypatch.setattr(round9, "ensure_docker_image", _forbid_docker)

    for scale_arg in ("--scale-z=0", "--scale-z=-1", "--scale-z=nan"):
        assert (
            round9.main(["level", "--tag", "z", scale_arg, "--out", str(tmp_path / "o.json")]) == 1
        )
        assert "ERROR:" in capsys.readouterr().err

    proc_bad = subprocess.run(
        [
            sys.executable,
            tool,
            "level",
            "--tag",
            "bad",
            "--scale-z=0",
            "--out",
            str(tmp_path / "u.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert "ERROR:" in proc_bad.stderr

    assert (
        round9.main(
            [
                "level",
                "--tag",
                "z",
                "--scale-z",
                "1.0",
                "--max-iterations",
                "0",
                "--out",
                str(tmp_path / "o.json"),
            ]
        )
        == 1
    )
    assert "ERROR:" in capsys.readouterr().err

    valid_path = tmp_path / "valid.json"
    valid_path.write_text(
        json.dumps([_make_family_record(tag="ok0", level=0, scale_z=1.0, pole_exact_bz=-1.75)]),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield9", "--out", str(valid_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert "ok0" in proc_ok.stdout

    missing_path = tmp_path / "missing.json"
    proc_missing = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield9", "--out", str(missing_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 1
    assert "ERROR:" in proc_missing.stderr

    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    proc_bad_json = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield9", "--out", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_json.returncode == 1
    assert "ERROR:" in proc_bad_json.stderr
