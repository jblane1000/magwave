"""Fast no-Docker unit tests for the TEAM 20 round-10 joint x/y by z factorial study tool."""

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

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_polefield_round6 as round6  # noqa: E402
import team20_polefield_round7 as round7  # noqa: E402
import team20_polefield_round8 as round8  # noqa: E402
import team20_polefield_round9 as round9  # noqa: E402
import team20_polefield_round10 as round10  # noqa: E402

FORBIDDEN_ANALYSIS_TOKENS = ("54.4", "pass", "fail", "closed", "gate")


def _load_team20_case() -> Case:
    return Case.from_json(round10.round3.TEAM20_CASE_PATH.read_text(encoding="utf-8"))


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
    scale_xy: float,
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
    study: str = "polefield10",
) -> dict[str, Any]:
    scaled_pole_x = float(f"{0.003 * scale_xy:.15g}")
    scaled_pole_y = float(f"{0.0025 * scale_xy:.15g}")
    scaled_pole_z = float(f"{0.006 * scale_z:.15g}")
    scaled_coil_z = float(f"{0.004 * scale_z:.15g}")
    record: dict[str, Any] = {
        "study": study,
        "tag": tag,
        "level": level,
        "scale_xy": scale_xy,
        "scale_z": scale_z,
        "excitation_at": round10.BASE_EXCITATION_AT,
        "pole_element_size_m": [scaled_pole_x, scaled_pole_y, scaled_pole_z],
        "refinement": round10.REFINEMENT_DESC,
        "clearance_policy": round10.CLEARANCE_POLICY_DESC,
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
        "pole_exact_quadrature_bound": round10.QUADRATURE_REL_BOUND,
        "pole_exact_vs_sampled_rel_delta": pole_exact_vs_sampled_rel_delta,
        "pole_exact_vs_refined_rel_delta": pole_exact_vs_refined_rel_delta,
        "exact_method": round10.EXACT_METHOD_DESC,
        "electric_field_energy_j": electric_field_energy_j,
        "magnetic_field_energy_j": magnetic_field_energy_j,
        "magnetic_coenergy_j": magnetic_coenergy_j,
        "energy_method": round10.ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [0.0, 0.0, elmer_nodal_force_z]
        if elmer_nodal_force_z is not None
        else None,
        "elmer_nodal_force_z": elmer_nodal_force_z,
        "vtu_nodal_force_sum_n": [0.0, 0.0, vtu_nodal_force_sum_z]
        if vtu_nodal_force_sum_z is not None
        else None,
        "vtu_nodal_force_sum_z": vtu_nodal_force_sum_z,
        "nodal_method": round10.NODAL_METHOD_DESC,
    }
    if include_coil_size:
        record["coil_element_size_m"] = (
            coil_element_size_m
            if coil_element_size_m is not None
            else {name: [0.004, 0.004, scaled_coil_z] for name in round10.COIL_REGION_NAMES}
        )
    if pole_refined_bz is not None:
        record["pole_refined_bz"] = pole_refined_bz
    return record


def test_scale_polefield_element_sizes_and_validation() -> None:
    """Pole x/y and pole+coil z compose cleanly, are order-independent, and validate inputs."""
    base = _load_team20_case()
    assert base.assembly is not None
    orig_sizes = {reg.name: reg.element_size for reg in base.assembly.regions}
    target_names = {"pole", *round10.COIL_REGION_NAMES}

    # Joint (0.8, 0.8)
    scaled_08 = round10.scale_polefield_element_sizes(base, 0.8, 0.8)
    assert scaled_08.assembly is not None
    by_name_08 = {reg.name: reg.element_size for reg in scaled_08.assembly.regions}
    assert by_name_08["pole"] == pytest.approx((2.4e-3, 2.0e-3, 4.8e-3), rel=1e-15)
    for coil_name in round10.COIL_REGION_NAMES:
        assert by_name_08[coil_name] == (4.0e-3, 4.0e-3, 3.2e-3)
    for name, orig in orig_sizes.items():
        if name not in target_names:
            assert by_name_08[name] == orig

    # Joint (0.64, 0.64)
    scaled_064 = round10.scale_polefield_element_sizes(base, 0.64, 0.64)
    assert scaled_064.assembly is not None
    by_name_064 = {reg.name: reg.element_size for reg in scaled_064.assembly.regions}
    assert by_name_064["pole"] == pytest.approx((1.92e-3, 1.6e-3, 3.84e-3), rel=1e-15)
    for coil_name in round10.COIL_REGION_NAMES:
        assert by_name_064[coil_name] == (4.0e-3, 4.0e-3, 2.56e-3)

    # Cross leg X: (0.64, 1.0)
    scaled_x = round10.scale_polefield_element_sizes(base, 0.64, 1.0)
    assert scaled_x.assembly is not None
    by_name_x = {reg.name: reg.element_size for reg in scaled_x.assembly.regions}
    assert by_name_x["pole"] == pytest.approx((1.92e-3, 1.6e-3, 6.0e-3), rel=1e-15)
    for coil_name in round10.COIL_REGION_NAMES:
        assert by_name_x[coil_name] == (4.0e-3, 4.0e-3, 4.0e-3)

    # Cross leg Y: (1.0, 0.64)
    scaled_y = round10.scale_polefield_element_sizes(base, 1.0, 0.64)
    assert scaled_y.assembly is not None
    by_name_y = {reg.name: reg.element_size for reg in scaled_y.assembly.regions}
    assert by_name_y["pole"] == (3.0e-3, 2.5e-3, 3.84e-3)
    for coil_name in round10.COIL_REGION_NAMES:
        assert by_name_y[coil_name] == (4.0e-3, 4.0e-3, 2.56e-3)

    # Identity (1.0, 1.0)
    scaled_1 = round10.scale_polefield_element_sizes(base, 1.0, 1.0)
    assert scaled_1.assembly is not None
    by_name_1 = {reg.name: reg.element_size for reg in scaled_1.assembly.regions}
    assert by_name_1 == orig_sizes

    # Order independence: round6 then round9 vs round9 then round6
    order_a = round9.scale_pole_and_coil_z_element_size(
        round6.scale_pole_element_size(base, 0.64), 0.8
    )
    order_b = round6.scale_pole_element_size(
        round9.scale_pole_and_coil_z_element_size(base, 0.8), 0.64
    )
    assert order_a.assembly is not None and order_b.assembly is not None
    assert {r.name: r.element_size for r in order_a.assembly.regions} == {
        r.name: r.element_size for r in order_b.assembly.regions
    }

    # Original case object is not mutated.
    assert {reg.name: reg.element_size for reg in base.assembly.regions} == orig_sizes

    # Validation for bad scale_xy or scale_z
    for bad_scale in (0, -1, float("nan"), float("inf"), True, "0.8"):
        with pytest.raises(ValueError):
            round10.scale_polefield_element_sizes(base, bad_scale, 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            round10.scale_polefield_element_sizes(base, 1.0, bad_scale)  # type: ignore[arg-type]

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
        round10.scale_polefield_element_sizes(no_assembly, 0.8, 0.8)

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
        round10.scale_polefield_element_sizes(renamed_pole, 0.8, 0.8)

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
        round10.scale_polefield_element_sizes(renamed_coil, 0.8, 0.8)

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
            round10.scale_polefield_element_sizes(malformed_case, 0.8, 0.8)


def test_reexports_and_refinement_desc() -> None:
    """Round-6/7 helpers are re-exported directly and REFINEMENT_DESC describes joint x/y and z."""
    assert round10.compute_pole_field_metrics is round7.compute_pole_field_metrics
    assert round10.exact_surface_mean is round7.exact_surface_mean
    assert round10.decorate_study_sif is round6.decorate_study_sif
    assert round10._require_finite_positive is round6._require_finite_positive
    assert round10.REFINEMENT_DESC != round9.REFINEMENT_DESC
    assert round10.REFINEMENT_DESC != round8.REFINEMENT_DESC
    desc_lower = round10.REFINEMENT_DESC.lower()
    assert "pole" in desc_lower
    assert "coil" in desc_lower
    assert "x/y" in desc_lower
    assert " z " in desc_lower

    base_sif = _build_real_team20_sif()
    decorated = round10.decorate_study_sif(base_sif)
    assert decorated == round6.decorate_study_sif(base_sif)
    assert "Calculate Nodal Forces = Logical True" in decorated
    assert "Separate Magnetic Energy = Logical True" in decorated


def test_analyse_family_branches_factorial_and_hygiene() -> None:
    """analyse_family verifies convergence, factorial decomposition, exclusions, and hygiene."""
    scales = round10.FAMILY_SCALES

    # Helper checks
    assert round10._joint_level(1.0, 1.0) == 0
    assert round10._joint_level(0.64, 0.64) == 2
    assert round10._joint_level(0.64, 1.0) == -1
    assert round10._joint_level(1.0, 0.64) == -1
    assert round10._joint_level(0.7, 0.7) == -1
    with pytest.raises(ValueError, match="pole_element_size_m"):
        round10._combined_pole_h_m({"tag": "missing"})
    with pytest.raises(ValueError):
        round10._combined_pole_h_m({"tag": "bad", "pole_element_size_m": [0.003, -0.002, 0.006]})

    # (a) Monotone contracting joint sequence v(s) = -1.86 + 0.06 * s**1.5
    mono_records = [
        _make_family_record(
            tag=f"j{idx}",
            level=idx,
            scale_xy=s,
            scale_z=s,
            pole_exact_bz=-1.86 + 0.06 * (s**1.5),
            pole_mean_bz=-1.75 + 0.02 * s,
            pole_mean_bz_refined=-1.752 + 0.015 * s,
        )
        for idx, s in enumerate(scales)
    ]
    shuffled = [mono_records[2], mono_records[0], mono_records[3], mono_records[1]]
    out_mono = round10.analyse_family(shuffled)
    assert "## Pole-field round-10 joint x/y by z factorial study" in out_mono
    assert "### Joint-ladder convergence analysis (pole_exact_bz, coarse to fine)" in out_mono
    assert "### Sampled-sequence comparison" in out_mono
    assert "Extrapolation correction" in out_mono
    assert "Relative GCI" in out_mono
    assert "Observed order p =" in out_mono
    assert "v_extrap = v_finest + d_{n-1} / (r^p - 1)" in out_mono
    positions = [out_mono.index(f"| j{idx} |") for idx in range(4)]
    assert positions == sorted(positions)

    p_match = re.search(r"Observed order p = ([-\d.]+)", out_mono)
    v_match = re.search(r"Richardson estimate v_extrap = ([+-][\d.]+)", out_mono)
    assert p_match is not None and v_match is not None
    assert float(p_match.group(1)) == pytest.approx(1.5, abs=1e-3)
    assert float(v_match.group(1)) == pytest.approx(-1.86, abs=1e-6)
    _assert_no_forbidden_tokens(out_mono)

    # (b) Alternating-sign sequence
    alt_vals = (-1.80, -1.83, -1.81, -1.825)
    alt_records = [
        _make_family_record(tag=f"a{i}", level=i, scale_xy=s, scale_z=s, pole_exact_bz=v)
        for i, (s, v) in enumerate(zip(scales, alt_vals, strict=True))
    ]
    out_alt = round10.analyse_family(alt_records)
    assert "no observed order" in out_alt
    assert "Observed field spread:" in out_alt
    assert "Richardson estimate" not in out_alt
    _assert_no_forbidden_tokens(out_alt)

    # (c) Growing differences
    grow_vals = (-1.80, -1.81, -1.83, -1.87)
    grow_records = [
        _make_family_record(tag=f"g{i}", level=i, scale_xy=s, scale_z=s, pole_exact_bz=v)
        for i, (s, v) in enumerate(zip(scales, grow_vals, strict=True))
    ]
    out_grow = round10.analyse_family(grow_records)
    assert "no observed order" in out_grow
    assert "magnitudes do not contract" in out_grow
    assert "Richardson estimate" not in out_grow
    _assert_no_forbidden_tokens(out_grow)

    # (d) Two levels
    out_two = round10.analyse_family(mono_records[:2])
    assert "d_0 (" in out_two
    assert "at least three levels" in out_two
    assert "Richardson estimate" not in out_two
    _assert_no_forbidden_tokens(out_two)

    # (e) Empty and other study ignored
    expected_empty = "POLE-FIELD ROUND-10 FACTORIAL: no polefield10 records found"
    assert round10.analyse_family([]) == expected_empty
    other = [
        _make_family_record(
            tag="o0", level=0, scale_xy=1.0, scale_z=1.0, pole_exact_bz=-1.8, study="other"
        )
    ]
    assert round10.analyse_family(other) == expected_empty

    # (f) Duplicate ladder cell note
    dup_records = [
        *mono_records[:3],
        _make_family_record(
            tag="j2-retry",
            level=2,
            scale_xy=0.64,
            scale_z=0.64,
            pole_exact_bz=-1.83,
            pole_mean_bz_refined=None,
        ),
        mono_records[3],
    ]
    out_dup = round10.analyse_family(dup_records)
    assert "Duplicate scale_xy/scale_z (0.64, 0.64)" in out_dup
    assert "using j2-retry" in out_dup
    assert "n/a (missing value on one or more records)" in out_dup
    _assert_no_forbidden_tokens(out_dup)

    # (g) Full 2x2 factorial + joint ladder: check cross-leg exclusion and arithmetic
    cell_data = {
        "j0": {
            "level": 0,
            "sxy": 1.0,
            "sz": 1.0,
            "bz": -1.800000,
            "fz": -80.000000,
            "u": 4.800000,
            "wp": 6.200000,
        },
        "j1": {
            "level": 1,
            "sxy": 0.8,
            "sz": 0.8,
            "bz": -1.815000,
            "fz": -81.000000,
            "u": 4.850000,
            "wp": 6.260000,
        },
        "cross_x": {
            "level": -1,
            "sxy": 0.64,
            "sz": 1.0,
            "bz": -1.812000,
            "fz": -80.500000,
            "u": 4.830000,
            "wp": 6.240000,
        },
        "cross_y": {
            "level": -1,
            "sxy": 1.0,
            "sz": 0.64,
            "bz": -1.818000,
            "fz": -81.200000,
            "u": 4.870000,
            "wp": 6.290000,
        },
        "j2": {
            "level": 2,
            "sxy": 0.64,
            "sz": 0.64,
            "bz": -1.824000,
            "fz": -82.100000,
            "u": 4.910000,
            "wp": 6.350000,
        },
        "j3": {
            "level": 3,
            "sxy": 0.512,
            "sz": 0.512,
            "bz": -1.830000,
            "fz": -82.600000,
            "u": 4.940000,
            "wp": 6.380000,
        },
    }
    fact_records = [
        _make_family_record(
            tag=name,
            level=int(d["level"]),
            scale_xy=float(d["sxy"]),
            scale_z=float(d["sz"]),
            pole_exact_bz=float(d["bz"]),
            elmer_nodal_force_z=float(d["fz"]),
            magnetic_field_energy_j=float(d["u"]),
            magnetic_coenergy_j=float(d["wp"]),
        )
        for name, d in cell_data.items()
    ]
    out_fact = round10.analyse_family(fact_records)
    assert "single-level 2x2" in out_fact.lower()
    assert "no error bar" in out_fact.lower()
    assert "single-level 2x2 factorial with no error bar" in out_fact

    # Cross legs appear in the summary table, but NOT in the joint-ladder convergence section.
    table_part, rest = out_fact.split("### Joint-ladder convergence analysis")
    ladder_part, fact_part = rest.split("### Factorial decomposition")
    assert "| cross_x |" in table_part
    assert "| cross_y |" in table_part
    assert "cross_x" not in ladder_part
    assert "cross_y" not in ladder_part

    expected_rows = (
        ("pole_exact_bz (T)", "bz"),
        ("nodal Fz (N)", "fz"),
        ("U (J)", "u"),
        ("W' (J)", "wp"),
    )
    for label, key in expected_rows:
        row_match = re.search(
            rf"\|\s*{re.escape(label)}\s*\|"
            r"\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|"
            r"\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|",
            fact_part,
        )
        assert row_match is not None, f"row for {label!r} not found in:\n{fact_part}"
        f_j0 = float(cell_data["j0"][key])
        f_x = float(cell_data["cross_x"][key])
        f_y = float(cell_data["cross_y"][key])
        f_j2 = float(cell_data["j2"][key])
        assert float(row_match.group(5)) == pytest.approx(f_x - f_j0, abs=1e-6)
        assert float(row_match.group(6)) == pytest.approx(f_y - f_j0, abs=1e-6)
        assert float(row_match.group(7)) == pytest.approx(f_j2 - f_x - f_y + f_j0, abs=1e-6)
    _assert_no_forbidden_tokens(out_fact)

    # (h) Missing one factorial cell prints n/a without crashing.
    missing_y = [rec for rec in fact_records if rec["tag"] != "cross_y"]
    out_missing_y = round10.analyse_family(missing_y)
    assert "n/a (missing Y)" in out_missing_y
    _assert_no_forbidden_tokens(out_missing_y)

    # Cross legs only (no joint ladder records) should not crash.
    cross_only = [rec for rec in fact_records if rec["tag"] in {"cross_x", "cross_y"}]
    out_cross_only = round10.analyse_family(cross_only)
    assert "No joint-ladder records found." in out_cross_only
    _assert_no_forbidden_tokens(out_cross_only)


def test_format_record_block() -> None:
    """format_record_block displays full metrics, prints n/a for missing keys, no forbidden tokens."""
    rec = _make_family_record(
        tag="r10-j1", level=1, scale_xy=0.8, scale_z=0.8, pole_exact_bz=-1.745678
    )
    block = round10.format_record_block(rec)
    for expected in (
        "=== TEAM 20 Round-10 Study [polefield10]: r10-j1 ===",
        "scale_xy",
        "scale_z",
        "0.8",
        "2.4 / 2 / 4.8 mm",
        "4 / 4 / 3.2 mm",
        "pole_exact_bz",
        "-1.745678 T",
        "n=1:",
        "n=4:",
        "bound=",
        "pole_mean_Bz",
        "declared_9x5=",
        "refined_17x9=",
        "elmer_nodal_force",
        "-80.123000 N",
        "Magnetic Field Energy",
        "Magnetic Coenergy",
        "Electric Field Energy",
    ):
        assert expected in block
    _assert_no_forbidden_tokens(block)

    minimal = round10.format_record_block({"study": "polefield10", "tag": "min0"})
    assert "min0" in minimal
    assert "n/a" in minimal
    _assert_no_forbidden_tokens(minimal)


def test_mesh_unchanged_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real probe detects mesh changes; guard refuses unchanged meshes unless overridden."""
    base = _load_team20_case()
    engine = ElmerEngine()

    for s_xy, s_z, expected in (
        (1.0, 1.0, True),
        (0.8, 0.8, False),
        (0.64, 1.0, False),
        (1.0, 0.64, False),
    ):
        scaled = round10.scale_polefield_element_sizes(base, s_xy, s_z)
        assert round10.mesh_unchanged_from_shipped(base, scaled, engine) is expected

    monkeypatch.setattr(round10, "mesh_unchanged_from_shipped", lambda *_a, **_k: True)

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called when guard rejects")

    monkeypatch.setattr(round10, "ensure_docker_image", _forbid_docker)
    out_file = tmp_path / "records.json"
    rc = round10.main(
        [
            "level",
            "--tag",
            "j1",
            "--scale-xy",
            "0.8",
            "--scale-z",
            "0.8",
            "--out",
            str(out_file),
        ]
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "ERROR:" in err
    assert "leaves the TEAM 20 mesh unchanged" in err
    assert "would repeat" in err
    assert "--allow-unchanged-mesh" in err
    assert not out_file.exists()

    def _unavailable(*_args: Any, **_kwargs: Any) -> None:
        raise round10.ElmerUnavailableError("no docker")

    monkeypatch.setattr(round10, "ensure_docker_image", _unavailable)
    rc_override = round10.main(
        [
            "level",
            "--tag",
            "j1-override",
            "--scale-xy",
            "0.8",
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
    """CLI --help exits 0, bad scales/max-iterations never touch Docker, analyse validates JSON."""
    tool = str(TOOLS_DIR / "team20_polefield_round10.py")
    for args in (["--help"], ["level", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"
        if args == ["level", "--help"]:
            assert "--scale-xy" in proc.stdout
            assert "--scale-z" in proc.stdout
            assert "--max-iterations" in proc.stdout

    ns_default = round10.build_parser().parse_args(
        ["level", "--tag", "x", "--scale-xy", "1.0", "--scale-z", "1.0", "--out", "y"]
    )
    assert type(ns_default.max_iterations) is int
    assert ns_default.max_iterations == 40

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called for invalid arguments")

    monkeypatch.setattr(round10, "ensure_docker_image", _forbid_docker)

    for bad_val in ("0", "-1", "nan"):
        assert (
            round10.main(
                [
                    "level",
                    "--tag",
                    "badxy",
                    f"--scale-xy={bad_val}",
                    "--scale-z=1.0",
                    "--out",
                    str(tmp_path / "o.json"),
                ]
            )
            == 1
        )
        assert "ERROR:" in capsys.readouterr().err

        assert (
            round10.main(
                [
                    "level",
                    "--tag",
                    "badz",
                    "--scale-xy=1.0",
                    f"--scale-z={bad_val}",
                    "--out",
                    str(tmp_path / "o.json"),
                ]
            )
            == 1
        )
        assert "ERROR:" in capsys.readouterr().err

    assert (
        round10.main(
            [
                "level",
                "--tag",
                "baditer",
                "--scale-xy",
                "1.0",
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
        json.dumps(
            [
                _make_family_record(
                    tag="ok0", level=0, scale_xy=1.0, scale_z=1.0, pole_exact_bz=-1.75
                )
            ]
        ),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield10", "--out", str(valid_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert "ok0" in proc_ok.stdout

    missing_path = tmp_path / "missing.json"
    proc_missing = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield10", "--out", str(missing_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 1
    assert "ERROR:" in proc_missing.stderr

    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    proc_bad_json = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield10", "--out", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_json.returncode == 1
    assert "ERROR:" in proc_bad_json.stderr
