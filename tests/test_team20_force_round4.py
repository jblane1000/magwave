"""Fast no-Docker unit tests for the TEAM 20 round-4 study tool."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case
from magwave.engines.elmer.deck import assembly_sif
from magwave.materials import load_library
from magwave.units import MU0

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_force_round4 as round4  # noqa: E402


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


def test_decorate_nodal_sif_real_deck_and_errors() -> None:
    """decorate_nodal_sif upgrades output level, adds nodal forces once, and appends Component."""
    base_sif = _build_real_team20_sif()
    assert "Max Output Level = 5" in base_sif
    assert "Calculate Nodal Forces" not in base_sif

    decorated = round4.decorate_nodal_sif(base_sif)
    assert "Max Output Level = 5" not in decorated
    assert "Max Output Level = 10" in decorated
    assert decorated.count("Calculate Nodal Forces = Logical True") == 1
    assert '  Equation = "MGDynamicsCalc"\n  Calculate Nodal Forces = Logical True\n' in decorated
    assert (
        'Component 1\n  Name = "pole"\n  Master Bodies(1) = 2\n'
        "  Calculate Magnetic Force = Logical True\nEnd\n" in decorated
    )

    # Custom body_id / component_name
    custom = round4.decorate_nodal_sif(base_sif, body_id=3, component_name="yoke")
    assert '  Name = "yoke"\n  Master Bodies(1) = 3\n' in custom

    # Idempotent on Calculate Nodal Forces if already present without Component block
    pre_nodal = base_sif.replace(
        '  Equation = "MGDynamicsCalc"\n',
        '  Equation = "MGDynamicsCalc"\n  Calculate Nodal Forces = Logical True\n',
        1,
    )
    redecorated = round4.decorate_nodal_sif(pre_nodal)
    assert redecorated.count("Calculate Nodal Forces = Logical True") == 1

    # Calling on a deck that already has Component raises ValueError
    with pytest.raises(ValueError, match="Component"):
        round4.decorate_nodal_sif(decorated)

    with pytest.raises(ValueError, match="Max Output Level = 5"):
        round4.decorate_nodal_sif(base_sif.replace("Max Output Level = 5", "Max Output Level = 4"))

    with pytest.raises(ValueError, match="MGDynamicsCalc"):
        round4.decorate_nodal_sif(base_sif.replace('Equation = "MGDynamicsCalc"', 'Equation = "X"'))

    with pytest.raises(ValueError, match="body_id"):
        round4.decorate_nodal_sif(base_sif, body_id=0)
    with pytest.raises(ValueError, match="component_name"):
        round4.decorate_nodal_sif(base_sif, component_name="  ")


def test_parse_reduced_force_valid_and_invalid() -> None:
    """parse_reduced_force handles Fortran exponents/whitespace and rejects malformed input."""
    log = (
        "INFO:: Some header\n"
        "MagnetoDynamicsCalcFields: Magnetic force reduced: > pole < :   "
        "-1.234567E-02   2.500000D+00   -5.412345E+01  \n"
        "MagnetoDynamicsCalcFields: Magnetic force reduced: > yoke < : 1.0 2.0 3.0\n"
    )
    fx, fy, fz = round4.parse_reduced_force(log)
    assert (fx, fy, fz) == pytest.approx((-0.01234567, 2.5, -54.12345))
    assert round4.parse_reduced_force(log, component_name="yoke") == pytest.approx((1.0, 2.0, 3.0))

    for bad_log in (
        "no force line here",
        "Magnetic force reduced: > other < : 1.0 2.0 3.0",
        "Magnetic force reduced: > pole < : 1.0 2.0",
        "Magnetic force reduced: > pole < : 1.0 2.0 3.0 4.0",
        "Magnetic force reduced: > pole < : 1.0 NaN 3.0",
        "Magnetic force reduced: > pole < : 1.0 abc 3.0",
    ):
        with pytest.raises(ValueError):
            round4.parse_reduced_force(bad_log)


def test_scale_case_at() -> None:
    """scale_case_at doubles J at 6000 AT, preserves identity at 3000 AT, and validates input."""
    base = _load_team20_case()
    assert base.assembly is not None

    same = round4.scale_case_at(base, 3000.0)
    assert same.assembly is not None
    for orig_reg, same_reg in zip(base.assembly.regions, same.assembly.regions, strict=True):
        assert orig_reg.current_density == same_reg.current_density

    doubled = round4.scale_case_at(base, 6000.0)
    assert doubled.assembly is not None
    for orig_reg, dbl_reg in zip(base.assembly.regions, doubled.assembly.regions, strict=True):
        if orig_reg.role == "coil":
            assert orig_reg.current_density is not None
            assert dbl_reg.current_density is not None
            for orig_j, dbl_j in zip(
                orig_reg.current_density, dbl_reg.current_density, strict=True
            ):
                assert dbl_j == 2.0 * orig_j
                if orig_j == 0.0:
                    assert dbl_j == 0.0
        else:
            assert dbl_reg == orig_reg

    for bad_at in (0.0, -100.0, math.nan, math.inf, -math.inf, True):
        with pytest.raises(ValueError):
            round4.scale_case_at(base, bad_at)  # type: ignore[arg-type]


def test_incremental_mu_r_shipped_table() -> None:
    """incremental_mu_r matches hand-computed slopes on steel-team20 and clamps above 2.3 T."""
    mat = load_library().get("steel-team20")
    assert mat.bh_table is not None

    # At B=0.0: forward difference (27 - 0)/(0.01 - 0) = 2700 A/(m*T)
    assert round4.incremental_mu_r(mat.bh_table, 0.0) == pytest.approx(
        1.0 / (MU0 * 2700.0), rel=1e-12
    )
    # At B=1.75 T: central difference between (5950, 1.7) and (10100, 1.8) -> 4150 / 0.1 = 41500
    assert round4.incremental_mu_r(mat.bh_table, 1.75) == pytest.approx(
        1.0 / (MU0 * 41500.0), rel=1e-12
    )
    # At B=2.0 T: central difference between (21100, 1.95) and (32900, 2.05) -> 11800 / 0.1 = 118000
    assert round4.incremental_mu_r(mat.bh_table, 2.0) == pytest.approx(
        1.0 / (MU0 * 118000.0), rel=1e-12
    )
    # At B=2.3 T: backward difference (135000 - 110000)/(2.3 - 2.25) = 500000
    expected_23 = 1.0 / (MU0 * 500000.0)
    assert round4.incremental_mu_r(mat.bh_table, 2.3) == pytest.approx(expected_23, rel=1e-12)
    assert round4.incremental_mu_r(mat.bh_table, 2.5) == pytest.approx(expected_23, rel=1e-12)
    assert round4.incremental_mu_r(mat.bh_table, 3.5) == pytest.approx(expected_23, rel=1e-12)

    for bad_b in (-0.01, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            round4.incremental_mu_r(mat.bh_table, bad_b)  # type: ignore[arg-type]


def test_sum_nodal_force_over_box() -> None:
    """sum_nodal_force_over_box includes interior/face nodes within tol and excludes outside."""
    box = ((-0.01, 0.01), (-0.01, 0.01), (0.02, 0.05))
    points = np.array(
        [
            [0.0, 0.0, 0.03],  # strictly inside
            [-0.01, 0.01, 0.02],  # exact corner on box face
            [0.01 + 5e-10, 0.0, 0.05],  # inside within tol=1e-9
            [0.01 + 5e-9, 0.0, 0.05],  # outside tol=1e-9
            [0.0, 0.0, 0.10],  # strictly outside
        ],
        dtype=np.float64,
    )
    nodal_force = np.array(
        [
            [1.0, -2.0, -30.0],
            [0.5, 1.0, -10.0],
            [-0.5, 0.5, -5.0],
            [100.0, 100.0, -999.0],
            [50.0, 50.0, -888.0],
        ],
        dtype=np.float64,
    )
    tot = round4.sum_nodal_force_over_box(points, nodal_force, box, tol=1e-9)
    assert tot == pytest.approx((1.0, -0.5, -45.0))

    empty_tot = round4.sum_nodal_force_over_box(
        np.array([[1.0, 1.0, 1.0]]), np.array([[5.0, 5.0, 5.0]]), box
    )
    assert empty_tot == (0.0, 0.0, 0.0)


def test_analyse_nodal_and_no_54_4() -> None:
    """analyse_nodal prints comparison table, VTU self-check, estimator diff, and no 54.4 N."""
    records: list[dict[str, Any]] = [
        {
            "study": "nodal",
            "tag": "shipped_nodal",
            "elements": 68850,
            "nodes": 74060,
            "cell_size_min": 0.0001,
            "cell_size_max": 0.145,
            "samples": [33, 17],
            "force_z": -74.5,
            "quadrature_rel_delta": 0.002,
            "quadrature_sweep": [
                {
                    "samples": [33, 17],
                    "force_z": -74.5,
                    "force_n": [0.0, 0.0, -74.5],
                    "force_refined_z": -74.35,
                    "quadrature_rel_delta": 0.002,
                },
                {
                    "samples": [65, 33],
                    "force_z": -74.0,
                    "force_n": [0.0, 0.0, -74.0],
                    "force_refined_z": -73.95,
                    "quadrature_rel_delta": 0.0007,
                },
            ],
            "elmer_nodal_force_n": [0.01, -0.02, -55.5],
            "elmer_nodal_force_z": -55.5,
            "vtu_nodal_force_sum_n": [0.01, -0.02, -55.499],
            "vtu_nodal_force_sum_z": -55.499,
        },
        {
            "study": "saturated",
            "tag": "ignore_me",
            "elements": 68850,
            "nodes": 74060,
            "force_z": -100.0,
            "pole_mean_bz": -2.0,
        },
    ]
    out_default = round4.analyse_nodal(records)
    assert "shipped_nodal" in out_default
    assert "ignore_me" not in out_default
    assert "-74.500000" in out_default
    assert "-55.500000" in out_default
    assert "+19.000000" in out_default
    assert "VTU self-check [shipped_nodal]:" in out_default
    assert "ESTIMATOR DIFFERENCE [shipped_nodal]:" in out_default
    assert "54.4" not in out_default

    out_65 = round4.analyse_nodal(records, samples=(65, 33))
    assert "-74.000000" in out_65
    assert "+18.500000" in out_65
    assert "54.4" not in out_65


def test_analyse_saturated_spreads_and_self_consistency() -> None:
    """analyse_saturated prints stability, mu_inc, spreads, sweep table, and no 54.4 N."""
    records: list[dict[str, Any]] = [
        {
            "study": "saturated",
            "tag": "sat_shipped",
            "excitation_at": 6000.0,
            "elements": 68850,
            "nodes": 74060,
            "cell_size_min": 0.0001,
            "cell_size_max": 0.145,
            "pole_mean_bz": -2.0,
            "pole_mean_bz_rel_delta": 0.001,
            "incremental_mu_r": 6.744,
            "saturation_frac": 2.0 / 2.16,
            "samples": [33, 17],
            "force_z": -142.0,
            "quadrature_rel_delta": 0.004,
            "quadrature_sweep": [
                {
                    "samples": [33, 17],
                    "force_z": -142.0,
                    "force_n": [0.0, 0.0, -142.0],
                    "force_refined_z": -141.5,
                    "quadrature_rel_delta": 0.004,
                },
                {
                    "samples": [65, 33],
                    "force_z": -141.6,
                    "force_n": [0.0, 0.0, -141.6],
                    "force_refined_z": -141.5,
                    "quadrature_rel_delta": 0.0007,
                },
            ],
        },
        {
            "study": "saturated",
            "tag": "sat_resolved",
            "excitation_at": 6000.0,
            "elements": 99640,
            "nodes": 106272,
            "cell_size_min": 0.0001,
            "cell_size_max": 0.145,
            "pole_mean_bz": -2.01,
            "pole_mean_bz_rel_delta": 0.0005,
            "incremental_mu_r": 6.5,
            "saturation_frac": 2.01 / 2.16,
            "samples": [33, 17],
            "force_z": -140.0,
            "quadrature_rel_delta": 0.002,
            "quadrature_sweep": [
                {
                    "samples": [33, 17],
                    "force_z": -140.0,
                    "force_n": [0.0, 0.0, -140.0],
                    "force_refined_z": -139.8,
                    "quadrature_rel_delta": 0.002,
                },
                {
                    "samples": [65, 33],
                    "force_z": -140.1,
                    "force_n": [0.0, 0.0, -140.1],
                    "force_refined_z": -140.0,
                    "quadrature_rel_delta": 0.0007,
                },
            ],
        },
    ]
    out = round4.analyse_saturated(records, samples=(65, 33))
    assert "sat_shipped" in out
    assert "sat_resolved" in out
    assert "6.744" in out
    assert "92.5926%" in out
    assert "Available quadrature sweep per record" in out
    assert "pole_mean_Bz spread : 0.010000 T" in out
    assert "Fz spread at (65, 33) : 1.500000 N" in out
    assert "SATURATED SELF-CONSISTENCY:" in out
    assert "54.4" not in out
    for forbidden in ("PASS", "FAIL", "CLOSED", "gate"):
        assert forbidden.lower() not in out.lower()


def test_format_record_block_nodal_and_saturated() -> None:
    """format_record_block formats nodal and saturated records cleanly without 54.4 N."""
    common: dict[str, Any] = {
        "tag": "r4",
        "excitation_at": 3000.0,
        "elements": 68850,
        "nodes": 74060,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "surface_z": 0.0258,
        "wall_time_s": 120.5,
        "converged": True,
        "iterations": 12,
        "final_relative_residual": 1e-6,
        "pole_mean_bz": -1.75,
        "pole_mean_bz_rel_delta": 0.001,
        "samples": [33, 17],
        "force_z": -74.5,
        "force_refined_z": -74.4,
        "quadrature_rel_delta": 0.0013,
        "force_faces": {"z_min": -74.5},
    }
    nodal_block = round4.format_record_block(
        {
            **common,
            "study": "nodal",
            "elmer_nodal_force_n": [0.0, 0.0, -55.0],
            "elmer_nodal_force_z": -55.0,
            "vtu_nodal_force_sum_z": -55.0,
            "nodal_method": round4.NODAL_METHOD_DESC,
        }
    )
    assert "TEAM 20 Round-4 Study [nodal]: r4" in nodal_block
    assert "elmer_nodal_Fz" in nodal_block
    assert "54.4" not in nodal_block

    sat_block = round4.format_record_block(
        {
            **common,
            "study": "saturated",
            "excitation_at": 6000.0,
            "incremental_mu_r": 6.744,
            "saturation_frac": 0.9259,
        }
    )
    assert "TEAM 20 Round-4 Study [saturated]: r4" in sat_block
    assert "incremental_mu_r" in sat_block
    assert "54.4" not in sat_block


def test_cli_help_and_analyse_subcommand(tmp_path: Path) -> None:
    """Top-level and subcommand --help exit 0; analyse handles valid, missing, and bad JSON."""
    tool = str(TOOLS_DIR / "team20_force_round4.py")
    for args in (
        ["--help"],
        ["nodal", "--help"],
        ["saturated", "--help"],
        ["analyse", "--help"],
    ):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"

    nodal_path = tmp_path / "nodal.json"
    nodal_path.write_text(
        json.dumps(
            [
                {
                    "study": "nodal",
                    "tag": "n1",
                    "elements": 68850,
                    "nodes": 74060,
                    "force_z": -74.5,
                    "elmer_nodal_force_z": -55.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    proc_nodal = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "nodal", "--out", str(nodal_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nodal.returncode == 0, proc_nodal.stderr
    assert "ESTIMATOR DIFFERENCE" in proc_nodal.stdout

    sat_path = tmp_path / "sat.json"
    sat_path.write_text(
        json.dumps(
            [
                {
                    "study": "saturated",
                    "tag": "s1",
                    "excitation_at": 6000.0,
                    "elements": 68850,
                    "nodes": 74060,
                    "pole_mean_bz": -2.0,
                    "force_z": -142.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    proc_sat = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "saturated", "--out", str(sat_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sat.returncode == 0, proc_sat.stderr
    assert "SATURATED SELF-CONSISTENCY:" in proc_sat.stdout

    proc_missing = subprocess.run(
        [
            sys.executable,
            tool,
            "analyse",
            "--kind",
            "nodal",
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
        [sys.executable, tool, "analyse", "--kind", "saturated", "--out", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert "ERROR:" in proc_bad.stderr
