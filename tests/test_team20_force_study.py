"""Fast no-Docker unit tests for the TEAM 20 round-3 force study runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from magwave.cases import Case
from magwave.engines.elmer.force import pole_force_box
from magwave.engines.elmer.mesh import write_assembly_mesh

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_force_round3 as round3  # noqa: E402


def _load_team20_case() -> Case:
    return Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))


def _interval_cell_count(axis_lines: list[float], lo: float, hi: float, tol: float = 1e-12) -> int:
    pts = [float(v) for v in axis_lines if lo - tol <= float(v) <= hi + tol]
    assert pts, f"no axis lines in [{lo}, {hi}]"
    assert pts[0] == pytest.approx(lo, abs=tol)
    assert pts[-1] == pytest.approx(hi, abs=tol)
    return len(pts) - 1


def test_shipped_mesh_hex_and_node_counts(tmp_path: Path) -> None:
    """Shipped TEAM 20 case meshes to 68850 hexes and 74060 nodes without overrides."""
    case = _load_team20_case()
    assert case.assembly is not None
    elem_size = float(case.assembly.element_size or 0.012)

    info = write_assembly_mesh(
        tmp_path / "shipped",
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=elem_size,
    )
    assert info["elements"] == 68850
    assert info["nodes"] == 74060

    box = pole_force_box(case.assembly)
    assert box[2][0] == pytest.approx(0.0258, abs=1e-12)


@pytest.mark.parametrize(
    ("axial_cells", "expected_hexes", "expected_nodes"),
    [
        (17, 82680, 88560),
        (33, 116600, 123984),
        (65, 184440, 194832),
    ],
)
def test_axial_override_meshes(
    tmp_path: Path,
    axial_cells: int,
    expected_hexes: int,
    expected_nodes: int,
) -> None:
    """Axial layer overrides realise exact pole cell counts and 0.0966/N m spacing."""
    base_case = _load_team20_case()
    case = round3.build_resolved_case(base_case, side_cell_mm=1.75)
    assert case.assembly is not None
    elem_size = float(case.assembly.element_size or 0.012)

    overrides = round3.build_axial_overrides(gap_layers=3, axial_cells=axial_cells)
    info = write_assembly_mesh(
        tmp_path / f"axial_{axial_cells}",
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=elem_size,
        layer_overrides=overrides,
    )
    assert info["elements"] == expected_hexes
    assert info["nodes"] == expected_nodes

    stats = round3.measure_mesh_stats(info)
    expected_dz = 0.0966 / float(axial_cells)
    assert stats["pole_axial_cells"] == axial_cells
    assert stats["pole_axial_min_m"] == pytest.approx(expected_dz, rel=1e-12, abs=1e-15)
    assert stats["pole_axial_max_m"] == pytest.approx(expected_dz, rel=1e-12, abs=1e-15)
    assert stats["pole_axial_mean_m"] == pytest.approx(expected_dz, rel=1e-12, abs=1e-15)
    assert stats["cell_size_min"] == pytest.approx(0.0001, abs=1e-12)
    assert stats["cell_size_max"] == pytest.approx(float(info["cell_size_max"]), abs=1e-12)

    box = pole_force_box(case.assembly)
    assert box[2][0] == pytest.approx(0.0258, abs=1e-12)


@pytest.mark.parametrize(
    ("coil_leg_layers", "coil_plate_layers", "expected_hexes", "expected_nodes"),
    [
        (0, 0, 99640, 106272),
        (3, 0, 107160, 114144),
        (0, 3, 103880, 110700),
        (3, 3, 111720, 118900),
    ],
)
def test_gap_override_meshes(
    tmp_path: Path,
    coil_leg_layers: int,
    coil_plate_layers: int,
    expected_hexes: int,
    expected_nodes: int,
) -> None:
    """Gap overrides refine both coil-to-leg x gaps and top coil-to-plate z gap cleanly."""
    base_case = _load_team20_case()
    case = round3.build_resolved_case(base_case, side_cell_mm=1.75)
    assert case.assembly is not None
    elem_size = float(case.assembly.element_size or 0.012)

    overrides = round3.build_gap_overrides(
        gap_layers=3,
        coil_leg_layers=coil_leg_layers,
        coil_plate_layers=coil_plate_layers,
    )
    info = write_assembly_mesh(
        tmp_path / f"gaps_{coil_leg_layers}_{coil_plate_layers}",
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=elem_size,
        layer_overrides=overrides,
    )
    assert info["elements"] == expected_hexes
    assert info["nodes"] == expected_nodes

    gx = [float(x) for x in info["axis_lines"]["x"]]
    gz = [float(z) for z in info["axis_lines"]["z"]]
    expected_leg = 3 if coil_leg_layers == 3 else 1
    expected_plate = 3 if coil_plate_layers == 3 else 1

    assert _interval_cell_count(gx, -0.0385, -0.0375) == expected_leg
    assert _interval_cell_count(gx, 0.0375, 0.0385) == expected_leg
    assert _interval_cell_count(gz, 0.1233, 0.125) == expected_plate
    assert _interval_cell_count(gz, 0.025, 0.0266) == 3

    # [0.025, 0.0267] spans pole bottom z=0.0266 and is non-elementary.
    with pytest.raises(ValueError, match="elementary interval"):
        write_assembly_mesh(
            tmp_path / "bad_bottom_gap",
            regions=case.assembly.regions,
            outer_box=case.assembly.outer_box,
            element_size=elem_size,
            layer_overrides=((2, 0.025, 0.0267, 3),),
        )


def test_analyse_quadrature_converged_and_unconverged() -> None:
    """Quadrature analysis checks (17, 9) vs finest against the 5 % gate."""
    base = {"elements": 68850, "wall_time_s": 160.0, "quadrature_rel_delta": 0.01}
    converged = [
        {**base, "study": "quadrature", "tag": "q9x5", "samples": [9, 5], "force_z": -77.2},
        {**base, "study": "quadrature", "tag": "q17x9", "samples": [17, 9], "force_z": -75.0},
        {**base, "study": "quadrature", "tag": "q33x17", "samples": [33, 17], "force_z": -74.5},
    ]
    out_conv = round3.analyse_quadrature(converged)
    assert "QUADRATURE CONVERGED" in out_conv
    assert "QUADRATURE NOT CONVERGED" not in out_conv

    unconverged = [
        {**base, "study": "quadrature", "tag": "q9x5", "samples": [9, 5], "force_z": -80.0},
        {**base, "study": "quadrature", "tag": "q17x9", "samples": [17, 9], "force_z": -75.0},
        {**base, "study": "quadrature", "tag": "q33x17", "samples": [33, 17], "force_z": -70.0},
    ]
    out_unconv = round3.analyse_quadrature(unconverged)
    assert "QUADRATURE NOT CONVERGED" in out_unconv

    missing_17x9 = [converged[0], converged[2]]
    assert "(17, 9) setting is missing" in round3.analyse_quadrature(missing_17x9)

    no_finer = [converged[0], converged[1]]
    assert "no setting finer than (17, 9)" in round3.analyse_quadrature(no_finer)


def test_analyse_axial_closed_not_closed_and_oscillatory() -> None:
    """Axial analysis computes observed order, Richardson estimate, GCI, and verdict."""
    # Exact 2nd-order sequence with r_h = 2: h = 1/16, 1/32, 1/64 -> F_extrap = -54.0 N (< 5% of 54.4)
    closed_records = [
        {
            "study": "axial",
            "tag": "ax64",
            "axial_cells": 64,
            "pole_axial_cells": 64,
            "pole_axial_min_m": 0.0966 / 64.0,
            "pole_axial_max_m": 0.0966 / 64.0,
            "pole_axial_mean_m": 0.0966 / 64.0,
            "side_cell_m": 1.75e-3,
            "gap_layers": 3,
            "elements": 182320,
            "nodes": 192600,
            "wall_time_s": 800.0,
            "force_z": -54.5,
            "quadrature_rel_delta": 0.005,
        },
        {
            "study": "axial",
            "tag": "ax16",
            "axial_cells": 16,
            "pole_axial_cells": 16,
            "pole_axial_min_m": 0.0966 / 16.0,
            "pole_axial_max_m": 0.0966 / 16.0,
            "pole_axial_mean_m": 0.0966 / 16.0,
            "side_cell_m": 1.75e-3,
            "gap_layers": 3,
            "elements": 80560,
            "nodes": 86300,
            "wall_time_s": 200.0,
            "force_z": -62.0,
            "quadrature_rel_delta": 0.02,
        },
        {
            "study": "axial",
            "tag": "ax32",
            "axial_cells": 32,
            "pole_axial_cells": 32,
            "pole_axial_min_m": 0.0966 / 32.0,
            "pole_axial_max_m": 0.0966 / 32.0,
            "pole_axial_mean_m": 0.0966 / 32.0,
            "side_cell_m": 1.75e-3,
            "gap_layers": 3,
            "elements": 114480,
            "nodes": 121700,
            "wall_time_s": 400.0,
            "force_z": -56.0,
            "quadrature_rel_delta": 0.01,
        },
    ]
    out_closed = round3.analyse_axial(closed_records)
    assert "observed_order_p         : 2.000000" in out_closed
    assert "|Fz_extrap| = 54.000000 N" in out_closed
    assert "finest_disc_error_pct    : 0.9259%" in out_closed
    assert "finest_GCI_pct           : 1.1574%" in out_closed
    assert "VERDICT: CLOSED" in out_closed
    assert "NOT CLOSED" not in out_closed

    # Monotone contracting with p=2, but F_extrap = -62.0 N (> 5% of 54.4) -> NOT CLOSED
    far_records = [
        {**closed_records[1], "force_z": -70.0},
        {**closed_records[2], "force_z": -64.0},
        {**closed_records[0], "force_z": -62.5},
    ]
    out_far = round3.analyse_axial(far_records)
    assert "VERDICT: NOT CLOSED" in out_far
    assert "> 5%" in out_far

    # Oscillatory / non-monotone ladder -> NOT CLOSED with stated reason
    osc_records = [
        {**closed_records[1], "force_z": -64.0},
        {**closed_records[2], "force_z": -72.0},
        {**closed_records[0], "force_z": -66.0},
    ]
    out_osc = round3.analyse_axial(osc_records)
    assert "VERDICT: NOT CLOSED" in out_osc
    assert "not monotone contracting" in out_osc


def test_analyse_gaps_sorting_and_deltas() -> None:
    """Gap analysis orders baseline -> +coil-leg -> +coil-plate -> both with relative deltas."""
    records = [
        {
            "study": "gaps",
            "tag": "both3",
            "coil_leg_layers": 3,
            "coil_plate_layers": 3,
            "elements": 111720,
            "wall_time_s": 700.0,
            "force_z": -60.0,
        },
        {
            "study": "gaps",
            "tag": "plate3",
            "coil_leg_layers": 0,
            "coil_plate_layers": 3,
            "elements": 103880,
            "wall_time_s": 620.0,
            "force_z": -62.0,
        },
        {
            "study": "gaps",
            "tag": "base",
            "coil_leg_layers": 0,
            "coil_plate_layers": 0,
            "elements": 99640,
            "wall_time_s": 600.0,
            "force_z": -64.0,
        },
        {
            "study": "gaps",
            "tag": "leg3",
            "coil_leg_layers": 3,
            "coil_plate_layers": 0,
            "elements": 107160,
            "wall_time_s": 650.0,
            "force_z": -63.0,
        },
    ]
    out = round3.analyse_gaps(records)
    pos_base = out.index("| base |")
    pos_leg = out.index("| leg3 |")
    pos_plate = out.index("| plate3 |")
    pos_both = out.index("| both3 |")
    assert pos_base < pos_leg < pos_plate < pos_both
    assert "base -> leg3: dF = +1.000000 N" in out
    assert "leg3 -> plate3: dF = +1.000000 N" in out
    assert "plate3 -> both3: dF = +2.000000 N" in out


def test_analyse_cli_without_docker(tmp_path: Path) -> None:
    """CLI `analyse` reads mixed and separate JSON files and exits 0 without Docker."""
    quad_recs = [
        {
            "study": "quadrature",
            "tag": "q9x5",
            "samples": [9, 5],
            "elements": 68850,
            "wall_time_s": 164.0,
            "force_z": -77.2,
            "quadrature_rel_delta": 0.03,
        },
        {
            "study": "quadrature",
            "tag": "q17x9",
            "samples": [17, 9],
            "elements": 68850,
            "wall_time_s": 165.0,
            "force_z": -74.9,
            "quadrature_rel_delta": 0.01,
        },
        {
            "study": "quadrature",
            "tag": "q33x17",
            "samples": [33, 17],
            "elements": 68850,
            "wall_time_s": 166.0,
            "force_z": -74.5,
            "quadrature_rel_delta": 0.002,
        },
    ]
    axial_recs = [
        {
            "study": "axial",
            "tag": "ax16",
            "axial_cells": 16,
            "pole_axial_cells": 16,
            "pole_axial_mean_m": 0.0966 / 16.0,
            "side_cell_m": 1.75e-3,
            "gap_layers": 3,
            "elements": 80560,
            "nodes": 86300,
            "wall_time_s": 200.0,
            "force_z": -62.0,
            "quadrature_rel_delta": 0.02,
        },
        {
            "study": "axial",
            "tag": "ax32",
            "axial_cells": 32,
            "pole_axial_cells": 32,
            "pole_axial_mean_m": 0.0966 / 32.0,
            "side_cell_m": 1.75e-3,
            "gap_layers": 3,
            "elements": 114480,
            "nodes": 121700,
            "wall_time_s": 400.0,
            "force_z": -56.0,
            "quadrature_rel_delta": 0.01,
        },
        {
            "study": "axial",
            "tag": "ax64",
            "axial_cells": 64,
            "pole_axial_cells": 64,
            "pole_axial_mean_m": 0.0966 / 64.0,
            "side_cell_m": 1.75e-3,
            "gap_layers": 3,
            "elements": 182320,
            "nodes": 192600,
            "wall_time_s": 800.0,
            "force_z": -54.5,
            "quadrature_rel_delta": 0.005,
        },
    ]
    gaps_recs = [
        {
            "study": "gaps",
            "tag": "base",
            "coil_leg_layers": 0,
            "coil_plate_layers": 0,
            "elements": 99640,
            "wall_time_s": 600.0,
            "force_z": -64.0,
        },
        {
            "study": "gaps",
            "tag": "leg3",
            "coil_leg_layers": 3,
            "coil_plate_layers": 0,
            "elements": 107160,
            "wall_time_s": 650.0,
            "force_z": -63.0,
        },
    ]

    combined_path = tmp_path / "combined.json"
    combined_path.write_text(json.dumps(quad_recs + axial_recs + gaps_recs), encoding="utf-8")

    proc_all = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "team20_force_round3.py"),
            "analyse",
            "--kind",
            "all",
            "--out",
            str(combined_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_all.returncode == 0
    assert "QUADRATURE CONVERGED" in proc_all.stdout
    assert "VERDICT: CLOSED" in proc_all.stdout
    assert "base -> leg3" in proc_all.stdout

    q_path = tmp_path / "quad.json"
    a_path = tmp_path / "axial.json"
    g_path = tmp_path / "gaps.json"
    q_path.write_text(json.dumps(quad_recs), encoding="utf-8")
    a_path.write_text(json.dumps(axial_recs), encoding="utf-8")
    g_path.write_text(json.dumps(gaps_recs), encoding="utf-8")

    proc_split = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "team20_force_round3.py"),
            "analyse",
            "--kind",
            "all",
            "--quadrature-out",
            str(q_path),
            "--axial-out",
            str(a_path),
            "--gaps-out",
            str(g_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_split.returncode == 0
    assert "QUADRATURE CONVERGED" in proc_split.stdout
    assert "VERDICT: CLOSED" in proc_split.stdout
    assert "base -> leg3" in proc_split.stdout

    proc_missing = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "team20_force_round3.py"),
            "analyse",
            "--kind",
            "quadrature",
            "--out",
            str(tmp_path / "missing.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 1
    assert "ERROR:" in proc_missing.stderr


def test_tool_cli_help_and_helpers() -> None:
    """Top-level and subcommand --help exit 0, and sample/formatting helpers behave cleanly."""
    tool = str(TOOLS_DIR / "team20_force_round3.py")
    for args in (
        ["--help"],
        ["quadrature", "--help"],
        ["axial", "--help"],
        ["gaps", "--help"],
        ["analyse", "--help"],
    ):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"

    assert round3.parse_samples("17,9") == (17, 9)
    for bad in ("9", "2,5", "a,b", "9,5,1"):
        with pytest.raises(argparse.ArgumentTypeError):
            round3.parse_samples(bad)

    rec: dict[str, Any] = {
        "study": "axial",
        "tag": "ax17",
        "axial_cells": 17,
        "pole_axial_cells": 17,
        "pole_axial_min_m": 0.0966 / 17.0,
        "pole_axial_max_m": 0.0966 / 17.0,
        "pole_axial_mean_m": 0.0966 / 17.0,
        "side_cell_m": 1.75e-3,
        "gap_layers": 3,
        "samples": [9, 5],
        "surface_z": 0.0258,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.145,
        "elements": 82680,
        "nodes": 88560,
        "wall_time_s": 400.0,
        "converged": True,
        "iterations": 15,
        "final_relative_residual": 1e-6,
        "pole_mean_bz": -1.75,
        "pole_mean_bz_rel_error": 0.0,
        "force_z": -63.0,
        "force_refined_z": -62.5,
        "quadrature_rel_delta": 0.008,
        "force_faces": {"z_min": -63.0},
    }
    block = round3.format_record_block(rec)
    assert "TEAM 20 Round-3 Study [axial]: ax17" in block
    assert "82680 hexes, 88560 nodes" in block
    assert "z_min  = -63.000000 N" in block
