"""Fast unit tests for TEAM 20 clearance layer overrides and force ladder analysis."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case
from magwave.engines.elmer import ElmerEngine
from magwave.engines.elmer.force import pole_force_box
from magwave.engines.elmer.mesh import write_assembly_mesh

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from team20_force_ladder import (  # noqa: E402
    _format_rung_block,
    _richardson_estimate,
    analyse_ladder,
    build_ladder_case,
)


def _load_team20_case() -> Case:
    return Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))


def _read_mesh_points(mesh_dir: Path) -> np.ndarray:
    coords = []
    for line in (mesh_dir / "mesh.nodes").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        coords.append((float(parts[2]), float(parts[3]), float(parts[4])))
    return np.asarray(coords, dtype=np.float64)


def _write_test_vtu(path: Path, points: np.ndarray, b_nodal: np.ndarray) -> None:
    pts_f64 = np.ascontiguousarray(points, dtype="<f8")
    b_f64 = np.ascontiguousarray(b_nodal, dtype="<f8")
    pts_bytes = pts_f64.tobytes()
    b_bytes = b_f64.tobytes()
    pts_block = struct.pack("<I", len(pts_bytes)) + pts_bytes
    b_block = struct.pack("<I", len(b_bytes)) + b_bytes
    offset_b = len(pts_block)
    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
        "  <UnstructuredGrid>\n"
        f'    <Piece NumberOfPoints="{pts_f64.shape[0]}" NumberOfCells="0">\n'
        "      <Points>\n"
        '        <DataArray type="Float64" NumberOfComponents="3" format="appended" offset="0"/>\n'
        "      </Points>\n"
        "      <PointData>\n"
        '        <DataArray type="Float64" Name="magnetic flux density" NumberOfComponents="3" '
        f'format="appended" offset="{offset_b}"/>\n'
        "      </PointData>\n"
        "    </Piece>\n"
        "  </UnstructuredGrid>\n"
        '  <AppendedData encoding="raw">\n_'
    ).encode()
    footer = b"\n  </AppendedData>\n</VTKFile>\n"
    path.write_bytes(header + pts_block + b_block + footer)


def _bracketing_planes(axis_lines: list[float], coord: float) -> tuple[float, float]:
    for lo, hi in zip(axis_lines, axis_lines[1:], strict=False):
        if lo + 1e-12 < coord < hi - 1e-12:
            return float(lo), float(hi)
    raise AssertionError(f"coordinate {coord!r} sits on or outside grid lines")


@pytest.mark.parametrize("gap_layers", [3, 5, 7])
def test_clearance_layers_override(tmp_path: Path, gap_layers: int) -> None:
    """Clearance [0.025, 0.0266] gets exact gap_layers and z_min sits inside the middle cell."""
    base_case = _load_team20_case()
    case = build_ladder_case(base_case, side_cell_mm=1.75)
    assert case.assembly is not None

    info = write_assembly_mesh(
        tmp_path / f"gap_{gap_layers}",
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=float(case.assembly.element_size or 0.012),
        layer_overrides=((2, 0.025, 0.0266, gap_layers),),
    )

    gz = [float(z) for z in info["axis_lines"]["z"]]
    gap_z = [z for z in gz if 0.025 - 1e-12 <= z <= 0.0266 + 1e-12]
    assert len(gap_z) - 1 == gap_layers

    box = pole_force_box(case.assembly)
    z_min = float(box[2][0])
    assert z_min == pytest.approx(0.0258, abs=1e-12)

    mid_idx = gap_layers // 2
    z_lo = gap_z[mid_idx]
    z_hi = gap_z[mid_idx + 1]
    assert 0.025 + 1e-12 < z_lo < z_min < z_hi < 0.0266 - 1e-12
    assert 0.5 * (z_lo + z_hi) == pytest.approx(z_min, abs=1e-12)


def test_multiple_layer_overrides_on_same_axis(tmp_path: Path) -> None:
    """Two non-overlapping overrides on the same axis both apply in one call."""
    base_case = _load_team20_case()
    case = build_ladder_case(base_case, side_cell_mm=1.75)
    assert case.assembly is not None

    info = write_assembly_mesh(
        tmp_path / "multi_override",
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=float(case.assembly.element_size or 0.012),
        layer_overrides=((2, 0.025, 0.0266, 3), (2, 0.0266, 0.0267, 2)),
    )
    gz = [float(z) for z in info["axis_lines"]["z"]]
    gap_z = [z for z in gz if 0.025 - 1e-12 <= z <= 0.0266 + 1e-12]
    coil_gap_z = [z for z in gz if 0.0266 - 1e-12 <= z <= 0.0267 + 1e-12]
    assert len(gap_z) - 1 == 3
    assert len(coil_gap_z) - 1 == 2


@pytest.mark.parametrize("side_cell_m", [1.75e-3, 7.0e-3 / 6.0, 7.0e-3 / 9.0])
def test_side_cells_sit_in_air(tmp_path: Path, side_cell_m: float) -> None:
    """Force box x/y faces sit strictly inside air cells between pole and coil faces."""
    base_case = _load_team20_case()
    assert base_case.assembly is not None
    regions = tuple(
        replace(reg, element_size=(side_cell_m, side_cell_m, 0.006)) if reg.name == "pole" else reg
        for reg in base_case.assembly.regions
    )
    info = write_assembly_mesh(
        tmp_path / "side_air",
        regions=regions,
        outer_box=base_case.assembly.outer_box,
        element_size=float(base_case.assembly.element_size or 0.012),
        layer_overrides=((2, 0.025, 0.0266, 3),),
    )

    gx = [float(x) for x in info["axis_lines"]["x"]]
    gy = [float(y) for y in info["axis_lines"]["y"]]
    (x_min, x_max), (y_min, y_max), _ = pole_force_box(base_case.assembly)

    x_lo_m, x_hi_m = _bracketing_planes(gx, x_min)
    assert -0.0195 + 1e-12 < x_lo_m < x_min < x_hi_m < -0.0125 - 1e-12

    x_lo_p, x_hi_p = _bracketing_planes(gx, x_max)
    assert 0.0125 + 1e-12 < x_lo_p < x_max < x_hi_p < 0.0195 - 1e-12

    y_lo_m, y_hi_m = _bracketing_planes(gy, y_min)
    assert -0.0195 + 1e-12 < y_lo_m < y_min < y_hi_m < -0.005 - 1e-12

    y_lo_p, y_hi_p = _bracketing_planes(gy, y_max)
    assert 0.005 + 1e-12 < y_lo_p < y_max < y_hi_p < 0.0195 - 1e-12


def test_default_mesh_unchanged(tmp_path: Path) -> None:
    """Default mesh keeps 1 clearance layer, z lines [0.025, 0.0266, 0.0267], 68850 hexes."""
    case = _load_team20_case()
    assert case.assembly is not None
    elem_size = float(case.assembly.element_size or 0.012)

    dir_default = tmp_path / "default"
    info_default = write_assembly_mesh(
        dir_default,
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=elem_size,
    )

    dir_empty = tmp_path / "empty_override"
    info_empty = write_assembly_mesh(
        dir_empty,
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=elem_size,
        layer_overrides=(),
    )

    assert info_default == info_empty
    assert info_default["elements"] == 68850

    gz = [float(z) for z in info_default["axis_lines"]["z"]]
    gap_z = [z for z in gz if 0.025 - 1e-12 <= z <= 0.0266 + 1e-12]
    assert len(gap_z) - 1 == 1

    z_bracket = [z for z in gz if 0.025 - 1e-12 <= z <= 0.0267 + 1e-12]
    assert z_bracket == pytest.approx([0.025, 0.0266, 0.0267], abs=1e-12)

    for fname in ("mesh.header", "mesh.nodes", "mesh.elements", "mesh.boundary"):
        assert (dir_default / fname).read_bytes() == (dir_empty / fname).read_bytes()


def test_bad_layer_override_rejected(tmp_path: Path) -> None:
    """Invalid axes, bounds, cell counts, bools, and non-adjacent/non-grid pairs raise ValueError."""
    case = _load_team20_case()
    assert case.assembly is not None
    elem_size = float(case.assembly.element_size or 0.012)

    bad_specs: list[Any] = [
        ((3, 0.025, 0.0266, 3),),
        ((-1, 0.025, 0.0266, 3),),
        ((True, 0.025, 0.0266, 3),),
        ((2, 0.0266, 0.0266, 3),),
        ((2, 0.0266, 0.025, 3),),
        ((2, 0.025, 0.0266, 0),),
        ((2, 0.025, 0.0266, -2),),
        ((2, 0.025, 0.0266, True),),
        ((2, 0.025, 0.0266, False),),
        ((2, math.nan, 0.0266, 3),),
        ((2, 0.025, math.inf, 3),),
    ]
    for idx, bad in enumerate(bad_specs):
        with pytest.raises(ValueError):
            write_assembly_mesh(
                tmp_path / f"bad_{idx}",
                regions=case.assembly.regions,
                outer_box=case.assembly.outer_box,
                element_size=elem_size,
                layer_overrides=bad,
            )
        with pytest.raises(ValueError):
            ElmerEngine(assembly_layer_overrides=bad)

    # Non-adjacent grid faces (skips 0.0266) and typo (0.0265 not a grid line).
    for idx, non_adj in enumerate(
        [
            ((2, 0.025, 0.0267, 3),),
            ((2, 0.025, 0.0265, 3),),
            ((2, 0.005, 0.010, 3),),
        ]
    ):
        with pytest.raises(ValueError) as excinfo:
            write_assembly_mesh(
                tmp_path / f"non_adj_{idx}",
                regions=case.assembly.regions,
                outer_box=case.assembly.outer_box,
                element_size=elem_size,
                layer_overrides=non_adj,
            )
        msg = str(excinfo.value)
        assert "axis 2" in msg
        assert "0.025" in msg or "0.005" in msg
        assert "nearest grid lines" in msg


def test_engine_layer_overrides_report_and_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ElmerEngine passes layer_overrides to mesh prep and records them in the solve report."""
    case = build_ladder_case(_load_team20_case(), side_cell_mm=1.75)
    override = ((2, 0.025, 0.0266, 3),)
    eng = ElmerEngine(material_model="nonlinear", assembly_layer_overrides=override)
    assert eng.assembly_layer_overrides == override

    monkeypatch.setattr("magwave.engines.elmer.engine.ensure_docker_image", lambda *_a, **_k: None)
    monkeypatch.setattr("magwave.engines.elmer.engine.image_digest", lambda *_a, **_k: "sha256:0")

    def _fake_solve(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        workdir = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        pts = _read_mesh_points(workdir / "mesh")
        b_nodal = np.zeros_like(pts)
        b_nodal[:, 2] = -1.75
        _write_test_vtu(workdir / "result.vtu", pts, b_nodal)
        (workdir / "solve.log").write_text(
            "\n".join(
                [
                    "MAIN: Version: 9.0 (Rev: unknown, Compiled: 2024-04-12)",
                    "ComputeChange: NS (ITER=1) (NRM,RELC): ( 1.0  1e-9 ) :: mgdyn",
                ]
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="SOLVED\n", stderr="")

    monkeypatch.setattr("magwave.engines.elmer.engine.subprocess.run", _fake_solve)
    _res, rep = eng.solve_with_report(case)
    assert rep["layer_overrides"] == [[2, 0.025, 0.0266, 3]]

    eng_default = ElmerEngine(material_model="nonlinear")
    _res_def, rep_def = eng_default.solve_with_report(case)
    assert rep_def["layer_overrides"] == []


def test_force_ladder_analyse_converged_and_not_converged(tmp_path: Path) -> None:
    """Ladder --analyse reports Richardson estimates and enforces both verdict criteria."""
    # Converged 3-rung ladder: ratio = (-55.98 - (-55.0)) / (-55.0 - (-54.5)) = 1.96
    # r_h_gap = 7/5 = 1.4 -> p_gap = 2.0; r_h_side = 1.5 -> p_side = 1.659 (17% diff <= 20%)
    converged_records = [
        {
            "tag": "r3",
            "side_cell_m": 7.0e-3 / 9.0,
            "gap_layers": 7,
            "clearance_layers": 7,
            "elements": 207765,
            "wall_time_s": 500.0,
            "force_z": -54.5,
        },
        {
            "tag": "r1",
            "side_cell_m": 1.75e-3,
            "gap_layers": 3,
            "clearance_layers": 3,
            "elements": 95400,
            "wall_time_s": 120.0,
            "force_z": -55.98,
        },
        {
            "tag": "r2",
            "side_cell_m": 7.0e-3 / 6.0,
            "gap_layers": 5,
            "clearance_layers": 5,
            "elements": 135360,
            "wall_time_s": 250.0,
            "force_z": -55.0,
        },
    ]
    out_text = analyse_ladder(converged_records)
    assert "Gap-layer thickness ratio" in out_text
    assert "Side-cell ratio" in out_text
    assert "finest_GCI_pct" in out_text
    assert "gate: GCI" in out_text
    assert "CONVERGED" in out_text
    assert "NOT CONVERGED" not in out_text

    # Raw error < 5% (~4.49%) but Roache GCI (1.25x = ~5.62%) > 5% -> NOT CONVERGED
    gci_fail_records = [
        {**converged_records[1], "force_z": -61.16},
        {**converged_records[2], "force_z": -56.75},
        {**converged_records[0], "force_z": -54.50},
    ]
    gci_fail_text = analyse_ladder(gci_fail_records)
    assert "NOT CONVERGED" in gci_fail_text
    assert "gap-ratio GCI" in gci_fail_text
    assert "raw 4.49%" in gci_fail_text
    assert "gate: GCI" in gci_fail_text

    est, _est_lines = _richardson_estimate(
        label="test",
        f2=-56.75,
        f3=-54.50,
        ratio=1.96,
        r_h=1.4,
    )
    assert est["valid"] is True
    assert est["disc_err"] < 0.05
    assert est["gci"] > 0.05
    assert est["gci"] == pytest.approx(1.25 * est["disc_err"])

    # Rung formatting handles both missing (n/a) and present quadrature error fields
    minimal_record = {
        "tag": "r1",
        "side_cell_m": 1.75e-3,
        "gap_layers": 3,
        "clearance_layers": 3,
        "surface_z": 0.0258,
        "middle_layer_centre": 0.0258,
        "elements": 95400,
        "nodes": 100000,
        "wall_time_s": 120.0,
        "converged": True,
        "iterations": 12,
        "final_relative_residual": 1e-6,
        "pole_mean_bz": -1.75,
        "pole_mean_bz_rel_error": 0.0,
        "force_z": -55.98,
        "force_faces": {"z_min": -55.98},
    }
    assert "quadrature              : n/a" in _format_rung_block(minimal_record)
    with_quad = {
        **minimal_record,
        "quadrature_rel_delta": 0.001234,
        "force_refined_z": -55.9123,
    }
    quad_block = _format_rung_block(with_quad)
    assert "(9,5) -> (17,9) rel_delta = 0.1234%  force_refined_z = -55.9123 N" in quad_block

    # Unconverged: oscillatory differences -> NOT CONVERGED
    osc_records = [
        {**converged_records[1], "force_z": -60.0},
        {**converged_records[2], "force_z": -52.0},
        {**converged_records[0], "force_z": -55.0},
    ]
    osc_text = analyse_ladder(osc_records)
    assert "NOT CONVERGED" in osc_text

    # Verify CLI --analyse round-trip without Docker
    json_path = tmp_path / "ladder.json"
    json_path.write_text(json.dumps(converged_records), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "team20_force_ladder.py"),
            "--analyse",
            "--out",
            str(json_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "CONVERGED" in proc.stdout
