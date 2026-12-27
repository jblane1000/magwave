"""Fast no-Docker unit tests for the TEAM 20 round-14 coil-current tool."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import AssemblyRegion, Case
from magwave.engines.elmer.deck import assembly_sif
from magwave.engines.elmer.mesh import write_assembly_mesh

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_coil_current as cc  # noqa: E402

SHIPPED_PATH = cc.round3.TEAM20_CASE_PATH
SHIPPED_SNAPSHOT = SHIPPED_PATH.read_bytes()


def _synthetic_assembly_sif(*, coil_name: str = "coil") -> str:
    return assembly_sif(
        regions=(
            (1, "air", "air", None),
            (2, "pole", "steel", None),
            (3, coil_name, "coil", (0.0, 0.0, 0.0)),
        ),
        steel_material="steel-team20",
        bh_table=((0.0, 0.0), (1000.0, 1.0)),
        saturation_B=None,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
        material_model="nonlinear",
        linear_mu_r=None,
    )


def _make_record(
    *,
    tag: str = "B0",
    mechanism: str = "coil",
    gauge: str = "tree",
    sym_mean: float = 6.837264147090473e-4,
    sym_max: float = 0.085550505214401,
    m: tuple[float, float, float] = (
        0.002563771465569138,
        0.0019140470853001156,
        -3.0958054353313393,
    ),
    maxwell_force_z: float = -82.62630692883515,
    pole_exact_bz: float = -1.7682175555482644,
    converged: bool = True,
    iterations: int = 8,
    final_relative_residual: float = 8.3644962e-6,
    loop_current_a: float = 3000.0,
) -> dict[str, Any]:
    h = cc.boxfamily.rung_half_extent(tag) if tag in cc.RUNG_SCALES else 0.25
    return {
        "study": cc.STUDY,
        "kind": "team20",
        "tag": tag,
        "arm": cc.RUNG_ARMS.get(tag, "baseline"),
        "scale": cc.RUNG_SCALES.get(tag, 1.0),
        "half_extent_m": h,
        "outer_box": [[-h, h], [-h, h], [-h, h]],
        "timestamp": "2026-12-27T13:00:00+00:00",
        "excitation_at": cc.BASE_EXCITATION_AT,
        "gauge": gauge,
        "boundary_form": "dirichlet",
        "mechanism": mechanism,
        "current_model": cc.COIL_CURRENT_MODEL_DESC
        if mechanism == "coil"
        else cc.JFIX_CURRENT_MODEL_DESC,
        "coil_body_merged": mechanism == "coil",
        "cell_j_source": "coilcurrent e" if mechanism == "coil" else "jfix",
        "iterations": iterations,
        "max_iterations": 40,
        "final_relative_residual": final_relative_residual,
        "relc_history": [0.5, 0.1, final_relative_residual],
        "converged": converged,
        "wall_time_s": 219.0,
        "returncode": 0,
        "elements": 68850 if tag == "B0" else 59168,
        "nodes": 74060 if tag == "B0" else 63888,
        "pole_axial_cells": 25,
        "axis_line_counts": {"x": 46, "y": 35, "z": 46},
        "device_diff_paths": [["assembly", "regions"]]
        if tag == "B0"
        else [["assembly", "outer_box"], ["assembly", "regions"]],
        "containment_ok": True,
        "near_window_identical": True,
        "mesh_unchanged_from_shipped": tag == "B0",
        "coil_cells": 9750,
        "coil_volume_m3": cc.SHIPPED_COIL_VOLUME_M3,
        "pole_exact_bz": pole_exact_bz,
        "pole_mean_bz": pole_exact_bz,
        "pole_mean_bz_refined": pole_exact_bz - 1e-4,
        "yoke_mean_bz": 0.3974042434422967,
        "elmer_nodal_force_n": [0.0, 0.0, maxwell_force_z - 5.0],
        "elmer_nodal_force_z": maxwell_force_z - 5.0,
        "maxwell_force_n": [0.0, 0.0, maxwell_force_z],
        "maxwell_force_z": maxwell_force_z,
        "maxwell_force_refined_z": maxwell_force_z + 2.48,
        "maxwell_quadrature_rel_delta": 0.03104358680985004,
        "maxwell_force_faces": {
            "z_min": maxwell_force_z - 1.44,
            "z_max": 0.432992,
            "x_min": 1.030027,
            "x_max": 1.030070,
            "y_min": -0.523899,
            "y_max": -0.527672,
        },
        "maxwell_force_face_in_steel": {
            "z_min": False,
            "z_max": False,
            "x_min": False,
            "x_max": False,
            "y_min": False,
            "y_max": False,
        },
        "electric_field_energy_j": 0.0,
        "magnetic_field_energy_j": 0.4757447,
        "magnetic_coenergy_j": 1.146884,
        "m": list(m),
        "m_computed": list(m),
        "m_coil": [0.0, 0.0, -9.747],
        "m_steel": [m[0], m[1], m[2] + 9.747],
        "symmetry_paired_nodes": 74060,
        "symmetry_mean_abs_bx_plus_mirror_t": sym_mean,
        "symmetry_max_abs_bx_plus_mirror_t": sym_max,
        "symmetry_round13_paired_nodes": 67620,
        "symmetry_round13_mean_abs_bx_plus_mirror_t": sym_mean,
        "symmetry_round13_max_abs_bx_plus_mirror_t": sym_max,
        "steel_node_count": 9930,
        "steel_node_mean_b": [1.14521592e-5, 3.89604124e-5, -8.14563238e-2],
        "div_max_abs_a_per_m3": 243572171.85683763,
        "div_source_l1_a": 6409.049588695969,
        "div_net_source_a": 3.375e-14,
        "div_max_abs_cell_flux_a": 7.905768125260474,
        "div_face_jump_l1_a": 9000.0,
        "mid_arm_cut_currents": {
            "x_plane_m": 0.0013888889,
            "y_plane_m": 0.0,
            "top_a": loop_current_a,
            "bottom_a": -loop_current_a,
            "right_a": -loop_current_a,
            "left_a": loop_current_a,
            "loop_current_a": loop_current_a,
            "plane_x_net_a": 0.0,
            "plane_y_net_a": 0.0,
        },
        "loop_current_a": loop_current_a,
        "image_digest": "sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17",
        "solver_version": "Elmer 9.0",
    }


def _write_synthetic_vtu(
    path: Path,
    points: np.ndarray,
    *,
    point_vectors: dict[str, np.ndarray] | None = None,
    point_scalars: dict[str, np.ndarray] | None = None,
    cell_vectors: dict[str, np.ndarray] | None = None,
    n_cells: int = 0,
    with_dtd: bool = False,
) -> Path:
    n_points = points.shape[0]
    payload = bytearray()
    point_data_xml: list[str] = []
    cell_data_xml: list[str] = []

    def _pack(arr: np.ndarray) -> int:
        offset = len(payload)
        raw = np.asarray(arr, dtype="<f8").tobytes()
        payload.extend(struct.pack("<I", len(raw)))
        payload.extend(raw)
        return offset

    pts_offset = _pack(points)

    for name, arr in (point_scalars or {}).items():
        off = _pack(arr)
        point_data_xml.append(
            f'<DataArray type="Float64" Name="{name}" NumberOfComponents="1" '
            f'format="appended" offset="{off}"/>'
        )
    for name, arr in (point_vectors or {}).items():
        off = _pack(arr)
        point_data_xml.append(
            f'<DataArray type="Float64" Name="{name}" NumberOfComponents="3" '
            f'format="appended" offset="{off}"/>'
        )
    for name, arr in (cell_vectors or {}).items():
        off = _pack(arr)
        cell_data_xml.append(
            f'<DataArray type="Float64" Name="{name}" NumberOfComponents="3" '
            f'format="appended" offset="{off}"/>'
        )

    dtd = "<!DOCTYPE VTKFile>\n" if with_dtd else ""
    header = (
        f'<?xml version="1.0"?>\n{dtd}'
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">'
        "<UnstructuredGrid>"
        f'<Piece NumberOfPoints="{n_points}" NumberOfCells="{n_cells}">'
        f'<Points><DataArray type="Float64" NumberOfComponents="3" '
        f'format="appended" offset="{pts_offset}"/></Points>'
        f"<PointData>{''.join(point_data_xml)}</PointData>"
        f"<CellData>{''.join(cell_data_xml)}</CellData>"
        "</Piece></UnstructuredGrid>"
        '<AppendedData encoding="raw">_'
    ).encode()
    path.write_bytes(header + bytes(payload) + b"\n</AppendedData></VTKFile>\n")
    return path


# ------------------------------------------------ 1. shipped-current divergence


def test_shipped_current_divergence_and_mid_arm_cuts(tmp_path: Path) -> None:
    """Shipped four-box coil J matches Stage 0 divergence and 3000 A mid-arm cuts on B0."""
    shipped_case = Case.from_json(SHIPPED_PATH.read_text(encoding="utf-8"))
    assert shipped_case.assembly is not None
    info = write_assembly_mesh(
        tmp_path / "mesh",
        regions=shipped_case.assembly.regions,
        outer_box=shipped_case.assembly.outer_box,
        element_size=float(shipped_case.assembly.element_size),
    )
    axis_lines = info["axis_lines"]
    j_cell = cc.shipped_coil_j_cell(axis_lines, shipped_case)
    div = cc.cell_face_flux_divergence(axis_lines, j_cell)

    assert div["max_abs_div_a_per_m3"] == pytest.approx(862663906.1421664, rel=1e-9)
    assert div["source_l1_a"] == pytest.approx(21600.0, rel=1e-9)
    assert abs(div["net_source_a"]) < 1e-6
    assert div["max_abs_cell_flux_a"] == pytest.approx(12.0, rel=1e-9)
    assert div["face_jump_l1_a"] == pytest.approx(24000.0, rel=1e-9)

    merge = cc.coil_merge_info(shipped_case)
    cuts = cc.mid_arm_cut_currents(axis_lines, j_cell, merge)
    assert cuts["x_plane_m"] == pytest.approx(0.0013888889, abs=1e-7)
    assert cuts["y_plane_m"] == pytest.approx(0.0, abs=1e-12)
    assert cuts["top_a"] == pytest.approx(3000.0, rel=1e-9)
    assert cuts["bottom_a"] == pytest.approx(-3000.0, rel=1e-9)
    assert cuts["right_a"] == pytest.approx(-3000.0, rel=1e-9)
    assert cuts["left_a"] == pytest.approx(3000.0, rel=1e-9)
    assert cuts["loop_current_a"] == pytest.approx(3000.0, rel=1e-9)
    assert abs(cuts["plane_x_net_a"]) < 1e-6
    assert abs(cuts["plane_y_net_a"]) < 1e-6


# ------------------------------------------------ 2. synthetic divergence


def test_synthetic_divergence_constant_step_and_errors() -> None:
    """Constant J has zero divergence; stepped J matches analytic jump; invalid inputs raise."""
    axes = {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0], "z": [0.0, 1.0]}
    j_const = np.zeros((2, 2, 1, 3), dtype=np.float64)
    j_const[..., 0] = 5.0
    div_const = cc.cell_face_flux_divergence(axes, j_const)
    assert div_const["max_abs_div_a_per_m3"] == 0.0
    assert div_const["source_l1_a"] == 0.0
    assert div_const["net_source_a"] == 0.0
    assert div_const["max_abs_cell_flux_a"] == 0.0
    # Domain boundary faces at x=0 and x=2 carry |5.0| * 2 = 10 A each -> 20 A total.
    assert div_const["face_jump_l1_a"] == pytest.approx(20.0, rel=1e-12)

    # Stepped field: Jx=1 in first x slab (i=0), 0 in second (i=1).
    j_step = np.zeros((2, 2, 1, 3), dtype=np.float64)
    j_step[0, :, :, 0] = 1.0
    div_step = cc.cell_face_flux_divergence(axes, j_step)
    # Per y-row: cell 0 has fx[0]=1, fx[1]=0.5 -> flux=-0.5; cell 1 has fx[1]=0.5, fx[2]=0 -> flux=-0.5.
    # Total L1 = 4 * 0.5 = 2.0 A; net = -2.0 A; face_jump = 2*(|1|+|1-0|) = 4.0 A.
    assert div_step["max_abs_div_a_per_m3"] == pytest.approx(0.5, rel=1e-12)
    assert div_step["source_l1_a"] == pytest.approx(2.0, rel=1e-12)
    assert div_step["net_source_a"] == pytest.approx(-2.0, rel=1e-12)
    assert div_step["face_jump_l1_a"] == pytest.approx(4.0, rel=1e-12)

    # Invalid shape / non-finite / unsorted axes raise ValueError.
    with pytest.raises(ValueError, match="shape"):
        cc.cell_face_flux_divergence(axes, np.zeros((2, 1, 1, 3)))
    j_nan = j_const.copy()
    j_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        cc.cell_face_flux_divergence(axes, j_nan)
    with pytest.raises(ValueError, match="strictly increasing"):
        cc.cell_face_flux_divergence(
            {"x": [0.0, 2.0, 1.0], "y": [0.0, 1.0], "z": [0.0, 1.0]}, np.zeros((2, 1, 1, 3))
        )


# ------------------------------------------------ 3. synthetic mid-arm cuts


def test_synthetic_mid_arm_cuts() -> None:
    """Mid-arm cuts integrate signed face fluxes over the specified arm bands."""
    axes = {
        "x": [-2.0, -1.0, 0.0, 1.0, 2.0],
        "y": [-2.0, -1.0, 0.0, 1.0, 2.0],
        "z": [0.0, 1.0],
    }
    j_cell = np.zeros((4, 4, 1, 3), dtype=np.float64)
    j_cell[:, 3, :, 0] = 10.0  # top arm: +x
    j_cell[:, 0, :, 0] = -8.0  # bottom arm: -x
    j_cell[3, :, :, 1] = -6.0  # right arm: -y
    j_cell[0, :, :, 1] = 4.0  # left arm: +y
    arm_geom = {
        "top_y_band": [1.0, 2.0],
        "bottom_y_band": [-2.0, -1.0],
        "right_x_band": [1.0, 2.0],
        "left_x_band": [-2.0, -1.0],
    }
    cuts = cc.mid_arm_cut_currents(axes, j_cell, arm_geom)
    assert cuts["x_plane_m"] == 0.0
    assert cuts["y_plane_m"] == 0.0
    assert cuts["top_a"] == pytest.approx(10.0, rel=1e-12)
    assert cuts["bottom_a"] == pytest.approx(-8.0, rel=1e-12)
    assert cuts["right_a"] == pytest.approx(-6.0, rel=1e-12)
    assert cuts["left_a"] == pytest.approx(4.0, rel=1e-12)
    assert cuts["loop_current_a"] == pytest.approx(7.0, rel=1e-12)
    assert cuts["plane_x_net_a"] == pytest.approx(2.0, rel=1e-12)
    assert cuts["plane_y_net_a"] == pytest.approx(-2.0, rel=1e-12)


# ------------------------------------------------ 4. symmetry diagnostic


def test_symmetry_diagnostic() -> None:
    """Symmetry diagnostic detects mirror residuals, round13 |x|>=5mm subset, and steel mean."""
    axes = {
        "x": [-0.01, -0.002, 0.002, 0.01],
        "y": [-0.01, 0.01],
        "z": [0.0, 0.05],
    }
    # Perfectly 180-deg-symmetric Bx(x, y, z) = x.
    gx = np.asarray(axes["x"])
    b_sym = np.zeros((4, 2, 2, 3), dtype=np.float64)
    b_sym[..., 0] = gx[:, None, None]
    b_sym[..., 2] = 2.0
    res_sym = cc.symmetry_diagnostic(axes, b_sym.reshape(-1, 3))
    assert res_sym["paired_nodes"] == 16
    assert res_sym["round13_paired_nodes"] == 8  # |x| = 0.01 only
    assert res_sym["mean_abs_bx_plus_mirror_t"] == pytest.approx(0.0, abs=1e-15)
    assert res_sym["max_abs_bx_plus_mirror_t"] == pytest.approx(0.0, abs=1e-15)
    assert res_sym["steel_node_count"] == 0
    assert res_sym["steel_node_mean_b"] == [0.0, 0.0, 0.0]

    # Add asymmetric perturbation at (i=3, j=1, k=0) -> pairs with (0, 0, 0).
    b_asym = b_sym.copy()
    b_asym[3, 1, 0, 0] += 0.4
    res_asym = cc.symmetry_diagnostic(
        axes,
        b_asym.reshape(-1, 3),
        steel_boxes=[(-0.002, 0.002, -0.01, 0.01, 0.0, 0.05)],
    )
    assert res_asym["max_abs_bx_plus_mirror_t"] == pytest.approx(0.4, rel=1e-12)
    assert res_asym["mean_abs_bx_plus_mirror_t"] == pytest.approx(0.8 / 16.0, rel=1e-12)
    assert res_asym["round13_max_abs_bx_plus_mirror_t"] == pytest.approx(0.4, rel=1e-12)
    assert res_asym["round13_mean_abs_bx_plus_mirror_t"] == pytest.approx(0.8 / 8.0, rel=1e-12)
    assert res_asym["steel_node_count"] == 8
    assert res_asym["steel_node_mean_b"] == pytest.approx([0.0, 0.0, 2.0], abs=1e-12)

    with pytest.raises(ValueError, match="symmetric"):
        cc.symmetry_diagnostic(
            {"x": [-0.01, 0.0, 0.02], "y": [-0.01, 0.01], "z": [0.0, 0.05]},
            np.zeros((12, 3)),
        )
    with pytest.raises(ValueError, match="symmetric"):
        cc.symmetry_diagnostic(
            {"x": [-0.01, 0.01], "y": [-0.01, 0.02], "z": [0.0, 0.05]},
            np.zeros((8, 3)),
        )


# ------------------------------------------------ 5. deck transform


def test_coil_current_sif_transforms_and_purity() -> None:
    """Deck transforms cover jfix, coil/tree, coil/lagrange, error cases, and preserve defaults."""
    base_sif = _synthetic_assembly_sif()

    # Mechanism jfix + tree: exactly one line changed.
    jfix_sif = cc.coil_current_sif(base_sif, mechanism="jfix", gauge="tree")
    diff_lines = [
        (a, b) for a, b in zip(base_sif.splitlines(), jfix_sif.splitlines(), strict=True) if a != b
    ]
    assert diff_lines == [
        (
            "  Fix Input Current Density = Logical false",
            "  Fix Input Current Density = Logical true",
        )
    ]
    assert "Use Tree Gauge = Logical True" in jfix_sif
    assert "Use Lagrange Gauge = Logical False" in jfix_sif

    # Mechanism coil + tree.
    coil_tree = cc.coil_current_sif(base_sif, mechanism="coil", gauge="tree")
    assert "Body Force" not in coil_tree
    assert coil_tree.count("Use Elemental CoilCurrent = Logical True") == 1
    assert "Fix Input Current Density = Logical false" in coil_tree
    assert 'Name = "coil"\n  Equation = 2' in coil_tree
    assert "Equation 2\n  Active Solvers(4) = 1 2 3 4\nEnd" in coil_tree
    assert "Use Tree Gauge = Logical True" in coil_tree
    assert "Use Lagrange Gauge = Logical False" in coil_tree
    assert "Use Piola Transform = Logical False" in coil_tree
    for line in (
        "Desired Coil Current = Real 3000.0",
        "Coil Closed = Logical True",
        "Coil Normal(3) = Real 0.0 0.0 1.0",
        "Normalize Coil Current = Logical False",
        "Calculate Elemental Fields = Logical True",
        "Fix Input Current Density = Logical False",
        "Use Unity Conductivity = Logical True",
        "Linear System Solver = direct",
        "Linear System Direct Method = mumps",
    ):
        assert line in coil_tree

    # Mechanism coil + lagrange.
    coil_lag = cc.coil_current_sif(base_sif, mechanism="coil", gauge="lagrange")
    assert "Use Tree Gauge = Logical False" in coil_lag
    assert "Use Tree Gauge = Logical True" not in coil_lag
    assert "Use Lagrange Gauge = Logical True" in coil_lag
    assert "Use Lagrange Gauge = Logical False" not in coil_lag
    assert "Use Piola Transform = Logical False" in coil_lag

    # Also test on a merged-coil deck built from the shipped case JSON.
    shipped_dict = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    variant_dict = cc.build_variant_case_dict(shipped_dict, "B0")
    variant_case = Case.from_json(json.dumps(variant_dict))
    assert variant_case.assembly is not None
    sif_regions = [
        (1, "Air", "air", None),
        *[
            (i, reg.name, reg.role, reg.current_density)
            for i, reg in enumerate(variant_case.assembly.regions, start=2)
        ],
    ]
    real_sif = assembly_sif(
        regions=sif_regions,
        steel_material="steel-team20",
        bh_table=((0.0, 0.0), (1000.0, 1.0)),
        saturation_B=None,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
        material_model="nonlinear",
    )
    real_coil_sif = cc.coil_current_sif(real_sif, mechanism="coil", gauge="tree")
    assert "Body Force" not in real_coil_sif
    assert "Solver 4" in real_coil_sif

    # Error cases: missing/duplicate markers, unknown mechanism/gauge.
    with pytest.raises(ValueError, match="mechanism"):
        cc.coil_current_sif(base_sif, mechanism="bogus")
    with pytest.raises(ValueError, match="gauge"):
        cc.coil_current_sif(base_sif, gauge="none")
    with pytest.raises(ValueError, match="Use Tree Gauge"):
        cc.coil_current_sif(base_sif.replace("Use Tree Gauge = Logical True", ""), mechanism="jfix")
    with pytest.raises(ValueError, match="coil"):
        cc.coil_current_sif(_synthetic_assembly_sif(coil_name="other"), mechanism="coil")
    with pytest.raises(ValueError, match="Solver 4"):
        cc.coil_current_sif(base_sif + "\nSolver 4\nEnd\n", mechanism="coil")
    with pytest.raises(ValueError, match="Fix Input Current Density"):
        cc.coil_current_sif(
            base_sif + "\n  Fix Input Current Density = Logical false\n", mechanism="jfix"
        )

    # Pure function: fresh assembly_sif still emits shipped defaults.
    fresh = _synthetic_assembly_sif()
    assert "Fix Input Current Density = Logical false" in fresh
    assert "Use Tree Gauge = Logical True" in fresh
    assert "Use Lagrange Gauge = Logical False" in fresh
    assert "Use Piola Transform = Logical False" in fresh
    assert "AV {e} 1 = Real 0.0" in fresh


# ------------------------------------------------ 6. variant case and guards


def test_variant_case_build_validate_and_cli_refusals(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Variant builder, guards, and CLI build enforce exact coil merge and mesh identity."""
    shipped_dict = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    merge = cc.coil_merge_info(shipped_dict)
    assert merge["source_regions"] == ["coil_py", "coil_my", "coil_px", "coil_mx"]
    assert len(merge["boxes"]) == 4
    assert merge["element_size"] == [0.004, 0.004, 0.004]
    assert merge["total_volume_m3"] == pytest.approx(cc.SHIPPED_COIL_VOLUME_M3, rel=1e-12)

    b0_dict = cc.build_variant_case_dict(shipped_dict, "B0")
    b2_dict = cc.build_variant_case_dict(shipped_dict, "B2")
    assert b2_dict["assembly"]["outer_box"] == [[-0.16, 0.16], [-0.16, 0.16], [-0.16, 0.16]]
    assert b0_dict["assembly"]["regions"][:2] == shipped_dict["assembly"]["regions"][:2]
    assert b0_dict["assembly"]["regions"][2]["name"] == "coil"
    assert b0_dict["assembly"]["regions"][2]["current_density"] == [0.0, 0.0, 0.0]

    b0_path = tmp_path / "b0-coil.json"
    b2_path = tmp_path / "b2-coil.json"
    assert cc.main(["build", "--tag", "B0", "--out", str(b0_path)]) == 0
    out_b0 = capsys.readouterr().out
    assert "68850" in out_b0 and "74060" in out_b0
    assert cc.main(["build", "--tag", "B2", "--out", str(b2_path)]) == 0
    out_b2 = capsys.readouterr().out
    assert "59168" in out_b2 and "63888" in out_b2

    val_b0 = cc.validate_variant_case(b0_path, "B0")
    assert val_b0["mesh_identity"]["elements"] == 68850
    assert val_b0["mesh_identity"]["nodes"] == 74060
    assert val_b0["mesh_identity"]["mesh_unchanged_from_shipped"] is True
    assert val_b0["mesh_identity"]["coil_cells"] == 9750

    val_b2 = cc.validate_variant_case(b2_path, "B2")
    assert val_b2["mesh_identity"]["elements"] == 59168
    assert val_b2["mesh_identity"]["nodes"] == 63888
    assert val_b2["mesh_identity"]["mesh_unchanged_from_shipped"] is False

    # Refuse shipped example and examples/ dir.
    assert cc.main(["build", "--tag", "B0", "--out", str(SHIPPED_PATH)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    in_examples = SHIPPED_PATH.parent / "should-not-exist-round14.json"
    assert cc.main(["build", "--tag", "B0", "--out", str(in_examples)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    assert not in_examples.exists()

    # Negative validation cases.
    with pytest.raises(ValueError, match="not found"):
        cc.validate_variant_case(tmp_path / "missing.json", "B0")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        cc.validate_variant_case(bad_json, "B0")

    for label, mutate in (
        (
            "mutated_coil_box",
            lambda d: d["assembly"]["regions"][2]["boxes"][0].__setitem__(0, -0.037),
        ),
        (
            "non_coil_mutation",
            lambda d: d["assembly"]["regions"][0]["boxes"][0].__setitem__(0, -0.012),
        ),
        ("wrong_outer_box", lambda d: d["assembly"].__setitem__("outer_box", [[-0.2, 0.2]] * 3)),
        ("containment_fail", lambda d: d["assembly"].__setitem__("outer_box", [[-0.14, 0.14]] * 3)),
        (
            "nonzero_j",
            lambda d: d["assembly"]["regions"][2].__setitem__("current_density", [1.0, 0.0, 0.0]),
        ),
    ):
        mut = json.loads(b0_path.read_text(encoding="utf-8"))
        mutate(mut)
        p = tmp_path / f"{label}.json"
        p.write_text(json.dumps(mut), encoding="utf-8")
        with pytest.raises(ValueError):
            cc.validate_variant_case(p, "B0")


# ------------------------------------------------ 7. decision rule & spreads


def test_decision_rule_gauge_sensitivity_and_box_spread() -> None:
    """Decision rules hit exact inclusive/exclusive boundaries."""
    # Common-mode inclusive boundaries.
    for fz, pole in ((-57.12, -1.67125), (-51.68, -1.82875)):
        dr = cc.decision_rule(
            _make_record(sym_mean=1e-3, m=(1.0, 0.0, -3.0), maxwell_force_z=fz, pole_exact_bz=pole)
        )
        assert dr["rule"] == "common_mode"
        assert dr["text"] == cc.VERDICT_COMMON_MODE

    # Symmetry restored but |Fz| outside band -> live_contributor.
    dr_live_sym = cc.decision_rule(
        _make_record(sym_mean=5e-4, m=(0.01, 0.0, -3.0), maxwell_force_z=-82.6, pole_exact_bz=-1.75)
    )
    assert dr_live_sym["rule"] == "live_contributor"
    assert dr_live_sym["text"] == cc.VERDICT_LIVE_CONTRIBUTOR

    # Asymmetry survives at exact 0.022598 -> not_the_cause.
    dr_not = cc.decision_rule(
        _make_record(
            sym_mean=0.022598, m=(10.0, 0.0, -3.0), maxwell_force_z=-77.221452, pole_exact_bz=-1.74
        )
    )
    assert dr_not["rule"] == "not_the_cause"
    assert dr_not["text"] == cc.VERDICT_NOT_CAUSE

    # Force move toward 54.4: exact threshold 3.8610726 N vs 3.8610725 N.
    dr_move_hit = cc.decision_rule(
        _make_record(
            sym_mean=0.03, m=(5.0, 0.0, -3.0), maxwell_force_z=-73.3603794, pole_exact_bz=-1.74
        )
    )
    assert dr_move_hit["rule"] == "live_contributor"
    assert dr_move_hit["moved_toward_ge_5pct"] is True

    dr_move_miss = cc.decision_rule(
        _make_record(
            sym_mean=0.03, m=(5.0, 0.0, -3.0), maxwell_force_z=-73.3603795, pole_exact_bz=-1.74
        )
    )
    assert dr_move_miss["rule"] == "not_the_cause"
    assert dr_move_miss["moved_toward_ge_5pct"] is False

    # Movement away from 54.4 does not count as toward.
    dr_away = cc.decision_rule(
        _make_record(
            sym_mean=0.03, m=(5.0, 0.0, -3.0), maxwell_force_z=-82.6263, pole_exact_bz=-1.74
        )
    )
    assert dr_away["force_move_toward_54p4_n"] < 0.0
    assert dr_away["rule"] == "not_the_cause"

    with pytest.raises(ValueError):
        cc.decision_rule({"maxwell_force_z": -70.0, "pole_exact_bz": -1.7, "m": [0, 0, -3]})

    # Gauge sensitivity inclusive / exclusive (use exact binary fractions for 0.005).
    rt = _make_record(gauge="tree", maxwell_force_z=-100.0, pole_exact_bz=-200.0)
    rl_edge = _make_record(gauge="lagrange", maxwell_force_z=-95.0, pole_exact_bz=-199.0)
    gs_edge = cc.gauge_sensitivity(rt, rl_edge)
    assert gs_edge["force_rel"] == pytest.approx(0.05, abs=1e-12)
    assert gs_edge["field_rel"] == pytest.approx(0.005, abs=1e-12)
    assert gs_edge["verdict"] == cc.GAUGE_VERDICT_GONE

    rl_bad_f = _make_record(gauge="lagrange", maxwell_force_z=-94.9, pole_exact_bz=-200.0)
    assert cc.gauge_sensitivity(rt, rl_bad_f)["verdict"] == cc.GAUGE_VERDICT_SURVIVES

    rl_bad_b = _make_record(gauge="lagrange", maxwell_force_z=-100.0, pole_exact_bz=-198.9)
    assert cc.gauge_sensitivity(rt, rl_bad_b)["verdict"] == cc.GAUGE_VERDICT_SURVIVES

    with pytest.raises(ValueError, match="tag mismatch"):
        cc.gauge_sensitivity(rt, _make_record(tag="B2", gauge="lagrange"))

    # Box spread arithmetic.
    sp = cc.box_spread_arithmetic(
        {"maxwell_force_z": -100.0, "pole_exact_bz": -2.0},
        {"maxwell_force_z": -98.0, "pole_exact_bz": -1.99},
    )
    assert sp["force"]["spread_n"] == pytest.approx(2.0, abs=1e-12)
    assert sp["force"]["spread_frac"] == pytest.approx(0.02, abs=1e-12)
    assert sp["field"]["spread_t"] == pytest.approx(0.01, abs=1e-12)
    assert sp["field"]["spread_frac"] == pytest.approx(0.005, abs=1e-12)


# ------------------------------------------------ 8. records, analyse & CLI


def test_format_record_block_analyse_and_cli(tmp_path: Path) -> None:
    """format_record_block, analyse, and CLI handle complete, minimal, and invalid inputs."""
    rec_t = _make_record(tag="B0", gauge="tree")
    rec_l = _make_record(
        tag="B0",
        gauge="lagrange",
        sym_mean=1.27e-14,
        sym_max=3.1e-12,
        m=(2.2e-13, 0.0, -3.1),
        maxwell_force_z=-82.417779,
        pole_exact_bz=-1.768113,
    )
    block = cc.format_record_block(rec_t)
    for token in (
        "=== TEAM 20 Round-14 Coil-Current Study [coilcurrent]: B0 coil tree ===",
        "mechanism",
        "gauge",
        "symmetry",
        "divergence",
        "loop_current_a",
        "maxwell_force_faces",
        "in_steel=False",
    ):
        assert token in block

    minimal_block = cc.format_record_block({"study": cc.STUDY, "tag": "B0"})
    assert "n/a" in minimal_block

    report = cc.analyse([rec_t, rec_l])
    for token in (
        "## TEAM 20 round-14 divergence-free coil current",
        "### Records",
        "### Maxwell pole_force_box per-face contributions",
        "### Box spread arithmetic (B0 vs B2)",
        "box spread: not run",
        "25.3194%",
        "18.1680%",
        "### Pre-declared decision rule",
        cc.VERDICT_LIVE_CONTRIBUTOR,
        "### Gauge sensitivity",
        cc.GAUGE_VERDICT_GONE,
        "| total |",
    ):
        assert token in report

    cm_report = cc.analyse(
        [
            _make_record(
                tag="B0",
                gauge="tree",
                sym_mean=1e-4,
                m=(0.01, 0.0, -3.0),
                maxwell_force_z=-54.4,
                pole_exact_bz=-1.75,
            )
        ]
    )
    assert cc.VERDICT_COMMON_MODE in cm_report

    tool = str(TOOLS_DIR / "team20_coil_current.py")
    for args in (["--help"], ["build", "--help"], ["run", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"

    valid = tmp_path / "cc.json"
    valid.write_text(json.dumps([rec_t, rec_l]), encoding="utf-8")
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(valid)], capture_output=True, text=True
    )
    assert proc_ok.returncode == 0
    assert cc.VERDICT_LIVE_CONTRIBUTOR in proc_ok.stdout

    for label, content in (
        ("missing", None),
        ("bad", "{not json"),
        ("empty", "[]"),
        ("wrong", json.dumps([{"study": "other", "tag": "B0"}])),
    ):
        p = tmp_path / f"{label}.json"
        if content is not None:
            p.write_text(content, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, tool, "analyse", "--records", str(p)], capture_output=True, text=True
        )
        assert proc.returncode == 1, label
        assert "ERROR:" in proc.stderr, label


# ------------------------------------------------ 9. env gate & failures


def test_env_gate_and_failure_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run enforces validation before env gate/Docker and records nonlinear ceiling aborts."""
    b0_path = tmp_path / "b0-coil.json"
    assert cc.main(["build", "--tag", "B0", "--out", str(b0_path)]) == 0
    capsys.readouterr()

    out_records = tmp_path / "records.json"
    monkeypatch.delenv("MAGWAVE_TEAM20_SOLVE", raising=False)
    monkeypatch.setattr(
        cc,
        "ensure_docker_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call Docker")),
    )
    assert cc.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out
    assert not out_records.exists()

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    for args in (
        ["run", "--tag", "B0", "--case", str(SHIPPED_PATH), "--out", str(out_records)],
        ["run", "--tag", "B2", "--case", str(b0_path), "--out", str(out_records)],
        [
            "run",
            "--tag",
            "B0",
            "--case",
            str(b0_path),
            "--out",
            str(out_records),
            "--max-iterations",
            "0",
        ],
    ):
        assert cc.main(args) == 1, args
        assert "ERROR:" in capsys.readouterr().err

    bad_case = tmp_path / "bad.json"
    bad_case.write_text("{bad", encoding="utf-8")
    assert cc.main(["run", "--tag", "B0", "--case", str(bad_case), "--out", str(out_records)]) == 1
    assert "ERROR:" in capsys.readouterr().err

    def _unavailable(*_a: Any, **_kw: Any) -> None:
        raise cc.ElmerUnavailableError("no docker")

    monkeypatch.setattr(cc, "ensure_docker_image", _unavailable)
    assert cc.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out

    monkeypatch.setattr(cc, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(cc, "image_digest", lambda *_a, **_kw: "sha256:fake")

    def _fake_segfault(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text("MUMPS segfault", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 139, stdout="", stderr="segfault")

    monkeypatch.setattr(cc.subprocess, "run", _fake_segfault)
    assert cc.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 1
    assert "exit code 139" in capsys.readouterr().err

    def _fake_timeout(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 7200)

    monkeypatch.setattr(cc.subprocess, "run", _fake_timeout)
    assert cc.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 1
    assert "timed out" in capsys.readouterr().err

    def _fake_nl_abort(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 1.0E-04 2.0E-02 ) :: mgdyn\n"
            "ComputeChange: NS (ITER=2) (NRM,RELC): ( 9.0E-05 1.5E-02 ) :: mgdyn\n"
            "ERROR:: ComputeChange: Nonlinear iteration did not converge to tolerance\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 1, stdout="SOLVED_RC=1\n", stderr="")

    monkeypatch.setattr(cc.subprocess, "run", _fake_nl_abort)
    assert (
        cc.main(
            [
                "run",
                "--tag",
                "B0",
                "--case",
                str(b0_path),
                "--out",
                str(out_records),
                "--mechanism",
                "jfix",
            ]
        )
        == 0
    )
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert len(recs) == 1
    assert recs[0]["converged"] is False
    assert recs[0]["relc_history"] == pytest.approx([2.0e-2, 1.5e-2], rel=1e-12)
    assert recs[0]["pole_exact_bz"] is None


# ------------------------------------------------ 10. VTU readers & jfix


def test_vtu_readers_and_jfix_reconstruction(tmp_path: Path) -> None:
    """VTU readers parse PointData/CellData, slice volume hexes, and reconstruct J_fixed."""
    axes = {"x": [0.0, 1.0], "y": [0.0, 1.0], "z": [0.0, 1.0]}
    gx, gy, gz = np.array(axes["x"]), np.array(axes["y"]), np.array(axes["z"])
    pts = np.array([(x, y, z) for x in gx for y in gy for z in gz], dtype=np.float64)
    # Linear potential phi = 3*x - 2*y + 5*z -> grad(phi) = (3, -2, 5).
    jfix = 3.0 * pts[:, 0] - 2.0 * pts[:, 1] + 5.0 * pts[:, 2]
    b_vec = np.ones((pts.shape[0], 3), dtype=np.float64) * 2.0
    # 1 volume cell + 2 trailing boundary cells.
    cell_j = np.array(
        [[10.0, 20.0, 30.0], [99.0, 99.0, 99.0], [88.0, 88.0, 88.0]], dtype=np.float64
    )
    vtu_path = _write_synthetic_vtu(
        tmp_path / "syn.vtu",
        pts,
        point_vectors={"magnetic flux density": b_vec},
        point_scalars={"jfix": jfix},
        cell_vectors={"coilcurrent e": cell_j},
        n_cells=3,
    )

    assert np.allclose(cc.read_vtu_vector_array(vtu_path, "magnetic flux density"), b_vec)
    assert np.allclose(cc.read_vtu_vector_array(vtu_path, "coilcurrent e"), cell_j)
    assert np.allclose(cc.read_vtu_scalar_array(vtu_path, "jfix"), jfix)
    sliced = cc.cell_field_from_vtu(vtu_path, "coilcurrent e", {"axis_lines": axes, "elements": 1})
    assert sliced.shape == (1, 1, 1, 3)
    assert np.allclose(sliced[0, 0, 0], [10.0, 20.0, 30.0])

    regions = [
        AssemblyRegion(
            name="c",
            role="coil",
            boxes=((0.0, 1.0, 0.0, 1.0, 0.0, 1.0),),
            current_density=(10.0, 10.0, 10.0),
        )
    ]
    j_fixed = cc.jfix_reconstructed_field(vtu_path, axes, regions)
    assert j_fixed.shape == (1, 1, 1, 3)
    assert np.allclose(j_fixed[0, 0, 0], [7.0, 12.0, 5.0], rtol=1e-12)

    with pytest.raises(RuntimeError, match="missing"):
        cc.read_vtu_vector_array(vtu_path, "nonexistent")
    with pytest.raises(RuntimeError, match="missing"):
        cc.read_vtu_scalar_array(vtu_path, "nonexistent")

    dtd_vtu = _write_synthetic_vtu(
        tmp_path / "dtd.vtu",
        pts,
        point_scalars={"jfix": jfix},
        n_cells=0,
        with_dtd=True,
    )
    with pytest.raises(RuntimeError, match="DTD/entity"):
        cc.read_vtu_scalar_array(dtd_vtu, "jfix")


def test_shipped_example_bytes_unchanged() -> None:
    """Shipped TEAM 20 example JSON remains byte-identical."""
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT
