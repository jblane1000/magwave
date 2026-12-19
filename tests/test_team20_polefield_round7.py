"""Fast no-Docker unit tests for the TEAM 20 round-7 pole-field study tool."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case
from magwave.engines.elmer.deck import assembly_sif
from magwave.materials import load_library

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_force_round4 as round4  # noqa: E402
import team20_polefield_round6 as round6  # noqa: E402
import team20_polefield_round7 as round7  # noqa: E402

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


def _eval_grid_field(
    axis_lines: dict[str, np.ndarray],
    fn: Any,
) -> np.ndarray:
    gx, gy, gz = axis_lines["x"], axis_lines["y"], axis_lines["z"]
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    out = np.zeros((gx.size, gy.size, gz.size, 3), dtype=np.float64)
    bx, by, bz = fn(xx, yy, zz)
    out[..., 0] = bx
    out[..., 1] = by
    out[..., 2] = bz
    return out.reshape((-1, 3))


def _fine_midpoint_bilinear_mean(
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    plane_2d: np.ndarray,
    extent: tuple[tuple[float, float], tuple[float, float]],
    subdiv: int = 80,
) -> float:
    """Independent midpoint Riemann refinement of the piecewise-bilinear interpolant."""
    (u0, u1), (v0, v1) = extent
    total = 0.0
    for i in range(u_coords.size - 1):
        uc0, uc1 = float(u_coords[i]), float(u_coords[i + 1])
        ou0, ou1 = max(uc0, u0), min(uc1, u1)
        if ou1 <= ou0:
            continue
        du_sub = (ou1 - ou0) / subdiv
        t_mid = (ou0 + (np.arange(subdiv) + 0.5) * du_sub - uc0) / (uc1 - uc0)
        for j in range(v_coords.size - 1):
            vc0, vc1 = float(v_coords[j]), float(v_coords[j + 1])
            ov0, ov1 = max(vc0, v0), min(vc1, v1)
            if ov1 <= ov0:
                continue
            dv_sub = (ov1 - ov0) / subdiv
            s_mid = (ov0 + (np.arange(subdiv) + 0.5) * dv_sub - vc0) / (vc1 - vc0)
            f00 = float(plane_2d[i, j])
            f10 = float(plane_2d[i + 1, j])
            f01 = float(plane_2d[i, j + 1])
            f11 = float(plane_2d[i + 1, j + 1])
            tt, ss = np.meshgrid(t_mid, s_mid, indexing="ij")
            vals = (
                (1.0 - tt) * (1.0 - ss) * f00
                + tt * (1.0 - ss) * f10
                + (1.0 - tt) * ss * f01
                + tt * ss * f11
            )
            total += float(np.sum(vals)) * du_sub * dv_sub
    return total / ((u1 - u0) * (v1 - v0))


def _make_family_record(
    *,
    tag: str,
    level: int,
    scale: float,
    pole_exact_bz: float,
    pole_mean_bz: float | None = -1.744,
    pole_mean_bz_refined: float | None = -1.7445,
    pole_mean_bz_rel_delta: float | None = 0.0003,
    pole_exact_quadrature_max_rel_delta: float | None = 1.2e-15,
    pole_exact_vs_sampled_rel_delta: float | None = 0.0004,
    pole_exact_vs_refined_rel_delta: float | None = 0.0001,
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
    study: str = "polefield7",
) -> dict[str, Any]:
    return {
        "study": study,
        "tag": tag,
        "level": level,
        "scale": scale,
        "excitation_at": round7.BASE_EXCITATION_AT,
        "pole_element_size_m": [0.003 * scale, 0.0025 * scale, 0.006],
        "refinement": round7.REFINEMENT_DESC,
        "clearance_policy": round7.CLEARANCE_POLICY_DESC,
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
        "pole_exact_bz": pole_exact_bz,
        "pole_exact_quadrature_orders": [1, 2, 3, 4],
        "pole_exact_quadrature_values": [
            pole_exact_bz + 1.0e-5,
            pole_exact_bz,
            pole_exact_bz,
            pole_exact_bz,
        ],
        "pole_exact_quadrature_max_rel_delta": pole_exact_quadrature_max_rel_delta,
        "pole_exact_quadrature_bound": round7.QUADRATURE_REL_BOUND,
        "pole_exact_vs_sampled_rel_delta": pole_exact_vs_sampled_rel_delta,
        "pole_exact_vs_refined_rel_delta": pole_exact_vs_refined_rel_delta,
        "exact_method": round7.EXACT_METHOD_DESC,
        "electric_field_energy_j": electric_field_energy_j,
        "magnetic_field_energy_j": magnetic_field_energy_j,
        "magnetic_coenergy_j": magnetic_coenergy_j,
        "energy_method": round7.ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [0.0, 0.0, elmer_nodal_force_z]
        if elmer_nodal_force_z is not None
        else None,
        "elmer_nodal_force_z": elmer_nodal_force_z,
        "vtu_nodal_force_sum_n": [0.0, 0.0, vtu_nodal_force_sum_z]
        if vtu_nodal_force_sum_z is not None
        else None,
        "vtu_nodal_force_sum_z": vtu_nodal_force_sum_z,
        "nodal_method": round7.NODAL_METHOD_DESC,
    }


def test_exact_surface_mean_affine_field() -> None:
    """Affine 3D field matches its value at the rectangle centre for aligned and partial cells."""
    axis_lines = {
        "x": np.array([-0.02, -0.011, -0.002, 0.009, 0.02]),
        "y": np.array([-0.01, -0.004, 0.003, 0.012]),
        "z": np.array([0.05, 0.068, 0.081, 0.1]),
    }
    a0, a1, a2, a3 = -1.7, 3.2, -5.4, 2.1
    nodal = _eval_grid_field(
        axis_lines,
        lambda x, y, z: (0.0, 0.0, a0 + a1 * x + a2 * y + a3 * z),
    )

    z_mid = 0.075
    for extent, expected_cells in (
        (((-0.011, 0.009), (-0.004, 0.003)), 2),
        (((-0.0125, 0.0125), (-0.005, 0.005)), 12),
    ):
        cx = 0.5 * (extent[0][0] + extent[0][1])
        cy = 0.5 * (extent[1][0] + extent[1][1])
        expected = a0 + a1 * cx + a2 * cy + a3 * z_mid
        res = round7.exact_surface_mean(
            axis_lines,
            nodal,
            axis="z",
            at=z_mid,
            extent=extent,
            component="z",
        )
        assert res["n_cells"] == expected_cells
        assert res["value"] == pytest.approx(expected, abs=1e-12)
        assert res["quadrature_bound"] == round7.QUADRATURE_REL_BOUND
        assert res["quadrature_max_rel_delta"] < 1e-10
        assert set(res["quadrature_values"]) == {1, 2, 3, 4}
        for order in (2, 3, 4):
            assert res["quadrature_values"][order] == pytest.approx(expected, abs=1e-12)


def test_exact_surface_mean_quadratic_and_slicing_and_orientation() -> None:
    """Quadratic field, z-plane slicing, and x/y axis orientation agree with independent checks."""
    gx = np.array([-0.02, -0.008, 0.001, 0.010, 0.02])
    gy = np.array([-0.01, -0.003, 0.004, 0.01])
    gz = np.array([0.05, 0.075, 0.10])
    axis_lines = {"x": gx, "y": gy, "z": gz}
    scale = 0.01
    nodal = _eval_grid_field(
        axis_lines,
        lambda x, y, z: (
            0.2 + 10.0 * y - 4.0 * z,
            -0.3 + 5.0 * x + 8.0 * z,
            (x / scale) ** 2 + 3.0 * (y / scale) ** 2 + 2.0 * z,
        ),
    )

    # Partial-cell rectangle at exact grid plane z = 0.075
    extent = ((-0.0125, 0.0125), (-0.005, 0.005))
    res = round7.exact_surface_mean(
        axis_lines,
        nodal,
        axis="z",
        at=0.075,
        extent=extent,
        component="z",
    )
    assert res["n_cells"] == 4 * 3
    plane_2d = nodal.reshape((gx.size, gy.size, gz.size, 3))[:, 0 : gy.size, 1, 2]
    # Independent fine midpoint Riemann integral of the exact same bilinear patches
    # (note: exact bilinear patch mean is linear-in-x, linear-in-y per cell, so order 2+ is exact;
    # fine midpoint convergence error is O(1/subdiv^2) ~ 1e-6).
    ref_mid = _fine_midpoint_bilinear_mean(gx, gy, plane_2d, extent, subdiv=100)
    assert res["value"] == pytest.approx(ref_mid, rel=1e-4)
    assert res["quadrature_max_rel_delta"] <= round7.QUADRATURE_REL_BOUND
    assert set(res["quadrature_values"]) == {1, 2, 3, 4}
    for order in (2, 3, 4):
        assert res["quadrature_values"][order] == pytest.approx(res["value"], abs=1e-12)

    # Exact slice on z = 0.075 vs midpoint slice z = 0.0875 on a z-linear field
    lin_z = _eval_grid_field(axis_lines, lambda _x, _y, z: (0.0, 0.0, 4.0 * z - 1.0))
    res_on = round7.exact_surface_mean(
        axis_lines, lin_z, axis="z", at=0.075, extent=extent, component="z"
    )
    res_between = round7.exact_surface_mean(
        axis_lines, lin_z, axis="z", at=0.0875, extent=extent, component="z"
    )
    assert res_on["value"] == pytest.approx(4.0 * 0.075 - 1.0, abs=1e-12)
    assert res_between["value"] == pytest.approx(4.0 * 0.0875 - 1.0, abs=1e-12)

    # Orientation: axis="x" uses extent=(y, z); axis="y" uses extent=(x, z)
    res_x = round7.exact_surface_mean(
        axis_lines,
        nodal,
        axis="x",
        at=0.002,
        extent=((-0.005, 0.007), (0.06, 0.09)),
        component="x",
    )
    assert res_x["value"] == pytest.approx(0.2 + 10.0 * 0.001 - 4.0 * 0.075, abs=1e-12)

    res_y = round7.exact_surface_mean(
        axis_lines,
        nodal,
        axis="y",
        at=-0.001,
        extent=((-0.01, 0.014), (0.055, 0.095)),
        component="y",
    )
    assert res_y["value"] == pytest.approx(-0.3 + 5.0 * 0.002 + 8.0 * 0.075, abs=1e-12)

    # Also accepts sequence-of-3 form for axis_lines
    res_seq = round7.exact_surface_mean(
        (gx, gy, gz), lin_z, axis="z", at=0.075, extent=extent, component="z"
    )
    assert res_seq["value"] == pytest.approx(res_on["value"], abs=1e-12)


def test_exact_surface_mean_randomized_and_validation() -> None:
    """Randomized bilinear patches converge across orders 2-4; invalid inputs raise ValueError."""
    rng = np.random.default_rng(42)
    gx = np.array([0.0, 0.3, 0.9, 1.4, 2.0])
    gy = np.array([-1.0, -0.2, 0.5, 1.3])
    gz = np.array([0.0, 0.5, 1.0])
    axis_lines = {"x": gx, "y": gy, "z": gz}
    nodal = rng.normal(size=(gx.size, gy.size, gz.size, 3))

    extent = ((0.15, 1.65), (-0.6, 0.9))
    res = round7.exact_surface_mean(
        axis_lines,
        nodal,
        axis="z",
        at=0.37,
        extent=extent,
        component="z",
    )
    denom = max(abs(res["value"]), 1e-30)
    for order in (2, 3, 4):
        assert abs(res["quadrature_values"][order] - res["value"]) / denom < 1e-10
    assert res["quadrature_max_rel_delta"] <= round7.QUADRATURE_REL_BOUND
    # Sanity check against fine midpoint Riemann integration on the exact sliced plane.
    frac = 0.37 / 0.5
    plane_2d = nodal[:, :, 0, 2] * (1.0 - frac) + nodal[:, :, 1, 2] * frac
    ref_mid = _fine_midpoint_bilinear_mean(gx, gy, plane_2d, extent, subdiv=80)
    assert res["value"] == pytest.approx(ref_mid, rel=1e-3, abs=1e-4)

    # Validation cases
    valid_extent = ((0.1, 1.5), (-0.5, 0.5))
    with pytest.raises(ValueError, match="missing required axis"):
        round7.exact_surface_mean(
            {"x": gx, "y": gy}, nodal, axis="z", at=0.5, extent=valid_extent, component="z"
        )
    with pytest.raises(ValueError, match="at least 2"):
        round7.exact_surface_mean(
            {"x": np.array([0.0]), "y": gy, "z": gz},
            np.zeros((1, gy.size, gz.size, 3)),
            axis="z",
            at=0.5,
            extent=((0.0, 0.0), (-0.5, 0.5)),
            component="z",
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        round7.exact_surface_mean(
            {"x": np.array([0.0, 0.5, 0.5, 1.0]), "y": gy, "z": gz},
            np.zeros((4, gy.size, gz.size, 3)),
            axis="z",
            at=0.5,
            extent=valid_extent,
            component="z",
        )
    with pytest.raises(ValueError, match="non-finite"):
        bad_gx = gx.copy()
        bad_gx[2] = np.nan
        round7.exact_surface_mean(
            {"x": bad_gx, "y": gy, "z": gz},
            nodal,
            axis="z",
            at=0.5,
            extent=valid_extent,
            component="z",
        )
    with pytest.raises(ValueError, match="non-finite"):
        bad_nodal = nodal.copy()
        bad_nodal[0, 0, 0, 2] = np.inf
        round7.exact_surface_mean(
            axis_lines, bad_nodal, axis="z", at=0.5, extent=valid_extent, component="z"
        )
    with pytest.raises(ValueError, match="shape"):
        round7.exact_surface_mean(
            axis_lines, np.zeros((5, 3)), axis="z", at=0.5, extent=valid_extent, component="z"
        )
    with pytest.raises(ValueError, match="outside grid"):
        round7.exact_surface_mean(
            axis_lines, nodal, axis="z", at=0.5, extent=((-0.1, 1.5), (-0.5, 0.5)), component="z"
        )
    with pytest.raises(ValueError, match="outside grid"):
        round7.exact_surface_mean(
            axis_lines, nodal, axis="z", at=1.5, extent=valid_extent, component="z"
        )
    with pytest.raises(ValueError, match="lo < hi"):
        round7.exact_surface_mean(
            axis_lines, nodal, axis="z", at=0.5, extent=((1.0, 1.0), (-0.5, 0.5)), component="z"
        )
    with pytest.raises(ValueError, match="axis"):
        round7.exact_surface_mean(
            axis_lines, nodal, axis="w", at=0.5, extent=valid_extent, component="z"
        )
    with pytest.raises(ValueError, match="component"):
        round7.exact_surface_mean(
            axis_lines, nodal, axis="z", at=0.5, extent=valid_extent, component="q"
        )
    for bad_order in (1, 0, True):
        with pytest.raises(ValueError, match="max_quad_order"):
            round7.exact_surface_mean(
                axis_lines,
                nodal,
                axis="z",
                at=0.5,
                extent=valid_extent,
                component="z",
                max_quad_order=bad_order,  # type: ignore[arg-type]
            )


def test_compute_pole_field_metrics_real_case() -> None:
    """compute_pole_field_metrics works on the shipped TEAM 20 case for affine & quadratic Bz."""
    case = _load_team20_case()
    axis_lines = {
        "x": np.array([-0.02, -0.0125, -0.006, 0.0, 0.006, 0.0125, 0.02]),
        "y": np.array([-0.01, -0.005, -0.001, 0.002, 0.005, 0.01]),
        "z": np.array([0.05, 0.072, 0.078, 0.10]),
    }

    expected_keys = {
        "pole_mean_bz",
        "pole_mean_bz_refined",
        "pole_mean_bz_rel_delta",
        "pole_exact_bz",
        "pole_exact_quadrature_orders",
        "pole_exact_quadrature_values",
        "pole_exact_quadrature_max_rel_delta",
        "pole_exact_quadrature_bound",
        "pole_exact_vs_sampled_rel_delta",
        "pole_exact_vs_refined_rel_delta",
        "exact_method",
    }

    # Affine field: exact, 9x5, and 17x9 all match the rectangle centre value.
    b_aff = _eval_grid_field(
        axis_lines,
        lambda x, y, z: (0.0, 0.0, -1.75 + 12.0 * x - 8.0 * y + 0.5 * (z - 0.075)),
    )
    m_aff = round7.compute_pole_field_metrics(case, axis_lines, b_aff)
    assert set(m_aff) == expected_keys
    assert m_aff["pole_exact_bz"] == pytest.approx(-1.75, abs=1e-12)
    assert m_aff["pole_exact_quadrature_orders"] == [1, 2, 3, 4]
    assert len(m_aff["pole_exact_quadrature_values"]) == 4
    assert m_aff["pole_exact_quadrature_bound"] == round7.QUADRATURE_REL_BOUND
    assert m_aff["pole_exact_quadrature_max_rel_delta"] < 1e-10
    assert m_aff["pole_exact_vs_sampled_rel_delta"] < 1e-9
    assert m_aff["pole_exact_vs_refined_rel_delta"] < 1e-9
    assert m_aff["pole_mean_bz_rel_delta"] < 1e-9
    assert isinstance(m_aff["exact_method"], str) and m_aff["exact_method"]

    # Quadratic field: exact differs from legacy sampled averages.
    b_quad = _eval_grid_field(
        axis_lines,
        lambda x, y, _z: (0.0, 0.0, -1.7 + (x / 0.01) ** 2 + 2.5 * (y / 0.005) ** 2),
    )
    m_quad = round7.compute_pole_field_metrics(case, axis_lines, b_quad)
    assert set(m_quad) == expected_keys
    avg = next(item for item in case.averages if item.name == "pole_mean_Bz")
    direct_exact = round7.exact_surface_mean(
        axis_lines,
        b_quad,
        axis=avg.axis,
        at=avg.at,
        extent=avg.extent,
        component=avg.component,
    )
    direct_s, direct_r, direct_d = round4._compute_pole_mean_bz(case, axis_lines, b_quad)
    assert m_quad["pole_exact_bz"] == pytest.approx(direct_exact["value"], abs=1e-15)
    assert m_quad["pole_mean_bz"] == pytest.approx(direct_s, abs=1e-15)
    assert m_quad["pole_mean_bz_refined"] == pytest.approx(direct_r, abs=1e-15)
    assert m_quad["pole_mean_bz_rel_delta"] == pytest.approx(direct_d, abs=1e-15)
    assert m_quad["pole_exact_vs_sampled_rel_delta"] > 0.0
    assert m_quad["pole_exact_vs_refined_rel_delta"] > 0.0

    # Missing pole_mean_Bz raises ValueError.
    no_pole_avg = replace(
        case,
        averages=tuple(item for item in case.averages if item.name != "pole_mean_Bz"),
    )
    with pytest.raises(ValueError, match="pole_mean_Bz"):
        round7.compute_pole_field_metrics(no_pole_avg, axis_lines, b_aff)


def test_round6_reexports_smoke() -> None:
    """Re-exported scale_pole_element_size and decorate_study_sif behave like round 6."""
    assert round7.scale_pole_element_size is round6.scale_pole_element_size
    assert round7.decorate_study_sif is round6.decorate_study_sif

    base = _load_team20_case()
    scaled = round7.scale_pole_element_size(base, 0.8)
    assert scaled.assembly is not None
    pole_reg = next(reg for reg in scaled.assembly.regions if reg.name == "pole")
    assert isinstance(pole_reg.element_size, tuple)
    assert pole_reg.element_size[0] == pytest.approx(2.4e-3, rel=1e-15)
    assert pole_reg.element_size[1] == pytest.approx(2.0e-3, rel=1e-15)
    assert pole_reg.element_size[2] == 6.0e-3

    base_sif = _build_real_team20_sif()
    assert round7.decorate_study_sif(base_sif) == round6.decorate_study_sif(base_sif)


def test_analyse_family_branches_and_hygiene() -> None:
    """analyse_family verifies Richardson, non-monotone, <3 levels, duplicates, and hygiene."""
    scales = round7.FAMILY_SCALES[:4]

    # (a) Monotone contracting exact sequence v(s) = -1.86 + 0.06 * s**1.5
    mono_records = [
        _make_family_record(
            tag=f"lv{idx}",
            level=idx,
            scale=s,
            pole_exact_bz=-1.86 + 0.06 * (s**1.5),
            pole_mean_bz=-1.85 + 0.05 * s,
            pole_mean_bz_refined=-1.855 + 0.055 * s,
            elements=68850 + idx * 10000,
            nodes=74060 + idx * 10000,
        )
        for idx, s in enumerate(scales)
    ]
    mono_records.append(
        _make_family_record(
            tag="ignored_other",
            level=0,
            scale=1.0,
            pole_exact_bz=-9.99,
            study="other",
        )
    )
    out_mono = round7.analyse_family(mono_records)
    assert "ignored_other" not in out_mono
    assert "| lv0 | 0 | 1 | 3 / 2.5 |" in out_mono
    assert "| lv3 | 3 | 0.512 | 1.536 / 1.28 |" in out_mono
    assert "pole_exact_bz (T)" in out_mono
    assert "### Sampled-sequence comparison" in out_mono
    assert "pole_mean_bz (9x5)" in out_mono
    assert "pole_mean_bz_refined (17x9)" in out_mono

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
    alt_vals = (-1.74, -1.75, -1.745, -1.748)
    alt_records = [
        _make_family_record(tag=f"alt{idx}", level=idx, scale=s, pole_exact_bz=v)
        for idx, (s, v) in enumerate(zip(scales, alt_vals, strict=True))
    ]
    out_alt = round7.analyse_family(alt_records)
    assert "no observed order" in out_alt
    assert "signs alternate" in out_alt
    assert "Observed field spread:" in out_alt
    assert "Richardson estimate" not in out_alt
    _assert_no_forbidden_tokens(out_alt)

    # (c) Same-sign growing-difference sequence
    grow_vals = (-1.74, -1.741, -1.743, -1.747)
    grow_records = [
        _make_family_record(tag=f"grow{idx}", level=idx, scale=s, pole_exact_bz=v)
        for idx, (s, v) in enumerate(zip(scales, grow_vals, strict=True))
    ]
    out_grow = round7.analyse_family(grow_records)
    assert "no observed order" in out_grow
    assert "do not contract" in out_grow
    assert "Richardson estimate" not in out_grow
    _assert_no_forbidden_tokens(out_grow)

    # (d) Two levels only
    two_records = [
        _make_family_record(tag="c0", level=0, scale=1.0, pole_exact_bz=-1.744),
        _make_family_record(tag="c1", level=1, scale=0.8, pole_exact_bz=-1.750),
    ]
    out_two = round7.analyse_family(two_records)
    assert "d_0 (" in out_two
    assert "at least three levels" in out_two
    assert "Richardson estimate" not in out_two
    assert "### Sampled-sequence comparison" in out_two
    _assert_no_forbidden_tokens(out_two)

    # (e) Empty and only-other records
    assert round7.analyse_family([]) == "POLE-FIELD ROUND-7 FAMILY: no polefield7 records found"
    assert (
        round7.analyse_family(
            [_make_family_record(tag="x", level=0, scale=1.0, pole_exact_bz=-1.74, study="other")]
        )
        == "POLE-FIELD ROUND-7 FAMILY: no polefield7 records found"
    )

    # (f) Duplicate scale and missing optional fields
    dup_records = [
        _make_family_record(tag="lv0_a", level=0, scale=1.0, pole_exact_bz=-1.744),
        _make_family_record(
            tag="lv0_b",
            level=2,
            scale=1.0,
            pole_exact_bz=-1.999,
            pole_mean_bz=None,
            pole_mean_bz_refined=None,
            pole_mean_bz_rel_delta=None,
            pole_exact_quadrature_max_rel_delta=None,
            pole_exact_vs_sampled_rel_delta=None,
            pole_exact_vs_refined_rel_delta=None,
            elmer_nodal_force_z=None,
            vtu_nodal_force_sum_z=None,
            magnetic_field_energy_j=None,
            magnetic_coenergy_j=None,
        ),
        _make_family_record(tag="lv1", level=1, scale=0.8, pole_exact_bz=-1.750),
    ]
    out_dup = round7.analyse_family(dup_records)
    assert "lv0_a" in out_dup
    assert "lv0_b" in out_dup
    assert "using lv0_a" in out_dup
    assert "n/a" in out_dup
    _assert_no_forbidden_tokens(out_dup)


def test_format_record_block() -> None:
    """format_record_block displays round-7 exact + sampled fields and no forbidden tokens."""
    rec = _make_family_record(
        tag="lv1_s080",
        level=1,
        scale=0.8,
        pole_exact_bz=-1.749321,
        pole_mean_bz=-1.748123,
        elmer_nodal_force_z=-79.5,
        vtu_nodal_force_sum_z=-79.501,
        magnetic_field_energy_j=4.881562,
        magnetic_coenergy_j=6.250035,
    )
    block = round7.format_record_block(rec)
    assert "lv1_s080" in block
    assert "0.8" in block
    assert "2.4 / 2 mm" in block
    assert "pole_exact_bz" in block
    assert "-1.749321 T" in block
    assert "1.000e-09" in block
    assert "n=1:" in block and "n=4:" in block
    assert "pole_mean_Bz" in block
    assert "-1.748123 T" in block
    assert "-79.500000 N" in block
    _assert_no_forbidden_tokens(block)

    rec_missing = dict(rec)
    for key in (
        "pole_exact_bz",
        "pole_exact_quadrature_values",
        "pole_mean_bz",
        "elmer_nodal_force_z",
        "elmer_nodal_force_n",
    ):
        del rec_missing[key]
    block_missing = round7.format_record_block(rec_missing)
    assert "n/a" in block_missing
    _assert_no_forbidden_tokens(block_missing)


def test_cli_help_validation_and_analyse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --help exits 0, bad --scale/--max-iterations never touch Docker, analyse validates JSON."""
    tool = str(TOOLS_DIR / "team20_polefield_round7.py")
    for args in (["--help"], ["level", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"
        if args == ["level", "--help"]:
            assert "--scale" in proc.stdout
            assert "--max-iterations" in proc.stdout

    ns_default = round7.build_parser().parse_args(
        ["level", "--tag", "x", "--scale", "1.0", "--out", "y"]
    )
    assert type(ns_default.max_iterations) is int
    assert ns_default.max_iterations == 40

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called for invalid arguments")

    monkeypatch.setattr(round7, "ensure_docker_image", _forbid_docker)

    for bad_scale in ("0", "nan"):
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
        assert (
            round7.main(
                ["level", "--tag", "z", "--scale", bad_scale, "--out", str(tmp_path / "o.json")]
            )
            == 1
        )
        assert "ERROR:" in capsys.readouterr().err

    proc_bad_iter = subprocess.run(
        [
            sys.executable,
            tool,
            "level",
            "--tag",
            "bad",
            "--scale",
            "1.0",
            "--max-iterations",
            "0",
            "--out",
            str(tmp_path / "unused.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_iter.returncode == 1
    assert "ERROR:" in proc_bad_iter.stderr
    assert (
        round7.main(
            [
                "level",
                "--tag",
                "z",
                "--scale",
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

    valid_path = tmp_path / "family7.json"
    valid_path.write_text(
        json.dumps(
            [
                _make_family_record(tag="lv0", level=0, scale=1.0, pole_exact_bz=-1.744),
                _make_family_record(tag="lv1", level=1, scale=0.8, pole_exact_bz=-1.750),
                _make_family_record(tag="lv2", level=2, scale=0.64, pole_exact_bz=-1.754),
            ]
        ),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--kind", "polefield7", "--out", str(valid_path)],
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
            "polefield7",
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
        [sys.executable, tool, "analyse", "--kind", "polefield7", "--out", str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_json.returncode == 1
    assert "ERROR:" in proc_bad_json.stderr
