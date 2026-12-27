"""Fast no-Docker unit tests for the TEAM 20 round-13 open-boundary tool."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.analytic import sphere_magnet_A
from magwave.cases import AssemblyRegion, Case
from magwave.engines.elmer.deck import assembly_sif, sphere_magnet_sif
from magwave.units import MU0

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_open_boundary as ob  # noqa: E402

SHIPPED_PATH = ob.round3.TEAM20_CASE_PATH
SHIPPED_SNAPSHOT = SHIPPED_PATH.read_bytes()


def _synthetic_assembly_sif() -> str:
    return assembly_sif(
        regions=(
            (1, "air", "air", None),
            (2, "coil", "coil", (1.0, 0.0, 0.0)),
        ),
        steel_material="",
        bh_table=None,
        saturation_B=None,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
        material_model="linear",
        linear_mu_r=None,
    )


def _make_sphere_record(
    *,
    mode: str = "dipole",
    rel_l2: float = 0.002719,
    box_mult: float = 5.0,
    reduction: float | None = 5.06,
) -> dict[str, Any]:
    return {
        "study": ob.STUDY,
        "kind": "sphere",
        "mode": mode,
        "box_mult": box_mult,
        "radius": ob.SPHERE_RADIUS,
        "mp": ob.SPHERE_MP,
        "mu_r": ob.SPHERE_MU_R,
        "moment": list(ob.sphere_moment(ob.SPHERE_RADIUS, ob.SPHERE_MP, 1.0))
        if mode == "dipole"
        else [0.0, 0.0, 0.0],
        "probes": 49,
        "rel_l2": rel_l2,
        "l2_sq": rel_l2**2,
        "ext_rel_l2": rel_l2 * 1.1,
        "reduction_vs_dirichlet": reduction,
        "elements": 14688,
        "nodes": 15171,
        "wall_time_s": 12.34,
        "image_digest": "sha256:fake",
        "solver_version": "Elmer 9.0",
        "timestamp": "2026-12-27T11:00:00+00:00",
    }


def _make_team20_record(
    *,
    tag: str = "B0",
    outer_iteration: int = 0,
    m_used: tuple[float, float, float] = (0.0, 0.0, 0.0),
    m_computed: tuple[float, float, float] = (0.0, 0.0, 100.0),
    maxwell_force_z: float = -55.0,
    pole_exact_bz: float = -1.745,
    converged_outer: bool = False,
    stop_reason: str | None = None,
    m_delta_rel: float | None = None,
) -> dict[str, Any]:
    is_zero = m_used == (0.0, 0.0, 0.0)
    h = ob.boxfamily.rung_half_extent(tag) if tag in ob.RUNG_SCALES else 0.25
    return {
        "study": ob.STUDY,
        "kind": "team20",
        "tag": tag,
        "arm": ob.RUNG_ARMS.get(tag, "baseline"),
        "scale": ob.RUNG_SCALES.get(tag, 1.0),
        "half_extent_m": h,
        "outer_box": [[-h, h], [-h, h], [-h, h]],
        "timestamp": "2026-12-27T11:00:00+00:00",
        "excitation_at": ob.BASE_EXCITATION_AT,
        "outer_iteration": outer_iteration,
        "m_used": list(m_used),
        "m": list(m_computed),
        "m_computed": list(m_computed),
        "m_coil": [0.0, 0.0, 10.0],
        "m_steel": [m_computed[0], m_computed[1], m_computed[2] - 10.0],
        "m_steel_refined": [m_computed[0], m_computed[1], m_computed[2] - 10.0],
        "m_steel_quadrature_rel_delta": 1.2e-4,
        "coil_moment_cross_check_rel_delta": 3.4e-14,
        "steel_volume_m3": 1.0e-4,
        "steel_cells": 512,
        "moment_method": "test moment",
        "gauge": "tree" if is_zero else "lagrange",
        "boundary_form": "dirichlet" if is_zero else "dipole-matc",
        "m_delta_rel": m_delta_rel,
        "converged_outer": converged_outer,
        "stop_reason": stop_reason,
        "iterations": 7,
        "max_iterations": 40,
        "final_relative_residual": 4.2e-6,
        "converged": True,
        "wall_time_s": 95.5,
        "electric_field_energy_j": 0.0,
        "magnetic_field_energy_j": 4.88,
        "magnetic_coenergy_j": 6.25,
        "energy_method": ob.ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [0.0, 0.0, -60.0],
        "elmer_nodal_force_z": -60.0,
        "vtu_nodal_force_sum_n": [0.0, 0.0, -60.0],
        "vtu_nodal_force_sum_z": -60.0,
        "nodal_method": ob.NODAL_METHOD_DESC,
        "maxwell_box": [[-0.0145, 0.0145], [-0.007, 0.007], [0.0258, 0.127]],
        "maxwell_samples": [9, 5],
        "maxwell_force_n": [0.0, 0.0, maxwell_force_z],
        "maxwell_force_z": maxwell_force_z,
        "maxwell_force_refined_z": maxwell_force_z,
        "maxwell_quadrature_rel_delta": 5.0e-5,
        "maxwell_mu_model": "mu0 in air",
        "maxwell_force_faces": {
            "z_min": maxwell_force_z - 1.0,
            "z_max": 0.4,
            "x_min": 0.5,
            "x_max": 0.5,
            "y_min": -0.2,
            "y_max": -0.2,
        },
        "maxwell_force_face_in_steel": {
            "z_min": False,
            "z_max": False,
            "x_min": False,
            "x_max": False,
            "y_min": False,
            "y_max": False,
        },
        "yoke_mean_bz": 0.85,
        "yoke_mean_bz_refined": 0.85,
        "yoke_mean_bz_rel_delta": 0.0,
        "pole_exact_bz": pole_exact_bz,
        "pole_mean_bz": pole_exact_bz,
        "pole_mean_bz_refined": pole_exact_bz,
        "exact_method": ob.EXACT_METHOD_DESC,
        "elements": 68850,
        "nodes": 74060,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.05,
        "pole_axial_cells": 25,
        "pole_axial_mean_m": 0.003864,
        "axis_line_counts": {"x": 46, "y": 35, "z": 46},
        "containment_ok": True,
        "near_window_identical": True,
        "mesh_unchanged_from_shipped": tag == "B0",
        "device_diff_paths": [] if tag == "B0" else [["assembly", "outer_box"]],
        "layer_overrides": [],
        "image_digest": "sha256:cafebabe",
        "solver_version": "Elmer 9.0",
    }


def _converged_pair_records(
    *,
    fz_b0: float = -55.0,
    fz_b2: float = -54.5,
    bz_b0: float = -1.745,
    bz_b2: float = -1.742,
    b0_converged: bool = True,
    b2_converged: bool = True,
) -> list[dict[str, Any]]:
    return [
        _make_sphere_record(mode="dirichlet", rel_l2=0.013758, reduction=None),
        _make_sphere_record(mode="dipole", rel_l2=0.002719, reduction=0.013758 / 0.002719),
        _make_team20_record(
            tag="B0",
            outer_iteration=0,
            m_used=(0.0, 0.0, 0.0),
            m_computed=(0.0, 0.0, 100.0),
            maxwell_force_z=fz_b0 - 2.0,
            pole_exact_bz=bz_b0 - 0.05,
        ),
        _make_team20_record(
            tag="B0",
            outer_iteration=1,
            m_used=(0.0, 0.0, 100.0),
            m_computed=(0.0, 0.0, 102.0),
            maxwell_force_z=fz_b0 - 0.3,
            pole_exact_bz=bz_b0 - 0.005,
            m_delta_rel=0.0196,
        ),
        _make_team20_record(
            tag="B0",
            outer_iteration=2,
            m_used=(0.0, 0.0, 102.0),
            m_computed=(0.0, 0.0, 102.05),
            maxwell_force_z=fz_b0,
            pole_exact_bz=bz_b0,
            m_delta_rel=4.9e-4,
            converged_outer=b0_converged,
            stop_reason="moment" if b0_converged else "max_outer_iterations",
        ),
        _make_team20_record(
            tag="B2",
            outer_iteration=0,
            m_used=(0.0, 0.0, 0.0),
            m_computed=(0.0, 0.0, 99.0),
            maxwell_force_z=fz_b2 - 3.0,
            pole_exact_bz=bz_b2 - 0.06,
        ),
        _make_team20_record(
            tag="B2",
            outer_iteration=1,
            m_used=(0.0, 0.0, 99.0),
            m_computed=(0.0, 0.0, 99.04),
            maxwell_force_z=fz_b2,
            pole_exact_bz=bz_b2,
            m_delta_rel=4.0e-4,
            converged_outer=b2_converged,
            stop_reason="moment" if b2_converged else "max_outer_iterations",
        ),
    ]


# ------------------------------------------------ 1. dipole boundary expressions


def test_dipole_A_and_sphere_moment() -> None:
    """dipole_A agrees with sphere_magnet_A, obeys sign and 1/r^2 scaling, and validates inputs."""
    r = ob.SPHERE_RADIUS
    mp = ob.SPHERE_MP
    m_sph = ob.sphere_moment(r, mp, mu_r=1.0)
    expected_m1 = (4.0 / 3.0) * math.pi * (r**3) * mp
    assert m_sph[0] == 0.0 and m_sph[1] == 0.0
    assert m_sph[2] == pytest.approx(expected_m1, rel=1e-12)

    m_sph_16 = ob.sphere_moment(r, mp, mu_r=1.6)
    assert m_sph_16[2] == pytest.approx(4.0 * math.pi * (r**3) * mp / 3.6, rel=1e-12)

    for pt in ((0.02, 0.0, 0.0), (0.015, -0.02, 0.03), (0.0, 0.05, -0.01)):
        got = ob.dipole_A(m_sph, pt)
        ref = sphere_magnet_A(r, mp, pt, mu_r=1.0)
        assert np.allclose(got, ref, rtol=1e-12, atol=0.0)

    # Sign check: m=(0,0,1) at r=(1,0,0) -> (0, 1e-7, 0) T m.
    unit_a = ob.dipole_A((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    assert np.allclose(unit_a, (0.0, 1e-7, 0.0), rtol=1e-12, atol=0.0)

    # 1/r^2 scaling: halving distance quadruples |A|.
    a_far = ob.dipole_A((0.0, 0.0, 1.0), (2.0, 0.0, 0.0))
    a_near = ob.dipole_A((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    assert np.linalg.norm(a_near) == pytest.approx(4.0 * np.linalg.norm(a_far), rel=1e-12)

    assert np.allclose(ob.dipole_A((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)), 0.0)

    for bad_pt in ((0.0, 0.0, 0.0), (1.0, float("nan"), 0.0), (1.0, 2.0)):
        with pytest.raises(ValueError):
            ob.dipole_A((0.0, 0.0, 1.0), bad_pt)
    for bad_m in ((1.0, 2.0), (1.0, float("inf"), 0.0), (True, 0.0, 0.0)):
        with pytest.raises(ValueError):
            ob.dipole_A(bad_m, (1.0, 0.0, 0.0))
    for bad_args in ((0.0, mp, 1.0), (-0.01, mp, 1.0), (r, float("nan"), 1.0), (r, mp, 0.0)):
        with pytest.raises(ValueError):
            ob.sphere_moment(*bad_args)


def test_dipole_boundary_block_and_sif_transforms() -> None:
    """BC block and SIF transforms handle m=0 verbatim, Lagrange MATC, and preserve defaults."""
    assert ob.dipole_boundary_block((0.0, 0.0, 0.0)) == ob.SHIPPED_OUTER_BC
    assert "AV {e} 1 = Real 0.0" in ob.dipole_boundary_block((0.0, 0.0, 0.0))

    block = ob.dipole_boundary_block((1.0, -2.0, 3.0))
    assert block.startswith(
        'Boundary Condition 1\n  Target Boundaries(6) = 1 2 3 4 5 6\n  Name = "outer"\n'
    )
    assert block.endswith("\nEnd")
    assert block.count("Variable Coordinate 1, Coordinate 2, Coordinate 3") == 3
    assert block.count("Real MATC ") == 3
    assert "{{e}}" not in block
    assert "AV {e} 1 =" in block and "AV {e} 2 =" in block and "AV {e} 3 =" in block
    assert f"{MU0 / (4.0 * math.pi):.17g}" in block
    assert "(tx(0)^2+tx(1)^2+tx(2)^2)^1.5" in block

    with pytest.raises(ValueError, match="gauge"):
        ob.dipole_boundary_block((1.0, 0.0, 0.0), gauge="invalid")

    sif = _synthetic_assembly_sif()
    assert ob.open_boundary_sif(sif, (0.0, 0.0, 0.0)) == sif
    assert "AV {e} 1 = Real 0.0" in sif

    transformed = ob.open_boundary_sif(sif, (0.0, 0.0, 10.0), gauge="lagrange")
    assert "Use Tree Gauge = Logical False" in transformed
    assert "Use Tree Gauge = Logical True" not in transformed
    assert "Use Lagrange Gauge = Logical True" in transformed
    assert "Use Lagrange Gauge = Logical False" not in transformed
    assert "Use Piola Transform = Logical False" in transformed
    assert "Real MATC" in transformed
    assert ob.SHIPPED_OUTER_BC not in transformed

    with pytest.raises(ValueError, match="tree gauge"):
        ob.open_boundary_sif(sif, (0.0, 0.0, 10.0), gauge="tree")
    with pytest.raises(ValueError, match="gauge"):
        ob.open_boundary_sif(sif, (0.0, 0.0, 10.0), gauge="bad")
    with pytest.raises(ValueError, match="exactly once"):
        ob.open_boundary_sif("no outer bc", (0.0, 0.0, 10.0))
    with pytest.raises(ValueError, match="found 2"):
        ob.open_boundary_sif(sif + "\n" + ob.SHIPPED_OUTER_BC, (0.0, 0.0, 10.0))

    # Pure function: fresh deck.assembly_sif still emits shipped defaults.
    fresh = _synthetic_assembly_sif()
    assert "AV {e} 1 = Real 0.0" in fresh
    assert "Use Tree Gauge = Logical True" in fresh

    # Sphere deck transform leaves Piola and Lagrange lines unchanged.
    sph_sif = sphere_magnet_sif(
        magnetization=(0.0, 0.0, ob.SPHERE_MP),
        mu_r=1.0,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
    )
    assert ob.replace_sphere_outer_bc(sph_sif, (0.0, 0.0, 0.0)) == sph_sif
    sph_abc = ob.replace_sphere_outer_bc(sph_sif, (0.0, 0.0, 1.0))
    assert "Real MATC" in sph_abc
    assert "Use Piola Transform = Logical True" in sph_abc
    assert "Use Lagrange Gauge = Logical True" in sph_abc


# ------------------------------------------------ 2. moment integrator


def test_steel_moment_constant_linear_and_partial() -> None:
    """steel_moment integrates constant/linear M accurately without double counting."""
    grid = {"x": [0.0, 0.05, 0.1], "y": [0.0, 0.05, 0.1], "z": [0.0, 0.05, 0.1]}
    n_nodes = 27
    m0 = 1.0e5
    b_const = np.zeros((n_nodes, 3), dtype=np.float64)
    b_const[:, 2] = MU0 * m0
    h_zero = np.zeros((n_nodes, 3), dtype=np.float64)

    res = ob.steel_moment([(0.0, 0.1, 0.0, 0.1, 0.0, 0.1)], grid, b_const, h_zero)
    assert res["cells"] == 8
    assert res["steel_volume_m3"] == pytest.approx(0.001, rel=1e-12)
    assert np.allclose(res["m_steel"], [0.0, 0.0, m0 * 0.001], rtol=1e-12, atol=0.0)
    assert res["rel_delta"] == pytest.approx(0.0, abs=1e-12)

    # Linear M_z = a * z -> integral = a * V * z_centroid.
    a = 2.0e6
    gz = np.array(grid["z"], dtype=np.float64)
    b_lin = np.zeros((3, 3, 3, 3), dtype=np.float64)
    b_lin[:, :, :, 2] = MU0 * a * gz[None, None, :]
    res_lin = ob.steel_moment(
        [(0.0, 0.1, 0.0, 0.1, 0.0, 0.1)],
        grid,
        b_lin.reshape(-1, 3),
        h_zero,
        refine=False,
    )
    expected_lin = a * 0.001 * 0.05
    assert np.allclose(res_lin["m_steel"], [0.0, 0.0, expected_lin], rtol=1e-12, atol=0.0)
    assert res_lin["m_steel_refined"] is None
    assert res_lin["rel_delta"] == 0.0

    # Partial box + shared face between two touching steel boxes (no double counting).
    res_part = ob.steel_moment([(0.0, 0.05, 0.0, 0.1, 0.0, 0.1)], grid, b_const, h_zero)
    assert res_part["cells"] == 4
    assert res_part["steel_volume_m3"] == pytest.approx(0.0005, rel=1e-12)
    res_split = ob.steel_moment(
        [(0.0, 0.05, 0.0, 0.1, 0.0, 0.1), (0.05, 0.1, 0.0, 0.1, 0.0, 0.1)],
        grid,
        b_const,
        h_zero,
    )
    assert res_split["cells"] == 8
    assert np.allclose(res_split["m_steel"], [0.0, 0.0, m0 * 0.001], rtol=1e-12, atol=0.0)

    # Reject wrong shapes and non-finite fields.
    with pytest.raises(ValueError, match="shape"):
        ob.steel_moment([(0.0, 0.1, 0.0, 0.1, 0.0, 0.1)], grid, b_const[:-1], h_zero)
    b_nan = b_const.copy()
    b_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        ob.steel_moment([(0.0, 0.1, 0.0, 0.1, 0.0, 0.1)], grid, b_nan, h_zero)


def test_coil_moment_quadrature_and_dipole_moment() -> None:
    """coil_moment agrees with analytic hand values, quadrature, and dipole_moment sum."""
    regions = [
        AssemblyRegion(
            name="c1",
            role="coil",
            boxes=((0.0, 0.05, 0.05, 0.1, 0.0, 0.05),),
            current_density=(1000.0, 0.0, 0.0),
        ),
        AssemblyRegion(
            name="c2",
            role="coil",
            boxes=((0.0, 0.05, 0.0, 0.05, 0.0, 0.05),),
            current_density=(-1000.0, 0.0, 0.0),
        ),
    ]
    v = 0.05**3
    expected = (
        0.5
        * v
        * (
            np.cross([0.025, 0.075, 0.025], [1000.0, 0.0, 0.0])
            + np.cross([0.025, 0.025, 0.025], [-1000.0, 0.0, 0.0])
        )
    )
    cm = ob.coil_moment(regions)
    assert cm["boxes"] == 2
    assert cm["volume_m3"] == pytest.approx(2.0 * v, rel=1e-12)
    assert np.allclose(cm["m_coil"], expected, rtol=1e-12, atol=0.0)

    grid = {"x": [0.0, 0.05], "y": [0.0, 0.05, 0.1], "z": [0.0, 0.05]}
    cq = ob.coil_moment_quadrature(grid, regions)
    assert cq["m_coil_rel_delta"] < 1e-12

    # Non-aligned box raises ValueError.
    with pytest.raises(ValueError, match="not aligned"):
        ob.coil_moment_quadrature(
            {"x": [0.0, 0.03, 0.1], "y": [0.0, 0.1], "z": [0.0, 0.1]}, regions
        )

    # Shipped TEAM 20 coil moment: m_x ~ 0, m_y ~ 0, nonzero m_z matching hand sum.
    shipped_case = Case.from_json(SHIPPED_PATH.read_text(encoding="utf-8"))
    cm_shipped = ob.coil_moment(shipped_case)
    hand = np.zeros(3, dtype=np.float64)
    assert shipped_case.assembly is not None
    for reg in shipped_case.assembly.regions:
        if reg.role != "coil":
            continue
        x0, x1, y0, y1, z0, z1 = reg.boxes[0]
        vol = (x1 - x0) * (y1 - y0) * (z1 - z0)
        c = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        hand += 0.5 * vol * np.cross(c, np.array(reg.current_density))
    assert abs(cm_shipped["m_coil"][0]) < 1e-12
    assert abs(cm_shipped["m_coil"][1]) < 1e-12
    assert abs(cm_shipped["m_coil"][2]) > 0.1
    assert np.allclose(cm_shipped["m_coil"], hand, rtol=1e-9, atol=1e-15)

    # dipole_moment combines coil + steel on a synthetic Case built from shipped JSON.
    syn_dict = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    syn_dict["assembly"]["outer_box"] = [[-0.2, 0.2], [-0.2, 0.2], [-0.2, 0.2]]
    syn_dict["assembly"]["regions"] = [
        {
            "name": "pole",
            "role": "steel",
            "material": "steel-team20",
            "boxes": [[0.0, 0.05, 0.0, 0.05, 0.0, 0.05]],
            "element_size": [0.05, 0.05, 0.05],
        },
        {
            "name": "coil_a",
            "role": "coil",
            "boxes": [[0.0, 0.05, 0.05, 0.1, 0.0, 0.05]],
            "current_density": [1000.0, 0.0, 0.0],
            "element_size": [0.05, 0.05, 0.05],
        },
    ]
    syn_case = Case.from_dict(syn_dict)
    syn_grid = {"x": [0.0, 0.05], "y": [0.0, 0.05, 0.1], "z": [0.0, 0.05]}
    n_syn = 2 * 3 * 2
    b_syn = np.zeros((n_syn, 3), dtype=np.float64)
    b_syn[:, 2] = MU0 * 2.0e4
    h_syn = np.zeros((n_syn, 3), dtype=np.float64)
    dm = ob.dipole_moment(syn_case, syn_grid, b_syn, h_syn)
    assert np.allclose(dm["m"], np.array(dm["m_coil"]) + np.array(dm["m_steel"]), rtol=1e-12)
    assert dm["coil_moment_cross_check_rel_delta"] < 1e-12

    # Bad J and missing assembly rejected.
    with pytest.raises(ValueError):
        ob.coil_moment(
            [
                AssemblyRegion(
                    name="bad",
                    role="coil",
                    boxes=((0.0, 0.1, 0.0, 0.1, 0.0, 0.1),),
                    current_density=(float("nan"), 0.0, 0.0),
                )
            ]
        )
    no_asm = Case.from_dict(
        {k: v for k, v in syn_dict.items() if k != "assembly"}
        | {"components": [{"type": "uniform_field", "h0": 1.0, "name": "bg"}]}
    )
    with pytest.raises(ValueError, match="assembly"):
        ob.dipole_moment(no_asm, syn_grid, b_syn, h_syn)


# ------------------------------------------------ 3. fixed-point & decision logic


def test_outer_step_and_check_convergence() -> None:
    """outer_step_metrics and check_convergence obey strict < thresholds."""
    step = ob.outer_step_metrics((0.0, 0.0, 100.0), (0.0, 0.0, 101.0))
    assert step["delta_norm"] == pytest.approx(1.0, abs=1e-12)
    assert step["m_norm"] == pytest.approx(101.0, abs=1e-12)
    assert step["delta_rel"] == pytest.approx(1.0 / 101.0, rel=1e-12)

    z_step = ob.outer_step_metrics((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert z_step["delta_rel"] == 0.0
    inf_step = ob.outer_step_metrics((0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
    assert math.isinf(inf_step["delta_rel"])

    # < 2 records -> not converged.
    short = ob.check_convergence([{"m": [0, 0, 100], "maxwell_force_z": -55.0}])
    assert short == {"converged": False, "reason": "none", "delta_rel": None, "force_delta_n": None}

    # Exact boundary 1e-3 / 0.01 is NOT converged (strict <).
    edge = ob.check_convergence(
        [
            {"m": [0.0, 0.0, 999.0], "maxwell_force_z": 0.0},
            {"m_computed": [0.0, 0.0, 1000.0], "maxwell_force_z": -0.01},
        ]
    )
    assert edge["converged"] is False
    assert edge["reason"] == "none"

    both = ob.check_convergence(
        [
            {"m": [0.0, 0.0, 999.5], "maxwell_force_z": -55.0},
            {"m": [0.0, 0.0, 1000.0], "maxwell_force_z": -55.005},
        ]
    )
    assert both["converged"] is True and both["reason"] == "both"

    m_only = ob.check_convergence(
        [
            {"m": [0.0, 0.0, 999.5], "maxwell_force_z": -55.0},
            {"m": [0.0, 0.0, 1000.0], "maxwell_force_z": -55.5},
        ]
    )
    assert m_only["converged"] is True and m_only["reason"] == "moment"

    f_only = ob.check_convergence(
        [
            {"m": [0.0, 0.0, 900.0], "maxwell_force_z": -55.0},
            {"m": [0.0, 0.0, 1000.0], "maxwell_force_z": -55.005},
        ]
    )
    assert f_only["converged"] is True and f_only["reason"] == "force"

    with pytest.raises(ValueError):
        ob.check_convergence([], rel_tol=0.0)
    with pytest.raises(ValueError):
        ob.check_convergence([], force_tol=True)  # type: ignore[arg-type]


def test_spread_abc_verdict_and_sphere_verdict() -> None:
    """box_spread_arithmetic, abc_verdict, and sphere_verdict match pre-declared rules."""
    works = _converged_pair_records(fz_b0=-100.0, fz_b2=-98.0, bz_b0=-200.0, bz_b2=-199.0)
    sp = ob.box_spread_arithmetic(works)
    assert sp["force"]["spread_frac"] == pytest.approx(0.02, abs=1e-12)
    assert sp["field"]["spread_frac"] == pytest.approx(0.005, abs=1e-12)

    v_works = ob.abc_verdict(works)
    assert v_works["rule"] == "works"
    assert v_works["text"] == ob.VERDICT_WORKS
    assert v_works["b0_gate"]["band_n"] == pytest.approx((51.68, 57.12), abs=1e-12)

    # Force > 2% -> partial.
    v_p1 = ob.abc_verdict(
        _converged_pair_records(fz_b0=-100.0, fz_b2=-97.9, bz_b0=-2.0, bz_b2=-2.0)
    )
    assert v_p1["rule"] == "partial" and v_p1["text"] == ob.VERDICT_PARTIAL

    # Force <= 2% but field > 0.5% -> partial.
    v_p2 = ob.abc_verdict(
        _converged_pair_records(fz_b0=-100.0, fz_b2=-99.0, bz_b0=-2.0, bz_b2=-1.98)
    )
    assert v_p2["rule"] == "partial" and v_p2["text"] == ob.VERDICT_PARTIAL

    # Not converged -> not_converged.
    v_nc = ob.abc_verdict(_converged_pair_records(b2_converged=False))
    assert v_nc["rule"] == "not_converged" and v_nc["text"] == ob.VERDICT_NOT_CONVERGED

    # Single-iteration history -> not_converged.
    single = [
        _make_team20_record(tag="B0", outer_iteration=0, converged_outer=True),
        _make_team20_record(tag="B2", outer_iteration=0, converged_outer=True),
    ]
    assert ob.abc_verdict(single)["rule"] == "not_converged"

    with pytest.raises(ValueError, match="B2"):
        ob.abc_verdict([_make_team20_record(tag="B0")])
    with pytest.raises(ValueError, match="non-zero"):
        ob.box_spread_arithmetic(
            {
                "B0": {"maxwell_force_z": 0.0, "pole_exact_bz": -1.7},
                "B2": {"maxwell_force_z": -1.0, "pole_exact_bz": -1.7},
            }
        )

    assert ob.sphere_verdict(0.002703) == {
        "rel_l2": 0.002703,
        "success": True,
        "strong": True,
        "text": ob.sphere_verdict(0.002703)["text"],
    }
    sv_mid = ob.sphere_verdict(0.002719)
    assert sv_mid["success"] is True and sv_mid["strong"] is False
    sv_edge = ob.sphere_verdict(0.002993)
    assert sv_edge["success"] is True and sv_edge["strong"] is False
    sv_fail = ob.sphere_verdict(0.003)
    assert sv_fail["success"] is False and sv_fail["strong"] is False


# ------------------------------------------------ 4. records, analyse & CLI


def test_format_record_block_and_analyse() -> None:
    """format_record_block and analyse render all required sections and handle missing fields."""
    recs = _converged_pair_records()
    block = ob.format_record_block(recs[-1])
    for token in (
        "=== TEAM 20 Round-13 Open-Boundary Study [openboundary]: B2 iter 1 ===",
        "boundary_form",
        "dipole-matc",
        "gauge",
        "lagrange",
        "m_used",
        "m_computed",
        "m_coil",
        "m_steel",
        "m_delta_rel",
        "stop_reason",
        "maxwell_force_faces",
        "in_steel=False",
        "Magnetic Field Energy",
        "Magnetic Coenergy",
    ):
        assert token in block

    minimal_block = ob.format_record_block({"study": ob.STUDY, "tag": "B0", "outer_iteration": 0})
    assert "n/a" in minimal_block

    report = ob.analyse(recs)
    for token in (
        "## TEAM 20 round-13 asymptotic (dipole-matched) outer boundary",
        "### Stage 1 sphere validation",
        "0.2993%",
        "0.2703%",
        "### TEAM 20 fixed-point history",
        "#### B0",
        "#### B2",
        "| total |",
        "### Box spread arithmetic and decision rule",
        "25.3194%",
        "18.1680%",
        "54.4",
        "[51.68, 57.12]",
        f"verdict: {ob.VERDICT_WORKS}",
    ):
        assert token in report

    nc_report = ob.analyse(_converged_pair_records(b0_converged=False))
    assert f"verdict: {ob.VERDICT_NOT_CONVERGED}" in nc_report

    sphere_only = ob.analyse([_make_sphere_record()])
    assert "box spread: not run" in sphere_only

    b0_only = ob.analyse([_make_team20_record(tag="B0")])
    assert "box spread: not run" in b0_only

    min_recs = [
        {
            "study": ob.STUDY,
            "kind": "team20",
            "tag": "B0",
            "outer_iteration": 0,
            "maxwell_force_z": -55.0,
            "pole_exact_bz": -1.745,
            "converged_outer": False,
        },
        {
            "study": ob.STUDY,
            "kind": "team20",
            "tag": "B2",
            "outer_iteration": 0,
            "maxwell_force_z": -54.5,
            "pole_exact_bz": -1.742,
            "converged_outer": False,
        },
    ]
    min_report = ob.analyse(min_recs)
    assert "n/a" in min_report
    assert f"verdict: {ob.VERDICT_NOT_CONVERGED}" in min_report

    missing_fz = [
        {
            "study": ob.STUDY,
            "kind": "team20",
            "tag": "B0",
            "outer_iteration": 0,
            "pole_exact_bz": -1.745,
        },
        {
            "study": ob.STUDY,
            "kind": "team20",
            "tag": "B2",
            "outer_iteration": 0,
            "maxwell_force_z": -54.5,
            "pole_exact_bz": -1.742,
        },
    ]
    with pytest.raises(ValueError, match="maxwell_force_z"):
        ob.analyse(missing_fz)


def test_cli_help_and_analyse(tmp_path: Path) -> None:
    """CLI --help exits 0 for all subcommands; analyse validates inputs properly."""
    tool = str(TOOLS_DIR / "team20_open_boundary.py")
    for args in (
        ["--help"],
        ["build", "--help"],
        ["run", "--help"],
        ["iterate", "--help"],
        ["sphere", "--help"],
        ["analyse", "--help"],
    ):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"

    valid = tmp_path / "openboundary.json"
    valid.write_text(json.dumps(_converged_pair_records()), encoding="utf-8")
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(valid)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert f"verdict: {ob.VERDICT_WORKS}" in proc_ok.stdout

    for label, content in (
        ("missing", None),
        ("bad", "{not json"),
        ("empty", "[]"),
        ("wrong", json.dumps([{"study": "other", "tag": "B0"}])),
    ):
        path = tmp_path / f"{label}.json"
        if content is not None:
            path.write_text(content, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, tool, "analyse", "--records", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, label
        assert "ERROR:" in proc.stderr, label


# ------------------------------------------------ 5. guards without Docker


def test_guards_without_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """build/run/iterate/sphere enforce guards before env gate / Docker and handle failures."""
    b0_path = tmp_path / "b0.json"
    assert ob.main(["build", "--tag", "B0", "--out", str(b0_path)]) == 0
    capsys.readouterr()

    # Refusing shipped example and examples/ directory.
    assert ob.main(["build", "--tag", "B0", "--out", str(SHIPPED_PATH)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    in_examples = SHIPPED_PATH.parent / "should-not-exist-round13.json"
    assert ob.main(["build", "--tag", "B0", "--out", str(in_examples)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    assert not in_examples.exists()

    out_records = tmp_path / "ob.json"

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called")

    monkeypatch.setattr(ob, "ensure_docker_image", _forbid_docker)
    monkeypatch.delenv("MAGWAVE_TEAM20_SOLVE", raising=False)

    assert ob.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out
    assert (
        ob.main(["iterate", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 3
    )
    assert "SKIP:" in capsys.readouterr().out
    assert ob.main(["sphere", "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out
    assert not out_records.exists()

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    for args in (
        ["run", "--tag", "B0", "--case", str(SHIPPED_PATH), "--out", str(out_records)],
        ["run", "--tag", "B0", "--case", str(tmp_path / "absent.json"), "--out", str(out_records)],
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
        [
            "run",
            "--tag",
            "B0",
            "--case",
            str(b0_path),
            "--out",
            str(out_records),
            "--m",
            "0",
            "0",
            "10",
            "--gauge",
            "tree",
        ],
        [
            "iterate",
            "--tag",
            "B0",
            "--case",
            str(b0_path),
            "--out",
            str(out_records),
            "--max-outer",
            "0",
        ],
        [
            "iterate",
            "--tag",
            "B0",
            "--case",
            str(b0_path),
            "--out",
            str(out_records),
            "--rel-tol",
            "0",
        ],
    ):
        assert ob.main(args) == 1, args
        assert "ERROR:" in capsys.readouterr().err, args

    bad_case = tmp_path / "malformed.json"
    bad_case.write_text("{bad json", encoding="utf-8")
    assert ob.main(["run", "--tag", "B0", "--case", str(bad_case), "--out", str(out_records)]) == 1
    assert "ERROR:" in capsys.readouterr().err

    mutated_dev = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    mutated_dev["assembly"]["outer_box"] = ob.boxfamily.expected_outer_box("B2")
    mutated_dev["assembly"]["regions"][0]["boxes"][0][0] = -0.0124
    mutated_dev_path = tmp_path / "mutated-dev.json"
    mutated_dev_path.write_text(json.dumps(mutated_dev), encoding="utf-8")
    assert (
        ob.main(["run", "--tag", "B2", "--case", str(mutated_dev_path), "--out", str(out_records)])
        == 1
    )
    assert "ERROR:" in capsys.readouterr().err

    bad_cont = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    bad_cont["assembly"]["outer_box"] = [[-0.15, 0.15], [-0.15, 0.15], [-0.15, 0.15]]
    bad_cont_path = tmp_path / "bad-cont.json"
    bad_cont_path.write_text(json.dumps(bad_cont), encoding="utf-8")
    assert (
        ob.main(["run", "--tag", "B2", "--case", str(bad_cont_path), "--out", str(out_records)])
        == 1
    )
    err_cont = capsys.readouterr().err
    assert "ERROR:" in err_cont and "containment" in err_cont

    def _unavailable(*_args: Any, **_kwargs: Any) -> None:
        raise ob.ElmerUnavailableError("no docker")

    monkeypatch.setattr(ob, "ensure_docker_image", _unavailable)
    assert ob.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out
    assert ob.main(["sphere", "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out

    # Mocked exit 139 and timeout reporting.
    monkeypatch.setattr(ob, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(ob, "image_digest", lambda *_a, **_kw: "sha256:fake")

    def _fake_segfault(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        vol_arg = cmd[cmd.index("-v") + 1]
        workdir = Path(vol_arg.split(":", 1)[0])
        (workdir / "solve.log").write_text("MUMPS segfault banner", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 139, stdout="", stderr="segfault")

    monkeypatch.setattr(ob.subprocess, "run", _fake_segfault)
    assert ob.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 1
    err_seg = capsys.readouterr().err
    assert "exit code 139" in err_seg and "hexes=" in err_seg and "nodes=" in err_seg

    def _fake_timeout(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 7200)

    monkeypatch.setattr(ob.subprocess, "run", _fake_timeout)
    assert ob.main(["run", "--tag", "B0", "--case", str(b0_path), "--out", str(out_records)]) == 1
    err_to = capsys.readouterr().err
    assert "timed out after 7200 s" in err_to

    assert not out_records.exists()


# ------------------------------------------------ 6. shipped-deck guard


def test_shipped_example_and_deck_defaults_unchanged() -> None:
    """Shipped TEAM 20 example JSON and assembly_sif defaults remain untouched."""
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT
    sif = _synthetic_assembly_sif()
    assert "AV {e} 1 = Real 0.0" in sif
    assert "Use Tree Gauge = Logical True" in sif
