"""Fast no-Docker unit tests for the TEAM 20 round-17 stress-quadrature tool."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case
from magwave.engines.elmer.deck import assembly_sif
from magwave.engines.elmer.force import BoxBounds, box_force, pole_force_box
from magwave.units import MU0

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_gauge_ladder as gl  # noqa: E402
import team20_stress_quadrature as sq  # noqa: E402

SHIPPED_PATH = sq.TEAM20_CASE_PATH
SHIPPED_SNAPSHOT = SHIPPED_PATH.read_bytes()

_EXPECTED_COMMENSURATE: dict[tuple[int, int], tuple[dict[str, tuple[int, int]], int]] = {
    (9, 5): (
        {
            "z_min": (9, 5),
            "z_max": (9, 5),
            "x_min": (5, 37),
            "x_max": (5, 37),
            "y_min": (9, 32),
            "y_max": (9, 32),
        },
        1036,
    ),
    (13, 7): (
        {
            "z_min": (13, 7),
            "z_max": (13, 7),
            "x_min": (7, 51),
            "x_max": (7, 51),
            "y_min": (13, 46),
            "y_max": (13, 46),
        },
        2092,
    ),
    (17, 9): (
        {
            "z_min": (17, 9),
            "z_max": (17, 9),
            "x_min": (9, 66),
            "x_max": (9, 66),
            "y_min": (17, 60),
            "y_max": (17, 60),
        },
        3534,
    ),
    (21, 11): (
        {
            "z_min": (21, 11),
            "z_max": (21, 11),
            "x_min": (11, 80),
            "x_max": (11, 80),
            "y_min": (21, 74),
            "y_max": (21, 74),
        },
        5330,
    ),
    (25, 13): (
        {
            "z_min": (25, 13),
            "z_max": (25, 13),
            "x_min": (13, 94),
            "x_max": (13, 94),
            "y_min": (25, 88),
            "y_max": (25, 88),
        },
        7494,
    ),
    (33, 17): (
        {
            "z_min": (33, 17),
            "z_max": (33, 17),
            "x_min": (17, 123),
            "x_max": (17, 123),
            "y_min": (33, 116),
            "y_max": (33, 116),
        },
        12960,
    ),
    (65, 33): (
        {
            "z_min": (65, 33),
            "z_max": (65, 33),
            "x_min": (33, 239),
            "x_max": (33, 239),
            "y_min": (65, 227),
            "y_max": (65, 227),
        },
        49574,
    ),
    (129, 65): (
        {
            "z_min": (129, 65),
            "z_max": (129, 65),
            "x_min": (65, 470),
            "x_max": (65, 470),
            "y_min": (129, 451),
            "y_max": (129, 451),
        },
        194228,
    ),
    (257, 129): (
        {
            "z_min": (257, 129),
            "z_max": (257, 129),
            "x_min": (129, 933),
            "x_max": (129, 933),
            "y_min": (257, 897),
            "y_max": (257, 897),
        },
        768078,
    ),
}

_DMUMPS_LOG_SNIPPET = (
    "SolveLinearSystem: Serial linear System Solver: direct\n"
    "DirectSolver: Using direct method: mumps\n"
    " ** ERROR RETURN ** FROM DMUMPS INFO(1)=  -13\n"
    " ** INFO(2)=           -4211\n"
    "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.0000000      0.0000000     ) :: mgdyn\n"
)


def _synthetic_grid() -> tuple[dict[str, np.ndarray], np.ndarray, BoxBounds]:
    gx = np.linspace(-0.04, 0.04, 6)
    gy = np.linspace(-0.03, 0.03, 5)
    gz = np.linspace(0.0, 0.14, 7)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    b_grid = np.empty((gx.size, gy.size, gz.size, 3), dtype=np.float64)
    b_grid[..., 0] = 0.4 * xx + 2.0 * zz - 0.1
    b_grid[..., 1] = -0.3 * yy + 0.5 * xx * zz
    b_grid[..., 2] = -1.5 + 3.0 * np.exp(-20.0 * zz) + 4.0 * xx * yy
    box: BoxBounds = ((-0.0145, 0.0145), (-0.007, 0.007), (0.0258, 0.127))
    return {"x": gx, "y": gy, "z": gz}, b_grid, box


def _make_sweep_entries(
    values: list[float],
    *,
    sampling: str = "uniform",
    face_overrides: dict[tuple[int, int], dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    pairs = sq.QUADRATURE_LIST[: len(values)]
    out: list[dict[str, Any]] = []
    for pair, fz in zip(pairs, values, strict=True):
        if face_overrides and pair in face_overrides:
            faces = dict(face_overrides[pair])
        else:
            faces = {
                "z_min": fz - 10.0,
                "z_max": 2.0,
                "x_min": 3.0,
                "x_max": 3.0,
                "y_min": 1.0,
                "y_max": 1.0,
            }
        total_f = sum(faces.values())
        fmap = (
            sq.uniform_face_samples(pair)
            if sampling == "uniform"
            else _EXPECTED_COMMENSURATE[pair][0]
        )
        total_s = sum(fmap[name][0] * fmap[name][1] for name in sq.FACE_ORDER)
        out.append(
            {
                "sampling": sampling,
                "samples": [pair[0], pair[1]],
                "face_samples": {name: [fmap[name][0], fmap[name][1]] for name in sq.FACE_ORDER},
                "samples_per_face_total": total_s,
                "force_z": float(total_f if (face_overrides and pair in face_overrides) else fz),
                "force_n": [0.0, 0.0, float(fz)],
                "force_faces": faces,
                "face_force_n": {name: [0.0, 0.0, faces[name]] for name in sq.FACE_ORDER},
                "force_face_in_steel": dict.fromkeys(sq.FACE_ORDER, False),
                "gap_faces_total": float(faces["z_min"] + faces["z_max"]),
                "sides_total": float(
                    faces["x_min"] + faces["x_max"] + faces["y_min"] + faces["y_max"]
                ),
                "max_face_abs_force_z": max(abs(v) for v in faces.values()),
                "max_face_sample_spacing_m": 0.002,
                "box": [[-0.0145, 0.0145], [-0.007, 0.007], [0.0258, 0.127]],
            }
        )
    return out


def _make_record(
    *,
    rung: str = "r0",
    maxwell_force_z: float | None = None,
    pole_exact_bz: float | None = None,
    elmer_nodal_force_z: float | None = None,
    u_j: float | None = None,
    wp_j: float | None = None,
    m_x: float | None = None,
    sym_mean: float | None = None,
    sweep_uniform: list[dict[str, Any]] | None = None,
    sweep_commensurate: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ref = sq.ROUND16_LAGRANGE_REF[rung]
    spec = gl.LADDER_RUNGS[rung]
    fz = ref["maxwell_force_z"] if maxwell_force_z is None else maxwell_force_z
    bz = ref["pole_exact_bz"] if pole_exact_bz is None else pole_exact_bz
    nodal = ref["elmer_nodal_force_z"] if elmer_nodal_force_z is None else elmer_nodal_force_z
    u_val = ref["magnetic_field_energy_j"] if u_j is None else u_j
    wp_val = ref["magnetic_coenergy_j"] if wp_j is None else wp_j
    mx_val = ref["m_x"] if m_x is None else m_x
    sym_val = ref["symmetry_mean_abs_bx_plus_mirror_t"] if sym_mean is None else sym_mean

    if sweep_uniform is None:
        sweep_uniform = _make_sweep_entries(
            [-105.0, -103.0, -101.5, -100.5, -99.5, -98.7, -98.0, -97.5, -97.0],
            sampling="uniform",
        )
    if sweep_commensurate is None:
        sweep_commensurate = _make_sweep_entries(
            [-104.0, -102.0, -100.8, -99.8, -99.0, -98.3, -97.8, -97.3, -97.0],
            sampling="commensurate",
        )
    pin_deltas = sq._pin_delta_fields(
        rung,
        maxwell_force_z=fz,
        pole_exact_bz=bz,
        magnetic_field_energy_j=u_val,
        magnetic_coenergy_j=wp_val,
        m_x=mx_val,
        sym_mean_t=sym_val,
    )
    return {
        "study": sq.STUDY,
        "kind": "team20",
        "tag": rung,
        "rung": rung,
        "side_cell_mm": spec["side_cell_mm"],
        "gap_layers": spec["gap_layers"],
        "clearance_layers": spec["clearance_layers"],
        "elements": spec["elements"],
        "nodes": spec["nodes"],
        "coil_cells": spec["coil_cells"],
        "coil_volume_m3": sq.SHIPPED_COIL_VOLUME_M3,
        "iterations": 7,
        "max_iterations": 40,
        "final_relative_residual": 3.78e-6,
        "converged": True,
        "returncode": 0,
        "wall_time_s": 600.0,
        "wall_cap_s": sq.DEFAULT_WALL_CAP_S,
        "ceiling_reason": None,
        "gauge": sq.GAUGE,
        "piola": sq.PIOLA,
        "pole_exact_bz": bz,
        "probe_p1_bz": -0.84,
        "probe_p2_bz": -0.63,
        "probe_p1_bz_magnitude": 0.84,
        "probe_p2_bz_magnitude": 0.63,
        "sweep_uniform": sweep_uniform,
        "sweep_commensurate": sweep_commensurate,
        "quadrature_sweep": sweep_uniform,
        "sweep_wall_time_s": 2.5,
        "cost_note": sq.COST_NOTE,
        "vtu_path": f"build/team20-round17/{rung}.vtu",
        "vtu_sha256": "a" * 64,
        "maxwell_force_z": fz,
        "maxwell_force_refined_z": sweep_uniform[2]["force_z"],
        "maxwell_quadrature_rel_delta": 0.01,
        "maxwell_force_faces": sweep_uniform[0]["force_faces"],
        "maxwell_force_face_in_steel": sweep_uniform[0]["force_face_in_steel"],
        "elmer_nodal_force_z": nodal,
        "magnetic_field_energy_j": u_val,
        "magnetic_coenergy_j": wp_val,
        "electric_field_energy_j": 0.0,
        "m": [mx_val, 0.001, -3.0],
        "m_x": mx_val,
        "symmetry_paired_nodes": spec["nodes"],
        "symmetry_mean_abs_bx_plus_mirror_t": sym_val,
        "symmetry_max_abs_bx_plus_mirror_t": 1e-12,
        "loop_current_a": 3000.0,
        "mid_arm_cut_currents": {
            "top_a": 3000.0,
            "bottom_a": -3000.0,
            "right_a": -3000.0,
            "left_a": 3000.0,
        },
        "div_max_abs_a_per_m3": 2.4e8,
        "div_source_l1_a": 6400.0,
        "div_net_source_a": 1e-14,
        "div_max_abs_cell_flux_a": 7.9,
        "div_face_jump_l1_a": 37700.0,
        **pin_deltas,
        "image_digest": "sha256:fake",
        "solver_version": "Elmer 9.0",
    }


def _synthetic_assembly_sif() -> str:
    return assembly_sif(
        regions=(
            (1, "air", "air", None),
            (2, "pole", "steel", None),
            (3, "coil", "coil", (0.0, 0.0, 0.0)),
        ),
        steel_material="steel-team20",
        bh_table=((0.0, 0.0), (1000.0, 1.0)),
        saturation_B=None,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
        material_model="nonlinear",
        linear_mu_r=None,
    )


# ------------------------------------------------ 1. quadrature list validation


def test_quadrature_list_validation() -> None:
    """QUADRATURE_LIST holds the exact 9 ordered pairs and invalid lists raise ValueError."""
    assert sq.QUADRATURE_LIST == (
        (9, 5),
        (13, 7),
        (17, 9),
        (21, 11),
        (25, 13),
        (33, 17),
        (65, 33),
        (129, 65),
        (257, 129),
    )
    assert sq.validate_quadrature_list() == sq.QUADRATURE_LIST
    for n0, n1 in sq.QUADRATURE_LIST:
        assert n0 >= 3 and n1 >= 3

    for bad in (
        (),
        ((9, 5), (9, 5)),
        ((17, 9), (9, 5)),
        ((9,),),
        ((9, 5, 3),),
        ((2, 5),),
        ((9, 2),),
        ((9.0, 5),),
        ((True, 5),),
        "9x5",
    ):
        with pytest.raises(ValueError):
            sq.validate_quadrature_list(bad)  # type: ignore[arg-type]


# ------------------------------------------------ 2. commensurate sampling


def test_commensurate_sampling_arithmetic() -> None:
    """Every QUADRATURE_LIST pair matches the hand-checked face map and totals."""
    shipped = Case.from_json(SHIPPED_PATH.read_text(encoding="utf-8"))
    assert shipped.assembly is not None
    box = pole_force_box(shipped.assembly)
    lx = box[0][1] - box[0][0]
    ly = box[1][1] - box[1][0]
    lz = box[2][1] - box[2][0]
    assert lx == pytest.approx(0.029, abs=1e-12)
    assert ly == pytest.approx(0.014, abs=1e-12)
    assert lz == pytest.approx(0.1012, abs=1e-12)

    for pair, (expected_map, expected_total) in _EXPECTED_COMMENSURATE.items():
        actual = sq.commensurate_face_samples(pair, box)
        assert actual == expected_map, pair
        assert sum(v[0] * v[1] for v in actual.values()) == expected_total, pair

        uni = sq.uniform_face_samples(pair)
        assert set(uni.keys()) == set(sq.FACE_ORDER)
        assert all(v == pair for v in uni.values())

    with pytest.raises(ValueError):
        sq.commensurate_face_samples((2, 5), box)
    with pytest.raises(ValueError):
        sq.uniform_face_samples((9, 2))
    with pytest.raises(ValueError):
        sq.commensurate_face_samples((9, 5), ((0.0, 0.0), (0.0, 1.0), (0.0, 1.0)))


# ------------------------------------------------ 3. per-face integrator parity


def test_per_face_integrator_parity_and_summation() -> None:
    """Uniform per-face integration matches force.box_force within 1e-9 N on all faces."""
    axis_lines, b_grid, box = _synthetic_grid()
    b_flat = b_grid.reshape((-1, 3))

    def _custom_mu(pt: tuple[float, float, float], b_mag: float) -> float:
        return MU0 * (1.0 + 0.05 * b_mag) if pt[2] < 0.04 else MU0

    def _steel_mu(pt: tuple[float, float, float], b_mag: float) -> float:
        return MU0 * 50.0 if pt[2] > 0.1 else MU0

    _steel_mu.is_in_steel = lambda pt: pt[2] > 0.1  # type: ignore[attr-defined]

    for b_input in (b_grid, b_flat):
        for mu_fn in (None, _custom_mu, _steel_mu):
            pair = (9, 5)
            ref = box_force(axis_lines, b_input, box, samples=pair, mu_at=mu_fn, refine=False)
            got = sq.integrate_box_faces_per_face(
                axis_lines, b_input, box, sq.uniform_face_samples(pair), mu_at=mu_fn
            )
            assert got["force_z"] == pytest.approx(ref.force_z, abs=1e-9)
            assert got["force_n"] == pytest.approx(list(ref.force_n), abs=1e-9)
            for face in ref.faces:
                assert got["force_faces"][face.name] == pytest.approx(face.force_n[2], abs=1e-9)
                assert got["face_force_n"][face.name] == pytest.approx(list(face.force_n), abs=1e-9)
                assert got["force_face_in_steel"][face.name] == face.in_steel
                assert tuple(got["faces"][face.name]["samples"]) == pair
            assert sum(got["force_faces"].values()) == pytest.approx(got["force_z"], abs=1e-12)
            assert got["gap_faces_total"] + got["sides_total"] == pytest.approx(
                got["force_z"], abs=1e-12
            )

    comm_entry = sq.make_sweep_entry(
        axis_lines, b_grid, box, None, (9, 5), "commensurate", box_size=(0.029, 0.014, 0.1012)
    )
    assert comm_entry["face_samples"]["z_min"] == [9, 5]
    assert comm_entry["face_samples"]["x_min"] == [5, 37]
    assert comm_entry["face_samples"]["y_min"] == [9, 32]
    assert comm_entry["samples_per_face_total"] == 1036
    assert comm_entry["max_face_sample_spacing_m"] == pytest.approx(0.029 / 9.0, rel=1e-12)

    bad_box: BoxBounds = ((-0.05, 0.0145), (-0.007, 0.007), (0.0258, 0.127))
    with pytest.raises(ValueError, match="not strictly inside"):
        sq.integrate_box_faces_per_face(
            axis_lines, b_grid, bad_box, sq.uniform_face_samples((9, 5))
        )
    bad_counts = sq.uniform_face_samples((9, 5))
    bad_counts["z_min"] = (2, 5)
    with pytest.raises(ValueError):
        sq.integrate_box_faces_per_face(axis_lines, b_grid, box, bad_counts)
    b_nan = b_grid.copy()
    b_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        sq.integrate_box_faces_per_face(axis_lines, b_nan, box, sq.uniform_face_samples((9, 5)))


# ------------------------------------------------ 4. convergence boundaries


def test_sweep_convergence_boundaries() -> None:
    """sweep_convergence enforces monotonicity and <= 1 % finest-pair change inclusively."""
    vals_1pct = [-108.0, -107.0, -106.0, -105.0, -104.0, -103.0, -102.0, -101.0, -100.0]
    res_ok = sq.sweep_convergence(_make_sweep_entries(vals_1pct))
    assert res_ok["valid"] is True
    assert res_ok["monotone"] is True
    assert res_ok["successive_rel"][0] is None
    assert res_ok["successive_rel"][1] == pytest.approx(1.0 / 107.0, rel=1e-12)
    assert res_ok["finest_pair_rel"] == pytest.approx(0.01, abs=1e-15)
    assert res_ok["converged"] is True
    assert res_ok["face_successive_rel"]["z_min"][-1] == pytest.approx(1.0 / 110.0, rel=1e-12)
    assert res_ok["group_successive_rel"]["sides_total"][-1] == pytest.approx(0.0, abs=1e-15)

    vals_over = [-108.0, -107.0, -106.0, -105.0, -104.0, -103.0, -102.0, -101.0001, -100.0]
    res_over = sq.sweep_convergence(_make_sweep_entries(vals_over))
    assert res_over["monotone"] is True
    assert res_over["converged"] is False

    vals_nonmono = [-100.0, -101.0, -100.5, -100.4, -100.3, -100.2, -100.1, -100.05, -100.0]
    res_nm = sq.sweep_convergence(_make_sweep_entries(vals_nonmono))
    assert res_nm["monotone"] is False
    assert res_nm["finest_pair_rel"] < 0.01
    assert res_nm["converged"] is False

    for bad in (None, [], _make_sweep_entries([-100.0]), [{"samples": "bad", "force_z": -1.0}]):
        res_bad = sq.sweep_convergence(bad)
        assert res_bad["converged"] is False
        assert res_bad["valid"] is False

    zero_finest = _make_sweep_entries([-1.0, 0.0])
    res_zf = sq.sweep_convergence(zero_finest)
    assert res_zf["converged"] is False
    assert res_zf["finest_pair_rel"] is None


# ------------------------------------------------ 5. face-group attribution


def test_face_group_attribution_and_summation() -> None:
    """Two-finest deltas split cleanly into gap faces vs sides and name the largest face."""
    p_prev, p_fin = sq.QUADRATURE_LIST[-2], sq.QUADRATURE_LIST[-1]
    overrides = {
        p_prev: {
            "z_min": -80.0,
            "z_max": 2.0,
            "x_min": -5.0,
            "x_max": -5.0,
            "y_min": -1.0,
            "y_max": -1.0,
        },
        p_fin: {
            "z_min": -80.5,
            "z_max": 2.1,
            "x_min": -7.5,
            "x_max": -7.0,
            "y_min": -1.2,
            "y_max": -1.3,
        },
    }
    entries = _make_sweep_entries([0.0] * 9, sampling="commensurate", face_overrides=overrides)
    attr = sq.face_group_attribution(entries)
    assert attr["valid"] is True
    assert attr["gap_group_delta"] == pytest.approx(-0.4, abs=1e-12)
    assert attr["sides_group_delta"] == pytest.approx(-5.0, abs=1e-12)
    assert attr["total_delta"] == pytest.approx(sum(attr["face_deltas"].values()), abs=1e-12)
    assert attr["largest_face"] == "x_min"
    assert attr["largest_face_delta"] == pytest.approx(-2.5, abs=1e-12)
    assert sq.face_group_attribution([])["valid"] is False


# ------------------------------------------------ 6. verdicts & thresholds


def test_verdicts_agreement_measured_spread_and_field_gate() -> None:
    """Verdicts check agreement, 54.4 N band, rung spread, and field band inclusively."""
    r0 = _make_record(rung="r0", elmer_nodal_force_z=-97.0, pole_exact_bz=-1.75)
    r1 = _make_record(
        rung="r1",
        elmer_nodal_force_z=-97.0 / 0.99,  # gap_rel == | -97 - (-97/0.99) | / |-97/0.99| == 0.01
        pole_exact_bz=-1.82875,
    )
    r2 = _make_record(
        rung="r2",
        elmer_nodal_force_z=-95.0,  # > 1% gap
        pole_exact_bz=-1.82876,
    )
    v = sq.verdicts([r0, r1, r2])
    assert v["rule_text"] == sq.PREDECLARED_RULE_TEXT
    assert v["lines"][0] == sq.PREDECLARED_RULE_TEXT

    assert v["per_rung"]["r0"]["surface_converged"] is True
    assert v["per_rung"]["r0"]["fc"] == pytest.approx(-97.0, abs=1e-12)
    assert v["per_rung"]["r0"]["estimators_agree"] is True
    assert v["per_rung"]["r0"]["pct_vs_measured"] == pytest.approx(
        (97.0 - 54.4) / 54.4 * 100.0, rel=1e-12
    )
    assert v["per_rung"]["r0"]["in_gate_band"] is False
    assert v["per_rung"]["r0"]["field_in_band"] is True

    assert v["per_rung"]["r1"]["estimators_agree"] is True
    assert v["per_rung"]["r1"]["gap_rel"] == pytest.approx(0.01, abs=1e-12)
    assert v["per_rung"]["r1"]["field_in_band"] is True

    assert v["per_rung"]["r2"]["estimators_agree"] is False
    assert v["per_rung"]["r2"]["gap_n"] == pytest.approx(-2.0, abs=1e-12)
    assert v["per_rung"]["r2"]["field_in_band"] is False

    # Non-converged uniform blocks Fc even when commensurate converged.
    nm_uni = _make_sweep_entries([-100.0, -99.0, -101.0, -98.0, -97.5, -97.2, -97.1, -97.05, -97.0])
    r0_nc = _make_record(rung="r0", sweep_uniform=nm_uni)
    v_nc = sq.verdicts([r0_nc])
    assert v_nc["per_rung"]["r0"]["surface_converged"] is False
    assert v_nc["per_rung"]["r0"]["fc"] is None
    assert v_nc["per_rung"]["r0"]["tentative"] is True
    assert v_nc["spread"]["spread_n"] is None

    # Band boundaries at 51.68 and 57.12 N (inclusive) + rung-to-rung spread.
    lo_sweep = _make_sweep_entries(
        [-52.68, -52.5, -52.3, -52.1, -52.0, -51.9, -51.8, -51.72, -51.68],
        sampling="commensurate",
    )
    hi_sweep = _make_sweep_entries(
        [-58.12, -57.9, -57.7, -57.5, -57.4, -57.3, -57.2, -57.15, -57.12],
        sampling="commensurate",
    )
    v_band = sq.verdicts(
        [
            _make_record(
                rung="r0",
                sweep_uniform=_make_sweep_entries(
                    [-52.68, -52.5, -52.3, -52.1, -52.0, -51.9, -51.8, -51.72, -51.68]
                ),
                sweep_commensurate=lo_sweep,
            ),
            _make_record(
                rung="r1",
                sweep_uniform=_make_sweep_entries(
                    [-58.12, -57.9, -57.7, -57.5, -57.4, -57.3, -57.2, -57.15, -57.12]
                ),
                sweep_commensurate=hi_sweep,
            ),
        ]
    )
    assert v_band["per_rung"]["r0"]["in_gate_band"] is True
    assert v_band["per_rung"]["r1"]["in_gate_band"] is True
    assert v_band["spread"]["spread_n"] == pytest.approx(57.12 - 51.68, abs=1e-12)
    assert v_band["spread"]["spread_rel_finest"] == pytest.approx(
        (57.12 - 51.68) / 57.12, rel=1e-12
    )


# ------------------------------------------------ 7. mesh pins & r3 rejected


def test_mesh_identity_pins_r0_r1_r2_and_r3_rejected(tmp_path: Path) -> None:
    """validate_stress_case pins r0/r1/r2 meshes and rejects r3 and unknown rungs."""
    shipped_dict = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    shipped_copy = copy.deepcopy(shipped_dict)

    for bad_rung in ("r3", "r9"):
        with pytest.raises(ValueError, match="unknown rung"):
            sq.build_stress_variant_dict(bad_rung, shipped_dict)
        with pytest.raises(ValueError, match="unknown rung"):
            sq.validate_stress_case(bad_rung, shipped_dict)

    expected = {
        "r0": (68850, 74060, {"x": 46, "y": 35, "z": 46}, 9750, 1),
        "r1": (99640, 106272, {"x": 54, "y": 41, "z": 48}, 13250, 3),
        "r2": (147392, 156000, {"x": 65, "y": 48, "z": 50}, 17750, 5),
    }
    for rung, (elems, nodes, axes, c_cells, layers) in expected.items():
        variant = sq.build_stress_variant_dict(rung, shipped_dict)
        assert shipped_dict == shipped_copy
        p = tmp_path / f"{rung}.json"
        p.write_text(json.dumps(variant, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        info = sq.validate_stress_case(rung, p)
        assert info["gauge"] == "lagrange"
        mi = info["mesh_identity"]
        assert mi["elements"] == elems
        assert mi["nodes"] == nodes
        assert mi["axis_line_counts"] == axes
        assert mi["coil_cells"] == c_cells
        assert mi["clearance_layers"] == layers
        assert mi["coil_volume_m3"] == pytest.approx(3.964464e-4, rel=1e-12)
        assert mi["cell_size_min"] == pytest.approx(0.0001, abs=1e-9)
        assert mi["cell_size_max"] == pytest.approx(0.145, abs=1e-9)


# ------------------------------------------------ 8. SIF purity & example refusal


def test_sif_transform_purity_and_example_refusal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lagrange SIF keeps required markers and write/build refuse examples/ paths."""
    val = sq.validate_stress_case("r0", sq.build_stress_variant_dict("r0"))
    variant_case: Case = val["case"]
    with tempfile.TemporaryDirectory() as tmp:
        _mi, real_sif, _kind = val["engine"]._prepare_assembly(variant_case, Path(tmp) / "mesh")
    transformed = gl.gauge_sif("r0", real_sif)
    assert gl.validate_gauge_sif(transformed)["has_lagrange_gauge"] is True
    assert "Use Lagrange Gauge = Logical True" in transformed
    assert "Use Tree Gauge = Logical False" in transformed
    assert "Use Piola Transform = Logical False" in transformed
    assert "Body Force" not in transformed

    in_examples = SHIPPED_PATH.parent / "should-not-exist-r17.json"
    with pytest.raises(ValueError, match="shipped example"):
        sq.write_stress_case(rung="r0", out_path=SHIPPED_PATH)
    with pytest.raises(ValueError, match="example directory"):
        sq.write_stress_case(rung="r0", out_path=in_examples)
    assert sq.main(["build", "--tag", "r0", "--out", str(in_examples)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    assert not in_examples.exists()

    fresh = _synthetic_assembly_sif()
    assert "Use Tree Gauge = Logical True" in fresh
    assert "Use Lagrange Gauge = Logical False" in fresh
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT


# ------------------------------------------------ 9. pin evaluation & drift


def test_reproducibility_pin_evaluation_and_drift() -> None:
    """r0 pins all six quantities; r1/r2 pin Fz and pole_exact_bz only."""
    ok_recs = [_make_record(rung=r) for r in sq.RUNG_ORDER]
    ev_ok = sq.pin_evaluation(ok_recs)
    assert ev_ok["overall_ok"] is True
    assert ev_ok["status"] == "PIN OK"
    assert set(ev_ok["per_rung"]["r0"]["rows"].keys()) == set(sq.PIN_TOLS.keys())
    assert set(ev_ok["per_rung"]["r1"]["rows"].keys()) == {"maxwell_force_z", "pole_exact_bz"}
    assert set(ev_ok["per_rung"]["r2"]["rows"].keys()) == {"maxwell_force_z", "pole_exact_bz"}

    # Perturbing U on r1 stays PIN OK because r1 only pins Fz and pole_exact_bz.
    r1_u_changed = _make_record(rung="r1", u_j=9.99)
    assert sq.pin_evaluation([ok_recs[0], r1_u_changed, ok_recs[2]])["overall_ok"] is True

    # Perturbing r0 Fz by 2e-3 N -> DRIFT with exact delta.
    r0_drift = _make_record(
        rung="r0", maxwell_force_z=sq.ROUND16_LAGRANGE_REF["r0"]["maxwell_force_z"] + 2e-3
    )
    ev_fz = sq.pin_evaluation([r0_drift, ok_recs[1], ok_recs[2]])
    assert ev_fz["status"] == "DRIFT"
    assert ev_fz["per_rung"]["r0"]["rows"]["maxwell_force_z"]["delta"] == pytest.approx(
        2e-3, abs=1e-12
    )

    # Perturbing r1 pole_exact_bz by 2e-5 T -> DRIFT.
    r1_drift = _make_record(
        rung="r1", pole_exact_bz=sq.ROUND16_LAGRANGE_REF["r1"]["pole_exact_bz"] - 2e-5
    )
    ev_bz = sq.pin_evaluation([ok_recs[0], r1_drift, ok_recs[2]])
    assert ev_bz["status"] == "DRIFT"
    assert ev_bz["per_rung"]["r1"]["rows"]["pole_exact_bz"]["delta"] == pytest.approx(
        -2e-5, abs=1e-12
    )

    # Missing rung -> MISSING.
    ev_miss = sq.pin_evaluation([ok_recs[0]])
    assert ev_miss["status"] == "MISSING"
    assert ev_miss["per_rung"]["r1"]["status"] == "MISSING"


# ------------------------------------------------ 10. env gate & validation order


def test_runner_env_gate_and_validation_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validation runs before env gate; unset env returns 3 without touching Docker."""
    case_path = tmp_path / "r0-case.json"
    sq.write_stress_case(rung="r0", out_path=case_path)
    out_records = tmp_path / "records.json"

    monkeypatch.delenv("MAGWAVE_TEAM20_SOLVE", raising=False)
    monkeypatch.setattr(
        sq,
        "ensure_docker_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call Docker")),
    )
    assert sq.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out
    assert not out_records.exists()

    for bad in (
        ["run", "--tag", "r0", "--case", str(SHIPPED_PATH), "--out", str(out_records)],
        ["run", "--tag", "r1", "--case", str(case_path), "--out", str(out_records)],
        [
            "run",
            "--tag",
            "r0",
            "--case",
            str(case_path),
            "--out",
            str(out_records),
            "--max-iterations",
            "0",
        ],
        [
            "run",
            "--tag",
            "r0",
            "--case",
            str(case_path),
            "--out",
            str(out_records),
            "--wall-cap-seconds",
            "0",
        ],
    ):
        assert sq.main(bad) == 1
        assert "ERROR:" in capsys.readouterr().err

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    monkeypatch.setattr(
        sq,
        "ensure_docker_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(sq.ElmerUnavailableError("no docker")),
    )
    assert sq.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out


# ------------------------------------------------ 11. ceilings


def test_runner_wall_cap_solver_failure_and_zero_field_ceilings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Timeout, DMUMPS failure, nonlinear abort, and zero-field VTU append ceiling records."""
    case_path = tmp_path / "r0-case.json"
    sq.write_stress_case(rung="r0", out_path=case_path)
    out_records = tmp_path / "records.json"

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    monkeypatch.setattr(sq, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(sq, "image_digest", lambda *_a, **_kw: "sha256:fake")

    rm_calls: list[list[str]] = []

    def _fake_timeout(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["docker", "rm", "-f"]:
            rm_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(cmd, 5.0)

    monkeypatch.setattr(sq.subprocess, "run", _fake_timeout)
    assert sq.run_rung(rung="r0", out_path=out_records, case_path=case_path, wall_cap_s=5.0) == 0
    assert len(rm_calls) == 1
    assert rm_calls[0][3].startswith("magwave-round17-r0-")
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert recs[-1]["ceiling_reason"] == "wall_cap_5s"
    assert recs[-1]["converged"] is False
    assert recs[-1]["sweep_uniform"] is None
    assert recs[-1]["vtu_path"] is None
    capsys.readouterr()

    def _fake_mumps(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(_DMUMPS_LOG_SNIPPET, encoding="utf-8")
        (wd / "result.vtu").write_bytes(b"stub")
        return subprocess.CompletedProcess(cmd, 0, stdout="SOLVED_RC=0\n", stderr="")

    monkeypatch.setattr(sq.subprocess, "run", _fake_mumps)
    assert sq.run_rung(rung="r0", out_path=out_records, case_path=case_path) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert "linear_solver_failed" in recs[-1]["ceiling_reason"]
    assert recs[-1]["converged"] is False

    def _fake_nl_abort(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(
            "ERROR:: ComputeChange: Nonlinear iteration did not converge\n", encoding="utf-8"
        )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(sq.subprocess, "run", _fake_nl_abort)
    assert sq.run_rung(rung="r0", out_path=out_records, case_path=case_path) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert recs[-1]["ceiling_reason"] == "nonlinear_not_converged"

    def _fake_zero_vtu(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(
            "MAIN: ElmerSolver finite element software, version: 9.0\n", encoding="utf-8"
        )
        (wd / "result.vtu").write_bytes(b"stub")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    zeros = np.zeros((4, 3), dtype=float)
    monkeypatch.setattr(sq.subprocess, "run", _fake_zero_vtu)
    monkeypatch.setattr(
        sq,
        "read_nodal_vectors",
        lambda _p: (
            zeros,
            {
                "magnetic flux density": zeros,
                "magnetic field strength": zeros,
                "nodal force": zeros,
            },
        ),
    )
    assert sq.run_rung(rung="r0", out_path=out_records, case_path=case_path) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert recs[-1]["ceiling_reason"] == "zero_field_solution"
    assert recs[-1]["converged"] is False


# ------------------------------------------------ 12. successful run path


def test_runner_success_writes_sweeps_vtu_and_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful r0 and r1 runs copy the VTU, save 9x2 sweeps, and populate rung pins."""
    out_records = tmp_path / "records.json"
    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    monkeypatch.setattr(sq, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(sq, "image_digest", lambda *_a, **_kw: "sha256:fake")

    vtu_bytes = b"synthetic-vtu-payload"

    def _fake_solve(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        assert "--name" in cmd
        assert "Use Lagrange Gauge = Logical True" in (wd / "case.sif").read_text(encoding="utf-8")
        (wd / "solve.log").write_text(
            "MAIN: ElmerSolver finite element software, version: 9.0\n"
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 1.0E-04 3.78E-06 ) :: mgdyn\n",
            encoding="utf-8",
        )
        (wd / "result.vtu").write_bytes(vtu_bytes)
        return subprocess.CompletedProcess(cmd, 0, stdout="SOLVED_RC=0\n", stderr="")

    zeros = np.zeros((1, 3), dtype=float)
    b_nonzero = np.array([[0.0, 0.0, -1.75]], dtype=float)
    monkeypatch.setattr(sq.subprocess, "run", _fake_solve)
    monkeypatch.setattr(
        sq,
        "read_nodal_vectors",
        lambda _p: (
            zeros,
            {
                "magnetic flux density": b_nonzero,
                "magnetic field strength": zeros,
                "nodal force": zeros,
            },
        ),
    )
    monkeypatch.setattr(sq.cc, "cell_field_from_vtu", lambda *_a, **_kw: np.zeros((1, 1, 1, 3)))
    monkeypatch.setattr(
        sq.cc,
        "cell_face_flux_divergence",
        lambda *_a, **_kw: {
            "max_abs_div_a_per_m3": 0.0,
            "source_l1_a": 0.0,
            "net_source_a": 0.0,
            "max_abs_cell_flux_a": 0.0,
            "face_jump_l1_a": 0.0,
        },
    )
    monkeypatch.setattr(
        sq.cc,
        "mid_arm_cut_currents",
        lambda *_a, **_kw: {
            "top_a": 3000.0,
            "bottom_a": -3000.0,
            "right_a": -3000.0,
            "left_a": 3000.0,
            "loop_current_a": 3000.0,
        },
    )
    monkeypatch.setattr(sq.cc, "compute_yoke_mean_bz_metrics", lambda *_a, **_kw: (0.39, 0.39, 0.0))
    monkeypatch.setattr(
        sq.cl, "evaluate_probes", lambda *_a, **_kw: {"probe_p1_bz": -0.84, "probe_p2_bz": -0.63}
    )
    monkeypatch.setattr(sq.round4, "parse_reduced_force", lambda *_a, **_kw: (0.0, 0.0, -97.0))
    monkeypatch.setattr(sq.round4, "sum_nodal_force_over_box", lambda *_a, **_kw: (0.0, 0.0, -97.0))

    for rung in ("r0", "r1"):
        ref = sq.ROUND16_LAGRANGE_REF[rung]
        case_path = tmp_path / f"{rung}-case.json"
        sq.write_stress_case(rung=rung, out_path=case_path)
        u_sweep = _make_sweep_entries(
            [ref["maxwell_force_z"], -80.0, -80.5, -82.0, -84.0, -87.0, -88.0, -88.2, -88.3],
            sampling="uniform",
        )
        c_sweep = _make_sweep_entries(
            [-95.0, -95.5, -96.0, -96.2, -96.4, -96.6, -96.8, -96.9, -97.0],
            sampling="commensurate",
        )
        monkeypatch.setattr(
            sq, "evaluate_stress_sweep", lambda *_a, _u=u_sweep, _c=c_sweep, **_kw: (_u, _c)
        )
        monkeypatch.setattr(
            sq.cc,
            "compute_pole_field_metrics",
            lambda *_a, _r=ref, **_kw: {
                "pole_exact_bz": _r["pole_exact_bz"],
                "pole_mean_bz": _r["pole_exact_bz"],
                "pole_mean_bz_refined": _r["pole_exact_bz"],
            },
        )
        monkeypatch.setattr(
            sq.cc,
            "symmetry_diagnostic",
            lambda *_a, _r=ref, **_kw: {
                "paired_nodes": 10,
                "mean_abs_bx_plus_mirror_t": _r["symmetry_mean_abs_bx_plus_mirror_t"],
                "max_abs_bx_plus_mirror_t": 1e-12,
                "round13_paired_nodes": 10,
                "round13_mean_abs_bx_plus_mirror_t": 1e-14,
                "round13_max_abs_bx_plus_mirror_t": 1e-12,
                "steel_node_count": 5,
                "steel_node_mean_b": 1.0,
            },
        )
        monkeypatch.setattr(
            sq.round13,
            "dipole_moment",
            lambda *_a, _r=ref, **_kw: {
                "m": [_r["m_x"], 0.0, -3.0],
                "m_coil": [0.0, 0.0, -1.0],
                "m_steel": [0.0, 0.0, -2.0],
            },
        )
        monkeypatch.setattr(
            sq.round5,
            "parse_energy_values",
            lambda *_a, _r=ref, **_kw: (
                0.0,
                _r["magnetic_field_energy_j"],
                _r["magnetic_coenergy_j"],
            ),
        )
        assert sq.run_rung(rung=rung, out_path=out_records, case_path=case_path) == 0

    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert len(recs) == 2
    r0_rec, r1_rec = recs[0], recs[1]
    assert len(r0_rec["sweep_uniform"]) == 9
    assert len(r0_rec["sweep_commensurate"]) == 9
    assert r0_rec["quadrature_sweep"] == r0_rec["sweep_uniform"]
    assert r0_rec["vtu_sha256"] == hashlib.sha256(vtu_bytes).hexdigest()
    assert (tmp_path / "r0.vtu").read_bytes() == vtu_bytes
    assert r0_rec["sweep_wall_time_s"] >= 0.0
    assert r0_rec["cost_note"] == sq.COST_NOTE
    for _rk, delta_key, _u, _f in sq._PIN_SPEC:
        assert r0_rec[delta_key] == pytest.approx(0.0, abs=1e-15)

    assert r1_rec["pin_fz_delta_n"] == pytest.approx(0.0, abs=1e-15)
    assert r1_rec["pin_pole_exact_bz_delta_t"] == pytest.approx(0.0, abs=1e-15)
    for k in ("pin_u_delta_j", "pin_wp_delta_j", "pin_mx_delta_a_m2", "pin_sym_mean_delta_t"):
        assert r1_rec[k] is None


# ------------------------------------------------ 13. formatter & ceiling


def test_format_record_block_full_and_ceiling() -> None:
    """format_record_block prints title, 9x2 sweep lines, pins, VTU info, and n/a ceilings."""
    full = sq.format_record_block(_make_record(rung="r0"))
    for token in (
        "=== TEAM 20 Round-17 Stress Quadrature [r0] (lagrange, Piola = False) ===",
        "sweep_uniform",
        "sweep_commensurate",
        "(257, 129)",
        "z:257x129, x:129x933, y:257x897",
        "max_spacing=",
        "pin_fz_delta_n",
        "PIN OK",
        "vtu_path",
        "vtu_sha256",
        "sweep_wall_time_s",
    ):
        assert token in full

    ceiling = sq.format_record_block(
        {
            "study": sq.STUDY,
            "tag": "r2",
            "gauge": "lagrange",
            "piola": False,
            "converged": False,
            "wall_cap_s": 5400.0,
            "ceiling_reason": "wall_cap_5400s",
            **sq._ceiling_null_fields(),
        }
    )
    assert "CEILING (wall_cap_5400s)" in ceiling
    assert "vtu_path                 : n/a" in ceiling


# ------------------------------------------------ 14. analyse full/partial/empty


def test_analyse_output_full_partial_and_empty() -> None:
    """analyse prints all eight headers and handles partial/empty records cleanly."""
    recs = [_make_record(rung=r) for r in sq.RUNG_ORDER]
    out = sq.analyse(recs)
    for header in (
        "## TEAM 20 round-17 stress-surface quadrature (Lagrange gauge, Piola = False)",
        "### Reproducibility pin (round-16 Lagrange records)",
        "### Uniform face-grid quadrature per rung",
        "### Commensurate per-face sampling per rung",
        "### Convergence arithmetic and verdicts",
        "### Nodal-force comparison",
        "### Fc vs 54.4 N and rung-to-rung spread",
        "### Field gate reading",
        sq.PREDECLARED_RULE_TEXT,
    ):
        assert header in out

    partial = sq.analyse([_make_record(rung="r1")])
    assert "MISSING RUNG: r0" in partial
    assert "MISSING RUNG: r2" in partial
    empty = sq.analyse([])
    assert "MISSING RUNG: r0" in empty
    with pytest.raises(ValueError):
        sq.analyse("not-a-list")  # type: ignore[arg-type]


# ------------------------------------------------ 15. CLI paths & errors


def test_cli_paths_and_errors(tmp_path: Path) -> None:
    """CLI help, arg checks, build output, and analyse error paths exit as specified."""
    tool = str(TOOLS_DIR / "team20_stress_quadrature.py")
    for args in (["--help"], ["build", "--help"], ["run", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args}: {proc.stderr}"

    for args in (["build"], ["run"], ["analyse"], ["build", "--tag", "r3"], ["run", "--tag", "r3"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 2, f"{args}: {proc.returncode}"

    for label, content in (
        ("missing", None),
        ("bad", "{not json"),
        ("nonlist", "{}"),
        ("empty", "[]"),
        ("wrong", json.dumps([{"study": "other", "tag": "r0"}])),
    ):
        p = tmp_path / f"{label}.json"
        if content is not None:
            p.write_text(content, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, tool, "analyse", "--records", str(p)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1, label
        assert "ERROR:" in proc.stderr, label

    built = tmp_path / "r0-built.json"
    proc_build = subprocess.run(
        [sys.executable, tool, "build", "--tag", "r0", "--out", str(built)],
        capture_output=True,
        text=True,
    )
    assert proc_build.returncode == 0, proc_build.stderr
    assert "commensurate_map" in proc_build.stdout
    assert "768078" in proc_build.stdout

    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps([_make_record(rung="r0")]), encoding="utf-8")
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(valid)],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0
    assert "## TEAM 20 round-17 stress-surface quadrature" in proc_ok.stdout


# ------------------------------------------------ 16. shipped guard


def test_shipped_example_bytes_unchanged() -> None:
    """Shipped TEAM 20 example JSON remains byte-identical."""
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT
