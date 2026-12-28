"""Fast no-Docker unit tests for the TEAM 20 round-16 gauge-ladder tool."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case
from magwave.engines.elmer.deck import assembly_sif

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_current_ladder as cl  # noqa: E402
import team20_gauge_ladder as gl  # noqa: E402

SHIPPED_PATH = gl.TEAM20_CASE_PATH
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


def _make_sweep(values: dict[tuple[int, int], float]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for (n0, n1), fz in sorted(values.items(), key=lambda item: (item[0][0] * item[0][1], item[0])):
        entries.append(
            {
                "samples": [n0, n1],
                "force_z": fz,
                "force_n": [0.0, 0.0, fz],
                "force_refined_z": fz + 0.1,
                "quadrature_rel_delta": 0.005,
                "force_faces": {
                    "z_min": fz - 1.0,
                    "z_max": 0.2,
                    "x_min": 0.5,
                    "x_max": 0.5,
                    "y_min": -0.1,
                    "y_max": -0.1,
                },
                "force_face_in_steel": dict.fromkeys(
                    ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max"), False
                ),
            }
        )
    return entries


def _make_record(
    *,
    rung: str = "r0",
    maxwell_force_z: float = -82.41777916693293,
    pole_exact_bz: float = -1.768113336133054,
    u_j: float = 0.4752628,
    wp_j: float = 1.147218,
    p1_bz: float | None = -0.84,
    p2_bz: float | None = -0.63,
    loop_current_a: float | None = 3000.0,
    sym_mean: float = 1.2749028437724169e-14,
    sym_max: float = 1.0e-12,
    m_x: float = 2.1714878159495576e-13,
    sweep: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    spec = gl.LADDER_RUNGS[rung]
    pe = gl.probe_evaluation(p1_bz, p2_bz)
    if sweep is None:
        if rung == "r0":
            sweep = _make_sweep(
                {
                    (9, 5): maxwell_force_z,
                    (13, 7): maxwell_force_z + 1.0,
                    (17, 9): maxwell_force_z + 1.5,
                    (21, 11): maxwell_force_z + 1.8,
                    (25, 13): maxwell_force_z + 2.0,
                    (33, 17): maxwell_force_z + 2.1,
                    (65, 33): maxwell_force_z + 2.15,
                }
            )
        else:
            sweep = _make_sweep(
                {
                    (9, 5): maxwell_force_z,
                    (17, 9): maxwell_force_z + 0.5,
                    (33, 17): maxwell_force_z + 0.7,
                    (65, 33): maxwell_force_z + 0.75,
                }
            )
    pin_deltas = gl._pin_delta_fields(
        rung,
        maxwell_force_z=maxwell_force_z,
        pole_exact_bz=pole_exact_bz,
        magnetic_field_energy_j=u_j,
        magnetic_coenergy_j=wp_j,
        m_x=m_x,
        sym_mean_t=sym_mean,
    )
    return {
        "study": gl.STUDY,
        "kind": "team20",
        "tag": rung,
        "rung": rung,
        "side_cell_mm": spec["side_cell_mm"],
        "gap_layers": spec["gap_layers"],
        "clearance_layers": spec["clearance_layers"],
        "elements": spec["elements"],
        "nodes": spec["nodes"],
        "axis_line_counts": dict(spec["axis_line_counts"]),
        "coil_cells": spec["coil_cells"],
        "coil_volume_m3": gl.SHIPPED_COIL_VOLUME_M3,
        "cell_size_min": spec["cell_size_min"],
        "cell_size_max": spec["cell_size_max"],
        "pole_element_size": list(spec["pole_element_size"]),
        "iterations": 7,
        "max_iterations": 40,
        "final_relative_residual": 3.7833236e-06,
        "relc_history": [0.5, 0.05, 3.7833236e-06],
        "converged": True,
        "returncode": 0,
        "wall_time_s": 596.6,
        "wall_cap_s": gl.DEFAULT_WALL_CAP_S,
        "ceiling_reason": None,
        "gauge": gl.GAUGE,
        "piola": gl.PIOLA,
        "boundary_form": "dirichlet",
        "mechanism": "coil",
        "excitation_at": 3000.0,
        "pole_exact_bz": pole_exact_bz,
        "pole_mean_bz": pole_exact_bz,
        "pole_mean_bz_refined": pole_exact_bz - 1e-4,
        "yoke_mean_bz": 0.3974,
        "probe_p1_bz": pe["p1"]["value"],
        "probe_p2_bz": pe["p2"]["value"],
        "probe_p1_bz_magnitude": pe["p1"]["magnitude"],
        "probe_p2_bz_magnitude": pe["p2"]["magnitude"],
        "probe_p1_rel_error": pe["p1"]["rel_error"],
        "probe_p2_rel_error": pe["p2"]["rel_error"],
        "probe_p1_signed_deviation": pe["p1"]["signed_deviation"],
        "probe_p2_signed_deviation": pe["p2"]["signed_deviation"],
        "probe_p1_rel_signed_deviation": pe["p1"]["rel_signed_deviation"],
        "probe_p2_rel_signed_deviation": pe["p2"]["rel_signed_deviation"],
        "probe_p1_raw_signed_deviation": pe["p1"]["raw_signed_deviation"],
        "probe_p2_raw_signed_deviation": pe["p2"]["raw_signed_deviation"],
        "probe_p1_raw_rel_signed_deviation": pe["p1"]["raw_rel_signed_deviation"],
        "probe_p2_raw_rel_signed_deviation": pe["p2"]["raw_rel_signed_deviation"],
        "quadrature_sweep": sweep,
        "maxwell_force_n": [0.0, 0.0, maxwell_force_z],
        "maxwell_force_z": maxwell_force_z,
        "maxwell_force_refined_z": maxwell_force_z + 0.5,
        "maxwell_quadrature_rel_delta": 0.01,
        "maxwell_force_faces": sweep[0]["force_faces"],
        "maxwell_force_face_in_steel": sweep[0]["force_face_in_steel"],
        "elmer_nodal_force_z": -97.3524,
        "magnetic_field_energy_j": u_j,
        "magnetic_coenergy_j": wp_j,
        "electric_field_energy_j": 0.0,
        "m": [m_x, 0.001914, -3.0958],
        "m_x": m_x,
        "m_y": 0.001914,
        "m_z": -3.0958,
        "symmetry_paired_nodes": spec["nodes"],
        "symmetry_mean_abs_bx_plus_mirror_t": sym_mean,
        "symmetry_max_abs_bx_plus_mirror_t": sym_max,
        "mid_arm_cut_currents": {
            "top_a": loop_current_a,
            "bottom_a": -loop_current_a if loop_current_a is not None else None,
            "right_a": -loop_current_a if loop_current_a is not None else None,
            "left_a": loop_current_a,
            "loop_current_a": loop_current_a,
        },
        "loop_current_a": loop_current_a,
        "div_max_abs_a_per_m3": 2.435722e8,
        "div_source_l1_a": 6409.05,
        "div_net_source_a": 3.375e-14,
        "div_max_abs_cell_flux_a": 7.906,
        "div_face_jump_l1_a": 37727.111,
        **pin_deltas,
        "image_digest": "sha256:fake",
        "solver_version": "Elmer 9.0",
    }


# ------------------------------------------------ 1. composition & mesh pins


def test_gauge_ladder_composition_and_mesh_identity_pins(tmp_path: Path) -> None:
    """All four rungs match pinned mesh counts, layers, pole sizes, and preserved probes."""
    shipped_dict = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    shipped_copy = copy.deepcopy(shipped_dict)

    assert gl.layer_overrides_for_rung("r0") == ()
    assert gl.layer_overrides_for_rung("r1") == ((2, 0.025, 0.0266, 3),)
    assert gl.layer_overrides_for_rung("r2") == ((2, 0.025, 0.0266, 5),)
    assert gl.layer_overrides_for_rung("r3") == ((2, 0.025, 0.0266, 7),)

    with pytest.raises(ValueError, match="unknown rung"):
        gl.layer_overrides_for_rung("r9")
    with pytest.raises(ValueError, match="unknown rung"):
        gl.build_gauge_variant_dict("r9", shipped_dict)

    expected = {
        "r0": (68850, 74060, {"x": 46, "y": 35, "z": 46}, 9750, 1, [0.003, 0.0025, 0.006]),
        "r1": (99640, 106272, {"x": 54, "y": 41, "z": 48}, 13250, 3, [0.00175, 0.00175, 0.006]),
        "r2": (
            147392,
            156000,
            {"x": 65, "y": 48, "z": 50},
            17750,
            5,
            [1.1666666666666667 / 1000.0, 1.1666666666666667 / 1000.0, 0.006],
        ),
        "r3": (
            235467,
            247312,
            {"x": 82, "y": 58, "z": 52},
            24500,
            7,
            [0.7777777777777778 / 1000.0, 0.7777777777777778 / 1000.0, 0.006],
        ),
    }

    for rung, (elems, nodes, axes, c_cells, layers, pole_es) in expected.items():
        variant = gl.build_gauge_variant_dict(rung, shipped_dict)
        assert shipped_dict == shipped_copy
        assert variant["assembly"]["outer_box"] == shipped_dict["assembly"]["outer_box"]
        assert variant["probes"] == shipped_dict["probes"]
        out_case = tmp_path / f"{rung}.json"
        out_case.write_text(json.dumps(variant, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        val = gl.validate_gauge_case(rung, out_case)
        assert val["gauge"] == "lagrange"
        mi = val["mesh_identity"]
        assert mi["elements"] == elems
        assert mi["nodes"] == nodes
        assert mi["axis_line_counts"] == axes
        assert mi["coil_cells"] == c_cells
        assert mi["clearance_layers"] == layers
        assert mi["cell_size_min"] == pytest.approx(0.0001, abs=1e-9)
        assert mi["cell_size_max"] == pytest.approx(0.145, abs=1e-9)
        assert mi["coil_volume_m3"] == pytest.approx(3.964464e-4, rel=1e-12)
        assert mi["pole_element_size"] == pytest.approx(pole_es, abs=1e-12)


# ------------------------------------------------ 2. variant guards & refusals


def test_variant_guards_and_example_path_refusals(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Merged coil guard holds and write/build/run refuse paths inside examples/."""
    shipped_dict = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    variant = gl.build_gauge_variant_dict("r0")
    assert cl.boxfamily.diff_paths(shipped_dict, variant) == [("assembly", "regions")]
    coils = [r for r in variant["assembly"]["regions"] if r["role"] == "coil"]
    assert len(coils) == 1
    assert coils[0]["name"] == "coil"
    assert len(coils[0]["boxes"]) == 4
    assert coils[0]["element_size"] == [0.004, 0.004, 0.004]
    assert coils[0]["current_density"] == [0.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="shipped example"):
        gl.write_gauge_case(rung="r0", out_path=SHIPPED_PATH)
    in_examples = SHIPPED_PATH.parent / "should-not-exist-r16.json"
    with pytest.raises(ValueError, match="example directory"):
        gl.write_gauge_case(rung="r0", out_path=in_examples)
    assert not in_examples.exists()

    assert gl.main(["build", "--tag", "r0", "--out", str(SHIPPED_PATH)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    assert gl.main(["build", "--tag", "r0", "--out", str(in_examples)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    assert not in_examples.exists()

    out_records = tmp_path / "records.json"
    assert (
        gl.main(["run", "--tag", "r0", "--case", str(SHIPPED_PATH), "--out", str(out_records)]) == 1
    )
    assert "ERROR:" in capsys.readouterr().err
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT


# ------------------------------------------------ 3. Lagrange SIF transform


def test_lagrange_deck_transform_purity_and_validation() -> None:
    """gauge_sif produces a valid Lagrange/Piola-False CoilSolver deck and rejects bad decks."""
    base = _synthetic_assembly_sif()
    base_snapshot = str(base)
    out1 = gl.gauge_sif("r0", base)
    out2 = gl.gauge_sif("r3", base)
    assert base == base_snapshot
    assert out1 == out2

    for marker in (
        "Solver 4",
        'Procedure = "CoilSolver" "CoilSolver"',
        "Desired Coil Current = Real 3000.0",
        "Coil Closed = Logical True",
        "Coil Normal(3) = Real 0.0 0.0 1.0",
        "Normalize Coil Current = Logical False",
        "Calculate Coil Current = Logical True",
        "Calculate Elemental Fields = Logical True",
        "Use Elemental CoilCurrent = Logical True",
        'Name = "coil"\n  Equation = 2',
        "Equation 2\n  Active Solvers(4) = 1 2 3 4\nEnd",
        "Fix Input Current Density = Logical false",
        "Use Tree Gauge = Logical False",
        "Use Lagrange Gauge = Logical True",
        "Use Piola Transform = Logical False",
    ):
        assert marker in out1
    for forbidden in (
        "Use Tree Gauge = Logical True",
        "Use Lagrange Gauge = Logical False",
        "Use Piola Transform = Logical True",
        "Piola = Logical True",
        "Body Force",
    ):
        assert forbidden not in out1

    summary = gl.validate_gauge_sif(out1)
    assert summary == {
        "has_coil_solver": True,
        "has_equation_2": True,
        "has_elemental_coilcurrent": True,
        "has_lagrange_gauge": True,
        "piola_false": True,
        "body_force_removed": True,
    }

    # Verify against a real _prepare_assembly deck from validate_gauge_case.
    val = gl.validate_gauge_case("r0", gl.build_gauge_variant_dict("r0"))
    variant_case: Case = val["case"]
    with tempfile.TemporaryDirectory() as tmp:
        _mi, real_sif, _kind = val["engine"]._prepare_assembly(variant_case, Path(tmp) / "mesh")
    transformed = gl.gauge_sif("r0", real_sif)
    assert gl.validate_gauge_sif(transformed)["has_lagrange_gauge"] is True

    # Tree-gauge deck from round 15 MUST be rejected.
    tree_deck = cl.ladder_sif("r0", base)
    with pytest.raises(ValueError, match="Use Tree Gauge = Logical False"):
        gl.validate_gauge_sif(tree_deck)

    with pytest.raises(ValueError, match="Use Piola Transform = Logical False"):
        gl.validate_gauge_sif(
            out1.replace(
                "Use Piola Transform = Logical False", "Use Piola Transform = Logical True"
            )
        )
    with pytest.raises(ValueError, match="Piola = Logical True"):
        gl.validate_gauge_sif(out1 + "\n  Piola = Logical True\n")
    with pytest.raises(ValueError, match="Solver 4"):
        gl.validate_gauge_sif(out1.replace("Solver 4", "Solver 9"))
    with pytest.raises(ValueError, match="Equation 2"):
        gl.validate_gauge_sif(out1.replace("Equation 2\n  Active Solvers(4) = 1 2 3 4\nEnd", ""))
    with pytest.raises(ValueError, match="Equation = 1"):
        gl.validate_gauge_sif(
            out1.replace(
                'Name = "coil"\n  Equation = 2', 'Name = "coil"\n  Equation = 2\n  Equation = 1'
            )
        )
    with pytest.raises(ValueError, match="Body Force"):
        gl.validate_gauge_sif(out1 + "\nBody Force 1\nEnd\n")
    with pytest.raises(ValueError, match="unknown rung"):
        gl.gauge_sif("bad", base)

    # Defaults remain untouched.
    fresh = _synthetic_assembly_sif()
    assert "Fix Input Current Density = Logical false" in fresh
    assert "Use Tree Gauge = Logical True" in fresh
    assert "Use Lagrange Gauge = Logical False" in fresh
    assert "Use Piola Transform = Logical False" in fresh
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT


# ------------------------------------------------ 4. quadrature & contrast


def test_quadrature_lists_deltas_and_contrast_arithmetic() -> None:
    """Quadrature pins, round-15 tree delta, monotonicity, and tree-vs-Lagrange contrast."""
    assert gl.QUADRATURE_LIST == (
        (9, 5),
        (13, 7),
        (17, 9),
        (21, 11),
        (25, 13),
        (33, 17),
        (65, 33),
    )
    assert gl.RECORD_QUADRATURE_LIST == ((9, 5), (17, 9), (33, 17), (65, 33))

    tree_vals = [gl.ROUND15_TREE_QUADRATURE[p] for p in gl.QUADRATURE_LIST]
    tree_changes = gl.successive_relative_changes(tree_vals)
    expected_33_65 = abs(-87.9441012231171 - (-88.41466134023892)) / 88.41466134023892
    assert tree_changes[-1] == pytest.approx(expected_33_65, rel=1e-12)
    assert expected_33_65 == pytest.approx(0.005322, abs=1e-6)
    assert gl.is_monotone(tree_vals) is False

    # Contrast on r0 (round-14 Lagrange vs round-15 tree) and growing gap on r3.
    recs = [
        _make_record(
            rung="r0",
            maxwell_force_z=-82.41777916693293,
            pole_exact_bz=-1.768113336133054,
        ),
        _make_record(
            rung="r3",
            maxwell_force_z=-75.0,
            pole_exact_bz=-1.75,
        ),
    ]
    c = gl.tree_lagrange_contrast(recs)
    r0_c = c["per_rung"]["r0"]
    exp_force_rel_r0 = abs(abs(-82.41777916693293) - abs(-82.62630692883515)) / 82.62630692883515
    exp_field_rel_r0 = abs(-1.768113336133054 - (-1.7682175555482644)) / 1.7682175555482644
    assert r0_c["force_rel"] == pytest.approx(exp_force_rel_r0, rel=1e-12)
    assert r0_c["force_rel"] * 100.0 == pytest.approx(0.2524, abs=1e-4)
    assert r0_c["field_rel"] == pytest.approx(exp_field_rel_r0, rel=1e-12)
    assert r0_c["field_rel"] * 100.0 == pytest.approx(0.0059, abs=1e-4)
    assert c["force_rel_grows"] is True
    assert c["field_rel_grows"] is True

    # Quadrature settle check (1% inclusive).
    exact_1pct = _make_sweep(
        {
            (9, 5): -106.0,
            (13, 7): -105.0,
            (17, 9): -104.0,
            (21, 11): -103.0,
            (25, 13): -102.0,
            (33, 17): -101.0,
            (65, 33): -100.0,
        }
    )
    q_ok = gl.analyse_quadrature([_make_record(rung="r0", sweep=exact_1pct)])
    assert q_ok["q33_to_65_rel"] == pytest.approx(0.01, abs=1e-15)
    assert q_ok["settled"] is True
    assert q_ok["tree_q33_to_65_rel"] == pytest.approx(expected_33_65, rel=1e-12)
    assert gl.analyse_quadrature([])["present"] is False


# ------------------------------------------------ 5. Richardson & gauge cause


def test_richardson_and_gauge_cause_verdict_thresholds() -> None:
    """Gauge-cause verdict and Richardson extrapolation match exact boundary definitions."""
    p_gap_exp = math.log(2.0) / math.log(1.4)
    fext_gap_exp = -80.0 + 2.0 / (1.4**p_gap_exp - 1.0)
    disc_gap_exp = abs(fext_gap_exp - (-80.0)) / abs(fext_gap_exp)
    est_gap = gl.richardson_estimate(f2=-82.0, f3=-80.0, ratio=2.0, r_h=1.4, label="gap")
    assert est_gap["valid"] is True
    assert est_gap["p"] == pytest.approx(p_gap_exp, rel=1e-12)
    assert est_gap["fz_extrap"] == pytest.approx(fext_gap_exp, rel=1e-12)
    assert est_gap["rel_vs_measured"] == pytest.approx(
        abs(abs(fext_gap_exp) - 54.4) / 54.4, rel=1e-12
    )
    assert est_gap["disc_err"] == pytest.approx(disc_gap_exp, rel=1e-12)
    assert est_gap["gci"] == pytest.approx(1.25 * disc_gap_exp, rel=1e-12)

    est_side = gl.richardson_estimate(f2=-82.0, f3=-80.0, ratio=2.0, r_h=1.5, label="side")
    assert est_side["valid"] is True
    assert est_side["p"] == pytest.approx(math.log(2.0) / math.log(1.5), rel=1e-12)
    assert (
        gl.richardson_estimate(f2=-82.0, f3=-80.0, ratio=1.0, r_h=1.4, label="eq1")["valid"]
        is False
    )

    # Monotone with two_finest_rel == 5% exact -> tree gauge was cause.
    recs_edge = [
        _make_record(rung="r0", maxwell_force_z=-120.0),
        _make_record(rung="r1", maxwell_force_z=-112.0),
        _make_record(rung="r2", maxwell_force_z=-105.0),
        _make_record(rung="r3", maxwell_force_z=-100.0),
    ]
    v_edge = gl.verdicts(recs_edge)
    assert v_edge["gauge_cause"]["two_finest_rel"] == pytest.approx(0.05, abs=1e-15)
    assert v_edge["gauge_cause"]["cause"] is True
    assert "The tree gauge was the cause of the ladder non-convergence" in "\n".join(
        v_edge["lines"]
    )

    # Just above 5% -> not the cause.
    recs_over = [
        _make_record(rung="r0", maxwell_force_z=-120.0),
        _make_record(rung="r1", maxwell_force_z=-112.0),
        _make_record(rung="r2", maxwell_force_z=-105.01),
        _make_record(rung="r3", maxwell_force_z=-100.0),
    ]
    v_over = gl.verdicts(recs_over)
    assert v_over["gauge_cause"]["cause"] is False
    assert "The gauge is not the cause" in "\n".join(v_over["lines"])

    # ratio <= 0 -> not the cause.
    recs_neg = [
        _make_record(rung="r0", maxwell_force_z=-82.0),
        _make_record(rung="r1", maxwell_force_z=-70.0),
        _make_record(rung="r2", maxwell_force_z=-84.0),
        _make_record(rung="r3", maxwell_force_z=-83.0),
    ]
    v_neg = gl.verdicts(recs_neg)
    assert v_neg["gauge_cause"]["ratio"] is not None
    assert v_neg["gauge_cause"]["ratio"] < 0.0
    assert v_neg["gauge_cause"]["cause"] is False

    # Non-monotone overall (r0->r1 flips), ratio = 2.0 -> p_gap = log(2)/log(1.4) >= 1 -> cause True.
    recs_p_ok = [
        _make_record(rung="r0", maxwell_force_z=-100.0),
        _make_record(rung="r1", maxwell_force_z=-108.0),
        _make_record(rung="r2", maxwell_force_z=-102.0),
        _make_record(rung="r3", maxwell_force_z=-99.0),
    ]
    assert gl.verdicts(recs_p_ok)["gauge_cause"]["cause"] is True

    # Non-monotone overall (r0->r1 flips), ratio = 1.2 -> p_gap < 1 AND p_side < 1 -> cause False.
    recs_p_low = [
        _make_record(rung="r0", maxwell_force_z=-100.0),
        _make_record(rung="r1", maxwell_force_z=-104.6),
        _make_record(rung="r2", maxwell_force_z=-101.0),
        _make_record(rung="r3", maxwell_force_z=-98.0),
    ]
    v_p_low = gl.verdicts(recs_p_low)
    assert v_p_low["gauge_cause"]["ratio"] == pytest.approx(1.2, rel=1e-12)
    assert v_p_low["gauge_cause"]["est_gap"]["p"] < 1.0
    assert v_p_low["gauge_cause"]["est_side"]["p"] < 1.0
    assert v_p_low["gauge_cause"]["cause"] is False

    # F2 - F3 == 0 -> undefined ratio, cause False.
    recs_zero = [
        _make_record(rung="r0", maxwell_force_z=-90.0),
        _make_record(rung="r1", maxwell_force_z=-95.0),
        _make_record(rung="r2", maxwell_force_z=-100.0),
        _make_record(rung="r3", maxwell_force_z=-100.0),
    ]
    v_zero = gl.verdicts(recs_zero)
    assert v_zero["gauge_cause"]["ratio"] is None
    assert v_zero["gauge_cause"]["cause"] is False

    # Missing r3 -> missing_rung.
    assert gl.verdicts(recs_edge[:3])["gauge_cause"]["status"] == "missing_rung"


# ------------------------------------------------ 6. field & probe thresholds


def test_field_and_probe_thresholds() -> None:
    """Field (4.5% / 5% spread) and probe (5% magnitude bands) thresholds are inclusive."""
    for bz in (-1.82875, -1.67125):
        recs = [_make_record(rung=r, pole_exact_bz=bz) for r in gl.RUNG_ORDER]
        assert gl.verdicts(recs)["field"]["converges"] is True
    for bz in (-1.82876, -1.67124):
        recs = [_make_record(rung=r, pole_exact_bz=bz) for r in gl.RUNG_ORDER]
        assert gl.verdicts(recs)["field"]["converges"] is False

    recs_sp_ok = [
        _make_record(rung="r0", pole_exact_bz=-1.6625),
        _make_record(rung="r1", pole_exact_bz=-1.75),
        _make_record(rung="r2", pole_exact_bz=-1.75),
        _make_record(rung="r3", pole_exact_bz=-1.75),
    ]
    assert gl.verdicts(recs_sp_ok)["field"]["field_spread_about_finest"] == pytest.approx(
        0.05, abs=1e-12
    )
    assert gl.verdicts(recs_sp_ok)["field"]["converges"] is True

    recs_sp_bad = [
        _make_record(rung="r0", pole_exact_bz=-1.6624),
        _make_record(rung="r1", pole_exact_bz=-1.75),
        _make_record(rung="r2", pole_exact_bz=-1.75),
        _make_record(rung="r3", pole_exact_bz=-1.75),
    ]
    assert gl.verdicts(recs_sp_bad)["field"]["converges"] is False

    assert gl.probe_evaluation(0.798, 0.5985)["matches"] is True
    assert gl.probe_evaluation(0.882, 0.6615)["matches"] is True
    assert gl.probe_evaluation(-0.798, -0.5985)["matches"] is True
    assert gl.probe_evaluation(-0.882, -0.6615)["matches"] is True
    assert gl.probe_evaluation(0.7979, 0.63)["matches"] is False
    assert gl.probe_evaluation(0.8821, 0.63)["matches"] is False
    assert gl.probe_evaluation(0.84, 0.5984)["matches"] is False
    assert gl.probe_evaluation(0.84, 0.6616)["matches"] is False
    assert gl.probe_evaluation(None, 0.63)["matches"] is None
    assert (
        gl.verdicts([_make_record(rung="r0", p1_bz=None, p2_bz=None)])["probes"]["probes_match"]
        is None
    )


# ------------------------------------------------ 7. symmetry thresholds


def test_symmetry_verdict_thresholds() -> None:
    """Symmetry check enforces mean <= 1e-3 T and |m_x| <= 1.0 A m^2 inclusively."""
    recs_ok = [_make_record(rung=r) for r in gl.RUNG_ORDER]
    v_ok = gl.verdicts(recs_ok)
    assert v_ok["symmetry"]["symmetry_holds_all_rungs"] is True
    assert v_ok["symmetry"]["r3_symmetry_lost"] is False
    assert "gauge-specific" in "\n".join(v_ok["lines"])

    recs_edge = [
        _make_record(rung="r0"),
        _make_record(rung="r1"),
        _make_record(rung="r2"),
        _make_record(rung="r3", sym_mean=1e-3, m_x=-1.0),
    ]
    v_edge = gl.verdicts(recs_edge)
    assert v_edge["symmetry"]["symmetry_holds_all_rungs"] is True
    assert v_edge["symmetry"]["r3_symmetry_lost"] is False

    recs_lost_mean = [
        _make_record(rung="r0"),
        _make_record(rung="r1"),
        _make_record(rung="r2"),
        _make_record(rung="r3", sym_mean=1.001e-3, m_x=0.0),
    ]
    v_lost_mean = gl.verdicts(recs_lost_mean)
    assert v_lost_mean["symmetry"]["symmetry_holds_all_rungs"] is False
    assert v_lost_mean["symmetry"]["r3_symmetry_lost"] is True
    assert "symmetry loss is not the gauge" in "\n".join(v_lost_mean["lines"])

    recs_lost_mx = [
        _make_record(rung="r0"),
        _make_record(rung="r1"),
        _make_record(rung="r2"),
        _make_record(rung="r3", sym_mean=1e-14, m_x=-1.01),
    ]
    v_lost_mx = gl.verdicts(recs_lost_mx)
    assert v_lost_mx["symmetry"]["symmetry_holds_all_rungs"] is False
    assert v_lost_mx["symmetry"]["r3_symmetry_lost"] is True
    assert "symmetry loss is not the gauge" in "\n".join(v_lost_mx["lines"])


# ------------------------------------------------ 8. reproducibility pin


def test_reproducibility_pin_evaluation_and_drift() -> None:
    """pin_evaluation checks all six round-14 B0 Lagrange deltas and flags DRIFT cleanly."""
    ref = gl.ROUND14_B0_LAGRANGE_REF
    rec_ok = _make_record(
        rung="r0",
        maxwell_force_z=float(ref["maxwell_force_z"]) + 5e-4,
        pole_exact_bz=float(ref["pole_exact_bz"]) - 5e-6,
        u_j=float(ref["magnetic_field_energy_j"]) + 9e-6,
        wp_j=float(ref["magnetic_coenergy_j"]) - 9e-6,
        m_x=float(ref["m_x"]) + 9e-10,
        sym_mean=float(ref["symmetry_mean_abs_bx_plus_mirror_t"]) + 5e-10,
    )
    ev_ok = gl.pin_evaluation(rec_ok)
    assert ev_ok["overall_ok"] is True
    assert ev_ok["status"] == "PIN OK"
    assert ev_ok["maxwell_force_z"]["delta"] == pytest.approx(5e-4, abs=1e-12)
    assert "PIN OK" in "\n".join(ev_ok["lines"])
    assert "DRIFT" not in "\n".join(ev_ok["lines"])

    rec_drift = _make_record(
        rung="r0",
        maxwell_force_z=float(ref["maxwell_force_z"]) + 2e-3,
    )
    ev_drift = gl.pin_evaluation(rec_drift)
    assert ev_drift["overall_ok"] is False
    assert ev_drift["status"] == "DRIFT"
    assert ev_drift["maxwell_force_z"]["ok"] is False
    assert ev_drift["maxwell_force_z"]["delta"] == pytest.approx(2e-3, abs=1e-12)
    assert "DRIFT" in "\n".join(ev_drift["lines"])

    block = gl.format_record_block(rec_drift)
    assert "pin_fz_delta_n" in block
    assert "DRIFT" in block
    assert "PIN OK" in block

    r1_deltas = gl._pin_delta_fields(
        "r1",
        maxwell_force_z=-80.0,
        pole_exact_bz=-1.75,
        magnetic_field_energy_j=0.5,
        magnetic_coenergy_j=1.1,
        m_x=0.0,
        sym_mean_t=0.0,
    )
    assert all(v is None for v in r1_deltas.values())


# ------------------------------------------------ 9. loop current & divergence


def test_loop_current_and_divergence_checks() -> None:
    """Loop current passes within 3000 +/- 1e-3 A inclusive and fails outside."""
    assert gl.check_loop_current(3000.0)["passed"] is True
    assert gl.check_loop_current(3000.001)["passed"] is True
    assert gl.check_loop_current(2999.999)["passed"] is True
    assert gl.check_loop_current(3000.01)["passed"] is False
    assert gl.check_loop_current(2742.9)["passed"] is False
    assert gl.check_loop_current(None)["passed"] is False

    out = gl.analyse([_make_record(rung="r0", loop_current_a=2742.9)])
    assert "FAIL" in out
    assert "2742.9" in out
    assert "2.436e+08" in out or "2.435722" in out


# ------------------------------------------------ 10. formatter & ceiling


def test_format_record_block_and_ceiling_record() -> None:
    """format_record_block prints the round-16 title, all sections, and ceiling reasons."""
    full = gl.format_record_block(_make_record(rung="r0"))
    for token in (
        "=== TEAM 20 Round-16 Gauge Ladder [r0] (lagrange, Piola = False) ===",
        "gauge / piola            : lagrange / False",
        "wall_cap_s / ceiling",
        "probe P1",
        "probe P2",
        "maxwell_force_faces",
        "quadrature_sweep",
        "dipole_moment m",
        "symmetry",
        "loop_current_a",
        "divergence",
        "r0 pin vs round-14 lagr",
        "pin_fz_delta_n",
        "pin_sym_mean_delta_t",
    ):
        assert token in full

    ceiling = gl.format_record_block(
        {
            "study": gl.STUDY,
            "tag": "r3",
            "gauge": "lagrange",
            "piola": False,
            "converged": False,
            "wall_cap_s": 5400.0,
            "ceiling_reason": "wall_cap_5400s",
        }
    )
    assert "=== TEAM 20 Round-16 Gauge Ladder [r3] (lagrange, Piola = False) ===" in ceiling
    assert "CEILING (wall_cap_5400s)" in ceiling
    assert "n/a" in ceiling

    solver_reason = (
        "linear_solver_failed: ** ERROR RETURN ** FROM DMUMPS INFO(1)= -13 (INFO(2)= -4211)"
    )
    solver_ceiling = gl.format_record_block(
        {
            "study": gl.STUDY,
            "tag": "r3",
            "gauge": "lagrange",
            "piola": False,
            "converged": False,
            "iterations": 1,
            "final_relative_residual": None,
            "wall_cap_s": 5400.0,
            "ceiling_reason": solver_reason,
            **gl._ceiling_null_fields(),
        }
    )
    assert f"CEILING ({solver_reason})" in solver_ceiling
    assert "converged=False" in solver_ceiling
    assert "residual=n/a" in solver_ceiling
    assert "pole_exact_bz            : n/a" in solver_ceiling
    assert "Fz=n/a N" in solver_ceiling
    assert "loop_current_a           : n/a A [n/a]" in solver_ceiling


# ------------------------------------------------ 11. analyse full & partial


def test_analyse_output_full_and_partial() -> None:
    """analyse prints all six headers, tables, contrast, pin, and verdicts."""
    recs_pass = [
        _make_record(
            rung="r0", maxwell_force_z=-86.0, pole_exact_bz=-1.76, p1_bz=-0.84, p2_bz=-0.63
        ),
        _make_record(
            rung="r1", maxwell_force_z=-83.0, pole_exact_bz=-1.755, p1_bz=-0.84, p2_bz=-0.63
        ),
        _make_record(
            rung="r2", maxwell_force_z=-81.0, pole_exact_bz=-1.752, p1_bz=-0.84, p2_bz=-0.63
        ),
        _make_record(
            rung="r3", maxwell_force_z=-80.0, pole_exact_bz=-1.75, p1_bz=-0.84, p2_bz=-0.63
        ),
    ]
    out_pass = gl.analyse(recs_pass)
    for token in (
        "## TEAM 20 round-16 gauge ladder (Lagrange gauge, Piola = False)",
        "### Stage 1 reproducibility pin (r0 vs round-14 Lagrange record)",
        "### Stage 1 face quadrature (Lagrange vs round-15 tree)",
        "### Stage 2 clearance ladder (Lagrange gauge)",
        "### Tree-vs-Lagrange contrast per rung",
        "### Decision-rule arithmetic and verdicts",
        "Fz (65,33)",
        "The tree gauge was the cause of the ladder non-convergence",
        "2. Field: converges",
        "3. Probes (r3): match measurement",
        "tree-gauge r3 symmetry loss is gauge-specific",
        gl.PREDECLARED_RULE_TEXT,
    ):
        assert token in out_pass

    recs_fail = [
        _make_record(
            rung="r0", maxwell_force_z=-82.6, pole_exact_bz=-1.77, p1_bz=-0.84, p2_bz=-0.63
        ),
        _make_record(
            rung="r1", maxwell_force_z=-70.0, pole_exact_bz=-1.84, p1_bz=-0.84, p2_bz=-0.63
        ),
        _make_record(
            rung="r2", maxwell_force_z=-85.0, pole_exact_bz=-1.88, p1_bz=-0.84, p2_bz=-0.63
        ),
        _make_record(
            rung="r3",
            maxwell_force_z=-69.0,
            pole_exact_bz=-1.76,
            p1_bz=-0.95,
            p2_bz=-0.75,
            sym_mean=0.05,
            m_x=-3.7,
        ),
    ]
    out_fail = gl.analyse(recs_fail)
    assert "The gauge is not the cause" in out_fail
    assert "do not match measurement" in out_fail
    assert "symmetry loss is not the gauge" in out_fail

    partial = gl.analyse([_make_record(rung="r1")])
    assert "MISSING RUNG" in partial
    empty = gl.analyse([])
    assert "MISSING RUNG" in empty


# ------------------------------------------------ 12. env gate, ceiling, run


def test_env_gate_validation_order_wall_cap_and_docker_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validation precedes env gate; wall-cap timeout cleans up container and writes ceiling."""
    case_path = tmp_path / "r0-case.json"
    assert gl.main(["build", "--tag", "r0", "--out", str(case_path)]) == 0
    capsys.readouterr()

    out_records = tmp_path / "records.json"
    monkeypatch.delenv("MAGWAVE_TEAM20_SOLVE", raising=False)
    monkeypatch.setattr(
        gl,
        "ensure_docker_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call Docker")),
    )
    assert gl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out
    assert not out_records.exists()

    # Invalid inputs return 1 BEFORE env gate.
    for bad_args in (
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
        assert gl.main(bad_args) == 1
        assert "ERROR:" in capsys.readouterr().err

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    monkeypatch.setattr(
        gl,
        "ensure_docker_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(gl.ElmerUnavailableError("no docker")),
    )
    assert gl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out

    monkeypatch.setattr(gl, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(gl, "image_digest", lambda *_a, **_kw: "sha256:fake")

    # Wall-cap TimeoutExpired -> container rm -f attempted (even if rm fails), ceiling record saved.
    rm_calls: list[list[str]] = []

    def _fake_timeout_and_rm(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["docker", "rm", "-f"]:
            rm_calls.append(cmd)
            raise OSError("docker rm failed")
        raise subprocess.TimeoutExpired(cmd, 12.5)

    monkeypatch.setattr(gl.subprocess, "run", _fake_timeout_and_rm)
    assert (
        gl.main(
            [
                "run",
                "--tag",
                "r0",
                "--case",
                str(case_path),
                "--out",
                str(out_records),
                "--wall-cap-seconds",
                "12.5",
            ]
        )
        == 0
    )
    assert len(rm_calls) == 1
    assert rm_calls[0][3].startswith("magwave-round16-r0-")
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert len(recs) == 1
    assert recs[0]["converged"] is False
    assert recs[0]["wall_time_s"] == 12.5
    assert recs[0]["wall_cap_s"] == 12.5
    assert recs[0]["returncode"] is None
    assert recs[0]["ceiling_reason"] == "wall_cap_12.5s"
    assert recs[0]["pole_exact_bz"] is None
    assert recs[0]["pin_fz_delta_n"] is None
    capsys.readouterr()

    # Non-nonlinear failure -> exit 1 ERROR.
    def _fake_segfault(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text("MUMPS segfault", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 139, stdout="", stderr="segfault")

    monkeypatch.setattr(gl.subprocess, "run", _fake_segfault)
    assert gl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 1
    assert "exit code 139" in capsys.readouterr().err

    # Nonlinear abort without VTU -> exit 0 ceiling record.
    def _fake_nl_abort(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 1.0E-04 2.0E-02 ) :: mgdyn\n"
            "ERROR:: ComputeChange: Nonlinear iteration did not converge to tolerance\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 1, stdout="SOLVED_RC=1\n", stderr="")

    monkeypatch.setattr(gl.subprocess, "run", _fake_nl_abort)
    assert gl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert recs[-1]["ceiling_reason"] == "nonlinear_not_converged"
    assert recs[-1]["converged"] is False


# ------------------------------------------------ 13. run r0 pin fields


def test_run_rung_r0_records_pin_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed r0 run writes all six pin_* deltas vs ROUND14_B0_LAGRANGE_REF."""
    case_path = tmp_path / "r0-case.json"
    gl.write_gauge_case(rung="r0", out_path=case_path)
    out_records = tmp_path / "records.json"

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    monkeypatch.setattr(gl, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(gl, "image_digest", lambda *_a, **_kw: "sha256:fake")

    def _fake_solve(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        assert "--name" in cmd
        assert "Use Lagrange Gauge = Logical True" in (wd / "case.sif").read_text(encoding="utf-8")
        (wd / "solve.log").write_text(
            "MAIN: ElmerSolver finite element software, version: 9.0\n"
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 1.0E-04 3.7833236E-06 ) :: mgdyn\n",
            encoding="utf-8",
        )
        (wd / "result.vtu").write_bytes(b"stub")
        return subprocess.CompletedProcess(cmd, 0, stdout="SOLVED_RC=0\n", stderr="")

    zeros = np.zeros((1, 3), dtype=float)
    b_nonzero = np.array([[0.0, 0.0, -1.75]], dtype=float)
    ref = gl.ROUND14_B0_LAGRANGE_REF
    monkeypatch.setattr(gl.subprocess, "run", _fake_solve)
    monkeypatch.setattr(
        gl,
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
    monkeypatch.setattr(gl.cc, "cell_field_from_vtu", lambda *_a, **_kw: np.zeros((1, 1, 1, 3)))
    monkeypatch.setattr(
        gl.cc,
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
        gl.cc,
        "mid_arm_cut_currents",
        lambda *_a, **_kw: {
            "top_a": 3000.0,
            "bottom_a": -3000.0,
            "right_a": -3000.0,
            "left_a": 3000.0,
            "loop_current_a": 3000.0,
        },
    )
    monkeypatch.setattr(
        gl.cc,
        "compute_pole_field_metrics",
        lambda *_a, **_kw: {
            "pole_exact_bz": float(ref["pole_exact_bz"]),
            "pole_mean_bz": float(ref["pole_exact_bz"]),
            "pole_mean_bz_refined": float(ref["pole_exact_bz"]),
        },
    )
    monkeypatch.setattr(
        gl.cc,
        "compute_yoke_mean_bz_metrics",
        lambda *_a, **_kw: (0.39, 0.39, 0.0),
    )
    monkeypatch.setattr(
        gl.cl,
        "evaluate_probes",
        lambda *_a, **_kw: {"probe_p1_bz": -0.84, "probe_p2_bz": -0.63},
    )
    entry_9x5 = {
        "samples": [9, 5],
        "force_z": float(ref["maxwell_force_z"]),
        "force_n": [0.0, 0.0, float(ref["maxwell_force_z"])],
        "force_refined_z": float(ref["maxwell_force_z"]),
        "quadrature_rel_delta": 0.0,
        "force_faces": dict.fromkeys(("z_min", "z_max", "x_min", "x_max", "y_min", "y_max"), 0.0),
        "force_face_in_steel": dict.fromkeys(
            ("z_min", "z_max", "x_min", "x_max", "y_min", "y_max"), False
        ),
        "mu_model": "nonlinear",
        "box": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
    }
    monkeypatch.setattr(
        gl, "evaluate_quadrature_sweep", lambda *_a, **_kw: ([entry_9x5], entry_9x5)
    )
    monkeypatch.setattr(
        gl.cc,
        "symmetry_diagnostic",
        lambda *_a, **_kw: {
            "paired_nodes": 10,
            "mean_abs_bx_plus_mirror_t": float(ref["symmetry_mean_abs_bx_plus_mirror_t"]),
            "max_abs_bx_plus_mirror_t": 1e-12,
            "round13_paired_nodes": 10,
            "round13_mean_abs_bx_plus_mirror_t": 1e-14,
            "round13_max_abs_bx_plus_mirror_t": 1e-12,
            "steel_node_count": 5,
            "steel_node_mean_b": 1.0,
        },
    )
    monkeypatch.setattr(
        gl.round13,
        "dipole_moment",
        lambda *_a, **_kw: {
            "m": [float(ref["m_x"]), 0.0, -3.0],
            "m_coil": [0.0, 0.0, -1.0],
            "m_steel": [0.0, 0.0, -2.0],
        },
    )
    monkeypatch.setattr(gl.round4, "parse_reduced_force", lambda *_a, **_kw: (0.0, 0.0, -90.0))
    monkeypatch.setattr(gl.round4, "sum_nodal_force_over_box", lambda *_a, **_kw: (0.0, 0.0, -90.0))
    monkeypatch.setattr(
        gl.round5,
        "parse_energy_values",
        lambda *_a, **_kw: (
            0.0,
            float(ref["magnetic_field_energy_j"]),
            float(ref["magnetic_coenergy_j"]),
        ),
    )

    assert gl.run_rung(rung="r0", out_path=out_records, case_path=case_path) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert len(recs) == 1
    r0 = recs[0]
    for _rk, delta_key, _u, _f in gl._PIN_SPEC:
        assert r0[delta_key] == pytest.approx(0.0, abs=1e-15)
    assert r0["gauge"] == "lagrange"
    assert r0["piola"] is False
    assert gl.pin_evaluation(r0)["overall_ok"] is True


# ------------------------------------------------ 14. CLI paths & shipped guard


def test_cli_paths_and_errors(tmp_path: Path) -> None:
    """CLI help, missing args, unknown tag, and analyse error paths return expected codes."""
    tool = str(TOOLS_DIR / "team20_gauge_ladder.py")
    for args in (["--help"], ["build", "--help"], ["run", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args}: {proc.stderr}"

    for args in (["build"], ["run"], ["analyse"], ["build", "--tag", "r9"]):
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

    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps([_make_record(rung="r0")]), encoding="utf-8")
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(valid)],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0
    assert "## TEAM 20 round-16 gauge ladder (Lagrange gauge, Piola = False)" in proc_ok.stdout


def test_shipped_example_bytes_unchanged() -> None:
    """Shipped TEAM 20 example JSON remains byte-identical."""
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT


# ------------------------------------------------ 15. solver failure & ceiling r3


_DMUMPS_LOG_SNIPPET = (
    "SolveLinearSystem: Serial linear System Solver: direct\n"
    "DirectSolver: Using direct method: mumps\n"
    " ** ERROR RETURN ** FROM DMUMPS INFO(1)=  -13\n"
    " ** INFO(2)=           -4211\n"
    " ** ERROR RETURN ** FROM DMUMPS INFO(1)=   -3\n"
    " ** INFO(2)=               3\n"
    "ComputeNorm: Computing norm of solution\n"
    "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.0000000      0.0000000     ) :: mgdyn\n"
)


def test_solver_failure_from_log() -> None:
    """solver_failure_from_log parses the first DMUMPS error return and rejects non-str."""
    reason = gl.solver_failure_from_log(_DMUMPS_LOG_SNIPPET)
    assert reason is not None
    assert "\n" not in reason
    for token in ("linear_solver_failed", "DMUMPS", "INFO(1)=", "-13", "INFO(2)=", "-4211"):
        assert token in reason
    assert "INFO(1)= -3" not in reason
    assert "(INFO(2)= 3)" not in reason

    no_info2 = gl.solver_failure_from_log(
        " ** ERROR RETURN ** FROM DMUMPS INFO(1)=  -10\nComputeNorm: done\n"
    )
    assert no_info2 == "linear_solver_failed: ** ERROR RETURN ** FROM DMUMPS INFO(1)= -10"

    assert gl.solver_failure_from_log("MAIN: ElmerSolver version 9.0\n") is None
    assert gl.solver_failure_from_log("") is None

    for bad in (None, 123, b"bytes"):
        with pytest.raises(ValueError, match="log_text must be a str"):
            gl.solver_failure_from_log(bad)  # type: ignore[arg-type]


def test_is_null_field() -> None:
    """is_null_field detects all-zero nodal B arrays and rejects invalid inputs."""
    assert gl.is_null_field(np.zeros((4, 3), dtype=float)) is True
    assert gl.is_null_field(np.zeros((2, 2, 2, 3), dtype=float)) is True

    nonzero = np.zeros((4, 3), dtype=float)
    nonzero[2, 1] = 1e-18
    assert gl.is_null_field(nonzero) is False

    nan_arr = np.zeros((4, 3), dtype=float)
    nan_arr[0, 2] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        gl.is_null_field(nan_arr)

    inf_arr = np.zeros((4, 3), dtype=float)
    inf_arr[1, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        gl.is_null_field(inf_arr)

    with pytest.raises(ValueError, match="non-empty"):
        gl.is_null_field(np.zeros((0, 3), dtype=float))

    with pytest.raises(ValueError, match="shape"):
        gl.is_null_field(np.zeros((4, 2), dtype=float))


def test_run_rung_solver_failure_and_zero_field_ceilings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """returncode=0 with DMUMPS error or all-zero B records a ceiling, never converged."""
    case_path = tmp_path / "r0-case.json"
    gl.write_gauge_case(rung="r0", out_path=case_path)
    out_records = tmp_path / "records.json"

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    monkeypatch.setattr(gl, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(gl, "image_digest", lambda *_a, **_kw: "sha256:fake")

    # Case 1: DMUMPS error with returncode=0 and a VTU present.
    def _fake_mumps_fail(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(_DMUMPS_LOG_SNIPPET, encoding="utf-8")
        (wd / "result.vtu").write_bytes(b"stub")
        return subprocess.CompletedProcess(cmd, 0, stdout="SOLVED_RC=0\n", stderr="")

    monkeypatch.setattr(gl.subprocess, "run", _fake_mumps_fail)
    monkeypatch.setattr(
        gl,
        "read_nodal_vectors",
        lambda _p: (_ for _ in ()).throw(AssertionError("must not read VTU after solver failure")),
    )
    assert gl.run_rung(rung="r0", out_path=out_records, case_path=case_path) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    rec_mumps = recs[-1]
    assert rec_mumps["converged"] is False
    assert rec_mumps["returncode"] == 0
    assert rec_mumps["iterations"] == 1
    assert rec_mumps["final_relative_residual"] is None
    for token in ("linear_solver_failed", "DMUMPS", "-13", "-4211"):
        assert token in rec_mumps["ceiling_reason"]
    for key in gl._ceiling_null_fields():
        assert rec_mumps[key] is None
    out_mumps = capsys.readouterr().out
    assert "converged=False" in out_mumps
    assert "converged=True" not in out_mumps
    assert "CEILING (linear_solver_failed:" in out_mumps

    # Case 2: Clean log with returncode=0, VTU with all-zero magnetic flux density.
    def _fake_zero_b_solve(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(
            "MAIN: ElmerSolver finite element software, version: 9.0\n"
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.0 0.0 ) :: mgdyn\n",
            encoding="utf-8",
        )
        (wd / "result.vtu").write_bytes(b"stub")
        return subprocess.CompletedProcess(cmd, 0, stdout="SOLVED_RC=0\n", stderr="")

    zeros = np.zeros((4, 3), dtype=float)
    monkeypatch.setattr(gl.subprocess, "run", _fake_zero_b_solve)
    monkeypatch.setattr(
        gl,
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
    assert gl.run_rung(rung="r0", out_path=out_records, case_path=case_path) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    rec_zero = recs[-1]
    assert rec_zero["converged"] is False
    assert rec_zero["ceiling_reason"] == "zero_field_solution"
    assert rec_zero["final_relative_residual"] is None
    for key in gl._ceiling_null_fields():
        assert rec_zero[key] is None
    out_zero = capsys.readouterr().out
    assert "CEILING (zero_field_solution)" in out_zero
    assert "converged=True" not in out_zero


def test_analyse_ceiling_r3_and_all_completed_paths() -> None:
    """Ceiling r3 is reported honestly everywhere and never enters force/field/probe/symmetry."""
    solver_reason = (
        "linear_solver_failed: ** ERROR RETURN ** FROM DMUMPS INFO(1)= -13 (INFO(2)= -4211)"
    )
    r0 = _make_record(
        rung="r0", maxwell_force_z=-82.42, pole_exact_bz=-1.768, p1_bz=-0.84, p2_bz=-0.63
    )
    r1 = _make_record(
        rung="r1", maxwell_force_z=-70.0, pole_exact_bz=-1.760, p1_bz=-0.84, p2_bz=-0.63
    )
    r2 = _make_record(
        rung="r2", maxwell_force_z=-84.6, pole_exact_bz=-1.755, p1_bz=-0.84, p2_bz=-0.63
    )
    r3_ceiling: dict[str, Any] = {
        "study": gl.STUDY,
        "kind": "team20",
        "tag": "r3",
        "rung": "r3",
        "side_cell_mm": gl.LADDER_RUNGS["r3"]["side_cell_mm"],
        "gap_layers": gl.LADDER_RUNGS["r3"]["gap_layers"],
        "elements": gl.LADDER_RUNGS["r3"]["elements"],
        "nodes": gl.LADDER_RUNGS["r3"]["nodes"],
        "wall_time_s": 53.0,
        "iterations": 1,
        "final_relative_residual": None,
        "converged": False,
        "ceiling_reason": solver_reason,
        **gl._ceiling_null_fields(),
    }

    assert gl.is_completed_rung(r2) is True
    assert gl.is_completed_rung(r3_ceiling) is False
    assert gl.is_completed_rung({**r2, "converged": False}) is False
    assert gl.is_completed_rung({**r2, "maxwell_force_z": None}) is False

    out = gl.analyse([r0, r1, r2, r3_ceiling])
    assert f"CEILING RUNG: r3 ({solver_reason})" in out
    assert f"MISSING RUNG for ratio/Richardson: r3 (CEILING: {solver_reason})" in out
    assert "skipped (ceiling)" in out
    assert "overall loop current check: PASS" in out
    assert f"r3 symmetry not measured in the Lagrange gauge (CEILING: {solver_reason})" in out
    assert "The gauge is not the cause" in out
    assert "ratio=n/a" in out
    assert "convergence ratio/Richardson not computable: r1,r2,r3 not all completed" in out
    assert "2. Field: converges (r2=-1.755000 T" in out
    assert "3. Probes (r2): match measurement" in out
    assert solver_reason in out
    assert "100.0000%" not in out

    # Confirm r3 rows in ladder, contrast, field, and probe tables show n/a.
    r3_rows = [line for line in out.splitlines() if line.startswith("| r3 |")]
    assert len(r3_rows) == 5
    for row in r3_rows:
        assert "n/a" in row
    assert r3_rows[1].endswith("| n/a | n/a | n/a |")
    assert r3_rows[2].endswith("| n/a | n/a | n/a |")

    v = gl.verdicts([r0, r1, r2, r3_ceiling])
    exp_two_finest = abs(-84.6 - (-70.0)) / abs(-84.6)
    assert v["gauge_cause"]["cause"] is False
    assert v["gauge_cause"]["ratio"] is None
    assert v["gauge_cause"]["est_gap"] is None
    assert v["gauge_cause"]["est_side"] is None
    assert v["gauge_cause"]["two_finest_rel"] == pytest.approx(exp_two_finest, rel=1e-12)
    assert v["gauge_cause"]["ceiling_rungs"] == {"r3": solver_reason}
    assert v["field"]["converges"] is True
    assert v["field"]["rung"] == "r2"
    assert v["field"]["bz_finest"] == pytest.approx(-1.755, abs=1e-12)
    assert v["probes"]["probes_match"] is True
    assert v["probes"]["rung"] == "r2"
    assert v["symmetry"]["r3_symmetry_lost"] is None
    assert v["symmetry"]["symmetry_holds_all_rungs"] is True

    # Monotone <= 5% completed r0..r2 with ceiling r3 -> cause=True, ratio=None.
    recs_mono_ceil = [
        _make_record(rung="r0", maxwell_force_z=-86.0, pole_exact_bz=-1.75),
        _make_record(rung="r1", maxwell_force_z=-83.0, pole_exact_bz=-1.75),
        _make_record(rung="r2", maxwell_force_z=-80.0, pole_exact_bz=-1.75),
        r3_ceiling,
    ]
    v_mono = gl.verdicts(recs_mono_ceil)
    assert v_mono["gauge_cause"]["cause"] is True
    assert v_mono["gauge_cause"]["ratio"] is None
    assert v_mono["gauge_cause"]["two_finest_rel"] == pytest.approx(3.0 / 80.0, rel=1e-12)

    # Zero pole_exact_bz must never be treated as a measured field.
    v_zero_bz = gl.verdicts([_make_record(rung="r0", pole_exact_bz=0.0)])
    assert v_zero_bz["field"]["converges"] is None
    assert v_zero_bz["field"]["bz_finest"] is None

    # All-completed r0..r3 path preserves cause/not-cause and symmetry verdicts.
    recs_all_ok = [
        _make_record(rung="r0", maxwell_force_z=-86.0, pole_exact_bz=-1.76),
        _make_record(rung="r1", maxwell_force_z=-83.0, pole_exact_bz=-1.755),
        _make_record(rung="r2", maxwell_force_z=-81.0, pole_exact_bz=-1.752),
        _make_record(rung="r3", maxwell_force_z=-80.0, pole_exact_bz=-1.75),
    ]
    v_all_ok = gl.verdicts(recs_all_ok)
    assert v_all_ok["gauge_cause"]["cause"] is True
    assert v_all_ok["gauge_cause"]["ratio"] == pytest.approx(2.0, rel=1e-12)
    assert v_all_ok["gauge_cause"]["ceiling_rungs"] == {}
    assert v_all_ok["symmetry"]["r3_symmetry_lost"] is False

    recs_all_bad = [
        _make_record(rung="r0", maxwell_force_z=-82.6, pole_exact_bz=-1.77),
        _make_record(rung="r1", maxwell_force_z=-70.0, pole_exact_bz=-1.84),
        _make_record(rung="r2", maxwell_force_z=-85.0, pole_exact_bz=-1.88),
        _make_record(
            rung="r3", maxwell_force_z=-69.0, pole_exact_bz=-1.76, sym_mean=0.05, m_x=-3.7
        ),
    ]
    v_all_bad = gl.verdicts(recs_all_bad)
    assert v_all_bad["gauge_cause"]["cause"] is False
    assert v_all_bad["symmetry"]["r3_symmetry_lost"] is True
