"""Fast no-Docker unit tests for the TEAM 20 round-15 current-ladder tool."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from magwave.cases import Case
from magwave.engines.elmer.deck import assembly_sif

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_current_ladder as cl  # noqa: E402

SHIPPED_PATH = cl.TEAM20_CASE_PATH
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


def _make_sweep(
    values: dict[tuple[int, int], float],
) -> list[dict[str, Any]]:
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
    maxwell_force_z: float = -82.62630692883515,
    pole_exact_bz: float = -1.7682175555482644,
    p1_bz: float | None = 0.84,
    p2_bz: float | None = 0.63,
    loop_current_a: float | None = 3000.0,
    sweep: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    spec = cl.LADDER_RUNGS[rung]
    pe = cl.probe_evaluation(p1_bz, p2_bz)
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
                }
            )
    return {
        "study": cl.STUDY,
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
        "coil_volume_m3": cl.SHIPPED_COIL_VOLUME_M3,
        "cell_size_min": spec["cell_size_min"],
        "cell_size_max": spec["cell_size_max"],
        "pole_element_size": list(spec["pole_element_size"]),
        "iterations": 8,
        "max_iterations": 40,
        "final_relative_residual": 8.0e-6,
        "relc_history": [0.5, 0.05, 8.0e-6],
        "converged": True,
        "returncode": 0,
        "wall_time_s": 210.0,
        "gauge": "tree",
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
        "magnetic_field_energy_j": 0.4757447,
        "magnetic_coenergy_j": 1.146884,
        "electric_field_energy_j": 0.0,
        "m": [0.002564, 0.001914, -3.0958],
        "m_x": 0.002564,
        "m_y": 0.001914,
        "m_z": -3.0958,
        "symmetry_paired_nodes": spec["nodes"],
        "symmetry_mean_abs_bx_plus_mirror_t": 6.837e-4,
        "symmetry_max_abs_bx_plus_mirror_t": 0.08555,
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
        "repro_maxwell_force_z_delta_n": 0.0 if rung == "r0" else None,
        "repro_pole_exact_bz_delta_t": 0.0 if rung == "r0" else None,
        "image_digest": "sha256:fake",
        "solver_version": "Elmer 9.0",
    }


# ------------------------------------------------ 1. composition & mesh pins


def test_ladder_composition_and_mesh_identity_pins(tmp_path: Path) -> None:
    """All four rungs match pinned mesh counts, layer counts, pole sizes, and preserved probes."""
    shipped_dict = json.loads(SHIPPED_PATH.read_text(encoding="utf-8"))
    shipped_copy = copy.deepcopy(shipped_dict)

    assert cl.layer_overrides_for_rung("r0") == ()
    assert cl.layer_overrides_for_rung("r1") == ((2, 0.025, 0.0266, 3),)
    assert cl.layer_overrides_for_rung("r2") == ((2, 0.025, 0.0266, 5),)
    assert cl.layer_overrides_for_rung("r3") == ((2, 0.025, 0.0266, 7),)

    with pytest.raises(ValueError, match="unknown rung"):
        cl.layer_overrides_for_rung("r9")
    with pytest.raises(ValueError, match="unknown rung"):
        cl.build_ladder_variant_dict("r9", shipped_dict)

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
        variant = cl.build_ladder_variant_dict(rung, shipped_dict)
        assert shipped_dict == shipped_copy
        assert variant["assembly"]["outer_box"] == shipped_dict["assembly"]["outer_box"]
        assert variant["probes"] == shipped_dict["probes"]
        out_case = tmp_path / f"{rung}.json"
        out_case.write_text(json.dumps(variant, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        val = cl.validate_ladder_case(rung, out_case)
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


# ------------------------------------------------ 2. variant guards


def test_variant_guards_and_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validation rejects bad paths, diffs, coil definitions, containment, and mesh mismatches."""
    variant = cl.build_ladder_variant_dict("r0")
    assert cl.boxfamily.diff_paths(
        json.loads(SHIPPED_PATH.read_text(encoding="utf-8")), variant
    ) == [("assembly", "regions")]
    coils = [r for r in variant["assembly"]["regions"] if r["role"] == "coil"]
    assert len(coils) == 1
    assert coils[0]["name"] == "coil"
    assert len(coils[0]["boxes"]) == 4
    assert coils[0]["element_size"] == [0.004, 0.004, 0.004]
    assert coils[0]["current_density"] == [0.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="shipped example"):
        cl.validate_ladder_case("r0", SHIPPED_PATH)
    with pytest.raises(ValueError, match="example directory"):
        cl.validate_ladder_case("r0", SHIPPED_PATH.parent / "nope.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        cl.validate_ladder_case("r0", bad_json)

    for _label, mutate in (
        ("outer_box", lambda d: d["assembly"].__setitem__("outer_box", [[-0.2, 0.2]] * 3)),
        ("containment", lambda d: d["assembly"].__setitem__("outer_box", [[-0.14, 0.14]] * 3)),
        ("probes", lambda d: d["probes"][0].__setitem__("component", "x")),
        ("pole_es", lambda d: d["assembly"]["regions"][0].__setitem__("element_size", [0.002] * 3)),
        ("yoke", lambda d: d["assembly"]["regions"][1]["boxes"][0].__setitem__(0, -0.064)),
        (
            "coil_j",
            lambda d: d["assembly"]["regions"][2].__setitem__("current_density", [1.0, 0.0, 0.0]),
        ),
        (
            "coil_box",
            lambda d: d["assembly"]["regions"][2]["boxes"][0].__setitem__(0, -0.036),
        ),
    ):
        mut = copy.deepcopy(variant)
        mutate(mut)
        with pytest.raises(ValueError, match=r".+"):
            cl.validate_ladder_case("r0", mut)

    corrupted = copy.deepcopy(cl.LADDER_RUNGS)
    corrupted["r0"] = {**corrupted["r0"], "elements": 99999}
    monkeypatch.setattr(cl, "LADDER_RUNGS", corrupted)
    with pytest.raises(ValueError, match="mesh identity mismatch"):
        cl.validate_ladder_case("r0", variant)


# ------------------------------------------------ 3. deck transform purity


def test_deck_transform_purity_and_validation() -> None:
    """ladder_sif reuses round-14 transforms, passes all markers, and preserves defaults."""
    base = _synthetic_assembly_sif()
    base_snapshot = str(base)
    out1 = cl.ladder_sif("r0", base)
    out2 = cl.ladder_sif("r1", base)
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
        "Use Tree Gauge = Logical True",
        "Use Lagrange Gauge = Logical False",
    ):
        assert marker in out1
    assert "Body Force" not in out1

    # Also verify on a real decorated assembly deck from write_assembly_mesh / _prepare_assembly.
    val = cl.validate_ladder_case("r0", cl.build_ladder_variant_dict("r0"))
    variant_case: Case = val["case"]
    with tempfile.TemporaryDirectory() as tmp:
        _mi, real_sif, _kind = val["engine"]._prepare_assembly(variant_case, Path(tmp) / "mesh")
    transformed = cl.ladder_sif("r0", real_sif)
    assert cl.validate_ladder_sif(transformed)["has_coil_solver"] is True

    with pytest.raises(ValueError, match="unknown rung"):
        cl.ladder_sif("bad", base)
    with pytest.raises(ValueError, match="missing required marker"):
        cl.validate_ladder_sif(out1.replace("Coil Closed = Logical True", ""))

    fresh = _synthetic_assembly_sif()
    assert "Fix Input Current Density = Logical false" in fresh
    assert "Use Tree Gauge = Logical True" in fresh


# ------------------------------------------------ 4. quadrature arithmetic


def test_quadrature_list_and_successive_delta_arithmetic() -> None:
    """Quadrature constants, successive relative changes, monotonicity, and settle boundary."""
    assert cl.QUADRATURE_LIST == (
        (9, 5),
        (13, 7),
        (17, 9),
        (21, 11),
        (25, 13),
        (33, 17),
        (65, 33),
    )
    assert cl.LADDER_QUADRATURE_LIST == ((9, 5), (17, 9), (33, 17))

    old_vals = [cl.OLD_CURRENT_QUADRATURE[p] for p in cl.QUADRATURE_LIST]
    changes = cl.successive_relative_changes(old_vals)
    assert changes[0] == pytest.approx(
        abs(-77.22145167876631 - (-74.62711278137321)) / 74.62711278137321, rel=1e-12
    )
    assert changes[-1] == pytest.approx(
        abs(-81.9720143053803 - (-82.6270611827929)) / 82.6270611827929, rel=1e-12
    )
    assert cl.is_monotone(old_vals) is False
    assert cl.is_monotone([-80.0, -79.0, -78.0]) is True
    assert cl.is_monotone([-78.0, -79.0, -80.0]) is True
    assert cl.is_monotone([-80.0, -80.0, -79.0]) is False
    assert cl.is_monotone([-80.0]) is False

    with pytest.raises(ValueError, match="non-empty"):
        cl.successive_relative_changes([])
    with pytest.raises(ValueError, match="zero denominator"):
        cl.successive_relative_changes([-10.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        cl.is_monotone([1.0, float("nan")])

    # Exact 1% inclusive: -101 -> -100 has rel change |(-101)-(-100)| / 100 = 0.01.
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
    res_ok = cl.analyse_quadrature([_make_record(rung="r0", sweep=exact_1pct)])
    assert res_ok["q33_to_65_rel"] == pytest.approx(0.01, abs=1e-15)
    assert res_ok["monotone"] is True
    assert res_ok["settled"] is True

    just_over = _make_sweep(
        {
            (9, 5): -106.0,
            (13, 7): -105.0,
            (17, 9): -104.0,
            (21, 11): -103.0,
            (25, 13): -102.0,
            (33, 17): -101.01,
            (65, 33): -100.0,
        }
    )
    res_bad = cl.analyse_quadrature([_make_record(rung="r0", sweep=just_over)])
    assert res_bad["settled"] is False

    non_mono = _make_sweep(
        {
            (9, 5): -106.0,
            (13, 7): -102.0,
            (17, 9): -104.0,
            (21, 11): -103.0,
            (25, 13): -101.0,
            (33, 17): -100.5,
            (65, 33): -100.0,
        }
    )
    assert cl.analyse_quadrature([_make_record(rung="r0", sweep=non_mono)])["settled"] is False


# ------------------------------------------------ 5. Richardson & force verdicts


def test_richardson_and_force_verdict_thresholds() -> None:
    """Richardson arithmetic and all force verdict branches at exact thresholds."""
    # Hand-computed: f2=-82, f3=-80, ratio=2.0, r_h_gap=1.4, r_h_side=1.5
    p_gap_exp = math.log(2.0) / math.log(1.4)
    fext_gap_exp = -80.0 + 2.0 / (1.4**p_gap_exp - 1.0)
    disc_gap_exp = abs(fext_gap_exp - (-80.0)) / abs(fext_gap_exp)
    est_gap = cl.richardson_estimate(f2=-82.0, f3=-80.0, ratio=2.0, r_h=1.4, label="gap")
    assert est_gap["valid"] is True
    assert est_gap["p"] == pytest.approx(p_gap_exp, rel=1e-12)
    assert est_gap["fz_extrap"] == pytest.approx(fext_gap_exp, rel=1e-12)
    assert est_gap["rel_vs_measured"] == pytest.approx(
        abs(abs(fext_gap_exp) - 54.4) / 54.4, rel=1e-12
    )
    assert est_gap["disc_err"] == pytest.approx(disc_gap_exp, rel=1e-12)
    assert est_gap["gci"] == pytest.approx(1.25 * disc_gap_exp, rel=1e-12)

    est_side = cl.richardson_estimate(f2=-82.0, f3=-80.0, ratio=2.0, r_h=1.5, label="side")
    assert est_side["valid"] is True
    assert est_side["p"] == pytest.approx(math.log(2.0) / math.log(1.5), rel=1e-12)

    for bad_kwargs in (
        {"f2": -82.0, "f3": -80.0, "ratio": 1.0, "r_h": 1.4, "label": "eq1"},
        {"f2": -82.0, "f3": -80.0, "ratio": 0.5, "r_h": 1.4, "label": "lt1"},
        {"f2": -82.0, "f3": -80.0, "ratio": None, "r_h": 1.4, "label": "none"},
        {"f2": -82.0, "f3": -80.0, "ratio": 2.0, "r_h": 1.0, "label": "bad_rh"},
    ):
        assert cl.richardson_estimate(**bad_kwargs)["valid"] is False

    # Monotone with two_finest_rel exactly 5% (-105 vs -100 -> 0.05) passes.
    recs_edge = [
        _make_record(rung="r0", maxwell_force_z=-120.0),
        _make_record(rung="r1", maxwell_force_z=-112.0),
        _make_record(rung="r2", maxwell_force_z=-105.0),
        _make_record(rung="r3", maxwell_force_z=-100.0),
    ]
    v_edge = cl.verdicts(recs_edge)
    assert v_edge["force"]["two_finest_rel"] == pytest.approx(0.05, abs=1e-15)
    assert v_edge["force"]["converges"] is True

    # Just above 5% fails even when monotone.
    recs_over = [
        _make_record(rung="r0", maxwell_force_z=-120.0),
        _make_record(rung="r1", maxwell_force_z=-112.0),
        _make_record(rung="r2", maxwell_force_z=-105.01),
        _make_record(rung="r3", maxwell_force_z=-100.0),
    ]
    assert cl.verdicts(recs_over)["force"]["converges"] is False

    # Non-monotone with ratio <= 1 fails.
    recs_nonmono_bad = [
        _make_record(rung="r0", maxwell_force_z=-90.0),
        _make_record(rung="r1", maxwell_force_z=-98.0),
        _make_record(rung="r2", maxwell_force_z=-97.0),
        _make_record(rung="r3", maxwell_force_z=-100.0),
    ]
    assert cl.verdicts(recs_nonmono_bad)["force"]["converges"] is False

    # Non-monotone overall (r0->r1 flips), but r1..r3 ratio = 2.0 > 1 with p >= 1 and two_finest <= 5%.
    recs_or = [
        _make_record(rung="r0", maxwell_force_z=-100.0),
        _make_record(rung="r1", maxwell_force_z=-108.0),
        _make_record(rung="r2", maxwell_force_z=-102.0),
        _make_record(rung="r3", maxwell_force_z=-99.0),
    ]
    assert cl.verdicts(recs_or)["force"]["converges"] is True

    # F2 - F3 == 0 -> undefined ratio, monotone False.
    recs_zero = [
        _make_record(rung="r0", maxwell_force_z=-90.0),
        _make_record(rung="r1", maxwell_force_z=-95.0),
        _make_record(rung="r2", maxwell_force_z=-100.0),
        _make_record(rung="r3", maxwell_force_z=-100.0),
    ]
    v_zero = cl.verdicts(recs_zero)
    assert v_zero["force"]["ratio"] is None
    assert v_zero["force"]["converges"] is False

    # Missing r3 -> missing_rung.
    assert cl.verdicts(recs_edge[:3])["force"]["status"] == "missing_rung"


# ------------------------------------------------ 6. field verdicts


def test_field_verdict_thresholds() -> None:
    """Field verdict checks 4.5% exact endpoints, 5% spread, and missing r3."""
    for bz in (-1.82875, -1.67125):
        recs = [_make_record(rung=r, pole_exact_bz=bz) for r in cl.RUNG_ORDER]
        assert cl.verdicts(recs)["field"]["converges"] is True

    for bz in (-1.82876, -1.67124):
        recs = [_make_record(rung=r, pole_exact_bz=bz) for r in cl.RUNG_ORDER]
        assert cl.verdicts(recs)["field"]["converges"] is False

    # Exact 5% spread about finest (-1.75): spread = 0.0875 -> -1.75 to -1.8375? Use binary-exact -2.0.
    # For -2.0: 4.5% band is [-1.82875, -1.67125], so use -1.75 with r0=-1.6625 (0.0875/1.75 = 0.05).
    recs_spread_ok = [
        _make_record(rung="r0", pole_exact_bz=-1.6625),
        _make_record(rung="r1", pole_exact_bz=-1.75),
        _make_record(rung="r2", pole_exact_bz=-1.75),
        _make_record(rung="r3", pole_exact_bz=-1.75),
    ]
    v_sp_ok = cl.verdicts(recs_spread_ok)
    assert v_sp_ok["field"]["field_spread_about_finest"] == pytest.approx(0.05, abs=1e-12)
    assert v_sp_ok["field"]["converges"] is True

    recs_spread_bad = [
        _make_record(rung="r0", pole_exact_bz=-1.6624),
        _make_record(rung="r1", pole_exact_bz=-1.75),
        _make_record(rung="r2", pole_exact_bz=-1.75),
        _make_record(rung="r3", pole_exact_bz=-1.75),
    ]
    assert cl.verdicts(recs_spread_bad)["field"]["converges"] is False

    assert cl.verdicts(recs_spread_ok[:3])["field"]["status"] == "missing_rung"


# ------------------------------------------------ 7. probe arithmetic


def test_probe_arithmetic_and_gap_field_verdict() -> None:
    """Probe P1/P2 checks enforce 5% inclusive magnitude bands and signed deviations."""
    pe_ok_hi = cl.probe_evaluation(0.882, 0.6615)
    assert pe_ok_hi["matches"] is True
    assert pe_ok_hi["p1"]["signed_deviation"] == pytest.approx(0.042, abs=1e-12)
    assert pe_ok_hi["p2"]["signed_deviation"] == pytest.approx(0.0315, abs=1e-12)
    assert pe_ok_hi["p1"]["rel_signed_deviation"] == pytest.approx(0.05, abs=1e-12)
    assert pe_ok_hi["p2"]["rel_signed_deviation"] == pytest.approx(0.05, abs=1e-12)

    assert cl.probe_evaluation(0.798, 0.5985)["matches"] is True
    assert cl.probe_evaluation(0.8821, 0.63)["matches"] is False
    assert cl.probe_evaluation(0.84, 0.5984)["matches"] is False
    assert cl.probe_evaluation(None, 0.63)["matches"] is None
    assert cl.probe_evaluation(0.84, None)["matches"] is None

    # The model's gap Bz is signed negative; the statement values are magnitudes.
    pe_neg = cl.probe_evaluation(-0.8635806090644793, -0.5147323937309084)
    assert pe_neg["p1"]["magnitude"] == pytest.approx(0.8635806090644793, abs=1e-12)
    assert pe_neg["p1"]["within_tol"] is True
    assert pe_neg["p1"]["signed_deviation"] == pytest.approx(0.8635806090644793 - 0.84, abs=1e-12)
    assert pe_neg["p1"]["raw_signed_deviation"] == pytest.approx(
        -0.8635806090644793 - 0.84, abs=1e-12
    )
    assert pe_neg["p2"]["within_tol"] is False
    assert pe_neg["matches"] is False
    assert cl.probe_evaluation(-0.84, -0.63)["matches"] is True


# ------------------------------------------------ 8. loop current & divergence


def test_loop_current_and_divergence_checks() -> None:
    """Loop current check passes within 3000 +/- 1e-3 A inclusive and fails outside."""
    assert cl.check_loop_current(3000.0)["passed"] is True
    assert cl.check_loop_current(3000.001)["passed"] is True
    assert cl.check_loop_current(2999.999)["passed"] is True
    assert cl.check_loop_current(3000.01)["passed"] is False
    assert cl.check_loop_current(2742.9)["passed"] is False
    assert cl.check_loop_current(None)["passed"] is False

    rec = _make_record(rung="r0", loop_current_a=2742.9)
    text = cl.analyse([rec])
    assert "FAIL" in text
    assert "2742.9" in text
    assert "2.436e+08" in text or "2.435722" in text


# ------------------------------------------------ 9. formatter & ceiling


def test_format_record_block_and_ceiling_record() -> None:
    """format_record_block prints every section and renders None/ceiling fields as n/a."""
    full = cl.format_record_block(_make_record(rung="r0"))
    for token in (
        "=== TEAM 20 Round-15 Current Ladder [r0] ===",
        "probe P1",
        "probe P2",
        "maxwell_force_faces",
        "quadrature_sweep",
        "dipole_moment m",
        "symmetry",
        "loop_current_a",
        "divergence",
        "r0 repro vs round-14 B0",
    ):
        assert token in full

    ceiling = cl.format_record_block({"study": cl.STUDY, "tag": "r3", "converged": False})
    assert "=== TEAM 20 Round-15 Current Ladder [r3] ===" in ceiling
    assert "n/a" in ceiling


# ------------------------------------------------ 10. analyse output


def test_analyse_output_full_and_partial() -> None:
    """analyse prints all required headings, tables, rule text, and pass/fail verdicts."""
    recs = [
        _make_record(rung="r0", maxwell_force_z=-86.0, pole_exact_bz=-1.76, p1_bz=0.84, p2_bz=0.63),
        _make_record(
            rung="r1", maxwell_force_z=-83.0, pole_exact_bz=-1.755, p1_bz=0.84, p2_bz=0.63
        ),
        _make_record(
            rung="r2", maxwell_force_z=-81.0, pole_exact_bz=-1.752, p1_bz=0.84, p2_bz=0.63
        ),
        _make_record(rung="r3", maxwell_force_z=-80.0, pole_exact_bz=-1.75, p1_bz=0.84, p2_bz=0.63),
    ]
    out = cl.analyse(recs)
    for token in (
        "## TEAM 20 round-15 current ladder",
        "### Stage 1 face quadrature (corrected vs old current)",
        "### Stage 2 clearance ladder (corrected current)",
        "### Decision-rule arithmetic and verdicts",
        "1. Force: converges",
        "2. Field: converges",
        "3. Quadrature: settled",
        "4. Gap field (r3): matches measurement",
        "0.7928%",
    ):
        assert token in out

    partial = cl.analyse([_make_record(rung="r1", p1_bz=0.95, p2_bz=0.75)])
    assert "MISSING RUNG" in partial
    assert "does not match measurement" in partial


# ------------------------------------------------ 11. env gate & failures


def test_env_gate_validation_order_and_docker_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validation precedes the env gate; Docker failures and nonlinear aborts behave cleanly."""
    case_path = tmp_path / "r0-case.json"
    assert cl.main(["build", "--tag", "r0", "--out", str(case_path)]) == 0
    capsys.readouterr()

    out_records = tmp_path / "records.json"
    monkeypatch.delenv("MAGWAVE_TEAM20_SOLVE", raising=False)
    monkeypatch.setattr(
        cl,
        "ensure_docker_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call Docker")),
    )
    assert cl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out
    assert not out_records.exists()

    # Invalid inputs return 1 BEFORE env gate.
    assert (
        cl.main(["run", "--tag", "r0", "--case", str(SHIPPED_PATH), "--out", str(out_records)]) == 1
    )
    assert "ERROR:" in capsys.readouterr().err
    assert cl.main(["run", "--tag", "r1", "--case", str(case_path), "--out", str(out_records)]) == 1
    assert "ERROR:" in capsys.readouterr().err
    assert (
        cl.main(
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
            ]
        )
        == 1
    )
    assert "ERROR:" in capsys.readouterr().err

    # write_ladder_case refuses examples/ paths.
    with pytest.raises(ValueError, match="shipped example"):
        cl.write_ladder_case(rung="r0", out_path=SHIPPED_PATH)
    in_examples = SHIPPED_PATH.parent / "should-not-exist-r15.json"
    with pytest.raises(ValueError, match="example directory"):
        cl.write_ladder_case(rung="r0", out_path=in_examples)
    assert not in_examples.exists()

    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")
    monkeypatch.setattr(
        cl,
        "ensure_docker_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(cl.ElmerUnavailableError("no docker")),
    )
    assert cl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 3
    assert "SKIP:" in capsys.readouterr().out

    monkeypatch.setattr(cl, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(cl, "image_digest", lambda *_a, **_kw: "sha256:fake")

    def _fake_segfault(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text("MUMPS segfault", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 139, stdout="", stderr="segfault")

    monkeypatch.setattr(cl.subprocess, "run", _fake_segfault)
    assert cl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 1
    assert "exit code 139" in capsys.readouterr().err

    def _fake_timeout(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 7200)

    monkeypatch.setattr(cl.subprocess, "run", _fake_timeout)
    assert cl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 1
    assert "timed out" in capsys.readouterr().err

    def _fake_nl_abort(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        wd = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (wd / "solve.log").write_text(
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 1.0E-04 2.0E-02 ) :: mgdyn\n"
            "ERROR:: ComputeChange: Nonlinear iteration did not converge to tolerance\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 1, stdout="SOLVED_RC=1\n", stderr="")

    monkeypatch.setattr(cl.subprocess, "run", _fake_nl_abort)
    assert cl.main(["run", "--tag", "r0", "--case", str(case_path), "--out", str(out_records)]) == 0
    recs = json.loads(out_records.read_text(encoding="utf-8"))
    assert len(recs) == 1
    assert recs[0]["converged"] is False
    assert recs[0]["pole_exact_bz"] is None


# ------------------------------------------------ 12. CLI paths


def test_cli_paths_and_errors(tmp_path: Path) -> None:
    """CLI help, missing args, unknown tag, and analyse error paths return expected codes."""
    tool = str(TOOLS_DIR / "team20_current_ladder.py")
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
    assert "## TEAM 20 round-15 current ladder" in proc_ok.stdout


# ------------------------------------------------ 13. shipped example guard


def test_shipped_example_bytes_unchanged() -> None:
    """Shipped TEAM 20 example JSON remains byte-identical."""
    assert SHIPPED_PATH.read_bytes() == SHIPPED_SNAPSHOT
