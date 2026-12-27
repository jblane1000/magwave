"""Fast no-Docker unit tests for the TEAM 20 round-12 box-truncation family tool."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case
from magwave.engines.elmer.engine import ElmerEngine

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import team20_box_family as bf  # noqa: E402
import team20_polefield_round6 as round6  # noqa: E402
import team20_polefield_round7 as round7  # noqa: E402


def _shipped_path() -> Path:
    return bf.round3.TEAM20_CASE_PATH


def _load_shipped_text() -> str:
    return _shipped_path().read_text(encoding="utf-8")


def _load_shipped_dict() -> dict[str, Any]:
    return json.loads(_load_shipped_text())


def _make_record(
    *,
    tag: str = "B0",
    study: str = "boxfamily",
    elements: int | None = None,
    nodes: int | None = None,
    pole_axial_cells: int | None = None,
    pole_exact_bz: float | None = None,
    pole_mean_bz: float | None = None,
    pole_mean_bz_refined: float | None = None,
    yoke_mean_bz: float | None = 0.850000,
    elmer_nodal_force_z: float | None = None,
    vtu_nodal_force_sum_z: float | None = -90.781000,
    maxwell_force_z: float | None = None,
    maxwell_force_refined_z: float | None = -77.225000,
    maxwell_quadrature_rel_delta: float | None = 0.000046,
    maxwell_force_faces: dict[str, float] | None = None,
    maxwell_force_face_in_steel: dict[str, bool] | None = None,
    magnetic_field_energy_j: float | None = None,
    magnetic_coenergy_j: float | None = None,
    electric_field_energy_j: float | None = 0.0,
    iterations: int | None = None,
    max_iterations: int = 40,
    final_relative_residual: float | None = None,
    wall_time_s: float | None = 115.40,
) -> dict[str, Any]:
    base = bf.BASELINE
    h = bf.rung_half_extent(tag) if tag in bf.RUNG_SCALES else 0.25
    s = bf.RUNG_SCALES.get(tag, 1.0)
    arm = bf.RUNG_ARMS.get(tag, "baseline")

    mw_fz = base["maxwell_force_z"] if maxwell_force_z is None else maxwell_force_z
    faces = (
        copy.deepcopy(base["maxwell_force_faces"])
        if maxwell_force_faces is None
        else maxwell_force_faces
    )
    in_steel = (
        {
            "z_min": False,
            "z_max": False,
            "x_min": False,
            "x_max": False,
            "y_min": False,
            "y_max": False,
        }
        if maxwell_force_face_in_steel is None
        else maxwell_force_face_in_steel
    )
    exact_bz = base["pole_exact_bz"] if pole_exact_bz is None else pole_exact_bz
    mean_bz = base["pole_mean_bz"] if pole_mean_bz is None else pole_mean_bz
    mean_bz_ref = (
        base["pole_mean_bz_refined"] if pole_mean_bz_refined is None else pole_mean_bz_refined
    )
    nodal_fz = base["elmer_nodal_force_z"] if elmer_nodal_force_z is None else elmer_nodal_force_z
    elems = base["elements"] if elements is None else elements
    nd = base["nodes"] if nodes is None else nodes
    axial = base["pole_axial_cells"] if pole_axial_cells is None else pole_axial_cells
    iters = base["iterations"] if iterations is None else iterations
    res = (
        base["final_relative_residual"]
        if final_relative_residual is None
        else final_relative_residual
    )
    u_j = (
        base["magnetic_field_energy_j"]
        if magnetic_field_energy_j is None
        else magnetic_field_energy_j
    )
    wp_j = base["magnetic_coenergy_j"] if magnetic_coenergy_j is None else magnetic_coenergy_j

    return {
        "study": study,
        "tag": tag,
        "arm": arm,
        "scale": s,
        "half_extent_m": h,
        "outer_box": [[-h, h], [-h, h], [-h, h]],
        "timestamp": "2026-12-26T19:00:00+00:00",
        "excitation_at": bf.BASE_EXCITATION_AT,
        "geometry": bf.GEOMETRY_DESC,
        "clearance_policy": bf.CLEARANCE_POLICY_DESC,
        "layer_overrides": [],
        "device_diff_paths": [] if tag == "B0" else [["assembly", "outer_box"]],
        "containment_ok": True,
        "near_window_identical": True,
        "pole_axial_cells_guard": 25,
        "mesh_unchanged_from_shipped": tag == "B0",
        "axis_line_counts": {"x": 46, "y": 35, "z": 46},
        "elements": elems,
        "nodes": nd,
        "cell_size_min": 0.0001,
        "cell_size_max": 0.05,
        "pole_axial_cells": axial,
        "pole_axial_mean_m": 0.003864,
        "wall_time_s": wall_time_s,
        "iterations": iters,
        "max_iterations": max_iterations,
        "final_relative_residual": res,
        "converged": True,
        "electric_field_energy_j": electric_field_energy_j,
        "magnetic_field_energy_j": u_j,
        "magnetic_coenergy_j": wp_j,
        "energy_method": bf.ENERGY_METHOD_DESC,
        "elmer_nodal_force_n": [0.01, -0.02, nodal_fz],
        "elmer_nodal_force_z": nodal_fz,
        "vtu_nodal_force_sum_n": [0.01, -0.02, vtu_nodal_force_sum_z],
        "vtu_nodal_force_sum_z": vtu_nodal_force_sum_z,
        "nodal_method": bf.NODAL_METHOD_DESC,
        "maxwell_box": [[-0.0145, 0.0145], [-0.007, 0.007], [0.0258, 0.127]],
        "maxwell_samples": [9, 5],
        "maxwell_force_n": [0.05, -0.04, mw_fz],
        "maxwell_force_z": mw_fz,
        "maxwell_force_refined_z": maxwell_force_refined_z,
        "maxwell_quadrature_rel_delta": maxwell_quadrature_rel_delta,
        "maxwell_mu_model": "mu0 in air; secant B/H from steel-team20",
        "maxwell_force_faces": faces,
        "maxwell_force_face_in_steel": in_steel,
        "yoke_mean_bz": yoke_mean_bz,
        "yoke_mean_bz_refined": yoke_mean_bz,
        "yoke_mean_bz_rel_delta": 0.0,
        "pole_exact_bz": exact_bz,
        "pole_exact_quadrature_orders": [1, 2, 3, 4],
        "pole_exact_quadrature_values": [
            exact_bz + 1.0e-5,
            exact_bz,
            exact_bz,
            exact_bz,
        ],
        "pole_exact_quadrature_max_rel_delta": 1.5e-15,
        "pole_exact_quadrature_bound": bf.QUADRATURE_REL_BOUND,
        "pole_exact_vs_sampled_rel_delta": 0.00006,
        "pole_exact_vs_refined_rel_delta": 0.00003,
        "pole_mean_bz": mean_bz,
        "pole_mean_bz_refined": mean_bz_ref,
        "pole_refined_bz": mean_bz_ref,
        "pole_mean_bz_rel_delta": 0.00003,
        "exact_method": bf.EXACT_METHOD_DESC,
        "image_digest": "sha256:cafebabe",
        "solver_version": "Elmer 9.0",
    }


def _make_family_records(
    *,
    fz_b0: float = -77.221452,
    fz_b1: float = -77.100000,
    fz_b2: float = -76.900000,
    bz_b0: float = -1.744407,
    bz_b1: float = -1.744000,
    bz_b2: float = -1.743500,
    include_g1: bool = False,
    fz_g1: float = -76.500000,
    include_g2: bool = False,
    fz_g2: float = -76.100000,
) -> list[dict[str, Any]]:
    records = [
        _make_record(tag="B0", maxwell_force_z=fz_b0, pole_exact_bz=bz_b0),
        _make_record(tag="B1", maxwell_force_z=fz_b1, pole_exact_bz=bz_b1),
        _make_record(tag="B2", maxwell_force_z=fz_b2, pole_exact_bz=bz_b2),
    ]
    if include_g1:
        records.append(_make_record(tag="G1", maxwell_force_z=fz_g1, pole_exact_bz=-1.744800))
    if include_g2:
        records.append(_make_record(tag="G2", maxwell_force_z=fz_g2, pole_exact_bz=-1.745100))
    return records


# ----------------------------------------------------------------- 1. build / guards / mesh


def test_constants_reexports_and_rung_extents() -> None:
    """Constants, re-exports, rung half-extents, and outer boxes match the study spec."""
    assert bf.STUDY == "boxfamily"
    assert bf.exact_surface_mean is round7.exact_surface_mean
    assert bf.compute_pole_field_metrics is round7.compute_pole_field_metrics
    assert bf.decorate_study_sif is round6.decorate_study_sif
    assert bf._require_finite_positive is round6._require_finite_positive
    assert bf.RUNG_SCALES == {"B0": 1.0, "B1": 0.8, "B2": 0.64, "G1": 1.2, "G2": 1.6}
    assert bf.RUNG_TAGS == ("B0", "B1", "B2", "G1", "G2")
    assert bf.SHRINK_TAGS == ("B0", "B1", "B2")
    assert bf.GROWTH_TAGS == ("G1", "G2")

    expected_h = {"B0": 0.25, "B1": 0.20, "B2": 0.16, "G1": 0.30, "G2": 0.40}
    for tag, h in expected_h.items():
        assert bf.rung_half_extent(tag) == pytest.approx(h, abs=1e-12)
        box = bf.expected_outer_box(tag)
        assert len(box) == 3
        for lo, hi in box:
            assert lo == pytest.approx(-h, abs=1e-12)
            assert hi == pytest.approx(h, abs=1e-12)
        assert bf.default_case_path(tag).name == f"team20-field-3000at-{tag.lower()}.json"

    for bad_tag in ("", "B3", "b0", "V1", None, 123):
        with pytest.raises(ValueError):
            bf.rung_half_extent(bad_tag)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bf.expected_outer_box(bad_tag)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bf.default_case_path(bad_tag)  # type: ignore[arg-type]


def test_build_case_dict_and_build_case_all_rungs() -> None:
    """build_case_dict alters only assembly.outer_box and preserves all other fields."""
    shipped = _load_shipped_dict()
    shipped_text = _load_shipped_text()
    snapshot = copy.deepcopy(shipped)

    for tag in bf.RUNG_TAGS:
        rung = bf.build_case_dict(shipped, tag)
        assert shipped == snapshot

        paths = bf.diff_paths(shipped, rung)
        expected_paths = [] if tag == "B0" else [("assembly", "outer_box")]
        assert paths == expected_paths

        h = bf.rung_half_extent(tag)
        assert rung["assembly"]["outer_box"] == [[-h, h], [-h, h], [-h, h]]
        assert rung["assembly"]["regions"] == shipped["assembly"]["regions"]
        assert rung["assembly"]["element_size"] == shipped["assembly"]["element_size"]
        for key in (
            "name",
            "description",
            "sources",
            "averages",
            "probes",
            "expected",
            "tolerance",
            "units",
            "frame",
            "schema",
        ):
            assert rung[key] == shipped[key]

        parsed = bf.build_case(shipped_text, tag)
        assert parsed.assembly is not None
        for (lo, hi), (elo, ehi) in zip(
            parsed.assembly.outer_box, bf.expected_outer_box(tag), strict=True
        ):
            assert lo == pytest.approx(elo, abs=1e-12)
            assert hi == pytest.approx(ehi, abs=1e-12)


def test_device_window_and_containment() -> None:
    """device_window matches the shipped assembly and check_containment enforces strict bounds."""
    shipped = _load_shipped_dict()
    shipped_case = Case.from_json(_load_shipped_text())
    expected_win = ((-0.0635, 0.0635), (-0.0375, 0.0375), (0.0, 0.15))

    assert bf.device_window(shipped["assembly"]["regions"]) == expected_win
    assert bf.device_window(shipped) == expected_win
    assert bf.device_window(shipped_case.assembly) == expected_win

    for tag in bf.RUNG_TAGS:
        res = bf.check_containment(bf.expected_outer_box(tag), shipped["assembly"]["regions"])
        assert res["ok"] is True
        assert res["violations"] == []
        assert res["margin_min_m"] > 0.0
        if tag == "B2":
            assert res["margin_min_m"] == pytest.approx(0.01, abs=1e-12)

    # Touching the wall at z = 0.150 must fail strictly and name yoke / z axis.
    touch = bf.check_containment(
        [[-0.15, 0.15], [-0.15, 0.15], [-0.15, 0.15]],
        shipped["assembly"]["regions"],
    )
    assert touch["ok"] is False
    assert touch["margin_min_m"] == pytest.approx(0.0, abs=1e-12)
    assert any("yoke" in v and "axis z" in v for v in touch["violations"])

    # Clipping box must fail.
    clip = bf.check_containment(
        [[-0.14, 0.14], [-0.14, 0.14], [-0.14, 0.14]],
        shipped["assembly"]["regions"],
    )
    assert clip["ok"] is False
    assert clip["margin_min_m"] < 0.0
    assert clip["violations"]

    # Malformed inputs raise ValueError.
    with pytest.raises(ValueError):
        bf.device_window([])
    with pytest.raises(ValueError):
        bf.device_window({"regions": [{"name": "bad", "boxes": [[0, 1, 0, 1, 0]]}]})
    with pytest.raises(ValueError):
        bf.check_containment([[-1, 1], [-1, 1]], shipped["assembly"]["regions"])
    with pytest.raises(ValueError):
        bf.check_containment([[1, -1], [-1, 1], [-1, 1]], shipped["assembly"]["regions"])
    with pytest.raises(ValueError):
        bf.check_containment([[-1, 1], [-1, 1], [-1, 1]], [])


def test_mesh_identity_guard_and_near_window_helpers() -> None:
    """Near-window grid lines and pole axial cell count stay identical across all five rungs."""
    shipped_text = _load_shipped_text()
    shipped_case = Case.from_json(shipped_text)
    engine = ElmerEngine()
    window = bf.device_window(shipped_case.assembly)

    base_lines = bf.round9.mesh_axis_lines(shipped_case, engine)
    base_near = bf.near_window_lines(base_lines, window)
    for ax in ("x", "y", "z"):
        assert len(base_near[ax]) > 0
        assert base_near[ax] == sorted(base_near[ax])

    for tag in bf.RUNG_TAGS:
        rung_case = bf.build_case(shipped_text, tag)
        mi = bf.mesh_identity_guard(shipped_case, rung_case, engine)
        assert mi["near_window_identical"] is True
        assert mi["pole_axial_cells"] == 25
        assert mi["base_pole_axial_cells"] == 25
        assert mi["elements"] > 0 and isinstance(mi["elements"], int)
        assert mi["nodes"] > 0 and isinstance(mi["nodes"], int)
        if tag == "B0":
            assert mi["elements"] == 68850
            assert mi["nodes"] == 74060
            assert mi["mesh_unchanged_from_shipped"] is True
        else:
            assert mi["mesh_unchanged_from_shipped"] is False
            rung_lines = bf.round9.mesh_axis_lines(rung_case, engine)
            assert not bf._axis_lines_equal(base_lines, rung_lines)

    # Tampered near-window line must fail and name the axis and differing coordinate.
    tampered_near = copy.deepcopy(base_near)
    mid = len(tampered_near["z"]) // 2
    tampered_near["z"][mid] += 1e-4
    with pytest.raises(ValueError, match=r"axis 'z'"):
        bf._compare_near_window_lines(base_near, tampered_near)

    # Extra line inside near window must fail.
    extra_near = copy.deepcopy(base_near)
    extra_near["x"].append(0.05)
    with pytest.raises(ValueError, match=r"axis 'x'"):
        bf._compare_near_window_lines(base_near, extra_near)

    # Changed pole_axial_cells must fail mesh_identity_guard.
    orig_measure = bf.round3.measure_mesh_stats

    def _fake_measure(mesh_info: Any) -> dict[str, Any]:
        stats = orig_measure(mesh_info)
        if abs(float(mesh_info["axis_lines"]["x"][0]) - (-0.20)) < 1e-9:
            stats["pole_axial_cells"] = 24
        return stats

    b1_case = bf.build_case(shipped_text, "B1")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bf.round3, "measure_mesh_stats", _fake_measure)
        with pytest.raises(ValueError, match="pole_axial_cells"):
            bf.mesh_identity_guard(shipped_case, b1_case, engine)


def test_write_rung_and_cli_build(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """write_rung and CLI build write valid rungs outside examples/ and refuse examples/."""
    shipped_path = _shipped_path()
    before_bytes = shipped_path.read_bytes()

    out_path = tmp_path / "nested" / "team20-b1.json"
    info = bf.write_rung(out_path, "B1")
    assert out_path.exists()
    assert info["tag"] == "B1"
    assert info["arm"] == "shrink"
    assert info["scale"] == pytest.approx(0.8, abs=1e-12)
    assert info["half_extent_m"] == pytest.approx(0.20, abs=1e-12)
    assert info["diff_paths"] == [("assembly", "outer_box")]
    assert info["containment"]["ok"] is True
    assert info["mesh_identity"]["near_window_identical"] is True
    assert info["mesh_identity"]["pole_axial_cells"] == 25
    loaded = Case.from_json(out_path.read_text(encoding="utf-8"))
    assert loaded.assembly is not None
    assert bf._outer_boxes_close(loaded.assembly.outer_box, [[-0.2, 0.2]] * 3)
    assert shipped_path.read_bytes() == before_bytes

    # Refuse overwriting shipped example directly.
    with pytest.raises(ValueError, match="refusing"):
        bf.write_rung(shipped_path, "B1")
    assert shipped_path.read_bytes() == before_bytes

    # Refuse writing inside examples/.
    in_examples = shipped_path.parent / "should-not-exist-round12.json"
    with pytest.raises(ValueError, match="example directory"):
        bf.write_rung(in_examples, "B1")
    assert not in_examples.exists()
    assert shipped_path.read_bytes() == before_bytes

    # CLI build success.
    cli_out = tmp_path / "cli-b1.json"
    rc = bf.main(["build", "--tag", "B1", "--out", str(cli_out)])
    stdout = capsys.readouterr().out
    assert rc == 0
    assert cli_out.exists()
    for token in ("B1", "0.2", "outer_box", "hexes=", "nodes=", "near_window_identical=True"):
        assert token in stdout
    assert shipped_path.read_bytes() == before_bytes

    # CLI build refusal pointing at shipped example.
    rc_bad = bf.main(["build", "--tag", "B1", "--out", str(shipped_path)])
    stderr = capsys.readouterr().err
    assert rc_bad == 1
    assert "ERROR:" in stderr
    assert shipped_path.read_bytes() == before_bytes

    # CLI build invalid tag -> argparse exit 2.
    with pytest.raises(SystemExit) as excinfo:
        bf.main(["build", "--tag", "BAD"])
    assert excinfo.value.code == 2


# ----------------------------------------------------------------- 2. records & analysis


def test_compute_yoke_mean_bz_metrics() -> None:
    """compute_yoke_mean_bz_metrics samples the declared 9x9 and refined 17x17 yoke grids."""
    case = bf.build_case(_load_shipped_text(), "B0")
    gx = np.array([-0.1, 0.0, 0.0385, 0.0635, 0.1], dtype=np.float64)
    gy = np.array([-0.05, -0.0125, 0.0125, 0.05], dtype=np.float64)
    gz = np.array([0.0, 0.05, 0.1, 0.2], dtype=np.float64)
    b_nodal = np.zeros((gx.size, gy.size, gz.size, 3), dtype=np.float64)
    b_nodal[:, :, :, 2] = 1.0 + 4.0 * gz[None, None, :]

    val, ref, rel = bf.compute_yoke_mean_bz_metrics(
        case, {"x": gx, "y": gy, "z": gz}, b_nodal.reshape(-1, 3)
    )
    assert val == pytest.approx(1.3, rel=1e-12)
    assert ref == pytest.approx(1.3, rel=1e-12)
    assert rel == pytest.approx(0.0, abs=1e-12)

    no_avg = replace(case, averages=tuple(a for a in case.averages if a.name != "yoke_mean_Bz"))
    with pytest.raises(ValueError, match="yoke_mean_Bz"):
        bf.compute_yoke_mean_bz_metrics(no_avg, {"x": gx, "y": gy, "z": gz}, b_nodal.reshape(-1, 3))


def test_format_record_block() -> None:
    """format_record_block displays all required fields and prints n/a for missing keys."""
    rec = _make_record(tag="B1")
    block = bf.format_record_block(rec)
    for token in (
        "=== TEAM 20 Round-12 Study [boxfamily]: B1 ===",
        "arm",
        "shrink",
        "0.8",
        "0.2 m",
        "outer_box",
        "geometry",
        "68850 hexes, 74060 nodes",
        "pole_axial_cells=25",
        "device_diff_paths",
        "containment_ok=True",
        "near_window_identical=True",
        "converged=True",
        "iterations=7",
        "4.783e-06",
        "-1.744407 T",
        "declared_9x5=-1.744406 T",
        "refined_17x9=-1.744575 T",
        "+0.850000 T",
        "-90.781160 N",
        "z=-77.221452 N",
        "refined_z=-77.225000 N",
        "quadrature_rel_delta=",
        "z_min",
        "z_max",
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "in_steel=False",
        "4.881562E+00 J",
        "6.250035E+00 J",
        "clearance_policy",
        "exact_method",
        "energy_method",
        "nodal_method",
        "sha256:cafebabe",
        "Elmer 9.0",
    ):
        assert token in block

    minimal = bf.format_record_block({"study": "boxfamily", "tag": "min"})
    assert "=== TEAM 20 Round-12 Study [boxfamily]: min ===" in minimal
    assert "n/a" in minimal


def test_spread_arithmetic_and_family_verdict() -> None:
    """Spread fractions, decision-rule ordering, boundaries, and errors behave as specified."""
    # Hand-computed fixture: B0=-100, B1=-98, B2=-99 -> spread=2, denom=100 -> 0.02
    hand = {
        "B0": {"tag": "B0", "maxwell_force_z": -100.0, "pole_exact_bz": -2.0},
        "B1": {"tag": "B1", "maxwell_force_z": -98.0, "pole_exact_bz": -1.998},
        "B2": {"tag": "B2", "maxwell_force_z": -99.0, "pole_exact_bz": -1.999},
    }
    sp = bf.spread_arithmetic(hand)
    assert sp["force"]["max"] == pytest.approx(-98.0, abs=1e-12)
    assert sp["force"]["min"] == pytest.approx(-100.0, abs=1e-12)
    assert sp["force"]["spread_n"] == pytest.approx(2.0, abs=1e-12)
    assert sp["force"]["denom_n"] == pytest.approx(100.0, abs=1e-12)
    assert sp["force"]["spread_frac"] == pytest.approx(0.02, abs=1e-12)
    assert sp["field"]["spread_t"] == pytest.approx(0.002, abs=1e-12)
    assert sp["field"]["denom_t"] == pytest.approx(2.0, abs=1e-12)
    assert sp["field"]["spread_frac"] == pytest.approx(0.001, abs=1e-12)

    # Boundary: force spread == 0.02 -> Partial
    v_partial_edge = bf.family_verdict(hand)
    assert v_partial_edge["rule"] == "partial"
    assert v_partial_edge["text"] == bf.VERDICT_PARTIAL

    # Ruled out: force < 0.02 and field < 0.005
    v_ruled_out = bf.family_verdict(
        _make_family_records(
            fz_b0=-100.0, fz_b1=-99.0, fz_b2=-98.5, bz_b0=-2.0, bz_b1=-1.996, bz_b2=-1.998
        )
    )
    assert v_ruled_out["rule"] == "ruled_out"
    assert v_ruled_out["text"] == bf.VERDICT_RULED_OUT
    assert v_ruled_out["force_spread_frac"] == pytest.approx(0.015, abs=1e-12)
    assert v_ruled_out["field_spread_frac"] == pytest.approx(0.002, abs=1e-12)

    # Boundary: force spread == 0.05 -> live_contributor
    v_live_edge = bf.family_verdict(
        _make_family_records(
            fz_b0=-100.0, fz_b1=-97.0, fz_b2=-95.0, bz_b0=-2.0, bz_b1=-2.0, bz_b2=-2.0
        )
    )
    assert v_live_edge["rule"] == "live_contributor"
    assert v_live_edge["text"] == bf.VERDICT_LIVE

    # Force > 0.05 with large field spread still reports live_contributor (rule order 1).
    v_live = bf.family_verdict(
        _make_family_records(
            fz_b0=-100.0, fz_b1=-94.0, fz_b2=-92.0, bz_b0=-2.0, bz_b1=-1.9, bz_b2=-1.8
        )
    )
    assert v_live["rule"] == "live_contributor"
    assert v_live["text"] == bf.VERDICT_LIVE

    # Boundary: force < 0.02 and field == 0.005 -> no_rule
    v_no_rule = bf.family_verdict(
        _make_family_records(
            fz_b0=-100.0, fz_b1=-99.5, fz_b2=-99.0, bz_b0=-2.0, bz_b1=-1.99, bz_b2=-1.995
        )
    )
    assert v_no_rule["rule"] == "no_rule"
    assert v_no_rule["text"] == bf.VERDICT_NO_RULE
    assert v_no_rule["field_spread_frac"] == pytest.approx(0.005, abs=1e-12)

    # Missing tags or fields or zero denominator -> ValueError.
    with pytest.raises(ValueError, match="B2"):
        bf.spread_arithmetic(_make_family_records()[:2])
    with pytest.raises(ValueError, match="maxwell_force_z"):
        bf.spread_arithmetic(
            [
                {"tag": "B0", "pole_exact_bz": -1.7},
                {"tag": "B1", "maxwell_force_z": -77.0, "pole_exact_bz": -1.7},
                {"tag": "B2", "maxwell_force_z": -76.0, "pole_exact_bz": -1.7},
            ]
        )
    with pytest.raises(ValueError, match="pole_exact_bz"):
        bf.spread_arithmetic(
            [
                {"tag": "B0", "maxwell_force_z": -77.0, "pole_exact_bz": -1.7},
                {"tag": "B1", "maxwell_force_z": -77.0},
                {"tag": "B2", "maxwell_force_z": -76.0, "pole_exact_bz": -1.7},
            ]
        )
    with pytest.raises(ValueError, match="non-zero"):
        bf.spread_arithmetic(_make_family_records(fz_b0=0.0, fz_b1=-1.0, fz_b2=-2.0))


def test_gate_arithmetic() -> None:
    """gate_arithmetic evaluates 54.4 N +/- 5% reference and rejects invalid inputs."""
    g_ref = bf.gate_arithmetic(54.4)
    assert g_ref["band_n"] == pytest.approx((51.68, 57.12), abs=1e-12)
    assert g_ref["rel_error"] == pytest.approx(0.0, abs=1e-12)
    assert g_ref["within_gate"] is True

    g_base = bf.gate_arithmetic(77.2215)
    assert g_base["rel_error"] == pytest.approx((77.2215 - 54.4) / 54.4, rel=1e-12)
    assert g_base["within_gate"] is False

    for bad in (-1.0, float("nan"), float("inf"), True, "54.4"):
        with pytest.raises(ValueError):
            bf.gate_arithmetic(bad)  # type: ignore[arg-type]


def test_b0_reproduction_check() -> None:
    """b0_reproduction_check checks exact ints, float tolerances, faces, and omits yoke_mean_bz."""
    b0 = _make_record(tag="B0")
    ok = bf.b0_reproduction_check(b0)
    assert ok["match"] is True
    assert ok["mismatches"] == []
    assert all(row["quantity"] != "yoke_mean_bz" for row in ok["rows"])

    # Exact integer mismatch.
    bad_el = dict(b0, elements=68851)
    res_el = bf.b0_reproduction_check(bad_el)
    assert res_el["match"] is False
    assert "elements" in res_el["mismatches"]

    # Tolerance boundary: pole_exact_bz (1e-6).
    within_bz = dict(b0, pole_exact_bz=bf.BASELINE["pole_exact_bz"] + 0.9e-6)
    assert bf.b0_reproduction_check(within_bz)["match"] is True
    outside_bz = dict(b0, pole_exact_bz=bf.BASELINE["pole_exact_bz"] + 1.1e-6)
    res_bz = bf.b0_reproduction_check(outside_bz)
    assert res_bz["match"] is False
    assert "pole_exact_bz" in res_bz["mismatches"]

    # Face tolerance boundary: 4-decimal z faces use 1e-4, 2-decimal side faces use 1e-2.
    bad_faces = copy.deepcopy(b0)
    bad_faces["maxwell_force_faces"]["z_min"] += 0.002
    res_face = bf.b0_reproduction_check(bad_faces)
    assert res_face["match"] is False
    assert "maxwell_force_faces.z_min" in res_face["mismatches"]

    side_within = copy.deepcopy(b0)
    side_within["maxwell_force_faces"]["x_min"] = 0.9244831628872241
    assert bf.b0_reproduction_check(side_within)["match"] is True

    side_outside = copy.deepcopy(b0)
    side_outside["maxwell_force_faces"]["x_min"] += 0.02
    res_side = bf.b0_reproduction_check(side_outside)
    assert res_side["match"] is False
    assert "maxwell_force_faces.x_min" in res_side["mismatches"]

    # Missing field counts as mismatch.
    missing = dict(b0)
    missing.pop("maxwell_force_z")
    res_miss = bf.b0_reproduction_check(missing)
    assert res_miss["match"] is False
    assert "maxwell_force_z" in res_miss["mismatches"]


def test_growth_direction() -> None:
    """growth_direction detects closes, widens, unchanged, G2, and absent growth arm."""
    no_g = bf.growth_direction(_make_family_records(include_g1=False))
    assert no_g["run"] is False
    assert "not run" in no_g["text"]

    closes = bf.growth_direction(
        _make_family_records(include_g1=True, fz_g1=-76.0, include_g2=True, fz_g2=-75.5)
    )
    assert closes["run"] is True
    assert closes["rungs"]["G1"]["direction"] == "closes"
    assert closes["rungs"]["G2"]["direction"] == "closes"
    assert closes["rungs"]["G1"]["fz_delta_n"] == pytest.approx(76.0 - 77.221452, abs=1e-9)

    widens = bf.growth_direction(_make_family_records(include_g1=True, fz_g1=-78.5))
    assert widens["rungs"]["G1"]["direction"] == "widens"

    same = bf.growth_direction(_make_family_records(include_g1=True, fz_g1=-77.221452))
    assert same["rungs"]["G1"]["direction"] == "unchanged"

    with pytest.raises(ValueError, match="maxwell_force_z"):
        bf.growth_direction(
            [
                {"tag": "B0", "maxwell_force_z": -77.221452},
                {"tag": "G1"},
            ]
        )


def test_analyse_family_sections_and_missing_optional_fields() -> None:
    """analyse_family prints all required sections, handles n/a optionals, and reports FAIL/errors."""
    records = _make_family_records(include_g1=True, fz_g1=-76.5)
    report = bf.analyse_family(records)
    for token in (
        "## TEAM 20 round-12 box-truncation family at fixed near mesh (3000 AT)",
        "### Family table",
        "### Maxwell pole_force_box per-face contributions",
        "### B0 reproduction check",
        "### Spread arithmetic and decision rule",
        "### Growth arm",
        "| B0 |",
        "| B1 |",
        "| B2 |",
        "| G1 |",
        "54.4 N",
        "[51.68, 57.12]",
        "| z_min |",
        "| z_max |",
        "| x_min |",
        "| x_max |",
        "| y_min |",
        "| y_max |",
        "| total |",
        "B0 reproduction: PASS",
        "denom |Fz(B0)|=",
        "denom |pole_exact_bz(B0)|=",
        f"verdict: {bf.VERDICT_RULED_OUT}",
        "direction=closes",
    ):
        assert token in report

    # Minimal records with only required fields print n/a without crashing.
    minimal = [
        {
            "study": "boxfamily",
            "tag": "B0",
            "maxwell_force_z": -77.221452,
            "pole_exact_bz": -1.744407,
        },
        {"study": "boxfamily", "tag": "B1", "maxwell_force_z": -77.1, "pole_exact_bz": -1.744},
        {"study": "boxfamily", "tag": "B2", "maxwell_force_z": -76.9, "pole_exact_bz": -1.7435},
    ]
    min_report = bf.analyse_family(minimal)
    assert "n/a" in min_report
    assert "B0 reproduction: FAIL" in min_report
    assert "growth arm: not run" in min_report

    # Missing B2 raises ValueError.
    with pytest.raises(ValueError, match="B2"):
        bf.analyse_family(records[:2])


def test_cli_help_and_analyse(tmp_path: Path) -> None:
    """CLI --help exits 0 for all subcommands; analyse validates inputs properly."""
    tool = str(TOOLS_DIR / "team20_box_family.py")
    for args in (["--help"], ["build", "--help"], ["run", "--help"], ["analyse", "--help"]):
        proc = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True)
        assert proc.returncode == 0, f"{args} failed: {proc.stderr}"

    valid = tmp_path / "records.json"
    valid.write_text(json.dumps(_make_family_records(include_g1=True)), encoding="utf-8")
    proc_ok = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(valid)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert f"verdict: {bf.VERDICT_RULED_OUT}" in proc_ok.stdout

    # Missing file -> exit 1 ERROR
    proc_missing = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(tmp_path / "absent.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 1
    assert "ERROR:" in proc_missing.stderr

    # Bad JSON -> exit 1 ERROR
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(bad_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert "ERROR:" in proc_bad.stderr

    # Empty list -> exit 1 ERROR
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    proc_empty = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(empty_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_empty.returncode == 1
    assert "ERROR:" in proc_empty.stderr

    # Missing B2 -> exit 1 ERROR
    partial_json = tmp_path / "partial.json"
    partial_json.write_text(json.dumps(_make_family_records()[:2]), encoding="utf-8")
    proc_partial = subprocess.run(
        [sys.executable, tool, "analyse", "--records", str(partial_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_partial.returncode == 1
    assert "ERROR:" in proc_partial.stderr


# ----------------------------------------------------------------- 3. run guards without Docker


def test_run_guards_without_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run validates guards before env gate / Docker and reports solver failures without retry."""
    shipped_path = _shipped_path()
    before_bytes = shipped_path.read_bytes()

    b1_path = tmp_path / "b1.json"
    bf.write_rung(b1_path, "B1")
    out_records = tmp_path / "boxfamily.json"

    def _forbid_docker(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("ensure_docker_image must not be called")

    monkeypatch.setattr(bf, "ensure_docker_image", _forbid_docker)

    # Without MAGWAVE_TEAM20_SOLVE=1 -> SKIP (exit 3), Docker untouched.
    monkeypatch.delenv("MAGWAVE_TEAM20_SOLVE", raising=False)
    rc_skip = bf.main(["run", "--tag", "B1", "--case", str(b1_path), "--out", str(out_records)])
    assert rc_skip == 3
    assert "SKIP:" in capsys.readouterr().out

    # With MAGWAVE_TEAM20_SOLVE=1 -> invalid inputs fail with exit 1 before Docker.
    monkeypatch.setenv("MAGWAVE_TEAM20_SOLVE", "1")

    rc_shipped = bf.main(
        ["run", "--tag", "B0", "--case", str(shipped_path), "--out", str(out_records)]
    )
    assert rc_shipped == 1
    assert "ERROR:" in capsys.readouterr().err

    absent_path = tmp_path / "missing.json"
    rc_absent = bf.main(
        ["run", "--tag", "B1", "--case", str(absent_path), "--out", str(out_records)]
    )
    assert rc_absent == 1
    assert "ERROR:" in capsys.readouterr().err

    bad_case = tmp_path / "bad-case.json"
    bad_case.write_text("{not valid json", encoding="utf-8")
    rc_bad = bf.main(["run", "--tag", "B1", "--case", str(bad_case), "--out", str(out_records)])
    assert rc_bad == 1
    assert "ERROR:" in capsys.readouterr().err

    rc_iters = bf.main(
        [
            "run",
            "--tag",
            "B1",
            "--case",
            str(b1_path),
            "--out",
            str(out_records),
            "--max-iterations",
            "0",
        ]
    )
    assert rc_iters == 1
    assert "ERROR:" in capsys.readouterr().err

    # Mismatched outer_box: B1 case run as --tag B2.
    rc_mismatch = bf.main(["run", "--tag", "B2", "--case", str(b1_path), "--out", str(out_records)])
    assert rc_mismatch == 1
    assert "ERROR:" in capsys.readouterr().err

    # Mutated device box (diff path outside assembly.outer_box).
    mutated_dev = _load_shipped_dict()
    mutated_dev["assembly"]["outer_box"] = bf.expected_outer_box("B1")
    mutated_dev["assembly"]["regions"][0]["boxes"][0][0] = -0.0124
    mutated_dev_path = tmp_path / "mutated-dev.json"
    mutated_dev_path.write_text(json.dumps(mutated_dev), encoding="utf-8")
    rc_dev = bf.main(
        ["run", "--tag", "B1", "--case", str(mutated_dev_path), "--out", str(out_records)]
    )
    assert rc_dev == 1
    assert "ERROR:" in capsys.readouterr().err

    # Containment failure (outer_box touches top yoke at z = 0.15).
    bad_cont = _load_shipped_dict()
    bad_cont["assembly"]["outer_box"] = [[-0.15, 0.15], [-0.15, 0.15], [-0.15, 0.15]]
    bad_cont_path = tmp_path / "bad-cont.json"
    bad_cont_path.write_text(json.dumps(bad_cont), encoding="utf-8")
    rc_cont = bf.main(
        ["run", "--tag", "B1", "--case", str(bad_cont_path), "--out", str(out_records)]
    )
    assert rc_cont == 1
    err_cont = capsys.readouterr().err
    assert "ERROR:" in err_cont
    assert "containment" in err_cont

    # ElmerUnavailableError -> SKIP (exit 3).
    def _unavailable(*_args: Any, **_kwargs: Any) -> None:
        raise bf.ElmerUnavailableError("no docker")

    monkeypatch.setattr(bf, "ensure_docker_image", _unavailable)
    rc_unavail = bf.main(["run", "--tag", "B1", "--case", str(b1_path), "--out", str(out_records)])
    assert rc_unavail == 3
    assert "SKIP:" in capsys.readouterr().out

    # Segfault exit 139 and timeout reporting without real Docker.
    monkeypatch.setattr(bf, "ensure_docker_image", lambda *_a, **_kw: None)
    monkeypatch.setattr(bf, "image_digest", lambda *_a, **_kw: "sha256:fake")

    def _fake_segfault(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        vol_arg = cmd[cmd.index("-v") + 1]
        workdir = Path(vol_arg.split(":", 1)[0])
        (workdir / "solve.log").write_text("MUMPS segfault banner", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 139, stdout="", stderr="segfault")

    monkeypatch.setattr(bf.subprocess, "run", _fake_segfault)
    rc_seg = bf.main(["run", "--tag", "B1", "--case", str(b1_path), "--out", str(out_records)])
    err_seg = capsys.readouterr().err
    assert rc_seg == 1
    assert "exit code 139" in err_seg
    assert "hexes=" in err_seg
    assert "nodes=" in err_seg
    assert "MUMPS segfault banner" in err_seg

    def _fake_timeout(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 7200)

    monkeypatch.setattr(bf.subprocess, "run", _fake_timeout)
    rc_to = bf.main(["run", "--tag", "B1", "--case", str(b1_path), "--out", str(out_records)])
    err_to = capsys.readouterr().err
    assert rc_to == 1
    assert "timed out after 7200 s" in err_to
    assert "hexes=" in err_to
    assert "nodes=" in err_to

    assert not out_records.exists()
    assert shipped_path.read_bytes() == before_bytes
