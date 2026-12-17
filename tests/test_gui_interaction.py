"""Offscreen M8 Phase B viewport interaction tests (PRD FR-061).

Exercises pure pick functions, viewport selection & highlight, viewport role
assignment (permitted and forbidden), parameter editing & re-running, invalid
parameter refusals, and bit-identical unchanged re-runs.
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

if sys.platform.startswith("linux") and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")

import pyvista as pv
from PySide6 import QtCore

from magwave.benchmarks import load_corpus
from magwave.cases import Case, Coil, Dipole, ExpectedValue, Magnet, Probe
from magwave.gui import (
    _DEFAULT_COMPONENT_COLOR,
    _DEFAULT_COMPONENT_OPACITY,
    _SELECTED_COMPONENT_COLOR,
    _SELECTED_COMPONENT_OPACITY,
    MainWindow,
    Steel,
    _component_mesh,
    pick_component,
    pick_component_along_ray,
    with_component,
)
from magwave.results import write_results

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "solve-dipole.json"
CORPUS = {case.name: case for case in load_corpus()}


def test_pick_component_point_dipole_and_miss() -> None:
    dipole = Dipole(moment=(0.0, 0.0, 1.0), center=(0.0, 0.0, 0.0), name="m1")
    meshes = [("m1", _component_mesh(pv, dipole))]

    assert pick_component(meshes, (0.0, 0.0, 0.0)) == 0
    assert pick_component(meshes, (0.01, 0.0, 0.0)) == 0
    assert pick_component(meshes, (0.035, 0.0, 0.0)) is None
    assert pick_component(meshes, (0.0, 0.0, 0.5)) is None
    assert pick_component(meshes, (float("nan"), 0.0, 0.0)) is None


def test_pick_component_two_components_solid_and_open_loop() -> None:
    cuboid = Magnet(
        kind="cuboid",
        dims={"size_x": 0.02, "size_y": 0.02, "size_z": 0.02},
        br=(0.0, 0.0, 1.2),
        center=(0.0, 0.0, 0.0),
        name="drive_magnet",
    )
    loop = Coil(
        kind="loop",
        dims={"radius": 0.05},
        current=2.0,
        turns=10,
        center=(0.0, 0.0, 0.1),
        name="sense_loop",
    )
    meshes = [
        ("drive_magnet", _component_mesh(pv, cuboid)),
        ("sense_loop", _component_mesh(pv, loop)),
    ]

    assert pick_component(meshes, (0.0, 0.0, 0.0)) == 0
    assert pick_component(meshes, (0.05, 0.0, 0.1)) == 1
    assert pick_component(meshes, (0.0, 0.0, 0.05)) is None
    assert pick_component(meshes, (0.0, 0.0, 0.5)) is None

    cylinder = Magnet(
        kind="cylinder",
        dims={"radius": 0.015, "length": 0.02},
        br=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.1),
        name="cyl_magnet",
    )
    solid_meshes = [
        ("drive_magnet", _component_mesh(pv, cuboid)),
        ("cyl_magnet", _component_mesh(pv, cylinder)),
    ]
    assert pick_component(solid_meshes, (0.0, 0.0, 0.0)) == 0
    assert pick_component(solid_meshes, (0.0, 0.0, 0.1)) == 1
    assert pick_component(solid_meshes, (0.0, 0.0, 0.05)) is None


def test_pick_component_along_ray_hits_nearest_and_misses_away() -> None:
    dipole = Dipole(moment=(0.0, 0.0, 1.0), center=(0.0, 0.0, 0.0), name="m1")
    meshes = [("m1", _component_mesh(pv, dipole))]

    assert pick_component_along_ray(meshes, (-0.5, 0.0, 0.0), (1.0, 0.0, 0.0)) == 0
    assert pick_component_along_ray(meshes, (-0.5, 0.0, 0.0), (-1.0, 0.0, 0.0)) is None
    assert pick_component_along_ray(meshes, (-0.5, 0.2, 0.0), (1.0, 0.0, 0.0)) is None
    assert pick_component_along_ray(meshes, (-0.5, 0.0, 0.0), (0.0, 0.0, 0.0)) is None

    c0 = Magnet(
        kind="cuboid",
        dims={"size_x": 0.02, "size_y": 0.02, "size_z": 0.02},
        br=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.0),
        name="near_box",
    )
    c1 = Magnet(
        kind="cylinder",
        dims={"radius": 0.015, "length": 0.02},
        br=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.2),
        name="far_cyl",
    )
    pair = [("near_box", _component_mesh(pv, c0)), ("far_cyl", _component_mesh(pv, c1))]
    assert pick_component_along_ray(pair, (0.0, 0.0, -0.5), (0.0, 0.0, 1.0)) == 0
    assert pick_component_along_ray(pair, (0.0, 0.0, 0.5), (0.0, 0.0, -1.0)) == 1


def test_viewport_pick_selects_component_syncs_table_and_highlights_mesh(qtbot) -> None:
    class _RecordingPlotter:
        def __init__(self) -> None:
            self.mesh_calls: list[dict[str, Any]] = []

        def add_mesh(self, mesh: Any, **kwargs: Any) -> None:
            self.mesh_calls.append({"mesh": mesh, **kwargs})

        def add_axes(self) -> None:
            return None

        def reset_camera(self) -> None:
            return None

    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    picked_signals: list[int] = []
    window.viewport.componentPicked.connect(picked_signals.append)

    assert window.selected_component_index is None
    assert window.viewport.selected_component_index is None
    assert window.viewport.component_style(0) == (
        _DEFAULT_COMPONENT_COLOR,
        _DEFAULT_COMPONENT_OPACITY,
    )

    picked = window.viewport.handle_pick_point((0.0, 0.0, 0.0))
    assert picked == 0
    assert picked_signals == [0]
    assert window.selected_component_index == 0
    assert window.viewport.selected_component_index == 0
    assert window.components_table.currentRow() == 0
    assert any(idx.row() == 0 for idx in window.components_table.selectedIndexes())
    assert window.viewport.component_style(0) == (
        _SELECTED_COMPONENT_COLOR,
        _SELECTED_COMPONENT_OPACITY,
    )

    rec_selected = _RecordingPlotter()
    window.viewport._populate_plotter(rec_selected, include_overlays=False)
    assert len(rec_selected.mesh_calls) == 1
    assert rec_selected.mesh_calls[0]["color"] == _SELECTED_COMPONENT_COLOR
    assert rec_selected.mesh_calls[0]["opacity"] == _SELECTED_COMPONENT_OPACITY

    # Clicking empty space clears selection and restores default colour
    assert window.viewport.handle_pick_point((1.0, 1.0, 1.0)) is None
    assert picked_signals == [0, -1]
    assert window.selected_component_index is None
    assert window.viewport.selected_component_index is None
    assert window.components_table.selectedIndexes() == []

    rec_unselected = _RecordingPlotter()
    window.viewport._populate_plotter(rec_unselected, include_overlays=False)
    assert rec_unselected.mesh_calls[0]["color"] == _DEFAULT_COMPONENT_COLOR
    assert rec_unselected.mesh_calls[0]["opacity"] == _DEFAULT_COMPONENT_OPACITY

    # Ray pick selects through the exact same signal/slot chain
    assert window.viewport.handle_pick_ray((-0.5, 0.0, 0.0), (1.0, 0.0, 0.0)) == 0
    assert window.selected_component_index == 0
    assert window.components_table.currentRow() == 0


def test_viewport_role_assignment_shares_validation_and_refusals(qtbot) -> None:
    window = MainWindow(CORPUS["cuboid_axis_Bz"])
    qtbot.addWidget(window)

    assert window.viewport.handle_pick_point((0.0, 0.0, 1.4)) == 0
    assert window.run_case() is not None
    assert window.viewport_role_combo.currentData() == "magnet:cuboid"

    assert window.assign_role_from_viewport("magnet:cylinder") is True
    assert isinstance(window.case.components[0], Magnet)
    assert window.case.components[0].kind == "cylinder"
    assert window.components_table.item(0, 2).text() == "cylinder"
    assert window.viewport_role_combo.currentData() == "magnet:cylinder"
    assert window.result is None

    # Forbidden change through the viewport handler must refuse identically to the table handler
    assert window.assign_role_from_viewport("steel:permeable") is False
    assert window.case.components[0].kind == "cylinder"
    assert window.viewport_role_combo.currentData() == "magnet:cylinder"
    assert any(p.code == "E_ROLE_FORBIDDEN" for p in window.problems)
    viewport_problems = window.problems
    viewport_messages = window.problem_messages()

    assert window.assign_role(0, "steel:permeable") is False
    assert [p.code for p in window.problems] == [p.code for p in viewport_problems]
    assert window.problem_messages() == viewport_messages


def test_edit_dipole_moment_reruns_to_closed_form(qtbot) -> None:
    # Closed form for point dipole m = (0, 0, mz) A m^2 at origin, on-axis at z = 0.5 m:
    # Bz = (mu0 / (4 * pi)) * (2 * mz / z^3) = 1e-7 * 2 * mz / 0.125 = 1.6e-6 * mz T.
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    assert window.viewport.handle_pick_point((0.0, 0.0, 0.0)) == 0
    initial_res = window.run_case()
    assert initial_res is not None
    assert abs(window.shown_probe_values()[0] - 1.6e-6) <= 1e-9

    assert window.update_component(0, {"moment": (0.0, 0.0, 2.0)}) is True
    assert window.result is None
    assert window.shown_probe_values() == ()
    assert window.case.components[0].moment == (0.0, 0.0, 2.0)

    edited_res = window.run_case()
    assert edited_res is not None
    solved_2 = window.shown_probe_values()[0]
    expected_2 = 3.2e-6
    err_2 = abs(solved_2 - expected_2)
    assert err_2 <= 1e-9, (
        f"edited dipole mz=2.0 solved {solved_2!r} T vs expected {expected_2!r} T (err={err_2!r})"
    )

    # Also drive the real Apply Parameters button through Qt
    window.param_moment_z.setValue(3.0)
    qtbot.mouseClick(window.apply_params_button, QtCore.Qt.MouseButton.LeftButton)
    assert window.case.components[0].moment == (0.0, 0.0, 3.0)
    res_3 = window.run_case()
    assert res_3 is not None
    solved_3 = window.shown_probe_values()[0]
    expected_3 = 4.8e-6
    err_3 = abs(solved_3 - expected_3)
    assert err_3 <= 1e-9, (
        f"Apply button mz=3.0 solved {solved_3!r} T vs expected {expected_3!r} T (err={err_3!r})"
    )


def test_edit_magnet_and_coil_parameters_via_editor(qtbot) -> None:
    case = Case(
        name="magnet_coil_edit",
        description="Edit magnet Br and coil current/turns",
        sources=("unit test",),
        components=(
            Magnet(
                kind="cuboid",
                dims={"size_x": 0.02, "size_y": 0.02, "size_z": 0.02},
                br=(0.0, 0.0, 1.0),
                center=(0.0, 0.0, 0.0),
                name="mag0",
            ),
            Coil(
                kind="loop",
                dims={"radius": 0.05},
                current=1.0,
                turns=2,
                center=(0.0, 0.0, 0.1),
                name="coil1",
            ),
        ),
        probes=(Probe(point=(0.0, 0.0, 0.2), quantity="B", component="z"),),
        expected=(
            ExpectedValue(
                check="dipole_B",
                quantity="Bz",
                value=1.0e-4,
                unit="T",
                tolerance=1.0e-2,
                source="unit test",
            ),
        ),
    )
    window = MainWindow(case)
    qtbot.addWidget(window)

    assert window.viewport.handle_pick_point((0.0, 0.0, 0.0)) == 0
    window.param_br_z.setValue(1.5)
    assert window.apply_selected_component_params() is True
    assert window.case.components[0].br == (0.0, 0.0, 1.5)

    assert window.viewport.handle_pick_point((0.05, 0.0, 0.1)) == 1
    window.param_coil_current.setValue(4.5)
    window.param_coil_turns.setValue(8)
    window.param_center_z.setValue(0.12)
    assert window.apply_selected_component_params() is True
    assert window.case.components[1].current == 4.5
    assert window.case.components[1].turns == 8
    assert window.case.components[1].center == (0.0, 0.0, 0.12)


def test_invalid_parameter_edit_refused_leaves_case_and_result_untouched(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    before_result = window.run_case()
    assert before_result is not None
    before_case = window.case
    before_values = window.shown_probe_values()

    for bad_updates in (
        {"moment": (0.0, 0.0, float("nan"))},
        {"moment": (0.0, float("inf"), 1.0)},
        {"center": (1.0, 2.0)},
        {"bogus_field": 42.0},
    ):
        assert window.update_component(0, bad_updates) is False
        assert window.case == before_case
        assert window.result is before_result
        assert window.shown_probe_values() == before_values
        assert any(p.code == "E_PARAM_INVALID" for p in window.problems)
        assert any("E_PARAM_INVALID" in msg for msg in window.problem_messages())

    # Coil turns < 1 is also refused via E_PARAM_INVALID
    coil_window = MainWindow(CORPUS["loop_axis_Bz"])
    qtbot.addWidget(coil_window)
    coil_before = coil_window.case
    assert coil_window.update_component(0, {"turns": 0}) is False
    assert coil_window.case == coil_before
    assert any(p.code == "E_PARAM_INVALID" for p in coil_window.problems)

    # Non-editable placeholder Steel refuses cleanly with E_PARAM_INVALID
    steel_window = MainWindow(
        with_component(CORPUS["cuboid_axis_Bz"], Steel(kind="cuboid", name="steel0"))
    )
    qtbot.addWidget(steel_window)
    assert steel_window.update_component(0, {"center": (0.0, 0.0, 0.01)}) is False
    assert any(p.code == "E_PARAM_INVALID" for p in steel_window.problems)


def test_unchanged_case_reruns_bit_identical(qtbot, tmp_path: Path) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    res1 = window.run_case()
    assert res1 is not None
    val1 = window.shown_probe_values()[0]
    caps = window.engine.capabilities()
    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    r1.mkdir()
    r2.mkdir()
    json1, csv1 = write_results(EXAMPLE, window.case, caps, res1.samples, results_dir=r1)

    # Edit and restore the exact original moment, then re-run
    assert window.update_component(0, {"moment": (0.0, 0.0, 2.0)}) is True
    assert window.update_component(0, {"moment": (0.0, 0.0, 1.0)}) is True
    res2 = window.run_case()
    assert res2 is not None
    val2 = window.shown_probe_values()[0]
    json2, csv2 = write_results(EXAMPLE, window.case, caps, res2.samples, results_dir=r2)

    assert struct.pack("!d", val1) == struct.pack("!d", val2)
    assert repr(val1) == repr(val2)
    assert json1.read_bytes() == json2.read_bytes()
    assert csv1.read_bytes() == csv2.read_bytes()
