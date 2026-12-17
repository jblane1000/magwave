"""Offscreen M8 Phase C-1 layout structure tests (PRD FR-061, Direction A).

Asserts the structural rebuild of MainWindow:
- QTreeWidget browser with 5 counted expandable nodes ending in Problems
- 4-column components table with the role combo folded into column 1
- Centre 3D Field View panel with untouched FieldViewport
- Right Inspector ordered Visualisation -> Provenance -> Solve
- Toolbar with the three real actions and live solved pill
- Absence of any timeline strip
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

if sys.platform.startswith("linux") and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")

from PySide6 import QtCore, QtWidgets

from magwave.benchmarks import load_corpus
from magwave.cases import Case, Coil, ExpectedValue, Magnet, Probe
from magwave.gui import MainWindow, Steel, with_component

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "solve-dipole.json"
CORPUS = {case.name: case for case in load_corpus()}

EXPECTED_TREE_TITLES = [
    "Case",
    "Components / Role Assignment",
    "Probes",
    "Expected Values",
    "Validation & Solver Problems",
]


def _pump() -> None:
    app = QtWidgets.QApplication.instance()
    if app is not None:
        for _ in range(10):
            app.processEvents()


def test_browser_tree_structure_and_node_order(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    assert hasattr(window, "browser_tree")
    assert isinstance(window.browser_tree, QtWidgets.QTreeWidget)
    assert window.isAncestorOf(window.browser_tree)

    assert window.browser_tree.topLevelItemCount() == 5
    titles = [window.browser_tree.topLevelItem(i).text(0) for i in range(5)]
    assert titles == EXPECTED_TREE_TITLES
    assert titles[-1] == "Validation & Solver Problems"

    for i in range(5):
        item = window.browser_tree.topLevelItem(i)
        assert item.childCount() >= 1
        assert item.isExpanded() is True

    assert isinstance(window.browser_stack, QtWidgets.QStackedWidget)
    assert window.browser_stack.count() == 5
    # Default selection after load is Components (index 1)
    assert window.browser_stack.currentIndex() == 1

    for page_idx in range(5):
        window.browser_tree.setCurrentItem(window.browser_tree.topLevelItem(page_idx))
        assert window.browser_stack.currentIndex() == page_idx


def test_browser_tree_counts_reflect_live_state(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    case_item = window.browser_tree.topLevelItem(0)
    comp_item = window.browser_tree.topLevelItem(1)
    probe_item = window.browser_tree.topLevelItem(2)
    exp_item = window.browser_tree.topLevelItem(3)
    prob_item = window.browser_tree.topLevelItem(4)

    assert case_item.text(1) == "dipole_axis_Bz"
    assert comp_item.text(1) == "1"
    assert probe_item.text(1) == "1"
    assert exp_item.text(1) == "1"
    assert prob_item.text(1) == "0"
    assert comp_item.child(0).text(0) == "m1"
    assert probe_item.child(0).text(0) == "probe #0"
    assert exp_item.child(0).text(0) == "dipole_B"
    assert prob_item.childCount() == 1
    assert prob_item.child(0).text(0) == "No problems"

    # Multi-component case shows the matching component count and children
    multi_case = Case(
        name="two_source_layout",
        description="Cuboid magnet plus circular loop",
        sources=("unit test",),
        components=(
            Magnet(
                kind="cuboid",
                dims={"size_x": 0.02, "size_y": 0.02, "size_z": 0.01},
                br=(0.0, 0.0, 1.2),
                name="drive_magnet",
            ),
            Coil(
                kind="loop",
                dims={"radius": 0.05},
                current=2.0,
                turns=10,
                center=(0.0, 0.0, 0.03),
                name="sense_coil",
            ),
        ),
        probes=(Probe(point=(0.0, 0.0, 0.06), quantity="B", component="z"),),
        expected=(
            ExpectedValue(
                check="dipole_B",
                quantity="Bz",
                value=1.0e-3,
                unit="T",
                tolerance=1e-3,
                source="unit test",
            ),
        ),
    )
    multi_win = MainWindow(multi_case)
    qtbot.addWidget(multi_win)
    multi_comp_item = multi_win.browser_tree.topLevelItem(1)
    assert multi_comp_item.text(1) == "2"
    assert multi_comp_item.childCount() == 2
    assert [multi_comp_item.child(i).text(0) for i in range(2)] == [
        "drive_magnet",
        "sense_coil",
    ]

    # Capability-gap case raises Problems count and updates child items + Solve status honestly
    steel_case = with_component(
        CORPUS["cuboid_axis_Bz"],
        Steel(kind="cuboid", name="pole_steel"),
    )
    steel_win = MainWindow(steel_case)
    qtbot.addWidget(steel_win)
    assert steel_win.run_case() is None
    assert len(steel_win.problems) >= 1
    steel_prob_item = steel_win.browser_tree.topLevelItem(4)
    assert steel_prob_item.text(1) == str(len(steel_win.problems))
    assert steel_prob_item.childCount() == len(steel_win.problems)
    assert "Failed" in steel_win.solve_status_label.text()
    assert steel_win.solve_probe_label.text() == "—"


def test_components_table_four_columns_with_embedded_role_combo(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    assert window.components_table.columnCount() == 4
    headers = [window.components_table.horizontalHeaderItem(c).text() for c in range(4)]
    assert headers == ["Name", "Role", "Kind", "Parameters (SI)"]

    role_item = window.components_table.item(0, 1)
    assert role_item is not None
    assert role_item.text() == "dipole"
    role_combo = window.components_table.cellWidget(0, 1)
    assert isinstance(role_combo, QtWidgets.QComboBox)
    assert role_combo.currentData() == "dipole"

    cuboid_win = MainWindow(CORPUS["cuboid_axis_Bz"])
    qtbot.addWidget(cuboid_win)
    assert cuboid_win.assign_role(0, "cylinder") is True
    assert cuboid_win.components_table.item(0, 1).text() == "magnet"
    assert cuboid_win.components_table.item(0, 2).text() == "cylinder"
    updated_combo = cuboid_win.components_table.cellWidget(0, 1)
    assert isinstance(updated_combo, QtWidgets.QComboBox)
    assert updated_combo.currentData() == "magnet:cylinder"


def test_inspector_contains_fr051_provenance_and_solve_in_order(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)
    window.show()
    _pump()

    assert hasattr(window, "inspector")
    assert window.isAncestorOf(window.inspector)

    for ctrl in (
        window.slice_checkbox,
        window.slice_axis_combo,
        window.slice_offset_spin,
        window.streamlines_checkbox,
        window.iso_checkbox,
        window.iso_value_spin,
        window.engine_id_label,
        window.engine_version_label,
        window.rung_label,
        window.method_label,
        window.solve_status_label,
        window.solve_probe_label,
        window.solve_expected_label,
        window.solve_check_label,
    ):
        assert window.inspector.isAncestorOf(ctrl)

    assert window.iso_value_spin.specialValueText() == "auto"
    assert window.iso_value_spin.value() == 0.0

    # Verify visual top-to-bottom section order: Visualisation -> Provenance -> Solve
    vis_top = window.visual_section.mapTo(window.inspector, QtCore.QPoint(0, 0)).y()
    prov_top = window.provenance_section.mapTo(window.inspector, QtCore.QPoint(0, 0)).y()
    solve_top = window.solve_section.mapTo(window.inspector, QtCore.QPoint(0, 0)).y()
    assert vis_top < prov_top < solve_top


def test_toolbar_actions_and_solved_pill(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    assert hasattr(window, "toolbar")
    assert window.isAncestorOf(window.toolbar)

    for btn, expected_text in (
        (window.open_button, "Open Case..."),
        (window.run_button, "Run"),
        (window.export_button, "Export Report..."),
    ):
        assert window.toolbar.isAncestorOf(btn)
        assert btn.text() == expected_text

    assert isinstance(window.run_button, QtWidgets.QPushButton)
    assert window.run_button.isEnabled() is True

    assert window.toolbar.isAncestorOf(window.solved_pill)
    assert window.solved_pill.text() == "Not solved"

    assert window.document_tab_label.text() == "dipole_axis_Bz"
    assert "magpylib" in window.engine_chip_label.text()
    assert "second-code" in window.rung_chip_label.text()

    assert window.run_case() is not None
    pill_text = window.solved_pill.text()
    assert "Solved" in pill_text
    assert "1.6e-06" in pill_text


def test_solve_summary_updates_before_and_after_run(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    assert window.solve_status_label.text() == "Not solved"
    assert window.solve_probe_label.text() == "—"
    assert window.solve_expected_label.text() == "—"
    assert window.solve_check_label.text() == "—"

    assert window.run_case() is not None
    assert window.solve_status_label.text() == "Solved"
    assert "1.6e-06" in window.solve_probe_label.text()
    assert "T" in window.solve_probe_label.text()
    assert "1.6e-06" in window.solve_expected_label.text()
    assert "dipole_B" in window.solve_check_label.text()


def test_no_timeline_widget_present(qtbot) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    assert not hasattr(window, "timeline")
    for label in window.findChildren(QtWidgets.QLabel):
        assert label.text().strip().lower() != "timeline"
    for box in window.findChildren(QtWidgets.QGroupBox):
        assert box.title().strip().lower() != "timeline"
    for widget in window.findChildren(QtWidgets.QWidget):
        assert widget.objectName().strip().lower() != "timeline"
