"""Offscreen FR-051 field visualisation tests (slice plane, streamlines, |B| iso-surfaces)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

if sys.platform.startswith("linux") and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")

import pyvista as pv
from PySide6 import QtWidgets

from magwave.benchmarks import load_corpus
from magwave.cases import Case
from magwave.engines import Fem2dEngine, MagpylibEngine
from magwave.gui import (
    IMPLEMENTED_VISUALS,
    ISO_AUTO_PERCENTILE,
    MainWindow,
    _unimplemented_visuals_notice,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "solve-dipole.json"
CORPUS = {case.name: case for case in load_corpus()}


def _pump() -> None:
    app = QtWidgets.QApplication.instance()
    if app is not None:
        for _ in range(10):
            app.processEvents()


def test_slice_values_match_engine_sample(qtbot) -> None:
    case = CORPUS["cylinder_axis_Bz"]
    window = MainWindow(case)
    qtbot.addWidget(window)

    window.slice_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert isinstance(vp.slice_mesh, pv.StructuredGrid)
    assert vp.slice_points is not None
    assert vp.slice_values is not None
    assert len(vp.slice_points) == 41 * 41
    assert len(vp.slice_values) == len(vp.slice_points)

    expected = np.linalg.norm(MagpylibEngine().sample(case, vp.slice_points), axis=1)
    np.testing.assert_allclose(vp.slice_values, expected, rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(vp.slice_mesh.point_data["B_magnitude"], vp.slice_values)
    np.testing.assert_array_equal(np.asarray(vp.slice_mesh.points, dtype=float), vp.slice_points)

    expected_z = float(window.slice_offset_spin.value())
    np.testing.assert_allclose(vp.slice_points[:, 2], expected_z, rtol=0.0, atol=1e-12)


def test_axisymmetric_slice_symmetry_and_unit_title(qtbot) -> None:
    case = CORPUS["cylinder_axis_Bz"]
    window = MainWindow(case)
    qtbot.addWidget(window)

    x_idx = window.slice_axis_combo.findData("x")
    assert x_idx >= 0
    window.slice_axis_combo.setCurrentIndex(x_idx)
    window.slice_offset_spin.setValue(0.0)
    window.slice_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert vp.slice_scalar_bar_title == "|B| (T)"
    assert vp.slice_points is not None
    assert vp.slice_values is not None

    np.testing.assert_allclose(vp.slice_points[:, 0], 0.0, rtol=0.0, atol=1e-12)
    coords = vp.slice_points.reshape(41, 41, 3)
    values = vp.slice_values.reshape(41, 41)

    # Grid columns vary y symmetrically around 0 at fixed z.
    np.testing.assert_allclose(coords[:, :, 1], -coords[:, ::-1, 1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coords[:, :, 2], coords[:, ::-1, 2], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        values,
        values[:, ::-1],
        rtol=1e-9,
        atol=1e-12 * float(np.max(values)),
    )


def test_streamlines_follow_engine_field_direction(qtbot) -> None:
    case = Case.from_json(EXAMPLE.read_text(encoding="utf-8"))
    window = MainWindow(case)
    qtbot.addWidget(window)

    window.streamlines_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert isinstance(vp.streamline_mesh, pv.PolyData)
    assert vp.streamline_mesh.n_points > 0
    assert len(vp.streamline_mesh.lines) > 0

    lines = np.asarray(vp.streamline_mesh.lines, dtype=int)
    n_pts = int(lines[0])
    assert n_pts >= 2
    i0, i1 = int(lines[1]), int(lines[2])

    pts = np.asarray(vp.streamline_mesh.points, dtype=float)
    seg = pts[i1] - pts[i0]
    seg_dir = seg / float(np.linalg.norm(seg))

    b_vec = MagpylibEngine().sample(case, pts[i0].reshape(1, 3))[0]
    b_dir = b_vec / float(np.linalg.norm(b_vec))
    assert float(np.dot(seg_dir, b_dir)) > 0.9


def test_iso_surface_matches_volume_sample_and_bounds(qtbot) -> None:
    case = CORPUS["cylinder_axis_Bz"]
    window = MainWindow(case)
    qtbot.addWidget(window)

    window.iso_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert vp.volume_points is not None
    assert vp.volume_values is not None
    assert vp.volume_points.shape == (9261, 3)

    expected = np.linalg.norm(MagpylibEngine().sample(case, vp.volume_points), axis=1)
    np.testing.assert_allclose(vp.volume_values, expected, rtol=1e-12, atol=0.0)

    vmin = float(np.min(vp.volume_values))
    vmax = float(np.max(vp.volume_values))
    target = round(float(np.percentile(vp.volume_values, 75)), 6)
    assert vmin < target < vmax

    window.iso_value_spin.setValue(target)
    _pump()

    assert vp.iso_value == pytest.approx(target, rel=0.0, abs=1e-9)
    assert vp.iso_scalar_bar_title == "|B| (T)"
    assert isinstance(vp.iso_mesh, pv.PolyData)
    assert vp.iso_mesh.n_points > 0
    assert vp.iso_mesh.n_cells > 0

    xmin, xmax, ymin, ymax, zmin, zmax = vp.volume_mesh.bounds
    iso_pts = np.asarray(vp.iso_mesh.points, dtype=float)
    assert np.all(iso_pts[:, 0] >= xmin - 1e-12) and np.all(iso_pts[:, 0] <= xmax + 1e-12)
    assert np.all(iso_pts[:, 1] >= ymin - 1e-12) and np.all(iso_pts[:, 1] <= ymax + 1e-12)
    assert np.all(iso_pts[:, 2] >= zmin - 1e-12) and np.all(iso_pts[:, 2] <= zmax + 1e-12)


def test_capability_refusal_on_fem2d_engine(qtbot) -> None:
    window = MainWindow(CORPUS["cylinder_axis_Bz"], engine=Fem2dEngine())
    qtbot.addWidget(window)

    window.slice_checkbox.setChecked(True)
    window.streamlines_checkbox.setChecked(True)
    window.iso_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert vp.slice_mesh is None
    assert vp.streamline_mesh is None
    assert vp.volume_mesh is None
    assert vp.iso_mesh is None
    assert any("not available on this engine" in notice for notice in vp.visual_notices)
    assert "not available on this engine" in vp.status_label.text()


def test_headless_honesty_and_opt_in_layers(qtbot) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    vp = window.viewport
    assert window.slice_checkbox.isChecked() is False
    assert window.streamlines_checkbox.isChecked() is False
    assert window.iso_checkbox.isChecked() is False
    assert vp.slice_mesh is None
    assert vp.streamline_mesh is None
    assert vp.volume_mesh is None
    assert vp.iso_mesh is None

    assert window.run_case() is not None
    window.slice_checkbox.setChecked(True)
    window.streamlines_checkbox.setChecked(True)
    window.iso_checkbox.setChecked(True)
    _pump()

    assert vp.is_rendering_live is False
    assert vp.slice_mesh is not None and vp.slice_mesh.n_points > 0
    assert vp.streamline_mesh is not None and vp.streamline_mesh.n_points > 0
    assert vp.iso_mesh is not None and vp.iso_mesh.n_points > 0

    status_lower = vp.status_label.text().lower()
    assert "headless" in status_lower
    assert "not implemented in v1" not in status_lower

    assert set(IMPLEMENTED_VISUALS) == {"slice", "streamlines", "iso_surfaces"}
    assert _unimplemented_visuals_notice(IMPLEMENTED_VISUALS) == ""
    partial = _unimplemented_visuals_notice(frozenset({"slice"}))
    assert "not implemented in v1" in partial
    assert "slices" not in partial.lower()
    assert "iso-surfaces" in partial.lower()
    assert "streamlines" in partial.lower()


def test_default_slice_point_budget_and_timing(qtbot) -> None:
    case = CORPUS["cylinder_axis_Bz"]
    window = MainWindow(case)
    qtbot.addWidget(window)

    window.slice_checkbox.setChecked(True)
    _pump()

    pts = window.viewport.slice_points
    assert pts is not None
    assert len(pts) == 41 * 41 == 1681
    assert len(pts) <= 10_000

    engine = MagpylibEngine()
    elapsed_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        engine.sample(case, pts)
        elapsed_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(elapsed_ms))
    print(f"default slice sample median: {median_ms:.2f} ms ({len(pts)} pts)")
    assert median_ms <= 100.0


def test_iso_auto_value_is_90th_percentile_of_volume_samples(qtbot) -> None:
    case = CORPUS["cylinder_axis_Bz"]
    window = MainWindow(case)
    qtbot.addWidget(window)

    assert window.iso_value_spin.value() == 0.0
    window.iso_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert vp.volume_values is not None
    finite = vp.volume_values[np.isfinite(vp.volume_values)]
    assert len(finite) > 0
    assert ISO_AUTO_PERCENTILE == 90.0

    expected_auto = float(np.percentile(finite, ISO_AUTO_PERCENTILE))
    assert vp.iso_value == pytest.approx(expected_auto, rel=0.0, abs=1e-12)
    assert float(np.min(finite)) < vp.iso_value < float(np.max(finite))
    assert isinstance(vp.iso_mesh, pv.PolyData)
    assert vp.iso_mesh.n_points > 0
    assert vp.iso_mesh.n_cells > 0


def test_iso_auto_on_dipole_is_not_the_six_point_blob(qtbot) -> None:
    case = Case.from_json(EXAMPLE.read_text(encoding="utf-8"))
    window = MainWindow(case)
    qtbot.addWidget(window)

    assert window.iso_value_spin.value() == 0.0
    window.iso_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert vp.volume_values is not None
    finite = vp.volume_values[np.isfinite(vp.volume_values)]
    assert len(finite) > 0

    expected_auto = float(np.percentile(finite, ISO_AUTO_PERCENTILE))
    assert vp.iso_value == pytest.approx(expected_auto, rel=0.0, abs=1e-12)
    assert float(np.min(finite)) < vp.iso_value < float(np.max(finite))
    assert vp.iso_mesh is not None
    print(
        f"dipole auto iso: value={vp.iso_value:.9g} T "
        f"points={vp.iso_mesh.n_points} cells={vp.iso_mesh.n_cells}"
    )
    assert vp.iso_mesh.n_points >= 100
    assert vp.iso_mesh.n_cells >= 100


def test_iso_user_set_value_is_unchanged(qtbot) -> None:
    case = CORPUS["cylinder_axis_Bz"]
    window = MainWindow(case)
    qtbot.addWidget(window)

    window.iso_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert vp.volume_values is not None
    finite = vp.volume_values[np.isfinite(vp.volume_values)]
    auto_val = vp.iso_value
    assert auto_val is not None

    target = round(float(np.percentile(finite, 75.0)), 6)
    assert float(np.min(finite)) < target < float(np.max(finite))
    assert abs(target - auto_val) > 1e-6

    window.iso_value_spin.setValue(target)
    _pump()

    assert vp.iso_value == pytest.approx(target, rel=0.0, abs=1e-9)
    assert vp.iso_value != pytest.approx(auto_val, rel=0.0, abs=1e-6)
    assert vp.iso_mesh is not None
    assert vp.iso_mesh.n_points > 0
    assert vp.iso_mesh.n_cells > 0


def test_render_offscreen_writes_non_flat_png_on_headless_viewport(qtbot, tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)

    window.slice_checkbox.setChecked(True)
    _pump()

    vp = window.viewport
    assert vp.is_rendering_live is False

    target = tmp_path / "nested" / "slice.png"
    out = vp.render_offscreen(target)
    assert out == target.resolve()
    assert out.is_file()
    assert out.stat().st_size > 0
    assert out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert vp.is_rendering_live is False
    assert "headless" in vp.status_label.text().lower()

    image = pv.read(str(out))
    pixels = np.asarray(image.point_data["PNGImage"])
    unique = np.unique(pixels.reshape(-1, pixels.shape[-1]), axis=0)
    assert unique.shape[0] > 1
