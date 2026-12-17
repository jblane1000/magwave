"""Offscreen FR-051 GUI report export and shared-seam tests."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import replace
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
from magwave.engines import Fem2dEngine, MagpylibEngine
from magwave.figures import build_slice_dataset, case_scene_bounds, png_is_flat
from magwave.gui import MainWindow

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "solve-dipole.json"
CORPUS = {case.name: case for case in load_corpus()}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _strip_figures_section(markdown: str) -> str:
    return re.sub(r"\n## Figures\n.*?(?=\n```json\n)", "", markdown, flags=re.DOTALL)


def test_gui_export_report_with_figures_and_shared_viewport_seam(
    qtbot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = MainWindow(EXAMPLE)
    qtbot.addWidget(window)
    window.run_case()

    plain_path = tmp_path / "plain-report.md"
    fig_report_path = tmp_path / "dipole_axis_Bz-report.md"

    window.export_report(plain_path)
    window.export_report(fig_report_path, figures=True)

    fig_dir = tmp_path / "dipole_axis_Bz-figures"
    assert fig_dir.is_dir()
    for suffix in ("slice", "streamlines", "iso"):
        png_path = fig_dir / f"dipole_axis_Bz-{suffix}.png"
        assert png_path.is_file()
        assert png_path.stat().st_size > 0
        assert png_path.read_bytes().startswith(PNG_MAGIC)
        assert png_is_flat(png_path) is False

    fig_text = fig_report_path.read_text(encoding="utf-8")
    plain_text = plain_path.read_text(encoding="utf-8")
    assert "## Figures" in fig_text
    assert "](dipole_axis_Bz-figures/dipole_axis_Bz-slice.png)" in fig_text
    assert "](dipole_axis_Bz-figures/dipole_axis_Bz-streamlines.png)" in fig_text
    assert "](dipole_axis_Bz-figures/dipole_axis_Bz-iso.png)" in fig_text
    assert _strip_figures_section(fig_text).encode("utf-8") == plain_text.encode("utf-8")

    # Export Report... slot writes <stem>-figures/ beside <stem>-report.md via QFileDialog.
    clicked_report = tmp_path / "custom_run-report.md"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(clicked_report), "Markdown Reports (*.md)"),
    )
    window._on_export_clicked()
    assert clicked_report.is_file()
    clicked_fig_dir = tmp_path / "custom_run-figures"
    assert (clicked_fig_dir / "custom_run-slice.png").is_file()
    assert (clicked_fig_dir / "custom_run-streamlines.png").is_file()
    assert (clicked_fig_dir / "custom_run-iso.png").is_file()

    # Unsupported sampler engine skips figures cleanly without crashing and still writes report.
    cyl_base = CORPUS["cylinder_axis_Bz"]
    fem_case = replace(
        cyl_base,
        tolerance=0.05,
        expected=(replace(cyl_base.expected[0], tolerance=0.05),),
    )
    fem_win = MainWindow(fem_case, engine=Fem2dEngine())
    qtbot.addWidget(fem_win)
    fem_report = tmp_path / "fem-report.md"
    fem_win.export_report(fem_report, figures=True)
    assert fem_report.is_file()
    assert "## Figures" not in fem_report.read_text(encoding="utf-8")
    assert not (tmp_path / "fem-figures").exists()
    assert any("no point sampler" in msg for msg in fem_win.problem_messages())
    assert "no point sampler" in fem_win.statusBar().currentMessage()

    # Verify FieldViewport slice values come from the exact same seam as magwave.figures.
    cyl_win = MainWindow(CORPUS["cylinder_axis_Bz"])
    qtbot.addWidget(cyl_win)
    cyl_win.slice_checkbox.setChecked(True)
    lo, hi = case_scene_bounds(pv, cyl_win.case)
    _, seam_pts, seam_vals, seam_title = build_slice_dataset(
        pv,
        MagpylibEngine(),
        cyl_win.case,
        lo,
        hi,
        axis="z",
        offset=float(cyl_win.slice_offset_spin.value()),
        resolution=41,
    )
    np.testing.assert_array_equal(cyl_win.viewport.slice_points, seam_pts)
    np.testing.assert_array_equal(cyl_win.viewport.slice_values, seam_vals)
    assert cyl_win.viewport.slice_scalar_bar_title == seam_title
