"""Subprocess acceptance test for the offscreen GUI walkthrough CLI (PRD FR-061)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from magwave.cases import Case
from magwave.engines import MagpylibEngine

if sys.platform.startswith("linux") and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")

import pyvista as pv
from PySide6 import QtGui

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "gui_walkthrough.py"
EXAMPLE = ROOT / "examples" / "solve-dipole.json"


def test_gui_walkthrough_solve_dipole(tmp_path: Path) -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["QT_QPA_PLATFORM"] = "offscreen"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--case",
            str(EXAMPLE),
            "--shots",
            str(tmp_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, (
        f"gui_walkthrough exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )

    expected_solved = float(
        MagpylibEngine().solve(Case.from_json(EXAMPLE.read_text(encoding="utf-8"))).values()[0]
    )

    assert "select: component_index=0 table_row=0" in completed.stdout
    edit_lines = [line for line in completed.stdout.splitlines() if line.startswith("edit:")]
    assert len(edit_lines) == 1, completed.stdout
    assert "moment=(0.0, 0.0, 2.0)" in edit_lines[0]
    assert "expected=3.2e-06" in edit_lines[0]
    restore_lines = [line for line in completed.stdout.splitlines() if line.startswith("restore:")]
    assert len(restore_lines) == 1, completed.stdout
    assert "bit_identical=True" in restore_lines[0]

    assert "PASS" in completed.stdout
    pass_lines = [line for line in completed.stdout.splitlines() if line.startswith("PASS:")]
    assert len(pass_lines) == 1, completed.stdout
    verdict_line = pass_lines[0]
    assert repr(expected_solved) in verdict_line
    assert "1.6e-06" in verdict_line

    for name in (
        "01-loaded.png",
        "03-after-run.png",
        "04-slice.png",
        "05-streamlines.png",
        "06-iso.png",
        "07-selected.png",
        "08-edit-rerun.png",
    ):
        shot_path = (tmp_path / name).resolve()
        assert shot_path.is_file(), f"missing screenshot {shot_path}"
        assert shot_path.stat().st_size > 0, f"empty screenshot {shot_path}"
        assert shot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert str(shot_path) in completed.stdout

    for render_name in (
        "04-slice-render.png",
        "05-streamlines-render.png",
        "06-iso-render.png",
    ):
        render_path = (tmp_path / render_name).resolve()
        assert render_path.is_file(), f"missing offscreen render {render_path}"
        assert render_path.stat().st_size > 0, f"empty offscreen render {render_path}"
        assert render_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert str(render_path) in completed.stdout

        image = pv.read(str(render_path))
        pixels = np.asarray(image.point_data["PNGImage"])
        assert pixels.size > 0
        unique = np.unique(pixels.reshape(-1, pixels.shape[-1]), axis=0)
        assert unique.shape[0] > 1, f"flat render PNG ({unique.shape[0]} colour): {render_path}"

    # The streamline render must show the streamline layer, not repeat the slice image.
    assert (tmp_path / "05-streamlines-render.png").read_bytes() != (
        tmp_path / "04-slice-render.png"
    ).read_bytes(), "streamline render is identical to the slice render"


def test_flat_png_check_rejects_solid_colour_image(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("gui_walkthrough", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    flat_path = tmp_path / "flat.png"
    flat_img = QtGui.QImage(64, 64, QtGui.QImage.Format.Format_RGB888)
    flat_img.fill(QtGui.QColor(128, 128, 128))
    assert flat_img.save(str(flat_path), "PNG")
    assert mod._png_unique_colours(flat_path) == 1
    assert mod._png_is_flat(flat_path) is True

    two_colour_path = tmp_path / "two-colour.png"
    two_img = QtGui.QImage(64, 64, QtGui.QImage.Format.Format_RGB888)
    two_img.fill(QtGui.QColor(128, 128, 128))
    two_img.setPixelColor(0, 0, QtGui.QColor(255, 0, 0))
    assert two_img.save(str(two_colour_path), "PNG")
    assert mod._png_unique_colours(two_colour_path) == 2
    assert mod._png_is_flat(two_colour_path) is False
