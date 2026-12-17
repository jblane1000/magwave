"""Tests for the Qt-free FR-051 figures seam, ``magwave report --figures``, and GUI export."""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from magwave.benchmarks import load_corpus
from magwave.cases import Case
from magwave.cli import main
from magwave.engines import ElmerEngine, Fem2dEngine, MagpylibEngine
from magwave.figures import (
    ISO_AUTO_PERCENTILE,
    UnsupportedSamplerError,
    VisualOptions,
    build_iso_dataset,
    build_slice_dataset,
    build_streamline_dataset,
    case_scene_bounds,
    png_is_flat,
    render_figures,
)
from magwave.report import render_report

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "solve-dipole.json"
CORPUS = {case.name: case for case in load_corpus()}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _headless_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM", "PYTHONPATH")
    }


def _strip_figures_section(markdown: str) -> str:
    return re.sub(r"\n## Figures\n.*?(?=\n```json\n)", "", markdown, flags=re.DOTALL)


def _write_rgb_png(path: Path, rgb_rows: list[list[tuple[int, int, int]]]) -> Path:
    """Write a minimal valid RGB PNG without importing Qt or matplotlib."""
    height = len(rgb_rows)
    width = len(rgb_rows[0])
    raw = bytearray()
    for row in rgb_rows:
        raw.append(0)  # filter type 0
        for r, g, b in row:
            raw.extend((r, g, b))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw))
    png = PNG_MAGIC + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


# --------------------------------------------------------------------------------------
# Pure seam dataset builders and offscreen render_figures
# --------------------------------------------------------------------------------------


def test_figures_seam_builds_expected_slice_streamlines_and_iso_datasets() -> None:
    pv = pytest.importorskip("pyvista")
    engine = MagpylibEngine()

    cyl_case = CORPUS["cylinder_axis_Bz"]
    lo, hi = case_scene_bounds(pv, cyl_case)
    defaults = VisualOptions(
        show_slice=True,
        slice_axis="z",
        slice_offset=None,
        show_streamlines=True,
        show_iso=True,
        iso_value=None,
    )

    slice_grid, slice_pts, slice_vals, slice_title = build_slice_dataset(
        pv,
        engine,
        cyl_case,
        lo,
        hi,
        axis=defaults.slice_axis,
        offset=defaults.slice_offset,
        resolution=defaults.slice_resolution,
    )
    assert isinstance(slice_grid, pv.StructuredGrid)
    assert slice_title == "|B| (T)"
    assert slice_pts.shape == (41 * 41, 3)
    assert slice_vals.shape == (41 * 41,)
    expected_slice = np.linalg.norm(engine.sample(cyl_case, slice_pts), axis=1)
    np.testing.assert_allclose(slice_vals, expected_slice, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(slice_pts[:, 2], float(0.5 * (lo[2] + hi[2])), rtol=0.0, atol=1e-12)

    dipole_case = Case.from_json(EXAMPLE.read_text(encoding="utf-8"))
    d_lo, d_hi = case_scene_bounds(pv, dipole_case)
    stream_poly, _ = build_streamline_dataset(
        pv,
        engine,
        dipole_case,
        d_lo,
        d_hi,
        steps=defaults.streamline_steps,
        seeds=defaults.streamline_seeds,
    )
    assert isinstance(stream_poly, pv.PolyData)
    assert stream_poly.n_points > 0
    assert len(stream_poly.lines) > 0
    lines = np.asarray(stream_poly.lines, dtype=int)
    assert int(lines[0]) >= 2
    pts = np.asarray(stream_poly.points, dtype=float)
    seg = pts[int(lines[2])] - pts[int(lines[1])]
    seg_dir = seg / float(np.linalg.norm(seg))
    b_vec = engine.sample(dipole_case, pts[int(lines[1])].reshape(1, 3))[0]
    b_dir = b_vec / float(np.linalg.norm(b_vec))
    assert float(np.dot(seg_dir, b_dir)) > 0.9

    vol, vol_pts, vol_vals, iso_val, iso_mesh, iso_title = build_iso_dataset(
        pv,
        engine,
        dipole_case,
        d_lo,
        d_hi,
        resolution=defaults.volume_resolution,
        iso_value=defaults.iso_value,
    )
    assert isinstance(vol, pv.ImageData)
    assert iso_title == "|B| (T)"
    assert vol_pts.shape == (21 * 21 * 21, 3)
    expected_vol = np.linalg.norm(engine.sample(dipole_case, vol_pts), axis=1)
    np.testing.assert_allclose(vol_vals, expected_vol, rtol=1e-12, atol=0.0)
    finite = vol_vals[np.isfinite(vol_vals)]
    assert iso_val == pytest.approx(float(np.percentile(finite, ISO_AUTO_PERCENTILE)), abs=1e-12)
    assert isinstance(iso_mesh, pv.PolyData)
    assert iso_mesh.n_points >= 100
    assert iso_mesh.n_cells >= 100


def test_render_figures_writes_three_non_flat_pngs_and_png_is_flat_checks(tmp_path: Path) -> None:
    pytest.importorskip("pyvista")
    case = Case.from_json(EXAMPLE.read_text(encoding="utf-8"))
    out_dir = tmp_path / "figs"

    paths = render_figures(case, MagpylibEngine(), out_dir)
    expected_names = [
        "dipole_axis_Bz-slice.png",
        "dipole_axis_Bz-streamlines.png",
        "dipole_axis_Bz-iso.png",
    ]
    assert [p.name for p in paths] == expected_names
    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.read_bytes().startswith(PNG_MAGIC)
        assert png_is_flat(path) is False

    # Each layer renders independently rather than repeating an identical image.
    assert len({p.read_bytes() for p in paths}) == 3

    flat_png = _write_rgb_png(tmp_path / "flat.png", [[(12, 34, 56)] * 8 for _ in range(8)])
    assert png_is_flat(flat_png) is True
    assert png_is_flat(tmp_path / "missing.png") is True

    two_colour = _write_rgb_png(
        tmp_path / "two.png",
        [[(12, 34, 56)] * 7 + [(200, 10, 10)] for _ in range(8)],
    )
    assert png_is_flat(two_colour) is False


@pytest.mark.parametrize("engine", [Fem2dEngine(), ElmerEngine()], ids=["fem2d", "elmer"])
def test_render_figures_refuses_engine_without_point_sampler(
    tmp_path: Path, engine: object
) -> None:
    case = CORPUS["cylinder_axis_Bz"]
    with pytest.raises(UnsupportedSamplerError) as excinfo:
        render_figures(case, engine, tmp_path / "no_figs")  # type: ignore[arg-type]
    msg = str(excinfo.value)
    assert engine.capabilities().engine_id in msg  # type: ignore[attr-defined]
    assert "no point sampler" in msg
    assert not (tmp_path / "no_figs").exists()


# --------------------------------------------------------------------------------------
# CLI report --figures and refusal gates
# --------------------------------------------------------------------------------------


def test_cli_report_with_figures_writes_pngs_and_preserves_report_body(tmp_path: Path) -> None:
    pytest.importorskip("pyvista")
    report_plain = tmp_path / "plain.md"
    report_fig = tmp_path / "with-figs.md"
    fig_dir = tmp_path / "c2fig"

    assert main(["report", str(EXAMPLE), "--out", str(report_plain)]) == 0
    assert main(["report", str(EXAMPLE), "--out", str(report_fig), "--figures", str(fig_dir)]) == 0

    plain_text = report_plain.read_text(encoding="utf-8")
    fig_text = report_fig.read_text(encoding="utf-8")
    assert "## Figures" not in plain_text
    assert "## Figures" in fig_text

    expected_files = (
        fig_dir / "dipole_axis_Bz-slice.png",
        fig_dir / "dipole_axis_Bz-streamlines.png",
        fig_dir / "dipole_axis_Bz-iso.png",
    )
    for png_path in expected_files:
        assert png_path.is_file()
        assert png_path.stat().st_size > 0
        assert png_path.read_bytes().startswith(PNG_MAGIC)
        assert png_is_flat(png_path) is False
        assert f"](c2fig/{png_path.name})" in fig_text

    assert str(tmp_path) not in fig_text
    assert str(ROOT) not in fig_text
    assert _strip_figures_section(fig_text).encode("utf-8") == plain_text.encode("utf-8")


def test_cli_report_without_figures_matches_render_report_byte_for_byte(tmp_path: Path) -> None:
    out_path = tmp_path / "dipole.md"
    assert main(["report", str(EXAMPLE), "--out", str(out_path)]) == 0
    case = Case.from_json(EXAMPLE.read_text(encoding="utf-8"))
    expected = render_report(case, MagpylibEngine(), case_file=EXAMPLE)
    assert out_path.read_bytes() == expected.encode("utf-8")
    assert "## Figures" not in expected


@pytest.mark.parametrize("engine_id", ["fem2d", "elmer"])
def test_cli_report_figures_refuses_engine_without_point_sampler(
    engine_id: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fig_dir = tmp_path / "refused_figs"
    out_file = tmp_path / "refused.md"
    rc = main(
        [
            "report",
            str(EXAMPLE),
            "--engine",
            engine_id,
            "--out",
            str(out_file),
            "--figures",
            str(fig_dir),
        ]
    )
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.out == ""
    assert "Traceback" not in cap.err
    err_lines = cap.err.splitlines()
    assert len(err_lines) == 1
    assert engine_id in err_lines[0]
    assert "no point sampler" in err_lines[0]
    assert not fig_dir.exists()
    assert not out_file.exists()


def test_cli_report_figures_rejects_invalid_dirs_and_non_report_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    not_a_dir = tmp_path / "regular_file"
    not_a_dir.write_text("occupied", encoding="utf-8")
    for bad_dir in (str(not_a_dir), ""):
        rc = main(["report", str(EXAMPLE), "--figures", bad_dir])
        cap = capsys.readouterr()
        assert rc == 1
        assert cap.out == ""
        assert "Traceback" not in cap.err
        assert len(cap.err.splitlines()) == 1

    for argv in (
        ["validate", str(EXAMPLE), "--figures", str(tmp_path)],
        ["run", str(EXAMPLE), "--figures", str(tmp_path)],
        ["export", str(EXAMPLE), "--points", "0,0,0.5", "--figures", str(tmp_path)],
        ["solve", str(EXAMPLE), "--points", "0,0,0.5", "--figures", str(tmp_path)],
        ["bench", "--figures", str(tmp_path)],
        ["gui", "--figures", str(tmp_path)],
    ):
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2
        assert "--figures applies to report only" in capsys.readouterr().err


# --------------------------------------------------------------------------------------
# Subprocess no-plotting-import guarantees
# --------------------------------------------------------------------------------------


def test_importing_figures_and_headless_cli_paths_never_import_plotting_packages(
    tmp_path: Path,
) -> None:
    env = _headless_env()
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    report_out = tmp_path / "plain_report.md"

    code = (
        "import sys; "
        "import magwave.figures; "
        "from magwave.cli import main; "
        f"assert main(['validate', {str(EXAMPLE)!r}]) == 0; "
        f"assert main(['run', {str(EXAMPLE)!r}, '--results-dir', {str(results_dir)!r}]) == 0; "
        f"assert main(['export', {str(EXAMPLE)!r}, '--points', '0,0,0.5', '--out', '-']) == 0; "
        f"assert main(['report', {str(EXAMPLE)!r}, '--out', {str(report_out)!r}]) == 0; "
        "banned = {'PySide6', 'pyvista', 'matplotlib'}; "
        "leaked = sorted(m for m in banned if any(k == m or k.startswith(m + '.') for k in sys.modules)); "
        "assert not leaked, f'plotting/GUI packages imported: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert report_out.is_file()
    assert "## Figures" not in report_out.read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------
# Offscreen GUI export + shared-seam verification
# --------------------------------------------------------------------------------------


def test_gui_export_report_with_figures_and_shared_viewport_seam(
    qtbot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    pytest.importorskip("PySide6")
    pv = pytest.importorskip("pyvista")
    from PySide6 import QtWidgets

    from magwave.gui import MainWindow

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
