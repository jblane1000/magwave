"""Acceptance checks: the linear FEM solve refuses non-finite input and output (D).

Pinned interface: ``magwave.fem2d.solve.SolveError`` (a ``ValueError``) is the linear
path's own refusal type; the load gate reuses the nonlinear path's exact wording.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from magwave.benchmarks import load_corpus
from magwave.engines.base import Capabilities, Sample
from magwave.fem2d import (
    dirichlet_nodes,
    load_current_density,
    rectangular_mesh,
    solve_axisymmetric,
)
from magwave.fem2d.solve import SolveError, SolveReport
from magwave.results import write_results

CORPUS = {case.name: case for case in load_corpus()}


def _mesh():
    return rectangular_mesh(0.05, -0.05, 0.05, 0.01, refinement_box=(0.0, 0.02, -0.02, 0.02))


def _load(mesh) -> np.ndarray:
    return load_current_density(mesh, (0.0, 0.01, -0.01, 0.01), 1.0e6)


def _isolated_node_mesh():
    """The generated mesh plus one free node no element touches: K is singular."""
    base = _mesh()
    extra = np.array([[0.021, 0.013]], dtype=np.float64)
    return type(base)(
        nodes=np.vstack([base.nodes, extra]),
        elements=base.elements,
        r_axis=base.r_axis,
        z_axis=base.z_axis,
        h_requested=base.h_requested,
    )


def test_nan_load_is_refused_with_the_nonlinear_paths_wording() -> None:
    mesh = _mesh()
    load = _load(mesh)
    load[np.argmax(np.abs(load))] = float("nan")

    with pytest.raises(ValueError) as excinfo:
        solve_axisymmetric(mesh, load)
    assert str(excinfo.value) == "load vector must be finite"


def test_nonfinite_solution_is_refused_with_a_linear_specific_error() -> None:
    mesh = _isolated_node_mesh()
    load = np.zeros(mesh.nodes.shape[0], dtype=np.float64)
    load[: _mesh().nodes.shape[0]] = _load(_mesh())

    with pytest.raises(SolveError) as excinfo:
        solve_axisymmetric(mesh, load)
    assert isinstance(excinfo.value, ValueError)
    assert type(excinfo.value).__name__ == "SolveError"
    assert "non-finite" in str(excinfo.value)


@pytest.mark.parametrize("construction", ["nan_load", "singular", "normal"])
def test_linear_solve_never_publishes_a_nonfinite_residual(construction: str) -> None:
    mesh = _isolated_node_mesh() if construction == "singular" else _mesh()
    load = np.zeros(mesh.nodes.shape[0], dtype=np.float64)
    load[: _mesh().nodes.shape[0]] = _load(_mesh())
    if construction == "nan_load":
        load[0] = float("nan")

    try:
        a_phi, report = solve_axisymmetric(mesh, load)
    except ValueError:
        return
    assert np.all(np.isfinite(a_phi)), construction
    assert math.isfinite(report.relative_residual), construction


def test_a_normal_case_still_reports_a_finite_residual() -> None:
    mesh = _mesh()
    a_phi, report = solve_axisymmetric(mesh, _load(mesh))
    assert np.all(np.isfinite(a_phi))
    assert math.isfinite(report.relative_residual)
    assert report.relative_residual >= 0.0
    assert report.unknowns > 0


def test_fem2d_engine_refuses_a_nonfinite_linear_report(monkeypatch: pytest.MonkeyPatch) -> None:
    from magwave.engines import Fem2dEngine
    from magwave.fem2d import engine as engine_module

    def _fake_solve(mesh, load, **kwargs):
        n = int(mesh.nodes.shape[0])
        report = SolveReport(
            unknowns=n - 1,
            constrained=1,
            iterations=1,
            relative_residual=float("nan"),
            wall_time_s=0.0,
            mesh=mesh.stats(),
            solver="stub",
        )
        return np.full(n, np.nan), report

    monkeypatch.setattr(engine_module, "solve_axisymmetric", _fake_solve)
    case = CORPUS["cylinder_axis_Bz"]
    with pytest.raises(ValueError):
        Fem2dEngine(element_size=0.02).solve(case)


def _capabilities() -> Capabilities:
    return Capabilities(
        engine_id="test",
        rung="Tier 1",
        source_types=frozenset({"coil"}),
        magnet_kinds=frozenset(),
        coil_kinds=frozenset({"loop"}),
        quantities=frozenset({"B"}),
        force_methods=(),
        engine_version="0",
    )


def test_write_results_refuses_a_nonfinite_sample_value(tmp_path: Path) -> None:
    case = CORPUS["dipole_axis_Bz"]
    case_path = tmp_path / "dipole.json"
    case_path.write_text(case.to_json(), encoding="utf-8")
    samples = [
        Sample(point=(0.0, 0.0, 0.5), quantity="B", vector=(0.0, 0.0, float("nan")), unit="T")
    ]

    with pytest.raises(ValueError) as excinfo:
        write_results(case_path, case, _capabilities(), samples)
    assert "finite" in str(excinfo.value)
    assert not (tmp_path / "dipole.results.json").exists()
    assert not (tmp_path / "dipole.results.csv").exists()


def test_write_results_accepts_finite_samples(tmp_path: Path) -> None:
    case = CORPUS["dipole_axis_Bz"]
    case_path = tmp_path / "dipole.json"
    case_path.write_text(case.to_json(), encoding="utf-8")
    samples = [Sample(point=(0.0, 0.0, 0.5), quantity="B", vector=(0.0, 0.0, 1.6e-06), unit="T")]

    json_path, csv_path = write_results(case_path, case, _capabilities(), samples)
    assert json_path.exists()
    assert csv_path.exists()


def test_dirichlet_values_stay_finite() -> None:
    mesh = _mesh()
    constrained = dirichlet_nodes(mesh)
    with pytest.raises(ValueError):
        solve_axisymmetric(mesh, _load(mesh), values={int(constrained[-1]): float("inf")})
