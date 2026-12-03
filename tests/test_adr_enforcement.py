"""ADR enforcement tests for ADRs 0001, 0002, 0003, 0004, and 0006 through 0010.

Each test function's name names the ADR it enforces, and `-- enforced-by:` tags in
``docs/adr/`` point directly here so structural and packaging rules are machine-checked
rather than left as prose.
"""

from __future__ import annotations

import fnmatch
import math
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import Case, Coil, ExpectedValue, Magnet, Permeable, Probe, UniformField
from magwave.engines.base import Capabilities, EngineError
from magwave.engines.magpylib_engine import E_UNSUPPORTED_PERMEABLE, MagpylibEngine
from magwave.fem2d.engine import Fem2dEngine

REPO = Path(__file__).resolve().parents[1]


def _load_pyproject() -> dict[str, Any]:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def _dist_name(spec: str) -> str:
    return re.split(r"[<>=!~;\s\[]", spec.strip(), maxsplit=1)[0].lower()


def test_adr0001_python_floor_and_core_numerics() -> None:
    # Bites: lowering requires-python below 3.11, changing ruff target-version away from py311, or dropping numpy/scipy/magpylib from [project].dependencies
    data = _load_pyproject()
    requires_python = data["project"]["requires-python"]
    match = re.search(r">=\s*(\d+)\.(\d+)", requires_python)
    assert match is not None, f"expected >=X.Y in requires-python, got {requires_python!r}"
    assert (int(match.group(1)), int(match.group(2))) >= (3, 11), (
        f"requires-python {requires_python!r} is below 3.11"
    )
    assert data["tool"]["ruff"]["target-version"] == "py311"
    core_dists = {_dist_name(dep) for dep in data["project"]["dependencies"]}
    assert {"numpy", "scipy", "magpylib"} <= core_dists


def test_adr0001_core_imports_without_qt() -> None:
    # Bites: importing PySide6/pyvista/shiboken6 eagerly in core modules or dropping PySide6/pyvista from the gui extra
    code = (
        "import sys, magwave, magwave.cli, magwave.engines.base, magwave.fem2d; "
        "banned = {'PySide6', 'pyvista', 'shiboken6'}; "
        "loaded = {m.split('.', 1)[0] for m in sys.modules} & banned; "
        "assert not loaded, f'Qt/GUI modules imported by core: {loaded}'"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    gui_dists = {
        _dist_name(dep) for dep in _load_pyproject()["project"]["optional-dependencies"]["gui"]
    }
    assert {"pyside6", "pyvista"} <= gui_dists


def test_adr0001_packaging_is_pep621_and_ci_gated() -> None:
    # Bites: removing a required PEP 621 key from [project] or removing ruff check / ruff format --check / pytest from .github/workflows/ci.yml
    project = _load_pyproject()["project"]
    for key in ("name", "version", "requires-python", "description", "license", "readme"):
        assert project.get(key), f"missing or empty [project].{key}"

    ci_path = REPO / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), f"missing CI workflow: {ci_path}"
    ci_text = ci_path.read_text(encoding="utf-8")
    for required_cmd in ("ruff check", "ruff format --check", "pytest"):
        assert required_cmd in ci_text, f"missing {required_cmd!r} in {ci_path}"


def test_adr0002_licence_is_apache_2() -> None:
    # Bites: replacing LICENSE with another licence, changing [project].license or its Apache classifier, or deleting/emptying NOTICE
    license_path = REPO / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text

    project = _load_pyproject()["project"]
    assert project["license"] == {"file": "LICENSE"}
    assert "License :: OSI Approved :: Apache Software License" in project.get("classifiers", [])

    notice_path = REPO / "NOTICE"
    assert notice_path.is_file()
    assert notice_path.read_text(encoding="utf-8").strip()


def test_adr0002_gmsh_and_elmer_stay_out_of_process() -> None:
    # Bites: importing gmsh/Elmer anywhere under src/ or adding gmsh/pyelmer/elmer to pyproject.toml dependencies or extras
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools" / "check_licence_boundary.py")],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "licence boundary OK" in proc.stdout

    for py_file in sorted((REPO / "src").rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for forbidden in ("import gmsh", "from gmsh", "import Elmer", "from Elmer"):
            assert forbidden not in text, f"{py_file} contains {forbidden!r}"

    project = _load_pyproject()["project"]
    declared = list(project.get("dependencies", []))
    for extra_deps in project.get("optional-dependencies", {}).values():
        declared.extend(extra_deps)
    declared_dists = {_dist_name(spec) for spec in declared}
    assert not (declared_dists & {"gmsh", "pyelmer", "elmer"})


def test_adr0003_capability_dispatch_refuses_before_solving() -> None:
    # Bites: removing permeable validation from MagpylibEngine.validate(), skipping validate() in solve(), or dropping linear_permeable from Fem2dEngine.capabilities().materials
    case = Case(
        name="adr0003_permeable_sphere",
        description="Permeable sphere case to verify capability-driven validation before solve.",
        sources=("Jackson §5.10",),
        components=(
            Permeable(
                kind="sphere",
                dims={"radius": 0.01},
                material="steel-team20",
                mu_r=100.0,
                name="steel_sphere",
            ),
            UniformField(h0=10000.0, name="applied_field"),
        ),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=(
            ExpectedValue(
                check="analytic_permeable_sphere_interior_Bz",
                quantity="Bz",
                value=0.0369599,
                unit="T",
                tolerance=0.01,
                source="Jackson §5.10",
            ),
        ),
    )

    tier0 = MagpylibEngine()
    problems = tier0.validate(case)
    assert any(p.is_error and p.code == E_UNSUPPORTED_PERMEABLE for p in problems), problems

    with pytest.raises(EngineError) as excinfo:
        tier0.solve(case)
    assert any(p.is_error and p.code == E_UNSUPPORTED_PERMEABLE for p in excinfo.value.problems)

    tier0_caps = tier0.capabilities()
    fem_caps = Fem2dEngine().capabilities()
    assert isinstance(tier0_caps, Capabilities)
    assert isinstance(fem_caps, Capabilities)
    assert "linear_permeable" not in tier0_caps.materials
    assert "linear_permeable" in fem_caps.materials


def test_adr0004_gui_stack_is_pyside6_and_pyvista(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bites: dropping PySide6 or pyvista from the gui extra or src/magwave/gui.py, or letting require_gui() fail without MissingGuiError naming the gui extra
    gui_dists = {
        _dist_name(dep) for dep in _load_pyproject()["project"]["optional-dependencies"]["gui"]
    }
    assert {"pyside6", "pyvista"} <= gui_dists

    gui_source = (REPO / "src" / "magwave" / "gui.py").read_text(encoding="utf-8")
    assert "import PySide6" in gui_source
    assert "import pyvista" in gui_source

    from magwave.gui import MissingGuiError, require_gui

    for name in [k for k in sys.modules if k == "PySide6" or k.startswith("PySide6.")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "PySide6", None)

    with pytest.raises(MissingGuiError) as excinfo:
        require_gui()
    assert "magwave[gui]" in str(excinfo.value)


def test_adr0010_ruff_rule_set_is_the_review_layer() -> None:
    # Bites: altering [tool.ruff.lint].select (or enabling PL/N) in pyproject.toml, or removing ruff check / ruff format --check from .github/workflows/ci.yml
    lint = _load_pyproject()["tool"]["ruff"]["lint"]
    selected = set(lint["select"])
    assert selected == {"E", "F", "I", "UP", "B", "SIM", "ARG", "RUF", "TID", "S"}

    extra_selected = set(lint.get("extend-select", []))
    assert "PL" not in (selected | extra_selected)
    assert "N" not in (selected | extra_selected)

    ci_text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "ruff check" in ci_text
    assert "ruff format --check" in ci_text


# Bites: removing cadquery-ocp from [project.optional-dependencies].step or dropping its lower or upper version bound in pyproject.toml
def test_adr0006_step_extra_is_pinned() -> None:
    step_deps = _load_pyproject()["project"]["optional-dependencies"]["step"]
    ocp_specs = [spec for spec in step_deps if _dist_name(spec) == "cadquery-ocp"]
    assert ocp_specs, f"cadquery-ocp missing from step extra: {step_deps!r}"
    for spec in ocp_specs:
        assert re.search(r"(?:>=|>|==)\s*\d", spec), f"missing lower bound in {spec!r}"
        assert re.search(r"(?:<=|<|==)\s*\d", spec), f"missing upper bound in {spec!r}"


# Bites: removing trimesh from [project.optional-dependencies].mesh or adding OCCT/Qt packages to the mesh extra in pyproject.toml
def test_adr0006_mesh_extra_is_trimesh() -> None:
    mesh_deps = _load_pyproject()["project"]["optional-dependencies"]["mesh"]
    mesh_dists = {_dist_name(spec) for spec in mesh_deps}
    assert "trimesh" in mesh_dists, f"trimesh missing from mesh extra: {mesh_deps!r}"
    forbidden = {"cadquery-ocp", "ocp", "vtk", "pyside6", "pyvista", "shiboken6"}
    assert not (mesh_dists & forbidden), f"unexpected OCCT/Qt stack in mesh extra: {mesh_dists!r}"


# Bites: diverging Manifest or Body schema fields between the OCP STEP importer and the trimesh mesh importer
def test_adr0006_both_cad_paths_emit_the_same_manifest_fields(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    pytest.importorskip("trimesh")
    from magwave.cad import import_cad
    from tests.fixtures.cad_builders import build_box_stl, build_closed_box_step

    step_path = build_closed_box_step(tmp_path / "box.step", name="box")
    stl_path = build_box_stl(tmp_path / "box.stl")

    step_dict = import_cad(step_path).to_dict()
    mesh_dict = import_cad(stl_path).to_dict()

    assert set(step_dict.keys()) == set(mesh_dict.keys())
    assert {"bodies", "defects", "format", "path", "units", "warnings"} <= set(step_dict.keys())
    assert len(step_dict["bodies"]) == 1
    assert len(mesh_dict["bodies"]) == 1
    assert set(step_dict["bodies"][0].keys()) == set(mesh_dict["bodies"][0].keys())
    assert {
        "index",
        "name",
        "role",
        "volume_mm3",
        "solids",
        "bbox",
        "source",
    } == set(step_dict["bodies"][0].keys())


# Bites: vendoring cadquery_ocp.libs/ or libTK*.so* binaries into the repository tree, MANIFEST.in, or [tool.setuptools.package-data]
def test_adr0006_no_vendored_occt_libraries() -> None:
    pruned = {".git", ".venv", "build", "dist", ".pytest_cache", ".ruff_cache"}
    hits: list[str] = []
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [d for d in dirnames if d not in pruned]
        for dname in dirnames:
            if dname == "cadquery_ocp.libs":
                hits.append(str(Path(dirpath, dname).relative_to(REPO)))
        for fname in filenames:
            if fnmatch.fnmatch(fname, "libTK*.so*"):
                hits.append(str(Path(dirpath, fname).relative_to(REPO)))
    assert not hits, f"vendored OCCT libraries found in repo: {hits!r}"

    manifest_text = (REPO / "MANIFEST.in").read_text(encoding="utf-8")
    assert "cadquery_ocp.libs" not in manifest_text
    assert "libTK" not in manifest_text

    pkg_data = _load_pyproject().get("tool", {}).get("setuptools", {}).get("package-data", {})
    for patterns in pkg_data.values():
        for pattern in patterns:
            assert "cadquery_ocp.libs" not in pattern
            assert "libTK" not in pattern


# Bites: dropping Coil RHS assembly in Fem2dEngine._build_mesh_and_load, putting non-zero RHS on a coilless UniformField case, or assembling load_current_density / load_sheet outside the source footprint
def test_adr0007_currents_enter_directly_on_rhs() -> None:
    from magwave.fem2d import load_current_density, load_sheet, rectangular_mesh

    mesh = rectangular_mesh(
        0.05,
        -0.05,
        0.05,
        0.005,
        breakpoints_r=(0.01, 0.02),
        breakpoints_z=(-0.02, 0.02),
    )
    zero_load = load_current_density(mesh, (0.01, 0.02, -0.02, 0.02), 0.0)
    assert np.all(zero_load == 0.0)

    vol_load = load_current_density(mesh, (0.01, 0.02, -0.02, 0.02), 1.0e5)
    assert np.any(vol_load != 0.0)
    nz_vol = mesh.nodes[vol_load != 0.0]
    assert np.all((nz_vol[:, 0] >= 0.01 - 1e-12) & (nz_vol[:, 0] <= 0.02 + 1e-12))
    assert np.all((nz_vol[:, 1] >= -0.02 - 1e-12) & (nz_vol[:, 1] <= 0.02 + 1e-12))

    sheet_load = load_sheet(mesh, 0.01, (-0.02, 0.02), 1.0e4)
    assert np.any(sheet_load != 0.0)
    nz_sheet = mesh.nodes[sheet_load != 0.0]
    assert np.allclose(nz_sheet[:, 0], 0.01, atol=1e-12)
    assert np.all((nz_sheet[:, 1] >= -0.02 - 1e-12) & (nz_sheet[:, 1] <= 0.02 + 1e-12))

    probes = (Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),)
    expected = (
        ExpectedValue(
            check="unit_rhs",
            quantity="Bz",
            value=0.0,
            unit="T",
            tolerance=0.1,
            source="unit test",
        ),
    )
    coilless_case = Case(
        name="adr0007_coilless",
        description="UniformField only",
        sources=("unit test",),
        components=(UniformField(h0=1.0e4, name="bg"),),
        probes=probes,
        expected=expected,
    )
    _, load_empty, _ = Fem2dEngine(element_size=0.01)._build_mesh_and_load(coilless_case)
    assert np.all(load_empty == 0.0)

    coil_case = Case(
        name="adr0007_coil",
        description="Single solenoid coil",
        sources=("unit test",),
        components=(
            Coil(
                kind="solenoid",
                dims={"inner_radius": 0.01, "outer_radius": 0.02, "length": 0.04},
                current=2.0,
                turns=100,
                name="c1",
            ),
        ),
        probes=probes,
        expected=expected,
    )
    mesh_c, load_c, _ = Fem2dEngine(element_size=0.005)._build_mesh_and_load(coil_case)
    assert np.any(load_c != 0.0)
    nz_coil = mesh_c.nodes[load_c != 0.0]
    assert np.all((nz_coil[:, 0] >= 0.01 - 1e-12) & (nz_coil[:, 0] <= 0.02 + 1e-12))
    assert np.all((nz_coil[:, 1] >= -0.02 - 1e-12) & (nz_coil[:, 1] <= 0.02 + 1e-12))


# Bites: omitting r == 0 nodes from dirichlet_nodes(mesh), failing to pin A_phi = 0 on r = 0 in solve_axisymmetric, or breaking the B_r = 0 and B_z = 2*dA/dr limit for r < 1e-12 in sample_field
def test_adr0007_axis_regularity_is_pinned() -> None:
    from magwave.fem2d import (
        dirichlet_nodes,
        load_current_density,
        rectangular_mesh,
        sample_field,
        solve_axisymmetric,
    )
    from magwave.fem2d.assembly import element_geometry

    mesh = rectangular_mesh(
        0.10,
        -0.10,
        0.10,
        0.01,
        breakpoints_r=(0.02, 0.04),
        breakpoints_z=(-0.03, 0.03),
    )
    axis_nodes = np.flatnonzero(mesh.nodes[:, 0] == 0.0)
    assert axis_nodes.size > 0
    d_nodes = dirichlet_nodes(mesh)
    assert set(axis_nodes.tolist()) <= set(d_nodes.tolist())

    load = load_current_density(mesh, (0.02, 0.04, -0.03, 0.03), 1.0e5)
    a_phi, _ = solve_axisymmetric(mesh, load)
    assert np.all(a_phi[axis_nodes] == 0.0)

    _, _, _, b, _ = element_geometry(mesh)
    pts = np.array([[0.0, 0.0], [5.0e-13, 0.0], [0.0, 0.01], [1.0e-13, -0.015]], dtype=np.float64)
    b_vals = sample_field(mesh, a_phi, pts)
    elems = mesh.locate(pts)
    for k in range(pts.shape[0]):
        dadr = float(np.dot(b[elems[k]], a_phi[mesh.elements[elems[k]]]))
        assert b_vals[k, 0] == 0.0
        assert abs(b_vals[k, 1]) > 0.0
        assert b_vals[k, 1] == pytest.approx(2.0 * dadr, rel=1e-12, abs=0.0)


# Bites: setting N42-20C recoil permeability mu_rec = Br / (MU0 * HcB) to 1.0 or collapsing demag_curve='N42-20C' onto the uniform-Br cylinder solution
def test_adr0008_n42_recoil_permeability_differs_from_unity() -> None:
    from magwave.materials import load_magnet_library
    from magwave.units import MU0

    n42 = load_magnet_library().get("N42-20C")
    mu_rec = n42.br_ref / (MU0 * n42.hcb)
    assert mu_rec == pytest.approx(1.2168, rel=1e-3)
    assert mu_rec > 1.05

    probes = (Probe(point=(0.0, 0.0, 0.010), quantity="B", component="z"),)
    expected = (
        ExpectedValue(
            check="cylinder_Bz_axis",
            quantity="Bz",
            value=0.58,
            unit="T",
            tolerance=0.1,
            source="unit test",
        ),
    )
    case_n42 = Case(
        name="adr0008_n42",
        description="N42 cylinder",
        sources=("unit test",),
        components=(
            Magnet(
                kind="cylinder",
                dims={"radius": 0.010, "length": 0.020},
                br=(0.0, 0.0, 1.315),
                demag_curve="N42-20C",
                name="mag",
            ),
        ),
        probes=probes,
        expected=expected,
    )
    case_unif = Case(
        name="adr0008_unif",
        description="Uniform-Br cylinder",
        sources=("unit test",),
        components=(
            Magnet(
                kind="cylinder",
                dims={"radius": 0.010, "length": 0.020},
                br=(0.0, 0.0, 1.315),
                demag_curve=None,
                name="mag",
            ),
        ),
        probes=probes,
        expected=expected,
    )
    eng = Fem2dEngine(element_size=1.0e-3)
    b_n42 = float(eng.solve(case_n42).values()[0])
    b_unif = float(eng.solve(case_unif).values()[0])
    assert abs(b_n42 - b_unif) / abs(b_unif) > 0.015


# Bites: reordering or dropping contour segments, flipping an outward normal sign in maxwell_force, or letting the r = 0 axis segment contribute non-zero force
def test_adr0009_contour_is_the_documented_closed_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.force_report import build_coaxial_loops_case

    import magwave.fem2d.force as force_mod
    from magwave.fem2d import maxwell_force
    from magwave.units import MU0

    def _parse_segments(notes: tuple[str, ...]) -> dict[str, float]:
        seg_line = next(n for n in notes if n.startswith("segment F_z (N):"))
        return {
            name: float(val)
            for name, val in re.findall(r"(bottom|outer|top|axis)=([-+0-9.eE]+)", seg_line)
        }

    case = build_coaxial_loops_case()
    eng = Fem2dEngine(element_size=2.0e-3)

    calls: list[np.ndarray] = []

    def _const_bz(_mesh: Any, _a_phi: Any, pts: np.ndarray) -> np.ndarray:
        calls.append(pts.copy())
        out = np.zeros((pts.shape[0], 2), dtype=np.float64)
        out[:, 1] = 1.0
        return out

    monkeypatch.setattr(force_mod, "sample_field", _const_bz)
    res_z = maxwell_force(case, eng, target="coil_top")
    assert res_z.contour is not None
    r_c, z_lo, z_hi = res_z.contour
    assert r_c > 0.0 and z_lo < z_hi
    assert len(calls) == 3

    # bottom: (0, z_lo) -> (r_c, z_lo)
    assert np.allclose(calls[0][:, 1], z_lo, atol=1e-14)
    assert np.all(np.diff(calls[0][:, 0]) > 0.0)
    assert calls[0][0, 0] > 0.0 and calls[0][-1, 0] < r_c
    # outer: (r_c, z_lo) -> (r_c, z_hi)
    assert np.allclose(calls[1][:, 0], r_c, atol=1e-14)
    assert np.all(np.diff(calls[1][:, 1]) > 0.0)
    assert calls[1][0, 1] > z_lo and calls[1][-1, 1] < z_hi
    # top: (r_c, z_hi) -> (0, z_hi)
    assert np.allclose(calls[2][:, 1], z_hi, atol=1e-14)
    assert np.all(np.diff(calls[2][:, 0]) < 0.0)
    assert calls[2][0, 0] < r_c and calls[2][-1, 0] > 0.0

    segs_z = _parse_segments(res_z.notes)
    cap = math.pi * r_c * r_c / (2.0 * MU0)
    assert segs_z["bottom"] == pytest.approx(-cap, rel=1e-5)
    assert segs_z["outer"] == pytest.approx(0.0, abs=1e-12)
    assert segs_z["top"] == pytest.approx(+cap, rel=1e-5)
    assert segs_z["axis"] == 0.0
    assert abs(res_z.force_n[2]) <= 1e-11 * cap

    def _const_br_bz(_mesh: Any, _a_phi: Any, pts: np.ndarray) -> np.ndarray:
        return np.ones((pts.shape[0], 2), dtype=np.float64)

    monkeypatch.setattr(force_mod, "sample_field", _const_br_bz)
    res_rz = maxwell_force(case, eng, target="coil_top")
    segs_rz = _parse_segments(res_rz.notes)
    outer_val = 2.0 * math.pi * r_c * (z_hi - z_lo) / MU0
    assert segs_rz["bottom"] == pytest.approx(0.0, abs=1e-12)
    assert segs_rz["top"] == pytest.approx(0.0, abs=1e-12)
    assert segs_rz["axis"] == 0.0
    assert segs_rz["outer"] == pytest.approx(outer_val, rel=1e-5)
    assert res_rz.force_n[2] == pytest.approx(outer_val, rel=1e-12)


# Bites: omitting snap deltas from ForceResult.notes, allowing a wall-snapped contour without E_FORCE_CONTOUR_IN_MATERIAL, or breaking the 15% single-element air-gap midline rule in _snap_axis_value / maxwell_force
def test_adr0009_snap_and_single_element_gap_rule() -> None:
    from tools.elmer_force import build_magnet_plate_case
    from tools.elmer_permeable import LINEAR_RECOIL_GRADE, _linear_recoil_params

    from magwave.fem2d import E_FORCE_CONTOUR_IN_MATERIAL, ForceError, maxwell_force
    from magwave.fem2d.force import _snap_axis_value

    axis = np.array([0.009, 0.010, 0.011, 0.012], dtype=np.float64)

    def _is_wall(z: float) -> bool:
        return abs(z - 0.010) <= 1e-12 or abs(z - 0.011) <= 1e-12

    snap_mid, delta_mid, used_mid = _snap_axis_value(0.0106, axis, is_interior_boundary=_is_wall)
    assert used_mid is True
    assert snap_mid == pytest.approx(0.0105, rel=1e-12)
    assert delta_mid == pytest.approx(-0.0001, abs=1e-12)

    snap_wall, delta_wall, used_wall = _snap_axis_value(0.0107, axis, is_interior_boundary=_is_wall)
    assert used_wall is False
    assert snap_wall == pytest.approx(0.011, rel=1e-12)
    assert delta_wall == pytest.approx(0.0003, abs=1e-12)

    _, _, _, linear_curve = _linear_recoil_params()
    steel_case = build_magnet_plate_case(0.0)

    eng_coarse = Fem2dEngine(
        element_size=1.0e-3,
        material_model="nonlinear",
        magnet_curves={LINEAR_RECOIL_GRADE: linear_curve},
    )
    res_mid = maxwell_force(
        steel_case, eng_coarse, target="magnet", contour=(0.012, -0.011, 0.01055)
    )
    assert res_mid.contour is not None
    assert res_mid.contour[2] == pytest.approx(0.0105, rel=1e-12)
    assert any("snap delta=" in n for n in res_mid.notes)
    assert any("single-element air-gap cell midline" in n for n in res_mid.notes)

    with pytest.raises(ForceError) as outside_mid_exc:
        maxwell_force(steel_case, eng_coarse, target="magnet", contour=(0.012, -0.011, 0.0102))
    assert outside_mid_exc.value.code == E_FORCE_CONTOUR_IN_MATERIAL

    eng_fine = Fem2dEngine(
        element_size=5.0e-4,
        material_model="nonlinear",
        magnet_curves={LINEAR_RECOIL_GRADE: linear_curve},
    )
    res_snap = maxwell_force(
        steel_case, eng_fine, target="magnet", contour=(0.0121, -0.0111, 0.0104)
    )
    assert res_snap.contour == pytest.approx((0.012, -0.011, 0.0105), rel=1e-12)
    assert any("snapped contour=" in n and "snap delta=" in n for n in res_snap.notes)
    assert not any("single-element air-gap cell midline" in n for n in res_snap.notes)

    with pytest.raises(ForceError) as wall_exc:
        maxwell_force(steel_case, eng_fine, target="magnet", contour=(0.012, -0.011, 0.0101))
    assert wall_exc.value.code == E_FORCE_CONTOUR_IN_MATERIAL


# Bites: changing _force_engine_for_case's refinement box margin away from max(0.5 * r_target, 2 * h) so it shrinks with h
def test_adr0009_refinement_box_margin_is_physical() -> None:
    from magwave.fem2d.force import _force_engine_for_case

    target = Magnet(
        kind="cylinder",
        dims={"radius": 0.010, "length": 0.020},
        br=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.0),
        name="target_mag",
    )
    case = Case(
        name="adr0009_refbox",
        description="Refinement box margin check",
        sources=("unit test",),
        components=(target,),
        probes=(Probe(point=(0.0, 0.0, 0.020), quantity="B", component="z"),),
        expected=(
            ExpectedValue(
                check="cylinder_Bz_axis",
                quantity="Bz",
                value=0.1,
                unit="T",
                tolerance=0.1,
                source="unit test",
            ),
        ),
    )

    eng1, _ = _force_engine_for_case(case, Fem2dEngine(element_size=1.0e-3), target)
    eng2, _ = _force_engine_for_case(case, Fem2dEngine(element_size=5.0e-4), target)
    eng3, _ = _force_engine_for_case(case, Fem2dEngine(element_size=4.0e-3), target)

    assert eng1._refinement_box == pytest.approx((0.0, 0.015, -0.015, 0.015), rel=1e-12)
    assert eng2._refinement_box == pytest.approx(eng1._refinement_box, rel=1e-12)
    assert eng3._refinement_box == pytest.approx((0.0, 0.018, -0.018, 0.018), rel=1e-12)
