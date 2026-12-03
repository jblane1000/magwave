"""ADR enforcement tests for ADRs 0001, 0002, 0003, 0004, and 0010.

Each test function's name names the ADR it enforces, and `-- enforced-by:` tags in
``docs/adr/`` point directly here so structural and packaging rules are machine-checked
rather than left as prose.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from magwave.cases import Case, ExpectedValue, Permeable, Probe, UniformField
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
