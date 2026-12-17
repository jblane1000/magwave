"""Optional PySide6 + PyVista desktop UI for MagWave (PRD FR-061, ADR-0004).

All Qt and PyVista imports are deferred until :func:`require_gui` (or a GUI class/runner)
is actually invoked, so importing :mod:`magwave.gui` or :mod:`magwave.cli` stays strictly
Qt-free and succeeds without the ``gui`` extra installed.
"""

from __future__ import annotations

import copy
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .cases import (
    COIL_DIMS,
    MAGNET_DIMS,
    QUANTITY_UNITS,
    Case,
    Coil,
    Dipole,
    Magnet,
)
from .engines.base import Engine, EngineError, Problem, Result, errors_in
from .report import display_case_file, render_report

MISSING_GUI_MESSAGE = (
    'magwave gui: the GUI extra is not installed; install it with: pip install "magwave[gui]"'
)

GUI_UBUNTU_APT_PACKAGES = (
    "libgl1 libegl1 libglib2.0-0 libfontconfig1 libxkbcommon0 libdbus-1-3 libxrender1"
)

_UBUNTU_GUI_LIB_PACKAGES: dict[str, str] = {
    "libGL.so.1": "libgl1",
    "libEGL.so.1": "libegl1",
    "libglib-2.0.so.0": "libglib2.0-0",
    "libgthread-2.0.so.0": "libglib2.0-0",
    "libxkbcommon.so.0": "libxkbcommon0",
    "libdbus-1.so.3": "libdbus-1-3",
    "libXrender.so.1": "libxrender1",
    "libX11.so.6": "libx11-6",
    "libfreetype.so.6": "libfreetype6",
    "libfontconfig.so.1": "libfontconfig1",
}

_SHARED_LIB_RE = re.compile(r"\b(lib[A-Za-z0-9_.+-]+\.so(?:\.[0-9]+)*)\b")
_FALLBACK_SHARED_LIB_RE = re.compile(r"([^\s:/]+\.so(?:\.[0-9]+)*)")

_ROLE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("magnet: cuboid", "magnet:cuboid"),
    ("magnet: cylinder", "magnet:cylinder"),
    ("magnet: halbach_cylinder", "magnet:halbach_cylinder"),
    ("coil: loop", "coil:loop"),
    ("coil: solenoid", "coil:solenoid"),
    ("dipole", "dipole"),
    ("steel (permeable)", "steel:permeable"),
)

_QT_CLASSES: dict[str, Any] = {}

_ALL_VISUAL_LAYERS: tuple[tuple[str, str], ...] = (
    ("slice", "slices"),
    ("iso_surfaces", "iso-surfaces"),
    ("streamlines", "streamlines"),
)
IMPLEMENTED_VISUALS: frozenset[str] = frozenset({"slice", "streamlines", "iso_surfaces"})
ISO_AUTO_PERCENTILE: float = 90.0

_DEFAULT_COMPONENT_COLOR: str = "steelblue"
_DEFAULT_COMPONENT_OPACITY: float = 0.45
_SELECTED_COMPONENT_COLOR: str = "orangered"
_SELECTED_COMPONENT_OPACITY: float = 0.85
_OPEN_MESH_PICK_TOL_FRACTION: float = 0.05
_EDITABLE_COMPONENT_FIELDS: dict[type[Any], frozenset[str]] = {
    Dipole: frozenset({"moment", "center"}),
    Magnet: frozenset({"br", "center"}),
    Coil: frozenset({"current", "turns", "center"}),
}

_DARK_STYLESHEET = """
QMainWindow#main_window, QMainWindow#main_window > QWidget {
    background-color: #1c2127;
    color: #e6eaef;
    font-size: 12px;
}
QFrame#app_bar {
    background-color: #232931;
    border-bottom: 1px solid #12161b;
}
QLabel#brand_badge {
    background-color: #f0a020;
    color: #1a1305;
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 11px;
    font-weight: 700;
}
QLabel#brand_label {
    color: #e6eaef;
    font-size: 13px;
    font-weight: 700;
    background: transparent;
}
QMenuBar {
    background: transparent;
    color: #cfd7e0;
    border: none;
    spacing: 2px;
}
QMenuBar::item {
    background: transparent;
    color: #cfd7e0;
    padding: 4px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #2d353f;
    color: #e6eaef;
}
QMenu {
    background-color: #232931;
    color: #e6eaef;
    border: 1px solid #3a434e;
    padding: 4px;
}
QMenu::item {
    padding: 5px 18px;
    border-radius: 3px;
}
QMenu::item:selected {
    background-color: #2b323b;
    color: #f0a020;
}
QLabel#document_tab_label {
    background-color: #1c2127;
    color: #dbe2ea;
    border: 1px solid #3a434e;
    border-bottom: 1px solid #1c2127;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 4px 12px;
    font-size: 12px;
}
QLabel[chip="true"] {
    background-color: #232931;
    color: #98a4b1;
    border: 1px solid #3a434e;
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
}
QFrame#toolbar {
    background-color: #1c2127;
    border-bottom: 1px solid #2e363f;
}
QFrame#toolbar QPushButton {
    background-color: #2b323b;
    color: #e6eaef;
    border: 1px solid #3a434e;
    border-radius: 4px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 500;
}
QFrame#toolbar QPushButton:hover {
    background-color: #343c47;
    border-color: #4d5866;
}
QFrame#toolbar QPushButton:disabled {
    background-color: #222830;
    color: #7b8794;
    border-color: #2e363f;
}
QFrame#toolbar QPushButton#run_button {
    background-color: #f0a020;
    border: 1px solid #c9861a;
    color: #1a1305;
    font-weight: 700;
}
QFrame#toolbar QPushButton#run_button:hover {
    background-color: #f5ad38;
}
QFrame#toolbar QPushButton#run_button:disabled {
    background-color: #524226;
    border-color: #3e3320;
    color: #98a4b1;
}
QFrame#toolbar_sep {
    background-color: #3a434e;
    max-width: 1px;
    min-width: 1px;
}
QLabel#solved_pill[state="unsolved"] {
    background-color: #252b33;
    border: 1px solid #3a434e;
    border-radius: 4px;
    padding: 4px 12px;
    color: #98a4b1;
    font-size: 12px;
}
QLabel#solved_pill[state="solved"] {
    background-color: #1f2b24;
    border: 1px solid #2f4a3a;
    border-radius: 4px;
    padding: 4px 12px;
    color: #bfe7cf;
    font-weight: 600;
    font-size: 12px;
}
QLabel#solved_pill[state="error"] {
    background-color: #312023;
    border: 1px solid #5c3138;
    border-radius: 4px;
    padding: 4px 12px;
    color: #f5b7be;
    font-weight: 600;
    font-size: 12px;
}
QFrame#browser_panel {
    background-color: #252b33;
    border-right: 1px solid #3a434e;
}
QFrame#inspector {
    background-color: #252b33;
    border-left: 1px solid #3a434e;
}
QLabel[panelHeader="true"] {
    background-color: #2b323b;
    border-bottom: 1px solid #3a434e;
    color: #98a4b1;
    font-size: 11px;
    font-weight: 700;
    padding: 6px 12px;
}
QTreeWidget#browser_tree {
    background-color: #222830;
    color: #e6eaef;
    border: 1px solid #2e363f;
    border-radius: 4px;
    outline: 0;
}
QTreeWidget#browser_tree::item {
    padding: 4px 6px;
    border-bottom: 1px solid #2a313a;
}
QTreeWidget#browser_tree::item:hover {
    background-color: #272e37;
}
QTreeWidget#browser_tree::item:selected {
    background-color: #2b323b;
    color: #f0a020;
}
QGroupBox {
    background-color: #222830;
    border: 1px solid #2e363f;
    border-radius: 4px;
    margin-top: 14px;
    padding: 12px 8px 8px 8px;
    color: #e6eaef;
    font-size: 12px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    top: 2px;
    padding: 2px 6px;
    background-color: #272e37;
    border: 1px solid #2e363f;
    border-radius: 3px;
    color: #d6dee7;
    font-size: 11px;
    font-weight: 700;
}
QLabel {
    color: #e6eaef;
    background: transparent;
}
QLabel#solve_status_label[state="unsolved"] {
    color: #98a4b1;
}
QLabel#solve_status_label[state="solved"] {
    color: #8ff0c0;
    font-weight: 600;
}
QLabel#solve_status_label[state="error"] {
    color: #f59aa4;
    font-weight: 600;
}
QTableWidget {
    background-color: #1d232a;
    alternate-background-color: #222830;
    color: #e6eaef;
    gridline-color: #2e363f;
    border: 1px solid #2e363f;
    border-radius: 3px;
    selection-background-color: #36404d;
    selection-color: #e6eaef;
}
QHeaderView::section {
    background-color: #272e37;
    color: #98a4b1;
    border: none;
    border-bottom: 1px solid #3a434e;
    border-right: 1px solid #2e363f;
    padding: 4px 6px;
    font-size: 11px;
    font-weight: 700;
}
QListWidget {
    background-color: #1d232a;
    color: #e6eaef;
    border: 1px solid #2e363f;
    border-radius: 3px;
}
QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #1b2128;
    color: #eef3f8;
    border: 1px solid #47525f;
    border-radius: 3px;
    padding: 2px 6px;
    min-height: 22px;
}
QComboBox:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled {
    background-color: #222830;
    color: #7b8794;
    border-color: #2e363f;
}
QComboBox QAbstractItemView {
    background-color: #1d232a;
    color: #e6eaef;
    selection-background-color: #2b323b;
    selection-color: #f0a020;
    border: 1px solid #3a434e;
}
QCheckBox {
    color: #dfe6ee;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid #55616e;
    background-color: #1a2027;
}
QCheckBox::indicator:checked {
    background-color: #f0a020;
    border: 1px solid #c9861a;
}
QPushButton {
    background-color: #2b323b;
    color: #e6eaef;
    border: 1px solid #3a434e;
    border-radius: 4px;
    padding: 5px 12px;
}
QPushButton:hover {
    background-color: #343c47;
}
QPushButton:disabled {
    background-color: #222830;
    color: #7b8794;
    border-color: #2e363f;
}
QSplitter::handle {
    background-color: #2e363f;
}
QSplitter::handle:horizontal {
    width: 2px;
}
QSplitter::handle:vertical {
    height: 2px;
}
QFrame#field_view {
    background-color: #0e141a;
}
QFrame#view_strip {
    background-color: #161c23;
    border-bottom: 1px solid #2e363f;
}
QLabel#view_strip_title {
    color: #d7dfe8;
    font-size: 12px;
    font-weight: 600;
}
QLabel#view_meta_label {
    color: #7b8794;
    font-size: 11px;
}
QLabel#viewport_status_label {
    background-color: #11171d;
    color: #98a4b1;
    padding: 6px 10px;
    border-top: 1px solid #2e363f;
    font-size: 11px;
}
QStatusBar {
    background-color: #141a20;
    color: #c9d4df;
    border-top: 1px solid #3a434e;
    font-size: 11.5px;
}
"""


def _match_expected_for_probe(
    probe: Any,
    expected: Sequence[Any],
    fallback_index: int = 0,
) -> Any | None:
    """Match ``probe`` against ``expected`` entries using quantity/component conventions."""
    if not expected:
        return None
    if probe.component == "magnitude":
        candidates = (f"|{probe.quantity}|", probe.quantity, f"{probe.quantity}_mag")
    else:
        candidates = (f"{probe.quantity}{probe.component}", f"{probe.quantity}_{probe.component}")

    for item in expected:
        if item.quantity in candidates:
            return item

    lowered = {candidate.lower() for candidate in candidates}
    for item in expected:
        if item.quantity.lower() in lowered:
            return item

    if 0 <= fallback_index < len(expected):
        return expected[fallback_index]
    return expected[0]


def _unimplemented_visuals_notice(
    implemented: frozenset[str] = IMPLEMENTED_VISUALS,
) -> str:
    """Return the remaining 'not implemented in v1' notice for unimplemented visual layers."""
    missing = [label for key, label in _ALL_VISUAL_LAYERS if key not in implemented]
    if not missing:
        return ""
    joined = "/".join(missing)
    return f"{joined[0].upper()}{joined[1:]} are not implemented in v1."


@dataclass(frozen=True)
class VisualOptions:
    """Opt-in FR-051 field visualisation settings for :class:`FieldViewport`."""

    show_slice: bool = False
    slice_axis: str = "z"
    slice_offset: float | None = None
    show_streamlines: bool = False
    show_iso: bool = False
    iso_value: float | None = None
    slice_resolution: int = 41
    volume_resolution: int = 21
    streamline_steps: int = 200
    streamline_seeds: Any | None = None


class MissingGuiError(RuntimeError):
    """Raised when the desktop UI is unavailable due to a missing ``gui`` extra or system library."""


class RoleAssignmentError(ValueError):
    """Raised when a requested component role/kind change is forbidden by the case model."""


@dataclass(frozen=True)
class Steel:
    """Placeholder permeable-material body used to exercise capability-gap validation (FR-041).

    The Tier 0 analytic engine cannot model permeable material and rejects any case
    containing a :class:`Steel` component via :meth:`Engine.validate`.
    """

    kind: str = "cuboid"
    dims: Mapping[str, float] = None  # type: ignore[assignment]
    mu_r: float = 1000.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ""

    def __post_init__(self) -> None:
        if self.dims is None:
            object.__setattr__(self, "dims", {"size_x": 0.02, "size_y": 0.02, "size_z": 0.02})


def with_component(case: Case, component: Any, index: int = 0) -> Case:
    """Return a shallow-copied :class:`Case` with ``components[index]`` replaced.

    Intended for constructing capability-gap cases (e.g. injecting :class:`Steel`)
    that bypass ``Case`` schema construction so an engine's ``validate()`` rejects them.
    """
    components = list(case.components)
    components[index] = component
    clone = copy.copy(case)
    object.__setattr__(clone, "components", tuple(components))
    return clone


def _extract_missing_shared_library(exc: ImportError) -> str | None:
    """Extract a missing ``.so`` library name from ``exc`` when a system shared object failed to load."""
    if isinstance(exc, ModuleNotFoundError):
        return None
    message = str(exc)
    match = _SHARED_LIB_RE.search(message)
    if match is not None:
        return match.group(1)
    if "cannot open shared object file" in message:
        fallback = _FALLBACK_SHARED_LIB_RE.search(message)
        if fallback is not None:
            return fallback.group(1)
    return None


def _diagnose_gui_import_error(exc: ImportError) -> str:
    """Return a user-facing message distinguishing a missing ``gui`` extra from a missing system library."""
    lib_name = _extract_missing_shared_library(exc)
    if lib_name is None:
        return MISSING_GUI_MESSAGE

    pkg = _UBUNTU_GUI_LIB_PACKAGES.get(lib_name)
    if pkg is not None:
        return (
            f"magwave gui: the Python GUI extra is installed, but system library '{lib_name}' "
            f"could not be loaded (this is a system package problem, not a Python one; "
            f"on Ubuntu/Debian install '{pkg}'). Example: "
            f"sudo apt-get install -y --no-install-recommends {GUI_UBUNTU_APT_PACKAGES}"
        )
    return (
        f"magwave gui: the Python GUI extra is installed, but system library '{lib_name}' "
        f"could not be loaded (this is a system package problem, not a Python one). "
        f"Install the missing system library package for your OS; on Ubuntu/Debian the "
        f"Qt 6 / OpenGL prerequisites are: "
        f"sudo apt-get install -y --no-install-recommends {GUI_UBUNTU_APT_PACKAGES}"
    )


def require_gui() -> tuple[Any, Any, Any, Any, Any]:
    """Import and return ``(PySide6, QtCore, QtGui, QtWidgets, pyvista)`` or raise :class:`MissingGuiError`."""
    try:
        import PySide6
        import pyvista as pv
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError as exc:
        raise MissingGuiError(_diagnose_gui_import_error(exc)) from exc
    return PySide6, QtCore, QtGui, QtWidgets, pv


def has_live_display() -> bool:
    """Return ``True`` only when Qt is not offscreen and a graphical display is available."""
    platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if platform == "offscreen":
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _default_engine() -> Engine:
    from .engines.magpylib_engine import MagpylibEngine

    return MagpylibEngine()


def _component_role(component: Any) -> str:
    if isinstance(component, Magnet):
        return "magnet"
    if isinstance(component, Coil):
        return "coil"
    if isinstance(component, Dipole):
        return "dipole"
    if isinstance(component, Steel):
        return "steel"
    return type(component).__name__.lower()


def _component_kind(component: Any) -> str:
    if isinstance(component, Magnet | Coil | Steel):
        return component.kind
    if isinstance(component, Dipole):
        return "point_dipole"
    return "unknown"


def _component_option_key(component: Any) -> str:
    if isinstance(component, Magnet):
        return f"magnet:{component.kind}"
    if isinstance(component, Coil):
        return f"coil:{component.kind}"
    if isinstance(component, Dipole):
        return "dipole"
    if isinstance(component, Steel):
        return "steel:permeable"
    return _component_role(component)


def _component_params_text(component: Any) -> str:
    if isinstance(component, Magnet):
        dims = ", ".join(f"{k}={v:g} m" for k, v in component.dims.items())
        demag = f", demag={component.demag_curve}" if component.demag_curve else ""
        return f"Br={component.br} T, center={component.center} m, {dims}{demag}"
    if isinstance(component, Coil):
        dims = ", ".join(f"{k}={v:g} m" for k, v in component.dims.items())
        return f"I={component.current:g} A, turns={component.turns}, center={component.center} m, {dims}"
    if isinstance(component, Dipole):
        return f"moment={component.moment} A m^2, center={component.center} m"
    if isinstance(component, Steel):
        dims = ", ".join(f"{k}={v:g} m" for k, v in component.dims.items())
        return f"mu_r={component.mu_r:g}, center={component.center} m, {dims}"
    return repr(component)


def _adapt_magnet_dims(component: Magnet, target_kind: str) -> dict[str, float]:
    dims = component.dims
    if target_kind == component.kind:
        return dict(dims)
    if component.kind == "cuboid":
        sx, sy, sz = dims["size_x"], dims["size_y"], dims["size_z"]
        radius = 0.5 * min(sx, sy)
        inner = 0.5 * radius
        length = sz
    elif component.kind == "cylinder":
        radius = dims["radius"]
        inner = 0.5 * radius
        length = dims["length"]
        sx = sy = 2.0 * radius
        sz = length
    elif component.kind == "sphere":
        radius = dims["radius"]
        inner = 0.5 * radius
        length = 2.0 * radius
        sx = sy = sz = 2.0 * radius
    else:
        radius = dims["outer_radius"]
        inner = dims["inner_radius"]
        length = 2.0 * radius
        sx = sy = sz = 2.0 * radius

    if target_kind == "cuboid":
        return {"size_x": sx, "size_y": sy, "size_z": sz}
    if target_kind == "cylinder":
        return {"radius": radius, "length": length}
    if target_kind == "sphere":
        return {"radius": radius}
    return {"inner_radius": inner, "outer_radius": radius}


def _adapt_coil_dims(component: Coil, target_kind: str) -> dict[str, float]:
    dims = component.dims
    if target_kind == component.kind:
        return dict(dims)
    if target_kind == "loop":
        return {"radius": dims["outer_radius"]}
    radius = dims["radius"]
    return {"inner_radius": radius, "outer_radius": radius, "length": radius}


def convert_component_role(component: Any, target: str) -> Any:
    """Convert ``component`` to ``target`` role/kind where permitted by :mod:`magwave.cases`.

    Raises :class:`RoleAssignmentError` with an explanation when the model forbids the edit.
    """
    raw = target.strip().lower()
    label = getattr(component, "name", "") or _component_role(component)

    if raw in ("steel", "permeable", "steel:permeable"):
        raise RoleAssignmentError(
            f"Cannot assign {label!r} to permeable steel: case schema magwave.case/2 models "
            "free-space sources (magnet, coil, dipole) only; permeable material requires Tier 1 FEM."
        )

    if isinstance(component, Magnet):
        if raw == "magnet":
            return component
        kind = raw.split(":", 1)[1] if raw.startswith("magnet:") else raw
        if kind in MAGNET_DIMS:
            return replace(component, kind=kind, dims=_adapt_magnet_dims(component, kind))
        raise RoleAssignmentError(
            f"Model forbids changing magnet {label!r} to {target!r}: a Magnet carries "
            "remanence Br and can only take magnet kinds "
            "(cuboid, cylinder, halbach_cylinder, sphere)."
        )

    if isinstance(component, Coil):
        if raw == "coil":
            return component
        kind = raw.split(":", 1)[1] if raw.startswith("coil:") else raw
        if kind in COIL_DIMS:
            return replace(component, kind=kind, dims=_adapt_coil_dims(component, kind))
        raise RoleAssignmentError(
            f"Model forbids changing coil {label!r} to {target!r}: a Coil carries current and "
            "turns and can only take coil kinds (loop, solenoid)."
        )

    if isinstance(component, Dipole):
        if raw in ("dipole", "dipole:dipole"):
            return component
        raise RoleAssignmentError(
            f"Model forbids changing dipole {label!r} to {target!r}: a Dipole is an ideal "
            "point moment with no geometric dimensions."
        )

    raise RoleAssignmentError(
        f"Model forbids reassigning component {label!r} of type {type(component).__name__}."
    )


def _component_mesh(pv: Any, component: Any) -> Any:
    cx, cy, cz = component.center
    if isinstance(component, Magnet):
        dims = component.dims
        if component.kind == "cuboid":
            hx = 0.5 * dims["size_x"]
            hy = 0.5 * dims["size_y"]
            hz = 0.5 * dims["size_z"]
            return pv.Box(bounds=(cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz))
        if component.kind == "cylinder":
            return pv.Cylinder(
                center=component.center,
                direction=(0.0, 0.0, 1.0),
                radius=dims["radius"],
                height=dims["length"],
            )
        if component.kind == "sphere":
            return pv.Sphere(radius=dims["radius"], center=component.center)
        height = max(2.0 * dims["outer_radius"], 0.01)
        outer = pv.Cylinder(
            center=component.center,
            direction=(0.0, 0.0, 1.0),
            radius=dims["outer_radius"],
            height=height,
            capping=False,
        )
        inner = pv.Cylinder(
            center=component.center,
            direction=(0.0, 0.0, 1.0),
            radius=dims["inner_radius"],
            height=height,
            capping=False,
        )
        return outer + inner
    if isinstance(component, Coil):
        dims = component.dims
        if component.kind == "loop":
            loop = pv.Circle(radius=dims["radius"])
            loop.translate(component.center, inplace=True)
            return loop
        return pv.Cylinder(
            center=component.center,
            direction=(0.0, 0.0, 1.0),
            radius=dims["outer_radius"],
            height=dims["length"],
            capping=False,
        )
    if isinstance(component, Steel):
        dims = component.dims
        if component.kind == "cylinder" and "radius" in dims and "length" in dims:
            return pv.Cylinder(
                center=component.center,
                direction=(0.0, 0.0, 1.0),
                radius=dims["radius"],
                height=dims["length"],
            )
        hx = 0.5 * dims.get("size_x", 0.02)
        hy = 0.5 * dims.get("size_y", 0.02)
        hz = 0.5 * dims.get("size_z", 0.02)
        return pv.Box(bounds=(cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz))
    return pv.Sphere(radius=0.03, center=component.center)


def _closest_point_distance(mesh: Any, pt: np.ndarray) -> float | None:
    """Return Euclidean distance from ``pt`` to the closest point on ``mesh``."""
    query = tuple(float(coord) for coord in pt)
    if hasattr(mesh, "find_closest_cell"):
        cell_id, closest = mesh.find_closest_cell(query, return_closest_point=True)
        if cell_id >= 0:
            return float(np.linalg.norm(pt - np.asarray(closest, dtype=float)))
    if hasattr(mesh, "find_closest_point") and hasattr(mesh, "points"):
        closest_idx = int(mesh.find_closest_point(query))
        if 0 <= closest_idx < len(mesh.points):
            closest_pt = np.asarray(mesh.points[closest_idx], dtype=float)
            return float(np.linalg.norm(pt - closest_pt))
    return None


def pick_component(
    component_meshes: Sequence[tuple[str, Any]],
    point: Sequence[float],
) -> int | None:
    """Return the index of the component mesh containing ``point``, else ``None``.

    Pure function of ``component_meshes`` and ``point`` (no Qt or GL picking state).
    For closed solid meshes, containment is checked via ``find_contains`` (when present)
    or ``select_interior_points(..., check_surface=True)`` on a cleaned closed surface,
    with a tight surface tolerance. For open/thin meshes (such as circular coil loops or
    uncapped solenoids), a deterministic closest-point fallback matches points within
    ``_OPEN_MESH_PICK_TOL_FRACTION`` (5%) of the mesh bounding-box diagonal.
    """
    try:
        pt = np.asarray(point, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if pt.size != 3 or not np.all(np.isfinite(pt)):
        return None

    hits: list[tuple[int, float, int]] = []
    for idx, (_, mesh) in enumerate(component_meshes):
        if mesh is None or getattr(mesh, "n_points", 0) <= 0:
            continue
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        extent = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
        bbox_center = np.array(
            [0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)],
            dtype=float,
        )
        surface_tol = max(1e-9, 1e-6 * extent)
        open_tol = max(1e-9, _OPEN_MESH_PICK_TOL_FRACTION * extent)

        if hasattr(mesh, "find_contains") and mesh.find_contains(tuple(float(c) for c in pt)):
            hits.append((0, float(np.linalg.norm(pt - bbox_center)), idx))
            continue

        cleaned = mesh.clean() if hasattr(mesh, "clean") else mesh
        is_closed = getattr(cleaned, "n_open_edges", 1) == 0 and getattr(cleaned, "n_cells", 0) > 0
        pad = surface_tol if is_closed else open_tol
        if (
            pt[0] < xmin - pad
            or pt[0] > xmax + pad
            or pt[1] < ymin - pad
            or pt[1] > ymax + pad
            or pt[2] < zmin - pad
            or pt[2] > zmax + pad
        ):
            continue

        if is_closed:
            pt_mesh = type(cleaned)(pt.reshape(1, 3))
            if hasattr(pt_mesh, "select_interior_points"):
                sel = pt_mesh.select_interior_points(cleaned, check_surface=True)
                inside = bool(sel.point_data["selected_points"][0])
            else:
                sel = pt_mesh.select_enclosed_points(cleaned, check_surface=True)
                inside = bool(sel.point_data["SelectedPoints"][0])
            if inside:
                hits.append((0, float(np.linalg.norm(pt - bbox_center)), idx))
                continue
            dist = _closest_point_distance(mesh, pt)
            if dist is not None and dist <= surface_tol:
                hits.append((0, float(np.linalg.norm(pt - bbox_center)), idx))
        else:
            dist = _closest_point_distance(mesh, pt)
            if dist is not None and dist <= open_tol:
                hits.append((1, dist, idx))

    if not hits:
        return None
    return min(hits)[2]


def pick_component_along_ray(
    component_meshes: Sequence[tuple[str, Any]],
    origin: Sequence[float],
    direction: Sequence[float],
) -> int | None:
    """Return the nearest component mesh index intersected by ``origin + t * direction`` (``t >= 0``).

    Pure function of ``component_meshes`` and the world-space ray (no Qt or GL picking).
    """
    try:
        orig = np.asarray(origin, dtype=float).reshape(-1)
        dir_vec = np.asarray(direction, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if orig.size != 3 or dir_vec.size != 3:
        return None
    if not (np.all(np.isfinite(orig)) and np.all(np.isfinite(dir_vec))):
        return None
    norm = float(np.linalg.norm(dir_vec))
    if norm <= 0.0:
        return None
    unit_dir = dir_vec / norm

    best: tuple[float, int] | None = None
    for idx, (_, mesh) in enumerate(component_meshes):
        if mesh is None or getattr(mesh, "n_points", 0) <= 0 or not hasattr(mesh, "ray_trace"):
            continue
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        center = np.array(
            [0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)],
            dtype=float,
        )
        radius = 0.5 * float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
        t_far = float(np.dot(center - orig, unit_dir)) + radius
        if t_far < 0.0:
            continue
        end_point = orig + (t_far + max(1.0, radius)) * unit_dir
        pts, _ = mesh.ray_trace(orig, end_point)
        if len(pts) == 0:
            continue
        t_vals = (np.asarray(pts, dtype=float).reshape(-1, 3) - orig) @ unit_dir
        forward = t_vals[t_vals >= -1e-12]
        if len(forward) == 0:
            continue
        t_hit = max(0.0, float(np.min(forward)))
        candidate = (t_hit, idx)
        if best is None or candidate < best:
            best = candidate

    return best[1] if best is not None else None


def _view_ray_from_display_point(
    renderer: Any, x: float, y: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert display coordinates ``(x, y)`` into a world-space ``(origin, direction)`` ray."""
    world_points: list[np.ndarray] = []
    for z_ndc in (0.0, 1.0):
        renderer.SetDisplayPoint(float(x), float(y), z_ndc)
        renderer.DisplayToWorld()
        hom = renderer.GetWorldPoint()
        if len(hom) != 4 or hom[3] == 0.0:
            return None
        pt = np.array([hom[0] / hom[3], hom[1] / hom[3], hom[2] / hom[3]], dtype=float)
        if not np.all(np.isfinite(pt)):
            return None
        world_points.append(pt)
    direction = world_points[1] - world_points[0]
    if float(np.linalg.norm(direction)) <= 0.0:
        return None
    return world_points[0], direction


def _scalar_bar_title(result: Result | None) -> str:
    if result is None or not result.samples:
        return ""
    units = [f"{sample.quantity} ({sample.unit})" for sample in result.samples]
    seen: list[str] = []
    for item in units:
        if item not in seen:
            seen.append(item)
    return ", ".join(seen)


def _scene_extent(component_meshes: list[tuple[str, Any]], points: np.ndarray) -> float:
    coords: list[np.ndarray] = []
    if len(points):
        coords.append(points)
    for _, mesh in component_meshes:
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        coords.append(np.array([[xmin, ymin, zmin], [xmax, ymax, zmax]], dtype=float))
    if not coords:
        return 1.0
    stacked = np.vstack(coords)
    span = np.max(stacked, axis=0) - np.min(stacked, axis=0)
    diag = float(np.linalg.norm(span))
    return diag if diag > 0.0 else 1.0


def _scene_bounds(
    component_meshes: list[tuple[str, Any]], points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return padded ``(lo, hi)`` 3D scene bounds covering components and probe points."""
    coords: list[np.ndarray] = []
    if len(points):
        coords.append(np.asarray(points, dtype=float).reshape(-1, 3))
    for _, mesh in component_meshes:
        xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
        coords.append(np.array([[xmin, ymin, zmin], [xmax, ymax, zmax]], dtype=float))
    if not coords:
        return np.array([-0.5, -0.5, -0.5], dtype=float), np.array([0.5, 0.5, 0.5], dtype=float)
    stacked = np.vstack(coords)
    raw_lo = np.min(stacked, axis=0)
    raw_hi = np.max(stacked, axis=0)
    mid = 0.5 * (raw_lo + raw_hi)
    span = raw_hi - raw_lo
    max_span = float(np.max(span))
    if max_span <= 0.0:
        max_span = 1.0
    half = np.maximum(0.5 * span, 0.25 * max_span) * 1.25
    return mid - half, mid + half


def _case_scene_bounds(pv: Any, case: Case) -> tuple[np.ndarray, np.ndarray]:
    component_meshes = [
        (getattr(component, "name", "") or f"#{idx}", _component_mesh(pv, component))
        for idx, component in enumerate(case.components)
    ]
    points = np.array([probe.point for probe in case.probes], dtype=float)
    return _scene_bounds(component_meshes, points)


def _engine_supports_sampling(engine: Any) -> bool:
    """Return ``True`` when ``engine`` exposes a callable ``sample(case, points)`` method."""
    return callable(getattr(engine, "sample", None))


def _sample_b_and_magnitude(
    engine: Any, case: Case, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``B`` in tesla via ``engine.sample`` and return ``(B_vectors, |B|)``."""
    field = np.asarray(engine.sample(case, points), dtype=float).reshape(-1, 3)
    magnitude = np.linalg.norm(field, axis=1)
    return field, magnitude


def _build_slice_dataset(
    pv: Any,
    engine: Any,
    case: Case,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    axis: str,
    offset: float | None,
    resolution: int,
) -> tuple[Any, np.ndarray, np.ndarray, str]:
    """Build a PyVista ``StructuredGrid`` slice plane sampled through ``engine.sample``."""
    axis_key = axis.strip().lower()
    axis_map = {"x": (0, 1, 2), "y": (1, 0, 2), "z": (2, 0, 1)}
    if axis_key not in axis_map:
        raise ValueError(f"slice_axis must be 'x', 'y', or 'z', got {axis!r}")
    res = int(resolution)
    if res < 2:
        raise ValueError(f"slice_resolution must be >= 2, got {resolution}")

    fixed_idx, u_idx, v_idx = axis_map[axis_key]
    plane_offset = float(0.5 * (lo[fixed_idx] + hi[fixed_idx])) if offset is None else float(offset)

    u_vals = np.linspace(float(lo[u_idx]), float(hi[u_idx]), res)
    v_vals = np.linspace(float(lo[v_idx]), float(hi[v_idx]), res)
    u_grid, v_grid = np.meshgrid(u_vals, v_vals, indexing="ij")

    coords: list[np.ndarray] = [
        np.empty((res, res, 1), dtype=float),
        np.empty((res, res, 1), dtype=float),
        np.empty((res, res, 1), dtype=float),
    ]
    coords[fixed_idx] = np.full((res, res, 1), plane_offset, dtype=float)
    coords[u_idx] = u_grid[:, :, None]
    coords[v_idx] = v_grid[:, :, None]

    grid = pv.StructuredGrid(coords[0], coords[1], coords[2])
    slice_points = np.asarray(grid.points, dtype=float).copy()
    field, magnitude = _sample_b_and_magnitude(engine, case, slice_points)
    grid.point_data["B"] = field
    grid.point_data["B_magnitude"] = magnitude
    title = f"|B| ({QUANTITY_UNITS['B']})"
    return grid, slice_points, magnitude, title


def _default_streamline_seeds(case: Case, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Return case probe coordinates when present, otherwise a 3x3 mid-plane seed grid."""
    if case.probes:
        return np.array([probe.point for probe in case.probes], dtype=float).reshape(-1, 3)
    xs = np.linspace(float(lo[0] + 0.2 * (hi[0] - lo[0])), float(hi[0] - 0.2 * (hi[0] - lo[0])), 3)
    ys = np.linspace(float(lo[1] + 0.2 * (hi[1] - lo[1])), float(hi[1] - 0.2 * (hi[1] - lo[1])), 3)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = np.full_like(gx, float(0.5 * (lo[2] + hi[2])))
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _unit_field_directions(
    engine: Any, case: Case, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(unit_B, valid_mask)`` at ``points``, marking zero/non-finite fields invalid."""
    field, mag = _sample_b_and_magnitude(engine, case, points)
    valid = np.all(np.isfinite(field), axis=1) & np.isfinite(mag) & (mag > 0.0)
    dirs = np.zeros_like(field)
    dirs[valid] = field[valid] / mag[valid, None]
    return dirs, valid


def _build_streamline_dataset(
    pv: Any,
    engine: Any,
    case: Case,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    steps: int,
    seeds: Any | None,
) -> tuple[Any, np.ndarray]:
    """Integrate magnetic field lines with batched RK4 and return ``(PolyData, seeds)``."""
    seed_arr = (
        _default_streamline_seeds(case, lo, hi)
        if seeds is None
        else np.asarray(seeds, dtype=float).reshape(-1, 3)
    )
    if len(seed_arr) == 0:
        return pv.PolyData(), seed_arr

    extent = float(np.linalg.norm(hi - lo))
    if extent <= 0.0:
        extent = 1.0
    step_size = extent / 100.0
    n_steps = max(1, int(steps))

    lines: list[list[np.ndarray]] = [[seed.copy()] for seed in seed_arr]
    active_ids = np.arange(len(seed_arr), dtype=int)
    pos = seed_arr.copy()

    for _ in range(n_steps):
        if len(active_ids) == 0:
            break
        k1, ok1 = _unit_field_directions(engine, case, pos)
        if not np.any(ok1):
            break
        active_ids, pos, k1 = active_ids[ok1], pos[ok1], k1[ok1]

        k2, ok2 = _unit_field_directions(engine, case, pos + 0.5 * step_size * k1)
        if not np.any(ok2):
            break
        active_ids, pos, k1, k2 = active_ids[ok2], pos[ok2], k1[ok2], k2[ok2]

        k3, ok3 = _unit_field_directions(engine, case, pos + 0.5 * step_size * k2)
        if not np.any(ok3):
            break
        active_ids, pos, k1, k2, k3 = (
            active_ids[ok3],
            pos[ok3],
            k1[ok3],
            k2[ok3],
            k3[ok3],
        )

        k4, ok4 = _unit_field_directions(engine, case, pos + step_size * k3)
        if not np.any(ok4):
            break
        active_ids, pos, k1, k2, k3, k4 = (
            active_ids[ok4],
            pos[ok4],
            k1[ok4],
            k2[ok4],
            k3[ok4],
            k4[ok4],
        )

        p_next = pos + (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        in_bounds = np.all(np.isfinite(p_next), axis=1) & np.all(
            (p_next >= lo) & (p_next <= hi), axis=1
        )
        if not np.any(in_bounds):
            break
        active_ids = active_ids[in_bounds]
        pos = p_next[in_bounds]
        for idx, pt in zip(active_ids, pos, strict=True):
            lines[int(idx)].append(pt.copy())

    valid_lines = [np.vstack(pts) for pts in lines if len(pts) >= 2]
    if not valid_lines:
        return pv.PolyData(), seed_arr

    all_points = np.vstack(valid_lines)
    connectivity: list[int] = []
    offset = 0
    for line_pts in valid_lines:
        count = len(line_pts)
        connectivity.append(count)
        connectivity.extend(range(offset, offset + count))
        offset += count
    poly = pv.PolyData(all_points, lines=np.asarray(connectivity, dtype=np.int64))
    return poly, seed_arr


def _build_iso_dataset(
    pv: Any,
    engine: Any,
    case: Case,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    resolution: int,
    iso_value: float | None,
) -> tuple[Any, np.ndarray, np.ndarray, float | None, Any, str]:
    """Sample ``|B|`` on a 3D ``ImageData`` grid and extract an iso-surface ``PolyData``."""
    res = int(resolution)
    if res < 2:
        raise ValueError(f"volume_resolution must be >= 2, got {resolution}")

    spacing = (hi - lo) / float(res - 1)
    volume = pv.ImageData(
        dimensions=(res, res, res),
        spacing=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
        origin=(float(lo[0]), float(lo[1]), float(lo[2])),
    )
    volume_points = np.asarray(volume.points, dtype=float).copy()
    _, volume_values = _sample_b_and_magnitude(engine, case, volume_points)
    volume.point_data["B_magnitude"] = volume_values
    title = f"|B| ({QUANTITY_UNITS['B']})"

    finite_vals = volume_values[np.isfinite(volume_values)]
    chosen: float | None
    if iso_value is None:
        if len(finite_vals):
            p = float(np.percentile(finite_vals, ISO_AUTO_PERCENTILE))
            vmin = float(np.min(finite_vals))
            vmax = float(np.max(finite_vals))
            if vmin < p < vmax:
                chosen = p
            elif vmin < vmax:
                chosen = 0.5 * (vmin + vmax)
            else:
                chosen = None
        else:
            chosen = None
    else:
        chosen = float(iso_value)

    if chosen is not None and len(finite_vals):
        iso_mesh = volume.contour([chosen], scalars="B_magnitude")
    else:
        iso_mesh = pv.PolyData()
    return volume, volume_points, volume_values, chosen, iso_mesh, title


def _build_qt_classes() -> dict[str, Any]:
    if _QT_CLASSES:
        return _QT_CLASSES

    _, QtCore, _, QtWidgets, pv = require_gui()

    from pyvista.plotting.plotter import BasePlotter
    from pyvista.plotting.render_window_interactor import RenderWindowInteractor
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

    class _QtPlotter(QVTKRenderWindowInteractor, BasePlotter):
        # ``QVTKRenderWindowInteractor`` derives from ``QWidget``, so in this MRO
        # Qt's own ``render``/``update``/``close`` shadow ``BasePlotter``'s.
        # PyVista internals call ``self.parent.render()`` during ``add_mesh``, and
        # ``QWidget.render`` requires a QPaintDevice argument, which raises
        # ``TypeError: not enough arguments``. Rebind the three colliding names to
        # their BasePlotter implementations so the object behaves as a plotter
        # rather than as a bare widget. See the regression test in test_gui.py.
        render = BasePlotter.render
        update = BasePlotter.update
        close = BasePlotter.close

        def __init__(self, widget_parent: Any = None) -> None:
            QVTKRenderWindowInteractor.__init__(self, widget_parent)
            BasePlotter.__init__(self)
            self._initialized = False
            self.ren_win = self.GetRenderWindow()
            for renderer in self.renderers:
                self.ren_win.AddRenderer(renderer)
            self.iren = RenderWindowInteractor(
                self, light_follow_camera=False, interactor=self._Iren
            )
            self.iren.set_render_window(self.ren_win)
            self.reset_key_events()
            self.iren.enable_interactor_style()
            self.set_background(self._theme.background)
            self._Iren.Initialize()
            self._initialized = True

        def closeEvent(self, event: Any) -> None:
            BasePlotter.close(self)
            QVTKRenderWindowInteractor.closeEvent(self, event)

    def _create_embedded_plotter(parent: Any) -> Any:
        return _QtPlotter(parent)

    class FieldViewport(QtWidgets.QWidget):
        """3D PyVista viewport showing component geometry, probes, glyphs, and FR-051 visuals.

        In headless or ``QT_QPA_PLATFORM=offscreen`` sessions without a display context,
        it constructs the genuine PyVista datasets in memory without claiming
        a live OpenGL render took place.
        """

        componentPicked = QtCore.Signal(int)

        def __init__(self, parent: Any = None, *, engine: Engine | None = None) -> None:
            super().__init__(parent)
            self._pv = pv
            self.engine: Engine = engine if engine is not None else _default_engine()
            self.component_meshes: list[tuple[str, Any]] = []
            self.selected_component_index: int | None = None
            self.probe_mesh: Any | None = None
            self.glyph_mesh: Any | None = None
            self.scalar_bar_title: str = ""
            self.visual_notices: list[str] = []
            self.slice_mesh: Any | None = None
            self.slice_points: np.ndarray | None = None
            self.slice_values: np.ndarray | None = None
            self.slice_scalar_bar_title: str = ""
            self.streamline_mesh: Any | None = None
            self.streamline_seeds: np.ndarray | None = None
            self.volume_mesh: Any | None = None
            self.volume_points: np.ndarray | None = None
            self.volume_values: np.ndarray | None = None
            self.iso_value: float | None = None
            self.iso_mesh: Any | None = None
            self.iso_scalar_bar_title: str = ""
            self.is_rendering_live: bool = False
            self.plotter: Any | None = None

            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)

            self.status_label = QtWidgets.QLabel(
                "No case loaded. Open a case to build geometry and probe datasets."
            )
            self.status_label.setWordWrap(True)
            self.status_label.setObjectName("viewport_status_label")

            if has_live_display():
                try:
                    self.plotter = _create_embedded_plotter(self)
                    self.is_rendering_live = True
                    self.plotter.iren.add_observer(
                        "LeftButtonPressEvent", self._on_plotter_left_click
                    )
                    layout.addWidget(self.plotter, stretch=1)
                except Exception as exc:  # pragma: no cover - hardware/driver dependent
                    self.plotter = None
                    self.is_rendering_live = False
                    self.status_label.setText(
                        f"PyVista live 3D render unavailable ({exc}); datasets built in memory."
                    )
            layout.addWidget(self.status_label)

        def update_scene(
            self,
            case: Case | None,
            result: Result | None = None,
            visuals: VisualOptions | None = None,
            *,
            engine: Engine | None = None,
        ) -> None:
            self.component_meshes = []
            self.probe_mesh = None
            self.glyph_mesh = None
            self.scalar_bar_title = ""
            self.visual_notices = []
            self.slice_mesh = None
            self.slice_points = None
            self.slice_values = None
            self.slice_scalar_bar_title = ""
            self.streamline_mesh = None
            self.streamline_seeds = None
            self.volume_mesh = None
            self.volume_points = None
            self.volume_values = None
            self.iso_value = None
            self.iso_mesh = None
            self.iso_scalar_bar_title = ""

            if case is None:
                self.selected_component_index = None
                if self.plotter is not None:
                    self.plotter.clear()
                self.status_label.setText("No case loaded.")
                return

            for idx, component in enumerate(case.components):
                label = getattr(component, "name", "") or f"#{idx}"
                self.component_meshes.append((label, _component_mesh(self._pv, component)))

            if self.selected_component_index is not None and not (
                0 <= self.selected_component_index < len(self.component_meshes)
            ):
                self.selected_component_index = None

            points = np.array([probe.point for probe in case.probes], dtype=float)
            self.probe_mesh = self._pv.PolyData(points)
            if result is not None and len(result.samples) == len(case.probes):
                self.probe_mesh.point_data["value"] = np.asarray(result.values(), dtype=float)
                self.probe_mesh.point_data["vector"] = np.asarray(
                    [sample.vector for sample in result.samples], dtype=float
                )
                extent = _scene_extent(self.component_meshes, points)
                factor = max(0.05, 0.15 * extent)
                self.glyph_mesh = self.probe_mesh.glyph(orient="vector", scale=False, factor=factor)
                self.scalar_bar_title = _scalar_bar_title(result)

            if visuals is not None and (
                visuals.show_slice or visuals.show_streamlines or visuals.show_iso
            ):
                active_engine = engine if engine is not None else self.engine
                self._update_visual_layers(case, points, visuals, active_engine)

            self._render_if_live()
            self._update_status_text(case, result)

        def _update_visual_layers(
            self,
            case: Case,
            points: np.ndarray,
            visuals: VisualOptions,
            active_engine: Engine,
        ) -> None:
            if not _engine_supports_sampling(active_engine):
                engine_id = active_engine.capabilities().engine_id
                self.visual_notices.append(
                    f"Field visualisation (slice/streamlines/iso-surfaces) is not available on "
                    f"this engine ({engine_id}: no point sampler)."
                )
                return

            lo, hi = _scene_bounds(self.component_meshes, points)
            if visuals.show_slice:
                try:
                    (
                        self.slice_mesh,
                        self.slice_points,
                        self.slice_values,
                        self.slice_scalar_bar_title,
                    ) = _build_slice_dataset(
                        self._pv,
                        active_engine,
                        case,
                        lo,
                        hi,
                        axis=visuals.slice_axis,
                        offset=visuals.slice_offset,
                        resolution=visuals.slice_resolution,
                    )
                except (EngineError, ValueError) as exc:
                    self.slice_mesh = None
                    self.slice_points = None
                    self.slice_values = None
                    self.slice_scalar_bar_title = ""
                    self.visual_notices.append(
                        f"Slice plane is not available on this engine ({exc})."
                    )

            if visuals.show_streamlines:
                try:
                    self.streamline_mesh, self.streamline_seeds = _build_streamline_dataset(
                        self._pv,
                        active_engine,
                        case,
                        lo,
                        hi,
                        steps=visuals.streamline_steps,
                        seeds=visuals.streamline_seeds,
                    )
                except (EngineError, ValueError) as exc:
                    self.streamline_mesh = None
                    self.streamline_seeds = None
                    self.visual_notices.append(
                        f"Streamlines are not available on this engine ({exc})."
                    )

            if visuals.show_iso:
                try:
                    (
                        self.volume_mesh,
                        self.volume_points,
                        self.volume_values,
                        self.iso_value,
                        self.iso_mesh,
                        self.iso_scalar_bar_title,
                    ) = _build_iso_dataset(
                        self._pv,
                        active_engine,
                        case,
                        lo,
                        hi,
                        resolution=visuals.volume_resolution,
                        iso_value=visuals.iso_value,
                    )
                except (EngineError, ValueError) as exc:
                    self.volume_mesh = None
                    self.volume_points = None
                    self.volume_values = None
                    self.iso_value = None
                    self.iso_mesh = None
                    self.iso_scalar_bar_title = ""
                    self.visual_notices.append(
                        f"Iso-surfaces are not available on this engine ({exc})."
                    )

        def component_style(self, index: int) -> tuple[str, float]:
            """Return ``(color, opacity)`` for component mesh ``index``."""
            if self.selected_component_index is not None and index == self.selected_component_index:
                return _SELECTED_COMPONENT_COLOR, _SELECTED_COMPONENT_OPACITY
            return _DEFAULT_COMPONENT_COLOR, _DEFAULT_COMPONENT_OPACITY

        def set_selected_component(self, index: int | None) -> None:
            """Set ``selected_component_index`` and re-render when live."""
            target = (
                int(index)
                if index is not None and 0 <= index < len(self.component_meshes)
                else None
            )
            if target != self.selected_component_index:
                self.selected_component_index = target
                self._render_if_live()

        def handle_pick_point(self, point: Sequence[float]) -> int | None:
            """Pick the component containing ``point``, update selection, emit signal, and re-render."""
            idx = pick_component(self.component_meshes, point)
            self.selected_component_index = idx
            self._render_if_live()
            self.componentPicked.emit(-1 if idx is None else idx)
            return idx

        def handle_pick_ray(
            self, origin: Sequence[float], direction: Sequence[float]
        ) -> int | None:
            """Pick the nearest component intersected by a ray, update selection, and emit signal."""
            idx = pick_component_along_ray(self.component_meshes, origin, direction)
            self.selected_component_index = idx
            self._render_if_live()
            self.componentPicked.emit(-1 if idx is None else idx)
            return idx

        def _on_plotter_left_click(self, _obj: Any = None, _event: Any = None) -> None:
            if self.plotter is None:
                return
            x, y = self.plotter.iren.get_event_position()
            ray = _view_ray_from_display_point(self.plotter.renderer, x, y)
            if ray is not None:
                self.handle_pick_ray(ray[0], ray[1])

        def _populate_plotter(self, plotter: Any, *, include_overlays: bool = True) -> None:
            for idx, (_, mesh) in enumerate(self.component_meshes):
                color, opacity = self.component_style(idx)
                plotter.add_mesh(mesh, color=color, opacity=opacity, show_edges=True)
            if self.slice_mesh is not None and self.slice_mesh.n_points > 0:
                plotter.add_mesh(
                    self.slice_mesh,
                    scalars="B_magnitude",
                    cmap="viridis",
                    opacity=0.85,
                    scalar_bar_args={"title": self.slice_scalar_bar_title},
                )
            if self.streamline_mesh is not None and self.streamline_mesh.n_points > 0:
                plotter.add_mesh(self.streamline_mesh, color="gold", line_width=2)
            if (
                self.iso_mesh is not None
                and self.iso_mesh.n_points > 0
                and self.iso_mesh.n_cells > 0
            ):
                if "B_magnitude" in self.iso_mesh.point_data:
                    plotter.add_mesh(
                        self.iso_mesh,
                        scalars="B_magnitude",
                        opacity=0.45,
                        scalar_bar_args={"title": self.iso_scalar_bar_title},
                    )
                else:
                    plotter.add_mesh(self.iso_mesh, color="tomato", opacity=0.45)
            if not include_overlays:
                plotter.add_axes()
                plotter.reset_camera()
                return
            if self.probe_mesh is not None:
                if "value" in self.probe_mesh.point_data:
                    plotter.add_mesh(
                        self.probe_mesh,
                        scalars="value",
                        render_points_as_spheres=True,
                        point_size=14,
                        scalar_bar_args={"title": self.scalar_bar_title},
                    )
                else:
                    plotter.add_mesh(
                        self.probe_mesh,
                        color="crimson",
                        render_points_as_spheres=True,
                        point_size=12,
                    )
            if self.glyph_mesh is not None and self.glyph_mesh.n_points > 0:
                plotter.add_mesh(self.glyph_mesh, color="darkorange")
            plotter.add_axes()
            plotter.reset_camera()

        def _render_if_live(self) -> None:
            if not self.is_rendering_live or self.plotter is None:
                return
            self.plotter.clear()
            self._populate_plotter(self.plotter)
            self.plotter.render()

        def render_offscreen(
            self,
            path: str | Path,
            *,
            window_size: tuple[int, int] = (1024, 768),
        ) -> Path:
            """Render the current in-memory datasets off-screen via PyVista to a PNG file."""
            resolved_path = Path(path).resolve()
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            plotter = self._pv.Plotter(off_screen=True, window_size=window_size)
            try:
                self._populate_plotter(plotter, include_overlays=False)
                plotter.screenshot(str(resolved_path))
            finally:
                plotter.close()
            return resolved_path

        def _update_status_text(self, case: Case, result: Result | None) -> None:
            mode = (
                "Live 3D PyVista viewport"
                if self.is_rendering_live
                else "Headless mode (no live OpenGL render context; PyVista datasets built in memory)"
            )
            if result is None:
                parts = [
                    f"{mode} — showing {len(self.component_meshes)} component(s) and "
                    f"{len(case.probes)} unsolved probe point(s)."
                ]
            else:
                parts = [
                    f"{mode} — showing {len(self.component_meshes)} component(s), "
                    f"{len(case.probes)} probe(s) coloured by {self.scalar_bar_title}, and "
                    "B-vector glyphs."
                ]

            active_layers: list[str] = []
            if self.slice_mesh is not None:
                active_layers.append(
                    f"slice {self.slice_scalar_bar_title} ({self.slice_mesh.n_points} pts)"
                )
            if self.streamline_mesh is not None:
                active_layers.append(f"streamlines ({self.streamline_mesh.n_lines} line(s))")
            if self.iso_mesh is not None:
                unit = QUANTITY_UNITS["B"]
                val_text = f"{self.iso_value:g} {unit}" if self.iso_value is not None else unit
                active_layers.append(
                    f"iso-surface |B| = {val_text} ({self.iso_mesh.n_cells} cell(s))"
                )
            if active_layers:
                parts.append("Active visuals: " + ", ".join(active_layers) + ".")

            unimpl = _unimplemented_visuals_notice()
            if unimpl:
                parts.append(unimpl)
            if self.visual_notices:
                parts.extend(self.visual_notices)
            self.status_label.setText(" ".join(parts))

        def closeEvent(self, event: Any) -> None:
            if self.plotter is not None:
                self.plotter.close()
                self.plotter = None
            super().closeEvent(event)

    class MainWindow(QtWidgets.QMainWindow):
        """MagWave v1 desktop window: inspect case, assign roles, run, view, export report."""

        def __init__(
            self,
            case: Case | str | Path | None = None,
            *,
            engine: Engine | None = None,
            case_file: str | Path | None = None,
            parent: Any = None,
        ) -> None:
            super().__init__(parent)
            self.setObjectName("main_window")
            self.setWindowTitle("MagWave — Desktop UI v1")
            self.resize(1600, 1000)

            self.engine: Engine = engine if engine is not None else _default_engine()
            self.case: Case | None = None
            self.case_file: Path | str | None = case_file
            self.result: Result | None = None
            self.problems: tuple[Problem, ...] = ()
            self.selected_component_index: int | None = None

            self._build_actions_and_menus()
            self._build_layout()
            self.setStyleSheet(_DARK_STYLESHEET)
            self._refresh_provenance()

            if case is not None:
                self.load_case(case, case_file=case_file)
            else:
                self._refresh_all()

        def _build_actions_and_menus(self) -> None:
            self._menu_bar = QtWidgets.QMenuBar(self)
            self._menu_bar.setNativeMenuBar(False)
            file_menu = self._menu_bar.addMenu("&File")
            sim_menu = self._menu_bar.addMenu("&Simulation")

            self.open_action = file_menu.addAction("&Open Case...")
            self.open_action.setShortcut("Ctrl+O")
            self.open_action.triggered.connect(self._on_open_clicked)

            self.export_action = file_menu.addAction("&Export Report...")
            self.export_action.setShortcut("Ctrl+E")
            self.export_action.triggered.connect(self._on_export_clicked)

            file_menu.addSeparator()
            self.quit_action = file_menu.addAction("&Quit")
            self.quit_action.setShortcut("Ctrl+Q")
            self.quit_action.triggered.connect(self.close)

            self.run_action = sim_menu.addAction("&Run")
            self.run_action.setShortcut("F5")
            self.run_action.triggered.connect(self.run_case)

            self.addActions(
                [self.open_action, self.export_action, self.quit_action, self.run_action]
            )

        def _build_layout(self) -> None:
            # Top application bar (installed in place of the native menu bar)
            self.app_bar = QtWidgets.QFrame(self)
            self.app_bar.setObjectName("app_bar")
            self.app_bar.setFixedHeight(40)
            app_bar_layout = QtWidgets.QHBoxLayout(self.app_bar)
            app_bar_layout.setContentsMargins(12, 0, 12, 0)
            app_bar_layout.setSpacing(10)

            brand_badge = QtWidgets.QLabel("MW", self.app_bar)
            brand_badge.setObjectName("brand_badge")
            brand_label = QtWidgets.QLabel("MagWave", self.app_bar)
            brand_label.setObjectName("brand_label")
            app_bar_layout.addWidget(brand_badge)
            app_bar_layout.addWidget(brand_label)

            self._menu_bar.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Preferred,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            app_bar_layout.addWidget(self._menu_bar)

            self.document_tab_label = QtWidgets.QLabel("—", self.app_bar)
            self.document_tab_label.setObjectName("document_tab_label")
            app_bar_layout.addWidget(self.document_tab_label)
            app_bar_layout.addStretch(1)

            self.engine_chip_label = QtWidgets.QLabel("Engine —", self.app_bar)
            self.engine_chip_label.setObjectName("engine_chip_label")
            self.engine_chip_label.setProperty("chip", True)
            self.rung_chip_label = QtWidgets.QLabel("Rung —", self.app_bar)
            self.rung_chip_label.setObjectName("rung_chip_label")
            self.rung_chip_label.setProperty("chip", True)
            app_bar_layout.addWidget(self.engine_chip_label)
            app_bar_layout.addWidget(self.rung_chip_label)
            self.setMenuWidget(self.app_bar)

            central = QtWidgets.QWidget(self)
            self.setCentralWidget(central)
            root = QtWidgets.QVBoxLayout(central)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)

            # Toolbar with the three real action buttons + live solved pill
            self.toolbar = QtWidgets.QFrame(central)
            self.toolbar.setObjectName("toolbar")
            self.toolbar.setFixedHeight(50)
            toolbar_layout = QtWidgets.QHBoxLayout(self.toolbar)
            toolbar_layout.setContentsMargins(12, 6, 12, 6)
            toolbar_layout.setSpacing(8)

            self.open_button = QtWidgets.QPushButton("Open Case...", self.toolbar)
            self.open_button.setObjectName("open_button")
            self.open_button.clicked.connect(self._on_open_clicked)

            self.run_button = QtWidgets.QPushButton("Run", self.toolbar)
            self.run_button.setObjectName("run_button")
            self.run_button.clicked.connect(self.run_case)

            self.export_button = QtWidgets.QPushButton("Export Report...", self.toolbar)
            self.export_button.setObjectName("export_button")
            self.export_button.clicked.connect(self._on_export_clicked)

            toolbar_sep = QtWidgets.QFrame(self.toolbar)
            toolbar_sep.setObjectName("toolbar_sep")
            toolbar_sep.setFrameShape(QtWidgets.QFrame.Shape.VLine)
            toolbar_sep.setFixedHeight(26)

            self.solved_pill = QtWidgets.QLabel("Not solved", self.toolbar)
            self.solved_pill.setObjectName("solved_pill")
            self.solved_pill.setProperty("state", "unsolved")

            units_chip = QtWidgets.QLabel("Units SI: m · A · T · N", self.toolbar)
            units_chip.setProperty("chip", True)

            toolbar_layout.addWidget(self.open_button)
            toolbar_layout.addWidget(self.run_button)
            toolbar_layout.addWidget(self.export_button)
            toolbar_layout.addWidget(toolbar_sep)
            toolbar_layout.addWidget(self.solved_pill)
            toolbar_layout.addStretch(1)
            toolbar_layout.addWidget(units_chip)
            root.addWidget(self.toolbar)

            # Main 3-column workspace: left browser tree+stack | centre viewport | right inspector
            self.workspace_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, central)
            self.workspace_splitter.setChildrenCollapsible(False)

            # --- Left Browser ---
            self.browser_panel = QtWidgets.QFrame(self.workspace_splitter)
            self.browser_panel.setObjectName("browser_panel")
            self.browser_panel.setMinimumWidth(380)
            browser_layout = QtWidgets.QVBoxLayout(self.browser_panel)
            browser_layout.setContentsMargins(0, 0, 0, 0)
            browser_layout.setSpacing(0)

            browser_head = QtWidgets.QLabel("Browser", self.browser_panel)
            browser_head.setProperty("panelHeader", True)
            browser_layout.addWidget(browser_head)

            browser_body = QtWidgets.QWidget(self.browser_panel)
            browser_body_layout = QtWidgets.QVBoxLayout(browser_body)
            browser_body_layout.setContentsMargins(8, 8, 8, 8)
            browser_body_layout.setSpacing(8)

            browser_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical, browser_body)
            browser_splitter.setChildrenCollapsible(False)

            self.browser_tree = QtWidgets.QTreeWidget(browser_splitter)
            self.browser_tree.setObjectName("browser_tree")
            self.browser_tree.setColumnCount(2)
            self.browser_tree.setHeaderHidden(True)
            self.browser_tree.setRootIsDecorated(True)
            self.browser_tree.setIndentation(16)
            tree_header = self.browser_tree.header()
            tree_header.setStretchLastSection(False)
            tree_header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
            tree_header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)

            node_specs = (
                ("_tree_case_item", "Case", "—", 0),
                ("_tree_components_item", "Components / Role Assignment", "0", 1),
                ("_tree_probes_item", "Probes", "0", 2),
                ("_tree_expected_item", "Expected Values", "0", 3),
                ("_tree_problems_item", "Validation & Solver Problems", "0", 4),
            )
            bold_font = self.browser_tree.font()
            bold_font.setBold(True)
            for attr_name, title, count_text, page_idx in node_specs:
                item = QtWidgets.QTreeWidgetItem([title, count_text])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, page_idx)
                item.setFont(0, bold_font)
                item.setTextAlignment(
                    1,
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                )
                self.browser_tree.addTopLevelItem(item)
                item.setExpanded(True)
                setattr(self, attr_name, item)

            self.browser_tree.currentItemChanged.connect(self._on_browser_tree_item_changed)

            self.browser_stack = QtWidgets.QStackedWidget(browser_splitter)
            self.browser_stack.setObjectName("browser_stack")

            # Page 0: Case metadata
            case_page = QtWidgets.QWidget(self.browser_stack)
            case_page_layout = QtWidgets.QVBoxLayout(case_page)
            case_page_layout.setContentsMargins(0, 0, 0, 0)
            case_box = QtWidgets.QGroupBox("Case", case_page)
            case_form = QtWidgets.QFormLayout(case_box)
            self.case_name_label = QtWidgets.QLabel("—", case_box)
            self.case_file_label = QtWidgets.QLabel("—", case_box)
            self.case_description_label = QtWidgets.QLabel("—", case_box)
            self.case_description_label.setWordWrap(True)
            self.case_sources_label = QtWidgets.QLabel("—", case_box)
            self.case_sources_label.setWordWrap(True)
            case_form.addRow("Name:", self.case_name_label)
            case_form.addRow("File:", self.case_file_label)
            case_form.addRow("Description:", self.case_description_label)
            case_form.addRow("Sources:", self.case_sources_label)
            case_page_layout.addWidget(case_box)
            case_page_layout.addStretch(1)
            self.browser_stack.addWidget(case_page)

            # Page 1: Components (4 columns) + Selected Component editor
            comp_page = QtWidgets.QWidget(self.browser_stack)
            comp_page_layout = QtWidgets.QVBoxLayout(comp_page)
            comp_page_layout.setContentsMargins(0, 0, 0, 0)
            comp_page_layout.setSpacing(8)

            comp_group = QtWidgets.QGroupBox("Components / Role Assignment", comp_page)
            comp_layout = QtWidgets.QVBoxLayout(comp_group)
            self.components_table = QtWidgets.QTableWidget(0, 4, comp_group)
            self.components_table.setHorizontalHeaderLabels(
                ["Name", "Role", "Kind", "Parameters (SI)"]
            )
            self.components_table.setSelectionBehavior(
                QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
            )
            self.components_table.setSelectionMode(
                QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
            )
            self.components_table.verticalHeader().setVisible(False)
            self.components_table.verticalHeader().setDefaultSectionSize(28)
            self.components_table.setWordWrap(True)
            self.components_table.horizontalHeader().setStretchLastSection(True)
            self.components_table.setColumnWidth(0, 82)
            self.components_table.setColumnWidth(1, 152)
            self.components_table.setColumnWidth(2, 82)
            self.components_table.cellClicked.connect(lambda row, _col: self.select_component(row))
            comp_layout.addWidget(self.components_table)
            comp_page_layout.addWidget(comp_group, stretch=1)

            self.selected_component_group = QtWidgets.QGroupBox("Selected Component", comp_page)
            selected_layout = QtWidgets.QFormLayout(self.selected_component_group)
            selected_layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows)
            self.selected_component_label = QtWidgets.QLabel(
                "None selected", self.selected_component_group
            )
            selected_layout.addRow("Component:", self.selected_component_label)

            self.viewport_role_combo = QtWidgets.QComboBox(self.selected_component_group)
            for label, key in _ROLE_OPTIONS:
                self.viewport_role_combo.addItem(label, key)
            self.viewport_role_combo.setEnabled(False)
            self.viewport_role_combo.activated.connect(
                lambda _idx: self.assign_role_from_viewport(
                    str(self.viewport_role_combo.currentData())
                )
            )
            selected_layout.addRow("Role / Kind:", self.viewport_role_combo)

            def _make_param_spin(
                low: float,
                high: float,
                *,
                decimals: int = 9,
                step: float = 0.1,
                suffix: str = "",
            ) -> Any:
                spin = QtWidgets.QDoubleSpinBox()
                spin.setRange(low, high)
                spin.setDecimals(decimals)
                spin.setSingleStep(step)
                spin.setMinimumWidth(68)
                spin.setSizePolicy(
                    QtWidgets.QSizePolicy.Policy.Expanding,
                    QtWidgets.QSizePolicy.Policy.Fixed,
                )
                if suffix:
                    spin.setSuffix(suffix)
                return spin

            self.center_params_widget = QtWidgets.QWidget(self.selected_component_group)
            center_row = QtWidgets.QHBoxLayout(self.center_params_widget)
            center_row.setContentsMargins(0, 0, 0, 0)
            center_row.setSpacing(4)
            self.param_center_x = _make_param_spin(-1e6, 1e6, step=0.01, suffix=" m")
            self.param_center_y = _make_param_spin(-1e6, 1e6, step=0.01, suffix=" m")
            self.param_center_z = _make_param_spin(-1e6, 1e6, step=0.01, suffix=" m")
            for axis_lbl, spin in (
                ("x", self.param_center_x),
                ("y", self.param_center_y),
                ("z", self.param_center_z),
            ):
                center_row.addWidget(QtWidgets.QLabel(f"{axis_lbl}:"))
                center_row.addWidget(spin)
            selected_layout.addRow("Center (m):", self.center_params_widget)

            self.dipole_params_widget = QtWidgets.QWidget(self.selected_component_group)
            dipole_row = QtWidgets.QHBoxLayout(self.dipole_params_widget)
            dipole_row.setContentsMargins(0, 0, 0, 0)
            dipole_row.setSpacing(4)
            self.param_moment_x = _make_param_spin(-1e9, 1e9, step=0.1)
            self.param_moment_y = _make_param_spin(-1e9, 1e9, step=0.1)
            self.param_moment_z = _make_param_spin(-1e9, 1e9, step=0.1)
            for axis_lbl, spin in (
                ("mx", self.param_moment_x),
                ("my", self.param_moment_y),
                ("mz", self.param_moment_z),
            ):
                dipole_row.addWidget(QtWidgets.QLabel(f"{axis_lbl}:"))
                dipole_row.addWidget(spin)
            selected_layout.addRow("Moment (A m^2):", self.dipole_params_widget)

            self.magnet_params_widget = QtWidgets.QWidget(self.selected_component_group)
            magnet_row = QtWidgets.QHBoxLayout(self.magnet_params_widget)
            magnet_row.setContentsMargins(0, 0, 0, 0)
            magnet_row.setSpacing(4)
            self.param_br_x = _make_param_spin(-1e6, 1e6, step=0.1, suffix=" T")
            self.param_br_y = _make_param_spin(-1e6, 1e6, step=0.1, suffix=" T")
            self.param_br_z = _make_param_spin(-1e6, 1e6, step=0.1, suffix=" T")
            for axis_lbl, spin in (
                ("Bx", self.param_br_x),
                ("By", self.param_br_y),
                ("Bz", self.param_br_z),
            ):
                magnet_row.addWidget(QtWidgets.QLabel(f"{axis_lbl}:"))
                magnet_row.addWidget(spin)
            selected_layout.addRow("Br (T):", self.magnet_params_widget)

            self.coil_params_widget = QtWidgets.QWidget(self.selected_component_group)
            coil_row = QtWidgets.QHBoxLayout(self.coil_params_widget)
            coil_row.setContentsMargins(0, 0, 0, 0)
            coil_row.setSpacing(4)
            self.param_coil_current = _make_param_spin(-1e9, 1e9, step=1.0, suffix=" A")
            self.param_coil_turns = QtWidgets.QSpinBox()
            self.param_coil_turns.setRange(1, 1_000_000_000)
            self.param_coil_turns.setMinimumWidth(68)
            coil_row.addWidget(QtWidgets.QLabel("I:"))
            coil_row.addWidget(self.param_coil_current)
            coil_row.addWidget(QtWidgets.QLabel("Turns:"))
            coil_row.addWidget(self.param_coil_turns)
            selected_layout.addRow("Coil:", self.coil_params_widget)

            self.apply_params_button = QtWidgets.QPushButton(
                "Apply Parameters", self.selected_component_group
            )
            self.apply_params_button.setEnabled(False)
            self.apply_params_button.clicked.connect(self.apply_selected_component_params)
            selected_layout.addRow("", self.apply_params_button)

            self._param_row_widgets: tuple[Any, ...] = (
                self.center_params_widget,
                self.dipole_params_widget,
                self.magnet_params_widget,
                self.coil_params_widget,
            )
            for widget in self._param_row_widgets:
                widget.setVisible(False)
                label_item = selected_layout.labelForField(widget)
                if label_item is not None:
                    label_item.setVisible(False)
            self._selected_form_layout = selected_layout
            comp_page_layout.addWidget(self.selected_component_group)
            self.browser_stack.addWidget(comp_page)

            # Page 2: Probes
            probe_page = QtWidgets.QWidget(self.browser_stack)
            probe_page_layout = QtWidgets.QVBoxLayout(probe_page)
            probe_page_layout.setContentsMargins(0, 0, 0, 0)
            probe_group = QtWidgets.QGroupBox("Probes", probe_page)
            probe_layout = QtWidgets.QVBoxLayout(probe_group)
            self.probes_table = QtWidgets.QTableWidget(0, 6, probe_group)
            self.probes_table.setHorizontalHeaderLabels(
                ["Probe", "Point (m)", "Quantity", "Component", "Solved Value", "Unit"]
            )
            self.probes_table.verticalHeader().setVisible(False)
            self.probes_table.horizontalHeader().setStretchLastSection(True)
            probe_layout.addWidget(self.probes_table)
            probe_page_layout.addWidget(probe_group)
            self.browser_stack.addWidget(probe_page)

            # Page 3: Expected Values
            exp_page = QtWidgets.QWidget(self.browser_stack)
            exp_page_layout = QtWidgets.QVBoxLayout(exp_page)
            exp_page_layout.setContentsMargins(0, 0, 0, 0)
            exp_group = QtWidgets.QGroupBox("Expected Values", exp_page)
            exp_layout = QtWidgets.QVBoxLayout(exp_group)
            self.expected_table = QtWidgets.QTableWidget(0, 6, exp_group)
            self.expected_table.setHorizontalHeaderLabels(
                ["Check", "Quantity", "Expected", "Unit", "Tolerance", "Source"]
            )
            self.expected_table.verticalHeader().setVisible(False)
            self.expected_table.setWordWrap(True)
            self.expected_table.horizontalHeader().setStretchLastSection(True)
            exp_layout.addWidget(self.expected_table)
            exp_page_layout.addWidget(exp_group)
            self.browser_stack.addWidget(exp_page)

            # Page 4: Validation & Solver Problems
            prob_page = QtWidgets.QWidget(self.browser_stack)
            prob_page_layout = QtWidgets.QVBoxLayout(prob_page)
            prob_page_layout.setContentsMargins(0, 0, 0, 0)
            prob_group = QtWidgets.QGroupBox("Validation && Solver Problems", prob_page)
            prob_layout = QtWidgets.QVBoxLayout(prob_group)
            self.problems_list = QtWidgets.QListWidget(prob_group)
            prob_layout.addWidget(self.problems_list)
            prob_page_layout.addWidget(prob_group)
            self.browser_stack.addWidget(prob_page)

            browser_splitter.setSizes([310, 520])
            browser_body_layout.addWidget(browser_splitter)
            browser_layout.addWidget(browser_body, stretch=1)

            # Default selection: Components node
            self.browser_tree.setCurrentItem(self._tree_components_item)
            self.browser_stack.setCurrentIndex(1)

            # --- Centre: 3D Field View (PyVista) ---
            self.field_view_panel = QtWidgets.QFrame(self.workspace_splitter)
            self.field_view_panel.setObjectName("field_view")
            self.field_view_panel.setMinimumWidth(420)
            view_layout = QtWidgets.QVBoxLayout(self.field_view_panel)
            view_layout.setContentsMargins(0, 0, 0, 0)
            view_layout.setSpacing(0)

            view_strip = QtWidgets.QFrame(self.field_view_panel)
            view_strip.setObjectName("view_strip")
            view_strip.setFixedHeight(34)
            view_strip_layout = QtWidgets.QHBoxLayout(view_strip)
            view_strip_layout.setContentsMargins(14, 0, 14, 0)
            view_strip_layout.setSpacing(14)

            view_strip_title = QtWidgets.QLabel("3D Field View (PyVista)", view_strip)
            view_strip_title.setObjectName("view_strip_title")
            self.view_slice_meta_label = QtWidgets.QLabel("Slice off", view_strip)
            self.view_slice_meta_label.setObjectName("view_meta_label")
            self.view_quantity_meta_label = QtWidgets.QLabel("|B| (T)", view_strip)
            self.view_quantity_meta_label.setObjectName("view_meta_label")
            self.view_layers_meta_label = QtWidgets.QLabel("0 layers active", view_strip)
            self.view_layers_meta_label.setObjectName("view_meta_label")

            view_strip_layout.addWidget(view_strip_title)
            view_strip_layout.addStretch(1)
            view_strip_layout.addWidget(self.view_slice_meta_label)
            view_strip_layout.addWidget(self.view_quantity_meta_label)
            view_strip_layout.addWidget(self.view_layers_meta_label)
            view_layout.addWidget(view_strip)

            self.viewport = FieldViewport(self, engine=self.engine)
            self.viewport.componentPicked.connect(self._on_viewport_component_picked)
            view_layout.addWidget(self.viewport, stretch=1)

            # --- Right Inspector ---
            self.inspector = QtWidgets.QFrame(self.workspace_splitter)
            self.inspector.setObjectName("inspector")
            self.inspector.setMinimumWidth(260)
            inspector_outer = QtWidgets.QVBoxLayout(self.inspector)
            inspector_outer.setContentsMargins(0, 0, 0, 0)
            inspector_outer.setSpacing(0)

            inspector_head = QtWidgets.QLabel("Inspector", self.inspector)
            inspector_head.setProperty("panelHeader", True)
            inspector_outer.addWidget(inspector_head)

            inspector_body = QtWidgets.QWidget(self.inspector)
            inspector_layout = QtWidgets.QVBoxLayout(inspector_body)
            inspector_layout.setContentsMargins(10, 10, 10, 10)
            inspector_layout.setSpacing(10)

            # 1. Visualisation (FR-051)
            self.visual_section = QtWidgets.QGroupBox("Visualisation (FR-051)", inspector_body)
            self.visual_section.setObjectName("visual_section")
            visual_layout = QtWidgets.QGridLayout(self.visual_section)
            visual_layout.setColumnStretch(1, 1)

            self.slice_checkbox = QtWidgets.QCheckBox("Slice plane", self.visual_section)
            self.slice_checkbox.setChecked(False)
            self.slice_axis_combo = QtWidgets.QComboBox(self.visual_section)
            self.slice_axis_combo.addItem("x", "x")
            self.slice_axis_combo.addItem("y", "y")
            self.slice_axis_combo.addItem("z", "z")
            self.slice_axis_combo.setCurrentIndex(2)
            self.slice_offset_spin = QtWidgets.QDoubleSpinBox(self.visual_section)
            self.slice_offset_spin.setRange(-1e6, 1e6)
            self.slice_offset_spin.setDecimals(6)
            self.slice_offset_spin.setSingleStep(0.01)
            self.slice_offset_spin.setSuffix(" m")

            self.streamlines_checkbox = QtWidgets.QCheckBox("Streamlines", self.visual_section)
            self.streamlines_checkbox.setChecked(False)

            self.iso_checkbox = QtWidgets.QCheckBox("Iso-surfaces of |B|", self.visual_section)
            self.iso_checkbox.setChecked(False)
            self.iso_value_spin = QtWidgets.QDoubleSpinBox(self.visual_section)
            self.iso_value_spin.setRange(0.0, 1e6)
            self.iso_value_spin.setDecimals(9)
            self.iso_value_spin.setSingleStep(0.01)
            self.iso_value_spin.setSuffix(" T")
            self.iso_value_spin.setSpecialValueText("auto")
            self.iso_value_spin.setValue(0.0)

            visual_layout.addWidget(self.slice_checkbox, 0, 0, 1, 2)
            visual_layout.addWidget(QtWidgets.QLabel("Axis:", self.visual_section), 1, 0)
            visual_layout.addWidget(self.slice_axis_combo, 1, 1)
            visual_layout.addWidget(QtWidgets.QLabel("Offset:", self.visual_section), 2, 0)
            visual_layout.addWidget(self.slice_offset_spin, 2, 1)
            visual_layout.addWidget(self.streamlines_checkbox, 3, 0, 1, 2)
            visual_layout.addWidget(self.iso_checkbox, 4, 0, 1, 2)
            visual_layout.addWidget(QtWidgets.QLabel("Value:", self.visual_section), 5, 0)
            visual_layout.addWidget(self.iso_value_spin, 5, 1)
            inspector_layout.addWidget(self.visual_section)

            self.slice_checkbox.toggled.connect(self._on_visual_options_changed)
            self.slice_axis_combo.currentIndexChanged.connect(self._on_slice_axis_changed)
            self.slice_offset_spin.valueChanged.connect(self._on_visual_options_changed)
            self.streamlines_checkbox.toggled.connect(self._on_visual_options_changed)
            self.iso_checkbox.toggled.connect(self._on_visual_options_changed)
            self.iso_value_spin.valueChanged.connect(self._on_visual_options_changed)

            # 2. Provenance (Engine & Rung)
            self.provenance_section = QtWidgets.QGroupBox(
                "Provenance (Engine && Rung)", inspector_body
            )
            self.provenance_section.setObjectName("provenance_section")
            prov_form = QtWidgets.QFormLayout(self.provenance_section)
            self.engine_id_label = QtWidgets.QLabel("—", self.provenance_section)
            self.engine_version_label = QtWidgets.QLabel("—", self.provenance_section)
            self.rung_label = QtWidgets.QLabel("—", self.provenance_section)
            self.method_label = QtWidgets.QLabel("—", self.provenance_section)
            self.method_label.setWordWrap(True)
            prov_form.addRow("Engine ID:", self.engine_id_label)
            prov_form.addRow("Engine Version:", self.engine_version_label)
            prov_form.addRow("Rung:", self.rung_label)
            prov_form.addRow("Method:", self.method_label)
            inspector_layout.addWidget(self.provenance_section)

            # 3. Solve summary
            self.solve_section = QtWidgets.QGroupBox("Solve", inspector_body)
            self.solve_section.setObjectName("solve_section")
            solve_form = QtWidgets.QFormLayout(self.solve_section)
            self.solve_status_label = QtWidgets.QLabel("Not solved", self.solve_section)
            self.solve_status_label.setObjectName("solve_status_label")
            self.solve_status_label.setProperty("state", "unsolved")
            self.solve_probe_label = QtWidgets.QLabel("—", self.solve_section)
            self.solve_expected_label = QtWidgets.QLabel("—", self.solve_section)
            self.solve_check_label = QtWidgets.QLabel("—", self.solve_section)
            self.solve_check_label.setWordWrap(True)
            solve_form.addRow("Status:", self.solve_status_label)
            solve_form.addRow("Probe:", self.solve_probe_label)
            solve_form.addRow("Expected:", self.solve_expected_label)
            solve_form.addRow("Check:", self.solve_check_label)
            inspector_layout.addWidget(self.solve_section)
            inspector_layout.addStretch(1)

            inspector_outer.addWidget(inspector_body, stretch=1)

            self.workspace_splitter.setStretchFactor(0, 0)
            self.workspace_splitter.setStretchFactor(1, 1)
            self.workspace_splitter.setStretchFactor(2, 0)
            self.workspace_splitter.setSizes([500, 800, 300])
            root.addWidget(self.workspace_splitter, stretch=1)

        @staticmethod
        def _set_widget_state(widget: Any, state: str) -> None:
            widget.setProperty("state", state)
            style = widget.style()
            if style is not None:
                style.unpolish(widget)
                style.polish(widget)

        def _on_browser_tree_item_changed(self, current: Any, _previous: Any) -> None:
            if current is None:
                return
            node = current
            while node.parent() is not None:
                node = node.parent()
            page_idx = node.data(0, QtCore.Qt.ItemDataRole.UserRole)
            if isinstance(page_idx, int) and 0 <= page_idx < self.browser_stack.count():
                self.browser_stack.setCurrentIndex(page_idx)

        def load_case(
            self,
            source: Case | str | Path,
            *,
            case_file: str | Path | None = None,
        ) -> Case:
            """Load a :class:`Case` object or JSON case path into the window."""
            if isinstance(source, Case):
                loaded = source
                resolved_file: str | Path = (
                    case_file if case_file is not None else f"{loaded.name}.json"
                )
            else:
                path = Path(source)
                loaded = Case.from_json(path.read_text(encoding="utf-8"))
                resolved_file = case_file if case_file is not None else path

            self.case = loaded
            self.case_file = resolved_file
            self.result = None
            self.problems = ()
            self.selected_component_index = None
            self._sync_slice_offset_to_midplane()
            self._refresh_all()
            self.browser_tree.setCurrentItem(self._tree_components_item)
            self.browser_stack.setCurrentIndex(1)
            self.statusBar().showMessage(f"Loaded case {loaded.name}")
            return loaded

        def _on_viewport_component_picked(self, index: int) -> None:
            self.select_component(None if index < 0 else index)

        def select_component(self, index: int | None) -> int | None:
            """Select component ``index``, highlight it in the viewport, and sync table & controls."""
            if self.case is None or index is None or not (0 <= index < len(self.case.components)):
                self.selected_component_index = None
                self.viewport.set_selected_component(None)
                self.components_table.clearSelection()
                self._sync_selected_component_controls()
                return None

            self.selected_component_index = int(index)
            self.viewport.set_selected_component(self.selected_component_index)
            self.components_table.setCurrentCell(self.selected_component_index, 0)
            self.components_table.selectRow(self.selected_component_index)
            self._sync_selected_component_controls()
            return self.selected_component_index

        def assign_role_from_viewport(self, role_or_kind: str) -> bool:
            """Assign ``role_or_kind`` to the currently selected component via :meth:`assign_role`."""
            if self.case is None or self.selected_component_index is None:
                return False
            return self.assign_role(self.selected_component_index, role_or_kind)

        def update_component(self, index: int, updates: Mapping[str, Any]) -> bool:
            """Validate and apply parameter ``updates`` to ``case.components[index]``.

            Rebuilds the component via :func:`dataclasses.replace` so case-model
            invariants execute. Invalid updates produce an ``E_PARAM_INVALID`` problem,
            leave ``self.case`` and ``self.result`` untouched, and return ``False``.
            """
            if self.case is None:
                return False
            if index < 0 or index >= len(self.case.components):
                raise IndexError(f"component index {index} out of range")

            current = self.case.components[index]
            allowed = _EDITABLE_COMPONENT_FIELDS.get(type(current))
            if allowed is None:
                problem = Problem(
                    "E_PARAM_INVALID",
                    f"Component #{index} ({type(current).__name__}) has no editable parameters.",
                    "error",
                )
                self.problems = (problem,)
                self._refresh_problems()
                self._sync_selected_component_controls()
                self.statusBar().showMessage(problem.message)
                return False

            unknown = sorted(set(updates) - allowed)
            if unknown:
                problem = Problem(
                    "E_PARAM_INVALID",
                    f"Unsupported parameter(s) {', '.join(unknown)} for {type(current).__name__}.",
                    "error",
                )
                self.problems = (problem,)
                self._refresh_problems()
                self._sync_selected_component_controls()
                self.statusBar().showMessage(problem.message)
                return False

            try:
                updated = replace(current, **dict(updates))
            except (ValueError, TypeError) as exc:
                problem = Problem("E_PARAM_INVALID", str(exc), "error")
                self.problems = (problem,)
                self._refresh_problems()
                self._sync_selected_component_controls()
                self.statusBar().showMessage(problem.message)
                return False

            components = list(self.case.components)
            components[index] = updated
            if all(isinstance(c, Magnet | Coil | Dipole) for c in components):
                self.case = replace(self.case, components=tuple(components))
            else:
                clone = copy.copy(self.case)
                object.__setattr__(clone, "components", tuple(components))
                self.case = clone
            self.result = None
            self.problems = ()
            self._refresh_all()
            self.statusBar().showMessage(f"Updated parameters for component #{index}")
            return True

        def apply_selected_component_params(self) -> bool:
            """Apply the parameter editor spin-box values to the selected component."""
            if self.case is None or self.selected_component_index is None:
                return False
            idx = self.selected_component_index
            if not (0 <= idx < len(self.case.components)):
                return False
            component = self.case.components[idx]
            center = (
                float(self.param_center_x.value()),
                float(self.param_center_y.value()),
                float(self.param_center_z.value()),
            )
            updates: dict[str, Any] = {"center": center}
            if isinstance(component, Dipole):
                updates["moment"] = (
                    float(self.param_moment_x.value()),
                    float(self.param_moment_y.value()),
                    float(self.param_moment_z.value()),
                )
            elif isinstance(component, Magnet):
                updates["br"] = (
                    float(self.param_br_x.value()),
                    float(self.param_br_y.value()),
                    float(self.param_br_z.value()),
                )
            elif isinstance(component, Coil):
                updates["current"] = float(self.param_coil_current.value())
                updates["turns"] = int(self.param_coil_turns.value())
            else:
                return self.update_component(idx, {})
            return self.update_component(idx, updates)

        def assign_role(self, index: int, role_or_kind: str) -> bool:
            """Attempt to change ``case.components[index]`` role/kind; report if forbidden."""
            if self.case is None:
                return False
            if index < 0 or index >= len(self.case.components):
                raise IndexError(f"component index {index} out of range")

            current = self.case.components[index]
            try:
                updated = convert_component_role(current, role_or_kind)
            except RoleAssignmentError as exc:
                problem = Problem("E_ROLE_FORBIDDEN", str(exc), "error")
                self.problems = (problem,)
                self._refresh_problems()
                self._sync_component_combo(index, current)
                self._sync_selected_component_controls()
                self.statusBar().showMessage(str(exc))
                return False

            components = list(self.case.components)
            components[index] = updated
            if all(isinstance(c, Magnet | Coil | Dipole) for c in components):
                self.case = replace(self.case, components=tuple(components))
            else:
                clone = copy.copy(self.case)
                object.__setattr__(clone, "components", tuple(components))
                self.case = clone
            self.result = None
            self.problems = ()
            self._refresh_all()
            self.statusBar().showMessage(
                f"Updated component #{index} to {_component_role(updated)} ({_component_kind(updated)})"
            )
            return True

        def run_case(self) -> Result | None:
            """Validate with ``engine.validate()`` first; solve only when no errors exist."""
            if self.case is None:
                return None

            if getattr(self.case, "manifest", None) is not None:
                from .cad.roles import UnassignedBodiesError, require_all_assigned

                try:
                    require_all_assigned(self.case.manifest)
                except UnassignedBodiesError as exc:
                    self.result = None
                    self.problems = (Problem("E_UNASSIGNED_BODIES", str(exc), "error"),)
                    self._refresh_probes()
                    self._refresh_problems()
                    self._refresh_provenance()
                    self._refresh_solve_summary()
                    self.viewport.update_scene(
                        self.case,
                        result=None,
                        visuals=self.visual_options(),
                        engine=self.engine,
                    )
                    self._refresh_view_strip()
                    self.statusBar().showMessage(f"Solve blocked: {exc}")
                    return None

            validation = self.engine.validate(self.case)
            if errors_in(validation):
                self.result = None
                self.problems = tuple(validation)
                self._refresh_probes()
                self._refresh_problems()
                self._refresh_provenance()
                self._refresh_solve_summary()
                self.viewport.update_scene(
                    self.case,
                    result=None,
                    visuals=self.visual_options(),
                    engine=self.engine,
                )
                self._refresh_view_strip()
                self.statusBar().showMessage(
                    f"Solve blocked: {len(errors_in(validation))} validation error(s)."
                )
                return None

            try:
                result = self.engine.solve(self.case)
            except EngineError as exc:
                self.result = None
                self.problems = exc.problems
                self._refresh_probes()
                self._refresh_problems()
                self._refresh_provenance()
                self._refresh_solve_summary()
                self.viewport.update_scene(
                    self.case,
                    result=None,
                    visuals=self.visual_options(),
                    engine=self.engine,
                )
                self._refresh_view_strip()
                self.statusBar().showMessage(f"Engine error: {exc}")
                return None

            self.result = result
            self.problems = result.problems
            self._refresh_probes()
            self._refresh_problems()
            self._refresh_provenance()
            self._refresh_solve_summary()
            self.viewport.update_scene(
                self.case,
                result=result,
                visuals=self.visual_options(),
                engine=self.engine,
            )
            self._refresh_view_strip()
            self.statusBar().showMessage(
                f"Solved {self.case.name} ({result.engine_id} {result.engine_version}, "
                f"rung {result.rung})"
            )
            return result

        def export_report(self, out_path: str | Path) -> Path:
            """Render the deterministic Markdown report via :func:`render_report` and write it."""
            if self.case is None:
                raise RuntimeError("No case loaded to export.")
            case_ref = self.case_file if self.case_file is not None else f"{self.case.name}.json"
            markdown = render_report(self.case, self.engine, case_file=case_ref)
            target = Path(out_path)
            with target.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(markdown)
            self.statusBar().showMessage(f"Exported report to {target.name}")
            return target

        def shown_probe_values(self) -> tuple[float, ...]:
            """Return the solved scalar values currently displayed in the probes table."""
            values: list[float] = []
            for row in range(self.probes_table.rowCount()):
                item = self.probes_table.item(row, 4)
                if item is None:
                    continue
                text = item.text().strip()
                if text and text != "—":
                    values.append(float(text))
            return tuple(values)

        def problem_messages(self) -> list[str]:
            """Return the problem lines currently displayed in the problems list widget."""
            return [
                self.problems_list.item(row).text() for row in range(self.problems_list.count())
            ]

        def visual_options(self) -> VisualOptions:
            """Return the currently selected :class:`VisualOptions` from the UI controls."""
            iso_val = float(self.iso_value_spin.value())
            return VisualOptions(
                show_slice=self.slice_checkbox.isChecked(),
                slice_axis=str(self.slice_axis_combo.currentData() or "z"),
                slice_offset=float(self.slice_offset_spin.value()),
                show_streamlines=self.streamlines_checkbox.isChecked(),
                show_iso=self.iso_checkbox.isChecked(),
                iso_value=None if iso_val <= 0.0 else iso_val,
            )

        def _sync_slice_offset_to_midplane(self) -> None:
            if self.case is None:
                mid = 0.0
            else:
                lo, hi = _case_scene_bounds(self.viewport._pv, self.case)
                axis = str(self.slice_axis_combo.currentData() or "z")
                axis_idx = {"x": 0, "y": 1, "z": 2}[axis]
                mid = float(0.5 * (lo[axis_idx] + hi[axis_idx]))
            self.slice_offset_spin.blockSignals(True)
            self.slice_offset_spin.setValue(mid)
            self.slice_offset_spin.blockSignals(False)

        def _on_slice_axis_changed(self) -> None:
            self._sync_slice_offset_to_midplane()
            self._on_visual_options_changed()

        def _on_visual_options_changed(self) -> None:
            self.viewport.update_scene(
                self.case,
                result=self.result,
                visuals=self.visual_options(),
                engine=self.engine,
            )
            self._refresh_view_strip()
            if (
                self.case is not None
                and self.selected_component_index is not None
                and 0 <= self.selected_component_index < len(self.case.components)
            ):
                self.viewport.set_selected_component(self.selected_component_index)
                self.components_table.setCurrentCell(self.selected_component_index, 0)
                self.components_table.selectRow(self.selected_component_index)
            else:
                self.selected_component_index = None
                self.viewport.set_selected_component(None)
                self.components_table.clearSelection()
            self._sync_selected_component_controls()

        def _refresh_all(self) -> None:
            has_case = self.case is not None
            self.run_button.setEnabled(has_case)
            self.run_action.setEnabled(has_case)
            self.export_button.setEnabled(has_case)
            self.export_action.setEnabled(has_case)
            self._refresh_header()
            self._refresh_components()
            self._refresh_probes()
            self._refresh_expected()
            self._refresh_problems()
            self._refresh_provenance()
            self._refresh_solve_summary()
            self.viewport.update_scene(
                self.case,
                result=self.result,
                visuals=self.visual_options(),
                engine=self.engine,
            )
            self._refresh_view_strip()
            if (
                self.case is not None
                and self.selected_component_index is not None
                and 0 <= self.selected_component_index < len(self.case.components)
            ):
                self.viewport.set_selected_component(self.selected_component_index)
                self.components_table.setCurrentCell(self.selected_component_index, 0)
                self.components_table.selectRow(self.selected_component_index)
            else:
                self.selected_component_index = None
                self.viewport.set_selected_component(None)
                self.components_table.clearSelection()
            self._sync_selected_component_controls()

        def _set_param_row_visible(self, widget: Any, visible: bool) -> None:
            widget.setVisible(visible)
            label_item = self._selected_form_layout.labelForField(widget)
            if label_item is not None:
                label_item.setVisible(visible)

        def _sync_selected_component_controls(self) -> None:
            spins = (
                self.param_center_x,
                self.param_center_y,
                self.param_center_z,
                self.param_moment_x,
                self.param_moment_y,
                self.param_moment_z,
                self.param_br_x,
                self.param_br_y,
                self.param_br_z,
                self.param_coil_current,
                self.param_coil_turns,
            )
            for widget in (self.viewport_role_combo, *spins):
                widget.blockSignals(True)
            try:
                idx = self.selected_component_index
                if self.case is None or idx is None or not (0 <= idx < len(self.case.components)):
                    self.selected_component_label.setText("None selected")
                    self.viewport_role_combo.setEnabled(False)
                    self.apply_params_button.setEnabled(False)
                    for row_widget in self._param_row_widgets:
                        self._set_param_row_visible(row_widget, False)
                    return

                component = self.case.components[idx]
                name = getattr(component, "name", "") or f"#{idx}"
                self.selected_component_label.setText(
                    f"{name} ({_component_role(component)}: {_component_kind(component)})"
                )
                role_idx = self.viewport_role_combo.findData(_component_option_key(component))
                if role_idx >= 0:
                    self.viewport_role_combo.setCurrentIndex(role_idx)
                self.viewport_role_combo.setEnabled(True)

                is_dipole = isinstance(component, Dipole)
                is_magnet = isinstance(component, Magnet)
                is_coil = isinstance(component, Coil)
                editable = is_dipole or is_magnet or is_coil

                self._set_param_row_visible(self.center_params_widget, editable)
                self._set_param_row_visible(self.dipole_params_widget, is_dipole)
                self._set_param_row_visible(self.magnet_params_widget, is_magnet)
                self._set_param_row_visible(self.coil_params_widget, is_coil)
                self.apply_params_button.setEnabled(editable)

                if editable:
                    cx, cy, cz = component.center
                    self.param_center_x.setValue(float(cx))
                    self.param_center_y.setValue(float(cy))
                    self.param_center_z.setValue(float(cz))
                if is_dipole:
                    mx, my, mz = component.moment
                    self.param_moment_x.setValue(float(mx))
                    self.param_moment_y.setValue(float(my))
                    self.param_moment_z.setValue(float(mz))
                elif is_magnet:
                    bx, by, bz = component.br
                    self.param_br_x.setValue(float(bx))
                    self.param_br_y.setValue(float(by))
                    self.param_br_z.setValue(float(bz))
                elif is_coil:
                    self.param_coil_current.setValue(float(component.current))
                    self.param_coil_turns.setValue(int(component.turns))
            finally:
                for widget in (self.viewport_role_combo, *spins):
                    widget.blockSignals(False)

        @staticmethod
        def _replace_tree_children(
            tree: Any,
            parent_item: Any,
            count_text: str,
            children: Sequence[tuple[str, str]],
        ) -> None:
            tree.blockSignals(True)
            try:
                parent_item.setText(1, count_text)
                while parent_item.childCount() > 0:
                    parent_item.removeChild(parent_item.child(0))
                for col0, col1 in children:
                    child = QtWidgets.QTreeWidgetItem([col0, col1])
                    child.setTextAlignment(
                        1,
                        QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    )
                    parent_item.addChild(child)
                parent_item.setExpanded(True)
            finally:
                tree.blockSignals(False)

        def _refresh_header(self) -> None:
            if self.case is None:
                self.case_name_label.setText("—")
                self.case_file_label.setText("—")
                self.case_description_label.setText("—")
                self.case_sources_label.setText("—")
                self.document_tab_label.setText("—")
                self._replace_tree_children(
                    self.browser_tree,
                    self._tree_case_item,
                    "—",
                    [("Name", "—"), ("File", "—"), ("Description", "—"), ("Sources", "—")],
                )
                return
            self.case_name_label.setText(self.case.name)
            case_ref = self.case_file if self.case_file is not None else f"{self.case.name}.json"
            case_file_text = display_case_file(case_ref)
            self.case_file_label.setText(case_file_text)
            self.case_description_label.setText(self.case.description)
            self.case_sources_label.setText("; ".join(self.case.sources))
            self.document_tab_label.setText(self.case.name)
            self._replace_tree_children(
                self.browser_tree,
                self._tree_case_item,
                self.case.name,
                [
                    ("Name", self.case.name),
                    ("File", case_file_text),
                    ("Description", ""),
                    ("Sources", str(len(self.case.sources))),
                ],
            )

        def _refresh_provenance(self) -> None:
            if self.result is not None:
                engine_id = self.result.engine_id
                engine_version = self.result.engine_version
                rung = self.result.rung
                method = self.result.method
            else:
                caps = self.engine.capabilities()
                engine_id = caps.engine_id
                engine_version = caps.engine_version
                rung = caps.rung
                method = str(getattr(self.engine, "method", "pending solve"))

            self.engine_id_label.setText(engine_id)
            self.engine_version_label.setText(engine_version)
            self.rung_label.setText(rung)
            self.method_label.setText(method)
            self.engine_chip_label.setText(f"Engine {engine_id} {engine_version}")
            self.rung_chip_label.setText(f"Rung {rung}")

        def _refresh_components(self) -> None:
            self.components_table.setRowCount(0)
            if self.case is None:
                self._replace_tree_children(
                    self.browser_tree,
                    self._tree_components_item,
                    "0",
                    [("No components", "")],
                )
                return
            self.components_table.setRowCount(len(self.case.components))
            tree_children: list[tuple[str, str]] = []
            for row, component in enumerate(self.case.components):
                name = getattr(component, "name", "") or f"#{row}"
                role_text = _component_role(component)
                kind_text = _component_kind(component)
                self.components_table.setItem(row, 0, self._ro_item(name))
                self.components_table.setItem(row, 1, self._ro_item(role_text))
                self.components_table.setItem(row, 2, self._ro_item(kind_text))

                combo = QtWidgets.QComboBox()
                for label, key in _ROLE_OPTIONS:
                    combo.addItem(label, key)
                self.components_table.setCellWidget(row, 1, combo)
                self._sync_component_combo(row, component)
                combo.activated.connect(
                    lambda _idx, r=row, box=combo: self.assign_role(r, str(box.currentData()))
                )

                self.components_table.setItem(
                    row, 3, self._ro_item(_component_params_text(component))
                )
                tree_children.append((name, role_text))

            self.components_table.resizeRowsToContents()
            for row in range(self.components_table.rowCount()):
                if self.components_table.rowHeight(row) < 28:
                    self.components_table.setRowHeight(row, 28)

            self._replace_tree_children(
                self.browser_tree,
                self._tree_components_item,
                str(len(self.case.components)),
                tree_children or [("No components", "")],
            )

        def _sync_component_combo(self, row: int, component: Any) -> None:
            combo = self.components_table.cellWidget(row, 1)
            if not isinstance(combo, QtWidgets.QComboBox):
                return
            key = _component_option_key(component)
            idx = combo.findData(key)
            combo.blockSignals(True)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        def _refresh_probes(self) -> None:
            self.probes_table.setRowCount(0)
            if self.case is None:
                self._replace_tree_children(
                    self.browser_tree,
                    self._tree_probes_item,
                    "0",
                    [("No probes", "")],
                )
                return
            solved = self.result.values() if self.result is not None else ()
            self.probes_table.setRowCount(len(self.case.probes))
            tree_children: list[tuple[str, str]] = []
            for row, probe in enumerate(self.case.probes):
                point_text = ", ".join(repr(float(c)) for c in probe.point)
                if row < len(solved):
                    val_text = repr(float(solved[row]))
                    unit_text = self.result.samples[row].unit if self.result else ""
                else:
                    val_text = "—"
                    unit_text = QUANTITY_UNITS.get(probe.quantity, "")
                probe_name = f"probe #{row}"
                self.probes_table.setItem(row, 0, self._ro_item(probe_name))
                self.probes_table.setItem(row, 1, self._ro_item(f"({point_text})"))
                self.probes_table.setItem(row, 2, self._ro_item(probe.quantity))
                self.probes_table.setItem(row, 3, self._ro_item(probe.component))
                self.probes_table.setItem(row, 4, self._ro_item(val_text))
                self.probes_table.setItem(row, 5, self._ro_item(unit_text))
                tree_children.append((probe_name, f"{probe.quantity}{probe.component}"))

            for col in range(5):
                self.probes_table.resizeColumnToContents(col)
            self._replace_tree_children(
                self.browser_tree,
                self._tree_probes_item,
                str(len(self.case.probes)),
                tree_children or [("No probes", "")],
            )

        def _refresh_expected(self) -> None:
            self.expected_table.setRowCount(0)
            if self.case is None:
                self._replace_tree_children(
                    self.browser_tree,
                    self._tree_expected_item,
                    "0",
                    [("No expected values", "")],
                )
                return
            self.expected_table.setRowCount(len(self.case.expected))
            tree_children: list[tuple[str, str]] = []
            for row, item in enumerate(self.case.expected):
                self.expected_table.setItem(row, 0, self._ro_item(item.check))
                self.expected_table.setItem(row, 1, self._ro_item(item.quantity))
                self.expected_table.setItem(row, 2, self._ro_item(repr(float(item.value))))
                self.expected_table.setItem(row, 3, self._ro_item(item.unit))
                self.expected_table.setItem(row, 4, self._ro_item(repr(float(item.tolerance))))
                self.expected_table.setItem(row, 5, self._ro_item(item.source))
                tree_children.append((item.check, item.quantity))

            for col in range(5):
                self.expected_table.resizeColumnToContents(col)
            self.expected_table.resizeRowsToContents()
            self._replace_tree_children(
                self.browser_tree,
                self._tree_expected_item,
                str(len(self.case.expected)),
                tree_children or [("No expected values", "")],
            )

        def _refresh_problems(self) -> None:
            self.problems_list.clear()
            tree_children: list[tuple[str, str]] = []
            for problem in self.problems:
                text = str(problem)
                self.problems_list.addItem(text)
                tree_children.append((text, ""))
            if not tree_children:
                tree_children = [("No problems", "")]
            self._replace_tree_children(
                self.browser_tree,
                self._tree_problems_item,
                str(len(self.problems)),
                tree_children,
            )

        def _refresh_solve_summary(self) -> None:
            if self.result is not None:
                self.solve_status_label.setText("Solved")
                self._set_widget_state(self.solve_status_label, "solved")

                if self.result.samples:
                    val_text = f"{float(self.result.values()[0]):.6g}"
                    unit_text = self.result.samples[0].unit
                    probe_text = f"{val_text} {unit_text}".strip()
                    self.solve_probe_label.setText(probe_text)
                    pill_text = f"Solved · {probe_text}"
                    if len(self.result.samples) > 1:
                        pill_text = f"{pill_text} ({len(self.result.samples)} probes)"
                    self.solved_pill.setText(pill_text)
                else:
                    self.solve_probe_label.setText("—")
                    self.solved_pill.setText("Solved")
                self._set_widget_state(self.solved_pill, "solved")

                matched = (
                    _match_expected_for_probe(self.case.probes[0], self.case.expected, 0)
                    if self.case is not None and self.case.probes and self.case.expected
                    else None
                )
                if matched is not None:
                    exp_text = f"{float(matched.value):.6g} {matched.unit}".strip()
                    tol_text = f"{float(matched.tolerance):.6g}"
                    self.solve_expected_label.setText(exp_text)
                    self.solve_check_label.setText(f"{matched.check} · tol {tol_text}")
                else:
                    self.solve_expected_label.setText("—")
                    self.solve_check_label.setText("—")
                return

            if self.problems:
                n_probs = len(self.problems)
                noun = "problem" if n_probs == 1 else "problems"
                self.solve_status_label.setText(f"Failed ({n_probs} {noun})")
                self._set_widget_state(self.solve_status_label, "error")
                self.solve_probe_label.setText("—")
                self.solve_expected_label.setText("—")
                self.solve_check_label.setText(self.problems[0].code)
                self.solved_pill.setText(f"Not solved · {n_probs} {noun}")
                self._set_widget_state(self.solved_pill, "error")
                return

            self.solve_status_label.setText("Not solved")
            self._set_widget_state(self.solve_status_label, "unsolved")
            self.solve_probe_label.setText("—")
            self.solve_expected_label.setText("—")
            self.solve_check_label.setText("—")
            self.solved_pill.setText("Not solved")
            self._set_widget_state(self.solved_pill, "unsolved")

        def _refresh_view_strip(self) -> None:
            if self.slice_checkbox.isChecked():
                axis = str(self.slice_axis_combo.currentData() or "z")
                offset = float(self.slice_offset_spin.value())
                self.view_slice_meta_label.setText(f"Slice {axis} = {offset:.6f} m")
            else:
                self.view_slice_meta_label.setText("Slice off")

            quantity_text = (
                self.viewport.slice_scalar_bar_title
                or self.viewport.iso_scalar_bar_title
                or self.viewport.scalar_bar_title
                or "|B| (T)"
            )
            self.view_quantity_meta_label.setText(quantity_text)

            active_count = sum(
                1
                for layer in (
                    self.viewport.slice_mesh,
                    self.viewport.streamline_mesh,
                    self.viewport.iso_mesh,
                )
                if layer is not None
            )
            layer_noun = "layer" if active_count == 1 else "layers"
            self.view_layers_meta_label.setText(f"{active_count} {layer_noun} active")

        @staticmethod
        def _ro_item(text: str) -> Any:
            item = QtWidgets.QTableWidgetItem(text)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            return item

        def _on_open_clicked(self) -> None:
            start_dir = str(Path(self.case_file).parent) if self.case_file is not None else "."
            chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open MagWave Case", start_dir, "MagWave Cases (*.json);;All Files (*)"
            )
            if not chosen:
                return
            try:
                self.load_case(chosen)
            except Exception as exc:
                self.problems = (Problem("E_CASE_LOAD", str(exc), "error"),)
                self._refresh_problems()
                self.statusBar().showMessage(f"Failed to load case: {exc}")

        def _on_export_clicked(self) -> None:
            if self.case is None:
                return
            default_name = f"{self.case.name}-report.md"
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export MagWave Report",
                default_name,
                "Markdown Reports (*.md);;All Files (*)",
            )
            if not chosen:
                return
            try:
                self.export_report(chosen)
            except (EngineError, OSError) as exc:
                if isinstance(exc, EngineError):
                    self.problems = exc.problems
                else:
                    self.problems = (Problem("E_REPORT_EXPORT", str(exc), "error"),)
                self._refresh_problems()
                self.statusBar().showMessage(f"Export failed: {exc}")

        def closeEvent(self, event: Any) -> None:
            self.viewport.close()
            super().closeEvent(event)

    _QT_CLASSES["EmbeddedPlotter"] = _QtPlotter
    _QT_CLASSES["FieldViewport"] = FieldViewport
    _QT_CLASSES["MainWindow"] = MainWindow
    return _QT_CLASSES


def __getattr__(name: str) -> Any:
    if name in ("FieldViewport", "MainWindow"):
        return _build_qt_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def launch_gui(case_path: str | Path | None = None, *, engine: Engine | None = None) -> int:
    """Launch the desktop window for ``case_path`` (or an empty window if ``None``)."""
    if not has_live_display():
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _, _, _, QtWidgets, _ = require_gui()
    window_cls = _build_qt_classes()["MainWindow"]
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    try:
        window = window_cls(case_path, engine=engine)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"magwave gui: {case_path}: {' '.join(str(exc).splitlines())}", file=sys.stderr)
        return 1
    window.show()
    return int(app.exec())
