"""Case model — the unit of reproducibility for MagWave.

A case carries the sources, the probe locations, the expected numbers, the tolerance
each number is allowed, the declared unit system, and the reference frame in one
document that round-trips through JSON without loss (PRD FR-001/FR-002/FR-003).
Internally, the model stores SI units throughout (metres, amperes, tesla, newtons;
NFR-2) and converts at the JSON boundary.

Why the validation is strict: a case file that silently drops, ignores, or guesses a
unit or axis produces a plausible-looking wrong number, which PRD NFR-8 names as the
worst possible outcome. So unknown keys, missing required fields, mixed units,
unsupported units, unsupported symmetry axes, and widened tolerances are all errors,
never defaults.

JSON schema ``magwave.case/2``
------------------------------
Keys are emitted in sorted order at every level, so a re-serialisation of a loaded case is
byte-identical. Unknown keys are rejected at every level.

    {
      "components": [<component>, ...],      # at least one source
      "description": "<why this case exists>",
      "expected": [<expected>, ...],         # at least one expected value
      "frame": {"axis": "z"[, "datum_face": "<optional text>"]},
      "name": "<unique case name>",
      "probes": [<probe>, ...],              # at least one probe
      "schema": "magwave.case/2",
      "sources": ["<provenance>", ...],
      "tolerance": <relative>,               # must equal the tightest expected tolerance
      "units": {"current": "A", "field": "T" | "mT", "force": "N" | "mN", "length": "m" | "mm"}
      [, "mesh": {"element_size": <units.length>}] # optional FEM element size
      [, "temperature_c": <deg C>]           # optional operating temperature (omitted when null or 20.0)
    }

Boundary scaling (``units``) applies to:
  * ``units.length`` (``m``, ``mm``): component ``dims`` and ``center``, probe ``point``,
    and ``mesh.element_size``.
  * ``units.field`` (``T``, ``mT``): magnet ``br`` and ``expected[].value`` for ``B``
    quantities.
  * ``units.force`` (``N``, ``mN``): ``expected[].value`` for ``F`` quantities.
  * ``units.current`` (``A`` only): ``coil.current`` (in A).
  * Not scaled (always SI, no declared unit key): ``uniform_field.h0`` (A/m) and
    ``dipole.moment`` (A m^2).

    <component> — one of five, discriminated by "type":
      magnet:        {"type": "magnet", "kind": "cuboid" | "cylinder" | "halbach_cylinder" | "sphere",
                      "dims": {...units.length...}, "br": [bx, by, bz]  # units.field
                      [, "center": [x, y, z], "demag_curve": null | "ref", "mu_r": <float>,
                       "name": ""]}
      coil:          {"type": "coil", "kind": "loop" | "solenoid",
                      "dims": {...units.length...}, "current": <A>, "turns": <int>
                      [, "center": [x, y, z], "name": ""]}
      dipole:        {"type": "dipole", "moment": [mx, my, mz]  # A m^2
                      [, "center": [x, y, z], "name": ""]}
      permeable:     {"type": "permeable", "kind": "sphere" | "cylinder" | "block",
                      "dims": {...units.length...}, "material": "<library name>"
                      [, "center": [x, y, z], "mu_r": <float>, "name": ""]}
      uniform_field: {"type": "uniform_field", "h0": <A/m> [, "name": ""]}

    dims by kind (in ``units.length``):
      cuboid           {"size_x", "size_y", "size_z"}
      cylinder         {"radius", "length"}
      halbach_cylinder {"inner_radius", "outer_radius"}
      sphere           {"radius"}
      loop             {"radius"}
      solenoid         {"inner_radius", "outer_radius", "length"}
                       # inner == outer is a thin current sheet; inner < outer is a
                       # volume winding with J = turns*current / ((outer-inner)*length)
      sphere           {"radius"}
      block            {"size_x", "size_y", "size_z"}

    <probe>    = {"point": [x, y, z], "quantity": "B" | "F",
                  "component": "x" | "y" | "z" | "magnitude"}
    <expected> = {"check": "<analytic check id>", "quantity": "<label>",
                  "unit": "T" | "mT" | "N" | "mN", "value": <number>,
                  "tolerance": <relative>, "source": "<provenance>"}
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, NoReturn

from .cad.manifest import Manifest, compute_import_digest

SCHEMA = "magwave.case/2"

SUPPORTED_LENGTH_UNITS: dict[str, int] = {"m": 0, "mm": -3}
SUPPORTED_FIELD_UNITS: dict[str, int] = {"T": 0, "mT": -3}
SUPPORTED_CURRENT_UNITS: dict[str, int] = {"A": 0}
SUPPORTED_FORCE_UNITS: dict[str, int] = {"N": 0, "mN": -3}
SUPPORTED_EXPECTED_UNITS: tuple[str, ...] = ("N", "T", "mN", "mT")

FRAME_AXES: tuple[str, ...] = ("x", "y", "z")
SUPPORTED_FRAME_AXES: tuple[str, ...] = ("z",)
SYMMETRIES: tuple[str, ...] = ("axisymmetric", "none")

MAGNET_DIMS: dict[str, tuple[str, ...]] = {
    "cuboid": ("size_x", "size_y", "size_z"),
    "cylinder": ("radius", "length"),
    "halbach_cylinder": ("inner_radius", "outer_radius"),
    "sphere": ("radius",),
}
COIL_DIMS: dict[str, tuple[str, ...]] = {
    "loop": ("radius",),
    "solenoid": ("inner_radius", "outer_radius", "length"),
}
PERMEABLE_DIMS: dict[str, tuple[str, ...]] = {
    "sphere": ("radius",),
    "cylinder": ("radius", "length"),
    "block": ("size_x", "size_y", "size_z"),
}
PROBE_QUANTITIES = ("B", "F")
PROBE_COMPONENTS = ("x", "y", "z", "magnitude")
QUANTITY_UNITS = {"B": "T", "F": "N"}
ASSEMBLY_ROLES: tuple[str, ...] = ("steel", "coil", "air")

Box = tuple[float, float, float, float, float, float]


def _boxes_overlap_positive_volume(a: Box, b: Box) -> bool:
    """Return True iff two axis-aligned boxes share strictly positive 3D volume."""
    return (
        (min(a[1], b[1]) - max(a[0], b[0]) > 0.0)
        and (min(a[3], b[3]) - max(a[2], b[2]) > 0.0)
        and (min(a[5], b[5]) - max(a[4], b[4]) > 0.0)
    )


class CaseError(ValueError):
    """A case document is malformed, incomplete or has been weakened."""


def _fail(where: str, message: str) -> NoReturn:
    raise CaseError(f"{where}: {message}")


def _sorted(data: Mapping[str, Any]) -> dict[str, Any]:
    return {key: data[key] for key in sorted(data)}


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(where, f"expected a JSON object, got {type(value).__name__}")
    return value


def _keys(
    data: Mapping[str, Any],
    where: str,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> None:
    present = set(data)
    missing = sorted(set(required) - present)
    unknown = sorted(present - set(required) - set(optional))
    if missing:
        _fail(where, f"missing required field(s) {', '.join(map(repr, missing))}")
    if unknown:
        allowed = sorted(set(required) | set(optional))
        _fail(
            where,
            f"unknown key(s) {', '.join(map(repr, unknown))}; allowed keys are {allowed}",
        )


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        _fail(where, "expected a non-empty string")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _fail(where, f"expected a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        _fail(where, "must be finite")
    return out


def _positive_finite_size(value: Any, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        _fail(where, f"must be a finite number > 0, got {value!r}")
    return float(value)


def _parse_region_element_size(value: Any, where: str) -> tuple[float, float, float]:
    if isinstance(value, bool):
        _fail(where, "expected a finite number > 0 or a 3-element [sx, sy, sz] list")
    if isinstance(value, int | float):
        val = _positive_finite_size(value, where)
        return (val, val, val)
    if not isinstance(value, str | bytes) and isinstance(value, Sequence) and len(value) == 3:
        return (
            _positive_finite_size(value[0], f"{where}[0]"),
            _positive_finite_size(value[1], f"{where}[1]"),
            _positive_finite_size(value[2], f"{where}[2]"),
        )
    _fail(where, "expected a finite number > 0 or a 3-element [sx, sy, sz] list")


def _triple(value: Any, where: str) -> tuple[float, float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 3:
        _fail(where, "expected a list of three numbers")
    return (
        _number(value[0], f"{where}[0]"),
        _number(value[1], f"{where}[1]"),
        _number(value[2], f"{where}[2]"),
    )


def _scale_power10(value: float, exp10: int) -> float:
    if exp10 == 0:
        return value
    return float(Decimal(str(value)).scaleb(exp10))


def _scale_triple(triple: tuple[float, float, float], exp10: int) -> tuple[float, float, float]:
    if exp10 == 0:
        return triple
    return (
        _scale_power10(triple[0], exp10),
        _scale_power10(triple[1], exp10),
        _scale_power10(triple[2], exp10),
    )


def _scale_dims(dims: Mapping[str, float], exp10: int) -> dict[str, float]:
    if exp10 == 0:
        return dict(dims)
    return {key: _scale_power10(value, exp10) for key, value in dims.items()}


def _dims(
    value: Any,
    where: str,
    required: Sequence[str],
    *,
    unit_label: str = "metres",
) -> dict[str, float]:
    data = _mapping(value, where)
    _keys(data, where, required)
    out: dict[str, float] = {}
    for key in required:
        size = _number(data[key], f"{where}.{key}")
        if size <= 0.0:
            _fail(f"{where}.{key}", f"must be positive (dimensions are {unit_label})")
        out[key] = size
    return _sorted(out)


def _name(value: Any, where: str) -> str:
    if value is None:
        return ""
    return _text(value, where)


def _optional_name(value: Any, where: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        _fail(where, f"expected a string, got {type(value).__name__}")
    return value


def _validate_unit(value: Any, where: str, supported: Sequence[str] | Mapping[str, int]) -> str:
    unit = _text(value, where)
    if unit not in supported:
        _fail(where, f"unsupported unit {unit!r} (supported: {', '.join(supported)})")
    return unit


def _validate_frame_axis(value: Any, where: str) -> str:
    axis = _text(value, where)
    if axis not in FRAME_AXES:
        _fail(where, f"expected one of {list(FRAME_AXES)}, got {axis!r}")
    if axis not in SUPPORTED_FRAME_AXES:
        _fail(
            where,
            f"axis {axis!r} is not supported; only 'z' is supported at Tier 1 "
            "(rotation is not implemented)",
        )
    return axis


def _validate_symmetry(value: Any, where: str) -> str:
    sym = _text(value, where)
    if sym not in SYMMETRIES:
        _fail(where, f"expected one of {list(SYMMETRIES)}, got {sym!r}")
    return sym


# --------------------------------------------------------------------------------------
# units and frame declarations
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class UnitSpec:
    """Declared boundary unit system for a case document."""

    length: str = "m"
    field: str = "T"
    current: str = "A"
    force: str = "N"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "length", _validate_unit(self.length, "case.units.length", SUPPORTED_LENGTH_UNITS)
        )
        object.__setattr__(
            self, "field", _validate_unit(self.field, "case.units.field", SUPPORTED_FIELD_UNITS)
        )
        object.__setattr__(
            self,
            "current",
            _validate_unit(self.current, "case.units.current", SUPPORTED_CURRENT_UNITS),
        )
        object.__setattr__(
            self, "force", _validate_unit(self.force, "case.units.force", SUPPORTED_FORCE_UNITS)
        )

    def to_dict(self) -> dict[str, Any]:
        return _sorted(
            {
                "length": self.length,
                "field": self.field,
                "current": self.current,
                "force": self.force,
            }
        )

    @classmethod
    def from_dict(cls, data: Any, where: str = "case.units") -> UnitSpec:
        doc = _mapping(data, where)
        _keys(doc, where, ("length", "field", "current", "force"))
        return cls(
            length=_validate_unit(doc["length"], f"{where}.length", SUPPORTED_LENGTH_UNITS),
            field=_validate_unit(doc["field"], f"{where}.field", SUPPORTED_FIELD_UNITS),
            current=_validate_unit(doc["current"], f"{where}.current", SUPPORTED_CURRENT_UNITS),
            force=_validate_unit(doc["force"], f"{where}.force", SUPPORTED_FORCE_UNITS),
        )


@dataclass(frozen=True)
class FrameSpec:
    """Declared coordinate frame and rotational symmetry axis for a case document."""

    axis: str = "z"
    datum_face: str = ""
    symmetry: str = "axisymmetric"

    def __post_init__(self) -> None:
        object.__setattr__(self, "axis", _validate_frame_axis(self.axis, "case.frame.axis"))
        object.__setattr__(
            self, "datum_face", _optional_name(self.datum_face, "case.frame.datum_face")
        )
        object.__setattr__(
            self, "symmetry", _validate_symmetry(self.symmetry, "case.frame.symmetry")
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"axis": self.axis}
        if self.datum_face:
            payload["datum_face"] = self.datum_face
        if self.symmetry != "axisymmetric":
            payload["symmetry"] = self.symmetry
        return _sorted(payload)

    @classmethod
    def from_dict(cls, data: Any, where: str = "case.frame") -> FrameSpec:
        doc = _mapping(data, where)
        _keys(doc, where, ("axis",), ("datum_face", "symmetry"))
        return cls(
            axis=_validate_frame_axis(doc["axis"], f"{where}.axis"),
            datum_face=_optional_name(doc.get("datum_face", ""), f"{where}.datum_face"),
            symmetry=_validate_symmetry(doc.get("symmetry", "axisymmetric"), f"{where}.symmetry"),
        )


# --------------------------------------------------------------------------------------
# components
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Magnet:
    """A permanent magnet.

    ``kind`` selects the shape (``cuboid``, ``cylinder``, ``halbach_cylinder``, or ``sphere``);
    ``dims`` are metres and must match that shape's key set. ``br`` is the remanence vector in
    tesla — magnetisation is ``M = Br/mu0`` in A/m. ``demag_curve`` is an optional
    reference to second-quadrant data (Tier 1), unused by the analytic path. ``mu_r`` is an
    optional positive linear relative recoil permeability (omitted from JSON when ``None``).
    """

    kind: str
    dims: Mapping[str, float]
    br: tuple[float, float, float]
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    demag_curve: str | None = None
    name: str = ""
    mu_r: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in MAGNET_DIMS:
            _fail("magnet.kind", f"expected one of {sorted(MAGNET_DIMS)}, got {self.kind!r}")
        dims = _dims(self.dims, "magnet.dims", MAGNET_DIMS[self.kind])
        if self.kind == "halbach_cylinder" and not dims["outer_radius"] > dims["inner_radius"]:
            _fail("magnet.dims", "halbach_cylinder requires outer_radius > inner_radius")
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "br", _triple(self.br, "magnet.br"))
        object.__setattr__(self, "center", _triple(self.center, "magnet.center"))
        if self.demag_curve is not None:
            object.__setattr__(self, "demag_curve", _text(self.demag_curve, "magnet.demag_curve"))
        object.__setattr__(self, "name", _name(self.name, "magnet.name"))
        if self.mu_r is not None:
            mu_r_val = _number(self.mu_r, "magnet.mu_r")
            if mu_r_val <= 0.0:
                _fail("magnet.mu_r", "must be positive (> 0)")
            object.__setattr__(self, "mu_r", mu_r_val)

    def to_dict(self, *, length_exp10: int = 0, field_exp10: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "magnet",
            "name": self.name,
            "kind": self.kind,
            "dims": _scale_dims(self.dims, length_exp10),
            "br": list(_scale_triple(self.br, field_exp10)),
            "center": list(_scale_triple(self.center, length_exp10)),
            "demag_curve": self.demag_curve,
        }
        if self.mu_r is not None:
            payload["mu_r"] = self.mu_r
        return _sorted(payload)

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "magnet",
        *,
        length_exp10: int = 0,
        field_exp10: int = 0,
        length_unit: str = "metres",
    ) -> Magnet:
        doc = _mapping(data, where)
        _keys(
            doc,
            where,
            ("type", "kind", "dims", "br"),
            ("center", "demag_curve", "mu_r", "name"),
        )
        if doc["type"] != "magnet":
            _fail(where, f"expected type 'magnet', got {doc['type']!r}")
        kind = _text(doc["kind"], f"{where}.kind")
        if kind not in MAGNET_DIMS:
            _fail(f"{where}.kind", f"expected one of {sorted(MAGNET_DIMS)}, got {kind!r}")
        dims = _dims(doc["dims"], f"{where}.dims", MAGNET_DIMS[kind], unit_label=length_unit)
        br = _triple(doc["br"], f"{where}.br")
        center = _triple(doc.get("center", (0.0, 0.0, 0.0)), f"{where}.center")
        return cls(
            kind=kind,
            dims=_scale_dims(dims, length_exp10),
            br=_scale_triple(br, field_exp10),
            center=_scale_triple(center, length_exp10),
            demag_curve=doc.get("demag_curve"),
            name=doc.get("name", ""),
            mu_r=doc.get("mu_r"),
        )


@dataclass(frozen=True)
class Coil:
    """A coil: a single circular loop or a solenoid winding.

    ``dims`` are metres and must match ``kind``. ``current`` is amperes per turn and
    ``turns`` the turn count, so the ampere-turns are ``turns*current``. A solenoid with
    ``inner_radius == outer_radius`` is a thin current sheet; with ``inner < outer`` it is
    a volume winding of current density ``J = turns*current/((outer-inner)*length)``.
    """

    kind: str
    dims: Mapping[str, float]
    current: float
    turns: int = 1
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in COIL_DIMS:
            _fail("coil.kind", f"expected one of {sorted(COIL_DIMS)}, got {self.kind!r}")
        dims = _dims(self.dims, "coil.dims", COIL_DIMS[self.kind])
        if self.kind == "solenoid" and not dims["outer_radius"] >= dims["inner_radius"]:
            _fail("coil.dims", "solenoid requires outer_radius >= inner_radius")
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "current", _number(self.current, "coil.current"))
        if isinstance(self.turns, bool) or not isinstance(self.turns, int):
            _fail("coil.turns", f"expected an integer, got {type(self.turns).__name__}")
        if self.turns < 1:
            _fail("coil.turns", "must be at least 1")
        object.__setattr__(self, "center", _triple(self.center, "coil.center"))
        object.__setattr__(self, "name", _name(self.name, "coil.name"))

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        return _sorted(
            {
                "type": "coil",
                "name": self.name,
                "kind": self.kind,
                "dims": _scale_dims(self.dims, length_exp10),
                "current": self.current,
                "turns": self.turns,
                "center": list(_scale_triple(self.center, length_exp10)),
            }
        )

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "coil",
        *,
        length_exp10: int = 0,
        length_unit: str = "metres",
    ) -> Coil:
        doc = _mapping(data, where)
        _keys(doc, where, ("type", "kind", "dims", "current", "turns"), ("center", "name"))
        if doc["type"] != "coil":
            _fail(where, f"expected type 'coil', got {doc['type']!r}")
        kind = _text(doc["kind"], f"{where}.kind")
        if kind not in COIL_DIMS:
            _fail(f"{where}.kind", f"expected one of {sorted(COIL_DIMS)}, got {kind!r}")
        dims = _dims(doc["dims"], f"{where}.dims", COIL_DIMS[kind], unit_label=length_unit)
        center = _triple(doc.get("center", (0.0, 0.0, 0.0)), f"{where}.center")
        return cls(
            kind=kind,
            dims=_scale_dims(dims, length_exp10),
            current=doc["current"],
            turns=doc["turns"],
            center=_scale_triple(center, length_exp10),
            name=doc.get("name", ""),
        )


@dataclass(frozen=True)
class Dipole:
    """An ideal point dipole, the far-field model of a uniformly magnetised body.

    ``moment`` is A m^2, ``center`` metres.
    """

    moment: tuple[float, float, float]
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "moment", _triple(self.moment, "dipole.moment"))
        object.__setattr__(self, "center", _triple(self.center, "dipole.center"))
        object.__setattr__(self, "name", _name(self.name, "dipole.name"))

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        return _sorted(
            {
                "type": "dipole",
                "name": self.name,
                "moment": list(self.moment),
                "center": list(_scale_triple(self.center, length_exp10)),
            }
        )

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "dipole",
        *,
        length_exp10: int = 0,
    ) -> Dipole:
        doc = _mapping(data, where)
        _keys(doc, where, ("type", "moment"), ("center", "name"))
        if doc["type"] != "dipole":
            _fail(where, f"expected type 'dipole', got {doc['type']!r}")
        moment = _triple(doc["moment"], f"{where}.moment")
        center = _triple(doc.get("center", (0.0, 0.0, 0.0)), f"{where}.center")
        return cls(
            moment=moment,
            center=_scale_triple(center, length_exp10),
            name=doc.get("name", ""),
        )


@dataclass(frozen=True)
class Permeable:
    """A soft-magnetic permeable body referencing a shipped material and optional ``mu_r``."""

    kind: str
    dims: Mapping[str, float]
    material: str
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mu_r: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        from .materials import load_library

        if self.kind not in PERMEABLE_DIMS:
            _fail(
                "permeable.kind",
                f"expected one of {sorted(PERMEABLE_DIMS)}, got {self.kind!r}",
            )
        dims = _dims(self.dims, "permeable.dims", PERMEABLE_DIMS[self.kind])
        material = _text(self.material, "permeable.material")
        try:
            load_library().get(material)
        except ValueError as exc:
            _fail("permeable.material", str(exc))
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "material", material)
        object.__setattr__(self, "center", _triple(self.center, "permeable.center"))
        if self.mu_r is not None:
            mu_r_val = _number(self.mu_r, "permeable.mu_r")
            if mu_r_val <= 0.0:
                _fail("permeable.mu_r", "must be positive (> 0)")
            object.__setattr__(self, "mu_r", mu_r_val)
        object.__setattr__(self, "name", _optional_name(self.name, "permeable.name"))

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "permeable",
            "name": self.name,
            "kind": self.kind,
            "dims": _scale_dims(self.dims, length_exp10),
            "center": list(_scale_triple(self.center, length_exp10)),
            "material": self.material,
        }
        if self.mu_r is not None:
            payload["mu_r"] = self.mu_r
        return _sorted(payload)

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "permeable",
        *,
        length_exp10: int = 0,
        length_unit: str = "metres",
    ) -> Permeable:
        doc = _mapping(data, where)
        _keys(
            doc,
            where,
            ("type", "kind", "dims", "material"),
            ("center", "mu_r", "name"),
        )
        if doc["type"] != "permeable":
            _fail(where, f"expected type 'permeable', got {doc['type']!r}")
        kind = _text(doc["kind"], f"{where}.kind")
        if kind not in PERMEABLE_DIMS:
            _fail(
                f"{where}.kind",
                f"expected one of {sorted(PERMEABLE_DIMS)}, got {kind!r}",
            )
        dims = _dims(doc["dims"], f"{where}.dims", PERMEABLE_DIMS[kind], unit_label=length_unit)
        center = _triple(doc.get("center", (0.0, 0.0, 0.0)), f"{where}.center")
        return cls(
            kind=kind,
            dims=_scale_dims(dims, length_exp10),
            material=doc["material"],
            center=_scale_triple(center, length_exp10),
            mu_r=doc.get("mu_r"),
            name=doc.get("name", ""),
        )


@dataclass(frozen=True)
class UniformField:
    """A uniform applied magnetic field ``H0 * z_hat`` in free space (``h0`` in A/m)."""

    h0: float
    name: str = ""

    def __post_init__(self) -> None:
        h0_val = _number(self.h0, "uniform_field.h0")
        if h0_val == 0.0:
            _fail("uniform_field.h0", "must be non-zero (A/m)")
        object.__setattr__(self, "h0", h0_val)
        object.__setattr__(self, "name", _optional_name(self.name, "uniform_field.name"))

    def to_dict(self) -> dict[str, Any]:
        return _sorted({"type": "uniform_field", "name": self.name, "h0": self.h0})

    @classmethod
    def from_dict(cls, data: Any, where: str = "uniform_field") -> UniformField:
        doc = _mapping(data, where)
        _keys(doc, where, ("type", "h0"), ("name",))
        if doc["type"] != "uniform_field":
            _fail(where, f"expected type 'uniform_field', got {doc['type']!r}")
        return cls(h0=doc["h0"], name=doc.get("name", ""))


Component = Magnet | Coil | Dipole | Permeable | UniformField

COMPONENT_TYPES: dict[str, Any] = {
    "magnet": Magnet,
    "coil": Coil,
    "dipole": Dipole,
    "permeable": Permeable,
    "uniform_field": UniformField,
}


def component_from_dict(
    data: Any,
    where: str = "component",
    *,
    length_exp10: int = 0,
    field_exp10: int = 0,
    length_unit: str = "metres",
) -> Component:
    """Build a component from its JSON object, rejecting an unknown ``type``."""
    doc = _mapping(data, where)
    kind = doc.get("type")
    if kind not in COMPONENT_TYPES:
        _fail(where, f"unknown component type {kind!r}; expected one of {sorted(COMPONENT_TYPES)}")
    if kind == "magnet":
        return Magnet.from_dict(
            doc,
            where,
            length_exp10=length_exp10,
            field_exp10=field_exp10,
            length_unit=length_unit,
        )
    if kind == "coil":
        return Coil.from_dict(doc, where, length_exp10=length_exp10, length_unit=length_unit)
    if kind == "permeable":
        return Permeable.from_dict(doc, where, length_exp10=length_exp10, length_unit=length_unit)
    if kind == "dipole":
        return Dipole.from_dict(doc, where, length_exp10=length_exp10)
    return UniformField.from_dict(doc, where)


# --------------------------------------------------------------------------------------
# probes and expected values
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Probe:
    """Where a quantity is evaluated.

    ``point`` is metres. ``quantity`` is ``B`` (tesla) or ``F`` (newton); ``component``
    selects the Cartesian component or the vector magnitude.
    """

    point: tuple[float, float, float]
    quantity: str
    component: str = "magnitude"

    def __post_init__(self) -> None:
        object.__setattr__(self, "point", _triple(self.point, "probe.point"))
        if self.quantity not in PROBE_QUANTITIES:
            _fail(
                "probe.quantity", f"expected one of {list(PROBE_QUANTITIES)}, got {self.quantity!r}"
            )
        if self.component not in PROBE_COMPONENTS:
            _fail(
                "probe.component",
                f"expected one of {list(PROBE_COMPONENTS)}, got {self.component!r}",
            )

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        return _sorted(
            {
                "point": list(_scale_triple(self.point, length_exp10)),
                "quantity": self.quantity,
                "component": self.component,
            }
        )

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "probe",
        *,
        length_exp10: int = 0,
    ) -> Probe:
        doc = _mapping(data, where)
        _keys(doc, where, ("point", "quantity"), ("component",))
        point = _triple(doc["point"], f"{where}.point")
        return cls(
            point=_scale_triple(point, length_exp10),
            quantity=_text(doc["quantity"], f"{where}.quantity"),
            component=doc.get("component", "magnitude"),
        )


def _expected_quantity_kind(quantity: str) -> str | None:
    stripped = quantity.strip("|")
    if stripped.startswith("B"):
        return "field"
    if stripped.startswith("F"):
        return "force"
    return None


def _validate_expected_unit(item: ExpectedValue, index: int, units: UnitSpec) -> str:
    kind = _expected_quantity_kind(item.quantity)
    if kind is None:
        kind = "field" if item.unit in SUPPORTED_FIELD_UNITS else "force"
    if kind == "field":
        if item.unit != units.field:
            _fail(
                f"case.expected[{index}].unit",
                f"{item.unit!r} contradicts case.units.field = {units.field!r}",
            )
        return "field"
    if item.unit != units.force:
        _fail(
            f"case.expected[{index}].unit",
            f"{item.unit!r} contradicts case.units.force = {units.force!r}",
        )
    return "force"


@dataclass(frozen=True)
class ExpectedValue:
    """One expected number, with the check that produces it and the tolerance it earns.

    ``tolerance`` is **research-owned** (docs/research/validation-sources.md): it encodes
    the verified quality of the formula, not the convenience of the implementation. It may
    be tightened, never widened.
    """

    check: str
    quantity: str
    value: float
    unit: str
    tolerance: float
    source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "check", _text(self.check, "expected.check"))
        object.__setattr__(self, "quantity", _text(self.quantity, "expected.quantity"))
        object.__setattr__(self, "value", _number(self.value, "expected.value"))
        unit = _validate_unit(self.unit, "expected.unit", SUPPORTED_EXPECTED_UNITS)
        object.__setattr__(self, "unit", unit)
        tolerance = _number(self.tolerance, "expected.tolerance")
        if tolerance <= 0.0:
            _fail("expected.tolerance", "must be positive (relative tolerances only)")
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "source", _text(self.source, "expected.source"))

    def to_dict(self, *, value_exp10: int = 0) -> dict[str, Any]:
        return _sorted(
            {
                "check": self.check,
                "quantity": self.quantity,
                "value": _scale_power10(self.value, value_exp10),
                "unit": self.unit,
                "tolerance": self.tolerance,
                "source": self.source,
            }
        )

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "expected",
        *,
        value_exp10: int = 0,
    ) -> ExpectedValue:
        doc = _mapping(data, where)
        _keys(doc, where, ("check", "quantity", "value", "unit", "tolerance", "source"))
        unit = _validate_unit(doc["unit"], f"{where}.unit", SUPPORTED_EXPECTED_UNITS)
        value = _scale_power10(_number(doc["value"], f"{where}.value"), value_exp10)
        return cls(
            check=doc["check"],
            quantity=doc["quantity"],
            value=value,
            unit=unit,
            tolerance=doc["tolerance"],
            source=doc["source"],
        )


# --------------------------------------------------------------------------------------
# mesh control and the case
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MeshSpec:
    """Per-case FEM mesh density control (metres)."""

    element_size: float

    def __post_init__(self) -> None:
        size = _positive_finite_size(self.element_size, "mesh.element_size")
        object.__setattr__(self, "element_size", size)

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        return {"element_size": _scale_power10(self.element_size, length_exp10)}

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "mesh",
        *,
        length_exp10: int = 0,
    ) -> MeshSpec:
        doc = _mapping(data, where)
        _keys(doc, where, ("element_size",))
        size = _positive_finite_size(doc["element_size"], f"{where}.element_size")
        return cls(element_size=_scale_power10(size, length_exp10))


def _bounds_pair(value: Any, where: str) -> tuple[float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 2:
        _fail(where, "expected a 2-element [lo, hi] list")
    lo = _number(value[0], f"{where}[0]")
    hi = _number(value[1], f"{where}[1]")
    if hi <= lo:
        _fail(where, f"requires hi > lo, got [{lo!r}, {hi!r}]")
    return (lo, hi)


def _box_coords(value: Any, where: str) -> Box:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 6:
        _fail(where, "expected a 6-element [x0, x1, y0, y1, z0, z1] list")
    coords = tuple(_number(value[i], f"{where}[{i}]") for i in range(6))
    x0, x1, y0, y1, z0, z1 = coords
    if x1 <= x0:
        _fail(where, f"requires x1 > x0, got [{x0!r}, {x1!r}]")
    if y1 <= y0:
        _fail(where, f"requires y1 > y0, got [{y0!r}, {y1!r}]")
    if z1 <= z0:
        _fail(where, f"requires z1 > z0, got [{z0!r}, {z1!r}]")
    return (x0, x1, y0, y1, z0, z1)


@dataclass(frozen=True)
class SurfaceAverage:
    """A uniform-grid planar surface average of magnetic flux density ``B``."""

    name: str
    quantity: str
    component: str
    axis: str
    at: float
    extent: tuple[tuple[float, float], tuple[float, float]]
    samples: tuple[int, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _text(self.name, "average.name"))
        if self.quantity != "B":
            _fail("average.quantity", f"expected 'B', got {self.quantity!r}")
        if self.component not in PROBE_COMPONENTS:
            _fail(
                "average.component",
                f"expected one of {list(PROBE_COMPONENTS)}, got {self.component!r}",
            )
        if self.axis not in FRAME_AXES:
            _fail("average.axis", f"expected one of {list(FRAME_AXES)}, got {self.axis!r}")
        object.__setattr__(self, "at", _number(self.at, "average.at"))
        if (
            isinstance(self.extent, str | bytes)
            or not isinstance(self.extent, Sequence)
            or len(self.extent) != 2
        ):
            _fail("average.extent", "expected two [lo, hi] coordinate pairs")
        ext = (
            _bounds_pair(self.extent[0], "average.extent[0]"),
            _bounds_pair(self.extent[1], "average.extent[1]"),
        )
        object.__setattr__(self, "extent", ext)
        if (
            isinstance(self.samples, str | bytes)
            or not isinstance(self.samples, Sequence)
            or len(self.samples) != 2
        ):
            _fail("average.samples", "expected two integer sample counts >= 3")
        parsed_samples: list[int] = []
        for idx in range(2):
            val = self.samples[idx]
            if isinstance(val, bool) or not isinstance(val, int):
                _fail(f"average.samples[{idx}]", f"expected an integer, got {type(val).__name__}")
            if val < 3:
                _fail(f"average.samples[{idx}]", f"must be >= 3, got {val}")
            parsed_samples.append(val)
        object.__setattr__(self, "samples", (parsed_samples[0], parsed_samples[1]))

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        return _sorted(
            {
                "name": self.name,
                "quantity": self.quantity,
                "component": self.component,
                "axis": self.axis,
                "at": _scale_power10(self.at, length_exp10),
                "extent": [
                    [
                        _scale_power10(self.extent[0][0], length_exp10),
                        _scale_power10(self.extent[0][1], length_exp10),
                    ],
                    [
                        _scale_power10(self.extent[1][0], length_exp10),
                        _scale_power10(self.extent[1][1], length_exp10),
                    ],
                ],
                "samples": [self.samples[0], self.samples[1]],
            }
        )

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "average",
        *,
        length_exp10: int = 0,
    ) -> SurfaceAverage:
        doc = _mapping(data, where)
        _keys(doc, where, ("name", "quantity", "component", "axis", "at", "extent", "samples"))
        at_raw = _number(doc["at"], f"{where}.at")
        if (
            isinstance(doc["extent"], str | bytes)
            or not isinstance(doc["extent"], Sequence)
            or len(doc["extent"]) != 2
        ):
            _fail(f"{where}.extent", "expected two [lo, hi] coordinate pairs")
        ext0 = _bounds_pair(doc["extent"][0], f"{where}.extent[0]")
        ext1 = _bounds_pair(doc["extent"][1], f"{where}.extent[1]")
        return cls(
            name=doc["name"],
            quantity=doc["quantity"],
            component=doc["component"],
            axis=doc["axis"],
            at=_scale_power10(at_raw, length_exp10),
            extent=(
                (_scale_power10(ext0[0], length_exp10), _scale_power10(ext0[1], length_exp10)),
                (_scale_power10(ext1[0], length_exp10), _scale_power10(ext1[1], length_exp10)),
            ),
            samples=doc["samples"],
        )


@dataclass(frozen=True)
class AssemblyRegion:
    """One named material or current-carrying region in an axis-aligned 3D assembly."""

    name: str
    role: str
    boxes: tuple[Box, ...]
    material: str | None = None
    current_density: tuple[float, float, float] | None = None
    element_size: float | tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        from .materials import load_library

        name = _text(self.name, "assembly.region.name")
        object.__setattr__(self, "name", name)
        if self.role not in ASSEMBLY_ROLES:
            _fail(
                f"assembly.region({name}).role",
                f"expected one of {list(ASSEMBLY_ROLES)}, got {self.role!r}",
            )
        if isinstance(self.boxes, str | bytes) or not isinstance(self.boxes, Sequence):
            _fail(f"assembly.region({name}).boxes", "expected a list of boxes")
        boxes = tuple(
            _box_coords(box, f"assembly.region({name}).boxes[{idx}]")
            for idx, box in enumerate(self.boxes)
        )
        if not boxes:
            _fail(f"assembly.region({name}).boxes", "at least one box is required")
        for idx_a in range(len(boxes)):
            for idx_b in range(idx_a + 1, len(boxes)):
                if _boxes_overlap_positive_volume(boxes[idx_a], boxes[idx_b]):
                    _fail(
                        f"assembly.region({name}).boxes",
                        f"boxes[{idx_a}] and boxes[{idx_b}] share a positive intersection volume",
                    )
        object.__setattr__(self, "boxes", boxes)

        if self.role == "steel":
            if self.material is None:
                _fail(f"assembly.region({name}).material", "required when role is 'steel'")
            material = _text(self.material, f"assembly.region({name}).material")
            try:
                load_library().get(material)
            except ValueError as exc:
                _fail(f"assembly.region({name}).material", str(exc))
            object.__setattr__(self, "material", material)
            if self.current_density is not None:
                _fail(
                    f"assembly.region({name}).current_density",
                    "forbidden when role is 'steel'",
                )
        elif self.role == "coil":
            if self.current_density is None:
                _fail(f"assembly.region({name}).current_density", "required when role is 'coil'")
            object.__setattr__(
                self,
                "current_density",
                _triple(self.current_density, f"assembly.region({name}).current_density"),
            )
            if self.material is not None:
                _fail(f"assembly.region({name}).material", "forbidden when role is 'coil'")
        else:  # air
            if self.material is not None:
                _fail(f"assembly.region({name}).material", "forbidden when role is 'air'")
            if self.current_density is not None:
                _fail(
                    f"assembly.region({name}).current_density",
                    "forbidden when role is 'air'",
                )

        if self.element_size is not None:
            object.__setattr__(
                self,
                "element_size",
                _parse_region_element_size(
                    self.element_size, f"assembly.region({name}).element_size"
                ),
            )

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "role": self.role,
            "boxes": [[_scale_power10(coord, length_exp10) for coord in box] for box in self.boxes],
        }
        if self.material is not None:
            payload["material"] = self.material
        if self.current_density is not None:
            payload["current_density"] = list(self.current_density)
        if self.element_size is not None:
            es = (
                (float(self.element_size), float(self.element_size), float(self.element_size))
                if isinstance(self.element_size, int | float)
                else self.element_size
            )
            payload["element_size"] = list(_scale_triple(es, length_exp10))
        return _sorted(payload)

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "assembly.region",
        *,
        length_exp10: int = 0,
    ) -> AssemblyRegion:
        doc = _mapping(data, where)
        _keys(
            doc,
            where,
            ("name", "role", "boxes"),
            ("material", "current_density", "element_size"),
        )
        raw_boxes = doc["boxes"]
        if isinstance(raw_boxes, str | bytes) or not isinstance(raw_boxes, Sequence):
            _fail(f"{where}.boxes", "expected a list of boxes")
        scaled_boxes: list[Box] = []
        for idx, raw_box in enumerate(raw_boxes):
            box = _box_coords(raw_box, f"{where}.boxes[{idx}]")
            scaled_boxes.append(
                (
                    _scale_power10(box[0], length_exp10),
                    _scale_power10(box[1], length_exp10),
                    _scale_power10(box[2], length_exp10),
                    _scale_power10(box[3], length_exp10),
                    _scale_power10(box[4], length_exp10),
                    _scale_power10(box[5], length_exp10),
                )
            )
        raw_es = doc.get("element_size")
        element_size = (
            None
            if raw_es is None
            else _scale_triple(
                _parse_region_element_size(raw_es, f"{where}.element_size"),
                length_exp10,
            )
        )
        return cls(
            name=doc["name"],
            role=doc["role"],
            boxes=tuple(scaled_boxes),
            material=doc.get("material"),
            current_density=doc.get("current_density"),
            element_size=element_size,
        )


@dataclass(frozen=True)
class AssemblySpec:
    """Axis-aligned 3D multi-body assembly enclosed in an outer air box."""

    regions: tuple[AssemblyRegion, ...]
    outer_box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    element_size: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.regions, str | bytes) or not isinstance(self.regions, Sequence):
            _fail("assembly.regions", "expected a list of AssemblyRegion")
        regions = tuple(self.regions)
        if not regions:
            _fail("assembly.regions", "at least one region is required")
        seen_names: set[str] = set()
        for idx, region in enumerate(regions):
            if not isinstance(region, AssemblyRegion):
                _fail(
                    f"assembly.regions[{idx}]",
                    f"expected AssemblyRegion, got {type(region).__name__}",
                )
            if region.name in seen_names:
                _fail("assembly.regions", f"duplicate region name {region.name!r}")
            seen_names.add(region.name)
        object.__setattr__(self, "regions", regions)

        if (
            isinstance(self.outer_box, str | bytes)
            or not isinstance(self.outer_box, Sequence)
            or len(self.outer_box) != 3
        ):
            _fail("assembly.outer_box", "expected three [lo, hi] axis bounds")
        outer = (
            _bounds_pair(self.outer_box[0], "assembly.outer_box[0]"),
            _bounds_pair(self.outer_box[1], "assembly.outer_box[1]"),
            _bounds_pair(self.outer_box[2], "assembly.outer_box[2]"),
        )
        object.__setattr__(self, "outer_box", outer)

        (ox0, ox1), (oy0, oy1), (oz0, oz1) = outer
        all_boxes: list[tuple[str, int, Box]] = []
        for region in regions:
            for b_idx, box in enumerate(region.boxes):
                x0, x1, y0, y1, z0, z1 = box
                if not (x0 > ox0 and x1 < ox1 and y0 > oy0 and y1 < oy1 and z0 > oz0 and z1 < oz1):
                    _fail(
                        f"assembly.region({region.name}).boxes[{b_idx}]",
                        f"box {box!r} must lie strictly inside outer_box {outer!r}",
                    )
                all_boxes.append((region.name, b_idx, box))

        for i in range(len(all_boxes)):
            name_a, idx_a, box_a = all_boxes[i]
            for j in range(i + 1, len(all_boxes)):
                name_b, idx_b, box_b = all_boxes[j]
                if _boxes_overlap_positive_volume(box_a, box_b):
                    _fail(
                        "assembly.regions",
                        f"region {name_a!r} boxes[{idx_a}] and region {name_b!r} boxes[{idx_b}] "
                        "share a positive intersection volume",
                    )

        if self.element_size is not None:
            object.__setattr__(
                self,
                "element_size",
                _positive_finite_size(self.element_size, "assembly.element_size"),
            )

    def to_dict(self, *, length_exp10: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "regions": [region.to_dict(length_exp10=length_exp10) for region in self.regions],
            "outer_box": [
                [
                    _scale_power10(pair[0], length_exp10),
                    _scale_power10(pair[1], length_exp10),
                ]
                for pair in self.outer_box
            ],
        }
        if self.element_size is not None:
            payload["element_size"] = _scale_power10(self.element_size, length_exp10)
        return _sorted(payload)

    @classmethod
    def from_dict(
        cls,
        data: Any,
        where: str = "case.assembly",
        *,
        length_exp10: int = 0,
    ) -> AssemblySpec:
        doc = _mapping(data, where)
        _keys(doc, where, ("regions", "outer_box"), ("element_size",))
        raw_regions = doc["regions"]
        if isinstance(raw_regions, str | bytes) or not isinstance(raw_regions, Sequence):
            _fail(f"{where}.regions", "expected a list of regions")
        regions = tuple(
            AssemblyRegion.from_dict(item, f"{where}.regions[{idx}]", length_exp10=length_exp10)
            for idx, item in enumerate(raw_regions)
        )
        raw_outer = doc["outer_box"]
        if (
            isinstance(raw_outer, str | bytes)
            or not isinstance(raw_outer, Sequence)
            or len(raw_outer) != 3
        ):
            _fail(f"{where}.outer_box", "expected three [lo, hi] axis bounds")
        ox = _bounds_pair(raw_outer[0], f"{where}.outer_box[0]")
        oy = _bounds_pair(raw_outer[1], f"{where}.outer_box[1]")
        oz = _bounds_pair(raw_outer[2], f"{where}.outer_box[2]")
        outer = (
            (_scale_power10(ox[0], length_exp10), _scale_power10(ox[1], length_exp10)),
            (_scale_power10(oy[0], length_exp10), _scale_power10(oy[1], length_exp10)),
            (_scale_power10(oz[0], length_exp10), _scale_power10(oz[1], length_exp10)),
        )
        raw_es = doc.get("element_size")
        element_size = (
            None
            if raw_es is None
            else _scale_power10(
                _positive_finite_size(raw_es, f"{where}.element_size"), length_exp10
            )
        )
        return cls(regions=regions, outer_box=outer, element_size=element_size)


@dataclass(frozen=True)
class Case:
    """A complete, reproducible benchmark or user case.

    ``tolerance`` is the case gate. It is derived from the expected values and may not be
    stated looser than the tightest one: a case cannot widen a research-owned tolerance to
    make itself pass.
    """

    name: str
    description: str
    sources: tuple[str, ...]
    components: tuple[Component, ...]
    probes: tuple[Probe, ...]
    expected: tuple[ExpectedValue, ...]
    tolerance: float | None = None
    manifest: Manifest | None = None
    temperature_c: float | None = None
    mesh: MeshSpec | None = None
    units: UnitSpec = field(default_factory=UnitSpec)
    frame: FrameSpec = field(default_factory=FrameSpec)
    assembly: AssemblySpec | None = None
    averages: tuple[SurfaceAverage, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _text(self.name, "case.name"))
        object.__setattr__(self, "description", _text(self.description, "case.description"))

        if not isinstance(self.units, UnitSpec):
            _fail("case.units", f"expected UnitSpec, got {type(self.units).__name__}")
        if not isinstance(self.frame, FrameSpec):
            _fail("case.frame", f"expected FrameSpec, got {type(self.frame).__name__}")
        if self.assembly is not None and not isinstance(self.assembly, AssemblySpec):
            _fail(
                "case.assembly",
                f"expected AssemblySpec or None, got {type(self.assembly).__name__}",
            )

        if isinstance(self.sources, str) or not isinstance(self.sources, Sequence):
            _fail("case.sources", "expected a list of strings")
        sources = tuple(_text(item, f"case.sources[{i}]") for i, item in enumerate(self.sources))
        if not sources:
            _fail("case.sources", "at least one provenance string is required")
        object.__setattr__(self, "sources", sources)

        for field_name in ("components", "probes", "expected", "averages"):
            if isinstance(getattr(self, field_name), str | bytes) or not isinstance(
                getattr(self, field_name), Sequence
            ):
                _fail(f"case.{field_name}", "expected a list")
        components = tuple(self.components)
        probes = tuple(self.probes)
        expected = tuple(self.expected)
        averages = tuple(self.averages)
        if self.assembly is None and not components:
            _fail("case.components", "at least one source is required")
        if self.assembly is not None and components:
            _fail("case.components", "must be empty when case.assembly is set")
        if not probes:
            _fail("case.probes", "at least one probe is required")
        if not expected:
            _fail("case.expected", "at least one expected value is required")
        for component in components:
            if not isinstance(component, Magnet | Coil | Dipole | Permeable | UniformField):
                _fail("case.components", f"unsupported component {type(component).__name__}")
        if sum(isinstance(component, UniformField) for component in components) > 1:
            _fail("case.components", "at most one uniform_field component is allowed")
        for probe in probes:
            if not isinstance(probe, Probe):
                _fail("case.probes", f"unsupported probe {type(probe).__name__}")
        avg_names: set[str] = set()
        for avg in averages:
            if not isinstance(avg, SurfaceAverage):
                _fail("case.averages", f"unsupported average {type(avg).__name__}")
            if avg.name in avg_names:
                _fail("case.averages", f"duplicate average name {avg.name!r}")
            avg_names.add(avg.name)
        for i, item in enumerate(expected):
            if not isinstance(item, ExpectedValue):
                _fail("case.expected", f"unsupported expected value {type(item).__name__}")
            _validate_expected_unit(item, i, self.units)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "probes", probes)
        object.__setattr__(self, "expected", expected)
        object.__setattr__(self, "averages", averages)

        tightest = min(item.tolerance for item in expected)
        if self.tolerance is None:
            object.__setattr__(self, "tolerance", tightest)
        else:
            stated = _number(self.tolerance, "case.tolerance")
            if stated != tightest:
                _fail(
                    "case.tolerance",
                    f"{stated!r} must equal the tightest expected-value tolerance {tightest!r}; "
                    "tolerances are research-owned and may not be widened",
                )
            object.__setattr__(self, "tolerance", stated)

        names = [component.name for component in components if component.name]
        if len(names) != len(set(names)):
            _fail("case.components", "component names must be unique within a case")

        if self.manifest is not None and not isinstance(self.manifest, Manifest):
            _fail(
                "case.manifest",
                f"expected Manifest or None, got {type(self.manifest).__name__}",
            )

        if self.temperature_c is not None:
            temp = _number(self.temperature_c, "case.temperature_c")
            if temp < -273.15:
                _fail(
                    "case.temperature_c",
                    f"must be >= -273.15 deg C (absolute zero), got {temp!r}",
                )
            object.__setattr__(self, "temperature_c", temp)

        if self.mesh is not None and not isinstance(self.mesh, MeshSpec):
            _fail("case.mesh", f"expected MeshSpec or None, got {type(self.mesh).__name__}")

    def _component_to_dict(
        self, component: Component, length_exp: int, field_exp: int
    ) -> dict[str, Any]:
        if isinstance(component, Magnet):
            return component.to_dict(length_exp10=-length_exp, field_exp10=-field_exp)
        if isinstance(component, Coil | Permeable | Dipole):
            return component.to_dict(length_exp10=-length_exp)
        return component.to_dict()

    def to_dict(self) -> dict[str, Any]:
        """Return the case as a JSON-ready dict with keys sorted at every level."""
        length_exp = SUPPORTED_LENGTH_UNITS[self.units.length]
        field_exp = SUPPORTED_FIELD_UNITS[self.units.field]
        force_exp = SUPPORTED_FORCE_UNITS[self.units.force]
        expected_out = []
        for i, item in enumerate(self.expected):
            kind = _validate_expected_unit(item, i, self.units)
            val_exp = -(field_exp if kind == "field" else force_exp)
            expected_out.append(item.to_dict(value_exp10=val_exp))
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "name": self.name,
            "description": self.description,
            "sources": list(self.sources),
            "tolerance": self.tolerance,
            "units": self.units.to_dict(),
            "frame": self.frame.to_dict(),
            "components": [
                self._component_to_dict(component, length_exp, field_exp)
                for component in self.components
            ],
            "probes": [probe.to_dict(length_exp10=-length_exp) for probe in self.probes],
            "expected": expected_out,
        }
        if self.manifest is not None:
            payload["manifest"] = self.manifest.to_dict()
        if self.mesh is not None:
            payload["mesh"] = self.mesh.to_dict(length_exp10=-length_exp)
        if self.temperature_c is not None and self.temperature_c != 20.0:
            payload["temperature_c"] = self.temperature_c
        if self.assembly is not None:
            payload["assembly"] = self.assembly.to_dict(length_exp10=-length_exp)
        if self.averages:
            payload["averages"] = [avg.to_dict(length_exp10=-length_exp) for avg in self.averages]
        return _sorted(payload)

    @classmethod
    def from_dict(cls, data: Any) -> Case:
        """Build a case from its JSON object; reject unknown keys and missing fields."""
        doc = _mapping(data, "case")
        if "schema" in doc:
            schema = _text(doc["schema"], "case.schema")
            if schema != SCHEMA:
                _fail("case.schema", f"expected {SCHEMA!r}, got {schema!r}")
        if "units" not in doc:
            _fail("case.units", "missing required field 'units'")
        if "frame" not in doc:
            _fail("case.frame", "missing required field 'frame'")
        _keys(
            doc,
            "case",
            (
                "schema",
                "name",
                "description",
                "sources",
                "components",
                "probes",
                "expected",
                "units",
                "frame",
            ),
            ("tolerance", "manifest", "temperature_c", "mesh", "assembly", "averages"),
        )
        units = UnitSpec.from_dict(doc["units"], "case.units")
        frame = FrameSpec.from_dict(doc["frame"], "case.frame")
        length_exp = SUPPORTED_LENGTH_UNITS[units.length]
        field_exp = SUPPORTED_FIELD_UNITS[units.field]
        force_exp = SUPPORTED_FORCE_UNITS[units.force]

        components = doc["components"]
        probes = doc["probes"]
        expected = doc["expected"]
        if not isinstance(components, Sequence) or isinstance(components, str | bytes):
            _fail("case.components", "expected a list")
        if not isinstance(probes, Sequence) or isinstance(probes, str | bytes):
            _fail("case.probes", "expected a list")
        if not isinstance(expected, Sequence) or isinstance(expected, str | bytes):
            _fail("case.expected", "expected a list")
        raw_manifest = doc.get("manifest")
        manifest: Manifest | None = None
        if raw_manifest is not None:
            try:
                manifest = Manifest.from_dict(raw_manifest)
            except ValueError as exc:
                _fail("case.manifest", str(exc))
            if (
                manifest.import_digest is not None
                and compute_import_digest(manifest) != manifest.import_digest
            ):
                _fail(
                    "case.manifest.import_digest",
                    "manifest does not match its import (edited after import)",
                )
        raw_mesh = doc.get("mesh")
        mesh: MeshSpec | None = None
        if raw_mesh is not None:
            mesh = MeshSpec.from_dict(raw_mesh, "case.mesh", length_exp10=length_exp)

        raw_assembly = doc.get("assembly")
        assembly: AssemblySpec | None = None
        if raw_assembly is not None:
            assembly = AssemblySpec.from_dict(
                raw_assembly, "case.assembly", length_exp10=length_exp
            )

        raw_averages = doc.get("averages")
        parsed_averages: list[SurfaceAverage] = []
        if raw_averages is not None:
            if isinstance(raw_averages, str | bytes) or not isinstance(raw_averages, Sequence):
                _fail("case.averages", "expected a list")
            for idx, item in enumerate(raw_averages):
                parsed_averages.append(
                    SurfaceAverage.from_dict(item, f"case.averages[{idx}]", length_exp10=length_exp)
                )

        parsed_expected: list[ExpectedValue] = []
        for i, item in enumerate(expected):
            raw_expected = ExpectedValue.from_dict(item, f"case.expected[{i}]")
            kind = _validate_expected_unit(raw_expected, i, units)
            val_exp = field_exp if kind == "field" else force_exp
            if val_exp != 0:
                raw_expected = ExpectedValue(
                    check=raw_expected.check,
                    quantity=raw_expected.quantity,
                    value=_scale_power10(raw_expected.value, val_exp),
                    unit=raw_expected.unit,
                    tolerance=raw_expected.tolerance,
                    source=raw_expected.source,
                )
            parsed_expected.append(raw_expected)

        return cls(
            name=doc["name"],
            description=doc["description"],
            sources=tuple(doc["sources"]),
            components=tuple(
                component_from_dict(
                    item,
                    f"case.components[{i}]",
                    length_exp10=length_exp,
                    field_exp10=field_exp,
                    length_unit=units.length,
                )
                for i, item in enumerate(components)
            ),
            probes=tuple(
                Probe.from_dict(item, f"case.probes[{i}]", length_exp10=length_exp)
                for i, item in enumerate(probes)
            ),
            expected=tuple(parsed_expected),
            tolerance=doc.get("tolerance"),
            manifest=manifest,
            temperature_c=doc.get("temperature_c"),
            mesh=mesh,
            units=units,
            frame=frame,
            assembly=assembly,
            averages=tuple(parsed_averages),
        )

    def to_json(self, indent: int = 2) -> str:
        """Serialise with sorted keys — the on-disk form is deterministic."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Case:
        """Parse a case from JSON text, failing loudly on anything unexpected."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:  # pragma: no cover - message shaping only
            raise CaseError(f"case: not valid JSON ({exc})") from exc
        return cls.from_dict(data)
