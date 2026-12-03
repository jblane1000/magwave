"""Appended-binary VTU parser for Elmer 3D nodal vector fields."""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def _read_appended_float64(
    raw: bytes,
    app_start: int,
    offset: int,
    n_points: int,
    n_comp: int,
    label: str,
) -> np.ndarray:
    pos = app_start + offset
    if pos < app_start or pos + 4 > len(raw):
        raise RuntimeError(f"VTU array {label!r} offset {offset} is out of bounds")
    nbytes = struct.unpack_from("<I", raw, pos)[0]
    expected_bytes = n_points * n_comp * 8
    if nbytes != expected_bytes:
        raise RuntimeError(
            f"VTU array {label!r} byte length {nbytes} does not match expected {expected_bytes}"
        )
    data_start = pos + 4
    data_end = data_start + nbytes
    if data_end > len(raw):
        raise RuntimeError(f"VTU array {label!r} payload extends past end of file")
    arr = np.frombuffer(raw, dtype="<f8", count=n_points * n_comp, offset=data_start).astype(
        np.float64, copy=True
    )
    if n_comp > 1:
        return arr.reshape((n_points, n_comp))
    return arr


def read_nodal_vectors(path: Path | str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read nodal coordinates and 3-component nodal vector arrays from an Elmer VTU file."""
    vtu_path = Path(path)
    raw = vtu_path.read_bytes()
    marker = raw.find(b"<AppendedData")
    if marker < 0:
        raise RuntimeError(f"VTU file {vtu_path} does not contain <AppendedData>")

    header_bytes = raw[:marker]
    if b"<!DOCTYPE" in header_bytes or b"<!ENTITY" in header_bytes:
        raise RuntimeError(f"VTU file {vtu_path} contains forbidden XML DTD/entity declarations")

    xml_text = header_bytes.decode("utf-8") + "</VTKFile>"
    # Local Elmer VTU XML header; DTD/entity declarations were rejected above.
    root = ET.fromstring(xml_text)  # noqa: S314

    underscore = raw.find(b"_", marker)
    if underscore < 0:
        raise RuntimeError(f"VTU file {vtu_path} has malformed <AppendedData> without '_' marker")
    app_start = underscore + 1

    piece = root.find(".//Piece")
    if piece is None:
        raise RuntimeError(f"VTU file {vtu_path} is missing <Piece>")
    n_points = int(piece.attrib["NumberOfPoints"])

    points_arrays = piece.findall("./Points/DataArray")
    if not points_arrays:
        raise RuntimeError(f"VTU file {vtu_path} is missing <Points><DataArray>")
    pts_da = points_arrays[0]
    if pts_da.attrib.get("format") != "appended" or pts_da.attrib.get("type") != "Float64":
        raise RuntimeError(
            f"VTU file {vtu_path} uses unsupported Points format={pts_da.attrib.get('format')!r}, "
            f"type={pts_da.attrib.get('type')!r}"
        )
    pts_comp = int(pts_da.attrib.get("NumberOfComponents", "3"))
    points = _read_appended_float64(
        raw, app_start, int(pts_da.attrib["offset"]), n_points, pts_comp, "Points"
    )

    found_names: list[str] = []
    vectors: dict[str, np.ndarray] = {}
    for da in piece.findall("./PointData/DataArray"):
        name = da.attrib.get("Name", "")
        found_names.append(name or "<unnamed>")
        if da.attrib.get("format") != "appended" or da.attrib.get("type") != "Float64":
            continue
        n_comp = int(da.attrib.get("NumberOfComponents", "1"))
        if n_comp != 3 or not name:
            continue
        vectors[name] = _read_appended_float64(
            raw, app_start, int(da.attrib["offset"]), n_points, 3, name
        )

    if "magnetic flux density" not in vectors:
        raise RuntimeError(
            f"VTU file {vtu_path} is missing 'magnetic flux density'; "
            f"found PointData arrays: {found_names}"
        )

    return points, vectors
