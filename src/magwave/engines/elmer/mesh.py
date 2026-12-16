"""Deterministic 3D all-hex Elmer mesh writers and exact probe-node lookup."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ...cases import AssemblyRegion

CANONICAL_HEX_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def _quad_shoelace_area(
    points_2d: Sequence[Sequence[float]], quad: tuple[int, int, int, int]
) -> float:
    area2 = 0.0
    for idx in range(4):
        p0 = points_2d[quad[idx]]
        p1 = points_2d[quad[(idx + 1) % 4]]
        area2 += p0[0] * p1[1] - p1[0] * p0[1]
    return 0.5 * area2


def _assert_canonical_boundary(
    elements: Sequence[tuple[int, ...]],
    boundary: Sequence[tuple[int, int, int, int, int, int]],
) -> None:
    prev_bid = -1
    seen_bids: set[int] = set()
    for bid, parent, n1, n2, n3, n4 in boundary:
        if bid != prev_bid:
            if bid < prev_bid or bid in seen_bids:
                raise RuntimeError(f"boundary id {bid} is not in contiguous ascending blocks")
            seen_bids.add(bid)
            prev_bid = bid
        if parent < 1 or parent > len(elements):
            raise RuntimeError(
                f"boundary parent element {parent} is out of range 1..{len(elements)}"
            )
        hex_nodes = elements[parent - 1]
        face = (n1, n2, n3, n4)
        valid_faces = {
            (hex_nodes[a], hex_nodes[b], hex_nodes[c], hex_nodes[d])
            for a, b, c, d in CANONICAL_HEX_FACES
        }
        if face not in valid_faces:
            raise RuntimeError(
                f"boundary face {face} on bid={bid}, parent={parent} is not a canonical face "
                f"of parent hex {hex_nodes}"
            )


def _merge_axis_coords(
    base: Sequence[float],
    extras: Sequence[float],
    *,
    low: float,
    high: float,
    min_gap: float,
    tol: float = 1e-12,
) -> list[float]:
    clean_extras: list[float] = []
    for val in sorted(float(v) for v in extras):
        if val <= low + tol or val >= high - tol:
            continue
        if not clean_extras or abs(val - clean_extras[-1]) > tol:
            clean_extras.append(val)

    merged: list[float] = [float(low), float(high), *clean_extras]
    for val in base:
        fval = float(val)
        if fval <= low + tol or fval >= high - tol:
            continue
        if any(abs(fval - ext) < min_gap for ext in clean_extras):
            continue
        if abs(fval - low) < min_gap or abs(high - fval) < min_gap:
            continue
        merged.append(fval)

    merged.sort()
    deduped: list[float] = []
    for val in merged:
        if not deduped or abs(val - deduped[-1]) > tol:
            deduped.append(val)
    return deduped


def write_box_mesh(
    directory: Path | str,
    half_extent: float | tuple[float, float, float],
    divisions: int | tuple[int, int, int],
    *,
    extra_coords: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
) -> dict[str, int]:
    """Write a structured all-hex box Elmer mesh with 6 boundary groups (1..6) and 1 body."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    if isinstance(half_extent, int | float):
        lx = ly = lz = float(half_extent)
    else:
        lx, ly, lz = (float(half_extent[0]), float(half_extent[1]), float(half_extent[2]))
    if min(lx, ly, lz) <= 0.0:
        raise ValueError(f"box half_extent must be positive, got {half_extent!r}")

    if isinstance(divisions, int):
        nx_base = ny_base = nz_base = int(divisions)
    else:
        nx_base, ny_base, nz_base = (int(divisions[0]), int(divisions[1]), int(divisions[2]))
    if min(nx_base, ny_base, nz_base) < 1:
        raise ValueError(f"box divisions must be >= 1, got {divisions!r}")

    def linspace(bound: float, count: int) -> list[float]:
        return [-bound + 2.0 * bound * idx / count for idx in range(count + 1)]

    gx = linspace(lx, nx_base)
    gy = linspace(ly, ny_base)
    gz = linspace(lz, nz_base)
    if extra_coords is not None:
        gx = _merge_axis_coords(
            gx, extra_coords[0], low=-lx, high=lx, min_gap=0.1 * (2.0 * lx / nx_base)
        )
        gy = _merge_axis_coords(
            gy, extra_coords[1], low=-ly, high=ly, min_gap=0.1 * (2.0 * ly / ny_base)
        )
        gz = _merge_axis_coords(
            gz, extra_coords[2], low=-lz, high=lz, min_gap=0.1 * (2.0 * lz / nz_base)
        )

    nx = len(gx) - 1
    ny = len(gy) - 1
    nz = len(gz) - 1

    def nid(i: int, j: int, k: int) -> int:
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k + 1

    def element_id(i: int, j: int, k: int) -> int:
        return i * ny * nz + j * nz + k + 1

    nodes: list[tuple[int, float, float, float]] = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                nodes.append((nid(i, j, k), gx[i], gy[j], gz[k]))

    elements: list[tuple[int, ...]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                elements.append(
                    (
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    )
                )

    boundary: list[tuple[int, int, int, int, int, int]] = []
    # Face id 1: z-min, 2: z-max, 3: x-min, 4: x-max, 5: y-min, 6: y-max.
    for i in range(nx):
        for j in range(ny):
            boundary.append(
                (
                    1,
                    element_id(i, j, 0),
                    nid(i, j, 0),
                    nid(i + 1, j, 0),
                    nid(i + 1, j + 1, 0),
                    nid(i, j + 1, 0),
                )
            )
    for i in range(nx):
        for j in range(ny):
            boundary.append(
                (
                    2,
                    element_id(i, j, nz - 1),
                    nid(i, j, nz),
                    nid(i + 1, j, nz),
                    nid(i + 1, j + 1, nz),
                    nid(i, j + 1, nz),
                )
            )
    for j in range(ny):
        for k in range(nz):
            boundary.append(
                (
                    3,
                    element_id(0, j, k),
                    nid(0, j + 1, k),
                    nid(0, j, k),
                    nid(0, j, k + 1),
                    nid(0, j + 1, k + 1),
                )
            )
    for j in range(ny):
        for k in range(nz):
            boundary.append(
                (
                    4,
                    element_id(nx - 1, j, k),
                    nid(nx, j + 1, k),
                    nid(nx, j + 1, k + 1),
                    nid(nx, j, k + 1),
                    nid(nx, j, k),
                )
            )
    for i in range(nx):
        for k in range(nz):
            boundary.append(
                (
                    5,
                    element_id(i, 0, k),
                    nid(i, 0, k),
                    nid(i + 1, 0, k),
                    nid(i + 1, 0, k + 1),
                    nid(i, 0, k + 1),
                )
            )
    for i in range(nx):
        for k in range(nz):
            boundary.append(
                (
                    6,
                    element_id(i, ny - 1, k),
                    nid(i + 1, ny, k),
                    nid(i, ny, k),
                    nid(i, ny, k + 1),
                    nid(i + 1, ny, k + 1),
                )
            )

    # Fix face 4 (x-max) to exact local (1, 2, 6, 5) order.
    fixed_boundary: list[tuple[int, int, int, int, int, int]] = []
    for entry in boundary:
        if entry[0] == 4:
            bid, parent, n_ul, n_ur, n_lr, n_ll = entry
            fixed_boundary.append((bid, parent, n_ll, n_ul, n_ur, n_lr))
        else:
            fixed_boundary.append(entry)
    boundary = fixed_boundary

    _assert_canonical_boundary(elements, boundary)

    (out / "mesh.header").write_text(
        f"{len(nodes)} {len(elements)} {len(boundary)} \n"
        f"2 \n404 {len(boundary)} \n808 {len(elements)} \n",
        encoding="utf-8",
    )
    (out / "mesh.nodes").write_text(
        "".join(f"{idx} -1 {x!r} {y!r} {z!r}\n" for idx, x, y, z in nodes),
        encoding="utf-8",
    )
    (out / "mesh.elements").write_text(
        "".join(
            f"{eid} 1 808 " + " ".join(str(v) for v in elem) + "\n"
            for eid, elem in enumerate(elements, start=1)
        ),
        encoding="utf-8",
    )
    (out / "mesh.boundary").write_text(
        "".join(
            f"{bid} 1 {parent} 0 404 {n1} {n2} {n3} {n4}\n"
            for bid, parent, n1, n2, n3, n4 in boundary
        ),
        encoding="utf-8",
    )
    return {"nodes": len(nodes), "elements": len(elements), "boundary": len(boundary)}


def write_ogrid_mesh(
    directory: Path | str,
    *,
    loop_radius: float,
    wire_half_thickness: float,
    core_half: float,
    n_side: int,
    radial_nodes: Sequence[float],
    axial_nodes: Sequence[float],
    body_ids: tuple[int, int] = (1, 2),
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, int]:
    """Write an all-hex 3D O-grid Elmer mesh with square core, transition, and polar bands."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    if n_side < 2:
        raise ValueError(f"n_side must be >= 2, got {n_side}")
    if core_half <= 0.0:
        raise ValueError(f"core_half must be > 0, got {core_half}")
    if loop_radius <= 0.0 or wire_half_thickness <= 0.0 or wire_half_thickness >= loop_radius:
        raise ValueError(
            f"invalid loop_radius={loop_radius}, wire_half_thickness={wire_half_thickness}"
        )

    r_list = [float(r) for r in radial_nodes]
    z_list = [float(z) for z in axial_nodes]
    if len(r_list) < 2 or any(r1 <= r0 for r0, r1 in zip(r_list, r_list[1:], strict=False)):
        raise ValueError("radial_nodes must have at least 2 strictly increasing entries")
    if len(z_list) < 2 or any(z1 <= z0 for z0, z1 in zip(z_list, z_list[1:], strict=False)):
        raise ValueError("axial_nodes must have at least 2 strictly increasing entries")

    r_first = r_list[0]
    min_clearance = core_half * math.sqrt(2.0) * 1.001
    if r_first <= min_clearance:
        raise RuntimeError(
            f"first radial level {r_first!r} must clear the square corner "
            f"({min_clearance!r}) by at least 0.1%"
        )

    air_body_id, ring_body_id = int(body_ids[0]), int(body_ids[1])
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    n_core = n_side
    n_ang = 4 * n_side
    c = float(core_half)

    def side_point(k_side: int, t: float) -> tuple[float, float]:
        if k_side == 0:  # right: x=+c, y: -c -> +c
            return (c, -c + 2.0 * c * t)
        if k_side == 1:  # top: y=+c, x: +c -> -c
            return (c - 2.0 * c * t, c)
        if k_side == 2:  # left: x=-c, y: +c -> -c
            return (-c, c - 2.0 * c * t)
        return (-c + 2.0 * c * t, -c)  # bottom: y=-c, x: -c -> +c

    def angle_of(pt: tuple[float, float]) -> float:
        ang = math.atan2(pt[1], pt[0])
        return ang + 2.0 * math.pi if ang < 0.0 else ang

    def arc_point(theta: float, radius: float) -> tuple[float, float]:
        return (radius * math.cos(theta), radius * math.sin(theta))

    node2d: list[tuple[float, float]] = []

    def add_pt(pt: tuple[float, float]) -> int:
        node2d.append((float(pt[0]), float(pt[1])))
        return len(node2d) - 1

    # Core square grid: (n_core + 1)^2 nodes in [-c, c]^2.
    xs = [-c + 2.0 * c * idx / n_core for idx in range(n_core + 1)]
    core_id: dict[tuple[int, int], int] = {}
    for i, x_val in enumerate(xs):
        for j, y_val in enumerate(xs):
            core_id[(i, j)] = add_pt((x_val, y_val))

    theta0 = angle_of(side_point(0, 0.0))
    thetas = [theta0 + 2.0 * math.pi * m / n_ang for m in range(n_ang)]

    # Transition level 0 reuses exact square boundary nodes; level n_trans lands on r_first.
    side_of: list[tuple[int, float]] = [(m // n_side, (m % n_side) / n_side) for m in range(n_ang)]
    trans_ids: list[list[int]] = [[]]
    for side, rel in side_of:
        idx = min(round(rel * n_core), n_core - 1)
        if side == 0:
            key = (n_core, idx)
        elif side == 1:
            key = (n_core - idx, n_core)
        elif side == 2:
            key = (0, n_core - idx)
        else:
            key = (idx, 0)
        trans_ids[0].append(core_id[key])

    n_trans = 2
    for v in range(1, n_trans + 1):
        frac = v / n_trans
        row: list[int] = []
        for m in range(n_ang):
            side, rel = side_of[m]
            bx, by = side_point(side, rel)
            ax, ay = arc_point(thetas[m], r_first)
            row.append(add_pt((bx + frac * (ax - bx), by + frac * (ay - by))))
        trans_ids.append(row)

    # Radial circles exclude r_list[0] because trans_ids[-1] already sits on r_first.
    ring_level_ids: list[list[int]] = []
    for radius in r_list[1:]:
        ring_level_ids.append([add_pt(arc_point(thetas[m], radius)) for m in range(n_ang)])

    quads: list[tuple[int, int, int, int]] = []
    quad_r_mid: list[float] = []

    for i in range(n_core):
        for j in range(n_core):
            quads.append(
                (
                    core_id[(i, j)],
                    core_id[(i + 1, j)],
                    core_id[(i + 1, j + 1)],
                    core_id[(i, j + 1)],
                )
            )
            quad_r_mid.append(0.0)

    for v in range(n_trans):
        for m in range(n_ang):
            m2 = (m + 1) % n_ang
            quads.append(
                (trans_ids[v][m], trans_ids[v + 1][m], trans_ids[v + 1][m2], trans_ids[v][m2])
            )
            quad_r_mid.append(0.0)

    levels = [trans_ids[-1], *ring_level_ids]
    for level_idx in range(len(levels) - 1):
        r_mid = 0.5 * (r_list[level_idx] + r_list[level_idx + 1])
        for m in range(n_ang):
            m2 = (m + 1) % n_ang
            quads.append(
                (
                    levels[level_idx][m],
                    levels[level_idx + 1][m],
                    levels[level_idx + 1][m2],
                    levels[level_idx][m2],
                )
            )
            quad_r_mid.append(r_mid)

    for q_idx, quad in enumerate(quads):
        if len(set(quad)) != 4:
            raise RuntimeError(f"degenerate 2D quad #{q_idx}: duplicate node indices {quad}")
        area = _quad_shoelace_area(node2d, quad)
        if area <= 0.0:
            raise RuntimeError(f"2D quad #{q_idx} has non-positive shoelace area {area!r}")

    n2 = len(node2d)
    nz = len(z_list) - 1
    node3d: list[tuple[float, float, float]] = []
    for z_val in z_list:
        for px, py in node2d:
            node3d.append((px + cx, py + cy, z_val))

    def nid(k: int, q: int) -> int:
        return k * n2 + q + 1

    hexes: list[tuple[int, ...]] = []
    body_of: list[int] = []
    r_inner_wire = loop_radius - wire_half_thickness
    r_outer_wire = loop_radius + wire_half_thickness
    for k in range(nz):
        zc = 0.5 * (z_list[k] + z_list[k + 1])
        in_z_wire = abs(zc - cz) < wire_half_thickness
        for (a0, a1, a2, a3), r_mid in zip(quads, quad_r_mid, strict=True):
            is_ring = in_z_wire and (r_inner_wire < r_mid < r_outer_wire)
            hexes.append(
                (
                    nid(k, a0),
                    nid(k, a1),
                    nid(k, a2),
                    nid(k, a3),
                    nid(k + 1, a0),
                    nid(k + 1, a1),
                    nid(k + 1, a2),
                    nid(k + 1, a3),
                )
            )
            body_of.append(ring_body_id if is_ring else air_body_id)

    ring_count = sum(1 for body in body_of if body == ring_body_id)
    if ring_count == 0:
        raise RuntimeError(
            "O-grid mesh produced zero conductor elements; ensure radial_nodes and axial_nodes "
            "bracket the loop cross-section"
        )

    # Boundary faces in contiguous id order: 1 = outer cylinder, 2 = z-min, 3 = z-max.
    boundary: list[tuple[int, int, int, int, int, int]] = []
    last_band_start = len(quads) - n_ang
    for m in range(n_ang):
        _, a1, a2, _ = quads[last_band_start + m]
        for k in range(nz):
            parent = k * len(quads) + last_band_start + m + 1
            boundary.append((1, parent, nid(k, a1), nid(k, a2), nid(k + 1, a2), nid(k + 1, a1)))
    for q_idx, (a0, a1, a2, a3) in enumerate(quads):
        boundary.append((2, q_idx + 1, nid(0, a0), nid(0, a1), nid(0, a2), nid(0, a3)))
    for q_idx, (a0, a1, a2, a3) in enumerate(quads):
        parent = (nz - 1) * len(quads) + q_idx + 1
        boundary.append((3, parent, nid(nz, a0), nid(nz, a1), nid(nz, a2), nid(nz, a3)))

    _assert_canonical_boundary(hexes, boundary)

    (out / "mesh.header").write_text(
        f"{len(node3d)} {len(hexes)} {len(boundary)} \n"
        f"2 \n404 {len(boundary)} \n808 {len(hexes)} \n",
        encoding="utf-8",
    )
    (out / "mesh.nodes").write_text(
        "".join(f"{idx} -1 {x!r} {y!r} {z!r}\n" for idx, (x, y, z) in enumerate(node3d, start=1)),
        encoding="utf-8",
    )
    (out / "mesh.elements").write_text(
        "".join(
            f"{eid} {body} 808 " + " ".join(str(v) for v in hx) + "\n"
            for eid, (hx, body) in enumerate(zip(hexes, body_of, strict=True), start=1)
        ),
        encoding="utf-8",
    )
    (out / "mesh.boundary").write_text(
        "".join(
            f"{bid} 1 {parent} 0 404 {n1} {n2} {n3} {n4}\n"
            for bid, parent, n1, n2, n3, n4 in boundary
        ),
        encoding="utf-8",
    )
    return {
        "nodes": len(node3d),
        "elements": len(hexes),
        "boundary": len(boundary),
        "ring_elements": ring_count,
    }


def _tet_volume(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> float:
    ab0, ab1, ab2 = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    ac0, ac1, ac2 = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    ad0, ad1, ad2 = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
    cx = ab1 * ac2 - ab2 * ac1
    cy = ab2 * ac0 - ab0 * ac2
    cz = ab0 * ac1 - ab1 * ac0
    return (cx * ad0 + cy * ad1 + cz * ad2) / 6.0


_HEX_TETS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 5, 1, 6),
    (0, 4, 5, 6),
    (0, 7, 4, 6),
    (0, 3, 7, 6),
)


def _hex_volume(
    coords: Sequence[tuple[float, float, float]],
    hex_nodes: tuple[int, ...],
) -> float:
    pts = [coords[nid - 1] for nid in hex_nodes]
    return sum(_tet_volume(pts[a], pts[b], pts[c], pts[d]) for a, b, c, d in _HEX_TETS)


def _merge_sphere_outer_levels(
    base_f: Sequence[float],
    req_f: Sequence[float],
    *,
    tol: float = 1e-12,
) -> list[float]:
    clean_req: list[float] = []
    for val in sorted(req_f):
        if not clean_req or abs(val - clean_req[-1]) > tol:
            clean_req.append(val)

    merged: list[float] = [1.0, *clean_req]
    for idx, val in enumerate(base_f[:-1]):
        prev_v = 0.0 if idx == 0 else base_f[idx - 1]
        next_v = base_f[idx + 1]
        gap = 0.25 * min(val - prev_v, next_v - val)
        if any(abs(val - req) < gap for req in clean_req):
            continue
        merged.append(val)

    merged.sort()
    deduped: list[float] = []
    for val in merged:
        if not deduped or abs(val - deduped[-1]) > tol:
            deduped.append(val)
    return deduped


def write_sphere_box_mesh(
    directory: Path | str,
    *,
    sphere_radius: float,
    box_half: float,
    n_face: int,
    shell_layers: int,
    outer_layers: int,
    axis_probe_radii: Sequence[float] = (),
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    body_ids: tuple[int, int] = (1, 2),
    inner_box_half: float | None = None,
) -> dict[str, int]:
    """Write a conforming body-fitted cubed-sphere all-hex Elmer mesh inside a box."""
    if (
        isinstance(sphere_radius, bool)
        or not isinstance(sphere_radius, int | float)
        or not math.isfinite(float(sphere_radius))
        or float(sphere_radius) <= 0.0
    ):
        raise ValueError(f"sphere_radius must be finite and > 0, got {sphere_radius!r}")
    r_sphere = float(sphere_radius)

    if (
        isinstance(box_half, bool)
        or not isinstance(box_half, int | float)
        or not math.isfinite(float(box_half))
        or float(box_half) <= r_sphere
    ):
        raise ValueError(
            f"box_half must be finite and > sphere_radius ({r_sphere!r}), got {box_half!r}"
        )
    l_box = float(box_half)

    if isinstance(n_face, bool) or not isinstance(n_face, int) or n_face < 4 or n_face % 4 != 0:
        raise ValueError(f"n_face must be an integer >= 4 divisible by 4, got {n_face!r}")
    if isinstance(shell_layers, bool) or not isinstance(shell_layers, int) or shell_layers < 1:
        raise ValueError(f"shell_layers must be an integer >= 1, got {shell_layers!r}")
    if isinstance(outer_layers, bool) or not isinstance(outer_layers, int) or outer_layers < 1:
        raise ValueError(f"outer_layers must be an integer >= 1, got {outer_layers!r}")

    if inner_box_half is not None:
        if (
            isinstance(inner_box_half, bool)
            or not isinstance(inner_box_half, int | float)
            or not math.isfinite(float(inner_box_half))
            or float(inner_box_half) <= r_sphere
            or float(inner_box_half) > l_box
        ):
            raise ValueError(
                f"inner_box_half must satisfy sphere_radius < inner_box_half <= box_half, "
                f"got {inner_box_half!r}"
            )
        ref_half = float(inner_box_half)
    else:
        ref_half = l_box

    req_f: list[float] = []
    for rho in axis_probe_radii:
        if (
            isinstance(rho, bool)
            or not isinstance(rho, int | float)
            or not math.isfinite(float(rho))
            or not (r_sphere < float(rho) < ref_half)
        ):
            raise ValueError(
                f"axis_probe_radii entries must satisfy sphere_radius < rho < {ref_half!r}, "
                f"got {rho!r}"
            )
        req_f.append((float(rho) - r_sphere) / (ref_half - r_sphere))

    q_ratio = 1.35 if inner_box_half is not None else 1.4
    denom = q_ratio**outer_layers - 1.0
    base_f = [(q_ratio**m - 1.0) / denom for m in range(1, outer_layers + 1)]
    f_levels = _merge_sphere_outer_levels(base_f, req_f)

    outer_scales: list[float] = []
    if inner_box_half is not None and l_box > ref_half * (1.0 + 1e-12):
        ratio = l_box / ref_half
        n_ext = max(2, round(math.log(ratio) / math.log(1.4)))
        outer_scales = [ratio ** (m / n_ext) for m in range(1, n_ext)] + [ratio]

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    air_body_id, sphere_body_id = int(body_ids[0]), int(body_ids[1])
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    a_half = r_sphere / math.sqrt(3.0)
    xs = [(-1.0 + 2.0 * idx / n_face) * a_half for idx in range(n_face + 1)]
    box_scale = ref_half / a_half

    node_map: dict[tuple[Any, ...], int] = {}
    local_coords: list[tuple[float, float, float]] = []

    def get_node(key: tuple[Any, ...], pos: tuple[float, float, float]) -> int:
        nid = node_map.get(key)
        if nid is None:
            local_coords.append(pos)
            nid = len(local_coords)
            node_map[key] = nid
        return nid

    for i in range(n_face + 1):
        for j in range(n_face + 1):
            for k in range(n_face + 1):
                get_node(("cube", i, j, k), (xs[i], xs[j], xs[k]))

    elements: list[tuple[int, ...]] = []
    body_of: list[int] = []
    for i in range(n_face):
        for j in range(n_face):
            for k in range(n_face):
                elements.append(
                    (
                        node_map[("cube", i, j, k)],
                        node_map[("cube", i + 1, j, k)],
                        node_map[("cube", i + 1, j + 1, k)],
                        node_map[("cube", i, j + 1, k)],
                        node_map[("cube", i, j, k + 1)],
                        node_map[("cube", i + 1, j, k + 1)],
                        node_map[("cube", i + 1, j + 1, k + 1)],
                        node_map[("cube", i, j + 1, k + 1)],
                    )
                )
                body_of.append(sphere_body_id)

    def face_ijk(
        fixed_axis: int,
        fixed_idx: int,
        e1_axis: int,
        e2_axis: int,
        u: int,
        v: int,
    ) -> tuple[int, int, int]:
        ijk = [0, 0, 0]
        ijk[fixed_axis] = fixed_idx
        ijk[e1_axis] = u
        ijk[e2_axis] = v
        return (ijk[0], ijk[1], ijk[2])

    def sphere_pt(ijk: tuple[int, int, int]) -> tuple[float, float, float]:
        p0x, p0y, p0z = xs[ijk[0]], xs[ijk[1]], xs[ijk[2]]
        r0 = math.sqrt(p0x * p0x + p0y * p0y + p0z * p0z)
        return (r_sphere * p0x / r0, r_sphere * p0y / r0, r_sphere * p0z / r0)

    def box_pt(ijk: tuple[int, int, int]) -> tuple[float, float, float]:
        def _coord(idx: int) -> float:
            if idx == 0:
                return -ref_half
            if idx == n_face:
                return ref_half
            return xs[idx] * box_scale

        return (_coord(ijk[0]), _coord(ijk[1]), _coord(ijk[2]))

    def s1_node(ijk: tuple[int, int, int], m: int) -> int:
        if m == 0:
            return node_map[("cube", ijk[0], ijk[1], ijk[2])]
        sx, sy, sz = sphere_pt(ijk)
        if m == shell_layers:
            pos = (sx, sy, sz)
        else:
            p0x, p0y, p0z = xs[ijk[0]], xs[ijk[1]], xs[ijk[2]]
            t = m / shell_layers
            pos = (
                (1.0 - t) * p0x + t * sx,
                (1.0 - t) * p0y + t * sy,
                (1.0 - t) * p0z + t * sz,
            )
        return get_node(("s1", ijk[0], ijk[1], ijk[2], m), pos)

    n_in = len(f_levels)
    n_outer = n_in + len(outer_scales)

    def s2_node(ijk: tuple[int, int, int], m: int) -> int:
        if m == 0:
            return s1_node(ijk, shell_layers)
        qx, qy, qz = box_pt(ijk)
        if m < n_in:
            sx, sy, sz = sphere_pt(ijk)
            f = f_levels[m - 1]
            pos = (sx + (qx - sx) * f, sy + (qy - sy) * f, sz + (qz - sz) * f)
        elif m == n_in:
            pos = (qx, qy, qz)
        else:
            sc = outer_scales[m - n_in - 1]
            pos = (qx * sc, qy * sc, qz * sc)
        return get_node(("s2", ijk[0], ijk[1], ijk[2], m), pos)

    # Boundary id order matching write_box_mesh: 1 z-min, 2 z-max, 3 x-min, 4 x-max, 5 y-min, 6 y-max.
    faces: tuple[tuple[int, int, int, int, int], ...] = (
        (1, 2, 0, 1, 0),
        (2, 2, n_face, 0, 1),
        (3, 0, 0, 2, 1),
        (4, 0, n_face, 1, 2),
        (5, 1, 0, 0, 2),
        (6, 1, n_face, 2, 0),
    )

    for _bid, fixed_axis, fixed_idx, e1_axis, e2_axis in faces:
        for m in range(shell_layers):
            for u in range(n_face):
                for v in range(n_face):
                    c00 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u, v)
                    c10 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u + 1, v)
                    c11 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u + 1, v + 1)
                    c01 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u, v + 1)
                    elements.append(
                        (
                            s1_node(c00, m),
                            s1_node(c10, m),
                            s1_node(c11, m),
                            s1_node(c01, m),
                            s1_node(c00, m + 1),
                            s1_node(c10, m + 1),
                            s1_node(c11, m + 1),
                            s1_node(c01, m + 1),
                        )
                    )
                    body_of.append(sphere_body_id)

    boundary: list[tuple[int, int, int, int, int, int]] = []
    for bid, fixed_axis, fixed_idx, e1_axis, e2_axis in faces:
        for m in range(n_outer):
            for u in range(n_face):
                for v in range(n_face):
                    c00 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u, v)
                    c10 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u + 1, v)
                    c11 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u + 1, v + 1)
                    c01 = face_ijk(fixed_axis, fixed_idx, e1_axis, e2_axis, u, v + 1)
                    hx = (
                        s2_node(c00, m),
                        s2_node(c10, m),
                        s2_node(c11, m),
                        s2_node(c01, m),
                        s2_node(c00, m + 1),
                        s2_node(c10, m + 1),
                        s2_node(c11, m + 1),
                        s2_node(c01, m + 1),
                    )
                    elements.append(hx)
                    body_of.append(air_body_id)
                    if m == n_outer - 1:
                        boundary.append((bid, len(elements), hx[4], hx[5], hx[6], hx[7]))

    for eid, hx in enumerate(elements, start=1):
        vol = _hex_volume(local_coords, hx)
        if vol <= 0.0:
            raise RuntimeError(f"hex element #{eid} has non-positive volume {vol!r}")

    _assert_canonical_boundary(elements, boundary)

    nodes_out = [(px + cx, py + cy, pz + cz) for px, py, pz in local_coords]
    sphere_count = sum(1 for body in body_of if body == sphere_body_id)
    air_count = sum(1 for body in body_of if body == air_body_id)

    (out / "mesh.header").write_text(
        f"{len(nodes_out)} {len(elements)} {len(boundary)} \n"
        f"2 \n404 {len(boundary)} \n808 {len(elements)} \n",
        encoding="utf-8",
    )
    (out / "mesh.nodes").write_text(
        "".join(
            f"{idx} -1 {x!r} {y!r} {z!r}\n" for idx, (x, y, z) in enumerate(nodes_out, start=1)
        ),
        encoding="utf-8",
    )
    (out / "mesh.elements").write_text(
        "".join(
            f"{eid} {body} 808 " + " ".join(str(v) for v in hx) + "\n"
            for eid, (hx, body) in enumerate(zip(elements, body_of, strict=True), start=1)
        ),
        encoding="utf-8",
    )
    (out / "mesh.boundary").write_text(
        "".join(
            f"{bid} 1 {parent} 0 404 {n1} {n2} {n3} {n4}\n"
            for bid, parent, n1, n2, n3, n4 in boundary
        ),
        encoding="utf-8",
    )
    return {
        "nodes": len(nodes_out),
        "elements": len(elements),
        "boundary": len(boundary),
        "sphere_elements": sphere_count,
        "air_elements": air_count,
    }


def node_at(
    points: Sequence[Sequence[float]],
    point: tuple[float, float, float],
    tol: float = 1e-12,
) -> int:
    """Return the 0-based index of the mesh node matching ``point`` within ``tol``."""
    px, py, pz = (float(point[0]), float(point[1]), float(point[2]))
    best_idx = -1
    best_dist = math.inf
    for idx, node in enumerate(points):
        dist = math.sqrt(
            (float(node[0]) - px) ** 2 + (float(node[1]) - py) ** 2 + (float(node[2]) - pz) ** 2
        )
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    if best_idx < 0 or best_dist > tol:
        raise RuntimeError(
            f"probe point {point!r} is not an exact mesh node "
            f"(nearest node distance {best_dist:.3e} m > tol {tol:.3e} m)"
        )
    return best_idx


def _dedupe_sorted_coords(coords: Sequence[float], tol: float = 1e-12) -> list[float]:
    out: list[float] = []
    for val in sorted(float(c) for c in coords):
        if not out or abs(val - out[-1]) > tol:
            out.append(val)
    return out


def _build_assembly_axis_lines(
    lo: float,
    hi: float,
    box_intervals: Sequence[tuple[float, float, float]],
    required: Sequence[float],
    default_size: float,
    *,
    ratio: float = 2.0,
    far_start_factor: float = 3.0,
    far_cap: float = 0.15,
    max_steps: int = 60,
    tol: float = 1e-12,
) -> list[float]:
    """Build one graded tensor-grid axis line list with per-box sizing and geometric far growth.

    Every box face on this axis partitions the device window into intervals ``[p, q]``.
    Each interval uses the box's axis size when ``[p, q]`` matches a single box of one
    region, the minimum axis size of regions with a face at ``p`` or ``q`` otherwise, or
    ``default_size`` as fallback. Outside the device window, cells grow geometrically from
    the adjacent near-cell size using ``far_start_factor``, ``ratio`` and ``far_cap``.
    """
    faces = _dedupe_sorted_coords(
        [val for b0, b1, _ in box_intervals for val in (b0, b1)],
        tol=tol,
    )
    if len(faces) < 2:
        raise RuntimeError("assembly axis near window requires at least two distinct coordinates")
    near_lo = faces[0]
    near_hi = faces[-1]

    subdiv_pts: list[float] = []
    for p, q in zip(faces, faces[1:], strict=False):
        exact_sizes = [
            sz for b0, b1, sz in box_intervals if abs(b0 - p) <= tol and abs(b1 - q) <= tol
        ]
        if exact_sizes:
            target = min(exact_sizes)
        else:
            touching_sizes = [
                sz
                for b0, b1, sz in box_intervals
                if (
                    abs(b0 - p) <= tol
                    or abs(b1 - p) <= tol
                    or abs(b0 - q) <= tol
                    or abs(b1 - q) <= tol
                )
            ]
            target = min(touching_sizes) if touching_sizes else float(default_size)
        gap = q - p
        n_sub = max(1, math.ceil(gap / target - 1e-12))
        for k in range(1, n_sub):
            subdiv_pts.append(p + gap * k / n_sub)

    req_inside_outer = [float(c) for c in required if lo + tol < float(c) < hi - tol]
    near_req = [c for c in req_inside_outer if near_lo - tol <= c <= near_hi + tol]
    pinned = _dedupe_sorted_coords(list(faces) + near_req, tol=tol)
    kept_subdiv = [pt for pt in subdiv_pts if all(abs(pt - pin) > tol for pin in pinned)]
    inside = _dedupe_sorted_coords(pinned + kept_subdiv, tol=tol)

    dx0_left = inside[1] - inside[0]
    left_lines: list[float] = []
    cur = near_lo
    step = min(dx0_left * far_start_factor, far_cap)
    for _ in range(max_steps):
        nxt = cur - step
        if nxt <= lo + tol or (nxt - lo) < 0.25 * step:
            break
        left_lines.append(nxt)
        cur = nxt
        step = min(step * ratio, far_cap)
    left_lines.append(lo)
    left_lines.extend(c for c in req_inside_outer if lo + tol < c < near_lo - tol)

    dx0_right = inside[-1] - inside[-2]
    right_lines: list[float] = []
    cur = near_hi
    step = min(dx0_right * far_start_factor, far_cap)
    for _ in range(max_steps):
        nxt = cur + step
        if nxt >= hi - tol or (hi - nxt) < 0.25 * step:
            break
        right_lines.append(nxt)
        cur = nxt
        step = min(step * ratio, far_cap)
    right_lines.append(hi)
    right_lines.extend(c for c in req_inside_outer if near_hi + tol < c < hi - tol)

    lines = _dedupe_sorted_coords(left_lines + inside + right_lines, tol=tol)
    if len(lines) < 2:
        raise RuntimeError("assembly axis produced fewer than two grid lines")
    for idx in range(len(lines) - 1):
        if lines[idx + 1] <= lines[idx]:
            raise RuntimeError(
                f"degenerate grid interval on assembly axis at index {idx}: "
                f"{lines[idx]!r} >= {lines[idx + 1]!r}"
            )
    return lines


def _region_axis_sizes(region: AssemblyRegion, default_size: float) -> tuple[float, float, float]:
    es = region.element_size
    if es is None:
        return (default_size, default_size, default_size)
    if isinstance(es, int | float):
        val = float(es)
        return (val, val, val)
    return (float(es[0]), float(es[1]), float(es[2]))


def validate_layer_overrides(
    layer_overrides: Sequence[tuple[int, float, float, int]],
) -> tuple[tuple[int, float, float, int], ...]:
    """Validate per-axis interval cell-count overrides for ``write_assembly_mesh``."""
    if isinstance(layer_overrides, str | bytes) or not isinstance(layer_overrides, Sequence):
        raise ValueError(
            f"layer_overrides must be a sequence of (axis, lo, hi, cells) tuples, got {layer_overrides!r}"
        )
    validated: list[tuple[int, float, float, int]] = []
    for idx, entry in enumerate(layer_overrides):
        if isinstance(entry, str | bytes) or not isinstance(entry, Sequence) or len(entry) != 4:
            raise ValueError(
                f"layer_overrides[{idx}] must be a 4-tuple (axis, lo, hi, cells), got {entry!r}"
            )
        axis_raw, lo_raw, hi_raw, cells_raw = entry
        if isinstance(axis_raw, bool) or not isinstance(axis_raw, int) or axis_raw not in (0, 1, 2):
            raise ValueError(
                f"layer_overrides[{idx}].axis must be 0, 1, or 2 (not bool), got {axis_raw!r}"
            )
        if (
            isinstance(lo_raw, bool)
            or isinstance(hi_raw, bool)
            or not isinstance(lo_raw, int | float)
            or not isinstance(hi_raw, int | float)
        ):
            raise ValueError(
                f"layer_overrides[{idx}] bounds must be finite numbers, got {(lo_raw, hi_raw)!r}"
            )
        lo_f = float(lo_raw)
        hi_f = float(hi_raw)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            raise ValueError(
                f"layer_overrides[{idx}] bounds must be finite, got {(lo_raw, hi_raw)!r}"
            )
        if hi_f <= lo_f:
            raise ValueError(f"layer_overrides[{idx}] requires hi > lo, got {(lo_f, hi_f)!r}")
        if isinstance(cells_raw, bool) or not isinstance(cells_raw, int) or cells_raw < 1:
            raise ValueError(
                f"layer_overrides[{idx}].cells must be an int >= 1 (not bool), got {cells_raw!r}"
            )
        validated.append((int(axis_raw), lo_f, hi_f, int(cells_raw)))
    return tuple(validated)


def _apply_axis_layer_overrides(
    lines: list[float],
    axis_faces: Sequence[float],
    axis: int,
    overrides: Sequence[tuple[int, float, float, int]],
    *,
    tol: float = 1e-12,
) -> list[float]:
    axis_overrides = [(lo, hi, cells) for ax, lo, hi, cells in overrides if ax == axis]
    if not axis_overrides:
        return lines

    axis_name = ("x", "y", "z")[axis]
    current = list(lines)
    seen: set[tuple[int, int]] = set()
    for lo, hi, cells in axis_overrides:
        lo_face_idx = next((i for i, v in enumerate(axis_faces) if abs(v - lo) <= tol), None)
        hi_face_idx = next((i for i, v in enumerate(axis_faces) if abs(v - hi) <= tol), None)
        if lo_face_idx is None or hi_face_idx is None or hi_face_idx != lo_face_idx + 1:
            near_lo = min(current, key=lambda v: abs(v - lo))
            near_hi = min(current, key=lambda v: abs(v - hi))
            if lo_face_idx is None or hi_face_idx is None:
                detail = "both lo and hi must already be grid lines on that axis"
            else:
                detail = "lo and hi must be adjacent grid lines (an elementary interval)"
            raise ValueError(
                f"layer_overrides on axis {axis} ({axis_name!r}) interval [{lo:g}, {hi:g}]: "
                f"{detail}; nearest grid lines are {near_lo!r} (for {lo!r}) and {near_hi!r} (for {hi!r})"
            )
        if (lo_face_idx, hi_face_idx) in seen:
            raise ValueError(
                f"duplicate layer_override on axis {axis} ({axis_name!r}) interval [{lo:g}, {hi:g}]"
            )
        seen.add((lo_face_idx, hi_face_idx))

        lo_idx = next(i for i, v in enumerate(current) if abs(v - lo) <= tol)
        hi_idx = next(i for i, v in enumerate(current) if abs(v - hi) <= tol)
        p = current[lo_idx]
        q = current[hi_idx]
        interior = [p + (q - p) * k / cells for k in range(1, cells)]
        current = current[: lo_idx + 1] + interior + current[hi_idx:]
    return current


def write_assembly_mesh(
    directory: Path | str,
    *,
    regions: Sequence[AssemblyRegion],
    outer_box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    element_size: float,
    required_coords: tuple[Sequence[float], Sequence[float], Sequence[float]] = ((), (), ()),
    layer_overrides: Sequence[tuple[int, float, float, int]] = (),
) -> dict[str, Any]:
    """Write a deterministic all-hex tensor-grid Elmer mesh for axis-aligned regions.

    ``layer_overrides`` is purely a meshing control (never physics): each
    ``(axis, lo, hi, cells)`` entry forces the adjacent-face interval ``[lo, hi]`` on
    ``axis`` (0/1/2 for x/y/z) to be subdivided into exactly ``cells`` layers, replacing
    whatever interior grid lines the default sizing rules produced. This exists because an
    air interval between two body faces inherits its cell size from the adjacent bodies (so
    global body refinement can leave a narrow air clearance at one layer), whereas a
    Maxwell-stress integration surface needs resolved air beneath it to avoid trilinear
    blending with steel-side interface nodes.
    """
    if not regions:
        raise ValueError("regions must not be empty")
    if (
        isinstance(element_size, bool)
        or not isinstance(element_size, int | float)
        or not math.isfinite(float(element_size))
        or float(element_size) <= 0.0
    ):
        raise ValueError(f"element_size must be positive and finite, got {element_size!r}")
    h = float(element_size)
    if len(outer_box) != 3:
        raise ValueError(f"outer_box must have 3 axis pairs, got {outer_box!r}")
    for axis_idx, (lo, hi) in enumerate(outer_box):
        if not (math.isfinite(float(lo)) and math.isfinite(float(hi)) and float(hi) > float(lo)):
            raise ValueError(f"outer_box[{axis_idx}] requires finite hi > lo, got {(lo, hi)!r}")
    if len(required_coords) != 3:
        raise ValueError("required_coords must be a 3-tuple of coordinate sequences")
    validated_overrides = validate_layer_overrides(layer_overrides)

    axis_intervals: list[list[tuple[float, float, float]]] = [[], [], []]
    for region in regions:
        sx, sy, sz = _region_axis_sizes(region, h)
        for box in region.boxes:
            axis_intervals[0].append((float(box[0]), float(box[1]), sx))
            axis_intervals[1].append((float(box[2]), float(box[3]), sy))
            axis_intervals[2].append((float(box[4]), float(box[5]), sz))

    gx = _build_assembly_axis_lines(
        float(outer_box[0][0]), float(outer_box[0][1]), axis_intervals[0], required_coords[0], h
    )
    gy = _build_assembly_axis_lines(
        float(outer_box[1][0]), float(outer_box[1][1]), axis_intervals[1], required_coords[1], h
    )
    gz = _build_assembly_axis_lines(
        float(outer_box[2][0]), float(outer_box[2][1]), axis_intervals[2], required_coords[2], h
    )

    if validated_overrides:
        tol = 1e-12
        axis_faces = [
            _dedupe_sorted_coords(
                [
                    float(outer_box[ax][0]),
                    float(outer_box[ax][1]),
                    *(val for b0, b1, _ in axis_intervals[ax] for val in (b0, b1)),
                ],
                tol=tol,
            )
            for ax in range(3)
        ]
        gx = _apply_axis_layer_overrides(gx, axis_faces[0], 0, validated_overrides, tol=tol)
        gy = _apply_axis_layer_overrides(gy, axis_faces[1], 1, validated_overrides, tol=tol)
        gz = _apply_axis_layer_overrides(gz, axis_faces[2], 2, validated_overrides, tol=tol)

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    nx = len(gx) - 1
    ny = len(gy) - 1
    nz = len(gz) - 1

    dx = [gx[i + 1] - gx[i] for i in range(nx)]
    dy = [gy[j + 1] - gy[j] for j in range(ny)]
    dz = [gz[k + 1] - gz[k] for k in range(nz)]
    cell_size_max = max(max(dx), max(dy), max(dz))

    x_mid = [0.5 * (gx[i] + gx[i + 1]) for i in range(nx)]
    y_mid = [0.5 * (gy[j] + gy[j + 1]) for j in range(ny)]
    z_mid = [0.5 * (gz[k] + gz[k + 1]) for k in range(nz)]

    region_cells: dict[str, list[int]] = {}
    for region in regions:
        x_span = (min(float(b[0]) for b in region.boxes), max(float(b[1]) for b in region.boxes))
        y_span = (min(float(b[2]) for b in region.boxes), max(float(b[3]) for b in region.boxes))
        z_span = (min(float(b[4]) for b in region.boxes), max(float(b[5]) for b in region.boxes))
        region_cells[region.name] = [
            sum(1 for xm in x_mid if x_span[0] <= xm <= x_span[1]),
            sum(1 for ym in y_mid if y_span[0] <= ym <= y_span[1]),
            sum(1 for zm in z_mid if z_span[0] <= zm <= z_span[1]),
        ]

    # Classify cells by centre point: air = 1, declared regions = 2, 3, ...
    # Iterating regions in reverse ensures the first declared region wins if any overlap existed.
    body_grid = [[[1] * nz for _ in range(ny)] for _ in range(nx)]
    for reg_idx in range(len(regions) - 1, -1, -1):
        body_id = reg_idx + 2
        region = regions[reg_idx]
        for box in region.boxes:
            x0, x1, y0, y1, z0, z1 = box
            i_hits = [i for i, xm in enumerate(x_mid) if x0 <= xm <= x1]
            j_hits = [j for j, ym in enumerate(y_mid) if y0 <= ym <= y1]
            k_hits = [k for k, zm in enumerate(z_mid) if z0 <= zm <= z1]
            for i in i_hits:
                plane = body_grid[i]
                for j in j_hits:
                    row = plane[j]
                    for k in k_hits:
                        row[k] = body_id

    def nid(i: int, j: int, k: int) -> int:
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k + 1

    def element_id(i: int, j: int, k: int) -> int:
        return i * ny * nz + j * nz + k + 1

    coords: list[tuple[float, float, float]] = []
    for i in range(nx + 1):
        xv = gx[i]
        for j in range(ny + 1):
            yv = gy[j]
            for k in range(nz + 1):
                coords.append((xv, yv, gz[k]))

    elements: list[tuple[int, ...]] = []
    body_of: list[int] = []
    region_elements: dict[str, int] = {region.name: 0 for region in regions}
    region_volumes: dict[str, float] = {region.name: 0.0 for region in regions}
    air_elements = 0

    for i in range(nx):
        dxi = dx[i]
        for j in range(ny):
            dxdy = dxi * dy[j]
            for k in range(nz):
                hx = (
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                )
                elements.append(hx)
                body_id = body_grid[i][j][k]
                body_of.append(body_id)
                if body_id == 1:
                    air_elements += 1
                else:
                    reg_name = regions[body_id - 2].name
                    region_elements[reg_name] += 1
                    region_volumes[reg_name] += dxdy * dz[k]

    for eid, hx in enumerate(elements, start=1):
        vol = _hex_volume(coords, hx)
        if vol <= 0.0:
            raise RuntimeError(f"hex element #{eid} has non-positive volume {vol!r}")

    # Face id 1: z-min, 2: z-max, 3: x-min, 4: x-max, 5: y-min, 6: y-max (matching write_box_mesh).
    boundary: list[tuple[int, int, int, int, int, int]] = []
    for i in range(nx):
        for j in range(ny):
            boundary.append(
                (
                    1,
                    element_id(i, j, 0),
                    nid(i, j, 0),
                    nid(i + 1, j, 0),
                    nid(i + 1, j + 1, 0),
                    nid(i, j + 1, 0),
                )
            )
    for i in range(nx):
        for j in range(ny):
            boundary.append(
                (
                    2,
                    element_id(i, j, nz - 1),
                    nid(i, j, nz),
                    nid(i + 1, j, nz),
                    nid(i + 1, j + 1, nz),
                    nid(i, j + 1, nz),
                )
            )
    for j in range(ny):
        for k in range(nz):
            boundary.append(
                (
                    3,
                    element_id(0, j, k),
                    nid(0, j + 1, k),
                    nid(0, j, k),
                    nid(0, j, k + 1),
                    nid(0, j + 1, k + 1),
                )
            )
    for j in range(ny):
        for k in range(nz):
            boundary.append(
                (
                    4,
                    element_id(nx - 1, j, k),
                    nid(nx, j, k),
                    nid(nx, j + 1, k),
                    nid(nx, j + 1, k + 1),
                    nid(nx, j, k + 1),
                )
            )
    for i in range(nx):
        for k in range(nz):
            boundary.append(
                (
                    5,
                    element_id(i, 0, k),
                    nid(i, 0, k),
                    nid(i + 1, 0, k),
                    nid(i + 1, 0, k + 1),
                    nid(i, 0, k + 1),
                )
            )
    for i in range(nx):
        for k in range(nz):
            boundary.append(
                (
                    6,
                    element_id(i, ny - 1, k),
                    nid(i + 1, ny, k),
                    nid(i, ny, k),
                    nid(i, ny, k + 1),
                    nid(i + 1, ny, k + 1),
                )
            )

    _assert_canonical_boundary(elements, boundary)

    (out / "mesh.header").write_text(
        f"{len(coords)} {len(elements)} {len(boundary)} \n"
        f"2 \n404 {len(boundary)} \n808 {len(elements)} \n",
        encoding="utf-8",
    )
    (out / "mesh.nodes").write_text(
        "".join(f"{idx} -1 {x!r} {y!r} {z!r}\n" for idx, (x, y, z) in enumerate(coords, start=1)),
        encoding="utf-8",
    )
    (out / "mesh.elements").write_text(
        "".join(
            f"{eid} {body} 808 " + " ".join(str(v) for v in hx) + "\n"
            for eid, (hx, body) in enumerate(zip(elements, body_of, strict=True), start=1)
        ),
        encoding="utf-8",
    )
    (out / "mesh.boundary").write_text(
        "".join(
            f"{bid} 1 {parent} 0 404 {n1} {n2} {n3} {n4}\n"
            for bid, parent, n1, n2, n3, n4 in boundary
        ),
        encoding="utf-8",
    )
    return {
        "nodes": len(coords),
        "elements": len(elements),
        "boundary": len(boundary),
        "region_elements": region_elements,
        "region_volumes": region_volumes,
        "region_cells": region_cells,
        "axis_lines": {"x": list(gx), "y": list(gy), "z": list(gz)},
        "air_elements": air_elements,
        "cell_size_max": cell_size_max,
    }
