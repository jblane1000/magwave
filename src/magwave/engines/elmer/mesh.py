"""Deterministic 3D all-hex Elmer mesh writers and exact probe-node lookup."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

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
