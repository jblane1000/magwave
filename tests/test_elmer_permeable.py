"""Unit and Docker-gated acceptance tests for the Tier 2 linear permeable sphere."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest

from magwave.cad.manifest import Body, Manifest
from magwave.cases import (
    Case,
    Coil,
    ExpectedValue,
    FrameSpec,
    Permeable,
    Probe,
    UniformField,
    UnitSpec,
)
from magwave.engines.elmer import (
    DEFAULT_IMAGE,
    ElmerEngine,
    ElmerUnavailableError,
    ensure_docker_image,
)
from magwave.engines.elmer.deck import sphere_uniform_field_sif
from magwave.engines.elmer.engine import E_UNSUPPORTED_MATERIAL, E_UNSUPPORTED_SOURCE
from magwave.engines.elmer.mesh import CANONICAL_HEX_FACES, node_at, write_sphere_box_mesh
from magwave.units import MU0

_HEX_TETS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 5, 1, 6),
    (0, 4, 5, 6),
    (0, 7, 4, 6),
    (0, 3, 7, 6),
)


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


def _expected_b(value: float = 0.05) -> tuple[ExpectedValue, ...]:
    return (
        ExpectedValue(
            check="unit_test",
            quantity="Bz",
            value=value,
            unit="T",
            tolerance=0.01,
            source="unit test",
        ),
    )


def _require_elmer_image() -> None:
    try:
        ensure_docker_image(DEFAULT_IMAGE, allow_pull=False)
    except ElmerUnavailableError as exc:
        pytest.skip(str(exc))


def test_sphere_box_mesh_is_body_fitted(tmp_path: Path) -> None:
    mesh_dir = tmp_path / "sphere_box"
    radius = 0.01
    box_half = 0.1
    n_face = 8
    info = write_sphere_box_mesh(
        mesh_dir,
        sphere_radius=radius,
        box_half=box_half,
        n_face=n_face,
        shell_layers=2,
        outer_layers=4,
        axis_probe_radii=(1.5 * radius,),
    )
    assert info["sphere_elements"] + info["air_elements"] == info["elements"]

    header_lines = (mesh_dir / "mesh.header").read_text(encoding="utf-8").splitlines()
    n_nodes, n_elems, n_bound = (int(v) for v in header_lines[0].split())
    assert (n_nodes, n_elems, n_bound) == (info["nodes"], info["elements"], info["boundary"])

    node_lines = (mesh_dir / "mesh.nodes").read_text(encoding="utf-8").splitlines()
    elem_lines = (mesh_dir / "mesh.elements").read_text(encoding="utf-8").splitlines()
    bound_lines = (mesh_dir / "mesh.boundary").read_text(encoding="utf-8").splitlines()
    assert len(node_lines) == n_nodes
    assert len(elem_lines) == n_elems
    assert len(bound_lines) == n_bound

    nodes: list[tuple[float, float, float]] = []
    for line in node_lines:
        parts = line.split()
        nodes.append((float(parts[2]), float(parts[3]), float(parts[4])))

    hexes: list[tuple[int, ...]] = []
    body_ids: list[int] = []
    body1_nodes: set[int] = set()
    body2_nodes: set[int] = set()
    body2_volume = 0.0

    for line in elem_lines:
        parts = [int(tok) for tok in line.split()]
        body = parts[1]
        assert parts[2] == 808
        hx = tuple(parts[3:])
        assert len(hx) == 8
        assert len(set(hx)) == 8
        pts = [nodes[nid - 1] for nid in hx]
        vol = sum(_tet_volume(pts[a], pts[b], pts[c], pts[d]) for a, b, c, d in _HEX_TETS)
        assert vol > 0.0
        hexes.append(hx)
        body_ids.append(body)
        if body == 1:
            body1_nodes.update(hx)
        elif body == 2:
            body2_nodes.update(hx)
            body2_volume += vol
            cx = sum(pt[0] for pt in pts) / 8.0
            cy = sum(pt[1] for pt in pts) / 8.0
            cz = sum(pt[2] for pt in pts) / 8.0
            assert math.sqrt(cx * cx + cy * cy + cz * cz) < radius
        else:  # pragma: no cover - unexpected body id
            raise AssertionError(f"unexpected body id {body}")

    shared_nodes = body1_nodes & body2_nodes
    assert len(shared_nodes) > 0
    for nid in shared_nodes:
        px, py, pz = nodes[nid - 1]
        r_node = math.sqrt(px * px + py * py + pz * pz)
        assert abs(r_node - radius) <= 1e-12 * radius

    for nid in body1_nodes - shared_nodes:
        px, py, pz = nodes[nid - 1]
        assert math.sqrt(px * px + py * py + pz * pz) > radius

    exact_sphere_vol = (4.0 / 3.0) * math.pi * radius**3
    assert abs(body2_volume - exact_sphere_vol) / exact_sphere_vol < 0.02

    seen_bids: list[int] = []
    bid_counts: dict[int, int] = {}
    box_surface_nodes: set[int] = set()
    for line in bound_lines:
        parts = [int(tok) for tok in line.split()]
        bid, _, parent, zero, etype, *face_nodes = parts
        assert zero == 0
        assert etype == 404
        assert len(face_nodes) == 4
        if not seen_bids or seen_bids[-1] != bid:
            assert bid not in seen_bids
            seen_bids.append(bid)
        bid_counts[bid] = bid_counts.get(bid, 0) + 1
        parent_hex = hexes[parent - 1]
        valid_faces = {
            (parent_hex[a], parent_hex[b], parent_hex[c], parent_hex[d])
            for a, b, c, d in CANONICAL_HEX_FACES
        }
        assert tuple(face_nodes) in valid_faces
        box_surface_nodes.update(face_nodes)

    assert seen_bids == [1, 2, 3, 4, 5, 6]
    assert all(count == n_face * n_face for count in bid_counts.values())
    for nid in box_surface_nodes:
        px, py, pz = nodes[nid - 1]
        assert max(abs(px), abs(py), abs(pz)) == box_half

    a_half = radius / math.sqrt(3.0)
    assert node_at(nodes, (0.0, 0.0, 0.0)) >= 0
    assert node_at(nodes, (0.5 * a_half, 0.0, 0.0)) >= 0
    assert node_at(nodes, (0.0, -0.5 * a_half, 0.0)) >= 0
    assert node_at(nodes, (0.0, 0.0, 1.5 * radius)) >= 0
    with pytest.raises(RuntimeError, match="not an exact mesh node"):
        node_at(nodes, (0.0, 0.0, 1.25 * radius))

    with pytest.raises(ValueError, match="divisible by 4"):
        write_sphere_box_mesh(
            tmp_path / "bad_nface",
            sphere_radius=radius,
            box_half=box_half,
            n_face=6,
            shell_layers=2,
            outer_layers=4,
        )


def test_sphere_box_mesh_requires_probe_radii_on_mesh(tmp_path: Path) -> None:
    radius = 0.01
    box_half = 0.1
    mesh_dir = tmp_path / "probe_radii"
    write_sphere_box_mesh(
        mesh_dir,
        sphere_radius=radius,
        box_half=box_half,
        n_face=8,
        shell_layers=2,
        outer_layers=4,
        axis_probe_radii=[1.5 * radius],
    )
    nodes = [
        (float(parts[2]), float(parts[3]), float(parts[4]))
        for line in (mesh_dir / "mesh.nodes").read_text(encoding="utf-8").splitlines()
        for parts in (line.split(),)
    ]
    idx = node_at(nodes, (0.0, 0.0, 1.5 * radius))
    assert nodes[idx] == pytest.approx((0.0, 0.0, 1.5 * radius), abs=1e-15)

    with pytest.raises(ValueError, match="axis_probe_radii"):
        write_sphere_box_mesh(
            tmp_path / "bad_outer_rho",
            sphere_radius=radius,
            box_half=box_half,
            n_face=8,
            shell_layers=2,
            outer_layers=4,
            axis_probe_radii=[1.5 * box_half],
        )

    with pytest.raises(ValueError, match="axis_probe_radii"):
        write_sphere_box_mesh(
            tmp_path / "bad_inner_rho",
            sphere_radius=radius,
            box_half=box_half,
            n_face=8,
            shell_layers=2,
            outer_layers=4,
            axis_probe_radii=[0.5 * radius],
        )


def test_elmer_permeable_capabilities_and_refusals() -> None:
    engine = ElmerEngine()
    assert engine.capabilities().materials == frozenset(
        {"air", "linear_permeable", "nonlinear_permeable"}
    )

    sphere = Permeable(
        kind="sphere", dims={"radius": 0.01}, material="steel-team20", mu_r=100.0, name="core"
    )
    uniform = UniformField(h0=0.02 / MU0, name="bg")
    loop = Coil(kind="loop", dims={"radius": 0.02}, current=1.0, turns=1, name="loop")
    probe = (Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),)

    valid_case = Case(
        name="sphere_uniform_ok",
        description="Valid permeable sphere in uniform field",
        sources=("unit test",),
        components=(uniform, sphere),
        probes=probe,
        expected=_expected_b(),
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    assert engine.validate(valid_case) == []

    for kind, dims in (
        ("cylinder", {"radius": 0.01, "length": 0.02}),
        ("block", {"size_x": 0.01, "size_y": 0.01, "size_z": 0.01}),
    ):
        bad_shape = Case(
            name=f"bad_{kind}",
            description="Unsupported permeable kind",
            sources=("unit test",),
            components=(
                uniform,
                Permeable(kind=kind, dims=dims, material="steel-team20", mu_r=100.0, name="p"),
            ),
            probes=probe,
            expected=_expected_b(),
            frame=FrameSpec(axis="z", symmetry="none"),
        )
        probs = engine.validate(bad_shape)
        assert [p.code for p in probs] == [E_UNSUPPORTED_MATERIAL]
        assert kind in probs[0].message

    sphere_loop = Case(
        name="sphere_plus_loop",
        description="Unsupported sphere + loop pairing",
        sources=("unit test",),
        components=(loop, sphere),
        probes=probe,
        expected=_expected_b(),
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    probs_sl = engine.validate(sphere_loop)
    assert [p.code for p in probs_sl] == [E_UNSUPPORTED_MATERIAL]
    assert "Phase B" in probs_sl[0].message

    two_spheres = Case(
        name="two_spheres",
        description="Two permeable spheres refused",
        sources=("unit test",),
        components=(
            uniform,
            Permeable(
                kind="sphere", dims={"radius": 0.01}, material="steel-team20", mu_r=100.0, name="s1"
            ),
            Permeable(
                kind="sphere",
                dims={"radius": 0.01},
                center=(0.05, 0.0, 0.0),
                material="steel-team20",
                mu_r=100.0,
                name="s2",
            ),
        ),
        probes=probe,
        expected=_expected_b(),
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    probs_two = engine.validate(two_spheres)
    assert [p.code for p in probs_two] == [E_UNSUPPORTED_MATERIAL]
    assert "s1" in probs_two[0].message and "s2" in probs_two[0].message

    sphere_no_source = Case(
        name="sphere_only",
        description="Permeable sphere without source",
        sources=("unit test",),
        components=(sphere,),
        probes=probe,
        expected=_expected_b(),
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    assert [p.code for p in engine.validate(sphere_no_source)] == [E_UNSUPPORTED_SOURCE]

    manifest_case = Case(
        name="manifest_permeable_body",
        description="Manifest permeable_solid body refused",
        sources=("unit test",),
        components=(uniform,),
        probes=probe,
        expected=_expected_b(),
        units=UnitSpec(),
        frame=FrameSpec(axis="z", symmetry="none"),
        manifest=Manifest(
            path="cad.step",
            format="step",
            units="mm",
            bodies=[
                Body(
                    index=0,
                    name="core",
                    role="permeable_solid",
                    volume_mm3=100.0,
                    solids=1,
                    bbox=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
                    source="step",
                )
            ],
            defects=[],
        ),
    )
    assert [p.code for p in engine.validate(manifest_case)] == [E_UNSUPPORTED_MATERIAL]

    sif = sphere_uniform_field_sif(
        b0_z=0.02,
        mu_r=100.0,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
    )
    assert "Use Piola Transform = Logical True" in sif
    assert "Linear System Iterative Method = bicgstab2" in sif
    assert "Linear System Preconditioning = none" in sif
    assert "Use Lagrange Gauge = Logical True" in sif
    assert "Use Tree Gauge = Logical False" in sif
    assert "Relative Permeability = 100" in sif


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_sphere_in_uniform_field_closed_form() -> None:
    _require_elmer_image()
    radius = 0.01
    mu_r = 100.0
    b0 = 0.02
    h0 = b0 / MU0
    a_half = radius / math.sqrt(3.0)

    probes = (
        Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),
        Probe(point=(0.5 * a_half, 0.0, 0.0), quantity="B", component="z"),
        Probe(point=(0.0, -0.5 * a_half, 0.0), quantity="B", component="z"),
        Probe(point=(0.0, 0.0, 1.5 * radius), quantity="B", component="z"),
        Probe(point=(0.0, 0.0, 2.0 * radius), quantity="B", component="z"),
    )

    b_in_exact = MU0 * mu_r * 3.0 / (mu_r + 2.0) * h0

    def closed_form(pt: tuple[float, float, float]) -> float:
        if math.sqrt(pt[0] ** 2 + pt[1] ** 2 + pt[2] ** 2) < radius:
            return b_in_exact
        z = pt[2]
        return MU0 * h0 * (1.0 + 2.0 * (mu_r - 1.0) / (mu_r + 2.0) * (radius / z) ** 3)

    case = Case(
        name="elmer_permeable_sphere_uniform_field",
        description="Linear permeable sphere (R=10 mm, mu_r=100) in uniform 0.02 T z-field",
        sources=("Stratton / Jackson closed-form permeable sphere in uniform field",),
        components=(
            UniformField(h0=h0, name="uniform_bg"),
            Permeable(
                kind="sphere",
                dims={"radius": radius},
                material="steel-team20",
                mu_r=mu_r,
                name="sphere_core",
            ),
        ),
        probes=probes,
        expected=(
            ExpectedValue(
                check="sphere_interior_Bz",
                quantity="Bz",
                value=b_in_exact,
                unit="T",
                tolerance=1e-2,
                source="closed-form magnetostatic sphere",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry="none"),
    )

    res_1, rep_1 = ElmerEngine(mesh_resolution=1).solve_with_report(case)
    res_2, rep_2 = ElmerEngine(mesh_resolution=2).solve_with_report(case)

    max_errs: list[float] = []
    for level, res, rep in ((1, res_1, rep_1), (2, res_2, rep_2)):
        conv = res.convergence
        assert conv is not None
        assert conv.material_model == "linear"
        print(
            f"SPHERE r={level}: nodes={rep['nodes']} elems={rep['elements']} "
            f"iters={conv.iterations} res={conv.final_relative_residual:.3e} "
            f"wall={rep['wall_time_s']:.2f}s"
        )
        max_rel = 0.0
        for idx, sample in enumerate(res.samples):
            exact = closed_form(sample.point)
            measured = float(sample.vector[2])
            rel = abs(measured - exact) / exact
            max_rel = max(max_rel, rel)
            print(
                f"  r={level} probe #{idx} {sample.point}: "
                f"closed_form={exact:.9e} T measured={measured:.9e} T rel={rel:.4%}"
            )
            assert rel < 1e-2
        print(f"SPHERE r={level} max_rel={max_rel:.4%}")
        max_errs.append(max_rel)

    fall = max_errs[0] / max_errs[1]
    order = math.log(fall) / math.log(2.0)
    print(f"SPHERE fall={fall:.2f}x observed_order_p={order:.2f}")
    assert max_errs[1] < max_errs[0]
    assert fall >= 1.5
