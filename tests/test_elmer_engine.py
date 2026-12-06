"""Unit tests for the Tier 2 Elmer adapter (no Docker required)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from magwave.cad.manifest import Body, Defect, Manifest
from magwave.cases import (
    SCHEMA,
    Case,
    Coil,
    Dipole,
    ExpectedValue,
    FrameSpec,
    Magnet,
    Permeable,
    Probe,
    UniformField,
    UnitSpec,
)
from magwave.cli import main as cli_main
from magwave.engines.base import E_CAD_MANIFEST_DEFECTS, Engine
from magwave.engines.elmer.deck import loop_sif, uniform_field_sif
from magwave.engines.elmer.engine import (
    E_REQUIRES_FULL_3D,
    E_UNSUPPORTED_MATERIAL,
    E_UNSUPPORTED_QUANTITY,
    E_UNSUPPORTED_SOURCE,
    ElmerEngine,
)
from magwave.engines.elmer.mesh import (
    CANONICAL_HEX_FACES,
    node_at,
    write_box_mesh,
    write_ogrid_mesh,
)
from magwave.engines.elmer.runtime import format_provenance, solver_version_from_log
from magwave.engines.elmer.vtu import read_nodal_vectors
from magwave.units import MU0


def _expected_b() -> tuple[ExpectedValue, ...]:
    return (
        ExpectedValue(
            check="unit_test",
            quantity="Bz",
            value=0.02,
            unit="T",
            tolerance=0.01,
            source="unit test",
        ),
    )


def _uniform_case(*, symmetry: str = "none") -> Case:
    return Case(
        name="elmer_unit_uniform",
        description="Uniform field test case",
        sources=("unit test",),
        components=(UniformField(h0=0.02 / MU0, name="bg"),),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=_expected_b(),
        frame=FrameSpec(axis="z", symmetry=symmetry),
    )


def _loop_case(*, symmetry: str = "none", turns: int = 1) -> Case:
    return Case(
        name="elmer_unit_loop",
        description="Loop test case",
        sources=("unit test",),
        components=(
            Coil(kind="loop", dims={"radius": 0.01}, current=1.0, turns=turns, name="loop"),
        ),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=_expected_b(),
        frame=FrameSpec(axis="z", symmetry=symmetry),
    )


def test_elmer_capabilities_honest_for_phase_a1() -> None:
    engine = ElmerEngine()
    assert isinstance(engine, Engine)
    caps = engine.capabilities()
    assert caps.engine_id == "elmer"
    assert caps.rung == "Tier 2"
    assert caps.source_types == frozenset({"coil", "magnet", "uniform_field"})
    assert caps.coil_kinds == frozenset({"loop"})
    assert caps.magnet_kinds == frozenset({"sphere"})
    assert caps.quantities == frozenset({"B"})
    assert caps.force_methods == ()
    assert caps.materials == frozenset({"air", "linear_permeable", "nonlinear_permeable"})


def test_elmer_validate_refusals() -> None:
    engine = ElmerEngine()

    # 1. Axisymmetric case is refused with E_REQUIRES_FULL_3D.
    probs_axi = engine.validate(_uniform_case(symmetry="axisymmetric"))
    assert [p.code for p in probs_axi] == [E_REQUIRES_FULL_3D]
    assert probs_axi[0].is_error

    # 2. Valid 3D uniform field and single-turn loop validate clean.
    assert engine.validate(_uniform_case(symmetry="none")) == []
    assert engine.validate(_loop_case(symmetry="none", turns=1)) == []

    # 3. Unsupported components: Magnet, Permeable, Dipole, solenoid Coil.
    for comp in (
        Magnet(
            kind="cylinder", dims={"radius": 0.01, "length": 0.02}, br=(0.0, 0.0, 1.0), name="m"
        ),
        Permeable(
            kind="sphere", dims={"radius": 0.01}, material="steel-team20", mu_r=100.0, name="p"
        ),
        Dipole(moment=(0.0, 0.0, 1.0), name="d"),
        Coil(
            kind="solenoid",
            dims={"inner_radius": 0.01, "outer_radius": 0.02, "length": 0.02},
            current=1.0,
            turns=10,
            name="s",
        ),
    ):
        bad_case = Case(
            name="bad_comp",
            description="Unsupported component",
            sources=("unit test",),
            components=(comp,),
            probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
            expected=_expected_b(),
            frame=FrameSpec(axis="z", symmetry="none"),
        )
        probs = engine.validate(bad_case)
        assert [p.code for p in probs] == [E_UNSUPPORTED_SOURCE]

    # 4. Multi-turn loop is refused.
    probs_turns = engine.validate(_loop_case(symmetry="none", turns=5))
    assert [p.code for p in probs_turns] == [E_UNSUPPORTED_SOURCE]

    # 5. Non-B probe quantity is refused.
    force_case = Case(
        name="bad_qty",
        description="Force probe",
        sources=("unit test",),
        components=(UniformField(h0=1000.0, name="bg"),),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="F", component="z"),),
        expected=(
            ExpectedValue(
                check="unit_test",
                quantity="Fz",
                value=1.0,
                unit="N",
                tolerance=0.01,
                source="unit test",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    probs_qty = engine.validate(force_case)
    assert [p.code for p in probs_qty] == [E_UNSUPPORTED_QUANTITY]

    # 6. Manifest defects and permeable_solid body role are refused.
    manifest = Manifest(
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
            ),
        ],
        defects=[Defect(kind="skipped_body", detail="non-solid", body_index=0)],
    )
    cad_case = Case(
        name="bad_cad",
        description="Manifest defect and permeable_solid",
        sources=("unit test",),
        components=(UniformField(h0=1000.0, name="bg"),),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=_expected_b(),
        units=UnitSpec(),
        frame=FrameSpec(axis="z", symmetry="none"),
        manifest=manifest,
    )
    probs_cad = engine.validate(cad_case)
    codes = [p.code for p in probs_cad]
    assert E_CAD_MANIFEST_DEFECTS in codes
    assert E_UNSUPPORTED_MATERIAL in codes


def _verify_elmer_mesh_files(mesh_dir: Path) -> None:
    header_lines = (mesh_dir / "mesh.header").read_text(encoding="utf-8").splitlines()
    n_nodes, n_elems, n_bound = (int(v) for v in header_lines[0].split())

    nodes_lines = (mesh_dir / "mesh.nodes").read_text(encoding="utf-8").splitlines()
    elem_lines = (mesh_dir / "mesh.elements").read_text(encoding="utf-8").splitlines()
    bound_lines = (mesh_dir / "mesh.boundary").read_text(encoding="utf-8").splitlines()

    assert len(nodes_lines) == n_nodes
    assert len(elem_lines) == n_elems
    assert len(bound_lines) == n_bound

    hexes: list[tuple[int, ...]] = []
    for line in elem_lines:
        parts = [int(tok) for tok in line.split()]
        assert parts[2] == 808
        hex_nodes = tuple(parts[3:])
        assert len(hex_nodes) == 8
        assert len(set(hex_nodes)) == 8
        hexes.append(hex_nodes)

    seen_bids: list[int] = []
    for line in bound_lines:
        parts = [int(tok) for tok in line.split()]
        bid, _, parent, zero, etype, *face_nodes = parts
        assert zero == 0
        assert etype == 404
        assert len(face_nodes) == 4
        if not seen_bids or seen_bids[-1] != bid:
            assert bid not in seen_bids
            seen_bids.append(bid)
        parent_hex = hexes[parent - 1]
        valid_faces = {
            (parent_hex[a], parent_hex[b], parent_hex[c], parent_hex[d])
            for a, b, c, d in CANONICAL_HEX_FACES
        }
        assert tuple(face_nodes) in valid_faces


def test_box_mesh_counts_and_canonical_faces(tmp_path: Path) -> None:
    mesh_dir = tmp_path / "box"
    info = write_box_mesh(mesh_dir, 0.1, 4)
    assert info["nodes"] == 5**3
    assert info["elements"] == 4**3
    assert info["boundary"] == 6 * 4**2
    _verify_elmer_mesh_files(mesh_dir)


def test_ogrid_mesh_invariants_and_canonical_faces(tmp_path: Path) -> None:
    mesh_dir = tmp_path / "ogrid"
    a = 0.01
    w = 0.0005
    c = 0.0025
    r_nodes = [0.0042, 0.006, 0.008, 0.0095, 0.010, 0.0105, 0.015, 0.03, 0.1, 0.2]
    z_nodes = [-0.2, -0.05, -0.01, -0.0005, 0.0, 0.0005, 0.01, 0.05, 0.2]
    info = write_ogrid_mesh(
        mesh_dir,
        loop_radius=a,
        wire_half_thickness=w,
        core_half=c,
        n_side=6,
        radial_nodes=r_nodes,
        axial_nodes=z_nodes,
        body_ids=(1, 2),
    )
    assert info["ring_elements"] > 0
    _verify_elmer_mesh_files(mesh_dir)

    # Check shoelace area for every 2D quad at z = 0 directly from mesh.nodes and mesh.elements.
    nodes_2d: dict[int, tuple[float, float]] = {}
    for line in (mesh_dir / "mesh.nodes").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        nid = int(parts[0])
        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
        if z == z_nodes[0]:
            nodes_2d[nid] = (x, y)

    for line in (mesh_dir / "mesh.elements").read_text(encoding="utf-8").splitlines():
        parts = [int(tok) for tok in line.split()]
        bot = parts[3:7]
        if all(nid in nodes_2d for nid in bot):
            area2 = 0.0
            for idx in range(4):
                x0, y0 = nodes_2d[bot[idx]]
                x1, y1 = nodes_2d[bot[(idx + 1) % 4]]
                area2 += x0 * y1 - x1 * y0
            assert 0.5 * area2 > 0.0

    # Radial corner clearance violation raises RuntimeError.
    with pytest.raises(RuntimeError, match="clear the square corner"):
        write_ogrid_mesh(
            tmp_path / "bad_ogrid",
            loop_radius=a,
            wire_half_thickness=w,
            core_half=0.003,
            n_side=4,
            radial_nodes=[0.004, 0.0095, 0.0105, 0.05],
            axial_nodes=[-0.05, -0.0005, 0.0005, 0.05],
        )

    # node_at resolves exact node and rejects off-mesh points.
    pts = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.005), (0.01, 0.0, 0.0)]
    assert node_at(pts, (0.0, 0.0, 0.005)) == 1
    with pytest.raises(RuntimeError, match="not an exact mesh node"):
        node_at(pts, (0.0, 0.0, 0.003))


def test_vtu_read_nodal_vectors_synthetic(tmp_path: Path) -> None:
    pts_data = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype="<f8")
    av_data = np.array([0.1, 0.2], dtype="<f8")
    b_data = np.array([[0.0, 0.0, 0.02], [0.001, -0.002, 0.03]], dtype="<f8")

    def _pack(arr: np.ndarray) -> bytes:
        raw = arr.tobytes()
        return struct.pack("<I", len(raw)) + raw

    b_blob = _pack(b_data)
    av_blob = _pack(av_data)
    pts_blob = _pack(pts_data)

    off_av = 0
    off_b = len(av_blob)
    off_pts = off_b + len(b_blob)

    xml_header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
        "  <UnstructuredGrid>\n"
        '    <Piece NumberOfPoints="2" NumberOfCells="0">\n'
        "      <PointData>\n"
        f'        <DataArray type="Float64" Name="av" NumberOfComponents="1" format="appended" offset="{off_av}"/>\n'
        f'        <DataArray type="Float64" Name="magnetic flux density" NumberOfComponents="3" format="appended" offset="{off_b}"/>\n'
        "      </PointData>\n"
        "      <Points>\n"
        f'        <DataArray type="Float64" NumberOfComponents="3" format="appended" offset="{off_pts}"/>\n'
        "      </Points>\n"
        "    </Piece>\n"
        "  </UnstructuredGrid>\n"
        '<AppendedData encoding="raw">\n_'
    ).encode()

    vtu_path = tmp_path / "synthetic.vtu"
    vtu_path.write_bytes(
        xml_header + av_blob + b_blob + pts_blob + b"\n</AppendedData>\n</VTKFile>\n"
    )

    points, vectors = read_nodal_vectors(vtu_path)
    assert np.array_equal(points, pts_data)
    assert "magnetic flux density" in vectors
    assert np.array_equal(vectors["magnetic flux density"], b_data)

    # Missing 'magnetic flux density' raises RuntimeError listing arrays found.
    bad_header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
        "  <UnstructuredGrid>\n"
        '    <Piece NumberOfPoints="2" NumberOfCells="0">\n'
        "      <PointData>\n"
        '        <DataArray type="Float64" Name="av" NumberOfComponents="1" format="appended" offset="0"/>\n'
        "      </PointData>\n"
        "      <Points>\n"
        f'        <DataArray type="Float64" NumberOfComponents="3" format="appended" offset="{len(av_blob)}"/>\n'
        "      </Points>\n"
        "    </Piece>\n"
        "  </UnstructuredGrid>\n"
        '<AppendedData encoding="raw">\n_'
    ).encode()
    bad_vtu = tmp_path / "missing_b.vtu"
    bad_vtu.write_bytes(bad_header + av_blob + pts_blob + b"\n</AppendedData>\n</VTKFile>\n")
    with pytest.raises(RuntimeError, match="magnetic flux density"):
        read_nodal_vectors(bad_vtu)


def test_provenance_formatting() -> None:
    sample_log = (
        "MAIN: =============================================================\n"
        "MAIN: Version: 9.0 (Rev: unknown, Compiled: 2024-04-12)\n"
        "MAIN: =============================================================\n"
    )
    version = solver_version_from_log(sample_log)
    assert version == "9.0 (Rev: unknown, Compiled: 2024-04-12)"

    digest = "sha256:" + "a" * 64
    prov = format_provenance(version, "scimulate/elmer:latest", digest)
    assert prov == (
        f"ElmerSolver 9.0 (Rev: unknown, Compiled: 2024-04-12); image scimulate/elmer@{digest}"
    )


def test_deck_uses_iterative_lagrange_gauge_not_tree_gauge() -> None:
    for sif in (
        uniform_field_sif(b0_z=0.02, outer_boundary_ids=(1, 2, 3, 4, 5, 6), output_name="out"),
        loop_sif(current=1.0, wire_area=1e-6, outer_boundary_ids=(1, 2, 3), output_name="out"),
    ):
        assert "Linear System Solver = iterative" in sif
        assert "Linear System Iterative Method = bicgstab2" in sif
        assert "Linear System Preconditioning = none" in sif
        assert "Linear System Symmetric = Logical True" in sif
        assert "Use Lagrange Gauge = Logical True" in sif
        assert "Lagrange Gauge Penalization Coefficient = Real 1.0" in sif
        assert "Use Tree Gauge = Logical False" in sif
        assert "Linear System Max Iterations = 5000" in sif
        assert "Linear System Convergence Tolerance = 1.0e-10" in sif


def test_cli_elmer_refusals_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = {
        "schema": SCHEMA,
        "name": "cli_elmer_uniform",
        "description": "Uniform field case for CLI tests",
        "sources": ["unit test"],
        "tolerance": 1e-6,
        "units": {"length": "m", "field": "T", "current": "A", "force": "N"},
        "frame": {"axis": "z", "symmetry": "none"},
        "components": [{"type": "uniform_field", "name": "bg", "h0": 0.02 / MU0}],
        "probes": [{"point": [0.0, 0.0, 0.0], "quantity": "B", "component": "z"}],
        "expected": [
            {
                "check": "uniform_Bz",
                "quantity": "Bz",
                "value": 0.02,
                "unit": "T",
                "tolerance": 1e-6,
                "source": "unit test",
            }
        ],
    }
    case_path = tmp_path / "uniform3d.json"
    case_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # --element-size refused with exit 1.
    rc = cli_main(["solve", str(case_path), "--engine", "elmer", "--element-size", "0.001"])
    cap = capsys.readouterr()
    assert rc == 1
    assert "--element-size does not apply to --engine elmer" in cap.err

    # --max-iterations is forwarded for run --engine elmer (positive integer required).
    rc = cli_main(
        ["run", str(case_path), "--engine", "elmer", "--max-iterations", "10", "--dry-run"]
    )
    cap = capsys.readouterr()
    assert rc == 0
    assert "would solve case" in cap.out

    with pytest.raises(SystemExit) as bad_max_iter:
        cli_main(["run", str(case_path), "--engine", "elmer", "--max-iterations", "0"])
    assert bad_max_iter.value.code == 2

    # solve --grid / --points / --format refused with exit 2.
    rc = cli_main(["solve", str(case_path), "--engine", "elmer", "--points", "0,0,0"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "--grid and --points are not supported with --engine elmer" in cap.err

    rc = cli_main(["solve", str(case_path), "--engine", "elmer", "--format", "json"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "--format is not supported with --engine elmer" in cap.err

    # run --dry-run accepts valid 3D case without Docker.
    rc = cli_main(["run", str(case_path), "--engine", "elmer", "--dry-run"])
    cap = capsys.readouterr()
    assert rc == 0
    assert "would solve case" in cap.out

    # solve validation refusal exits 2 with E_* code.
    axi_doc = dict(doc)
    axi_doc["frame"] = {"axis": "z"}
    axi_path = tmp_path / "uniform_axi.json"
    axi_path.write_text(json.dumps(axi_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rc = cli_main(["solve", str(axi_path), "--engine", "elmer"])
    cap = capsys.readouterr()
    assert rc == 2
    assert E_REQUIRES_FULL_3D in cap.err


def test_elmer_mesh_resolution_validation() -> None:
    assert ElmerEngine().mesh_resolution == 1
    for r in (1, 2, 3):
        assert ElmerEngine(mesh_resolution=r).mesh_resolution == r

    for bad in (0, -1, True, False, 1.5, "2", None):
        with pytest.raises(ValueError, match="mesh_resolution"):
            ElmerEngine(mesh_resolution=bad)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        ElmerEngine("scimulate/elmer:latest", False)  # type: ignore[misc]


def test_elmer_loop_mesh_resolution_refinement(tmp_path: Path) -> None:
    a = 0.01
    loop_case = Case(
        name="elmer_unit_loop_refine",
        description="3-probe loop refinement check",
        sources=("unit test",),
        components=(Coil(kind="loop", dims={"radius": a}, current=1.0, turns=1, name="loop"),),
        probes=(
            Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),
            Probe(point=(0.0, 0.0, 0.5 * a), quantity="B", component="z"),
            Probe(point=(0.0, 0.0, a), quantity="B", component="z"),
        ),
        expected=_expected_b(),
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    comp = loop_case.components[0]
    assert isinstance(comp, Coil)

    default_dir = tmp_path / "default"
    r1_dir = tmp_path / "r1"
    r2_dir = tmp_path / "r2"

    _info_default, _, _ = ElmerEngine(n_side=12)._prepare_loop(loop_case, comp, default_dir)
    info_r1, _, _ = ElmerEngine(n_side=12, mesh_resolution=1)._prepare_loop(loop_case, comp, r1_dir)
    info_r2, _, _ = ElmerEngine(n_side=12, mesh_resolution=2)._prepare_loop(loop_case, comp, r2_dir)

    for fname in ("mesh.header", "mesh.nodes", "mesh.elements", "mesh.boundary"):
        assert (default_dir / fname).read_bytes() == (r1_dir / fname).read_bytes()

    assert info_r1["nodes"] == 43549
    assert info_r1["elements"] == 41472
    assert info_r1["ring_elements"] == 384
    _verify_elmer_mesh_files(r1_dir)

    assert info_r2["nodes"] == 229451
    assert info_r2["elements"] == 222720
    assert info_r2["ring_elements"] == 3072
    _verify_elmer_mesh_files(r2_dir)

    # Verify near-field intervals <= 4*a are split while far-field intervals > 4*a are not.
    z_levels: set[float] = set()
    r_levels: set[float] = set()
    for line in (r2_dir / "mesh.nodes").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
        z_levels.add(round(z, 12))
        r_levels.add(round((x * x + y * y) ** 0.5, 12))

    assert round(0.5 * (3.00 * a + 3.80 * a), 12) in r_levels
    assert round(0.5 * (2.90 * a + 3.80 * a), 12) in z_levels
    assert round(0.5 * (5.00 * a + 6.50 * a), 12) not in r_levels
    assert round(0.5 * (5.00 * a + 6.50 * a), 12) not in z_levels
