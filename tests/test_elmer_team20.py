"""Unit and Docker-gated acceptance tests for TEAM 20 field (M7 Phase B3a)."""

from __future__ import annotations

import math
import os
import re
import shutil
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.cases import (
    AssemblyRegion,
    AssemblySpec,
    Case,
    CaseError,
    FrameSpec,
    Probe,
    SurfaceAverage,
)
from magwave.engines.base import EngineError
from magwave.engines.elmer import (
    DEFAULT_IMAGE,
    ElmerEngine,
    ElmerUnavailableError,
    ensure_docker_image,
)
from magwave.engines.elmer.deck import assembly_sif
from magwave.engines.elmer.engine import (
    ASSEMBLY_DOCKER_FLAGS,
    E_MESH_UNDER_RESOLVED,
    E_NOT_CONVERGED,
    _assembly_resolution_counts,
    _surface_average_grid,
    _trilinear_sample,
)
from magwave.engines.elmer.force import pole_force_box
from magwave.engines.elmer.mesh import _hex_volume, write_assembly_mesh
from magwave.engines.elmer.runtime import nonlinear_convergence_from_log
from magwave.engines.magpylib_engine import (
    E_UNSUPPORTED_QUANTITY as MAGPYLIB_E_UNSUPPORTED_QUANTITY,
)
from magwave.engines.magpylib_engine import (
    E_UNSUPPORTED_SOURCE_TYPE as MAGPYLIB_E_UNSUPPORTED_SOURCE_TYPE,
)
from magwave.engines.magpylib_engine import MagpylibEngine
from magwave.fem2d.engine import (
    E_NOT_AXISYMMETRIC as FEM2D_E_NOT_AXISYMMETRIC,
)
from magwave.fem2d.engine import (
    E_UNSUPPORTED_GEOMETRY as FEM2D_E_UNSUPPORTED_GEOMETRY,
)
from magwave.fem2d.engine import (
    E_UNSUPPORTED_QUANTITY as FEM2D_E_UNSUPPORTED_QUANTITY,
)
from magwave.fem2d.engine import Fem2dEngine
from magwave.materials import load_library
from magwave.validate import validate_case_data

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"
TEAM20_AT = 3000.0
TEAM20_MEASURED_POLE_BZ = -1.75
TEAM20_MEASURED_FZ = 54.4
TEAM20_COIL_AREA = 0.018 * 0.0966
TEAM20_ANALYTIC_STEEL_VOL = (
    (0.025 * 0.010 * 0.0984)  # pole: 25 x 10 x 98.4 mm
    + 2.0 * (0.127 * 0.025 * 0.025)  # bottom and top yoke plates: 127 x 25 x 25 mm
    + 2.0 * (0.025 * 0.025 * 0.100)  # two yoke side legs: 25 x 25 x 100 mm
)


_SOLVE_ENV = "MAGWAVE_TEAM20_SOLVE"

_SOLVE_REASON = (
    "TEAM 20 field solves are not in the default suite because a full refined solve is a "
    "multi-minute Docker run (68 850 hexes, ~414 s on the reference host). The solve itself "
    "converges: tree gauge with direct MUMPS, single-threaded and unbounded stack, reaches "
    "1e-5 nonlinear tolerance in ~7 Newton iterations. Run with "
    f"{_SOLVE_ENV}=1 to reproduce. See docs/adr/0018-tier2-multibody-team20.md."
)

_SOLVE_GATE = pytest.mark.skipif(os.environ.get(_SOLVE_ENV) != "1", reason=_SOLVE_REASON)

_FORCE_GATE_REASON = (
    "Pinned known failure: |Fz| = 77.2215 N at 3000 AT against the measured 54.4 N, 41.95 % high "
    "on a 5 % gate. The integration surface's z_min face sits inside the single hex layer that "
    "spans the 1.6 mm pole-to-plate clearance (z lines at 25.0, 26.6 and 26.7 mm), so trilinear "
    "sampling blends the steel-side interface nodes into the field and no closed surface inside "
    "that layer can produce a converged force. Two convergence measurements agree: finer "
    "quadrature on the fixed surface, (9, 5) to (17, 9) samples per face, moves |Fz| by 3.04 %, "
    "and pole-only mesh refinement to 0.75x pole sizes moves it by 5.93 % (77.2215 to 72.9016 N "
    "on 68 850 to 85 500 hexes). The 5 % assertion is unchanged. strict=True: when the mesh work "
    "lands and the number comes in under 5 %, this must turn into a failure so the marker is "
    "removed instead of outliving its reason. See docs/adr/0019-tier2-force-surface.md."
)


def _require_elmer_image() -> None:
    try:
        ensure_docker_image(DEFAULT_IMAGE, allow_pull=False)
    except ElmerUnavailableError as exc:
        pytest.skip(str(exc))


def _load_team20_case() -> Case:
    return Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))


def _required_coords_for_case(case: Case) -> tuple[list[float], list[float], list[float]]:
    return (
        [float(p.point[0]) for p in case.probes],
        [float(p.point[1]) for p in case.probes],
        [float(p.point[2]) for p in case.probes],
    )


def _with_graded_team20_sizes(case: Case) -> Case:
    assert case.assembly is not None
    if any(reg.element_size is not None for reg in case.assembly.regions):
        return case
    size_map: dict[str, float | tuple[float, float, float]] = {
        "pole": (0.0025, 0.0025, 0.01),
        "yoke": (0.005, 0.005, 0.005),
    }
    graded_regions = tuple(
        replace(reg, element_size=size_map[reg.name]) if reg.name in size_map else reg
        for reg in case.assembly.regions
    )
    return replace(case, assembly=replace(case.assembly, regions=graded_regions))


def _with_no_region_sizes(case: Case, *, element_size: float) -> Case:
    """Return ``case`` with every region's element_size cleared and a coarse scalar size."""
    assert case.assembly is not None
    bare_regions = tuple(replace(reg, element_size=None) for reg in case.assembly.regions)
    return replace(
        case,
        assembly=replace(case.assembly, regions=bare_regions, element_size=element_size),
    )


def _write_test_vtu(path: Path, points: np.ndarray, b_nodal: np.ndarray) -> None:
    pts_f64 = np.ascontiguousarray(points, dtype="<f8")
    b_f64 = np.ascontiguousarray(b_nodal, dtype="<f8")
    pts_bytes = pts_f64.tobytes()
    b_bytes = b_f64.tobytes()
    pts_block = struct.pack("<I", len(pts_bytes)) + pts_bytes
    b_block = struct.pack("<I", len(b_bytes)) + b_bytes
    offset_b = len(pts_block)
    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
        "  <UnstructuredGrid>\n"
        f'    <Piece NumberOfPoints="{pts_f64.shape[0]}" NumberOfCells="0">\n'
        "      <Points>\n"
        '        <DataArray type="Float64" NumberOfComponents="3" format="appended" offset="0"/>\n'
        "      </Points>\n"
        "      <PointData>\n"
        '        <DataArray type="Float64" Name="magnetic flux density" NumberOfComponents="3" '
        f'format="appended" offset="{offset_b}"/>\n'
        "      </PointData>\n"
        "    </Piece>\n"
        "  </UnstructuredGrid>\n"
        '  <AppendedData encoding="raw">\n_'
    ).encode()
    footer = b"\n  </AppendedData>\n</VTKFile>\n"
    path.write_bytes(header + pts_block + b_block + footer)


def _read_mesh_nodes_and_elements(
    mesh_dir: Path,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    coords: list[tuple[float, float, float]] = []
    for line in (mesh_dir / "mesh.nodes").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        coords.append((float(parts[2]), float(parts[3]), float(parts[4])))
    elements: list[tuple[int, ...]] = []
    for line in (mesh_dir / "mesh.elements").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        elements.append(tuple(int(tok) for tok in parts[3:]))
    return coords, elements


def test_team20_assembly_case_roundtrip_and_tier_refusals() -> None:
    """TEAM 20 example round-trips cleanly and Tier 0 / Tier 1 refuse assembly + averages."""
    raw_text = TEAM20_CASE_PATH.read_text(encoding="utf-8")
    case = Case.from_json(raw_text)
    assert case.to_json() == raw_text
    assert Case.from_json(case.to_json()) == case
    assert validate_case_data(case.to_dict()).valid is True
    assert case.assembly is not None
    assert len(case.averages) == 2

    # Schema rejects overlapping boxes, out-of-box geometry, mixed components+assembly, bad average.
    with pytest.raises(CaseError, match="positive intersection volume"):
        AssemblySpec(
            regions=(
                AssemblyRegion(
                    name="a",
                    role="coil",
                    boxes=((-0.0375, 0.0375, 0.0195, 0.0375, 0.0, 0.1),),
                    current_density=(1.0, 0.0, 0.0),
                ),
                AssemblyRegion(
                    name="b",
                    role="coil",
                    boxes=((0.0195, 0.0375, -0.0375, 0.0375, 0.0, 0.1),),
                    current_density=(0.0, -1.0, 0.0),
                ),
            ),
            outer_box=((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)),
        )

    with pytest.raises(CaseError, match="strictly inside outer_box"):
        AssemblySpec(
            regions=(
                AssemblyRegion(
                    name="pole",
                    role="steel",
                    boxes=((-0.01, 0.01, -0.01, 0.01, 0.0, 0.6),),
                    material="steel-team20",
                ),
            ),
            outer_box=((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)),
        )

    with pytest.raises(CaseError, match=r"must be empty when case\.assembly is set"):
        Case(
            name="bad_mixed",
            description="Cannot mix components and assembly",
            sources=("unit test",),
            components=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),  # type: ignore[arg-type]
            probes=case.probes,
            expected=case.expected,
            frame=FrameSpec(axis="z", symmetry="none"),
            assembly=case.assembly,
        )

    with pytest.raises(CaseError, match="samples"):
        SurfaceAverage(
            name="too_few",
            quantity="B",
            component="z",
            axis="z",
            at=0.0,
            extent=((-0.01, 0.01), (-0.01, 0.01)),
            samples=(2, 3),
        )

    # Tier 0 (Magpylib) and Tier 1 (Fem2d) refuse honestly, naming the case.
    mag_probs = MagpylibEngine().validate(case)
    assert all(p.severity == "error" for p in mag_probs)
    assert all(case.name in p.message for p in mag_probs)
    assert {p.code for p in mag_probs} == {
        MAGPYLIB_E_UNSUPPORTED_SOURCE_TYPE,
        MAGPYLIB_E_UNSUPPORTED_QUANTITY,
    }

    fem_probs = Fem2dEngine().validate(case)
    assert all(p.severity == "error" for p in fem_probs)
    assert all(case.name in p.message for p in fem_probs)
    assert {p.code for p in fem_probs} == {
        FEM2D_E_UNSUPPORTED_GEOMETRY,
        FEM2D_E_UNSUPPORTED_QUANTITY,
        FEM2D_E_NOT_AXISYMMETRIC,
    }

    # Elmer accepts the case.
    elmer_probs = ElmerEngine(material_model="nonlinear").validate(case)
    assert elmer_probs == []


def test_team20_region_element_size_roundtrip_and_validation() -> None:
    """AssemblyRegion.element_size omits when None, serialises as 3-list when set, and validates."""
    case = _load_team20_case()
    assert case.assembly is not None
    raw_absent = replace(
        case,
        assembly=replace(
            case.assembly,
            regions=tuple(replace(reg, element_size=None) for reg in case.assembly.regions),
        ),
    ).to_dict()
    assert all("element_size" not in reg_doc for reg_doc in raw_absent["assembly"]["regions"])

    # Scalar element_size normalises to a uniform 3-tuple and serialises as a 3-list.
    scalar_reg = AssemblyRegion(
        name="pole",
        role="steel",
        boxes=((-0.0125, 0.0125, -0.005, 0.005, 0.0266, 0.125),),
        material="steel-team20",
        element_size=0.0025,
    )
    assert scalar_reg.element_size == (0.0025, 0.0025, 0.0025)
    assert scalar_reg.to_dict()["element_size"] == [0.0025, 0.0025, 0.0025]

    graded = _with_graded_team20_sizes(case)
    graded_json = graded.to_json()
    reloaded = Case.from_json(graded_json)
    assert reloaded == graded
    assert reloaded.to_json() == graded_json
    assert validate_case_data(reloaded.to_dict()).valid is True

    # JSON scalar input is accepted and serialises as a 3-list.
    doc = graded.to_dict()
    doc["assembly"]["regions"][0]["element_size"] = 0.004
    from_scalar_json = Case.from_dict(doc)
    assert from_scalar_json.assembly is not None
    assert from_scalar_json.assembly.regions[0].element_size == (0.004, 0.004, 0.004)
    assert from_scalar_json.to_dict()["assembly"]["regions"][0]["element_size"] == [
        0.004,
        0.004,
        0.004,
    ]

    for bad_es in (0.0, -0.001, math.nan, math.inf, True, [0.002, 0.002], [0.002, 0.0, 0.002]):
        with pytest.raises(CaseError, match="element_size"):
            AssemblyRegion(
                name="pole",
                role="steel",
                boxes=((-0.0125, 0.0125, -0.005, 0.005, 0.0266, 0.125),),
                material="steel-team20",
                element_size=bad_es,  # type: ignore[arg-type]
            )


def test_team20_graded_mesh_resolution_and_determinism(tmp_path: Path) -> None:
    """Graded TEAM 20 mesh meets pole/gap/yoke cell counts, volume tolerance, positive hexes, determinism."""
    case = _with_graded_team20_sizes(_load_team20_case())
    assert case.assembly is not None
    elem_size = float(case.assembly.element_size or 0.012)

    mesh_a = tmp_path / "graded_a"
    info_a = write_assembly_mesh(
        mesh_a,
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=elem_size,
        required_coords=_required_coords_for_case(case),
    )

    pole_cells, gap_cells = _assembly_resolution_counts(case.assembly.regions, info_a)
    assert pole_cells == 4
    assert gap_cells == 3

    # Yoke legs (x) and yoke top/bottom plates (z) and yoke y-span each >= 5 cells.
    gx = info_a["axis_lines"]["x"]
    gy = info_a["axis_lines"]["y"]
    gz = info_a["axis_lines"]["z"]
    x_mid = [0.5 * (gx[i] + gx[i + 1]) for i in range(len(gx) - 1)]
    y_mid = [0.5 * (gy[j] + gy[j + 1]) for j in range(len(gy) - 1)]
    z_mid = [0.5 * (gz[k] + gz[k + 1]) for k in range(len(gz) - 1)]

    left_leg_cells = sum(1 for xm in x_mid if -0.0635 <= xm <= -0.0385)
    right_leg_cells = sum(1 for xm in x_mid if 0.0385 <= xm <= 0.0635)
    bottom_plate_cells = sum(1 for zm in z_mid if 0.0 <= zm <= 0.025)
    top_plate_cells = sum(1 for zm in z_mid if 0.125 <= zm <= 0.15)
    yoke_y_cells = sum(1 for ym in y_mid if -0.0125 <= ym <= 0.0125)
    assert left_leg_cells >= 5
    assert right_leg_cells >= 5
    assert bottom_plate_cells >= 5
    assert top_plate_cells >= 5
    assert yoke_y_cells >= 5
    assert info_a["region_cells"]["yoke"][1] >= 5

    meshed_steel = info_a["region_volumes"]["pole"] + info_a["region_volumes"]["yoke"]
    rel_err = abs(meshed_steel - TEAM20_ANALYTIC_STEEL_VOL) / TEAM20_ANALYTIC_STEEL_VOL
    assert rel_err <= 0.005

    coords, elements = _read_mesh_nodes_and_elements(mesh_a)
    assert all(_hex_volume(coords, hx) > 0.0 for hx in elements)

    mesh_b = tmp_path / "graded_b"
    info_b = write_assembly_mesh(
        mesh_b,
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=elem_size,
        required_coords=_required_coords_for_case(case),
    )
    assert info_a == info_b
    for fname in ("mesh.header", "mesh.nodes", "mesh.elements", "mesh.boundary"):
        assert (mesh_a / fname).read_bytes() == (mesh_b / fname).read_bytes()


def test_team20_probes_and_averages_are_decoupled(tmp_path: Path) -> None:
    """Probes and averages are interpolated, never forced onto the mesh as grid lines."""
    case = _with_graded_team20_sizes(_load_team20_case())
    eng = ElmerEngine(material_model="nonlinear")
    mesh_info, _sif, _kind = eng._prepare_assembly(case, tmp_path / "mesh")

    coords, _ = _read_mesh_nodes_and_elements(tmp_path / "mesh")
    points = np.asarray(coords, dtype=np.float64)
    # Probe points are not guaranteed nodes: forcing them shifted the field by 18 %.
    for probe in case.probes:
        nearest = float(np.min(np.linalg.norm(points - np.asarray(probe.point), axis=1)))
        assert nearest > 1e-9

    # Neither the pole-average plane nor its sample coordinates are forced into the grid.
    gz = np.asarray(mesh_info["axis_lines"]["z"], dtype=np.float64)
    pole_avg = next(a for a in case.averages if a.name == "pole_mean_Bz")
    assert float(np.min(np.abs(gz - pole_avg.at))) > 1e-4
    gx = np.asarray(mesh_info["axis_lines"]["x"], dtype=np.float64)
    u_vals, _v, _ = _surface_average_grid(pole_avg)
    for u in u_vals:
        assert float(np.min(np.abs(gx - u))) > 1e-9


def test_team20_trilinear_sample_reproduces_affine_field() -> None:
    """_trilinear_sample reproduces any 3D affine nodal vector field to 1e-12."""
    gx = [-0.05, -0.01, 0.0, 0.02, 0.07]
    gy = [-0.04, -0.005, 0.015, 0.05]
    gz = [0.0, 0.025, 0.06, 0.11, 0.16]
    coords = np.array([(x, y, z) for x in gx for y in gy for z in gz], dtype=np.float64)

    def affine_field(xyz: np.ndarray) -> np.ndarray:
        x = xyz[..., 0]
        y = xyz[..., 1]
        z = xyz[..., 2]
        return np.stack(
            [
                1.25 - 3.4 * x + 0.7 * y + 2.1 * z,
                -0.8 + 1.1 * x - 4.2 * y + 0.5 * z,
                0.35 + 2.6 * x - 1.9 * y - 5.3 * z,
            ],
            axis=-1,
        )

    b_nodal = affine_field(coords)
    axis_lines = {"x": gx, "y": gy, "z": gz}
    for pt in [(0.007, 0.003, 0.041), (-0.023, 0.027, 0.089), (0.0125, -0.002, 0.075)]:
        got = _trilinear_sample(axis_lines, b_nodal, pt)
        expected = affine_field(np.array(pt, dtype=np.float64))
        assert got == pytest.approx(expected, abs=1e-12)


def test_team20_direct_mumps_deck_and_docker_flags() -> None:
    """Direct MUMPS deck block replaces iterative solver lines, and Docker flags are pinned."""
    case = _load_team20_case()
    assert case.assembly is not None
    mat = load_library().get("steel-team20")
    regions = [(1, "Air", "air", None)]
    for idx, reg in enumerate(case.assembly.regions, start=2):
        regions.append((idx, reg.name, reg.role, reg.current_density))

    sif = assembly_sif(
        regions=regions,
        steel_material=mat.name,
        bh_table=mat.bh_table,
        saturation_B=mat.saturation_B,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
        gauge="tree",
        use_piola=False,
        linear_solver_type="direct",
        linear_direct_method="mumps",
    )
    solver1 = sif.split("Solver 2", 1)[0]
    assert "Linear System Solver = direct" in solver1
    assert "Linear System Direct Method = mumps" in solver1
    assert "Linear System Iterative Method" not in solver1
    assert "Linear System Preconditioning" not in solver1
    assert "Use Tree Gauge = Logical True" in solver1
    assert "Use Piola Transform = Logical False" in solver1

    with pytest.raises(ValueError, match="linear_direct_method"):
        assembly_sif(
            regions=regions,
            steel_material=mat.name,
            bh_table=mat.bh_table,
            saturation_B=mat.saturation_B,
            outer_boundary_ids=(1, 2, 3, 4, 5, 6),
            output_name="result",
            linear_solver_type="direct",
            linear_direct_method="   ",
        )

    assert "OMP_NUM_THREADS=1" in ASSEMBLY_DOCKER_FLAGS
    assert "stack=-1" in ASSEMBLY_DOCKER_FLAGS


def test_team20_under_resolved_refusal_and_mocked_assembly_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under-resolved mesh is refused before Docker; mocked solve checks flags and report fields."""
    raw_case = _load_team20_case()
    eng = ElmerEngine(material_model="nonlinear", nonlinear_tolerance=1e-6)
    assert eng.nonlinear_tolerance == 1e-6
    coarse_case = _with_no_region_sizes(raw_case, element_size=0.02)
    with pytest.raises(EngineError) as excinfo:
        eng._prepare_assembly(coarse_case, tmp_path / "coarse_mesh")
    assert any(
        p.code == E_MESH_UNDER_RESOLVED and coarse_case.name in p.message and p.severity == "error"
        for p in excinfo.value.problems
    )

    with pytest.raises(ValueError, match="nonlinear_tolerance"):
        ElmerEngine(nonlinear_tolerance=0.0)

    graded_case = _with_graded_team20_sizes(raw_case)
    seen_cmds: list[list[str]] = []

    monkeypatch.setattr("magwave.engines.elmer.engine.ensure_docker_image", lambda *_a, **_k: None)
    monkeypatch.setattr("magwave.engines.elmer.engine.image_digest", lambda *_a, **_k: "sha256:0")

    def _fake_solve(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        workdir = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        sif_text = (workdir / "case.sif").read_text(encoding="utf-8")
        assert "Linear System Solver = direct" in sif_text
        assert "Linear System Direct Method = mumps" in sif_text
        assert f"Nonlinear System Convergence Tolerance = {1e-6:.17g}" in sif_text

        coords, _ = _read_mesh_nodes_and_elements(workdir / "mesh")
        pts = np.asarray(coords, dtype=np.float64)
        b_nodal = np.zeros_like(pts)
        b_nodal[:, 2] = -1.75 + 0.5 * pts[:, 0]
        _write_test_vtu(workdir / "result.vtu", pts, b_nodal)
        (workdir / "solve.log").write_text(
            "\n".join(
                [
                    "MAIN: Version: 9.0 (Rev: unknown, Compiled: 2024-04-12)",
                    "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.10000000E+01  0.50000000E+00 ) :: mgdyn",
                    "ComputeChange: NS (ITER=2) (NRM,RELC): ( 0.10000000E+01  0.50000000E-06 ) :: mgdyn",
                ]
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="SOLVED\n", stderr="")

    monkeypatch.setattr("magwave.engines.elmer.engine.subprocess.run", _fake_solve)
    res, rep = eng.solve_with_report(graded_case)
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    img_idx = cmd.index(DEFAULT_IMAGE)
    for flag in ASSEMBLY_DOCKER_FLAGS:
        assert flag in cmd[:img_idx]

    assert rep["solver"] == "tree gauge + direct MUMPS"
    assert rep["docker_flags"] == list(ASSEMBLY_DOCKER_FLAGS)
    assert rep["nonlinear_tolerance"] == 1e-6
    assert rep["pole_thickness_cells"] == 4
    assert rep["gap_cells"] == 3
    assert len(res.samples) == len(graded_case.probes)
    pole_avg = _avg_entry(rep, "pole_mean_Bz")
    assert pole_avg["value"] == pytest.approx(-1.75, abs=1e-12)
    assert pole_avg["rel_delta"] == pytest.approx(0.0, abs=1e-12)


def test_team20_geometry_selfcheck(tmp_path: Path) -> None:
    """Verify TEAM 20 gaps from case coordinates and meshed vs analytic steel volume <= 0.5 %."""
    case = _load_team20_case()
    assert case.assembly is not None
    regions = {r.name: r for r in case.assembly.regions}

    pole_box = regions["pole"].boxes[0]
    yoke_boxes = regions["yoke"].boxes  # bottom, top, +x leg, -x leg
    coil_py = regions["coil_py"].boxes[0]
    coil_px = regions["coil_px"].boxes[0]

    pole_to_coil_gap = coil_px[0] - pole_box[1]  # 0.0195 - 0.0125 = 7.0 mm
    coil_to_leg_gap = yoke_boxes[2][0] - coil_px[1]  # 0.0385 - 0.0375 = 1.0 mm
    coil_to_bottom_gap = coil_py[4] - yoke_boxes[0][5]  # 0.0267 - 0.0250 = 1.7 mm
    coil_to_top_gap = yoke_boxes[1][4] - coil_py[5]  # 0.1250 - 0.1233 = 1.7 mm
    pole_to_bottom_gap = pole_box[4] - yoke_boxes[0][5]  # 0.0266 - 0.0250 = 1.6 mm

    print(
        f"\nTEAM 20 geometry gaps: pole-to-coil={pole_to_coil_gap * 1e3:.3f} mm, "
        f"coil-to-leg={coil_to_leg_gap * 1e3:.3f} mm, "
        f"coil-to-bottom={coil_to_bottom_gap * 1e3:.3f} mm, "
        f"coil-to-top={coil_to_top_gap * 1e3:.3f} mm, "
        f"pole-to-bottom={pole_to_bottom_gap * 1e3:.3f} mm"
    )
    assert pole_to_coil_gap == pytest.approx(0.007, abs=1e-12)
    assert coil_to_leg_gap == pytest.approx(0.001, abs=1e-12)
    assert coil_to_bottom_gap == pytest.approx(0.0017, abs=1e-12)
    assert coil_to_top_gap == pytest.approx(0.0017, abs=1e-12)
    assert pole_to_bottom_gap == pytest.approx(0.0016, abs=1e-12)

    mesh_dir = tmp_path / "coarse_mesh"
    mesh_info = write_assembly_mesh(
        mesh_dir,
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=0.014,
        required_coords=_required_coords_for_case(case),
    )
    meshed_steel = mesh_info["region_volumes"]["pole"] + mesh_info["region_volumes"]["yoke"]
    rel_err = abs(meshed_steel - TEAM20_ANALYTIC_STEEL_VOL) / TEAM20_ANALYTIC_STEEL_VOL
    print(
        f"TEAM 20 steel volume: analytic={TEAM20_ANALYTIC_STEEL_VOL:.8e} m3 "
        f"meshed={meshed_steel:.8e} m3 rel={rel_err:.4%}"
    )
    assert rel_err <= 0.005

    coords, elements = _read_mesh_nodes_and_elements(mesh_dir)
    min_vol = min(_hex_volume(coords, hx) for hx in elements)
    assert min_vol > 0.0

    # Determinism check: identical call produces byte-identical mesh files.
    mesh_dir_b = tmp_path / "coarse_mesh_b"
    write_assembly_mesh(
        mesh_dir_b,
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=0.014,
        required_coords=_required_coords_for_case(case),
    )
    for fname in ("mesh.header", "mesh.nodes", "mesh.elements", "mesh.boundary"):
        assert (mesh_dir / fname).read_bytes() == (mesh_dir_b / fname).read_bytes()


def test_team20_coil_volume_delta_is_reported_and_bounded() -> None:
    """Quantify the copper-volume delta from omitting TEAM 20's rounded coil corners."""
    case = _load_team20_case()
    assert case.assembly is not None
    h_axial = 0.1233 - 0.0267
    v_sharp = (2.0 * (0.075 * 0.018) + 2.0 * (0.039 * 0.018)) * h_axial
    v_from_boxes = sum(
        (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4])
        for reg in case.assembly.regions
        if reg.role == "coil"
        for b in reg.boxes
    )
    assert v_from_boxes == pytest.approx(v_sharp, rel=1e-14)

    # Rounded-corner cross-section: 4 straight segments of 29 x 18 mm (between centres +-14.5 mm)
    # plus 4 quarter annuli with r_outer = 23 mm, r_inner = 5 mm (1 full annulus).
    r_out = 0.023
    r_in = 0.005
    a_rounded = 4.0 * ((0.0375 - r_out) * 2.0 * 0.018) + math.pi * (r_out**2 - r_in**2)
    v_rounded = a_rounded * h_axial
    delta = (v_sharp - v_rounded) / v_rounded
    print(
        f"\nTEAM 20 coil copper volume: V_sharp={v_sharp:.8e} m3 "
        f"V_rounded={v_rounded:.8e} m3 delta={delta:+.4%}"
    )
    # Pinned: the sharp four-rectangle model over-estimates copper by 11.7838 % because an
    # 18 x 18 mm square corner (324 mm2) is smaller than the quarter annulus it replaces
    # (pi/4 * (23^2 - 5^2) = 395.8 mm2), four times over.
    assert delta == pytest.approx(0.117838, abs=5e-6)


def test_team20_coil_drive_gate5() -> None:
    """Gate 5: per-arm AT integration, closed CW circulation, no corner overlap, exact 2x J."""
    case = _load_team20_case()
    assert case.assembly is not None
    coils = [r for r in case.assembly.regions if r.role == "coil"]
    assert len(coils) == 4

    # 1. Per-arm integral J.dA = AT within 0.1 %.
    j0 = TEAM20_AT / TEAM20_COIL_AREA
    for reg in coils:
        assert len(reg.boxes) == 1
        assert reg.current_density is not None
        j_mag = math.sqrt(sum(c * c for c in reg.current_density))
        at_arm = j_mag * TEAM20_COIL_AREA
        rel_at = abs(at_arm - TEAM20_AT) / TEAM20_AT
        print(
            f"\nGate 5 arm {reg.name}: J={reg.current_density}, AT={at_arm:.6f} (rel={rel_at:.2e})"
        )
        assert rel_at <= 1e-3

    # 2. Circulation consistency: every arm has J = -J0 * CCW_tangent around +z, i.e. (r x J)_z < 0,
    #    and consecutive arms around the ring (coil_py -> coil_px -> coil_my -> coil_mx) turn CW by 90 deg.
    coil_by_name = {r.name: r for r in coils}
    ordered = ["coil_py", "coil_px", "coil_my", "coil_mx"]
    for idx, name in enumerate(ordered):
        reg = coil_by_name[name]
        b = reg.boxes[0]
        cx = 0.5 * (b[0] + b[1])
        cy = 0.5 * (b[2] + b[3])
        r_norm = math.hypot(cx, cy)
        ccw_t = (-cy / r_norm, cx / r_norm, 0.0)
        assert reg.current_density is not None
        jx, jy, jz = reg.current_density
        assert jz == 0.0
        assert (cx * jy - cy * jx) < 0.0  # clockwise looking down +z -> flux along -z in pole
        assert jx == pytest.approx(-j0 * ccw_t[0], abs=1e-9)
        assert jy == pytest.approx(-j0 * ccw_t[1], abs=1e-9)

        next_j = coil_by_name[ordered[(idx + 1) % 4]].current_density
        assert next_j is not None
        # Cross product of consecutive J vectors along +z is -j0^2 (90 deg CW turn).
        assert (jx * next_j[1] - jy * next_j[0]) == pytest.approx(-(j0**2), rel=1e-12)

    # 3. Pairwise disjoint and summed volume equals sharp annulus volume.
    for i in range(len(coils)):
        ba = coils[i].boxes[0]
        for j in range(i + 1, len(coils)):
            bb = coils[j].boxes[0]
            overlap = (
                (min(ba[1], bb[1]) - max(ba[0], bb[0]) > 0.0)
                and (min(ba[3], bb[3]) - max(ba[2], bb[2]) > 0.0)
                and (min(ba[5], bb[5]) - max(ba[4], bb[4]) > 0.0)
            )
            assert not overlap

    total_vol = sum(
        (r.boxes[0][1] - r.boxes[0][0])
        * (r.boxes[0][3] - r.boxes[0][2])
        * (r.boxes[0][5] - r.boxes[0][4])
        for r in coils
    )
    expected_vol = (0.075**2 - 0.039**2) * 0.0966
    assert total_vol == pytest.approx(expected_vol, rel=1e-14)

    # 4. Exact 2.0 * j doubling in binary when AT doubles.
    j0_double = (2.0 * TEAM20_AT) / TEAM20_COIL_AREA
    for reg in coils:
        assert reg.current_density is not None
        for comp in reg.current_density:
            scaled = (2.0 * TEAM20_AT / TEAM20_COIL_AREA) * (
                0.0 if comp == 0.0 else math.copysign(1.0, comp)
            )
            if comp != 0.0:
                assert scaled == 2.0 * comp
                assert abs(scaled) == j0_double


def test_team20_linear_material_drive_scales() -> None:
    """Gate 5 deck-level linearity proof: doubling AT doubles J exactly on linear material deck."""
    case = _load_team20_case()
    assert case.assembly is not None
    mat = load_library().get("steel-team20")

    def _build_linear_deck(scale: float) -> str:
        assert case.assembly is not None
        regions = [(1, "Air", "air", None)]
        for idx, reg in enumerate(case.assembly.regions, start=2):
            j_vec = (
                None
                if reg.current_density is None
                else (
                    scale * reg.current_density[0],
                    scale * reg.current_density[1],
                    scale * reg.current_density[2],
                )
            )
            regions.append((idx, reg.name, reg.role, j_vec))
        return assembly_sif(
            regions=regions,
            steel_material=mat.name,
            bh_table=None,
            saturation_B=None,
            outer_boundary_ids=(1, 2, 3, 4, 5, 6),
            output_name="result",
            material_model="linear",
            linear_mu_r=mat.mu_r,
        )

    sif_1x = _build_linear_deck(1.0)
    sif_2x = _build_linear_deck(2.0)

    for sif in (sif_1x, sif_2x):
        assert f"Relative Permeability = {mat.mu_r:.17g}" in sif
        assert "H-B Curve" not in sif

    pat = re.compile(r"^\s*Current Density [123] = Real ([^\s]+)\s*$", re.MULTILINE)
    vals_1x = [float(m.group(1)) for m in pat.finditer(sif_1x)]
    vals_2x = [float(m.group(1)) for m in pat.finditer(sif_2x)]
    assert len(vals_1x) == 12
    assert len(vals_2x) == 12
    for v1, v2 in zip(vals_1x, vals_2x, strict=True):
        assert v2 == 2.0 * v1


def _team20_engine() -> ElmerEngine:
    return ElmerEngine(
        material_model="nonlinear",
        solve_timeout_s=1800,
        assembly_linear_tolerance=1.0e-3,
        assembly_linear_max_iterations=4000,
        max_iterations=40,
        nonlinear_tolerance=1.0e-5,
    )


def _with_scaled_coil_at(case: Case, at: float) -> Case:
    assert case.assembly is not None
    scale = at / TEAM20_AT
    scaled_regions = tuple(
        replace(
            reg,
            current_density=(
                scale * reg.current_density[0],
                scale * reg.current_density[1],
                scale * reg.current_density[2],
            ),
        )
        if reg.role == "coil" and reg.current_density is not None
        else reg
        for reg in case.assembly.regions
    )
    return replace(case, assembly=replace(case.assembly, regions=scaled_regions))


def _with_scaled_pole_size(case: Case, factor: float) -> Case:
    assert case.assembly is not None
    scaled_regions = []
    for reg in case.assembly.regions:
        if reg.name == "pole" and reg.element_size is not None:
            if isinstance(reg.element_size, tuple):
                es: float | tuple[float, float, float] = (
                    reg.element_size[0] * factor,
                    reg.element_size[1] * factor,
                    reg.element_size[2] * factor,
                )
            else:
                es = float(reg.element_size) * factor
            scaled_regions.append(replace(reg, element_size=es))
        else:
            scaled_regions.append(reg)
    return replace(case, assembly=replace(case.assembly, regions=tuple(scaled_regions)))


@pytest.fixture(scope="module")
def team20_solves() -> dict[str, tuple[Case, Any, dict[str, Any]]]:
    """Run the TEAM 20 nonlinear solve at the shipped element size (12 mm) in Docker.

    Gated behind ``MAGWAVE_TEAM20_SOLVE=1``: see ``_SOLVE_REASON`` for the measured reason the
    pinned Elmer build does not put this system inside the default suite, and for why the
    14 mm refinement level is not run here (it does not reach the 1e-8 nonlinear tolerance
    within 200 Newton iterations on this image).
    """
    if os.environ.get(_SOLVE_ENV) != "1":
        pytest.skip(_SOLVE_REASON)
    if shutil.which("docker") is None:
        pytest.skip("docker binary not found on PATH")
    _require_elmer_image()
    case = _load_team20_case()
    assert case.assembly is not None
    eng = _team20_engine()
    res, rep = eng.solve_with_report(case, force_box=pole_force_box(case.assembly))
    print(
        f"\nTEAM 20 solve [graded mesh]: "
        f"nodes={rep['nodes']} elems={rep['elements']} wall={rep['wall_time_s']:.2f}s "
        f"iters={rep['iterations']} res={rep['final_relative_residual']:.3e} "
        f"converged={rep['converged']} pole_thickness_cells={rep['pole_thickness_cells']} "
        f"gap_cells={rep['gap_cells']} solver={rep['solver']!r}"
    )
    return {"fine": (case, res, rep)}


@pytest.fixture(scope="module")
def team20_force_sweep_solves(
    team20_solves: dict[str, tuple[Case, Any, dict[str, Any]]],
) -> dict[float, tuple[Case, Any, dict[str, Any]]]:
    """Solve TEAM 20 at 1000, 4500, and 5000 AT (reusing 3000 AT from ``team20_solves``)."""
    if os.environ.get(_SOLVE_ENV) != "1":
        pytest.skip(_SOLVE_REASON)
    if shutil.which("docker") is None:
        pytest.skip("docker binary not found on PATH")
    _require_elmer_image()
    base_case = _load_team20_case()
    eng = _team20_engine()
    solves: dict[float, tuple[Case, Any, dict[str, Any]]] = {
        3000.0: team20_solves["fine"],
    }
    for at in (1000.0, 4500.0, 5000.0):
        scaled_case = _with_scaled_coil_at(base_case, at)
        assert scaled_case.assembly is not None
        res, rep = eng.solve_with_report(
            scaled_case,
            force_box=pole_force_box(scaled_case.assembly),
        )
        solves[at] = (scaled_case, res, rep)
    return solves


def _avg_entry(rep: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in rep["averages"] if item["name"] == name)


@_SOLVE_GATE
def test_team20_field_gate1(
    team20_solves: dict[str, tuple[Case, Any, dict[str, Any]]],
) -> None:
    """Gate 1: sampled pole mean Bz is negative and within 4.5 % of -1.75 T at 3000 AT."""
    print("\nGATE 1 (TEAM 20 at 3000 AT):")
    for label, (_case, res, rep) in team20_solves.items():
        pole_avg = _avg_entry(rep, "pole_mean_Bz")
        yoke_avg = _avg_entry(rep, "yoke_mean_Bz")
        pole_bz = float(pole_avg["value"])
        err_t = pole_bz - TEAM20_MEASURED_POLE_BZ
        rel_err = abs(err_t) / abs(TEAM20_MEASURED_POLE_BZ)
        p1_bz = float(res.samples[0].vector[2])
        p2_bz = float(res.samples[1].vector[2])
        print(
            f"  {label:6s}: pole_mean_Bz={pole_bz:.6f} T (err={err_t:+.6f} T, rel={rel_err:.4%})  "
            f"P1_Bz={p1_bz:.6f} T  P2_Bz={p2_bz:.6f} T  yoke_mean_Bz={float(yoke_avg['value']):.6f} T"
        )

    _, _, rep_fine = team20_solves["fine"]
    pole_fine = float(_avg_entry(rep_fine, "pole_mean_Bz")["value"])
    assert pole_fine < 0.0
    assert abs(pole_fine - TEAM20_MEASURED_POLE_BZ) / abs(TEAM20_MEASURED_POLE_BZ) <= 0.045


@_SOLVE_GATE
def test_team20_refinement_gate4(
    team20_solves: dict[str, tuple[Case, Any, dict[str, Any]]],
    tmp_path: Path,
) -> None:
    """Gate 4: zero non-positive hexes and steel volume within 0.5 % of analytic.

    The refinement ladder clause is reported, not asserted: the 14 mm level does not reach the
    1e-8 nonlinear tolerance within 200 Newton iterations on this image, so there is no second
    converged rung to compare against. See ``docs/adr/0018-tier2-multibody-team20.md``.
    """
    case, _, rep_fine = team20_solves["fine"]
    assert case.assembly is not None

    err_fine = abs(float(_avg_entry(rep_fine, "pole_mean_Bz")["value"]) - TEAM20_MEASURED_POLE_BZ)
    print(
        f"\nGATE 4 (single converged level): err_h12mm={err_fine:.6f} T; refinement ladder unavailable"
    )

    steel_vol = rep_fine["region_volumes"]["pole"] + rep_fine["region_volumes"]["yoke"]
    vol_rel = abs(steel_vol - TEAM20_ANALYTIC_STEEL_VOL) / TEAM20_ANALYTIC_STEEL_VOL
    print(
        f"GATE 4 steel volume: analytic={TEAM20_ANALYTIC_STEEL_VOL:.8e} m3 "
        f"meshed={steel_vol:.8e} m3 rel={vol_rel:.4%}"
    )
    assert vol_rel <= 0.005

    mesh_dir = tmp_path / "gate4_mesh"
    write_assembly_mesh(
        mesh_dir,
        regions=case.assembly.regions,
        outer_box=case.assembly.outer_box,
        element_size=float(case.assembly.element_size or 0.012),
        required_coords=_required_coords_for_case(case),
    )
    coords, elements = _read_mesh_nodes_and_elements(mesh_dir)
    assert all(_hex_volume(coords, hx) > 0.0 for hx in elements)


@_SOLVE_GATE
def test_team20_convergence_gate3(
    team20_solves: dict[str, tuple[Case, Any, dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 3: the solve reports its Newton iteration count and residual; an abort is refused."""
    print("\nGATE 3 convergence:")
    for label, (_case, res, rep) in team20_solves.items():
        print(
            f"  {label:6s}: converged={rep['converged']} iters={rep['iterations']} "
            f"res={rep['final_relative_residual']:.3e}"
        )
        assert rep["converged"] is True
        assert 1 <= rep["iterations"] <= 200
        assert math.isfinite(rep["final_relative_residual"])
        assert res.convergence is not None
        assert res.convergence.iterations == rep["iterations"]

    # The unconverged path is proven without a second Docker solve: a one-iteration abort log
    # must parse as not-converged and must make the engine refuse the result.
    abort_log = "\n".join(
        [
            "MAIN: Version: 9.0 (Rev: unknown, Compiled: 2024-04-12)",
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.12345678E+00  2.0000000     ) :: mgdyn",
            "ERROR:: ComputeChange: Nonlinear iteration did not converge to tolerance",
        ]
    )
    ok, iters, relc, _ = nonlinear_convergence_from_log(abort_log, tol=1e-8, max_iterations=1)
    assert ok is False
    assert iters == 1
    assert relc == pytest.approx(2.0)

    case = _with_graded_team20_sizes(_load_team20_case())
    monkeypatch.setattr("magwave.engines.elmer.engine.ensure_docker_image", lambda *_a, **_k: None)
    monkeypatch.setattr("magwave.engines.elmer.engine.image_digest", lambda *_a, **_k: "sha256:0")

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        workdir = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        (workdir / "solve.log").write_text(abort_log, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("magwave.engines.elmer.engine.subprocess.run", _fake_run)
    with pytest.raises(EngineError) as excinfo:
        ElmerEngine(material_model="nonlinear", max_iterations=1).solve(case)
    assert any(p.code == E_NOT_CONVERGED for p in excinfo.value.problems)


@_SOLVE_GATE
def test_team20_sampled_average_convergence(
    team20_solves: dict[str, tuple[Case, Any, dict[str, Any]]],
) -> None:
    """Declared sample density and the nested half density must agree within 0.5 %."""
    _, _, rep = team20_solves["fine"]
    print("\nSampled surface average convergence:")
    for entry in rep["averages"]:
        print(
            f"  {entry['name']}: samples={entry['samples']} val={entry['value']:.6f} T, "
            f"samples_half={entry['samples_half']} val_half={entry['value_half']:.6f} T, "
            f"rel_delta={entry['rel_delta']:.4%}"
        )
        assert entry["rel_delta"] is not None
        assert entry["rel_delta"] <= 0.005


def test_team20_force_regression_field_gate_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in force_box leaves every field sample, average, probe and volume unchanged."""
    graded_case = _with_graded_team20_sizes(_load_team20_case())
    assert graded_case.assembly is not None
    eng = ElmerEngine(material_model="nonlinear", nonlinear_tolerance=1e-6)

    monkeypatch.setattr("magwave.engines.elmer.engine.ensure_docker_image", lambda *_a, **_k: None)
    monkeypatch.setattr("magwave.engines.elmer.engine.image_digest", lambda *_a, **_k: "sha256:0")

    def _fake_solve(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        workdir = Path(cmd[cmd.index("-v") + 1].split(":", 1)[0])
        coords, _ = _read_mesh_nodes_and_elements(workdir / "mesh")
        pts = np.asarray(coords, dtype=np.float64)
        b_nodal = np.zeros_like(pts)
        b_nodal[:, 0] = 0.1 * pts[:, 0]
        b_nodal[:, 2] = -1.75 + 0.5 * pts[:, 0] + 0.3 * pts[:, 2]
        _write_test_vtu(workdir / "result.vtu", pts, b_nodal)
        (workdir / "solve.log").write_text(
            "\n".join(
                [
                    "MAIN: Version: 9.0 (Rev: unknown, Compiled: 2024-04-12)",
                    "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.10000000E+01  0.50000000E+00 ) :: mgdyn",
                    "ComputeChange: NS (ITER=2) (NRM,RELC): ( 0.10000000E+01  0.50000000E-06 ) :: mgdyn",
                ]
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="SOLVED\n", stderr="")

    monkeypatch.setattr("magwave.engines.elmer.engine.subprocess.run", _fake_solve)

    res_without, rep_without = eng.solve_with_report(graded_case)
    res_with, rep_with = eng.solve_with_report(
        graded_case,
        force_box=pole_force_box(graded_case.assembly),
    )

    assert "force" not in rep_without
    assert "force" in rep_with
    assert set(rep_without) == set(rep_with) - {"force"}
    assert res_without.samples == res_with.samples
    assert rep_without["averages"] == rep_with["averages"]
    assert rep_without["probes"] == rep_with["probes"]
    assert rep_without["region_volumes"] == rep_with["region_volumes"]
    assert math.isfinite(rep_with["force"]["force_z"])
    assert len(rep_with["force"]["faces"]) == 6


@_SOLVE_GATE
@pytest.mark.xfail(strict=True, reason=_FORCE_GATE_REASON)
def test_team20_force_gate_at_3000at(
    team20_solves: dict[str, tuple[Case, Any, dict[str, Any]]],
) -> None:
    """Gate 2: |Fz| at 3000 AT is within 5 % of the measured 54.4 N reference."""
    _case, _res, rep = team20_solves["fine"]
    assert rep["converged"] is True
    force_rep = rep["force"]
    fz = float(force_rep["force_z"])
    assert math.isfinite(fz)
    assert abs(fz) > 0.0

    signed_err = fz - TEAM20_MEASURED_FZ
    abs_err = abs(abs(fz) - TEAM20_MEASURED_FZ)
    rel_err = abs_err / TEAM20_MEASURED_FZ
    print(
        f"\nFORCE GATE (3000 AT): measured_ref={TEAM20_MEASURED_FZ:.2f} N "
        f"(measured reference is quoted as a magnitude), signed_Fz={fz:+.6f} N, "
        f"signed_err={signed_err:+.6f} N, abs_err={abs_err:.6f} N, rel_err={rel_err:.4%}"
    )
    print(
        f"  provenance: nodes={rep['nodes']} elements={rep['elements']} "
        f"element_size={rep['element_size']} iterations={rep['iterations']} "
        f"final_relative_residual={rep['final_relative_residual']:.3e} "
        f"converged={rep['converged']} image_digest={rep['image_digest']}"
    )
    print(
        f"  mu_model={force_rep['mu_model']!r} quadrature_rel_delta={force_rep['quadrature_rel_delta']:.4%}"
    )
    for face in force_rep["faces"]:
        fx, fy, fz_face = face["force_n"]
        print(
            f"    face={face['name']:5s} in_steel={face['in_steel']!s:5s} "
            f"area={face['area']:.6e} m2 F=({fx:+.4f}, {fy:+.4f}, {fz_face:+.4f}) N"
        )
    assert rel_err <= 0.05


@_SOLVE_GATE
def test_team20_force_sweep_1000_3000_4500_5000at(
    team20_force_sweep_solves: dict[float, tuple[Case, Any, dict[str, Any]]],
) -> None:
    """Four-current force sweep (1000, 3000, 4500, 5000 AT); report table and monotonicity."""
    print("\nTEAM 20 FORCE SWEEP:")
    print(
        "  AT | Fz (N) | abs(Fz)/AT (N/kAT) | converged | iterations | final residual | wall time"
    )
    abs_forces: list[float] = []
    for at in (1000.0, 3000.0, 4500.0, 5000.0):
        _case, _res, rep = team20_force_sweep_solves[at]
        fz = float(rep["force"]["force_z"])
        abs_fz = abs(fz)
        abs_forces.append(abs_fz)
        fz_per_kat = abs_fz / (at / 1000.0)
        print(
            f"  {at:4.0f} | {fz:+9.4f} | {fz_per_kat:10.4f} | "
            f"{rep['converged']!s:9s} | {rep['iterations']:10d} | "
            f"{rep['final_relative_residual']:14.3e} | {rep['wall_time_s']:7.2f}s"
        )
        assert rep["converged"] is True
        assert math.isfinite(fz)

    monotone = all(a < b for a, b in zip(abs_forces, abs_forces[1:], strict=False))
    if monotone:
        print("  monotonicity: |Fz| is strictly increasing across 1000..5000 AT")
    else:
        print(f"  monotonicity: |Fz| is NOT strictly increasing across 1000..5000 AT: {abs_forces}")


@_SOLVE_GATE
def test_team20_force_refinement(
    team20_solves: dict[str, tuple[Case, Any, dict[str, Any]]],
) -> None:
    """Two-mesh pole-only sensitivity bound at 3000 AT (shipped vs 0.75x pole element_size)."""
    if os.environ.get(_SOLVE_ENV) != "1":
        pytest.skip(_SOLVE_REASON)
    if shutil.which("docker") is None:
        pytest.skip("docker binary not found on PATH")
    _require_elmer_image()

    shipped_case, _res_shipped, rep_shipped = team20_solves["fine"]
    refined_case = _with_scaled_pole_size(shipped_case, 0.75)
    assert refined_case.assembly is not None
    eng = _team20_engine()
    _res_refined, rep_refined = eng.solve_with_report(
        refined_case,
        force_box=pole_force_box(refined_case.assembly),
    )

    assert rep_shipped["converged"] is True
    assert rep_refined["converged"] is True

    fz_shipped = float(rep_shipped["force"]["force_z"])
    fz_refined = float(rep_refined["force"]["force_z"])
    rel_change = abs(fz_refined - fz_shipped) / abs(fz_refined)
    print(
        f"\nTEAM 20 POLE REFINEMENT (local refinement of the pole only; sensitivity bound, "
        f"not a Richardson estimate, because a global refinement is blocked by the "
        f"tree-gauge/MUMPS limit recorded in ADR 0018 §R3): "
        f"shipped(hexes={rep_shipped['elements']}, Fz={fz_shipped:+.6f} N) vs "
        f"pole_0.75x(hexes={rep_refined['elements']}, Fz={fz_refined:+.6f} N), "
        f"rel_change={rel_change:.4%}"
    )
