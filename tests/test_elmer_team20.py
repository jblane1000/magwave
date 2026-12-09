"""Unit and Docker-gated acceptance tests for TEAM 20 field (M7 Phase B3a)."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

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
    E_NOT_CONVERGED,
    _surface_average_grid,
)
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
TEAM20_COIL_AREA = 0.018 * 0.0966
TEAM20_ANALYTIC_STEEL_VOL = (
    (0.025 * 0.010 * 0.0984)  # pole: 25 x 10 x 98.4 mm
    + 2.0 * (0.127 * 0.025 * 0.025)  # bottom and top yoke plates: 127 x 25 x 25 mm
    + 2.0 * (0.025 * 0.025 * 0.100)  # two yoke side legs: 25 x 25 x 100 mm
)


_SOLVE_ENV = "MAGWAVE_TEAM20_SOLVE"

_SOLVE_REASON = (
    "TEAM 20 field solves are not in the default suite: on the pinned "
    "scimulate/elmer:latest (Elmer 9.0) the multi-body AV system does not reach an "
    "engineering linear tolerance. Measured: tree gauge + bicgstab2 + no preconditioner "
    "plateaus at 7.4e-4 relative residual on 22 680 hexes and segfaults (core dumped) on "
    "43 296 hexes; ILU0/1/2 preconditioning give NaN or divergence; CG on the tree-gauge "
    "system reaches 3.0e-2 in 5000 iterations; UMFPACK fails to factorise. Run with "
    f"{_SOLVE_ENV}=1 to reproduce. See docs/adr/0018-tier2-multibody-team20.md."
)

_SOLVE_GATE = pytest.mark.skipif(os.environ.get(_SOLVE_ENV) != "1", reason=_SOLVE_REASON)


def _require_elmer_image() -> None:
    try:
        ensure_docker_image(DEFAULT_IMAGE, allow_pull=False)
    except ElmerUnavailableError as exc:
        pytest.skip(str(exc))


def _load_team20_case() -> Case:
    return Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))


def _required_coords_for_case(case: Case) -> tuple[list[float], list[float], list[float]]:
    axis_index = {"x": 0, "y": 1, "z": 2}
    req: list[list[float]] = [
        [float(p.point[0]) for p in case.probes],
        [float(p.point[1]) for p in case.probes],
        [float(p.point[2]) for p in case.probes],
    ]
    for avg in case.averages:
        ax = axis_index[avg.axis]
        rem = [i for i in (0, 1, 2) if i != ax]
        u_vals, v_vals, _ = _surface_average_grid(avg)
        req[ax].append(float(avg.at))
        req[rem[0]].extend(u_vals)
        req[rem[1]].extend(v_vals)
    return req[0], req[1], req[2]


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
    elem_size = float(case.assembly.element_size or 0.0)
    eng = ElmerEngine(
        material_model="nonlinear",
        assembly_element_size=elem_size,
        solve_timeout_s=3600,
        assembly_linear_tolerance=1.0e-3,
        assembly_linear_max_iterations=4000,
        max_iterations=200,
    )
    res, rep = eng.solve_with_report(case)
    print(
        f"\nTEAM 20 solve [h={elem_size} m]: "
        f"nodes={rep['nodes']} elems={rep['elements']} wall={rep['wall_time_s']:.2f}s "
        f"iters={rep['iterations']} res={rep['final_relative_residual']:.3e} "
        f"converged={rep['converged']}"
    )
    return {"fine": (case, res, rep)}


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

    case = _load_team20_case()
    monkeypatch.setattr("magwave.engines.elmer.engine.ensure_docker_image", lambda *_a, **_k: None)
    monkeypatch.setattr("magwave.engines.elmer.engine.image_digest", lambda *_a, **_k: "sha256:0")

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        workdir = Path(cmd[cmd.index("-w") + 1])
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
