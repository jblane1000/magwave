"""Synthetic and geometry unit tests for the Tier 2 Elmer Maxwell stress post-processor."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from magwave.cases import Case, FrameSpec, Probe, UniformField
from magwave.engines.elmer import ElmerEngine
from magwave.engines.elmer.force import (
    FaceForce,
    ForceReport,
    box_force,
    maxwell_traction,
    pole_force_box,
    steel_mu_lookup,
)
from magwave.units import MU0

ROOT = Path(__file__).resolve().parents[1]
TEAM20_CASE_PATH = ROOT / "examples" / "team20-field-3000at.json"


def _synthetic_cube_grid(
    n: int = 9, half: float = 0.05
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    xs = np.linspace(-half, half, n)
    ys = np.linspace(-half, half, n)
    zs = np.linspace(-half, half, n)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1)
    return {"x": xs, "y": ys, "z": zs}, pts


def test_force_uniform_field_flat_face_matches_b_squared_over_2mu0() -> None:
    """A single +z face in uniform B = 0.8 z_hat gives Fz = B^2 / (2 * MU0) * A."""
    axis_lines, pts = _synthetic_cube_grid(n=7, half=0.05)
    b0 = 0.8
    b_nodal = np.zeros_like(pts)
    b_nodal[..., 2] = b0

    box = ((-0.02, 0.03), (-0.015, 0.025), (-0.01, 0.02))
    rep = box_force(axis_lines, b_nodal, box, samples=(9, 7))
    assert isinstance(rep, ForceReport)

    z_max_face = next(face for face in rep.faces if face.name == "z_max")
    assert isinstance(z_max_face, FaceForce)
    assert z_max_face.normal == (0.0, 0.0, 1.0)
    assert z_max_face.in_steel is False

    expected_area = (0.03 - (-0.02)) * (0.025 - (-0.015))
    assert z_max_face.area == pytest.approx(expected_area, rel=1e-12)
    expected_fz = (b0**2 / (2.0 * MU0)) * expected_area
    assert z_max_face.force_n[2] == pytest.approx(expected_fz, rel=1e-9)
    assert abs(z_max_face.force_n[0]) <= 1e-12 * expected_fz
    assert abs(z_max_face.force_n[1]) <= 1e-12 * expected_fz


def test_force_closed_surface_in_uniform_field_is_zero() -> None:
    """A closed box in any uniform field (axial or tilted off-axis) has zero net force."""
    axis_lines, pts = _synthetic_cube_grid(n=7, half=0.05)
    box = ((-0.02, 0.025), (-0.018, 0.012), (-0.022, 0.03))
    total_area = 2.0 * (0.045 * 0.030) + 2.0 * (0.045 * 0.052) + 2.0 * (0.030 * 0.052)

    for b_vec in ((0.0, 0.0, 0.8), (0.35, -0.62, 0.51)):
        b_nodal = np.broadcast_to(np.asarray(b_vec, dtype=np.float64), pts.shape).copy()
        rep = box_force(axis_lines, b_nodal, box, samples=(9, 5))
        b_mag_sq = sum(c * c for c in b_vec)
        scale = (b_mag_sq / (2.0 * MU0)) * total_area
        f_mag = math.sqrt(sum(c * c for c in rep.force_n))
        assert f_mag <= 1e-9 * scale


def test_maxwell_traction_hand_computed_values() -> None:
    """Explicit hand-computed traction vectors catch index transposes or missing 1/2."""
    # General tilted B = (0.3, 0.0, 0.4) T on n = (0, 0, 1):
    # |B|^2 = 0.09 + 0.16 = 0.25; B.n = 0.4;
    # Tx = 0.3 * 0.4 / MU0 = 0.12 / MU0; Tz = (0.4 * 0.4 - 0.5 * 0.25) / MU0 = 0.035 / MU0.
    t_tilted = maxwell_traction(np.array([0.3, 0.0, 0.4]), np.array([0.0, 0.0, 1.0]))
    assert t_tilted == pytest.approx(np.array([0.12 / MU0, 0.0, 0.035 / MU0]), rel=1e-12, abs=1e-9)

    # Parallel: B = (0, 0, 0.8), n = (0, 0, 1) -> T = +0.5 * 0.64 / MU0 * n = (0, 0, 0.32 / MU0).
    t_par = maxwell_traction(np.array([0.0, 0.0, 0.8]), np.array([0.0, 0.0, 1.0]))
    assert t_par == pytest.approx(np.array([0.0, 0.0, 0.32 / MU0]), rel=1e-12, abs=1e-9)

    # Antiparallel field (B = -0.8 z_hat, n = +z_hat) -> tension still pulls along +n: (0, 0, +0.32 / MU0).
    t_antipar_b = maxwell_traction(np.array([0.0, 0.0, -0.8]), np.array([0.0, 0.0, 1.0]))
    assert t_antipar_b == pytest.approx(np.array([0.0, 0.0, 0.32 / MU0]), rel=1e-12, abs=1e-9)

    # Antiparallel normal (B = +0.8 z_hat, n = -z_hat) -> T = +0.32 / MU0 * (-z_hat) = (0, 0, -0.32 / MU0).
    t_antipar_n = maxwell_traction(np.array([0.0, 0.0, 0.8]), np.array([0.0, 0.0, -1.0]))
    assert t_antipar_n == pytest.approx(np.array([0.0, 0.0, -0.32 / MU0]), rel=1e-12, abs=1e-9)

    # Perpendicular (B . n = 0): B = (0.8, 0, 0), n = (0, 0, 1) -> T = -0.5 * 0.64 / MU0 * n = (0, 0, -0.32 / MU0).
    t_perp = maxwell_traction(np.array([0.8, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    assert t_perp == pytest.approx(np.array([0.0, 0.0, -0.32 / MU0]), rel=1e-12, abs=1e-9)


def test_force_mu_scales_the_traction_inversely() -> None:
    """Traction scales strictly as 1/mu for both scalar and per-point mu."""
    b = np.array([[0.3, 0.0, 0.4], [0.0, 0.0, 0.8], [0.8, 0.0, 0.0]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])

    t_air = maxwell_traction(b, normals, mu=MU0)
    t_steel = maxwell_traction(b, normals, mu=1000.0 * MU0)
    assert t_steel == pytest.approx(t_air / 1000.0, rel=1e-12)

    mu_vec = np.array([10.0 * MU0, 100.0 * MU0, 1000.0 * MU0])
    t_vec = maxwell_traction(b, normals, mu=mu_vec)
    assert t_vec[0] == pytest.approx(t_air[0] / 10.0, rel=1e-12)
    assert t_vec[1] == pytest.approx(t_air[1] / 100.0, rel=1e-12)
    assert t_vec[2] == pytest.approx(t_air[2] / 1000.0, rel=1e-12)


def test_force_pole_box_is_the_documented_surface() -> None:
    """Shipped TEAM 20 pole_force_box matches the documented surface and steel/air classification."""
    case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    assert case.assembly is not None

    box = pole_force_box(case.assembly)
    expected = ((-0.0145, 0.0145), (-0.0070, 0.0070), (0.0258, 0.1270))
    for got_pair, exp_pair in zip(box, expected, strict=True):
        assert got_pair[0] == pytest.approx(exp_pair[0], abs=1e-12)
        assert got_pair[1] == pytest.approx(exp_pair[1], abs=1e-12)

    steel_boxes = [b for reg in case.assembly.regions if reg.role == "steel" for b in reg.boxes]

    def _in_any_steel(pt: tuple[float, float, float]) -> bool:
        return any(
            sb[0] <= pt[0] <= sb[1] and sb[2] <= pt[1] <= sb[3] and sb[4] <= pt[2] <= sb[5]
            for sb in steel_boxes
        )

    (x0, x1), (y0, y1), (z0, z1) = box
    # Bottom corners and air face centres (z_min, plus side face centres below z=0.125) are in air.
    for x in (x0, x1):
        for y in (y0, y1):
            assert not _in_any_steel((x, y, z0))
            # Top corners sit inside the top yoke plate (z = 0.127 in [0.125, 0.150]).
            assert _in_any_steel((x, y, z1))

    air_face_centres = (
        (0.0, 0.0, z0),
        (x0, 0.0, 0.5 * (z0 + z1)),
        (x1, 0.0, 0.5 * (z0 + z1)),
        (0.0, y0, 0.5 * (z0 + z1)),
        (0.0, y1, 0.5 * (z0 + z1)),
    )
    for centre in air_face_centres:
        assert not _in_any_steel(centre)

    # Top face centre lies in the top yoke plate, and top 2 mm of side faces also enter the plate.
    assert _in_any_steel((0.0, 0.0, z1))
    assert _in_any_steel((x0, 0.0, 0.126))
    assert _in_any_steel((0.0, y1, 0.126))

    # Check steel_mu_lookup values in air, at B=0, on table knot, between knots, and clamped >2.3 T.
    mu_at = steel_mu_lookup(case.assembly)
    assert mu_at((0.0, 0.0, z0), 1.5) == pytest.approx(MU0, rel=1e-12)
    assert mu_at((0.0, 0.0, 0.075), 0.0) == pytest.approx(MU0, rel=1e-12)
    assert mu_at((0.0, 0.0, 0.075), 1.0) == pytest.approx(1.0 / 555.0, rel=1e-12)
    assert mu_at((0.0, 0.0, 0.075), 0.95) == pytest.approx(0.95 / 512.5, rel=1e-12)
    assert mu_at((0.0, 0.0, 0.075), 3.0) == pytest.approx(2.3 / 135000.0, rel=1e-12)

    # Verify FaceForce.in_steel flags on a uniform field over the TEAM 20 box.
    xs = np.linspace(-0.05, 0.05, 9)
    ys = np.linspace(-0.05, 0.05, 9)
    zs = np.linspace(0.0, 0.16, 17)
    b_nodal = np.zeros((xs.size, ys.size, zs.size, 3), dtype=np.float64)
    b_nodal[..., 2] = 1.0
    rep_coarse = box_force({"x": xs, "y": ys, "z": zs}, b_nodal, box, samples=(9, 5), mu_at=mu_at)
    in_steel_coarse = {face.name: face.in_steel for face in rep_coarse.faces}
    assert in_steel_coarse["z_max"] is True
    assert in_steel_coarse["z_min"] is False

    # With 55 z-samples (dz = 1.84 mm), the top side-face midpoint row sits at z = 126.08 mm > 125 mm.
    rep_fine_z = box_force({"x": xs, "y": ys, "z": zs}, b_nodal, box, samples=(9, 55), mu_at=mu_at)
    in_steel_fine_z = {face.name: face.in_steel for face in rep_fine_z.faces}
    assert in_steel_fine_z == {
        "x_min": True,
        "x_max": True,
        "y_min": True,
        "y_max": True,
        "z_min": False,
        "z_max": True,
    }
    assert "steel-team20" in rep_coarse.mu_model


def test_force_refuses_bad_input() -> None:
    """Bad fields, out-of-grid/degenerate boxes, too-few samples, bad regions, and non-assembly cases raise ValueError."""
    axis_lines, pts = _synthetic_cube_grid(n=7, half=0.05)
    good_box = ((-0.02, 0.02), (-0.02, 0.02), (-0.02, 0.02))
    good_b = np.ones_like(pts)

    bad_b = good_b.copy()
    bad_b[1, 2, 3, 0] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        box_force(axis_lines, bad_b, good_box)

    out_of_grid_box = ((-0.06, 0.02), (-0.02, 0.02), (-0.02, 0.02))
    with pytest.raises(ValueError, match="strictly inside"):
        box_force(axis_lines, good_b, out_of_grid_box)

    degenerate_box = ((0.02, 0.02), (-0.02, 0.02), (-0.02, 0.02))
    with pytest.raises(ValueError, match="degenerate"):
        box_force(axis_lines, good_b, degenerate_box)

    with pytest.raises(ValueError, match="samples"):
        box_force(axis_lines, good_b, good_box, samples=(2, 5))

    case = Case.from_json(TEAM20_CASE_PATH.read_text(encoding="utf-8"))
    assert case.assembly is not None
    with pytest.raises(ValueError, match="yoke"):
        pole_force_box(case.assembly, region="yoke")
    with pytest.raises(ValueError, match="coil_py"):
        pole_force_box(case.assembly, region="coil_py")
    with pytest.raises(ValueError, match="missing_region"):
        pole_force_box(case.assembly, region="missing_region")

    non_assembly_case = Case(
        name="uniform_non_assembly",
        description="Non-assembly uniform field case",
        sources=("unit test",),
        components=(UniformField(h0=1000.0, name="u"),),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=case.expected,
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    with pytest.raises(ValueError, match="uniform_non_assembly"):
        ElmerEngine().solve_with_report(non_assembly_case, force_box=good_box)


def test_force_quadrature_delta_is_reported() -> None:
    """A spatially varying field reports quadrature_rel_delta > 0 and refined convergence."""
    axis_lines, pts = _synthetic_cube_grid(n=9, half=0.05)
    # Bilinear B_z(x, z) is reproduced exactly by trilinear interpolation and yields non-zero F_z.
    b_nodal = np.zeros_like(pts)
    b_nodal[..., 2] = (1.0 + 10.0 * pts[..., 0]) * (1.0 + 10.0 * pts[..., 2])

    box = ((-0.02, 0.03), (-0.02, 0.02), (-0.01, 0.03))
    coarse = box_force(axis_lines, b_nodal, box, samples=(3, 3), refine=True)
    ref = box_force(axis_lines, b_nodal, box, samples=(65, 65), refine=False)

    assert coarse.samples == (3, 3)
    assert coarse.samples_refined == (5, 5)
    assert coarse.quadrature_rel_delta > 0.0

    err_coarse = abs(coarse.force_z - ref.force_z)
    err_refined = abs(coarse.force_refined_n[2] - ref.force_z)
    assert err_refined < err_coarse
