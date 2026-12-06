"""Unit and Docker-gated open-boundary measurement tests on a magnetised sphere (M7 Phase B2)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from magwave.analytic import (
    F_dipoles_general,
    sphere_magnet_A,
    sphere_magnet_B,
    sphere_magnet_effective_moment,
    sphere_magnet_energies,
)
from magwave.cases import (
    Case,
    CaseError,
    ExpectedValue,
    FrameSpec,
    Magnet,
    Permeable,
    Probe,
    UniformField,
)
from magwave.cli import main as cli_main
from magwave.engines.elmer import (
    DEFAULT_IMAGE,
    ElmerEngine,
    ElmerUnavailableError,
    ensure_docker_image,
)
from magwave.engines.elmer.deck import (
    loop_sif,
    sphere_magnet_sif,
    sphere_uniform_field_sif,
    uniform_field_sif,
)
from magwave.engines.elmer.engine import (
    E_PROBE_OFF_MESH,
    E_UNSUPPORTED_MATERIAL,
    E_UNSUPPORTED_SOURCE,
)
from magwave.engines.elmer.mesh import write_sphere_box_mesh
from magwave.engines.magpylib_engine import (
    E_UNSUPPORTED_GEOMETRY as MAGPYLIB_E_UNSUPPORTED_GEOMETRY,
)
from magwave.engines.magpylib_engine import (
    E_UNSUPPORTED_PERMEABLE as MAGPYLIB_E_UNSUPPORTED_PERMEABLE,
)
from magwave.engines.magpylib_engine import (
    MagpylibEngine,
)
from magwave.fem2d.engine import (
    E_UNSUPPORTED_GEOMETRY as FEM2D_E_UNSUPPORTED_GEOMETRY,
)
from magwave.fem2d.engine import (
    E_UNSUPPORTED_MATERIAL as FEM2D_E_UNSUPPORTED_MATERIAL,
)
from magwave.fem2d.engine import (
    Fem2dEngine,
)
from magwave.units import MU0
from magwave.validate import validate_case_data

_RADIUS = 0.01  # 1 cm
_MP = 3.2e5  # A/m along +z
_EXTERIOR_RADII: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
_PINNED_ELMER_VERSION = "9.0 (Rev: unknown, Compiled: 2024-04-12)"


def _require_elmer_image() -> None:
    try:
        ensure_docker_image(DEFAULT_IMAGE, allow_pull=False)
    except ElmerUnavailableError as exc:
        pytest.skip(str(exc))


def _omega_b_probes(radius: float = _RADIUS) -> tuple[Probe, ...]:
    """Deterministic 49-probe set strictly inside Omega_b = {|r| < 5*R}.

    7 interior nodes on the inscribed cube (origin + +-0.5*a_half along each axis,
    where a_half = R / sqrt(3)) plus 42 exterior nodes on all six coordinate axes at
    radii {1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5} * R.
    """
    a_half = radius / math.sqrt(3.0)
    points: list[tuple[float, float, float]] = [
        (0.0, 0.0, 0.0),
        (0.5 * a_half, 0.0, 0.0),
        (-0.5 * a_half, 0.0, 0.0),
        (0.0, 0.5 * a_half, 0.0),
        (0.0, -0.5 * a_half, 0.0),
        (0.0, 0.0, 0.5 * a_half),
        (0.0, 0.0, -0.5 * a_half),
    ]
    for mult in _EXTERIOR_RADII:
        rho = mult * radius
        points.extend(
            [
                (rho, 0.0, 0.0),
                (-rho, 0.0, 0.0),
                (0.0, rho, 0.0),
                (0.0, -rho, 0.0),
                (0.0, 0.0, rho),
                (0.0, 0.0, -rho),
            ]
        )
    return tuple(Probe(point=pt, quantity="B", component="z") for pt in points)


def _sphere_magnet_case(
    *,
    mu_r: float | None = 1.0,
    radius: float = _RADIUS,
    mp: float = _MP,
    name: str = "elmer_sphere_magnet",
    probes: tuple[Probe, ...] | None = None,
) -> Case:
    effective_mur = 1.0 if mu_r is None else float(mu_r)
    b_in_exact = 2.0 * MU0 * mp / (effective_mur + 2.0)
    return Case(
        name=name,
        description=f"Uniformly magnetised sphere (R={radius:g} m, Mp={mp:g} A/m, mu_r={effective_mur:g})",
        sources=("arXiv:2611.15453 §4.4 / Table 5 magnetised sphere",),
        components=(
            Magnet(
                kind="sphere",
                dims={"radius": radius},
                br=(0.0, 0.0, MU0 * mp),
                mu_r=mu_r,
                name="sphere_magnet",
            ),
        ),
        probes=probes or _omega_b_probes(radius),
        expected=(
            ExpectedValue(
                check="sphere_magnet_interior_Bz",
                quantity="Bz",
                value=b_in_exact,
                unit="T",
                tolerance=0.01,
                source="arXiv:2611.15453 eq (23)",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry="none"),
    )


def _probe_l2_metrics(
    samples: tuple[Any, ...],
    *,
    radius: float,
    mp: float,
    mu_r: float,
) -> tuple[float, float, float]:
    """Return ``(rel_l2_sqrt, rel_l2_sq, ext_rel_l2_sqrt)`` against ``sphere_magnet_B``."""
    num_all = 0.0
    den_all = 0.0
    num_ext = 0.0
    den_ext = 0.0
    for sample in samples:
        b_elmer = np.asarray(sample.vector, dtype=float)
        b_exact = sphere_magnet_B(radius, mp, sample.point, mu_r=mu_r)
        err_sq = float(np.sum((b_elmer - b_exact) ** 2))
        ref_sq = float(np.sum(b_exact**2))
        num_all += err_sq
        den_all += ref_sq
        r_pt = math.sqrt(sum(coord * coord for coord in sample.point))
        if r_pt > radius:
            num_ext += err_sq
            den_ext += ref_sq
    return math.sqrt(num_all / den_all), num_all / den_all, math.sqrt(num_ext / den_ext)


def test_analytic_sphere_magnet_yardstick_gate1() -> None:
    """Gate 1: analytic sphere functions match arXiv:2611.15453 values to 2.8e-8 (no Docker)."""
    tol = 2.8e-8
    r = 1e-2
    mp = 3.2e5
    d = 3e-2

    # Table 2 / Table 7 single-sphere energies at mu_r = 1.6 and mu_r = 1.0.
    wh_16, wb_16 = sphere_magnet_energies(r, mp, mu_r=1.6)
    assert abs(wh_16 - 74.862777e-3) / 74.862777e-3 < tol
    assert abs(wb_16 - 93.578471e-3) / 93.578471e-3 < tol

    wh_10, wb_10 = sphere_magnet_energies(r, mp, mu_r=1.0)
    assert abs(wh_10 - 89.835333e-3) / 89.835333e-3 < tol
    assert abs(wb_10 - 179.670665e-3) / 179.670665e-3 < tol

    # Effective-moment trap: 4*pi*R^3*Mp/(mu_r+2), NOT (4/3)*pi*R^3*Mp for mu_r != 1.
    m_eff_10 = sphere_magnet_effective_moment(r, mp, mu_r=1.0)
    m_eff_16 = sphere_magnet_effective_moment(r, mp, mu_r=1.6)
    expected_m10 = (4.0 / 3.0) * math.pi * (r**3) * mp
    expected_m16 = 4.0 * math.pi * (r**3) * mp / (1.6 + 2.0)
    assert np.allclose(m_eff_10, (0.0, 0.0, expected_m10), rtol=1e-14, atol=0.0)
    assert np.allclose(m_eff_16, (0.0, 0.0, expected_m16), rtol=1e-14, atol=0.0)
    assert abs(float(m_eff_16[2]) - expected_m10) / expected_m10 > 0.15

    # Table 2 two-sphere energies at mu_r = 1.0, d = 3R (dipole-dipole interaction U = m . B).
    b_col = sphere_magnet_B(r, mp, (0.0, 0.0, d), mu_r=1.0)
    b_par = sphere_magnet_B(r, mp, (d, 0.0, 0.0), mu_r=1.0)
    # Two identical spheres at mu_r=1: W_total = 2 * W_H(1 sphere) - m_eff . B_other
    w_collinear = 2.0 * wh_10 - float(m_eff_10 @ b_col)
    w_parallel = 2.0 * wh_10 - float(m_eff_10 @ b_par)
    w_orth_base = 2.0 * wh_10
    assert abs(w_collinear - 166.36173e-3) / 166.36173e-3 < tol
    assert abs(w_parallel - 186.32513e-3) / 186.32513e-3 < tol
    assert abs(w_orth_base - 179.67066e-3) / 179.67066e-3 < tol

    # Table 3 forces & torque at d = 3R, mu_r = 1.0 using F_dipoles_general + m_eff.
    f_col = F_dipoles_general(m_eff_10, m_eff_10, (0.0, 0.0, d))
    f_par = F_dipoles_general(m_eff_10, m_eff_10, (d, 0.0, 0.0))
    assert abs(abs(float(f_col[2])) - 1.3308938) / 1.3308938 < tol
    assert abs(abs(float(f_par[0])) - 665.44691e-3) / 665.44691e-3 < tol

    # Orthogonal pair: Table 3 value equals (mu0 / (8*pi*d^3)) * |m_eff|^2.
    tau_orth = MU0 * float(m_eff_10[2]) ** 2 / (8.0 * math.pi * d**3)
    assert abs(tau_orth - 3.3272345e-3) / 3.3272345e-3 < tol

    # Field vs curl(A) and interface continuity of A for mu_r = 1.0 and mu_r = 1.6.
    eps = 1e-7
    for mu_r in (1.0, 1.6):
        b_in = sphere_magnet_B(r, mp, (0.0, 0.0, 0.0), mu_r=mu_r)
        assert np.allclose(b_in, (0.0, 0.0, 2.0 * MU0 * mp / (mu_r + 2.0)), rtol=1e-14)
        for pt in ((0.003, -0.002, 0.004), (0.015, 0.010, -0.008)):
            b_ex = sphere_magnet_B(r, mp, pt, mu_r=mu_r)
            curl_a = np.array(
                [
                    (
                        sphere_magnet_A(r, mp, (pt[0], pt[1] + eps, pt[2]), mu_r=mu_r)[2]
                        - sphere_magnet_A(r, mp, (pt[0], pt[1] - eps, pt[2]), mu_r=mu_r)[2]
                    )
                    / (2.0 * eps)
                    - (
                        sphere_magnet_A(r, mp, (pt[0], pt[1], pt[2] + eps), mu_r=mu_r)[1]
                        - sphere_magnet_A(r, mp, (pt[0], pt[1], pt[2] - eps), mu_r=mu_r)[1]
                    )
                    / (2.0 * eps),
                    (
                        sphere_magnet_A(r, mp, (pt[0], pt[1], pt[2] + eps), mu_r=mu_r)[0]
                        - sphere_magnet_A(r, mp, (pt[0], pt[1], pt[2] - eps), mu_r=mu_r)[0]
                    )
                    / (2.0 * eps)
                    - (
                        sphere_magnet_A(r, mp, (pt[0] + eps, pt[1], pt[2]), mu_r=mu_r)[2]
                        - sphere_magnet_A(r, mp, (pt[0] - eps, pt[1], pt[2]), mu_r=mu_r)[2]
                    )
                    / (2.0 * eps),
                    (
                        sphere_magnet_A(r, mp, (pt[0] + eps, pt[1], pt[2]), mu_r=mu_r)[1]
                        - sphere_magnet_A(r, mp, (pt[0] - eps, pt[1], pt[2]), mu_r=mu_r)[1]
                    )
                    / (2.0 * eps)
                    - (
                        sphere_magnet_A(r, mp, (pt[0], pt[1] + eps, pt[2]), mu_r=mu_r)[0]
                        - sphere_magnet_A(r, mp, (pt[0], pt[1] - eps, pt[2]), mu_r=mu_r)[0]
                    )
                    / (2.0 * eps),
                ]
            )
            assert np.allclose(curl_a, b_ex, rtol=1e-7, atol=1e-12)

        # Potential A is continuous across r = R.
        a_minus = sphere_magnet_A(r, mp, (r * (1.0 - 1e-12), 0.0, 0.0), mu_r=mu_r)
        a_plus = sphere_magnet_A(r, mp, (r * (1.0 + 1e-12), 0.0, 0.0), mu_r=mu_r)
        assert np.allclose(a_minus, a_plus, rtol=1e-10)

    with pytest.raises(ValueError, match="discontinuous"):
        sphere_magnet_B(r, mp, (r, 0.0, 0.0), mu_r=1.0)

    # Hard exclusion: no electrostatics in src/magwave/analytic.py.
    analytic_src = (
        Path(__file__).resolve().parents[1] / "src" / "magwave" / "analytic.py"
    ).read_text(encoding="utf-8")
    assert "EPS0" not in analytic_src
    assert "eps0" not in analytic_src


def test_magnetised_sphere_schema_deck_and_nested_mesh(tmp_path: Path) -> None:
    """Schema round-trip, validation gates, Elmer Magnetization deck, and nested Omega_b mesh."""
    case_16 = _sphere_magnet_case(mu_r=1.6, name="sphere_16")
    restored = Case.from_json(case_16.to_json())
    assert restored == case_16
    assert restored.to_dict()["components"][0]["mu_r"] == 1.6
    assert validate_case_data(case_16.to_dict()).valid is True

    case_none = _sphere_magnet_case(mu_r=None, name="sphere_none")
    assert "mu_r" not in case_none.to_dict()["components"][0]

    with pytest.raises(CaseError, match=r"magnet\.mu_r"):
        Magnet(kind="sphere", dims={"radius": 0.01}, br=(0.0, 0.0, 1.0), name="m", mu_r=0.0)

    # Tier 0 and Tier 1 refuse sphere magnets and non-unity Magnet.mu_r.
    mag_probs = MagpylibEngine().validate(case_16)
    assert {p.code for p in mag_probs} == {
        MAGPYLIB_E_UNSUPPORTED_GEOMETRY,
        MAGPYLIB_E_UNSUPPORTED_PERMEABLE,
    }
    fem_probs = Fem2dEngine().validate(
        Case(
            name="fem_sphere_refuse",
            description="Refused sphere magnet on Tier 1",
            sources=("unit test",),
            components=case_16.components,
            probes=case_16.probes,
            expected=case_16.expected,
            frame=FrameSpec(axis="z", symmetry="axisymmetric"),
        )
    )
    assert FEM2D_E_UNSUPPORTED_GEOMETRY in {p.code for p in fem_probs}

    fem_mur_probs = Fem2dEngine().validate(
        Case(
            name="fem_cyl_mur_refuse",
            description="Refused non-unity Magnet.mu_r on Tier 1",
            sources=("unit test",),
            components=(
                Magnet(
                    kind="cylinder",
                    dims={"radius": 0.01, "length": 0.02},
                    br=(0.0, 0.0, 1.0),
                    name="m",
                    mu_r=1.6,
                ),
            ),
            probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
            expected=case_16.expected,
            frame=FrameSpec(axis="z", symmetry="axisymmetric"),
        )
    )
    assert FEM2D_E_UNSUPPORTED_MATERIAL in {p.code for p in fem_mur_probs}

    # Elmer capabilities and pre-solve validation gates.
    eng = ElmerEngine(box_half_extent=5.0 * _RADIUS, inner_box_half=5.0 * _RADIUS)
    assert eng.capabilities().magnet_kinds == frozenset({"sphere"})
    assert eng.validate(case_16) == []

    bad_box = ElmerEngine(box_half_extent=0.5 * _RADIUS)
    assert [p.code for p in bad_box.validate(case_16)] == [E_UNSUPPORTED_SOURCE]

    small_box = ElmerEngine(box_half_extent=3.0 * _RADIUS)
    assert [p.code for p in small_box.validate(case_16)] == [E_PROBE_OFF_MESH]

    bad_inner = ElmerEngine(box_half_extent=10.0 * _RADIUS, inner_box_half=12.0 * _RADIUS)
    assert [p.code for p in bad_inner.validate(case_16)] == [E_UNSUPPORTED_SOURCE]

    bad_probe_inner = ElmerEngine(box_half_extent=10.0 * _RADIUS, inner_box_half=3.0 * _RADIUS)
    assert [p.code for p in bad_probe_inner.validate(case_16)] == [E_PROBE_OFF_MESH]

    nl_eng = ElmerEngine(material_model="nonlinear")
    assert [p.code for p in nl_eng.validate(case_16)] == [E_UNSUPPORTED_MATERIAL]

    demag_case = Case(
        name="demag_sphere",
        description="Sphere magnet with demag_curve refused on Elmer",
        sources=("unit test",),
        components=(
            Magnet(
                kind="sphere",
                dims={"radius": 0.01},
                br=(0.0, 0.0, 1.0),
                demag_curve="N42-20C",
                name="m",
            ),
        ),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=case_16.expected,
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    assert [p.code for p in ElmerEngine().validate(demag_case)] == [E_UNSUPPORTED_MATERIAL]

    combo_case = Case(
        name="sphere_plus_permeable",
        description="Magnet plus permeable refused on Elmer",
        sources=("unit test",),
        components=(
            case_16.components[0],
            Permeable(kind="sphere", dims={"radius": 0.01}, material="steel-team20", name="p"),
        ),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=case_16.expected,
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    assert E_UNSUPPORTED_MATERIAL in {p.code for p in ElmerEngine().validate(combo_case)}

    # Deck verification: Elmer Magnetization = Mp / mu_r, Piola + Lagrange gauge, zero outer AV.
    sif = sphere_magnet_sif(
        magnetization=(0.0, 0.0, _MP),
        mu_r=1.6,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
    )
    assert "Relative Permeability = 1.6" in sif
    assert "Magnetization 1 = Real 0" in sif
    assert "Magnetization 2 = Real 0" in sif
    assert "Magnetization 3 = Real 200000" in sif
    assert "Use Piola Transform = Logical True" in sif
    assert "Use Lagrange Gauge = Logical True" in sif
    assert "Linear System Iterative Method = bicgstab2" in sif
    assert "AV {e} 1 = Real 0.0" in sif

    # Nested mesh keeps the [-5R, 5R]^3 geometry (nodes and hexes) identical across 5R/10R/20R.
    axis_radii = [m * _RADIUS for m in _EXTERIOR_RADII]
    submeshes = []
    probe_pts = [probe.point for probe in _omega_b_probes(_RADIUS)]
    for mult in (5, 10, 20):
        mdir = tmp_path / f"nested_{mult}r"
        write_sphere_box_mesh(
            mdir,
            sphere_radius=_RADIUS,
            box_half=mult * _RADIUS,
            n_face=12,
            shell_layers=3,
            outer_layers=10,
            axis_probe_radii=axis_radii,
            inner_box_half=5.0 * _RADIUS,
        )
        all_nodes = {}
        for line in (mdir / "mesh.nodes").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            all_nodes[int(parts[0])] = (float(parts[2]), float(parts[3]), float(parts[4]))
        inner_nodes = {
            pt
            for pt in all_nodes.values()
            if max(abs(pt[0]), abs(pt[1]), abs(pt[2])) <= 5.0 * _RADIUS + 1e-12
        }
        for pt in probe_pts:
            assert any(math.dist(pt, node_pt) < 1e-12 for node_pt in inner_nodes), (
                f"missing probe {pt} on {mult}R mesh"
            )
        inner_hexes = set()
        for line in (mdir / "mesh.elements").read_text(encoding="utf-8").splitlines():
            parts = [int(tok) for tok in line.split()]
            pts = tuple(all_nodes[nid] for nid in parts[3:])
            if all(max(abs(c[0]), abs(c[1]), abs(c[2])) <= 5.0 * _RADIUS + 1e-12 for c in pts):
                inner_hexes.add((parts[1], frozenset(pts)))
        submeshes.append((inner_nodes, inner_hexes))
    assert len(submeshes[0][0]) == 15171
    assert len(submeshes[0][1]) == 14688
    assert submeshes[0] == submeshes[1] == submeshes[2]

    # Default inner_box_half=None path stays byte-identical.
    a2_a = tmp_path / "a2_a"
    a2_b = tmp_path / "a2_b"
    write_sphere_box_mesh(
        a2_a, sphere_radius=_RADIUS, box_half=10 * _RADIUS, n_face=8, shell_layers=2, outer_layers=4
    )
    write_sphere_box_mesh(
        a2_b,
        sphere_radius=_RADIUS,
        box_half=10 * _RADIUS,
        n_face=8,
        shell_layers=2,
        outer_layers=4,
        inner_box_half=None,
    )
    for fname in ("mesh.header", "mesh.nodes", "mesh.elements", "mesh.boundary"):
        assert (a2_a / fname).read_bytes() == (a2_b / fname).read_bytes()


@pytest.fixture(scope="module")
def sweep_solves() -> dict[tuple[int, float], tuple[Case, Any, dict[str, Any]]]:
    """Shared Docker solves for 5R/10R/20R (mu_r=1) and 10R (mu_r=1.6) over Omega_b."""
    if shutil.which("docker") is None:
        pytest.skip("docker binary not found on PATH")
    _require_elmer_image()
    results: dict[tuple[int, float], tuple[Case, Any, dict[str, Any]]] = {}
    for mult, mu_r in ((5, 1.0), (10, 1.0), (20, 1.0), (10, 1.6)):
        case = _sphere_magnet_case(
            mu_r=mu_r,
            name=f"elmer_open_boundary_{mult}r_mur{str(mu_r).replace('.', '_')}",
        )
        engine = ElmerEngine(box_half_extent=mult * _RADIUS, inner_box_half=5.0 * _RADIUS)
        res, rep = engine.solve_with_report(case)
        results[(mult, mu_r)] = (case, res, rep)
    return results


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_magnetised_sphere_interior_field_gate2(
    sweep_solves: dict[tuple[int, float], tuple[Case, Any, dict[str, Any]]],
) -> None:
    """Gate 2: centre B_in matches 2*MU0*Mp/(mu_r+2) within 1 % for mu_r=1.0 and mu_r=1.6."""
    print("\nGATE 2 (interior uniform B_in at sphere centre):")
    for (mult, mu_r), (_case, res, rep) in sweep_solves.items():
        assert _PINNED_ELMER_VERSION in res.engine_version
        assert "@sha256:" in res.engine_version
        centre = res.samples[0]
        assert centre.point == (0.0, 0.0, 0.0)
        b_exact = sphere_magnet_B(_RADIUS, _MP, (0.0, 0.0, 0.0), mu_r=mu_r)
        bz_exact = float(b_exact[2])
        bz_meas = float(centre.vector[2])
        rel_err = abs(bz_meas - bz_exact) / bz_exact
        transverse = max(abs(float(centre.vector[0])), abs(float(centre.vector[1])))
        print(
            f"  L={mult:2d}R mu_r={mu_r:3.1f}: Bz_elmer={bz_meas:.6f} T  "
            f"Bz_exact={bz_exact:.6f} T  rel_err={rel_err:.4%}  wall={rep['wall_time_s']:.1f}s"
        )
        assert rel_err <= 0.01
        assert transverse < 1e-4 * bz_exact


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_truncation_sweep_decays_gate3(
    sweep_solves: dict[tuple[int, float], tuple[Case, Any, dict[str, Any]]],
) -> None:
    """Gate 3: probe-sampled relative L2 decays monotonically 5R->10R->20R and is <= 2 % at 20R."""
    print("\nGATE 3 (Omega_b = {|r| < 5R} 49-probe truncation sweep):")
    table: dict[tuple[int, float], tuple[float, float, float]] = {}
    for key, (_case, res, rep) in sweep_solves.items():
        mult, mu_r = key
        l2_sqrt, l2_sq, l2_ext = _probe_l2_metrics(
            res.samples,
            radius=_RADIUS,
            mp=_MP,
            mu_r=mu_r,
        )
        table[key] = (l2_sqrt, l2_sq, l2_ext)
        print(
            f"  L={mult:2d}R mu_r={mu_r:3.1f} probes={len(res.samples)} "
            f"nodes={rep['nodes']} elems={rep['elements']} "
            f"rel_L2={l2_sqrt:.4%}  L2_sq={l2_sq:.4e}  ext_42_L2={l2_ext:.4%}"
        )

    assert table[(20, 1.0)][0] < table[(10, 1.0)][0] < table[(5, 1.0)][0]
    assert table[(20, 1.0)][1] < table[(10, 1.0)][1] < table[(5, 1.0)][1]
    assert table[(20, 1.0)][0] <= 0.02
    assert table[(10, 1.6)][0] <= 0.02


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_open_boundary_default_path_guard_gate4(tmp_path: Path) -> None:
    """Gate 4: air-only and linear_permeable paths remain unchanged and deterministic."""
    _require_elmer_image()

    # Linear decks remain unmodified.
    assert "Magnetization" not in uniform_field_sif(
        b0_z=0.02, outer_boundary_ids=(1, 2, 3, 4, 5, 6), output_name="out"
    )
    assert "Magnetization" not in loop_sif(
        current=1.0, wire_area=1e-6, outer_boundary_ids=(1, 2, 3), output_name="out"
    )
    assert "Magnetization" not in sphere_uniform_field_sif(
        b0_z=0.02, mu_r=100.0, outer_boundary_ids=(1, 2, 3, 4, 5, 6), output_name="out"
    )

    air_case = Case(
        name="elmer_b2_guard_air",
        description="Air-only uniform field default path guard",
        sources=("unit test",),
        components=(UniformField(h0=0.02 / MU0, name="uniform_bg"),),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=(
            ExpectedValue(
                check="uniform_Bz",
                quantity="Bz",
                value=0.02,
                unit="T",
                tolerance=1e-9,
                source="analytic uniform field",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    lin_sphere_case = Case(
        name="elmer_b2_guard_linear_sphere",
        description="Linear permeable sphere default path guard",
        sources=("unit test",),
        components=(
            UniformField(h0=0.02 / MU0, name="uniform_bg"),
            Permeable(
                kind="sphere",
                dims={"radius": 0.01},
                material="steel-team20",
                mu_r=100.0,
                name="sphere_core",
            ),
        ),
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        expected=(
            ExpectedValue(
                check="sphere_interior_Bz",
                quantity="Bz",
                value=0.02 * 300.0 / 102.0,
                unit="T",
                tolerance=1e-2,
                source="closed-form permeable sphere",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry="none"),
    )

    for label, case in (("air", air_case), ("lin_sphere", lin_sphere_case)):
        case_path = tmp_path / f"{label}.json"
        case_path.write_text(case.to_json(), encoding="utf-8")
        dir_a = tmp_path / f"{label}_a"
        dir_b = tmp_path / f"{label}_b"
        dir_a.mkdir()
        dir_b.mkdir()
        assert (
            cli_main(["solve", str(case_path), "--engine", "elmer", "--results-dir", str(dir_a)])
            == 0
        )
        assert (
            cli_main(["solve", str(case_path), "--engine", "elmer", "--results-dir", str(dir_b)])
            == 0
        )
        assert (dir_a / f"{label}.results.json").read_bytes() == (
            dir_b / f"{label}.results.json"
        ).read_bytes()
        assert (dir_a / f"{label}.results.csv").read_bytes() == (
            dir_b / f"{label}.results.csv"
        ).read_bytes()
        payload = json.loads((dir_a / f"{label}.results.json").read_text(encoding="utf-8"))
        assert "convergence" not in payload
