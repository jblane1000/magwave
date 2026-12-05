"""Unit and Docker-gated acceptance tests for Tier 2 nonlinear steel (M7 Phase B1)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import magwave.engines.elmer.engine
import magwave.materials
from magwave.cases import (
    Case,
    Coil,
    ExpectedValue,
    FrameSpec,
    Permeable,
    Probe,
    UniformField,
)
from magwave.cli import main as cli_main
from magwave.engines.base import EngineError
from magwave.engines.elmer import (
    DEFAULT_IMAGE,
    ElmerEngine,
    ElmerUnavailableError,
    ensure_docker_image,
)
from magwave.engines.elmer.deck import (
    loop_sif,
    sphere_nonlinear_uniform_field_sif,
    sphere_uniform_field_sif,
    uniform_field_sif,
)
from magwave.engines.elmer.engine import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_NEWTON_AFTER_ITERATIONS,
    DEFAULT_NONLINEAR_TOL,
    DEFAULT_RELAXATION_FACTOR,
    E_NOT_CONVERGED,
    E_UNSUPPORTED_MATERIAL,
)
from magwave.engines.elmer.runtime import format_provenance, nonlinear_convergence_from_log
from magwave.fem2d.engine import Fem2dEngine
from magwave.materials import MaterialsLibrary, load_library
from magwave.materials.nonlinear import validate_bh_table
from magwave.units import MU0

_PINNED_ELMER_VERSION = "9.0 (Rev: unknown, Compiled: 2024-04-12)"
_PINNED_IMAGE_DIGEST = "sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17"


def _require_elmer_image() -> None:
    try:
        ensure_docker_image(DEFAULT_IMAGE, allow_pull=False)
    except ElmerUnavailableError as exc:
        pytest.skip(str(exc))


def _nonlinear_sphere_case(
    *,
    b0: float = 0.6,
    symmetry: str = "none",
    radius: float = 0.01,
    probes: tuple[Probe, ...] | None = None,
    mu_r: float | None = None,
    material: str = "steel-team20",
    name: str = "elmer_nonlinear_sphere_uniform",
) -> Case:
    h0 = b0 / MU0
    case_probes = probes or (
        Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),
        Probe(point=(0.0, 0.0, 1.5 * radius), quantity="B", component="z"),
        Probe(point=(0.0, 0.0, 2.0 * radius), quantity="B", component="z"),
        Probe(point=(0.0, 0.0, 3.0 * radius), quantity="B", component="z"),
    )
    return Case(
        name=name,
        description=f"Nonlinear steel sphere (R={radius:g} m, B0={b0:g} T) in uniform field",
        sources=("Compumag TEAM 20 B-H table (magwave.materials v1 steel-team20)",),
        components=(
            UniformField(h0=h0, name="uniform_bg"),
            Permeable(
                kind="sphere",
                dims={"radius": radius},
                material=material,
                mu_r=mu_r,
                name="sphere_core",
            ),
        ),
        probes=case_probes,
        expected=(
            ExpectedValue(
                check="nonlinear_sphere_centre_Bz",
                quantity="Bz",
                value=1.78,
                unit="T",
                tolerance=0.05,
                source="Tier 1 fem2d / Tier 2 Elmer cross-check",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry=symmetry),
    )


def test_elmer_nonlinear_capabilities_and_validation_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lin_engine = ElmerEngine()
    assert lin_engine.material_model == "linear"
    assert lin_engine.max_iterations == DEFAULT_MAX_ITERATIONS
    assert lin_engine.tol == DEFAULT_NONLINEAR_TOL
    assert lin_engine.newton_after_iterations == DEFAULT_NEWTON_AFTER_ITERATIONS
    assert lin_engine.relaxation_factor == DEFAULT_RELAXATION_FACTOR
    assert lin_engine.capabilities().materials == frozenset(
        {"air", "linear_permeable", "nonlinear_permeable"}
    )

    nl_engine = ElmerEngine(material_model="nonlinear")
    assert nl_engine.material_model == "nonlinear"
    assert nl_engine.validate(_nonlinear_sphere_case(b0=0.6)) == []

    # Invalid constructor arguments are rejected.
    with pytest.raises(ValueError, match="material_model"):
        ElmerEngine(material_model="quadratic")
    for bad_max_iter in (0, -3, True, False, 1.5):
        with pytest.raises(ValueError, match="max_iterations"):
            ElmerEngine(max_iterations=bad_max_iter)  # type: ignore[arg-type]
    for bad_tol in (0.0, -1e-6, math.inf, True):
        with pytest.raises(ValueError, match="tol"):
            ElmerEngine(tol=bad_tol)  # type: ignore[arg-type]
    for bad_relax in (0.0, -0.5, 1.5, math.nan, True):
        with pytest.raises(ValueError, match="relaxation_factor"):
            ElmerEngine(relaxation_factor=bad_relax)  # type: ignore[arg-type]
    for bad_after in (-1, True):
        with pytest.raises(ValueError, match="newton_after_iterations"):
            ElmerEngine(newton_after_iterations=bad_after)  # type: ignore[arg-type]

    # Case carrying linear mu_r override is refused on nonlinear path (never silent downgrade).
    override_case = _nonlinear_sphere_case(b0=0.6, mu_r=100.0)
    probs_override = nl_engine.validate(override_case)
    assert [p.code for p in probs_override] == [E_UNSUPPORTED_MATERIAL]
    assert "mu_r" in probs_override[0].message

    # Cylinder, block, two spheres, and sphere+coil remain refused on nonlinear path.
    uniform = UniformField(h0=0.6 / MU0, name="uniform_bg")
    probe = (Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),)
    expected = (
        ExpectedValue(
            check="unit_test",
            quantity="Bz",
            value=1.0,
            unit="T",
            tolerance=0.05,
            source="unit test",
        ),
    )
    for kind, dims in (
        ("cylinder", {"radius": 0.01, "length": 0.02}),
        ("block", {"size_x": 0.01, "size_y": 0.01, "size_z": 0.01}),
    ):
        bad_shape = Case(
            name=f"nl_bad_{kind}",
            description="Unsupported permeable kind on nonlinear path",
            sources=("unit test",),
            components=(
                uniform,
                Permeable(kind=kind, dims=dims, material="steel-team20", name="p"),
            ),
            probes=probe,
            expected=expected,
            frame=FrameSpec(axis="z", symmetry="none"),
        )
        assert [p.code for p in nl_engine.validate(bad_shape)] == [E_UNSUPPORTED_MATERIAL]

    two_spheres = Case(
        name="nl_two_spheres",
        description="Two nonlinear spheres refused",
        sources=("unit test",),
        components=(
            uniform,
            Permeable(kind="sphere", dims={"radius": 0.01}, material="steel-team20", name="s1"),
            Permeable(
                kind="sphere",
                dims={"radius": 0.01},
                center=(0.05, 0.0, 0.0),
                material="steel-team20",
                name="s2",
            ),
        ),
        probes=probe,
        expected=expected,
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    assert [p.code for p in nl_engine.validate(two_spheres)] == [E_UNSUPPORTED_MATERIAL]

    sphere_loop = Case(
        name="nl_sphere_loop",
        description="Sphere plus loop refused on nonlinear path",
        sources=("unit test",),
        components=(
            Coil(kind="loop", dims={"radius": 0.02}, current=1.0, turns=1, name="loop"),
            Permeable(kind="sphere", dims={"radius": 0.01}, material="steel-team20", name="s"),
        ),
        probes=probe,
        expected=expected,
        frame=FrameSpec(axis="z", symmetry="none"),
    )
    assert [p.code for p in nl_engine.validate(sphere_loop)] == [E_UNSUPPORTED_MATERIAL]

    # Material without bh_table is refused with E_UNSUPPORTED_MATERIAL (never downgraded to linear).
    base_case = _nonlinear_sphere_case(b0=0.6)
    linear_only_lib = MaterialsLibrary.from_dict(
        {
            "schema": "magwave.materials/1",
            "version": 1,
            "materials": [
                {
                    "name": "steel-team20",
                    "mu_r": 120.0,
                    "bh_table": None,
                    "saturation_B": None,
                    "provenance": "unit test linear-only material without B-H table",
                }
            ],
        }
    )
    monkeypatch.setattr(magwave.materials, "load_library", lambda: linear_only_lib)
    monkeypatch.setattr(magwave.engines.elmer.engine, "load_library", lambda: linear_only_lib)
    probs_no_bh = nl_engine.validate(base_case)
    assert [p.code for p in probs_no_bh] == [E_UNSUPPORTED_MATERIAL]
    assert "no B-H table" in probs_no_bh[0].message
    with pytest.raises(EngineError) as no_bh_exc:
        nl_engine.solve(base_case)
    assert [p.code for p in no_bh_exc.value.problems] == [E_UNSUPPORTED_MATERIAL]

    # Invalid bh_table failing validate_bh_table is refused with the validator's own message.
    bad_table = ((0.0, 0.0), (100.0, 0.5), (100.0, 0.8))
    with pytest.raises(ValueError) as val_exc:
        validate_bh_table(bad_table, "corrupt-steel")
    expected_validator_msg = str(val_exc.value)

    class _StubCorruptLibrary:
        def get(self, name: str) -> SimpleNamespace:
            return SimpleNamespace(
                name="corrupt-steel",
                mu_r=100.0,
                bh_table=bad_table,
                saturation_B=2.0,
            )

    monkeypatch.setattr(magwave.engines.elmer.engine, "load_library", _StubCorruptLibrary)
    probs_corrupt = nl_engine.validate(base_case)
    assert [p.code for p in probs_corrupt] == [E_UNSUPPORTED_MATERIAL]
    assert expected_validator_msg in probs_corrupt[0].message


def test_elmer_nonlinear_deck_and_convergence_parser() -> None:
    mat = load_library().get("steel-team20")
    assert mat.bh_table is not None

    sif = sphere_nonlinear_uniform_field_sif(
        b0_z=0.6,
        bh_table=mat.bh_table,
        material_name=mat.name,
        outer_boundary_ids=(1, 2, 3, 4, 5, 6),
        output_name="result",
        saturation_B=mat.saturation_B,
        max_iterations=50,
        nonlinear_tol=1e-8,
        newton_after_iterations=1,
        relaxation_factor=1.0,
    )
    assert 'H-B Curve = Variable "dummy"' in sif
    assert "Real Cubic Monotone" in sif
    assert "Use Piola Transform = Logical True" in sif
    assert "Use Lagrange Gauge = Logical True" in sif
    assert "Use Tree Gauge = Logical False" in sif
    assert "Linear System Iterative Method = bicgstab2" in sif
    assert "Nonlinear System Max Iterations = 50" in sif
    assert "Nonlinear System Convergence Tolerance = 1e-08" in sif
    assert "Nonlinear System Newton After Iterations = 1" in sif
    assert "Nonlinear System Relaxation Factor = 1" in sif
    assert "Nonlinear System Abort Not Converged = Logical True" in sif
    for h_val, b_val in mat.bh_table:
        assert f"      {b_val:.10g} {h_val:.10g}" in sif

    # Linear decks must remain unchanged.
    lin_uni = uniform_field_sif(b0_z=0.02, outer_boundary_ids=(1, 2, 3, 4, 5, 6), output_name="out")
    lin_loop = loop_sif(
        current=1.0, wire_area=1e-6, outer_boundary_ids=(1, 2, 3), output_name="out"
    )
    lin_sph = sphere_uniform_field_sif(
        b0_z=0.02, mu_r=100.0, outer_boundary_ids=(1, 2, 3, 4, 5, 6), output_name="out"
    )
    for lin_sif in (lin_uni, lin_loop, lin_sph):
        assert "Nonlinear System Max Iterations = 1" in lin_sif
        assert "H-B Curve" not in lin_sif

    # Invalid bh_table is refused by deck builder with validate_bh_table's own message.
    bad_table = ((0.0, 0.0), (100.0, 0.5), (200.0, 0.4))
    with pytest.raises(ValueError) as val_exc:
        validate_bh_table(bad_table, "falling-steel")
    with pytest.raises(ValueError, match="bh_table B is not strictly increasing") as deck_exc:
        sphere_nonlinear_uniform_field_sif(
            b0_z=0.6,
            bh_table=bad_table,
            material_name="falling-steel",
            outer_boundary_ids=(1, 2, 3, 4, 5, 6),
            output_name="out",
        )
    assert str(val_exc.value) == str(deck_exc.value)

    # Convergence parser ignores mgdynamicscalc and distinguishes converged vs non-converged logs.
    good_log = "\n".join(
        [
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.72293915E-04  2.0000000     ) :: mgdyn",
            "ComputeChange: NS (ITER=2) (NRM,RELC): ( 0.72292143E-04 0.24514625E-04 ) :: mgdyn",
            "ComputeChange: NS (ITER=3) (NRM,RELC): ( 0.72292140E-04 0.43224274E-07 ) :: mgdyn",
            "ComputeChange: NS (ITER=4) (NRM,RELC): ( 0.72292140E-04 0.92441472E-10 ) :: mgdyn",
            "ComputeChange: SS (ITER=1) (NRM,RELC): ( 0.72292140E-04  2.0000000     ) :: mgdyn",
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.59910294E-01  2.0000000     ) :: mgdynamicscalc",
        ]
    )
    ok, iters, final_res, history = nonlinear_convergence_from_log(
        good_log, tol=1e-8, max_iterations=50
    )
    assert ok is True
    assert iters == 4
    assert final_res == pytest.approx(9.2441472e-11, rel=1e-12)
    assert len(history) == 4

    abort_log = "\n".join(
        [
            "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.72293915E-04  2.0000000     ) :: mgdyn",
            "ERROR:: ComputeChange: Nonlinear iteration did not converge to tolerance",
        ]
    )
    ok_abort, iters_abort, res_abort, hist_abort = nonlinear_convergence_from_log(
        abort_log, tol=1e-8, max_iterations=2
    )
    assert ok_abort is False
    assert iters_abort == 2
    assert res_abort == pytest.approx(2.0)
    assert hist_abort == (2.0,)

    # Explicit converged: NO or RELC above tol must never be treated as converged.
    for bad_log in (
        "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.1E-03 1.0E-03 ) :: mgdyn",
        "ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.1E-03 1.0E-10 ) :: mgdyn\nconverged: NO",
        "no iteration lines here",
    ):
        ok_bad, _, _, _ = nonlinear_convergence_from_log(bad_log, tol=1e-8, max_iterations=50)
        assert ok_bad is False


def test_elmer_nonlinear_provenance_pins_version_and_digest() -> None:
    prov = format_provenance(_PINNED_ELMER_VERSION, DEFAULT_IMAGE, _PINNED_IMAGE_DIGEST)
    assert _PINNED_ELMER_VERSION in prov
    assert _PINNED_IMAGE_DIGEST in prov
    assert (
        prov == f"ElmerSolver {_PINNED_ELMER_VERSION}; image scimulate/elmer@{_PINNED_IMAGE_DIGEST}"
    )


@pytest.fixture(scope="module")
def knee_elmer_06t() -> tuple[Case, Any, dict[str, Any]]:
    """Shared B0=0.6 T nonlinear sphere solve (max_iterations=50) reused across Gates 1-3."""
    if shutil.which("docker") is None:
        pytest.skip("docker binary not found on PATH")
    _require_elmer_image()
    case = _nonlinear_sphere_case(b0=0.6, name="elmer_nl_sphere_06t")
    res, rep = ElmerEngine(material_model="nonlinear", max_iterations=50).solve_with_report(case)
    return case, res, rep


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_nonlinear_two_code_agreement_gate1(
    knee_elmer_06t: tuple[Case, Any, dict[str, Any]],
) -> None:
    case_3d, res_elmer, rep_elmer = knee_elmer_06t
    conv_elmer = res_elmer.convergence
    assert conv_elmer is not None
    assert rep_elmer["converged"] is True
    assert conv_elmer.iterations >= 2
    assert conv_elmer.final_relative_residual <= 1e-8
    assert _PINNED_ELMER_VERSION in res_elmer.engine_version
    assert "@sha256:" in res_elmer.engine_version

    case_axi = _nonlinear_sphere_case(
        b0=0.6,
        symmetry="axisymmetric",
        probes=case_3d.probes,
        name="fem2d_nl_sphere_06t",
    )
    res_fem2d = Fem2dEngine(material_model="nonlinear").solve(case_axi)
    conv_fem2d = res_fem2d.convergence
    assert conv_fem2d is not None

    peak_b = max(
        max(s.value("magnitude") for s in res_elmer.samples),
        max(s.value("magnitude") for s in res_fem2d.samples),
    )
    print(
        f"\nGATE 1 (B0=0.6 T steel-team20): Elmer iters={conv_elmer.iterations} "
        f"res={conv_elmer.final_relative_residual:.3e} nodes={conv_elmer.nodes} "
        f"elems={conv_elmer.elements}; fem2d iters={conv_fem2d.iterations} "
        f"res={conv_fem2d.final_relative_residual:.3e} peak_B={peak_b:.6f} T"
    )
    for idx, (s_el, s_fe) in enumerate(zip(res_elmer.samples, res_fem2d.samples, strict=True)):
        bz_el = float(s_el.vector[2])
        bz_fe = float(s_fe.vector[2])
        bmag = max(float(s_el.value("magnitude")), float(s_fe.value("magnitude")))
        rel_diff = abs(bz_el - bz_fe) / abs(bz_fe)
        above_floor = bmag >= 0.10 * peak_b
        print(
            f"  probe #{idx} {s_el.point}: Elmer={bz_el:.6f} T  fem2d={bz_fe:.6f} T  "
            f"|B|/peak={bmag / peak_b:.3f}  rel_diff={rel_diff:.4%}  above_10pct={above_floor}"
        )
        if idx == 0:
            assert rel_diff <= 0.02
        elif above_floor:
            assert rel_diff <= 0.05


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_nonlinear_iteration_count_invariance_gate2(
    knee_elmer_06t: tuple[Case, Any, dict[str, Any]],
) -> None:
    case_3d, res_2n, _ = knee_elmer_06t
    conv_2n = res_2n.convergence
    assert conv_2n is not None

    n_cap = 25
    res_n, rep_n = ElmerEngine(material_model="nonlinear", max_iterations=n_cap).solve_with_report(
        case_3d
    )
    conv_n = res_n.convergence
    assert conv_n is not None
    assert rep_n["converged"] is True
    assert conv_n.final_relative_residual <= 1e-8
    assert conv_2n.final_relative_residual <= 1e-8

    print(
        f"\nGATE 2 (max_iterations N={n_cap} vs 2N={2 * n_cap}): "
        f"N iters={conv_n.iterations} res={conv_n.final_relative_residual:.3e}; "
        f"2N iters={conv_2n.iterations} res={conv_2n.final_relative_residual:.3e}"
    )
    for idx, (sn, s2n) in enumerate(zip(res_n.samples, res_2n.samples, strict=True)):
        b_n = float(sn.vector[2])
        b_2n = float(s2n.vector[2])
        rel = abs(b_n - b_2n) / abs(b_2n)
        print(f"  probe #{idx} {sn.point}: N={b_n:.8f} T  2N={b_2n:.8f} T  rel={rel:.3e}")
        assert rel <= 1e-3


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_nonlinear_non_convergence_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _require_elmer_image()
    case = _nonlinear_sphere_case(b0=0.6, name="elmer_nl_non_converged")
    engine = ElmerEngine(material_model="nonlinear", max_iterations=2)
    with pytest.raises(EngineError) as excinfo:
        engine.solve(case)
    problems = excinfo.value.problems
    assert [p.code for p in problems] == [E_NOT_CONVERGED]
    assert "converged: NO" in problems[0].message

    case_path = tmp_path / "nl_cap2.json"
    case_path.write_text(case.to_json(), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    rc = cli_main(
        [
            "run",
            str(case_path),
            "--engine",
            "elmer",
            "--max-iterations",
            "2",
            "--results-dir",
            str(out_dir),
        ]
    )
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.out == ""
    assert E_NOT_CONVERGED in cap.err
    assert "Traceback" not in cap.err
    assert not (out_dir / "nl_cap2.results.json").exists()
    assert not (out_dir / "nl_cap2.results.csv").exists()


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_nonlinear_saturation_physics_gate3(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    knee_elmer_06t: tuple[Case, Any, dict[str, Any]],
) -> None:
    _, res_06, _ = knee_elmer_06t
    b_in_06 = float(res_06.samples[0].vector[2])

    # 1. Low-field linear regime (B_in ~ 0.006 T < 0.01 T lowest tabulated point) via CLI run,
    #    checking both analytic initial-permeability agreement (within 2 %) and FR-042 artefacts.
    radius = 0.01
    b0_low = 0.002
    h0_low = b0_low / MU0
    mat = load_library().get("steel-team20")
    low_case = _nonlinear_sphere_case(
        b0=b0_low,
        radius=radius,
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        name="elmer_nl_low_field",
    )
    low_path = tmp_path / "low_field.json"
    low_path.write_text(low_case.to_json(), encoding="utf-8")
    out_dir = tmp_path / "low_out"
    out_dir.mkdir()
    rc = cli_main(["run", str(low_path), "--engine", "elmer", "--results-dir", str(out_dir)])
    cap = capsys.readouterr()
    assert rc == 0, cap.err
    assert "convergence: converged=YES" in cap.out
    assert "iterations=" in cap.out
    assert "final_relative_residual=" in cap.out
    assert "nodes=" in cap.out
    assert "elements=" in cap.out

    payload = json.loads((out_dir / "low_field.results.json").read_text(encoding="utf-8"))
    conv_json = payload["convergence"]
    assert conv_json["converged"] is True
    assert conv_json["iterations"] >= 1
    assert conv_json["final_relative_residual"] <= 1e-8
    assert conv_json["nodes"] > 0
    assert conv_json["elements"] > 0
    assert "# convergence: converged=YES" in (out_dir / "low_field.results.csv").read_text(
        encoding="utf-8"
    )

    b_in_low = float(payload["samples"][0]["B"][2])
    b_in_analytic = MU0 * mat.mu_r * (3.0 / (mat.mu_r + 2.0)) * h0_low
    low_rel_err = abs(b_in_low - b_in_analytic) / b_in_analytic
    print(
        f"\nGATE 3 low-field (B0={b0_low:g} T, mu_r={mat.mu_r}): "
        f"Elmer={b_in_low:.8f} T  analytic={b_in_analytic:.8f} T  rel_err={low_rel_err:.4%}"
    )
    assert low_rel_err <= 0.02

    # 2. Two high applied fields: differential slope dB/dH must decay toward MU0.
    centre_probe = (Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),)
    res_10 = ElmerEngine(material_model="nonlinear").solve(
        _nonlinear_sphere_case(b0=1.0, probes=centre_probe, name="elmer_nl_high_10")
    )
    res_15 = ElmerEngine(material_model="nonlinear").solve(
        _nonlinear_sphere_case(b0=1.5, probes=centre_probe, name="elmer_nl_high_15")
    )
    b_in_10 = float(res_10.samples[0].vector[2])
    b_in_15 = float(res_15.samples[0].vector[2])

    # Interior H from uniform sphere demagnetisation: H_in = (3*B0 - B_in) / (2*MU0)
    h_in_06 = (3.0 * 0.6 - b_in_06) / (2.0 * MU0)
    h_in_10 = (3.0 * 1.0 - b_in_10) / (2.0 * MU0)
    h_in_15 = (3.0 * 1.5 - b_in_15) / (2.0 * MU0)

    slope_ratio_1 = (b_in_10 - b_in_06) / (MU0 * (h_in_10 - h_in_06))
    slope_ratio_2 = (b_in_15 - b_in_10) / (MU0 * (h_in_15 - h_in_10))
    curve = mat.bh_curve()
    local_ratio_10 = float(curve.differential_permeability(b_in_10)) / MU0
    local_ratio_15 = float(curve.differential_permeability(b_in_15)) / MU0

    print(
        f"GATE 3 high-field saturation:\n"
        f"  B0=0.6 T -> Bin={b_in_06:.6f} T, Hin={h_in_06:.1f} A/m\n"
        f"  B0=1.0 T -> Bin={b_in_10:.6f} T, Hin={h_in_10:.1f} A/m, local (dB/dH)/mu0={local_ratio_10:.4f}\n"
        f"  B0=1.5 T -> Bin={b_in_15:.6f} T, Hin={h_in_15:.1f} A/m, local (dB/dH)/mu0={local_ratio_15:.4f}\n"
        f"  secant slope_ratio_1 (0.6->1.0 T) = {slope_ratio_1:.4f}\n"
        f"  secant slope_ratio_2 (1.0->1.5 T) = {slope_ratio_2:.4f}"
    )
    assert slope_ratio_1 < 10.0
    assert slope_ratio_2 < slope_ratio_1
    assert abs(slope_ratio_2 - 1.0) < 0.05
    assert abs(local_ratio_15 - 1.0) < 1e-6


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker binary not found on PATH")
def test_elmer_default_path_guard_gate4(tmp_path: Path) -> None:
    _require_elmer_image()
    air_case = Case(
        name="elmer_guard_air",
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
    lin_sphere_case = _nonlinear_sphere_case(
        b0=0.02,
        mu_r=100.0,
        probes=(Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),),
        name="elmer_guard_linear_sphere",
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

        json_a = (dir_a / f"{label}.results.json").read_bytes()
        json_b = (dir_b / f"{label}.results.json").read_bytes()
        csv_a = (dir_a / f"{label}.results.csv").read_bytes()
        csv_b = (dir_b / f"{label}.results.csv").read_bytes()
        assert json_a == json_b
        assert csv_a == csv_b
        payload = json.loads(json_a.decode("utf-8"))
        assert "convergence" not in payload
        assert "# convergence:" not in csv_a.decode("utf-8")

    lin_res = ElmerEngine().solve(lin_sphere_case)
    assert lin_res.convergence is not None
    assert lin_res.convergence.material_model == "linear"
