"""Docker-gated end-to-end acceptance tests for the Tier 2 Elmer adapter."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

from magwave.cases import Case, Coil, ExpectedValue, FrameSpec, Probe, UniformField
from magwave.cli import main as cli_main
from magwave.engines.elmer import (
    DEFAULT_IMAGE,
    ElmerEngine,
    ElmerUnavailableError,
    ensure_docker_image,
)
from magwave.units import MU0

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None,
    reason="docker binary not found on PATH",
)


def _require_elmer_image() -> None:
    try:
        ensure_docker_image(DEFAULT_IMAGE, allow_pull=False)
    except ElmerUnavailableError as exc:
        pytest.skip(str(exc))


def _uniform_field_case() -> Case:
    b0 = 0.02
    probes = (
        Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),
        Probe(point=(0.01, 0.0, 0.005), quantity="B", component="z"),
        Probe(point=(0.0, 0.0, 0.02), quantity="B", component="z"),
        Probe(point=(0.02, -0.01, 0.0), quantity="B", component="z"),
    )
    return Case(
        name="elmer_uniform_field_air",
        description="Uniform 0.02 T z-directed field in air",
        sources=("exact curl A = B0 z_hat",),
        components=(UniformField(h0=b0 / MU0, name="uniform_bg"),),
        probes=probes,
        expected=(
            ExpectedValue(
                check="uniform_Bz",
                quantity="Bz",
                value=b0,
                unit="T",
                tolerance=1e-9,
                source="analytic uniform field",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry="none"),
    )


def _loop_case(radius: float = 0.01) -> Case:
    current = 1.0
    return Case(
        name="elmer_circular_loop_air",
        description="Circular current loop (R=10 mm, I=1 A) on-axis Bz probes",
        sources=("Biot-Savart on-axis circular loop",),
        components=(
            Coil(kind="loop", dims={"radius": radius}, current=current, turns=1, name="loop"),
        ),
        probes=(
            Probe(point=(0.0, 0.0, 0.0), quantity="B", component="z"),
            Probe(point=(0.0, 0.0, 0.5 * radius), quantity="B", component="z"),
            Probe(point=(0.0, 0.0, radius), quantity="B", component="z"),
        ),
        expected=(
            ExpectedValue(
                check="loop_axis_Bz",
                quantity="Bz",
                value=MU0 * current / (2.0 * radius),
                unit="T",
                tolerance=2e-2,
                source="Biot-Savart on-axis loop",
            ),
        ),
        frame=FrameSpec(axis="z", symmetry="none"),
    )


def test_elmer_uniform_field_in_air() -> None:
    _require_elmer_image()
    b0 = 0.02
    case = _uniform_field_case()
    engine = ElmerEngine()
    result, report = engine.solve_with_report(case)
    print(f"PROVENANCE: {engine.capabilities().engine_version}")
    print(
        f"UNIFORM REPORT: nodes={report['nodes']} elements={report['elements']} wall={report['wall_time_s']:.3f}s"
    )
    for idx, sample in enumerate(result.samples):
        err = math.sqrt(
            sample.vector[0] ** 2 + sample.vector[1] ** 2 + (sample.vector[2] - b0) ** 2
        )
        rel = err / b0
        print(f"UNIFORM probe #{idx} {sample.point}: B={sample.vector} rel={rel:.3e}")
        assert rel < 1e-9


def test_elmer_current_loop_on_axis_probes() -> None:
    _require_elmer_image()
    a = 0.01
    current = 1.0
    case = _loop_case(radius=a)
    engine = ElmerEngine()
    result, report = engine.solve_with_report(case)
    print(f"PROVENANCE: {engine.capabilities().engine_version}")
    print(
        f"LOOP REPORT: nodes={report['nodes']} elements={report['elements']} wall={report['wall_time_s']:.3f}s"
    )
    for idx, sample in enumerate(result.samples):
        z = sample.point[2]
        exact = MU0 * current * a**2 / (2.0 * (a**2 + z**2) ** 1.5)
        bz = sample.vector[2]
        rel = abs(bz - exact) / exact
        print(f"LOOP probe #{idx} {sample.point}: Bz={bz:.9e} T exact={exact:.9e} T rel={rel:.4%}")
        assert rel < 2e-2


def test_elmer_units_are_load_bearing(tmp_path: Path) -> None:
    _require_elmer_image()
    base_doc = {
        "schema": "magwave.case/2",
        "name": "elmer_loop_units",
        "description": "Circular loop unit parity check",
        "sources": ["Biot-Savart on-axis circular loop"],
        "tolerance": 2e-2,
        "units": {"length": "m", "field": "T", "current": "A", "force": "N"},
        "frame": {"axis": "z", "symmetry": "none"},
        "components": [
            {
                "type": "coil",
                "name": "loop",
                "kind": "loop",
                "dims": {"radius": 0.01},
                "current": 1.0,
                "turns": 1,
                "center": [0.0, 0.0, 0.0],
            }
        ],
        "probes": [
            {"point": [0.0, 0.0, 0.0], "quantity": "B", "component": "z"},
            {"point": [0.0, 0.0, 0.005], "quantity": "B", "component": "z"},
            {"point": [0.0, 0.0, 0.01], "quantity": "B", "component": "z"},
        ],
        "expected": [
            {
                "check": "loop_axis_Bz",
                "quantity": "Bz",
                "value": MU0 * 1.0 / (2.0 * 0.01),
                "unit": "T",
                "tolerance": 2e-2,
                "source": "Biot-Savart on-axis loop",
            }
        ],
    }
    mm_doc = json.loads(json.dumps(base_doc))
    mm_doc["units"]["length"] = "mm"
    mm_doc["components"][0]["dims"]["radius"] = 10.0
    mm_doc["probes"] = [
        {"point": [0.0, 0.0, 0.0], "quantity": "B", "component": "z"},
        {"point": [0.0, 0.0, 5.0], "quantity": "B", "component": "z"},
        {"point": [0.0, 0.0, 10.0], "quantity": "B", "component": "z"},
    ]

    m_path = tmp_path / "loop_m.json"
    mm_path = tmp_path / "loop_mm.json"
    m_path.write_text(json.dumps(base_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    mm_path.write_text(json.dumps(mm_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    case_m = Case.from_json(m_path.read_text(encoding="utf-8"))
    case_mm = Case.from_json(mm_path.read_text(encoding="utf-8"))

    res_m = ElmerEngine().solve(case_m)
    res_mm = ElmerEngine().solve(case_mm)
    for idx, (sm, smm) in enumerate(zip(res_m.samples, res_mm.samples, strict=True)):
        print(f"UNIT PARITY #{idx}: m={sm.vector} mm={smm.vector}")
        assert [repr(c) for c in sm.vector] == [repr(c) for c in smm.vector]


def test_elmer_uniform_field_results_deterministic(tmp_path: Path) -> None:
    _require_elmer_image()
    case = _uniform_field_case()
    case_path = tmp_path / "uniform3d.json"
    case_path.write_text(case.to_json(), encoding="utf-8")

    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"
    dir1.mkdir()
    dir2.mkdir()

    assert cli_main(["solve", str(case_path), "--engine", "elmer", "--results-dir", str(dir1)]) == 0
    assert cli_main(["solve", str(case_path), "--engine", "elmer", "--results-dir", str(dir2)]) == 0

    bytes1 = (dir1 / "uniform3d.results.json").read_bytes()
    bytes2 = (dir2 / "uniform3d.results.json").read_bytes()
    assert bytes1 == bytes2
    payload = json.loads(bytes1.decode("utf-8"))
    assert payload["engine"]["id"] == "elmer"
    assert payload["engine"]["version"].startswith("ElmerSolver ")
    assert "@sha256:" in payload["engine"]["version"]


def test_elmer_loop_error_falls_under_refinement() -> None:
    _require_elmer_image()
    a = 0.01
    current = 1.0
    case = _loop_case(radius=a)

    res_1, rep_1 = ElmerEngine(n_side=12, mesh_resolution=1).solve_with_report(case)
    res_2, rep_2 = ElmerEngine(n_side=12, mesh_resolution=2).solve_with_report(case)

    def _probe_errors(samples: tuple) -> list[tuple[float, float, float, float]]:
        rows: list[tuple[float, float, float, float]] = []
        for sample in samples:
            z = float(sample.point[2])
            exact = MU0 * current * a**2 / (2.0 * (a**2 + z**2) ** 1.5)
            bz = float(sample.vector[2])
            signed_rel = (bz - exact) / exact
            rows.append((z, bz, exact, signed_rel))
        return rows

    rows_1 = _probe_errors(res_1.samples)
    rows_2 = _probe_errors(res_2.samples)

    for res_level, rep, rows in ((1, rep_1, rows_1), (2, rep_2, rows_2)):
        summary = "  ".join(f"z={z:.3f}  err={err:+.4%}" for z, _, _, err in rows)
        print(
            f"resolution {res_level}: nodes={rep['nodes']:<7d} elements={rep['elements']:<8d} {summary}"
        )
        for idx, (z, bz, exact, err) in enumerate(rows):
            print(
                f"  r={res_level} probe #{idx} z={z:.3f} m: Bz={bz:.9e} T "
                f"exact={exact:.9e} T err={err:+.4%}"
            )

    for idx, ((z, _, _, err1), (_, _, _, err2)) in enumerate(zip(rows_1, rows_2, strict=True)):
        e1 = abs(err1)
        e2 = abs(err2)
        order = math.log(e1 / e2) / math.log(2.0)
        print(f"  probe #{idx} z={z:.3f} m: |err| {e1:.4%} -> {e2:.4%} (p={order:.2f})")
        if e2 >= e1:
            print(f"  WARNING: probe #{idx} z={z:.3f} m error grew ({e1:.4%} -> {e2:.4%})")
        assert e2 < 2e-2

    max_err_1 = max(abs(err) for _, _, _, err in rows_1)
    max_err_2 = max(abs(err) for _, _, _, err in rows_2)
    fall = max_err_1 / max_err_2
    max_order = math.log(max_err_1 / max_err_2) / math.log(2.0)
    print(
        f"max relative error: {max_err_1:.4%} -> {max_err_2:.4%}  "
        f"(fall {fall:.2f}x, order p={max_order:.2f})"
    )

    assert max_err_2 < max_err_1
    assert max_err_2 < max_err_1 / 2.5
