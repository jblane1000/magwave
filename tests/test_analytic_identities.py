"""Analytic identity self-consistency gate tests (B4-prep).

A gate that cannot fail is theatre: these tests verify that every closed-form field in
``magwave.analytic`` passes its Maxwell identity and limit checks, that the CLI and JSON
outputs match the contract, and that ``measure_divergence`` actually rejects a deliberately
non-solenoidal perturbation while accepting the unperturbed control at the same probe.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from tools.analytic_identities import (
    CUBOID_BOX,
    CUBOID_H,
    CUBOID_LENGTH,
    CUBOID_MAGNETISATIONS,
    CUBOID_PROBES,
    EXPECTED_CHECK_NAMES,
    CheckResult,
    measure_divergence,
    run_checks,
)

from magwave.analytic import cuboid_B

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "analytic_identities.py"
RESULTS = run_checks()


@pytest.mark.parametrize("result", RESULTS, ids=[r.name for r in RESULTS])
def test_analytic_identity_passes(result: CheckResult) -> None:
    assert not result.skipped, f"{result.name} was skipped: {result.skip_reason}"
    assert result.passed, (
        f"{result.name} failed: measured={result.measured:.3e}, "
        f"tolerance={result.tolerance:.3e} ({result.detail})"
    )


def test_cli_analytic_identities_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"exit {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert (
        f"analytic identities: {len(EXPECTED_CHECK_NAMES)}/{len(EXPECTED_CHECK_NAMES)} passed"
        in proc.stdout
    )


def test_cli_analytic_identities_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--json"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"exit {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    checks = payload["checks"]
    assert {entry["name"] for entry in checks} == set(EXPECTED_CHECK_NAMES)
    for entry in checks:
        assert isinstance(entry["tolerance_basis"], str)
        assert entry["tolerance_basis"].strip() != ""


def test_measure_divergence_is_not_vacuous() -> None:
    """A gate which cannot fail is theatre: a non-solenoidal perturbation must fail."""
    alpha = 1e-4  # T/m -> div(alpha * r) = 3e-4 T/m
    mag = CUBOID_MAGNETISATIONS[0]
    probe = CUBOID_PROBES[0]

    def unperturbed(point: np.ndarray) -> np.ndarray:
        return cuboid_B(mag, CUBOID_BOX, point)

    def perturbed(point: np.ndarray) -> np.ndarray:
        return cuboid_B(mag, CUBOID_BOX, point) + alpha * np.asarray(point, dtype=float)

    bad = measure_divergence(perturbed, probe, CUBOID_H, CUBOID_LENGTH)
    good = measure_divergence(unperturbed, probe, CUBOID_H, CUBOID_LENGTH)
    assert bad.residual > bad.tolerance, (
        f"perturbed field escaped gate: residual={bad.residual:.3e} <= tol={bad.tolerance:.3e}"
    )
    assert good.residual <= good.tolerance, (
        f"unperturbed control exceeded tol: residual={good.residual:.3e} > tol={good.tolerance:.3e}"
    )


def test_tolerance_tightens_with_step_size() -> None:
    mag = CUBOID_MAGNETISATIONS[0]
    probe = CUBOID_PROBES[0]

    def field(point: np.ndarray) -> np.ndarray:
        return cuboid_B(mag, CUBOID_BOX, point)

    coarse = measure_divergence(field, probe, CUBOID_H, CUBOID_LENGTH)
    fine = measure_divergence(field, probe, CUBOID_H / 10.0, CUBOID_LENGTH)
    assert fine.tolerance < coarse.tolerance
    assert math.isclose(coarse.tolerance / fine.tolerance, 100.0, rel_tol=1e-12)


def test_every_check_reports_finite_tolerance_and_basis() -> None:
    assert len(RESULTS) == len(EXPECTED_CHECK_NAMES)
    for result in RESULTS:
        assert math.isfinite(result.tolerance)
        assert isinstance(result.tolerance_basis, str)
        assert result.tolerance_basis.strip() != ""
