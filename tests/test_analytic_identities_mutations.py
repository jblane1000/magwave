"""Negative mutation tests for the analytic identity physics gate.

A physics gate that crashes with an exception instead of returning a numeric ``FAIL`` gets
misdiagnosed as a tooling defect rather than a broken formula. These tests monkeypatch the
checker's own module-level field references with deliberate defects, verify every check fails
numerically without raising, confirm each check recovers to ``PASS`` once unpatched, and cover the
unresolvable-noise-floor failure branch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from tools import analytic_identities

from magwave import analytic


def _mutant_cuboid_b_flip_z(
    M: Any,
    box: tuple[float, float, float, float, float, float],
    point: Any,
) -> np.ndarray:
    b = analytic.cuboid_B(M, box, point).copy()
    b[2] = -b[2]
    return b


def _mutant_dipole_b_double_x(moment: Any, point: Any) -> np.ndarray:
    b = analytic.dipole_B(moment, point).copy()
    b[0] = 2.0 * b[0]
    return b


def _mutant_thick_solenoid_bz_scale(
    R1: float,
    R2: float,
    z1: float,
    z2: float,
    J: float,
    z: float,
) -> float:
    return 1.5 * analytic.thick_solenoid_Bz(R1, R2, z1, z2, J, z)


def _mutant_cylinder_bz_axis_scale(
    R: float,
    z1: float,
    z2: float,
    M: float,
    z: float,
) -> float:
    return 1.1 * analytic.cylinder_Bz_axis(R, z1, z2, M, z)


def _mutant_cylinder_b_scale(
    R: float,
    z1: float,
    z2: float,
    M: float,
    rho: float,
    z: float,
) -> tuple[float, float]:
    b_rho, b_z = analytic.cylinder_B(R, z1, z2, M, rho, z)
    return 1.1 * b_rho, 1.1 * b_z


@dataclass(frozen=True)
class _MutantCase:
    case_id: str
    attr: str
    mutant: Callable[..., Any]
    check: Callable[[], analytic_identities.CheckResult]
    required_detail_substring: str | None = None


_MUTANT_CASES = (
    _MutantCase(
        case_id="cuboid_flip_z",
        attr="cuboid_B",
        mutant=_mutant_cuboid_b_flip_z,
        check=analytic_identities.check_cuboid_div_zero,
        required_detail_substring="div B residual",
    ),
    _MutantCase(
        case_id="dipole_double_x",
        attr="dipole_B",
        mutant=_mutant_dipole_b_double_x,
        check=analytic_identities.check_dipole_div_curl_zero,
    ),
    _MutantCase(
        case_id="thick_solenoid_scale_1p5",
        attr="thick_solenoid_Bz",
        mutant=_mutant_thick_solenoid_bz_scale,
        check=analytic_identities.check_solenoid_thick_to_thin,
    ),
    _MutantCase(
        case_id="cylinder_bz_axis_scale_1p1",
        attr="cylinder_Bz_axis",
        mutant=_mutant_cylinder_bz_axis_scale,
        check=analytic_identities.check_cylinder_thin_to_loop,
    ),
    _MutantCase(
        case_id="cylinder_b_scale_1p1",
        attr="cylinder_B",
        mutant=_mutant_cylinder_b_scale,
        check=analytic_identities.check_cylinder_on_axis_consistency,
    ),
)


@pytest.mark.parametrize("case", _MUTANT_CASES, ids=[c.case_id for c in _MUTANT_CASES])
def test_mutant_reports_numeric_fail_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
    case: _MutantCase,
) -> None:
    monkeypatch.setattr(analytic_identities, case.attr, case.mutant)
    result = case.check()
    assert result.status == "FAIL"
    assert result.passed is False
    assert math.isfinite(result.measured)
    assert result.measured > result.tolerance
    if case.required_detail_substring is not None:
        assert case.required_detail_substring in result.detail

    monkeypatch.undo()
    control = case.check()
    assert control.status == "PASS"
    assert control.passed is True
    assert control.measured <= control.tolerance


def test_whole_gate_unpatched_all_pass() -> None:
    results = analytic_identities.run_checks()
    assert len(results) == len(analytic_identities.EXPECTED_CHECK_NAMES)
    for result in results:
        assert not result.skipped
        assert result.status == "PASS"
        assert result.passed is True


def test_unresolvable_noise_floor_reports_fail_not_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        analytic_identities, "CUBOID_H_NOISE", 1e-9
    )  # 100x finer step: floor rises ~100x
    result = analytic_identities.check_cuboid_div_zero()
    assert result.status == "FAIL"
    assert result.passed is False
    assert math.isfinite(result.measured)
    assert result.measured <= result.tolerance
    assert "no longer resolvable" in result.detail
    assert "div B" in result.detail
