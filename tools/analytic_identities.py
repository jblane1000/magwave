#!/usr/bin/env python3
"""Physics self-consistency gate for the closed-form fields in ``magwave.analytic``.

Why this exists
---------------
``src/magwave/analytic.py`` holds the closed-form magnetostatic expressions that every benchmark
gate trusts. A sign error in the six-face cuboid sum, a wrong arctan branch, or an asymptotic
limit that does not reduce to the simpler closed form can still yield plausible field magnitudes at
a pinned probe point, so point-value benchmarks alone cannot catch them.

This gate checks Maxwell's magnetostatic identities (``div B = 0`` and ``curl B = 0`` in
source-free or uniformly magnetised regions) and analytic limits directly against the shipped
formulas. The finite-difference checks use a **two-part gate**:

1. The normalised residual at step ``h/2`` must lie under the central-difference truncation bound
   ``100 * (h / 2 / L)**2``, evaluated at a step ``h`` fine enough to be a meaningful bound.
2. The observed convergence order ``log2(residual(h) / residual(h/2))`` must be at least ``1.8``,
   consistent with a second-order stencil; a flipped sign or wrong branch yields an ``O(1)``
   residual that does not shrink with ``h``. For ``cuboid_div_zero``, the order test is evaluated
   at a coarser step (``h = 1e-5`` m, pair ``(1e-5, 5e-6)`` m) because at ``h <= 1e-6`` m the
   corner-log closed form's own floating-point evaluation error (``~1e-9`` normalised, measured)
   exceeds the truncation term and the observed order collapses toward 0 for the quietest
   magnetisation directions.
3. For ``cuboid_div_zero``, the tool also measures and prints the noise floor at ``h = 1e-7`` m
   and asserts that the magnitude tolerance stays at least 10x above that floor, so the
   two-regime design is visible and self-verifying in its own output.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from magwave.analytic import (  # noqa: E402
    cuboid_B,
    cylinder_B,
    cylinder_Bz_axis,
    dipole_B,
    loop_B,
    thick_solenoid_Bz,
    thin_solenoid_Bz,
)

VectorField = Callable[[np.ndarray], np.ndarray | tuple[float, float, float] | list[float]]

ROUNDOFF_FLOOR = 1e-14
FD_ORDER_MIN = 1.8

EXPECTED_CHECK_NAMES = (
    "dipole_div_curl_zero",
    "cuboid_div_zero",
    "solenoid_thick_to_thin",
    "cylinder_thin_to_loop",
    "cylinder_on_axis_consistency",
)

# Check a: dipole_div_curl_zero
DIPOLE_MOMENT = (0.0, 0.0, 1.0)
DIPOLE_PROBES = (
    (1.0, 0.0, 0.0),
    (0.3, 0.4, 0.5),
    (0.1, -0.2, 0.3),
    (2.0, 1.0, -1.5),
)
DIPOLE_H_RATIO = 1e-4

# Check b: cuboid_div_zero
CUBOID_BOX = (-0.010, 0.012, -0.008, 0.009, -0.015, 0.011)
CUBOID_LENGTH = math.sqrt(
    (CUBOID_BOX[1] - CUBOID_BOX[0]) ** 2
    + (CUBOID_BOX[3] - CUBOID_BOX[2]) ** 2
    + (CUBOID_BOX[5] - CUBOID_BOX[4]) ** 2
)
CUBOID_H = 1e-6
CUBOID_H_ORDER = 1e-5
CUBOID_H_NOISE = 1e-7
CUBOID_MAG_TOL = 100.0 * (CUBOID_H / 2.0 / CUBOID_LENGTH) ** 2
CUBOID_MIN_FACE_CLEARANCE = 1e-3
CUBOID_PROBES = (
    (0.000, 0.000, 0.000),
    (0.003, 0.002, 0.004),
    (0.022, 0.000, 0.000),
    (0.000, 0.000, 0.031),
    (-0.022, 0.016, -0.031),
)
CUBOID_MAGNETISATIONS = (
    (0.0, 0.0, 1.0e6),
    (1.0e6, 0.0, 0.0),
    (0.0, 1.0e6, 0.0),
)

# Check c: solenoid_thick_to_thin
SOLENOID_R1 = 0.020
SOLENOID_Z1 = -0.030
SOLENOID_Z2 = 0.030
SOLENOID_NI = 5000.0
SOLENOID_PROBES_Z = (0.010, 0.045)
SOLENOID_THICKNESSES = (2e-3, 1e-3, 5e-4, 1e-4, 1e-5)
SOLENOID_ORDER_MIN = 0.85
SOLENOID_TOL = 1e-3

# Check d: cylinder_thin_to_loop
DISC_R = 0.020
DISC_M = 1.0e6
DISC_PROBES_Z = (0.015, 0.030)
DISC_THICKNESSES = (2e-3, 5e-4, 1e-4)
DISC_ORDER_MIN = 1.7
DISC_TOL = 1e-5

# Check e: cylinder_on_axis_consistency
CYLINDER_R = 0.020
CYLINDER_Z1 = -0.015
CYLINDER_Z2 = 0.015
CYLINDER_M = 1.0e6
CYLINDER_Z = 0.005
CYLINDER_RHOS = (1e-4, 1e-5, 1e-6, 1e-7)
CYLINDER_BZ_ORDER_MIN = 1.8
CYLINDER_BRHO_ORDER_MIN = 0.85
CYLINDER_BZ_TOL = 1e-8
CYLINDER_BRHO_TOL = 1e-5


@dataclass(frozen=True)
class Measurement:
    """Normalised finite-difference identity measurement at step ``h`` and ``h/2``."""

    residual: float
    tolerance: float
    order: float


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single analytic identity check."""

    name: str
    passed: bool
    measured: float
    tolerance: float
    tolerance_basis: str
    detail: str
    skipped: bool = False
    skip_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.tolerance_basis.strip():
            raise ValueError(f"{self.name}: tolerance_basis must not be empty")
        if self.skipped and (self.skip_reason is None or not self.skip_reason.strip()):
            raise ValueError(f"{self.name}: skipped check must carry a non-empty skip_reason")

    @property
    def status(self) -> str:
        if self.skipped:
            return "SKIP"
        return "PASS" if self.passed else "FAIL"


def _as_vec3(value: object) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"expected length-3 vector, got shape {arr.shape}")
    return arr


def central_gradient(field: VectorField, point: object, h: float) -> np.ndarray:
    """Return the 3x3 Jacobian matrix where row ``i`` is ``dB/dx_i`` via central differences."""
    if not h > 0.0:
        raise ValueError(f"step h must be positive, got {h}")
    p = _as_vec3(point)
    grad = np.empty((3, 3), dtype=float)
    for i in range(3):
        step = np.zeros(3, dtype=float)
        step[i] = h
        bp = _as_vec3(field(p + step))
        bm = _as_vec3(field(p - step))
        grad[i] = (bp - bm) / (2.0 * h)
    return grad


def divergence(field: VectorField, point: object, h: float) -> float:
    """Return ``div B`` at ``point`` using central differences of step ``h``."""
    return float(np.trace(central_gradient(field, point, h)))


def curl(field: VectorField, point: object, h: float) -> np.ndarray:
    """Return ``curl B`` at ``point`` using central differences of step ``h``."""
    g = central_gradient(field, point, h)
    return np.array(
        [g[1, 2] - g[2, 1], g[2, 0] - g[0, 2], g[0, 1] - g[1, 0]],
        dtype=float,
    )


def _measure_identity(
    evaluator: Callable[[VectorField, object, float], float],
    field: VectorField,
    point: object,
    h: float,
    length: float,
) -> Measurement:
    """Evaluate a first-order differential identity at ``h`` and ``h/2``.

    The gate is two-part: ``residual <= tolerance`` (derived from ``100 * (h/2/length)^2``)
    and, whenever both ``residual(h)`` and ``residual(h/2)`` exceed the roundoff floor
    (``1e-14``), the observed convergence order ``log2(residual(h) / residual(h/2))`` must be
    ``>= 1.8`` so non-shrinking branch/sign errors are caught.
    """
    if not h > 0.0:
        raise ValueError(f"step h must be positive, got {h}")
    if not length > 0.0:
        raise ValueError(f"characteristic length must be positive, got {length}")
    p = _as_vec3(point)
    b_norm = float(np.linalg.norm(_as_vec3(field(p))))
    if not b_norm > 0.0:
        raise ValueError("cannot normalise finite-difference residual where |B(point)| == 0")
    scale = b_norm / length
    r_h = evaluator(field, p, h) / scale
    r_h2 = evaluator(field, p, h / 2.0) / scale
    tolerance = 100.0 * (h / 2.0 / length) ** 2
    if r_h <= ROUNDOFF_FLOOR or r_h2 <= ROUNDOFF_FLOOR:
        order = float("nan")
    else:
        order = math.log2(r_h / r_h2)
    return Measurement(residual=float(r_h2), tolerance=float(tolerance), order=float(order))


def _normalised_divergence(field: VectorField, point: object, h: float, length: float) -> float:
    """Return normalised ``|div B| / (|B| / length)`` evaluated at exact step ``h``."""
    if not h > 0.0:
        raise ValueError(f"step h must be positive, got {h}")
    if not length > 0.0:
        raise ValueError(f"characteristic length must be positive, got {length}")
    p = _as_vec3(point)
    b_norm = float(np.linalg.norm(_as_vec3(field(p))))
    if not b_norm > 0.0:
        raise ValueError("cannot normalise finite-difference residual where |B(point)| == 0")
    return float(abs(divergence(field, p, h)) / (b_norm / length))


def measure_divergence(field: VectorField, point: object, h: float, length: float) -> Measurement:
    """Measure normalised ``|div B| / (|B| / length)`` at ``h`` and ``h/2``."""
    return _measure_identity(
        lambda f, pt, step: abs(divergence(f, pt, step)),
        field,
        point,
        h,
        length,
    )


def measure_curl(field: VectorField, point: object, h: float, length: float) -> Measurement:
    """Measure normalised ``|curl B| / (|B| / length)`` at ``h`` and ``h/2``."""
    return _measure_identity(
        lambda f, pt, step: float(np.linalg.norm(curl(f, pt, step))),
        field,
        point,
        h,
        length,
    )


def check_dipole_div_curl_zero() -> CheckResult:
    """Verify ``div B ~ 0`` and ``curl B ~ 0`` for ``dipole_B`` at off-origin probes."""

    def field(point: np.ndarray) -> np.ndarray:
        return dipole_B(DIPOLE_MOMENT, point)

    worst_residual = 0.0
    tol = 100.0 * (DIPOLE_H_RATIO / 2.0) ** 2
    min_order: float | None = None
    roundoff_labels: list[str] = []
    failures: list[str] = []

    for probe in DIPOLE_PROBES:
        length = float(np.linalg.norm(_as_vec3(probe)))
        h = DIPOLE_H_RATIO * length
        for kind, meas in (
            ("div", measure_divergence(field, probe, h, length)),
            ("curl", measure_curl(field, probe, h, length)),
        ):
            worst_residual = max(worst_residual, meas.residual)
            if meas.residual > meas.tolerance:
                failures.append(
                    f"{kind}@{probe}: residual={meas.residual:.3e} > tol={meas.tolerance:.3e}"
                )
            if math.isnan(meas.order):
                roundoff_labels.append(f"{kind}@{probe}")
            else:
                min_order = meas.order if min_order is None else min(min_order, meas.order)
                if meas.order < FD_ORDER_MIN:
                    failures.append(f"{kind}@{probe}: order={meas.order:.3f} < {FD_ORDER_MIN:.2f}")

    order_desc = f"min_order={min_order:.3f}" if min_order is not None else "all at roundoff"
    roundoff_desc = f"; at roundoff: {', '.join(roundoff_labels)}" if roundoff_labels else ""
    detail = f"4 probes (div+curl), max_res={worst_residual:.3e}, {order_desc}{roundoff_desc}"
    if failures:
        detail = f"{detail}; failures: {'; '.join(failures)}"
    return CheckResult(
        name="dipole_div_curl_zero",
        passed=not failures,
        measured=worst_residual,
        tolerance=tol,
        tolerance_basis="100*(h/2/L)^2 with h=1e-04*L, L=|r| (h scales with |r|)",
        detail=detail,
    )


def _min_face_clearance(
    probe: tuple[float, float, float], box: tuple[float, float, float, float, float, float]
) -> float:
    x1, x2, y1, y2, z1, z2 = box
    x, y, z = probe
    return min(abs(x - x1), abs(x - x2), abs(y - y1), abs(y - y2), abs(z - z1), abs(z - z2))


def check_cuboid_div_zero() -> CheckResult:
    """Verify ``div B ~ 0`` for ``cuboid_B`` across interior/exterior probes and all 3 M axes."""
    for probe in CUBOID_PROBES:
        clearance = _min_face_clearance(probe, CUBOID_BOX)
        assert clearance >= CUBOID_MIN_FACE_CLEARANCE, (
            f"cuboid probe {probe} has face clearance {clearance:.3e} m "
            f"< {CUBOID_MIN_FACE_CLEARANCE:.3e} m"
        )

    worst_residual = 0.0
    worst_noise_floor = 0.0
    min_order: float | None = None
    roundoff_count = 0
    failures: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []

    for mag in CUBOID_MAGNETISATIONS:

        def field(point: np.ndarray, magnetisation: tuple[float, float, float] = mag) -> np.ndarray:
            return cuboid_B(magnetisation, CUBOID_BOX, point)

        for probe in CUBOID_PROBES:
            meas_mag = measure_divergence(field, probe, CUBOID_H, CUBOID_LENGTH)
            worst_residual = max(worst_residual, meas_mag.residual)
            mag_ok = meas_mag.residual <= meas_mag.tolerance

            meas_order = measure_divergence(field, probe, CUBOID_H_ORDER, CUBOID_LENGTH)
            if math.isnan(meas_order.order):
                roundoff_count += 1
                order_ok = True
            else:
                min_order = (
                    meas_order.order if min_order is None else min(min_order, meas_order.order)
                )
                order_ok = meas_order.order >= FD_ORDER_MIN

            noise_res = _normalised_divergence(field, probe, CUBOID_H_NOISE, CUBOID_LENGTH)
            worst_noise_floor = max(worst_noise_floor, noise_res)

            if not mag_ok or not order_ok:
                failures.append((mag, probe, meas_mag.residual, meas_order.order))

    magnitude_ok = worst_residual <= CUBOID_MAG_TOL  # the residual decides first
    noise_resolvable = 10.0 * worst_noise_floor <= CUBOID_MAG_TOL  # only consulted if magnitude_ok
    passed = not failures and noise_resolvable

    order_desc = f"min_order={min_order:.3f}" if min_order is not None else "all at roundoff"
    cmp_op = "<=" if magnitude_ok else ">"
    detail = (
        f"15 cases (3 M x 5 probes); "
        f"mag_res={worst_residual:.3e} {cmp_op} {CUBOID_MAG_TOL:.3e} at h={CUBOID_H:.0e} m; "
        f"order>={FD_ORDER_MIN:.1f} at h={CUBOID_H_ORDER:.0e} m, {order_desc}; "
        f"noise_floor={worst_noise_floor:.3e} at h={CUBOID_H_NOISE:.0e} m"
    )
    if roundoff_count:
        detail = f"{detail}, {roundoff_count} at roundoff"
    if failures:
        f_mag, f_probe, _, _ = max(failures, key=lambda item: item[2])
        detail = (
            f"{detail}; FAIL: div B residual {worst_residual:.3e} vs tol {CUBOID_MAG_TOL:.3e} "
            f"(worst of {len(failures)}/15 cases: M={f_mag} at {f_probe})"
        )
        order_failures = [
            item for item in failures if not math.isnan(item[3]) and item[3] < FD_ORDER_MIN
        ]
        if order_failures:
            worst_order = min(item[3] for item in order_failures)
            detail = f"{detail}; order {worst_order:.3f} < {FD_ORDER_MIN:.1f}"
    elif not noise_resolvable:
        detail = (
            f"{detail}; FAIL: div B residual {worst_residual:.3e} vs tol {CUBOID_MAG_TOL:.3e}, "
            f"but magnitude bound is no longer resolvable (must be >= 10x measured noise floor "
            f"{worst_noise_floor:.3e} at h={CUBOID_H_NOISE:.0e} m; the step size or tolerance "
            f"must be re-argued)"
        )

    return CheckResult(
        name="cuboid_div_zero",
        passed=passed,
        measured=worst_residual,
        tolerance=CUBOID_MAG_TOL,
        tolerance_basis=(
            f"100*(h/2/L)^2 with h={CUBOID_H:.0e} m, L={CUBOID_LENGTH:.4f} m (box diagonal)"
        ),
        detail=detail,
    )


def _refinement_orders(params: tuple[float, ...], values: list[float]) -> tuple[bool, list[float]]:
    strictly_decreasing = all(b < a for a, b in zip(values, values[1:], strict=False))
    orders: list[float] = []
    for p1, p2, v1, v2 in zip(params, params[1:], values, values[1:], strict=False):
        if v1 <= 0.0 or v2 <= 0.0:
            orders.append(float("nan"))
        else:
            orders.append(math.log(v1 / v2) / math.log(p1 / p2))
    return strictly_decreasing, orders


def check_solenoid_thick_to_thin() -> CheckResult:
    """Verify ``thick_solenoid_Bz`` converges first-order in wall thickness ``t`` to ``thin_solenoid_Bz``."""
    per_probe_rels: list[list[float]] = []
    all_orders: list[float] = []
    monotonic_all = True

    for z in SOLENOID_PROBES_Z:
        thin = thin_solenoid_Bz(SOLENOID_R1, SOLENOID_Z1, SOLENOID_Z2, SOLENOID_NI, z)
        rels = [
            abs(
                thick_solenoid_Bz(
                    SOLENOID_R1, SOLENOID_R1 + t, SOLENOID_Z1, SOLENOID_Z2, SOLENOID_NI / t, z
                )
                - thin
            )
            / abs(thin)
            for t in SOLENOID_THICKNESSES
        ]
        dec, orders = _refinement_orders(SOLENOID_THICKNESSES, rels)
        monotonic_all = monotonic_all and dec
        all_orders.extend(orders)
        per_probe_rels.append(rels)

    worst_by_t = [
        max(probe_rels[idx] for probe_rels in per_probe_rels)
        for idx in range(len(SOLENOID_THICKNESSES))
    ]
    measured = worst_by_t[-1]
    min_order = min(all_orders)
    order_ok = all(not math.isnan(o) and o >= SOLENOID_ORDER_MIN for o in all_orders)
    passed = monotonic_all and order_ok and measured <= SOLENOID_TOL

    t_table = ", ".join(
        f"t={t:.0e}: {rel:.3e}" for t, rel in zip(SOLENOID_THICKNESSES, worst_by_t, strict=True)
    )
    detail = f"worst over z={SOLENOID_PROBES_Z}: [{t_table}]; min_order={min_order:.3f}"

    return CheckResult(
        name="solenoid_thick_to_thin",
        passed=passed,
        measured=measured,
        tolerance=SOLENOID_TOL,
        tolerance_basis=(
            "relative difference at t=1e-05 m; the limit is first order in t, and one part in "
            "a thousand is the engineering bound for calling a 0.05 % thick wall a current sheet"
        ),
        detail=detail,
    )


def check_cylinder_thin_to_loop() -> CheckResult:
    """Verify ``cylinder_Bz_axis`` of thickness ``t -> 0`` converges at ``O(t^2)`` to ``loop_B``."""
    per_probe_rels: list[list[float]] = []
    all_orders: list[float] = []
    monotonic_all = True

    for z in DISC_PROBES_Z:
        rels: list[float] = []
        for t in DISC_THICKNESSES:
            c_bz = cylinder_Bz_axis(DISC_R, -0.5 * t, 0.5 * t, DISC_M, z)
            l_bz = loop_B(DISC_R, 0.0, z, current=DISC_M * t)[1]
            rels.append(abs(c_bz - l_bz) / abs(l_bz))
        dec, orders = _refinement_orders(DISC_THICKNESSES, rels)
        monotonic_all = monotonic_all and dec
        all_orders.extend(orders)
        per_probe_rels.append(rels)

    worst_by_t = [
        max(probe_rels[idx] for probe_rels in per_probe_rels)
        for idx in range(len(DISC_THICKNESSES))
    ]
    measured = worst_by_t[-1]
    min_order = min(all_orders)
    order_ok = all(not math.isnan(o) and o >= DISC_ORDER_MIN for o in all_orders)
    passed = monotonic_all and order_ok and measured <= DISC_TOL

    t_table = ", ".join(
        f"t={t:.0e}: {rel:.3e}" for t, rel in zip(DISC_THICKNESSES, worst_by_t, strict=True)
    )
    detail = f"worst over z={DISC_PROBES_Z}: [{t_table}]; min_order={min_order:.3f}"

    return CheckResult(
        name="cylinder_thin_to_loop",
        passed=passed,
        measured=measured,
        tolerance=DISC_TOL,
        tolerance_basis=(
            "1e-05 relative difference at t=1e-04 m; the thin-disc to rim-loop limit is second "
            "order in thickness t"
        ),
        detail=detail,
    )


def check_cylinder_on_axis_consistency() -> CheckResult:
    """Verify off-axis ``cylinder_B`` approaches ``cylinder_Bz_axis`` as ``rho -> 0``."""
    axis_bz = cylinder_Bz_axis(CYLINDER_R, CYLINDER_Z1, CYLINDER_Z2, CYLINDER_M, CYLINDER_Z)
    rel_bz: list[float] = []
    rel_brho: list[float] = []
    for rho in CYLINDER_RHOS:
        b_rho, b_z = cylinder_B(CYLINDER_R, CYLINDER_Z1, CYLINDER_Z2, CYLINDER_M, rho, CYLINDER_Z)
        rel_bz.append(abs(b_z - axis_bz) / abs(axis_bz))
        rel_brho.append(abs(b_rho) / abs(axis_bz))

    bz_dec, bz_orders = _refinement_orders(CYLINDER_RHOS, rel_bz)
    brho_dec, brho_orders = _refinement_orders(CYLINDER_RHOS, rel_brho)

    bz_ok = (
        bz_dec
        and all(not math.isnan(o) and o >= CYLINDER_BZ_ORDER_MIN for o in bz_orders)
        and rel_bz[-1] <= CYLINDER_BZ_TOL
    )
    brho_ok = (
        brho_dec
        and all(not math.isnan(o) and o >= CYLINDER_BRHO_ORDER_MIN for o in brho_orders)
        and rel_brho[-1] <= CYLINDER_BRHO_TOL
    )
    passed = bz_ok and brho_ok

    detail = (
        f"rho={CYLINDER_RHOS[-1]:.0e} m: rel_bz={rel_bz[-1]:.3e} "
        f"(min_order={min(bz_orders):.3f}, bound={CYLINDER_BZ_TOL:.0e}); "
        f"rel_brho={rel_brho[-1]:.3e} "
        f"(min_order={min(brho_orders):.3f}, bound={CYLINDER_BRHO_TOL:.0e})"
    )

    return CheckResult(
        name="cylinder_on_axis_consistency",
        passed=passed,
        measured=rel_bz[-1],
        tolerance=CYLINDER_BZ_TOL,
        tolerance_basis=(
            "1e-08 axial deviation (O(rho^2)) and 1e-05 relative radial component (O(rho)) "
            "at rho=1e-07 m"
        ),
        detail=detail,
    )


def run_checks() -> list[CheckResult]:
    """Run all five analytic identity checks and return their results."""
    return [
        check_dipole_div_curl_zero(),
        check_cuboid_div_zero(),
        check_solenoid_thick_to_thin(),
        check_cylinder_thin_to_loop(),
        check_cylinder_on_axis_consistency(),
    ]


def _format_table(results: list[CheckResult]) -> str:
    name_w = max(len(r.name) for r in results)
    lines = [
        f"{'check':<{name_w}}  {'status':<12}  {'measured':>10}  {'tolerance':>10}  tolerance basis",
        "-" * (name_w + 68),
    ]
    for r in results:
        status_str = f"SKIP({r.skip_reason})" if r.skipped else r.status
        lines.append(
            f"{r.name:<{name_w}}  {status_str:<12}  {r.measured:>10.3e}  "
            f"{r.tolerance:>10.3e}  {r.tolerance_basis}"
        )
    lines.append("")
    lines.append("Details:")
    for r in results:
        lines.append(f"  {r.name}: {r.detail}")
    return "\n".join(lines)


def _json_payload(results: list[CheckResult]) -> dict[str, object]:
    failed = [r.name for r in results if not r.passed and not r.skipped]
    skipped = [r.name for r in results if r.skipped]
    return {
        "checks": [
            {
                "name": r.name,
                "status": r.status,
                "passed": r.passed,
                "measured": r.measured,
                "tolerance": r.tolerance,
                "tolerance_basis": r.tolerance_basis,
                "detail": r.detail,
                "skipped": r.skipped,
                "skip_reason": r.skip_reason,
            }
            for r in results
        ],
        "passed": len(failed) == 0,
        "failed": failed,
        "skipped": skipped,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify closed-form analytic fields satisfy magnetostatic identities and limits."
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="emit JSON on stdout")
    args = parser.parse_args(argv)

    results = run_checks()
    failed = [r for r in results if not r.passed and not r.skipped]
    passed_count = sum(1 for r in results if r.passed and not r.skipped)

    if args.as_json:
        print(json.dumps(_json_payload(results), indent=2, allow_nan=False))
    else:
        print(_format_table(results))
        print(f"\nanalytic identities: {passed_count}/{len(results)} passed")
        if failed:
            print("\nFAILED:")
            for r in failed:
                print(
                    f"  {r.name}: measured={r.measured:.3e}, tolerance={r.tolerance:.3e} "
                    f"({r.detail})"
                )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
