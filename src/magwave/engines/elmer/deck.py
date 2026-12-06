"""Elmer 3D MagnetoDynamics SIF deck builders."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...materials.nonlinear import validate_bh_table
from ...units import MU0

_SOLVER_BLOCK = """Solver 1
  Exec Solver = Always
  Equation = "mgdyn"
  Procedure = "MagnetoDynamics" "WhitneyAVSolver"
  Variable = "AV"
  Fix Input Current Density = Logical false
  Use Lagrange Gauge = Logical True
  Lagrange Gauge Penalization Coefficient = Real 1.0
  Use Tree Gauge = Logical False
  Linear System Symmetric = Logical True
  Linear System Solver = iterative
  Linear System Iterative Method = bicgstab2
  Linear System Preconditioning = none
  Linear System Max Iterations = 5000
  Linear System Convergence Tolerance = 1.0e-10
  Linear System Residual Output = 50
  Nonlinear System Max Iterations = 1
  Steady State Convergence Tolerance = 1e-11
End

Solver 2
  Exec Solver = Always
  Equation = "MGDynamicsCalc"
  Procedure = "MagnetoDynamics" "MagnetoDynamicsCalcFields"
  Potential Variable = String "AV"
  Calculate Magnetic Field Strength = Logical True
  Calculate Magnetic Flux Density = Logical True
  Calculate Elemental Fields = Logical True
  Linear System Solver = iterative
  Linear System Iterative Method = cg
  Linear System Preconditioning = none
  Linear System Max Iterations = 3000
  Linear System Convergence Tolerance = 1e-12
End
"""


def _header_and_simulation(mesh_dir: str) -> str:
    return f"""Header
  Mesh DB "." "{mesh_dir}"
End

Simulation
  Max Output Level = 5
  Coordinate System = Cartesian 3D
  Simulation Type = Steady State
  Steady State Max Iterations = 1
  Output Intervals = 1
End

Constants
  Permittivity of Vacuum = 8.8542e-12
  Permeability of Vacuum = {MU0:.16e}
End
"""


def _output_solver(output_name: str) -> str:
    return f"""Solver 3
  Exec Solver = After Simulation
  Equation = "result output"
  Procedure = "ResultOutputSolve" "ResultOutputSolver"
  Output File Name = "{output_name}"
  Vtu Format = Logical True
End
"""


def uniform_field_sif(
    *,
    b0_z: float,
    outer_boundary_ids: Sequence[int],
    output_name: str,
    mesh_dir: str = "mesh",
) -> str:
    """Build a 3D Elmer SIF deck for a uniform applied field ``(0, 0, b0_z)``."""
    bids = list(outer_boundary_ids)
    if not bids:
        raise ValueError("outer_boundary_ids must not be empty")
    bids_text = " ".join(str(bid) for bid in bids)
    b0_expr = f"{float(b0_z):.17g}"
    return (
        _header_and_simulation(mesh_dir)
        + f"""
Body 1
  Target Bodies(1) = 1
  Name = "Air"
  Equation = 1
  Material = 1
End

Equation 1
  Active Solvers(3) = 1 2 3
End

Material 1
  Relative Permeability = 1.0
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

{_SOLVER_BLOCK}
{_output_solver(output_name)}
Boundary Condition 1
  Target Boundaries({len(bids)}) = {bids_text}
  Name = "outer"
  AV {{e}} 1 = Variable Coordinate 2
    Real MATC "-0.5*({b0_expr})*tx"
  AV {{e}} 2 = Variable Coordinate 1
    Real MATC "0.5*({b0_expr})*tx"
  AV {{e}} 3 = Real 0.0
End
"""
    )


def loop_sif(
    *,
    current: float,
    wire_area: float,
    outer_boundary_ids: Sequence[int],
    output_name: str,
    mesh_dir: str = "mesh",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    """Build a 3D Elmer SIF deck for a circular loop with azimuthal current density."""
    if wire_area <= 0.0:
        raise ValueError(f"wire_area must be positive, got {wire_area!r}")
    bids = list(outer_boundary_ids)
    if not bids:
        raise ValueError("outer_boundary_ids must not be empty")
    bids_text = " ".join(str(bid) for bid in bids)

    j0 = float(current) / float(wire_area)
    j0_expr = f"{j0:.17g}"
    cx, cy = float(center[0]), float(center[1])
    if cx == 0.0 and cy == 0.0:
        dx_expr = "tx(0)"
        dy_expr = "tx(1)"
    else:
        dx_expr = f"(tx(0)-({cx:.17g}))"
        dy_expr = f"(tx(1)-({cy:.17g}))"
    rad_expr = f"sqrt({dx_expr}^2+{dy_expr}^2)"

    return (
        _header_and_simulation(mesh_dir)
        + f"""
Body 1
  Target Bodies(1) = 1
  Name = "Air"
  Equation = 1
  Material = 1
End

Body 2
  Target Bodies(1) = 2
  Name = "Loop"
  Equation = 1
  Material = 1
  Body Force = 1
End

Equation 1
  Active Solvers(3) = 1 2 3
End

Material 1
  Relative Permeability = 1.0
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

{_SOLVER_BLOCK}
{_output_solver(output_name)}
Body Force 1
  Name = "Loop current"
  Current Density 1 = Variable Coordinate 1, Coordinate 2
    Real MATC "-({j0_expr})*{dy_expr}/{rad_expr}"
  Current Density 2 = Variable Coordinate 1, Coordinate 2
    Real MATC "({j0_expr})*{dx_expr}/{rad_expr}"
  Current Density 3 = Real 0.0
End

Boundary Condition 1
  Target Boundaries({len(bids)}) = {bids_text}
  Name = "outer"
  AV {{e}} 1 = Real 0.0
  AV {{e}} 2 = Real 0.0
  AV {{e}} 3 = Real 0.0
End
"""
    )


_SPHERE_SOLVER_BLOCK = _SOLVER_BLOCK.replace(
    '  Variable = "AV"\n',
    '  Variable = "AV"\n  Use Piola Transform = Logical True\n',
    1,
).replace(
    '  Potential Variable = String "AV"\n',
    '  Potential Variable = String "AV"\n  Use Piola Transform = Logical True\n',
    1,
)


def sphere_uniform_field_sif(
    *,
    b0_z: float,
    mu_r: float,
    outer_boundary_ids: Sequence[int],
    output_name: str,
    mesh_dir: str = "mesh",
    air_body_id: int = 1,
    sphere_body_id: int = 2,
) -> str:
    """Build a 3D Elmer SIF deck for a linear permeable sphere in a uniform applied field."""
    bids = list(outer_boundary_ids)
    if not bids:
        raise ValueError("outer_boundary_ids must not be empty")
    if (
        isinstance(mu_r, bool)
        or not isinstance(mu_r, int | float)
        or not math.isfinite(float(mu_r))
        or float(mu_r) <= 0.0
    ):
        raise ValueError(f"mu_r must be finite and > 0, got {mu_r!r}")
    if int(air_body_id) == int(sphere_body_id):
        raise ValueError("air_body_id and sphere_body_id must be distinct")

    bids_text = " ".join(str(bid) for bid in bids)
    b0_expr = f"{float(b0_z):.17g}"
    mu_r_expr = f"{float(mu_r):.17g}"
    return (
        _header_and_simulation(mesh_dir)
        + f"""
Body 1
  Target Bodies(1) = {int(air_body_id)}
  Name = "Air"
  Equation = 1
  Material = 1
End

Body 2
  Target Bodies(1) = {int(sphere_body_id)}
  Name = "Sphere"
  Equation = 1
  Material = 2
End

Equation 1
  Active Solvers(3) = 1 2 3
End

Material 1
  Relative Permeability = 1.0
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

Material 2
  Relative Permeability = {mu_r_expr}
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

{_SPHERE_SOLVER_BLOCK}
{_output_solver(output_name)}
Boundary Condition 1
  Target Boundaries({len(bids)}) = {bids_text}
  Name = "outer"
  AV {{e}} 1 = Variable Coordinate 2
    Real MATC "-0.5*({b0_expr})*tx"
  AV {{e}} 2 = Variable Coordinate 1
    Real MATC "0.5*({b0_expr})*tx"
  AV {{e}} 3 = Real 0.0
End
"""
    )


def _format_hb_curve_points(
    bh_table: Sequence[Sequence[float]],
    *,
    material_name: str,
    saturation_B: float | None = None,
) -> list[tuple[float, float]]:
    """Validate a ``[H, B]`` table and return Elmer ``(B, H)`` pairs with optional asymptote."""
    validated = validate_bh_table(bh_table, material_name)
    pts: list[tuple[float, float]] = [(float(b), float(h)) for h, b in validated]
    if saturation_B is not None:
        if (
            isinstance(saturation_B, bool)
            or not isinstance(saturation_B, int | float)
            or not math.isfinite(float(saturation_B))
            or float(saturation_B) <= 0.0
        ):
            raise ValueError(f"saturation_B must be finite and > 0, got {saturation_B!r}")
        sat_b = float(saturation_B)
        b_last, h_last = pts[-1]
        last_slope = (h_last - pts[-2][1]) / (b_last - pts[-2][0])
        min_slope = max(last_slope, 0.5 / MU0)
        step = 0.1
        b_join = b_last + step
        h_join = (b_join - sat_b) / MU0
        for _ in range(40):
            b_join = b_last + step
            h_join = (b_join - sat_b) / MU0
            if h_join > h_last and (h_join - h_last) / (b_join - b_last) >= min_slope:
                break
            step *= 2.0
        else:  # pragma: no cover - defensive guard for extreme tables
            raise ValueError(
                f"material {material_name!r}: could not join H-B table to saturation_B={sat_b:g} T"
            )
        pts.append((b_join, h_join))
        for offset in (0.1, 2.0):
            b_ext = b_join + offset
            pts.append((b_ext, (b_ext - sat_b) / MU0))
    return pts


def sphere_nonlinear_uniform_field_sif(
    *,
    b0_z: float,
    bh_table: Sequence[Sequence[float]],
    material_name: str,
    outer_boundary_ids: Sequence[int],
    output_name: str,
    mesh_dir: str = "mesh",
    air_body_id: int = 1,
    sphere_body_id: int = 2,
    saturation_B: float | None = None,
    max_iterations: int = 50,
    nonlinear_tol: float = 1e-8,
    newton_after_iterations: int = 1,
    relaxation_factor: float = 1.0,
    abort_not_converged: bool = True,
) -> str:
    """Build a 3D Elmer SIF deck for a nonlinear permeable sphere in a uniform applied field."""
    bids = list(outer_boundary_ids)
    if not bids:
        raise ValueError("outer_boundary_ids must not be empty")
    if (
        isinstance(b0_z, bool)
        or not isinstance(b0_z, int | float)
        or not math.isfinite(float(b0_z))
    ):
        raise ValueError(f"b0_z must be finite, got {b0_z!r}")
    if int(air_body_id) == int(sphere_body_id):
        raise ValueError("air_body_id and sphere_body_id must be distinct")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")
    if (
        isinstance(nonlinear_tol, bool)
        or not isinstance(nonlinear_tol, int | float)
        or not math.isfinite(float(nonlinear_tol))
        or float(nonlinear_tol) <= 0.0
    ):
        raise ValueError(f"nonlinear_tol must be finite and > 0, got {nonlinear_tol!r}")
    if (
        isinstance(newton_after_iterations, bool)
        or not isinstance(newton_after_iterations, int)
        or newton_after_iterations < 0
    ):
        raise ValueError(
            f"newton_after_iterations must be an integer >= 0, got {newton_after_iterations!r}"
        )
    if (
        isinstance(relaxation_factor, bool)
        or not isinstance(relaxation_factor, int | float)
        or not math.isfinite(float(relaxation_factor))
        or float(relaxation_factor) <= 0.0
        or float(relaxation_factor) > 1.0
    ):
        raise ValueError(f"relaxation_factor must be in (0, 1], got {relaxation_factor!r}")

    hb_points = _format_hb_curve_points(
        bh_table,
        material_name=material_name,
        saturation_B=saturation_B,
    )
    hb_lines = "\n".join(f"      {b:.10g} {h:.10g}" for b, h in hb_points)
    bids_text = " ".join(str(bid) for bid in bids)
    b0_expr = f"{float(b0_z):.17g}"
    abort_str = "True" if abort_not_converged else "False"

    solver_block = f"""Solver 1
  Exec Solver = Always
  Equation = "mgdyn"
  Procedure = "MagnetoDynamics" "WhitneyAVSolver"
  Variable = "AV"
  Use Piola Transform = Logical True
  Fix Input Current Density = Logical false
  Use Lagrange Gauge = Logical True
  Lagrange Gauge Penalization Coefficient = Real 1.0
  Use Tree Gauge = Logical False
  Linear System Symmetric = Logical True
  Linear System Solver = iterative
  Linear System Iterative Method = bicgstab2
  Linear System Preconditioning = none
  Linear System Max Iterations = 5000
  Linear System Convergence Tolerance = 1.0e-10
  Linear System Residual Output = 50
  Nonlinear System Max Iterations = {int(max_iterations)}
  Nonlinear System Convergence Tolerance = {float(nonlinear_tol):.17g}
  Nonlinear System Newton After Iterations = {int(newton_after_iterations)}
  Nonlinear System Relaxation Factor = {float(relaxation_factor):.17g}
  Nonlinear System Abort Not Converged = Logical {abort_str}
  Steady State Convergence Tolerance = 1e-11
End

Solver 2
  Exec Solver = Always
  Equation = "MGDynamicsCalc"
  Procedure = "MagnetoDynamics" "MagnetoDynamicsCalcFields"
  Potential Variable = String "AV"
  Use Piola Transform = Logical True
  Calculate Magnetic Field Strength = Logical True
  Calculate Magnetic Flux Density = Logical True
  Calculate Elemental Fields = Logical True
  Linear System Solver = iterative
  Linear System Iterative Method = cg
  Linear System Preconditioning = none
  Linear System Max Iterations = 3000
  Linear System Convergence Tolerance = 1e-12
End
"""

    return (
        _header_and_simulation(mesh_dir)
        + f"""
Body 1
  Target Bodies(1) = {int(air_body_id)}
  Name = "Air"
  Equation = 1
  Material = 1
End

Body 2
  Target Bodies(1) = {int(sphere_body_id)}
  Name = "Sphere"
  Equation = 1
  Material = 2
End

Equation 1
  Active Solvers(3) = 1 2 3
End

Material 1
  Relative Permeability = 1.0
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

Material 2
  H-B Curve = Variable "dummy"
    Real Cubic Monotone
{hb_lines}
    End
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

{solver_block}
{_output_solver(output_name)}
Boundary Condition 1
  Target Boundaries({len(bids)}) = {bids_text}
  Name = "outer"
  AV {{e}} 1 = Variable Coordinate 2
    Real MATC "-0.5*({b0_expr})*tx"
  AV {{e}} 2 = Variable Coordinate 1
    Real MATC "0.5*({b0_expr})*tx"
  AV {{e}} 3 = Real 0.0
End
"""
    )


def sphere_magnet_sif(
    *,
    magnetization: tuple[float, float, float],
    mu_r: float,
    outer_boundary_ids: Sequence[int],
    output_name: str,
    mesh_dir: str = "mesh",
    air_body_id: int = 1,
    sphere_body_id: int = 2,
) -> str:
    """Build a 3D Elmer SIF deck for a uniformly magnetised sphere in an air box.

    Confirmed against ``/usr/share/elmersolver/lib/SOLVER.KEYWORDS`` (``Material:Real:
    'Magnetization 1'``, ``'Magnetization 2'``, ``'Magnetization 3'``) and the Elmer
    Models Manual *MagnetoDynamics* chapter (``WhitneyAVSolver``). Elmer uses
    ``B = mu0 * mu_r * (H + M_elmer)``, whereas ``B = mu0 * mu_r * H + mu0 * Mp``
    requires ``M_elmer = Mp / mu_r`` when ``mu_r != 1``.
    """
    bids = list(outer_boundary_ids)
    if not bids:
        raise ValueError("outer_boundary_ids must not be empty")
    if (
        isinstance(mu_r, bool)
        or not isinstance(mu_r, int | float)
        or not math.isfinite(float(mu_r))
        or float(mu_r) <= 0.0
    ):
        raise ValueError(f"mu_r must be finite and > 0, got {mu_r!r}")
    if len(magnetization) != 3 or any(
        isinstance(val, bool) or not isinstance(val, int | float) or not math.isfinite(float(val))
        for val in magnetization
    ):
        raise ValueError(f"magnetization must be 3 finite numbers, got {magnetization!r}")
    if int(air_body_id) == int(sphere_body_id):
        raise ValueError("air_body_id and sphere_body_id must be distinct")

    mur_val = float(mu_r)
    m_elmer = (
        float(magnetization[0]) / mur_val,
        float(magnetization[1]) / mur_val,
        float(magnetization[2]) / mur_val,
    )
    bids_text = " ".join(str(bid) for bid in bids)
    return (
        _header_and_simulation(mesh_dir)
        + f"""
Body 1
  Target Bodies(1) = {int(air_body_id)}
  Name = "Air"
  Equation = 1
  Material = 1
End

Body 2
  Target Bodies(1) = {int(sphere_body_id)}
  Name = "Sphere"
  Equation = 1
  Material = 2
End

Equation 1
  Active Solvers(3) = 1 2 3
End

Material 1
  Relative Permeability = 1.0
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

Material 2
  Relative Permeability = {mur_val:.17g}
  Magnetization 1 = Real {m_elmer[0]:.17g}
  Magnetization 2 = Real {m_elmer[1]:.17g}
  Magnetization 3 = Real {m_elmer[2]:.17g}
  Relative Permittivity = 1.0
  Electric Conductivity = 0.0
End

{_SPHERE_SOLVER_BLOCK}
{_output_solver(output_name)}
Boundary Condition 1
  Target Boundaries({len(bids)}) = {bids_text}
  Name = "outer"
  AV {{e}} 1 = Real 0.0
  AV {{e}} 2 = Real 0.0
  AV {{e}} 3 = Real 0.0
End
"""
    )
