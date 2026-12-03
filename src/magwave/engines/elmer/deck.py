"""Elmer 3D MagnetoDynamics SIF deck builders."""

from __future__ import annotations

from collections.abc import Sequence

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
