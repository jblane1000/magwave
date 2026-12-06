# ADR 0017: Tier 2 open-boundary truncation measurement on a magnetised sphere

- Status: accepted
- Date: 2026-12-05

## Context

Every Tier 2 (`ElmerEngine`) 3D domain is truncated to a finite all-hex box closed by a
zero-tangential-potential Dirichlet wall (`AV {e} 1..3 = 0.0`). Phases A1–B1
(`docs/adr/0014-tier2-elmer-adapter.md`, `docs/adr/0015-tier2-permeable-sphere.md`,
`docs/adr/0016-tier2-nonlinear-material.md`) validated uniform applied fields, circular loops, and
linear/nonlinear permeable spheres in uniform fields, but shipped no magnetised body source and had
no measurement of box-truncation error inside a bounded evaluation subdomain.

Phase B2 implements the uniformly magnetised sphere (`R = 1 cm`, `Mp = 3.2e5 A/m` along `+z`,
`mu_r` in `{1.0, 1.6}`) as a magnetised body on Tier 2 alongside the closed-form analytic reference
from arXiv:2611.15453 (`§4.4`, eqs (22)–(23), (30), Tables 2–3, 5, 7), and measures box truncation
across `5R`, `10R`, and `20R` before deciding whether an asymptotic boundary condition (ABC) is
warranted.

## Measured Truncation Table

Deterministic 49-probe grid strictly inside `Omega_b = {|r| < 5R}`: 7 interior nodes on the
inscribed cube (`a_half = R / sqrt(3)` at `(0, 0, 0)` and `(+-0.5*a_half, 0, 0)`,
`(0, +-0.5*a_half, 0)`, `(0, 0, +-0.5*a_half)`) plus 42 exterior nodes on all six coordinate axes at
`{1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5} * R`. Nested cubed-sphere mesh (`n_face = 12`,
`shell_layers = 3`, `inner_layers = 10` inside `inner_box_half = 5R`) holds the `[-5R, 5R]^3`
submesh identical across box half-extents (`15 171` unique inner nodes, `14 688` inner hexes).

| Box half-extent | `mu_r` | Probes | Total nodes / elems | Centre `B_in` rel. err (`<= 1 %`) | 49-probe rel. L2 (`sqrt`) | 49-probe `L2^2` | 42-probe exterior rel. L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `5R` (`0.05 m`) | `1.0` | `49` | `15 187 / 14 688` | `0.4780 %` | `1.3758 %` | `1.8929e-04` | `6.0632 %` |
| `10R` (`0.10 m`) | `1.0` | `49` | `16 919 / 16 416` | `0.0578 %` | `0.2993 %` | `8.9606e-06` | `1.3598 %` |
| `20R` (`0.20 m`) | `1.0` | `49` | `18 651 / 18 144` | `0.0053 %` | `0.2703 %` | `7.3070e-06` | `1.2670 %` |
| `10R` (`0.10 m`) | `1.6` | `49` | `16 919 / 16 416` | `0.0770 %` | `0.3101 %` | `9.6191e-06` | `1.3852 %` |

The measured metric is a **probe-sampled** relative L2 over those 49 deterministic nodes inside
`Omega_b`, not arXiv:2611.15453's continuous volume L2 norm over `|r| < 5R` (eq (A.1)), because
`ElmerEngine` exposes exact nodal probe samples (`Result.samples`) rather than post-processing
quadrature over element interiors.

## Decision

- **Closed-form analytic sphere yardstick with general `mu_r` effective moment.**
  `src/magwave/analytic.py` provides `sphere_magnet_effective_moment`, `sphere_magnet_B`,
  `sphere_magnet_A`, and `sphere_magnet_energies` matching arXiv:2611.15453 eqs (22)–(23), (30)
  and Tables 2–3 within `2.8e-8` relative. The exterior dipole moment is
  `4 * pi * R**3 * Mp / (mu_r + 2)` rather than `(4/3) * pi * R**3 * Mp` (`mu_r = 1` special case
  only), and electrostatics remains excluded from `src/magwave/analytic.py`.
  -- enforced-by: tests/test_elmer_open_boundary.py::test_analytic_sphere_magnet_yardstick_gate1
- **Magnetised sphere body path without stacked-sheet surrogates or solver drift.**
  `cases.Magnet` supports `kind="sphere"` and optional positive `mu_r` (`omitted` when `None`),
  while `sphere_magnet_sif` models a magnetised solid body using Elmer's `Material:Real` keywords
  `'Magnetization 1'`, `'Magnetization 2'`, and `'Magnetization 3'` (confirmed against
  `/usr/share/elmersolver/lib/SOLVER.KEYWORDS` in `scimulate/elmer:latest` and the Elmer Models
  Manual *Computation of Magnetic Fields in 3D* / *MagnetoDynamics* `WhitneyAVSolver` section;
  image ships no PDF). Because Elmer solves `B = mu0 * mu_r * (H + M_elmer)`, `Material 2` emits
  `Magnetization i = Mp_i / mu_r` alongside `Relative Permeability = mu_r` and keeps A2's linear
  `_SPHERE_SOLVER_BLOCK` unchanged (`WhitneyAVSolver`, `Use Piola Transform = Logical True`,
  `Use Lagrange Gauge = Logical True`, `bicgstab2`, `none` preconditioning).
  -- enforced-by: tests/test_elmer_open_boundary.py::test_magnetised_sphere_schema_deck_and_nested_mesh
- **Interior uniform field gate (Gate 2).** `B_in` at the sphere centre matches
  `2 * MU0 * Mp / (mu_r + 2)` within `1 %` for `mu_r = 1.0` (`5R`, `10R`, `20R`) and `mu_r = 1.6`
  (`10R`), verifying the magnetised-body constitutive path independently of outer boundary size.
  -- enforced-by: tests/test_elmer_open_boundary.py::test_elmer_magnetised_sphere_interior_field_gate2
- **Monotonic truncation decay and 20R ceiling (Gate 3).** On the nested `inner_box_half = 5R`
  cubed-sphere mesh, the 49-probe relative L2 error inside `Omega_b = {|r| < 5R}` decreases
  strictly monotonically from `5R` (`1.3758 %`) to `10R` (`0.2993 %`) to `20R` (`0.2703 %`) for
  `mu_r = 1.0` and satisfies `<= 2 %` at `20R`.
  -- enforced-by: tests/test_elmer_open_boundary.py::test_elmer_truncation_sweep_decays_gate3
- **Byte-identical air and linear permeable default paths (Gate 4).** `uniform_field_sif`,
  `loop_sif`, `sphere_uniform_field_sif`, and `write_sphere_box_mesh(..., inner_box_half=None)`
  remain untouched, and air-only and `linear_permeable` cases produce deterministic results
  artefacts matching the pre-B2 baseline.
  -- enforced-by: tests/test_elmer_open_boundary.py::test_elmer_open_boundary_default_path_guard_gate4
- **Defer asymptotic boundary condition (Phase B2b) based on measured 10R truncation.** For the
  single magnetised sphere, box truncation at `10R` produces `0.2993 %` (`mu_r = 1.0`) and
  `0.3101 %` (`mu_r = 1.6`) 49-probe relative L2 error and `0.0578 %` / `0.0770 %` centre `B_in`
  error, so an asymptotic Robin BC is not warranted for single-sphere `10R` runs and is deferred.
  This decision explicitly does **not** transfer to non-spherical bodies (cylinders, blocks) or
  multi-body TEAM 20 assemblies (`Phase B3`), which must be judged by their own measurements.
  -- prose-only: architectural scope decision deferring B2b ABC until non-sphere / TEAM 20 measurements justify it

## Known Limits

- Probe-sampled vs continuous norm: The 49-probe L2 metric samples 7 interior nodes and 42
  on-axis exterior nodes rather than integrating `||B_elmer - B_exact||_L2 / ||B_exact||_L2`
  continuously over element volumes in `Omega_b`.
- No transfer to non-sphere geometries: A dipole field decays as `1/r^3`; finite cylinders,
  bars, or multi-body assemblies with lower-order multipoles or net pole faces decay more slowly
  at the same `L / R` ratio.
- Rectangular box vs spherical outer boundary: `write_sphere_box_mesh` imposes `AV {e} = 0` on
  a cube `[-L, L]^3`, not a spherical shell `|r| = L`, so published spherical-shell truncation
  percentages are context only and never serve as thresholds here.
- No electrostatics: Electrostatic sphere benchmarks remain out of scope for MagWave.

## Consequences

- Tier 2 (`ElmerEngine`) now supports `Magnet(kind="sphere")` with optional `mu_r` alongside
  explicit `box_half_extent` and `inner_box_half` controls, while keeping Tier 0 (`MagpylibEngine`)
  and Tier 1 (`Fem2dEngine`) honest refusals intact.
- Air-only, `linear_permeable`, and `nonlinear_permeable` paths are unchanged, and no Robin/ABC
  boundary term is added ahead of TEAM 20 (`Phase B3`).
