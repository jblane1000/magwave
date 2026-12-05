# ADR 0016: Tier 2 nonlinear permeable steel on WhitneyAVSolver

- Status: accepted
- Date: 2026-12-05

## Context

Phase A2 (`docs/adr/0015-tier2-permeable-sphere.md`) added body-fitted cubed-sphere all-hex
meshing for linear permeable spheres (`materials=frozenset({"air", "linear_permeable"})`), while
hard-coding `Nonlinear System Max Iterations = 1` and refusing any nonlinear material model. Real
electrical steel saturates above the B–H knee, so Tier 2 must solve nonlinear `H-B Curve` tables
using `steel-team20` (`src/magwave/materials/library.json`) and validate the 3D Elmer solution
against MagWave's verified Tier 1 (`fem2d`) axisymmetric Newton solver.

## Decision

- **Honest nonlinear capability and strict validation gate.** `ElmerEngine.capabilities()` declares
  `materials=frozenset({"air", "linear_permeable", "nonlinear_permeable"})`, while
  `ElmerEngine(material_model="nonlinear").validate()` refuses any permeable component whose
  material lacks `bh_table` or combines `material_model="nonlinear"` with a scalar `mu_r` override
  using `E_UNSUPPORTED_MATERIAL` (never silently downgrading to `linear_permeable`), and refuses
  invalid tables with `validate_bh_table`'s own error message. Non-sphere shapes, multi-body
  assemblies, and sphere-plus-coil pairings remain refused with `E_UNSUPPORTED_MATERIAL`.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_capabilities_and_validation_gate
- **Verbatim H–B table with `Real Cubic Monotone` and `saturation_B` asymptote.** Verified against
  the container's `SOLVER.KEYWORDS` (`Material:Real: 'H-B Curve'`) and `MagnetoDynamics.so` /
  `libelmersolver.so` (corresponding to the Elmer Models Manual *MagnetoDynamics* chapter),
  `sphere_nonlinear_uniform_field_sif` emits `H-B Curve = Variable "dummy"` with
  `Real Cubic Monotone` containing all 38 `(B, H)` pairs verbatim from `steel-team20` followed by
  an exact `H = (B - saturation_B) / MU0` asymptote tail (`Ms = 2.16 T`) above `B_last = 2.30 T`
  so differential permeability decays to `MU0` in deep saturation rather than freezing at the final
  tabulated segment slope.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_deck_and_convergence_parser
- **Newton–Raphson solver controls without adopting arXiv:2408.12283 rate theory.** Nonlinear
  decks drive `WhitneyAVSolver` (`bicgstab2`, `Use Lagrange Gauge = Logical True`,
  `Use Tree Gauge = Logical False`, `Use Piola Transform = Logical True`) with
  `Nonlinear System Max Iterations` (default `50`), `Nonlinear System Convergence Tolerance = 1e-8`,
  `Nonlinear System Newton After Iterations = 1`, `Nonlinear System Relaxation Factor = 1.0`, and
  `Nonlinear System Abort Not Converged = Logical True`. Linear decks (`uniform_field_sif`,
  `loop_sif`, `sphere_uniform_field_sif`) remain untouched. Rate constants and P2 error bounds from
  arXiv:2408.12283 are explicitly not adopted for Elmer's lowest-order Whitney edge elements.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_deck_and_convergence_parser
- **Pinned solver version and Docker image digest provenance.** `ElmerEngine` pins provenance to
  both the solver version string `9.0 (Rev: unknown, Compiled: 2024-04-12)` parsed from `solve.log`
  and the container image digest
  `sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17` for
  `scimulate/elmer:latest`.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_provenance_pins_version_and_digest
- **Fail-closed FR-042 convergence reporting.** `nonlinear_convergence_from_log` parses
  `ComputeChange: NS (ITER=...) (NRM,RELC): ... :: mgdyn` (ignoring post-processing
  `:: mgdynamicscalc` lines), rejects non-converged or aborted logs (`converged: NO`,
  `RELC > tol`, missing iteration lines) by raising `EngineError` with `E_NOT_CONVERGED` before
  reading VTU output or writing results artefacts, and surfaces `converged`, `iterations`,
  `final_relative_residual`, `nodes`, and `elements` in nonlinear `.results.json`/`.results.csv`
  and stdout summaries.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_non_convergence_refused
- **Gate 1 — Two-code agreement against Tier 1 `fem2d`.** On a `steel-team20` sphere (`R = 10 mm`)
  in `B0 = 0.6 T` (interior across the B–H knee), `ElmerEngine(material_model="nonlinear")` and
  `Fem2dEngine(material_model="nonlinear")` must agree within `2 %` at the centre probe and `5 %`
  at exterior probes where `|B| >= 10 %` of peak.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_two_code_agreement_gate1
- **Gate 2 — Iteration-count invariance (`N` vs `2N`).** Solving the same `B0 = 0.6 T` sphere at
  `max_iterations = 25` and `max_iterations = 50` must both report converged and agree within
  `1e-3` relative at every probe, demonstrating convergence rather than cap truncation.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_iteration_count_invariance_gate2
- **Gate 3 — Low-field initial permeability and high-field saturation physics.** At `B0 = 0.002 T`
  (below the lowest tabulated point `0.01 T`), the nonlinear solver must match the closed-form
  linear sphere (`mu_r = 294.7`) within `2 %`; at high applied fields (`B0 = 1.0 T` and `1.5 T`),
  differential slope `dB/dH` must fall monotonically toward `MU0`.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_nonlinear_saturation_physics_gate3
- **Gate 4 — Byte-identical linear and air default paths.** Air-only and `linear_permeable` cases
  continue to emit the unchanged Phase A1/A2 SIF decks and produce byte-identical `.results.json`
  and `.results.csv` artefacts with no nonlinear convergence block injected.
  -- enforced-by: tests/test_elmer_nonlinear.py::test_elmer_default_path_guard_gate4

## Consequences

- Tier 2 can solve nonlinear `steel-team20` spheres across the full magnetisation curve from the
  initial linear toe through deep saturation while keeping air-only and `linear_permeable` outputs
  byte-identical.
- Open boundaries (Phase B2), TEAM 20 (Phase B3), Tier 2 forces, non-spherical permeable shapes,
  and multi-body assemblies remain explicitly refused until their respective stages land.
