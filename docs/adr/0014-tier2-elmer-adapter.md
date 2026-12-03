# ADR 0014: Tier 2 Elmer 3D adapter

- Status: accepted
- Date: 2026-12-03

## Context

MagWave Tier 0 (`magpylib`) models analytic free-space sources, and Tier 1 (`fem2d`) solves
axisymmetric `(r, z, A_phi)` problems. Fully 3D geometries require an external 3D finite-element
solver (M7). Under ADR 0002 (Apache-2.0 licence boundary), MagWave cannot link against GPL libraries
such as Elmer or Gmsh in process.

## Decision

- **External Docker subprocess boundary.** `ElmerEngine` invokes `ElmerSolver` exclusively as a
  Docker subprocess over an isolated temporary directory and never imports Elmer or Gmsh in Python.
  -- enforced-by: tests/test_adr_enforcement.py::test_adr0002_gmsh_and_elmer_stay_out_of_process
- **Explicit 3D symmetry declaration.** Cases must declare `frame.symmetry = "none"` to run on
  `ElmerEngine`; axisymmetric cases are refused with `E_REQUIRES_FULL_3D` rather than silently
  revolved, and `Fem2dEngine` refuses `frame.symmetry != "axisymmetric"` with `E_NOT_AXISYMMETRIC`.
  -- enforced-by: tests/test_m7_symmetry.py::test_frame_symmetry_none_roundtrips_and_fem2d_refuses
- **Honest Phase A1 capabilities.** `ElmerEngine.capabilities()` declares `rung="Tier 2"`,
  `materials=frozenset({"air"})`, `coil_kinds=frozenset({"loop"})`, and `force_methods=()`, refusing
  unsupported components, multi-turn loops, and non-`B` probes before solving.
  -- enforced-by: tests/test_elmer_engine.py::test_elmer_capabilities_honest_for_phase_a1
- **Pinned solver and image provenance.** `ElmerEngine` sets `engine_version` to
  `ElmerSolver <version>; image <ref>@<digest>` using the version parsed from the solve log and the
  inspected container digest, with no timestamps.
  -- enforced-by: tests/test_elmer_engine.py::test_provenance_formatting
- **Internal deterministic all-hex meshing.** Box meshes (`write_box_mesh`) and O-grid meshes
  (`write_ogrid_mesh`) are generated in pure Python with canonical hex face ordering, positive 2D
  shoelace areas, and exact mesh nodes placed at every probe (`node_at` refuses off-mesh probes).
  -- enforced-by: tests/test_elmer_engine.py::test_ogrid_mesh_invariants_and_canonical_faces
- **Iterative WhitneyAVSolver with Lagrange gauge.** Both 3D SIF decks configure `WhitneyAVSolver`
  with `bicgstab2`, `Use Lagrange Gauge = Logical True`, and `Use Tree Gauge = Logical False`
  instead of a direct solver or tree gauge, because the default tree gauge fails on the
  multiply-connected circular loop domain and UMFPACK exceeds memory on the 3D loop mesh.
  -- enforced-by: tests/test_elmer_engine.py::test_deck_uses_iterative_lagrange_gauge_not_tree_gauge

## Consequences

- Phase A1 delivers end-to-end 3D Elmer plumbing for uniform applied fields and single-turn circular
  loops in air without adding any Python runtime dependencies.
- Phase A2 can add permeable bodies, nonlinear B-H tables, and TEAM 20 on top of the same adapter
  boundary and O-grid/box mesh infrastructure.
