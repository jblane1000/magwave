# ADR 0015: Tier 2 linear permeable sphere (body-fitted cubed-sphere hex mesh)

- Status: accepted
- Date: 2026-12-03

## Context

Phase A1 (`docs/adr/0014-tier2-elmer-adapter.md`) established the Tier 2 Docker subprocess adapter
for free-space uniform fields and circular loops (`materials=frozenset({"air"})`). Phase A2 adds
the first linear permeable body: a soft-magnetic sphere in a uniform applied magnetic field.
Because permeability jumps (`mu_r = 100`) amplify boundary demagnetisation-factor errors, the mesh
must conform smoothly to the spherical interface without staircase facets, and the edge-element
formulation must remain accurate on flared non-affine hexahedra.

## Decision

- **Body-fitted cubed-sphere all-hex meshing.** `write_sphere_box_mesh` generates an all-hexahedral
  mesh in pure Python (no Gmsh, Elmer, or numpy dependency) by inscribing a cube of half-side
  `a = R / sqrt(3)` inside the sphere, mapping six radial shells onto the exact spherical interface
  (`abs(|p - center| - R) <= 1e-12 * R`), and grading six outer air shells to the enclosing box
  while placing exact nodes at every on-axis exterior probe (`axis_probe_radii`). Staircase voxel
  approximations are refused, every hexahedron is verified to have strictly positive volume, and all
  box faces follow `CANONICAL_HEX_FACES`.
  -- enforced-by: tests/test_elmer_permeable.py::test_sphere_box_mesh_is_body_fitted
- **Linear permeable assembly on iterative WhitneyAVSolver with Lagrange gauge and Piola transform.**
  `sphere_uniform_field_sif` defines two bodies (`Body 1` air with `mu_r = 1.0`, `Body 2` sphere with
  resolved `mu_r`) on `Equation 1` using `bicgstab2`, `Use Lagrange Gauge = Logical True`,
  `Preconditioning = none`, and `Use Piola Transform = Logical True` (required on flared non-affine
  cubed-sphere hexahedra so even `mu_r = 1.0` preserves a uniform field). `ElmerEngine.capabilities()`
  declares `materials=frozenset({"air", "linear_permeable"})`, while `validate()` refuses
  non-sphere permeable shapes, multi-body assemblies, and sphere-plus-coil pairings before solving.
  -- enforced-by: tests/test_elmer_permeable.py::test_elmer_permeable_capabilities_and_refusals
- **Closed-form permeable-sphere 1 % accuracy and refinement gate.** A linear permeable sphere
  (`R = 10 mm`, `mu_r = 100`, `B0 = 0.02 T`) must match both the uniform interior closed form and the
  on-axis exterior dipole closed form within 1 % at `mesh_resolution=1` (`_SPHERE_FACE_BASE = 12`)
  and `mesh_resolution=2`, with maximum relative error falling under refinement.
  -- enforced-by: tests/test_elmer_permeable.py::test_elmer_sphere_in_uniform_field_closed_form

## Consequences

- Tier 2 can solve a single linear permeable sphere in a uniform applied field while keeping the
  Phase A1 air-only decks and meshes unchanged.
- Non-spherical permeable bodies, loop-plus-permeable assemblies, nonlinear B-H curves, TEAM 20,
  forces, and open boundaries remain explicitly refused until later Phase A2/Phase B dispatches.
