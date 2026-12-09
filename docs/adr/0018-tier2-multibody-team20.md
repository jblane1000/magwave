# ADR 0018: Tier 2 multi-body assembly mesher and TEAM 20 field model

- Status: accepted
- Date: 2026-12-08

## Context

Through Phase B2 (`docs/adr/0014`–`0017`) every Tier 2 domain was built by
`write_sphere_box_mesh`, which meshes exactly one body-fitted sphere inside an all-hex box and
accepts one permeable body. The Tier 2 deck builders accept one source component (a uniform field,
a single-turn circular loop, or one sphere magnet) plus at most one permeable sphere. The benchmark
that makes a 3-D magnetostatics code credible to third parties — TEAM 20, a pot magnet with a
rectangular centre pole and a five-plate steel yoke driven by a rectangular-section dc coil — cannot
be expressed in that model at all: its bodies have flat faces and the yoke is one steel region made
of five plates.

Phase B3a therefore adds a second mesher and a second deck path rather than generalising the sphere
path, because the sphere path's acceptance (closed-form sphere fields, `docs/adr/0015`) is what
proves it and nothing about a rectangular assembly would be tested by it. Phase B3a validates the
**field** only; the force on the pole is Phase B3b, so that a failure in the assembly is not
confused with a failure in the force post-processor.

## Decision

- **Structured axis-aligned tensor grid instead of gmsh.** Every TEAM 20 body is an axis-aligned
  box, so the union of all box face coordinates on each axis, split by `element_size` inside the
  device window and grown geometrically into the far air, produces a conforming all-hex mesh whose
  cells lie wholly inside one region. The mesh is exact for these bodies: no staircasing, no
  curvature error, no external meshing dependency, and deterministic byte-identical output. A gmsh
  path would add a GPL-subprocess dependency and a non-deterministic mesher for a geometry that is
  already rectangular. Steel volume is checked against the analytic sum of the pole and yoke boxes
  to 0.5 %.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_geometry_selfcheck
- **Every hex must have positive volume and the outer box must be closed.** The mesher asserts a
  positive `_hex_volume` per element and the six outer faces are the only boundary elements, so
  `AV {e} = 0` closes the domain; a leak would make the linear system singular.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_geometry_selfcheck
- **The coil is four non-overlapping rectangles, not four overlapping corner blocks.** Plan-view
  arms `+y`/`-y` (`|x| <= 37.5 mm`, `19.5 <= |y| <= 37.5 mm`) and `+x`/`-x`
  (`19.5 <= |x| <= 37.5 mm`, `|y| <= 19.5 mm`) tile the annulus exactly: their summed volume equals
  `(75^2 - 39^2) mm^2 * 96.6 mm`, and the assembly schema rejects any two boxes with a positive
  intersection volume. Overlapping corner blocks would double-count current and inflate the
  ampere-turns by 11.8 % while still producing a plausible field.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_coil_drive_gate5
- **Uniform current density per arm, `|J| = AT / (t_radial * h_axial)`, clockwise seen from +z.**
  Integrating `J` over each arm's cross-section recovers `AT = 3000` within 0.1 %, and the four
  tangents circulate consistently, so the flux in the pole is `-z` and the sampled pole mean is
  negative as the measured `-1.75 T` is.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_coil_drive_gate5
- **Corner radii omitted, copper volume delta measured and bounded.** The statement's coil has
  ~23 mm outer and ~5 mm inner corner radii on a common corner centre `(+-14.5, +-14.5) mm`; the
  sharp four-rectangle model over-estimates copper by **11.78 %** (396 446 mm^3 against
  354 657 mm^3). The delta is pinned in a test rather than described, and the field gate is what
  bounds its consequence.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_coil_volume_delta_is_reported_and_bounded
- **Nonlinear steel on pole and yoke through one shared `Material 2`.** Both steel regions reference
  the same `H-B Curve` block, built by the B1 `_format_hb_curve_points` helper, so the
  `steel-team20` table plus the `B = mu0*H + 2.16 T` tail is applied on every steel body rather than
  on one sphere. Newton iteration count, final residual and convergence flag are reported per solve
  and an unconverged solve raises `E_NOT_CONVERGED` instead of returning a result.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_convergence_gate3
- **`magwave.case/2` gains two optional keys instead of a version bump.** `assembly` declares the
  regions, the outer box and the element size; `averages` declares sampled plane averages. Both are
  omitted from `to_dict()` when absent, so all 27 benchmark records and the six shipped examples
  serialise byte-identically, and a new case is an addition with its own provenance. A
  `magwave.case/3` would have rewritten the frozen corpus and made review impossible.
  -- enforced-by: tests/test_cases_permeable.py::test_schema_files_still_load_unchanged
- **Tier 0 and Tier 1 refuse an assembly case by name.** `MagpylibEngine.validate()` and
  `Fem2dEngine.validate()` return errors for `case.assembly` and `case.averages` instead of ignoring
  a field they cannot model, which is the failure mode FR-041 and NFR-8 exist to forbid.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_assembly_case_roundtrip_and_tier_refusals
- **A sampled uniform-grid average substitutes for the statement's path integral.** The statement
  defines the pole and yoke values as averages along a line; our probe model is point-based, so each
  average is the unweighted mean of a uniform grid of exact mesh nodes on the plane (`z = 75 mm`),
  which is the midpoint-rule value of the surface average. The declared density and the nested
  half-density average are both reported and must agree to 0.5 %, which is what makes the substitute
  checkable rather than asserted.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_sampled_average_convergence
- **`P2 = (12.5, 5.0, 25.75) mm` sits exactly on the pole's corner edge.** The sampler evaluates the
  shared mesh node, so the value is the nodal average of the surrounding steel and air elements and
  is reported as such; the gated quantity is the pole-mean average, never `P2`.
  -- prose-only: a nodal sample on a material corner has no unique side to evaluate; the number is reported, not gated
- **Air box: a `0.5 m` cube (half-extent `0.25 m`), sized by what the pinned image will solve, not
  by ADR 0017 alone.** ADR 0017 measured `0.2993 %` 49-probe L2 at `10R` and `0.2703 %` at `20R` for
  a dipole-dominant source, which for this assembly's `75 mm` half-height puts the `10R` wall at
  `0.75 m`. At that size the tree-gauge solver on the pinned image segfaults (measured: 81 216 and
  43 296 hexes, core dumped) as it does at `0.45 m` (25 200 hexes); `0.25 m` (22 680 hexes) solves in
  `111 s`. The shipped case is therefore the largest box measured to solve, and the truncation
  residual it leaves is a **known limit**, recorded rather than justified. The ADR 0017 measurement
  still explains the direction: doubling the box buys `0.029` percentage points, so the loss from a
  smaller box is bounded by a few tenths of a percent rather than by an order of magnitude.
  -- prose-only: the truncation comparison is a reported measurement on the pinned image, not a CI assertion
- **Tree gauge instead of Lagrange gauge, `bicgstab2`, no preconditioner, on this path only.** With
  Piola + Lagrange + `bicgstab2` + `none` (the B1 settings) the TEAM 20 system did not reduce its
  residual at all. ILU0/1/2 preconditioning produced NaN or divergence on this build, CG on the
  tree-gauge system reached only `3.0e-2` in 5000 iterations, and the tree gauge is incompatible with
  the Piola transform, which Elmer refuses outright. `tree` gauge with `bicgstab2` and no
  preconditioner is the only configuration measured to reduce the residual monotonically. The Piola
  transform is unnecessary on an axis-aligned hex grid. B1's sphere path keeps its own settings.
  -- prose-only: a solver-configuration measurement on one pinned image, reported in the phase report with its residual trace
- **Mesh gradation: `element_size` in the device window, geometric ratio 2.0 outward, capped at
  `0.15 m`.** The gradients are in the pole, the 7 mm pole-to-coil gap, the 1 mm coil-to-yoke gap and
  the 1.7 mm plate gaps; far air carries only a decaying field. A first version grew the far cells at
  ratio 1.3 from the millimetre near cell, which put 285 480 elements in a 1.5 m box and never
  converged; starting the far growth at `3 * element_size` with a `0.15 m` cap and a `2.0` ratio cuts
  the same box to 162 748 elements at 5 mm. On the shipped `0.5 m` cube the two measured levels are
  `17 136` hexes at `element_size = 14 mm` and `22 680` hexes at `12 mm`.
  -- prose-only: a mesh-policy measurement; the graded mesh's element counts are reported, and Gate 4's refinement ratio is the assertion that the gradation is adequate
- **TEAM 20 field gate: sampled mean pole `Bz` within 4.5 % of `-1.75 T` at 3000 AT.** 4.5 % is the
  published modern-code envelope (LS-DYNA Verification Manual 2025 R1, VM-LSDYNA-EMAG-008), not a
  number chosen here; the measured `-1.75 T` is Nakata et al. (1993) as quoted by the EMWorks
  TEAM 20 note. A miss is reported with its measured value, never bought by widening the tolerance
  or tuning the mesh.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_field_gate1

## Known limits

- Corner radii are omitted; the copper volume is 11.78 % low.
- The averages are sampled uniform-grid means, not the statement's continuous path integral.
- The box is a `0.5 m` cube, not the `1.5 m` cube ADR 0017's `10R` point would justify: the pinned
  image cannot solve the larger grids (tree-gauge segfault above ~25 000 hexes), so the truncation
  residual is a recorded known limit and no larger-box sanity run could be completed.
- `element_size` cannot be refined below the sample-grid spacing: the declared `averages` coordinates
  are mesh lines, so the near-field cell size is floor-bounded by the sample pitch (`3.125 mm` in the
  pole), and the two measurable levels differ by only 1.17x in cell size.
- The inner linear tolerance is `1e-3` (the residual reaches `8.2e-12` on the first Newton step in
  61 iterations, so the target rarely binds), not the `1e-10` B1 used; the Newton residual and
  iteration count are reported per solve.
- No force: `force_methods` stays `()`. Maxwell stress on the centre pole is Phase B3b.
- The nonlinear solve on this image needs a relaxed inner linear tolerance (`1e-6`) and several
  thousand Krylov iterations per Newton step, so the shipped Docker test pair is the practical
  ceiling for this geometry on this hardware.

## Consequences

- Tier 2 can express a multi-body, multi-material, multi-source assembly with flat faces.
- The sphere path is untouched: `uniform_field_sif`, `loop_sif`, `sphere_uniform_field_sif`,
  `sphere_nonlinear_uniform_field_sif`, `sphere_magnet_sif` and `write_sphere_box_mesh` are
  unchanged, and their artefacts are byte-identical to `8c8afc7`.
- The 27-record benchmark corpus is unchanged; `magwave bench` stays 27/27.
