# ADR 0019: Tier 2 TEAM 20 force integration surface and open gate

- Status: accepted
- Date: 2026-12-15

## Context

Phase B3b added a Maxwell-stress post-processor over a closed axis-aligned box on the centre pole.
The Phase B3a field gate passes at 0.32 % against -1.75 T at 3000 AT, and the post-processor
arithmetic is pinned by the synthetic tests in `tests/test_elmer_force.py`. The force gate itself
is open: `|Fz| = 77.2215 N` against the measured `54.4 N`, 41.95 % high on a 5 % gate.

## Decision

- **Resolved air layer required under the integration surface.** A Maxwell-stress surface is only
  as good as the field resolution beneath it, so the 41.95 % miss is a mesh-resolution limit rather
  than a post-processor defect. In the TEAM 20 mesh the 1.6 mm pole-to-plate clearance is one hex
  layer (`z` grid lines at 25.0, 26.6 and 26.7 mm), with the surface's `z_min` face at `z = 25.8 mm`
  midway in that gap, so trilinear sampling blends steel-side interface nodes into the field and no
  closed surface placed inside that layer can produce a converged force. On every side the surface
  also sits inside the first air cell off the pole face (first `x` line at 14.833 mm, first `y`
  line at 7.5 mm).
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Pin the open gate with strict `xfail` instead of tuning it away.** The measured
  `|Fz| = 77.2215 N` against `54.4 N` stays visible and the 5 % assertion survives untouched.
  `test_team20_force_gate_at_3000at` carries `@pytest.mark.xfail(strict=True, ...)`, so a pass
  under 5 % becomes a failure that forces removal of the marker.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Both sensitivity checks show the force is neither quadrature-converged nor mesh-settled.**
  Finer quadrature on the fixed surface, `(9, 5)` to `(17, 9)` samples per face, moves `|Fz|` by
  3.04 %. Pole-only mesh refinement to 0.75x pole sizes moves `|Fz|` by 5.93 % (`77.2215 N` on
  68 850 hexes against `72.9016 N` on 85 500 hexes).
  -- prose-only: both are single-point sensitivity measurements taken on the pinned image and reported by the gated solves, not asserted in CI
- **The clearance is resolvable from the mesher, and the mesher needed a control to do it.** An air
  interval between two body faces takes its cell size from the adjacent bodies, so the 1.6 mm
  clearance stayed at one layer under global refinement: a 0.5x refinement of every region element
  size reached 361 746 hexes and still left one layer. `write_assembly_mesh` now takes
  `layer_overrides`, a list of `(axis, lo, hi, cells)` tuples that forces an elementary axis interval
  to a fixed number of cells, and `ElmerEngine` forwards it as the meshing-only
  `assembly_layer_overrides`, recording it in the solve report. The interval must already be a pair
  of adjacent grid faces, so a typo raises instead of quietly doing nothing, and the default path is
  unchanged.
  -- enforced-by: tests/test_team20_force_mesh.py::test_default_mesh_unchanged

## Round 2: the clearance was resolved and the force still does not converge

Measured 2026-12-15 with the surface definition above, byte-identical between rungs, varying only the
mesh. The ladder refines the first air cell off the pole on x and y (1.75, 1.1667, 0.7778 mm, a ratio of
exactly 1.5) and the clearance layer count (3, 5, 7, odd on purpose so that `z_min = 25.8 mm` stays at
the centre of the middle layer rather than on a grid plane). All three rungs converged, on the pinned
image, with positive hex volumes and steel volume exact to 1e-13.

| rung | hexes | wall (s) | `Fz` (N) | error vs `54.4 N` | quad spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| shipped | 68 850 | 164.35 | −77.2215 | +41.95 % | 3.04 % |
| r1 | 99 640 | 646.76 | −63.6756 | +17.05 % | 7.56 % |
| r2 | 147 392 | 1037.16 | −85.4589 | +57.09 % | 6.48 % |
| r3 | 235 467 | 2112.50 | −68.3037 | +25.56 % | 9.02 % |

Total solve time 3796 s. The convergence ratio `(F1-F2)/(F2-F3)` is **−1.2698**: the sequence
overshoots and comes back, so there is no observed order, no Richardson extrapolation and no
discretisation estimate. At the finer `(17, 9)` quadrature the same three rungs give −59.20, −91.38,
−75.07 N, ratio −1.9737, so the oscillation survives a fourfold increase in face samples. The spread
across the three rungs, 21.78 N on a mean of 72.48 N, bounds any single TEAM 20 force number from this
model family at about ±15 %.

- **The force gate stays open, and the `strict=True` xfail stays with it.** Neither closing condition
  is met: the discretisation error is unbounded rather than `<= 5 %`, and there is no extrapolated
  value to compare against `54.4 N`. The 5 % assertion is untouched.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **The field gate is not mesh-converged either, and that is reported rather than re-baselined.**
  `pole_mean_Bz` reads −1.744406 T (0.3196 %) on the shipped mesh and −1.857908, −2.011970, −1.870937 T
  (6.17 %, 14.97 %, 6.91 %) on the three ladder meshes. The 0.32 % agreement is a property of one
  mesh, so the 4.5 % tolerance is met there and missed on every finer mesh tried. The recorded value
  is unchanged; the finding belongs to whoever owns the field gate.
  -- prose-only: a measured mesh sensitivity of the field gate, reported from the ladder records and not asserted in CI
- **Resolving the clearance is a necessary change and not a sufficient one.** Placing the surface in
  resolved air moves the force from 41.95 % high to 17.05 % high at the coarsest rung that does so,
  and refinement then stops being reproducible. The next step, in order, is to converge the face
  quadrature on one fixed mesh, then refine the pole's axial element size (held at 6 mm in this
  ladder), then take the two remaining one-layer air gaps (1 mm coil-to-leg, 1.7 mm coil-to-plate) out
  with the same `layer_overrides` control, then study the saturated operating point where
  `pole_mean_Bz` oscillates by the same order with less cancellation in the number.
  -- prose-only: a proposed next-step ordering, not a constraint the tree can enforce

## Consequences

- The surface now sits in a resolved air layer on all six faces in every ladder rung, and the force
  still does not converge, so unblocking the force gate is no longer a meshing problem alone. The
  candidates the round-2 ladder leaves standing are the surface quadrature, the pole's axial
  resolution, the two remaining one-layer air gaps, and the sensitivity of a saturated operating
  point to element-wise `H(B)`.
- `src/magwave/engines/elmer/force.py`, the 5 % bound, and the TEAM 20 geometry are unchanged by
  this ADR. The mesher gained an opt-in control and the default mesh is byte-identical.

