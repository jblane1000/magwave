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

## Consequences

- Unblocking the force gate requires later-phase mesh work that places the integration surface in a
  resolved air layer between pole and plate, not a change to the post-processor.
- `src/magwave/engines/elmer/force.py`, the 5 % bound, and the TEAM 20 geometry are unchanged by
  this ADR.
