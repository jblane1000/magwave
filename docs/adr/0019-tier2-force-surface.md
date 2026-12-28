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

## Round 3: quadrature, pole axial refinement and the remaining air gaps measured

Measured 2026-12-17 at 3000 AT on the pinned image (`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`),
with the surface rule unchanged (`pole_force_box` defaults: 2 mm side and top standoff, 0.8 mm
bottom standoff, `z_min = 0.0258 m`). Every recorded solve converged (7 to 10 Newton iterations,
final relative residual 1.151e-06 to 7.292e-06). Records are in `build/team20-round3/` (gitignored)
and were produced by `tools/team20_force_round3.py`; total recorded solve time is 4936.91 s.
-- prose-only: measured round-3 study records, not asserted in CI

### Face quadrature on the fixed shipped mesh

Shipped mesh, 68 850 hexes and 74 060 nodes; each row is a separate full solve of the same field
(7 Newton iterations, final relative residual 4.783e-06, `pole_mean_Bz = -1.744406 T`, 0.3196 %
from -1.75 T).

| samples per face | samples/face | `Fz` (N) | magnitude (N) | wall (s) | quad rel delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| (9, 5) | 45 | -77.221452 | 77.221452 | 163.22 | 3.0380 % |
| (13, 7) | 91 | -74.627113 | 74.627113 | 176.90 | 6.0433 % |
| (17, 9) | 153 | -74.944612 | 74.944612 | 163.27 | 8.5729 % |
| (21, 11) | 231 | -77.306649 | 77.306649 | 163.20 | 5.4665 % |
| (25, 13) | 325 | -79.427163 | 79.427163 | 163.23 | 2.4952 % |
| (33, 17) | 561 | -81.972014 | 81.972014 | 163.39 | 0.7928 % |

- **The (17, 9) setting is not quadrature-converged and the sequence is not monotone.** The tool
  verdict compares (17, 9) with the finest (33, 17) and reads 8.5729 %, above the 5 % gate; the
  successive relative changes are 3.4764 %, 0.4236 %, 3.0554 %, 2.6698 % and 3.1045 % from
  (9, 5) through (33, 17). The (33, 17) setting settles against its own refined pair (65, 33) at
  0.7928 %, and (25, 13) settles at 2.4952 %, so the quadrature needs at least (33, 17) on this
  mesh. The (9, 5) value used in round 2 is 5.7953 % from (33, 17).
  -- prose-only: measured in the round-3 quadrature study; the analysis verdict is not asserted in CI

### Pole axial element-size refinement

The round-2 ladder's requested 6 mm pole axial element was not realised by the mesher: the four
coil boxes exactly span `z = [0.0267, 0.1233]` at a 4 mm size and `write_assembly_mesh` takes the
minimum exact-box size, so the shipped pole axial spacing is 3.8640 mm (25 cells) regardless of the
pole's z element size. Round 3 therefore set the axial spacing with a `layer_override` on the
elementary z interval [0.0267, 0.1233]. The meshes fix the pole x/y size at 1.75 mm and the
[0.025, 0.0266] clearance at 3 layers. Forces are read at quadrature (97, 49) from a same-solve sweep (the (33, 17) values and analysis are recorded below); every rung's sweep is listed below.

| tag | axial cells | pole dz (mm) | hexes | nodes | wall (s) | `Fz` (N) | magnitude (N) | error vs 54.4 N | quad rel delta | `pole_mean_Bz` (T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ax17 | 17 | 5.6824 | 82 680 | 88 560 | 317.13 | -71.619770 | 71.619770 | 31.65 % | 1.2406 % | -1.856865 |
| ax33 | 33 | 2.9273 | 116 600 | 123 984 | 584.88 | -71.894361 | 71.894361 | 32.16 % | 1.3889 % | -1.858394 |
| ax65 | 65 | 1.4862 | 184 440 | 194 832 | 1042.13 | -72.287136 | 72.287136 | 32.88 % | 1.8649 % | -1.859018 |

- **The axial ladder does not converge at either quadrature.** At (33, 17) the three rungs read -78.766164, -76.168685 and -74.122395 N; successive differences (coarse minus fine) are -2.597479 N (ax17 to ax33) and -2.046290 N (ax33 to ax65), the convergence ratio is 1.269361, the spacing ratio is r_h = 1.969697 (h1/h2 = 1.941176), the observed order is p = 0.351852, and the Richardson estimate is Fz_extrap = -66.525552 N, 22.2896 % from 54.4 N (finest discretisation error 11.4194 %, Grid Convergence Index 14.2743 %): NOT CLOSED. At (97, 49) the rungs read -71.619770, -71.894361 and -72.287136 N; successive differences are +0.274590 N and +0.392776 N, the convergence ratio is 0.699102, not greater than one, so the differences grow rather than contract, there is no observed order and no Richardson estimate. The force gate stays open and unchanged.
  -- prose-only: measured round-3 axial ladder; no closing condition is met

Same-solve quadrature sweep `Fz` (N), with the `quadrature_rel_delta` of each setting in
parentheses:

| tag | (9,5) | (13,7) | (17,9) | (21,11) | (25,13) | (33,17) | (49,25) | (65,33) | (97,49) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ax17 | -63.897192 (6.7230 %) | -57.204709 (12.8537 %) | -59.871989 (23.9877 %) | -63.427853 (23.9562 %) | -65.642165 (22.6814 %) | -78.766164 (14.8357 %) | -84.898310 (18.5403 %) | -68.590313 (4.6962 %) | -71.619770 (1.2406 %) |
| ax33 | -62.251231 (0.5344 %) | -65.100910 (12.3924 %) | -61.920314 (18.7063 %) | -58.971296 (30.5015 %) | -57.922894 (33.0081 %) | -76.168685 (10.6596 %) | -86.462556 (20.2633 %) | -68.831515 (4.5746 %) | -71.894361 (1.3889 %) |
| ax65 | -63.434249 (4.9690 %) | -62.234778 (8.2894 %) | -66.751083 (9.9448 %) | -62.288807 (23.6914 %) | -57.470792 (33.2826 %) | -74.122395 (6.9812 %) | -86.140659 (19.1646 %) | -69.285414 (4.5234 %) | -72.287136 (1.8649 %) |

`pole_mean_Bz` errors vs -1.75 T for ax17, ax33 and ax65 are 6.1066 %, 6.1939 % and 6.2296 %.

### The remaining one-layer air gaps

Baseline is the resolved-clearance mesh (pole x/y 1.75 mm, 3 clearance layers, axial 25 cells,
99 640 hexes) with no extra gap overrides. `leg3` puts 3 cells across both 1 mm coil-to-leg x
intervals [-0.0385, -0.0375] and [0.0375, 0.0385]. `plate3` puts 3 cells across the 1.7 mm top
coil-to-plate z interval [0.1233, 0.125]; the bottom 1.7 mm coil-to-plate gap is already split by
the clearance override [0.025, 0.0266] (3 layers) plus the 0.1 mm pole-to-coil band
[0.0266, 0.0267], and [0.025, 0.0267] is not an elementary interval. `both3` applies both.

| tag | coil-leg layers | coil-plate layers | hexes | nodes | wall (s) | `Fz` (N) | magnitude (N) | error vs 54.4 N | quad rel delta | `pole_mean_Bz` (T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gap_base | 0 | 0 | 99 640 | 106 272 | 508.01 | -71.758964 | 71.758964 | 31.91 % | 1.3654 % | -1.857908 |
| leg3 | 3 | 0 | 107 160 | 114 144 | 536.56 | -70.550912 | 70.550912 | 29.69 % | 1.3917 % | -1.861381 |
| plate3 | 0 | 3 | 103 880 | 110 700 | 510.31 | -70.625234 | 70.625234 | 29.82 % | 3.7513 % | -1.857921 |
| both3 | 3 | 3 | 111 720 | 118 900 | 444.69 | -69.429263 | 69.429263 | 27.63 % | 3.8007 % | -1.861395 |

- **Taking both remaining gaps out moves `Fz` by 3.2466 % and leaves it 27.63 % high.** Incremental
  changes at (97, 49): baseline to leg3 +1.208052 N (+1.6835 %), baseline to plate3 +1.133730 N
  (+1.5799 %), leg3 to both3 +1.121649 N (+1.5898 %), plate3 to both3 +1.195971 N (+1.6934 %),
  baseline to both3 +2.329701 N (+3.2466 %). `pole_mean_Bz` errors vs -1.75 T are 6.1662 %,
  6.3646 %, 6.1669 % and 6.3655 %.
  -- prose-only: measured round-3 air-gap ladder; not asserted in CI

Same-solve quadrature sweep `Fz` (N), with the `quadrature_rel_delta` of each setting in
parentheses:

| tag | (9,5) | (13,7) | (17,9) | (21,11) | (25,13) | (33,17) | (49,25) | (65,33) | (97,49) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gap_base | -63.675594 (7.5589 %) | -63.487742 (4.3750 %) | -59.200689 (24.5594 %) | -58.089211 (31.4363 %) | -60.826584 (28.9867 %) | -78.473264 (14.4056 %) | -85.655165 (19.3651 %) | -68.592154 (4.8853 %) | -71.758964 (1.3654 %) |
| leg3 | -62.492052 (7.6741 %) | -62.334306 (4.4982 %) | -58.038164 (24.8613 %) | -56.924587 (31.7560 %) | -59.651090 (29.2387 %) | -77.241354 (14.6018 %) | -84.298994 (19.4868 %) | -67.399769 (4.9217 %) | -70.550912 (1.3917 %) |
| plate3 | -63.059063 (1.6227 %) | -61.858681 (6.6733 %) | -62.052128 (9.9960 %) | -62.726114 (13.0412 %) | -66.281864 (25.5825 %) | -68.943707 (0.9124 %) | -89.067522 (26.1129 %) | -69.578517 (1.1161 %) | -70.625234 (3.7513 %) |
| both3 | -61.875635 (1.6162 %) | -60.702387 (6.7544 %) | -60.891510 (10.1423 %) | -61.558775 (13.2016 %) | -65.099456 (25.7551 %) | -67.764343 (0.9070 %) | -87.682061 (26.2898 %) | -68.384559 (1.1219 %) | -69.429263 (3.8007 %) |

- **No closing condition is met and the strict `xfail` stays.** Quadrature needs at least
  (33, 17) on the shipped mesh and only settles at (65, 33)/(97, 49) on the resolved-clearance
  meshes (self-deltas 4.5-4.9 % and 1.2-1.9 %); the axial ladder differences grow (ratio 0.699102);
  and the best measured force, -69.429263 N on 111 720 hexes at (97, 49), is still 27.63 % high.
  The 5 % assertion and `test_team20_force_gate_at_3000at` are untouched.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **The field gate is not re-baselined.** Every round-3 mesh reads `pole_mean_Bz` between
  -1.856865 T and -1.861395 T, 6.11 % to 6.37 % from -1.75 T, consistent with the round-2
  mesh sensitivity finding.
  -- prose-only: measured on the round-3 meshes, not asserted in CI
- **The updated next step is the saturated operating point and an independent force estimator.**
  Step 4 of the ADR ordering (the saturated operating point) was not reached in this round. The
  quadrature sweep on every resolved-clearance mesh swings by 20 % to 30 % between nearby sample
  densities before settling at (97, 49), and the axial differences grow, so further maxwell-stress
  mesh refinement alone is not supported; cross-check the force with a virtual-work or coenergy
  estimator on the fixed mesh before spending more solve time, and report the saturated point
  `pole_mean_Bz` stability with it.
  -- prose-only: proposed next step, not a constraint the tree can enforce

Round-3 commands (each run from the repository root; records append to the JSON lists):

```bash
python tools/team20_force_round3.py quadrature --samples 9,5 --out build/team20-round3/quadrature.json
python tools/team20_force_round3.py quadrature --samples 13,7 --out build/team20-round3/quadrature.json
python tools/team20_force_round3.py quadrature --samples 17,9 --out build/team20-round3/quadrature.json
python tools/team20_force_round3.py quadrature --samples 21,11 --out build/team20-round3/quadrature.json
python tools/team20_force_round3.py quadrature --samples 25,13 --out build/team20-round3/quadrature.json
python tools/team20_force_round3.py quadrature --samples 33,17 --out build/team20-round3/quadrature.json
python tools/team20_force_round3.py axial --tag ax17 --axial-cells 17 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round3/axial.json
python tools/team20_force_round3.py axial --tag ax33 --axial-cells 33 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round3/axial.json
python tools/team20_force_round3.py axial --tag ax65 --axial-cells 65 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round3/axial.json
python tools/team20_force_round3.py gaps --tag gap_base --coil-leg-layers 0 --coil-plate-layers 0 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round3/gaps.json
python tools/team20_force_round3.py gaps --tag leg3 --coil-leg-layers 3 --coil-plate-layers 0 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round3/gaps.json
python tools/team20_force_round3.py gaps --tag plate3 --coil-leg-layers 0 --coil-plate-layers 3 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round3/gaps.json
python tools/team20_force_round3.py gaps --tag both3 --coil-leg-layers 3 --coil-plate-layers 3 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round3/gaps.json
python tools/team20_force_round3.py analyse --kind all --quadrature-out build/team20-round3/quadrature.json --axial-out build/team20-round3/axial.json --gaps-out build/team20-round3/gaps.json --samples 97,49
```

## Round 4: the saturated operating point and an independent force estimator

Measured 2026-12-17 on the pinned image (`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`),
with the surface rule unchanged (`pole_force_box` defaults: 2 mm side and top standoff, 0.8 mm
bottom standoff, `z_min = 0.0258 m`). Records are in `build/team20-round4/` (gitignored) and were
produced by `tools/team20_force_round4.py`; total recorded solve time is 1236.06 s. All three
solves converged on Elmer 9.0 (7, 11 and 17 Newton iterations; final relative residuals 4.783e-06,
9.403e-06 and 8.544e-06) with the round-3 tolerance 1e-5 and iteration cap 40.
-- prose-only: measured round-4 study records, not asserted in CI

### Independent second estimator: Elmer nodal force (volume virtual work)

Shipped mesh, 68 850 hexes and 74 060 nodes, cell size range 0.100 to 145.000 mm, 3000 AT. The
second estimator is Elmer `MagnetoDynamicsCalcFields` nodal force (`Calculate Nodal Forces =
Logical True`, plus `Component 1` with `Name = "pole"`, `Master Bodies(1) = 2` and `Calculate
Magnetic Force = Logical True`). It integrates the element virtual-work nodal force density over
the pole volume and reduces it to the nodes of the pole body; it is a volume formulation rather
than a Maxwell-stress surface integral and it has no quadrature setting. It ran inside the same
single solve as the Maxwell-stress sweep (7 Newton iterations, final relative residual 4.783e-06,
`pole_mean_Bz = -1.744406 T`, 0.3196 % from -1.75 T, wall 163.99 s). The same-solve Maxwell-stress
sweep reproduces all six round-3 shipped-mesh values to six decimal places; the (33, 17) value is
-81.972014 N, identical to the round-3 record.

| estimator | quadrature | `Fz` (N) | magnitude (N) | difference vs Maxwell at (33, 17) (N) | difference | wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Maxwell stress | (33, 17) | -81.972014 | 81.972014 | reference | reference | 163.99 |
| Elmer nodal force | none (volume integral) | -90.781160 | 90.781160 | -8.809146 | 10.75 % | same solve |

The Elmer nodal-force field read back from the VTU and summed over the pole nodes is -90.781159 N,
1.5e-06 N from the reduced value Elmer prints to `solve.log`, so the estimator is deterministic and
the difference is not sampling noise. Against the round-3 `(9, 5)` Maxwell value (-77.221452 N on
the same solve) the nodal difference is -13.559708 N, 17.56 %.

- **The nodal-force estimator disagrees with the Maxwell-stress surface by 8.809146 N (10.75 %),
  and that disagreement is systematic rather than quadrature noise.** The comparison Maxwell
  surface encloses the pole plus a 2 mm slice of the top plate; that in-steel `z_max` face carries
  +0.442245 N (0.54 % of 81.972014 N), leaving 8.366901 N (10.21 %) attributable to the nodal
  formulation, its element-local secant reluctivity on the nonlinear B-H curve and its node
  lumping at the shared steel and air interfaces. The disagreement is 2.15 times the 5 % gate
  tolerance and the same order as the 7.344901 N (8.96 %) six-setting Maxwell quadrature span on
  this mesh, so the nodal estimator cannot adjudicate the gate on its own. Its cost is one solve,
  identical to the Maxwell measurement.
  -- prose-only: measured on the pinned image in a single study solve; not asserted in CI
- **The force gate stays open, and the strict `xfail` stays with it.** Neither closing condition
  is met: there is no observed order with a Richardson estimate that lands within 5 % of 54.4 N,
  and neither estimator is quadrature- and mesh-converged. The 5 % assertion is untouched.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at

### The saturated operating point at 5000 AT

Two meshes at 5000 AT (coil current density scaled by 5000/3000): the shipped mesh (68 850 hexes,
74 060 nodes) and the round-3 resolved-clearance mesh (99 640 hexes, 106 272 nodes, 1.75 mm pole
x/y size and `layer_overrides = [(2, 0.025, 0.0266, 3)]`); both have cell size range 0.100 to
145.000 mm. Saturation criterion, evaluated at the pole mean operating point from the shipped
`steel-team20` B-H table: `|pole_mean_Bz| >= 0.85 * Ms = 1.836 T` and incremental relative
permeability `mu_r,inc = (1/MU0) dB/dH <= 5 %` of the low-field `mu_r = 294.7` (<= 14.735). Both
meshes meet it at 5000 AT.

| tag | hexes | nodes | iterations | residual | wall (s) | `pole_mean_Bz` (T) | Bz quad rel delta | `mu_r,inc` | `|Bz| / Ms` | `Fz` at (33, 17) (N) | quad rel delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sat5000_shipped | 68 850 | 74 060 | 11 | 9.403e-06 | 270.33 | -1.875677 | 0.0096 % | 11.399 | 86.84 % | -106.841549 | 2.7771 % |
| sat5000_resolved | 99 640 | 106 272 | 17 | 8.544e-06 | 801.74 | -1.995152 | 0.9309 % | 6.822 | 92.37 % | -103.530438 | 9.4441 % |

Same-solve quadrature sweep `Fz` (N), with the `quadrature_rel_delta` of each setting in
parentheses:

| tag | (9,5) | (13,7) | (17,9) | (21,11) | (25,13) | (33,17) | (49,25) | (65,33) | (97,49) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sat5000_shipped | -102.719376 (2.2854 %) | -99.064136 (7.1654 %) | -100.424322 (6.0063 %) | -103.851232 (1.2761 %) | -106.710321 (2.1885 %) | -106.841549 (2.7771 %) | -104.424999 (4.8068 %) | -109.893383 (6.9386 %) | -109.697938 (3.2703 %) |
| sat5000_resolved | -87.758190 (5.3251 %) | -87.252173 (1.1065 %) | -83.321271 (19.5200 %) | -82.575919 (24.2873 %) | -86.297334 (21.2369 %) | -103.530438 (9.4441 %) | -109.565642 (12.1930 %) | -94.596666 (2.6795 %) | -97.658212 (1.2724 %) |

- **`pole_mean_Bz` is quadrature-stable within each mesh and does not stabilise across the two
  meshes.** Its declared-grid versus refined delta is 0.0096 % on the shipped mesh and 0.9309 % on
  the resolved-clearance mesh, while the mesh change moves it by 0.119475 T, 6.17 % on a mean of
  1.935 T. The saturated field is not a converged quantity on these meshes either.
  -- prose-only: measured round-4 saturated runs; not asserted in CI
- **The Maxwell-stress force does not stabilise at the saturated point.** At (33, 17) the two
  meshes differ by 3.311111 N (3.15 % on the mean), which is smaller than the 9.4441 % self-delta
  of that setting on the resolved mesh, smaller than the 9.8543 % sweep span on the shipped mesh
  and smaller than the 24.6334 % sweep span on the resolved mesh (-82.575919 to -109.565642 N); at
  (97, 49) the meshes differ by 12.039726 N (11.61 %). The saturation makes the force larger
  (-106.841549 N at 5000 AT against -81.972014 N at 3000 AT on the shipped mesh, a factor of 1.303
  for 1.667 times the excitation) but does not remove the quadrature oscillation or the mesh
  disagreement.
  -- prose-only: measured round-4 saturated runs; not asserted in CI
- **Round 4 reaches neither closing condition and adds no new gate.** The next step is not another
  single-point excitation: the surface field must be shown convergent in both quadrature and mesh
  at one operating point, or the force has to come from a formulation whose own discretisation
  error is quantified, before a second comparison against 54.4 N is meaningful.
  -- prose-only: proposed next step, not a constraint the tree can enforce

Round-4 commands (each run from the repository root; records append to the JSON lists):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_force_round4.py nodal --tag shipped_nodal_3000at --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17" --out build/team20-round4/nodal.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round4.py saturated --tag sat5000_shipped --at 5000 --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round4/saturated.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round4.py saturated --tag sat5000_resolved --at 5000 --resolved --samples 33,17 --sweep "9,5;13,7;17,9;21,11;25,13;33,17;49,25;65,33;97,49" --out build/team20-round4/saturated.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round4.py analyse --kind nodal --out build/team20-round4/nodal.json --samples 33,17
env -u PYTHONPATH .venv/bin/python tools/team20_force_round4.py analyse --kind saturated --out build/team20-round4/saturated.json --samples 33,17
```

## Round 5: the force as a derivative of the magnetic coenergy

Measured 2026-12-19 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), with
`src/magwave/engines/elmer/force.py`, the geometry, `examples/team20-field-3000at.json` and the
5 % bound unchanged. Records are in `build/team20-round5/` (gitignored) and were produced by
`tools/team20_force_round5.py`; 13 recorded solves plus one non-converged attempt, total recorded
solve time 2734.51 s. Every recorded solve converged with tolerance 1e-5 and iteration cap 40
(7 Newton iterations on the shipped mesh, 8 and 10 on the resolved-clearance mesh; final relative
residuals 2.749e-06 to 7.358e-06 on the shipped mesh and 4.294e-06, 5.174e-06 on the
resolved-clearance mesh).
-- prose-only: measured round-5 study records, not asserted in CI

### Quantity and thermodynamic potential

Elmer's `MagnetoDynamicsCalcFields` (Solver 2) writes the total magnetic energy and coenergy over
the whole mesh when `Separate Magnetic Energy = Logical True` is added to Solver 2 and
`Max Output Level` is raised to 10. On the base shipped-mesh solve at `delta = 0` it prints
`Magnetic Field Energy: 4.881562E+00`, `Magnetic Coenergy: 6.250035E+00` and
`Electric Field Energy: 0.000000E+00` (68850 hexes, 74060 nodes, cell size range 0.100 to
145.000 mm, 7 iterations, residual 4.783e-06, `pole_mean_Bz = -1.744406 T`, wall 206.66 s).
`Magnetic Field Energy` is `U = integral of integral_0^B H(b) db dV`; `Magnetic Coenergy` is
`W' = integral (H.B - integral_0^B H db) dV = integral_0^H B(h) dh dV`. At fixed current in a
nonlinear B-H material the force is `F_z = +dW'/dz` (coenergy is the correct thermodynamic
potential); `U` is the potential at fixed flux linkage and `-dU/dz` is reported only as a labelled
comparison. On the shipped mesh at `delta = 0.04 mm` the energy differential reads -42.987500 N
against the coenergy force -95.150000 N, so the choice of potential changes the answer by more
than a factor of two.

- **The estimator differentiates coenergy, not energy.** Every record stores both totals and the
  analysis computes `Fz_coenergy = (W'(+delta) - W'(-delta)) / (2 delta)` as the force, with
  `Fz_energy = -(U(+delta) - U(-delta)) / (2 delta)` labelled as the comparison, so a fixed-current
  nonlinear material cannot silently be differentiated as a linear one.
  -- enforced-by: tests/test_team20_force_round5.py::test_central_difference_force_and_roundoff_bound
- **The displacement moves the pole air-gap face, not the whole pole box.** The pole z-min is
  shifted to `0.0266 + delta` metres with the pole z-max fixed at `0.125` metres, so the clearance
  is `0.0016 + delta` and the pole stays fused to the top yoke plate. A literal translation of the
  whole pole box would overlap the top plate for positive delta and open a delta air gap at the
  top contact for negative delta, which changes the circuit discontinuously.
  -- enforced-by: tests/test_team20_force_round5.py::test_displace_pole_axial

### Step-size ladder on the shipped mesh

Each row is a separate full solve of the same 3000 AT case at the displaced pole face. Shipped
mesh is 68850 hexes and 74060 nodes, cell size max 145.000 mm, `pole_mean_Bz` between -1.750185 T
and -1.738910 T. The `delta = 0` row is the base geometry; each positive and negative row is one
half of a central difference. Every row converged in 7 Newton iterations.

| tag | delta (mm) | cell min (mm) | residual | wall (s) | `pole_mean_Bz` (T) | `U` (J) | `W'` (J) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ship_d0 | 0.00 | 0.100 | 4.783e-06 | 206.66 | -1.744406 | 4.881562 | 6.250035 |
| ship_dp0.01 | +0.01 | 0.090 | 4.937e-06 | 163.62 | -1.744047 | 4.881990 | 6.249085 |
| ship_dn0.01 | -0.01 | 0.110 | 4.343e-06 | 163.62 | -1.744765 | 4.881131 | 6.250989 |
| ship_dp0.02 | +0.02 | 0.080 | 4.721e-06 | 163.76 | -1.743688 | 4.882415 | 6.248139 |
| ship_dn0.02 | -0.02 | 0.120 | 3.973e-06 | 163.14 | -1.745125 | 4.880698 | 6.251948 |
| ship_dp0.04 | +0.04 | 0.060 | 4.675e-06 | 163.60 | -1.742971 | 4.883261 | 6.246266 |
| ship_dn0.04 | -0.04 | 0.140 | 3.246e-06 | 164.24 | -1.745845 | 4.879822 | 6.253878 |
| ship_dp0.08 | +0.08 | 0.020 | 5.334e-06 | 163.12 | -1.741535 | 4.884917 | 6.242554 |
| ship_dn0.08 | -0.08 | 0.180 | 2.749e-06 | 163.38 | -1.747287 | 4.878037 | 6.257798 |
| ship_dp0.16 | +0.16 | 0.060 | 7.358e-06 | 184.23 | -1.738910 | 4.887831 | 6.235922 |
| ship_dn0.16 | -0.16 | 0.260 | 5.765e-06 | 163.86 | -1.750185 | 4.874301 | 6.265828 |

Central differences from the same records, with the ES15.6 log round-off bound:

| delta (mm) | `Fz` coenergy (N) | `Fz` energy (N) | round-off bound (N) |
| ---: | ---: | ---: | ---: |
| 0.01 | -95.200000 | -42.950000 | 0.050000 |
| 0.02 | -95.225000 | -42.925000 | 0.025000 |
| 0.04 | -95.150000 | -42.987500 | 0.012500 |
| 0.08 | -95.275000 | -43.000000 | 0.006250 |
| 0.16 | -93.456250 | -42.281250 | 0.003125 |

The successive differences coarse to fine are +1.818750 N (0.16 to 0.08 mm), -0.125000 N (0.08 to
0.04 mm), +0.075000 N (0.04 to 0.02 mm) and -0.025000 N (0.02 to 0.01 mm). The signs alternate, so
there is no observed order and no Richardson estimate.

- **The step-size derivative stabilises over 0.01 to 0.08 mm and jumps at 0.16 mm.** Four delta
  values spanning 8x give -95.200000, -95.225000, -95.150000 and -95.275000 N, an observed spread
  of 0.125000 N (0.1313 % of the mean magnitude 95.2125 N), with a log round-off bound of 0.050000 N
  at the finest step and 0.006250 N at 0.08 mm. At 0.16 mm the pole bottom face moves to
  z = 0.02676 m, past the coil-bottom grid line at 0.0267 m, so the pole axial cell count changes
  from 25 to 26 and the force jumps by 1.818750 N (1.9173 % of the mean) away from the window. A
  further +0.32 mm attempt (z = 0.02692 m) did not converge in 40 Newton iterations (final relative
  residual 3.453943e-05, 902 s) and was not recorded; -0.32 mm was not run.
  -- prose-only: measured on the pinned image; the step-size ladder is a reported measurement, not asserted in CI
- **The chosen step is 0.04 mm and its same-mesh error is the observed window spread.** 0.04 mm sits
  at the centre of the stable 0.01 to 0.08 mm window, away from the 0.01 mm round-off floor and the
  0.1 mm grid-topology boundary, and gives `Fz = -95.150000 N` with a same-mesh error of 0.125000 N
  (0.1313 %) and a round-off bound of 0.012500 N. The mesh topology (68850 hexes, 74060 nodes) is
  unchanged across the window while the gap cell size changes with delta, so step-size and mesh
  discretisation are not fully separable on this mesh.
  -- prose-only: measured on the pinned image; step choice is a reported decision, not asserted in CI

### Second mesh: the round-3 resolved-clearance family

The chosen delta = 0.04 mm repeated at 3000 AT on the resolved-clearance mesh: pole x/y element
size 1.75 mm, 3 clearance layers across the remaining gap, 99640 hexes and 106272 nodes, cell size
max 145.000 mm, `pole_mean_Bz` -1.856406 T (+0.04 mm) and -1.859405 T (-0.04 mm), consistent with
the round-3 resolved-clearance baseline -1.857908 T.

| tag | delta (mm) | cell min (mm) | iterations | residual | wall (s) | `U` (J) | `W'` (J) | `Fz` coenergy (N) | `Fz` energy (N) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| res_dp0.04 | +0.04 | 0.060 | 10 | 4.294e-06 | 465.25 | 4.955296 | 6.320090 | -96.975000 | -43.975000 |
| res_dn0.04 | -0.04 | 0.140 | 8 | 5.174e-06 | 406.02 | 4.951778 | 6.327848 | same pair | same pair |

- **The cross-mesh delta is 1.825000 N (1.90 %) and the comparison against 54.4 N is meaningful.**
  On the shipped mesh the energy-derivative force is -95.150000 N and on the resolved-clearance
  mesh it is -96.975000 N, a difference of 1.825000 N (1.90 % of the mean magnitude 96.0625 N)
  against a same-mesh step-size spread of 0.125000 N (0.13 %) and a round-off bound of 0.012500 N.
  The error bar is about 1.90 % (mesh-dominated), which is small against the 74.91 % miss to
  54.4 N: the miss is not estimator noise. On the same shipped mesh and operating point the
  energy-derivative number is 13.177986 N (16.08 %) larger in magnitude than the round-4 Maxwell
  value -81.972014 N at (33, 17) and 4.368840 N (4.81 %) larger than the round-4 nodal value
  -90.781160 N, so the two volume virtual-work formulations agree to 4.81 % while the Maxwell
  surface at (33, 17) remains 16.08 % away. On the resolved-clearance mesh the round-3 baseline
  Maxwell value at (33, 17) is -78.473264 N, 18.502 N (23.58 %) smaller in magnitude than the
  -96.975000 N energy derivative.
  -- prose-only: measured on the pinned image in this study; not asserted in CI

### Verdict against the gate

Neither closing condition of the force gate is met. There is no observed order in the delta ladder
(the successive differences alternate in sign), so there is no Richardson estimate to compare, and
the measured force -95.150000 N on the shipped mesh is 74.91 % high against 54.4 N (the
resolved-clearance value -96.975000 N is 78.26 % high). The 5 % bound, the 41.95 % note, the field
gate's 4.5 % tolerance and `tests/test_elmer_team20.py::test_team20_force_gate_at_3000at` with its
strict xfail are unchanged.

- **The force gate stays open, and the strict `xfail` stays with it.** Neither closing condition is
  met: there is no observed order with a Richardson estimate, and the energy-derivative value is
  74.91 % from 54.4 N on the shipped mesh and 78.26 % from it on the resolved-clearance mesh. The
  5 % assertion is untouched.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Round 5 does not re-baseline any recorded number and does not add a new gate.** The energy
  derivative gives an estimator whose own step-size error is 0.13 % and cross-mesh error is 1.90 %,
  and all three formulations still miss 54.4 N by 50.68 % (Maxwell at (33, 17)), 66.88 % (nodal)
  and 74.91 % (energy derivative) at 3000 AT on the shipped mesh. Further work needs a mesh family
  where the pole field itself settles (the 0.32 % field-gate agreement is a shipped-mesh result and
  the resolved-clearance field reads 6.17 % to 6.37 % from -1.75 T), not another post-processor.
  -- prose-only: proposed next step, not a constraint the tree can enforce

Round-5 commands (each run from the repository root; records append to the JSON list):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_d0 --delta-mm=0 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dp0.01 --delta-mm=0.01 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dn0.01 --delta-mm=-0.01 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dp0.02 --delta-mm=0.02 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dn0.02 --delta-mm=-0.02 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dp0.04 --delta-mm=0.04 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dn0.04 --delta-mm=-0.04 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dp0.08 --delta-mm=0.08 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dn0.08 --delta-mm=-0.08 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dp0.16 --delta-mm=0.16 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag ship_dn0.16 --delta-mm=-0.16 --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag res_dp0.04 --delta-mm=0.04 --resolved --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py energy --tag res_dn0.04 --delta-mm=-0.04 --resolved --out build/team20-round5/energy.json
env -u PYTHONPATH .venv/bin/python tools/team20_force_round5.py analyse --kind energy --out build/team20-round5/energy.json --delta-mm 0.04
```

## Round 6: the pole-field mesh family does not converge either

Measured 2026-12-19 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), with
`src/magwave/engines/elmer/force.py`, the geometry, `examples/team20-field-3000at.json`, the 4.5 %
field-gate tolerance and the 5 % force bound unchanged. Records are in `build/team20-round6/`
(gitignored) and were produced by `tools/team20_polefield_round6.py`; four recorded solves, total
recorded solve time 3636.58 s, plus non-converged attempts on the finest level (L4).
-- prose-only: measured round-6 study records, not asserted in CI

### The family: one parameter moves, the clearance policy stays fixed

Each level scales only the pole region's x and y element sizes from the shipped (3.0, 2.5) mm by
0.8 (ratio 1.25 per level), with the shipped clearance policy held fixed (no `layer_overrides`, one
1.6 mm layer across `[0.025, 0.0266]` m). The pole z element size is inert (the shipped pole axial
spacing is 3.864 mm, 25 cells), every box face, every other region's element size and the coil
current density are unchanged, and the clearance policy is not mixed with the round-3 change. L0
reproduces the shipped mesh and the round-4/round-5 shipped values: 68850 hexes, 74060 nodes,
`pole_mean_Bz = -1.744406 T`, reduced nodal force -90.781160 N, `U = 4.881562 J`, `W' = 6.250035 J`.
The cell size range is 0.100 to 145.000 mm and `pole_axial_cells` is 25 at every level.
Tolerance is 1e-5 throughout; L0 to L2 converged under the 40-iteration cap, L3 under a
120-iteration cap.

| level | scale | pole x/y (mm) | hexes | nodes | iters | residual | wall (s) | `pole_mean_Bz` (T) | refined (T) | grid delta | signed err vs -1.75 T | nodal `Fz` (N) | `U` (J) | `W'` (J) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 3 / 2.5 | 68850 | 74060 | 7 | 4.783e-06 | 190.81 | -1.744406 | -1.744575 | 0.0097 % | +0.3196 % | -90.781160 | 4.881562 | 6.250035 |
| L1 | 0.8 | 2.4 / 2 | 78255 | 83904 | 13 | 4.943e-08 | 456.47 | -1.633254 | -1.644018 | 0.6547 % | +6.6712 % | -79.495670 | 1.218507 | 1.492143 |
| L2 | 0.64 | 1.92 / 1.6 | 95940 | 102396 | 11 | 9.567e-06 | 474.16 | -1.830270 | -1.794802 | 1.9761 % | -4.5868 % | -92.149870 | 6.912018 | 9.693485 |
| L3 | 0.512 | 1.536 / 1.28 | 112860 | 120060 | 45 | 1.444e-06 | 2515.14 | -1.965971 | -1.835725 | 7.0951 % | -12.3412 % | -91.308840 | 4.973303 | 6.335710 |

The signed error is `(value + 1.75) / 1.75`: positive is weaker in magnitude than 1.75 T, negative
is stronger. `refined` is the round-4 averaging grid refined from 9 x 5 to 17 x 9 samples; `grid
delta` is the relative difference between the two. The nodal force and the energy totals come from
the same solve as the field; the round-5 coenergy derivative was not computed at the family
members because it needs two displaced solves per level (six more solves at this cost).

### The sequence is not monotone and there is no observed order

`pole_mean_Bz` coarse to fine reads -1.744406, -1.633254, -1.830270 and -1.965971 T on the declared
9 x 5 averaging. The successive differences (fine minus coarse) are +0.111152 T (L0 to L1, spacing
ratio 1.25), -0.197015 T (L1 to L2) and -0.135701 T (L2 to L3). The signs are +, -, -, so the
sequence is not monotone; the analyser reports no observed order and no Richardson estimate. The
field spread across the four levels is 0.332717 T (16.9238 % of the finest magnitude). The refined
17 x 9 averaging gives -1.744575, -1.644018, -1.794802 and -1.835725 T, differences +0.100557,
-0.150784 and -0.040923 T (also non-monotone) and a spread of 0.191707 T (10.4431 %).

- **The pole field does not converge across the measured family.** `pole_mean_Bz` reads -1.744406,
  -1.633254, -1.830270 and -1.965971 T over L0 to L3 on the declared averaging grid (differences
  +0.111152, -0.197015, -0.135701 T; spread 0.332717 T, 16.9238 % of the finest magnitude), and
  -1.744575, -1.644018, -1.794802, -1.835725 T on the refined grid (differences +0.100557,
  -0.150784, -0.040923 T; spread 0.191707 T, 10.4431 %). No observed order and no Richardson
  estimate can be derived from either sequence.
  -- prose-only: measured on the pinned image in the round-6 study; the verdict is not asserted in CI
- **The averaging grid refinement delta grows with mesh refinement and exceeds the mesh move at
  L3.** The 9 x 5 against 17 x 9 refinement moves `pole_mean_Bz` by 0.0097 % (L0), 0.6547 % (L1),
  1.9761 % (L2) and 7.0951 % (L3, 0.130246 T), larger than the 0.040923 T L2-to-L3 move of the
  refined-grid value. The round-4 averaging rule is therefore not sampling-converged on the finer
  meshes; it is recorded and left unchanged.
  -- prose-only: measured on the pinned image; the round-4 averaging rule is deliberately not tuned
- **The shipped mesh's 0.32 % field-gate agreement is a property of that mesh, not a converged
  value.** The family straddles -1.75 T (+6.6712 % at L1, -4.5868 % at L2 and -12.3412 % at L3 on
  the declared grid; +6.0561 %, -2.5601 % and -4.8986 % on the refined grid) with a spread far
  wider than the 4.5 % tolerance, so L0's +0.3196 % (-1.744406 T) cannot be read as a
  discretisation-converged result. The recorded value, the 4.5 % tolerance and the -1.75 T
  reference are unchanged and the gate stays a shipped-mesh check that still passes there.
  -- prose-only: measured mesh sensitivity of the field gate, reported and not re-baselined
- **The resolved-clearance field sits inside the round-6 family spread and is not shown converged
  either.** The round-3/4/5 resolved-clearance values -1.856865 to -1.861395 T (6.11 % to 6.37 %
  off -1.75 T) and the round-2 ladder -1.857908, -2.011970 and -1.870937 T lie between the L2 and
  L3 declared values; L3's refined-grid -1.835725 T is 0.022183 T (1.19 %) weaker than the
  -1.857908 T resolved-clearance baseline. The clearance change is therefore not the dominant
  driver of the pole field once the pole x/y mesh refines.
  -- prose-only: measured comparison, not asserted in CI
- **The finest family level did not converge within the nonlinear tolerance and is not a recorded
  member.** L4 (scale 0.4096, pole x/y 1.2288 / 1.024 mm, 141750 hexes, 150144 nodes) ended at
  3.130909e-05 after 40 iterations (3234 s) and at 5.143256e-05 after 84 iterations under a
  120-iteration cap, with the residual rising rather than decaying; the tolerance stayed at 1e-5.
  L3 also failed the first 40-iteration attempt (4.635709e-05) and converged in 45 iterations
  under the 120-iteration cap (residual 1.444e-06).
  -- prose-only: measured solver convergence, not asserted in CI

### Verdict

- **The family moves only the pole x/y element size at a fixed clearance policy.** The study
  helper scales the pole region's x and y element sizes from the shipped (3.0, 2.5) mm and leaves
  every box face, the pole z element size, every other region and the shipped one-layer clearance
  policy untouched, so the parameter under test is not mixed with the round-3 clearance change.
  -- enforced-by: tests/test_team20_polefield_round6.py::test_scale_pole_element_size
- **Every family solve records the nodal force and the energy totals from one deck.** The study
  SIF decorator enables `Separate Magnetic Energy = Logical True` and `Calculate Nodal Forces =
  Logical True` on Solver 2 and appends the pole `Component` block in one pass, idempotently, so
  one solve yields `pole_mean_Bz`, the reduced nodal force and `U`/`W'`.
  -- enforced-by: tests/test_team20_polefield_round6.py::test_decorate_study_sif_real_deck_and_errors
- **The analyser reports no observed order and no Richardson estimate for a non-monotone or
  non-contracting sequence.** The round-6 declared sequence has differences with signs +, -, -, so
  the analyser prints the successive differences and the spread and states plainly that there is
  no observed order; the monotone-contracting and non-monotone branches are pinned by tests.
  -- enforced-by: tests/test_team20_polefield_round6.py::test_analyse_family_convergence_branches_and_hygiene
- **The force gate stays open and the strict `xfail` stays with it.** The family nodal force spans
  -90.781160, -79.495670, -92.149870 and -91.308840 N (spread 12.654200 N, 14.31 % of the mean
  magnitude 88.433885 N), 46.13 % to 69.39 % above 54.4 N, so neither closing condition is met.
  The 5 % assertion is untouched, no recorded number is re-baselined and no solve gate is added to
  CI.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Round 6 does not re-baseline any recorded number and does not add a new gate.** The field
  gate's 4.5 % tolerance and -1.75 T reference, the force gate's 5 % bound, 54.4 N and 41.95 %
  note, the round-2 to round-5 numbers, `force.py`, the geometry and the 27 benchmarks are
  unchanged. The next step is a pole-field family whose averaging rule is sampling-converged (a
  plane reduction of the nodal field rather than point sampling), because a point-sampled average
  moves by 7.10 % on the same solve at L3.
  -- prose-only: proposed next step, not a constraint the tree can enforce

Round-6 commands (each run from the repository root; records append to the JSON list):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round6.py level --tag L0 --scale 1.0 --out build/team20-round6/polefield.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round6.py level --tag L1 --scale 0.8 --out build/team20-round6/polefield.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round6.py level --tag L2 --scale 0.64 --out build/team20-round6/polefield.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round6.py level --tag L3 --scale 0.512 --max-iterations 120 --out build/team20-round6/polefield_L3.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round6.py level --tag L4 --scale 0.4096 --max-iterations 120 --out build/team20-round6/polefield_L4.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round6.py analyse --kind polefield --out build/team20-round6/polefield.json
```

L3 and L4 ran concurrently to separate record files; the L3 record was appended to
`build/team20-round6/polefield.json` before the analysis. L4 wrote no record (exit 1, non-converged).

## Round 7: sampling-converged exact pole-field reduction confirms non-convergence

Measured 2026-12-19 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
reusing the round-6 mesh family (pole x/y element size scaled from shipped 3.0 / 2.5 mm by 0.8 per
level, fixed shipped clearance policy, no `layer_overrides`), with
`src/magwave/engines/elmer/force.py`, the geometry, `examples/team20-field-3000at.json`, the 4.5 %
field-gate tolerance and the 5 % force bound unchanged. Records are in `build/team20-round7/`
(gitignored) and were produced by `tools/team20_polefield_round7.py`; four recorded solves, total
recorded solve time 3669.50 s. Cell size range is 0.100 to 145.000 mm and `pole_axial_cells` is
25 at every level; L0 to L2 converged under the 40-iteration cap and L3 under a 120-iteration cap.
-- prose-only: measured round-7 study records, not asserted in CI

### Exact plane reduction and measured family table

To remove point-sampling error from the averaging step, the round-7 helper slices the trilinear
nodal `Bz` field on the tensor grid linearly at the plane `z = 0.075 m` (same bracketing as
`_trilinear_sample`), then integrates the resulting piecewise-bilinear field exactly cell-wise over
the `pole_mean_Bz` rectangle `x in [-0.0125, 0.0125] m`, `y in [-0.005, 0.005] m`, clipping
boundary cells. The reduction is independently verified on each fixed solve by tensor-product
Gauss-Legendre quadrature orders 1 to 4 per cell; all four orders agree to six decimal places and
the measured maximum relative deviation from the exact value is `0.000e+00` to `3.819e-16` against
`QUADRATURE_REL_BOUND = 1e-9` (the helper raises above the bound). The shipped average definition,
its consumers, `examples/team20-field-3000at.json` and the field gate value and tolerance are
unchanged; this exact reduction is a round-7 study tool only.

| level | scale | pole x/y (mm) | hexes | nodes | iters | residual | wall (s) | exact `pole_exact_bz` (T) | quad max rel delta | old 9x5 `pole_mean_Bz` (T) | old 17x9 refined (T) | grid delta | exact vs 9x5 | exact vs 17x9 | nodal `Fz` (N) | `U` (J) | `W'` (J) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 3 / 2.5 | 68850 | 74060 | 7 | 4.783e-06 | 177.98 | -1.744407 | 3.819e-16 | -1.744406 | -1.744575 | 0.0097 % | 0.0000 % | 0.0096 % | -90.781160 | 4.881562 | 6.250035 |
| L1 | 0.8 | 2.4 / 2 | 78255 | 83904 | 13 | 4.943e-08 | 525.57 | -1.632032 | 0.000e+00 | -1.633254 | -1.644018 | 0.6547 % | 0.0749 % | 0.7344 % | -79.495670 | 1.218507 | 1.492143 |
| L2 | 0.64 | 1.92 / 1.6 | 95940 | 102396 | 11 | 9.567e-06 | 557.67 | -1.789910 | 2.481e-16 | -1.830270 | -1.794802 | 1.9761 % | 2.2548 % | 0.2733 % | -92.149870 | 6.912018 | 9.693485 |
| L3 | 0.512 | 1.536 / 1.28 | 112860 | 120060 | 45 | 1.444e-06 | 2408.29 | -1.835008 | 2.420e-16 | -1.965971 | -1.835725 | 7.0951 % | 7.1369 % | 0.0391 % | -91.308840 | 4.973303 | 6.335710 |

The old 9x5, 17x9, grid delta, nodal force and `U`/`W'` values exactly reproduce round 6
(including L3 declared -1.965971 T, refined -1.835725 T, grid delta 7.0951 % = 0.130963 T, nodal
force -91.308840 N, `U` 4.973303 J and `W'` 6.335710 J).

### Removing the sampling confound leaves the sequence non-monotone

Coarse to fine on `pole_exact_bz` (spacing ratio 1.25), the successive differences (fine minus
coarse) are +0.112374 T (L0 to L1), -0.157877 T (L1 to L2) and -0.045098 T (L2 to L3). The signs
are +, -, -, so the sequence is non-monotone; there is no observed order and no Richardson
estimate, and the field spread is 0.202976 T (11.0613 % of `|v_finest|`). For comparison, the old
9x5 sequence differences are +0.111152, -0.197015 and -0.135701 T (spread 0.332717 T, 16.9238 %),
and the old 17x9 sequence differences are +0.100557, -0.150784 and -0.040923 T (spread 0.191707 T,
10.4431 %).

The signed error vs -1.75 T, `(value + 1.75) / 1.75`, reads +0.3196 % (L0), +6.7410 % (L1),
-2.2806 % (L2) and -4.8576 % (L3) on `pole_exact_bz`, compared with +0.3196 %, +6.6712 %,
-4.5868 % and -12.3412 % on the round-6 declared 9x5 values. At L3, the exact reduction differs
from the old 9x5 sample by 0.130963 T (7.1369 %) and from the refined 17x9 sample by 0.000717 T
(0.0391 %): the 9x5 sampling rule was the quadrature error, and the exact value sits next to the
refined grid. The nodal force spans -90.781160, -79.495670, -92.149870 and -91.308840 N (spread
12.654200 N, 14.31 % of the mean magnitude 88.433885 N), unchanged from round 6 and 46.13 % to
69.39 % above the 54.4 N reference.

- **The measured round-7 family remains non-monotone and unconverged.** Across L0 to L3,
  `pole_exact_bz` reads -1.744407, -1.632032, -1.789910 and -1.835008 T with successive differences
  +0.112374, -0.157877 and -0.045098 T (signs +, -, -), no observed order, no Richardson estimate
  and a spread of 0.202976 T (11.0613 % of `|v_finest|`).
  -- prose-only: measured on the pinned image in the round-7 study; family records and verdict are not asserted in CI
- **Removing the sampling confound does not revise the round-6 non-convergence verdict, only its
  explanation.** At L3 the exact reduction differs from the old 9x5 sample by 0.130963 T (7.1369 %)
  and from the refined 17x9 sample by 0.000717 T (0.0391 %). The round-6 7.10 % delta at L3 is
  confirmed as point-sampling error, while the non-monotonicity persists as a property of the mesh
  family rather than the averaging rule.
  -- prose-only: measured round-7 comparison; the updated explanation is reported prose, not asserted in CI
- **The field gate is unchanged and no number is re-baselined.** On `pole_exact_bz` the signed
  errors vs -1.75 T are +0.3196 %, +6.7410 %, -2.2806 % and -4.8576 %; the spread exceeds the
  4.5 % tolerance, so the shipped mesh's 0.32 % agreement remains a shipped-mesh property rather
  than a converged value. The 4.5 % tolerance and -1.75 T reference are unchanged and the
  shipped-mesh check still passes at +0.3196 %.
  -- prose-only: measured mesh sensitivity of the field gate, reported and not re-baselined in CI
- **The force and `U`/`W'` values reproduce round 6 on the same solves and leave the force gate
  unchanged.** Nodal force spans -90.781160, -79.495670, -92.149870 and -91.308840 N (spread
  12.654200 N, 14.31 % of mean magnitude 88.433885 N, 46.13 % to 69.39 % above 54.4 N), with `U`
  and `W'` matching round 6 at every level.
  -- prose-only: measured round-7 force and energy totals reproduce round 6 on the same solves and are not asserted in CI

### Verdict

- **Exact plane reduction replaces point sampling in the round-7 study tool only.** The helper
  slices the trilinear nodal `Bz` field linearly at `z = 0.075 m` and integrates the resulting
  piecewise-bilinear field exactly cell-wise over the `pole_mean_Bz` rectangle, clipping boundary
  cells; the shipped average definition and its consumers stay unchanged.
  -- enforced-by: tests/test_team20_polefield_round7.py::test_exact_surface_mean_quadratic_and_slicing_and_orientation
- **Independent quadrature orders 1 to 4 verify the exact reduction within a 1e-9 relative
  bound.** Every fixed solve is cross-checked against tensor-product Gauss-Legendre quadrature
  orders 1 to 4 per cell against `QUADRATURE_REL_BOUND = 1e-9` (the helper raises above the bound),
  with measured max relative deviation 0.000e+00 to 3.819e-16 across L0 to L3.
  -- enforced-by: tests/test_team20_polefield_round7.py::test_exact_surface_mean_randomized_and_validation
- **The study reuses the round-6 family and deck decoration with an unchanged parameter.** Pole x/y
  element sizes are scaled from the shipped 3.0 / 2.5 mm at the fixed shipped clearance policy with
  no `layer_overrides`.
  -- enforced-by: tests/test_team20_polefield_round7.py::test_round6_reexports_smoke
- **Exact, declared 9x5 and refined 17x9 field values plus nodal force and `U`/`W'` are recorded
  from one solve.** Each level derives all three pole-field averages alongside the volume force and
  energy totals from a single solve record.
  -- enforced-by: tests/test_team20_polefield_round7.py::test_compute_pole_field_metrics_real_case
- **The analyser reports no observed order and no Richardson estimate for the non-monotone exact
  sequence.** Alternating or non-contracting sequences report successive differences and spread
  without a Richardson extrapolation.
  -- enforced-by: tests/test_team20_polefield_round7.py::test_analyse_family_branches_and_hygiene
- **The force gate stays open and the strict `xfail` stays with it.** The 5 % assertion is
  untouched, no number is re-baselined and the round-7 force and energy totals are the round-6
  values on the same solves.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **The next step targets the mesh family rather than another averaging rule.** Because L1 remains
  the outlier at +6.7410 % and the exact sequence is still non-monotone, further work needs a mesh
  family or parameter where the field settles (for example axial resolution or the clearance-policy
  interaction), not another averaging rule.
  -- prose-only: proposed next step, not a constraint the tree can enforce

Round-7 commands (each run from the repository root; records append to the JSON list):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round7.py level --tag L0 --scale 1.0 --out build/team20-round7/polefield.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round7.py level --tag L1 --scale 0.8 --out build/team20-round7/polefield_L1.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round7.py level --tag L2 --scale 0.64 --out build/team20-round7/polefield_L2.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round7.py level --tag L3 --scale 0.512 --max-iterations 120 --out build/team20-round7/polefield_L3.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round7.py analyse --kind polefield7 --out build/team20-round7/polefield_all.json
```

L1 and L2 ran concurrently to separate record files; the four records were combined into
`build/team20-round7/polefield_all.json` before the analysis.

## Round 8: pole-only axial-resolution family is inert on the shared tensor grid

Measured 2026-12-19 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5, with
the pole region z element size (`element_size[2]`, shipped 6.0 mm) scaled by 0.8 per level over
four levels (`scale_z` 1 / 0.8 / 0.64 / 0.512), pole x/y held at shipped 3.0 / 2.5 mm, fixed
shipped clearance policy (no `layer_overrides`), and the geometry,
`examples/team20-field-3000at.json`, `src/magwave/engines/elmer/force.py`, the 4.5 % field-gate
tolerance and the 5 % force bound unchanged. Records live in `build/team20-round8/` (gitignored),
produced by `tools/team20_polefield_round8.py`; four recorded solves, total recorded solve time
712.59 s. Cell size range is 0.100 to 145.000 mm, `pole_axial_cells` is 25 and `pole_axial_mean_m`
is 0.003864 m at every level. All four levels converged in 7 iterations at final relative residual
4.7833146e-06 (L3 ran with a 120-iteration cap, L0 to L2 with the default 40-iteration cap).
-- prose-only: measured round-8 study records, not asserted in CI

### Axial-resolution family and measured table

The round-8 tool reuses the round-7 exact plane reduction (`z = 0.075 m`, independently checked on
each fixed solve by tensor-product Gauss-Legendre quadrature orders 1 to 4 against
`QUADRATURE_REL_BOUND = 1e-9`) and the round-6 single-deck SIF decoration. It also enforces a
pre-Docker unchanged-mesh guard: for `scale_z != 1.0` it builds the axis lines both ways and
refuses with `ERROR:` and exit 1 when they match the shipped case, unless `--allow-unchanged-mesh`
is passed. L1 to L3 were run with `--allow-unchanged-mesh` to measure the identity empirically
rather than assert it from the mesh probe alone.

| tag | level | scale_z | pole x/y/z (mm) | hexes | nodes | cell range (mm) | pole_axial_cells | iterations | final residual | wall (s) | pole_exact_bz (T) | quad_max_rel_delta | pole_mean_bz (T, 9x5) | pole_mean_bz_refined (T, 17x9) | pole_mean_bz_rel_delta (%) | pole_exact_vs_sampled_rel_delta (%) | pole_exact_vs_refined_rel_delta (%) | elmer_nodal_force_z (N) | vtu_nodal_force_sum_z (N) | magnetic_field_energy_j (J) | magnetic_coenergy_j (J) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 0 | 1 | 3 / 2.5 / 6 | 68850 | 74060 | 0.100-145.000 | 25 | 7 | 4.783e-06 | 163.75 | -1.744407 | 3.819e-16 | -1.744406 | -1.744575 | 0.0097 | 0.0000 | 0.0096 | -90.781160 | -90.781159 | 4.881562E+00 | 6.250035E+00 |
| L1 | 1 | 0.8 | 3 / 2.5 / 4.8 | 68850 | 74060 | 0.100-145.000 | 25 | 7 | 4.783e-06 | 183.08 | -1.744407 | 3.819e-16 | -1.744406 | -1.744575 | 0.0097 | 0.0000 | 0.0096 | -90.781160 | -90.781159 | 4.881562E+00 | 6.250035E+00 |
| L2 | 2 | 0.64 | 3 / 2.5 / 3.84 | 68850 | 74060 | 0.100-145.000 | 25 | 7 | 4.783e-06 | 182.85 | -1.744407 | 3.819e-16 | -1.744406 | -1.744575 | 0.0097 | 0.0000 | 0.0096 | -90.781160 | -90.781159 | 4.881562E+00 | 6.250035E+00 |
| L3 | 3 | 0.512 | 3 / 2.5 / 3.072 | 68850 | 74060 | 0.100-145.000 | 25 | 7 | 4.783e-06 | 182.91 | -1.744407 | 3.819e-16 | -1.744406 | -1.744575 | 0.0097 | 0.0000 | 0.0096 | -90.781160 | -90.781159 | 4.881562E+00 | 6.250035E+00 |

`pole_axial_mean_m` is 0.003864 m at every level. All four records are identical on elements, nodes,
`pole_axial_cells`, `pole_exact_bz`, `pole_mean_bz`, `pole_mean_bz_refined`, nodal force, `U`, `W'`,
iterations and final residual. L0 reproduces the shipped baseline (and round 7 L0) exactly: 68 850
hexes / 74 060 nodes, `pole_exact_bz` -1.744407 T, nodal force -90.781160 N, `U` 4.881562 J, `W'`
6.250035 J, old 9x5 -1.744406 T, old 17x9 -1.744575 T, grid delta 0.0097 %, exact vs 9x5 0.0000 %,
exact vs 17x9 0.0096 %.

### Why the family is inert and convergence analysis

The four levels are the same mesh and the same solve. `_build_assembly_axis_lines` in
`src/magwave/engines/elmer/mesh.py` constructs one shared tensor-grid z axis from every box face:
0.0, 0.025, 0.0266, 0.0267, 0.1233, 0.125 and 0.15 m. The interval [0.0267, 0.1233] m matches the
four coil boxes exactly and takes their 4 mm z size. The other intervals either match a yoke box
(5 mm) or are end slivers ([0.025, 0.0266], [0.0266, 0.0267], [0.1233, 0.125]) whose target is the
minimum touching size and which remain one cell at every scale: even at `scale_z` 0.512 the pole's
3.072 mm z size never makes any interval subdivide. All four `scale_z` values yield the identical
46-line z grid, 68 850 hexes, 74 060 nodes and 25 pole axial cells at 3.864 mm.

Coarse to fine on `pole_exact_bz` (spacing ratio 1.25), the successive differences (fine minus
coarse) are +0.000000, +0.000000 and +0.000000 T; the sequence is constant, there is no observed
order (`a successive difference is zero`) and no Richardson estimate, and the field spread is
0.000000 T (0.0000 % of `|v_finest|`). The old 9x5 and 17x9 sampled sequences are likewise constant
with zero successive differences and zero spread. Signed error of `pole_exact_bz` vs -1.75 T,
`(value + 1.75) / 1.75`, is +0.3196 % at every level.

- **The measured round-8 family is inert and produces four identical solves.** Across L0 to L3,
  elements (68 850), nodes (74 060), `pole_exact_bz` (-1.744407 T), `pole_mean_bz` (-1.744406 T),
  `pole_mean_bz_refined` (-1.744575 T), iterations (7) and final relative residual (4.7833146e-06)
  are identical, with successive differences +0.000000, +0.000000 and +0.000000 T, spread
  0.000000 T (0.0000 % of `|v_finest|`), no observed order and no Richardson estimate.
  -- prose-only: measured on the pinned image in the round-8 study; family records and verdict are not asserted in CI
- **The shared tensor grid makes pole-only z scaling inert.** The four coil boxes own
  [0.0267, 0.1233] m at their 4 mm z size and the pole's z size only reaches one-cell end slivers,
  yielding the identical 46-line z grid and `pole_axial_cells` = 25 at every level.
  -- prose-only: measured mesh-axis behaviour on the TEAM 20 assembly; structural diagnosis is reported prose, not asserted in CI
- **The field gate is unchanged and no round 2 to 7 number is re-baselined.** Signed error of
  `pole_exact_bz` vs -1.75 T is +0.3196 % at every level, L0 reproduces the shipped baseline
  exactly, and the 4.5 % field-gate tolerance and -1.75 T reference are unchanged.
  -- prose-only: measured field-gate reading across round 8, reported and not re-baselined in CI
- **The force and `U`/`W'` values are unchanged and reproduce round 7 L0 on the same solve.** Nodal
  force reads -90.781160 N (`vtu_nodal_force_sum_z` -90.781159 N), `U` reads 4.881562 J and `W'`
  reads 6.250035 J at every level; the 5 % force gate vs 54.4 N is unchanged.
  -- prose-only: measured round-8 force and energy totals reproduce round 7 L0 on the same solve and are not asserted in CI

### Verdict

- **The scaling helper changes only the pole region's z element size and validates `scale_z`.**
  Other regions and the input case stay unchanged, and invalid `scale_z` values or malformed pole
  definitions are rejected.
  -- enforced-by: tests/test_team20_polefield_round8.py::test_scale_pole_z_element_size_and_validation
- **The round-8 tool re-exports the round-7 exact plane reduction and round-6 SIF decoration
  unchanged, with a round-8 refinement description.** `compute_pole_field_metrics`,
  `exact_surface_mean` and `decorate_study_sif` are direct re-exports while `REFINEMENT_DESC`
  describes the pole z scaling.
  -- enforced-by: tests/test_team20_polefield_round8.py::test_reexports_and_refinement_desc
- **The analyser orders by pole z spacing, reports no observed order and no Richardson estimate on
  the zero-difference sequence, keeps the sampled comparison and is hygiene-clean.**
  -- enforced-by: tests/test_team20_polefield_round8.py::test_analyse_family_branches_ordering_and_hygiene
- **One record carries exact, declared 9x5, refined 17x9, nodal force and energy totals from one
  solve and the record block displays them.**
  -- enforced-by: tests/test_team20_polefield_round8.py::test_format_record_block
- **The pre-Docker unchanged-mesh guard refuses `scale_z != 1.0` when the scaled axis lines match
  the shipped case unless `--allow-unchanged-mesh` is passed.**
  -- enforced-by: tests/test_team20_polefield_round8.py::test_mesh_unchanged_guard
- **The force gate stays open and the strict `xfail` stays with it.** The 5 % assertion is
  untouched, no number is re-baselined and the round-8 force and energy totals reproduce round 7 L0
  on the same solve.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **The next step scales the pole and four coil z element sizes together under an approved family
  definition.** A mesh-only probe scaling pole and coil z sizes together gives 68 850 / 78 030 /
  88 740 / 104 040 hexes, 74 060 / 83 720 / 94 990 / 111 090 nodes, 25 / 31 / 38 / 48 pole axial
  cells and measured `pole_axial_mean_m` 3.864 / 3.116 / 2.542 / 2.0125 mm at `scale_z` 1 / 0.8 /
  0.64 / 0.512. That changes the study case's coil element sizes, not the geometry or mesher
  defaults, and needs an approved family definition before a solve round.
  -- prose-only: proposed next step, not a constraint the tree can enforce

Round-8 commands (each run from the repository root; records append to the JSON list):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round8.py level --tag L0 --scale-z 1.0 --out build/team20-round8/polefield8.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round8.py level --tag L1 --scale-z 0.8 --allow-unchanged-mesh --out build/team20-round8/polefield8_L1.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round8.py level --tag L2 --scale-z 0.64 --allow-unchanged-mesh --out build/team20-round8/polefield8_L2.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round8.py level --tag L3 --scale-z 0.512 --max-iterations 120 --allow-unchanged-mesh --out build/team20-round8/polefield8_L3.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round8.py analyse --kind polefield8 --out build/team20-round8/polefield8_all.json
```

L1, L2 and L3 ran concurrently to separate record files; the four records were combined into
`build/team20-round8/polefield8_all.json` before the analysis.

## Round 9: pole+coil axial-resolution family moves the mesh and field non-monotonically

Measured 2026-12-19 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5, with
the pole region z element size (`element_size[2]`, shipped 6.0 mm) and all four coil regions
(`coil_py`, `coil_my`, `coil_px`, `coil_mx`) z element size (shipped 4.0 mm) scaled together by 0.8
per level over four levels (`scale_z` 1 / 0.8 / 0.64 / 0.512), pole x/y held at shipped 3.0 /
2.5 mm, coil x/y held at shipped 4.0 / 4.0 mm, every other region untouched, fixed shipped
clearance policy (no `layer_overrides`), and the geometry, `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, the 4.5 % field-gate tolerance and the 5 % force bound
unchanged. Records live in `build/team20-round9/` (gitignored), produced by
`tools/team20_polefield_round9.py`; four recorded solves, total recorded solve time 1072.50 s. Cell
size range is 0.100 to 145.000 mm at every level. `pole_axial_cells` is 25 / 31 / 38 / 48 and
`pole_axial_mean_m` is 3.864 / 3.116 / 2.542 / 2.0125 mm (0.003864 / 0.003116129 / 0.002542105 /
0.0020125 m) at L0 to L3. All four levels converged: L0 in 7 iterations at final relative residual
4.7833146e-06; L1 in 7 at 3.2332792e-06; L2 in 7 at 1.6534124e-06; L3 in 6 at 3.1016994e-06 (L0 to
L2 ran with the default 40-iteration cap, L3 with a 120-iteration cap). L1 to L3 meshes match the
round-8 mesh-only probe exactly (78 030 / 88 740 / 104 040 hexes, 83 720 / 94 990 / 111 090 nodes,
31 / 38 / 48 pole axial cells).
-- prose-only: measured round-9 study records, not asserted in CI

### Pole+coil axial-resolution family and measured table

The round-9 tool reuses the round-7 exact plane reduction (`z = 0.075 m`, independently checked on
each fixed solve by tensor-product Gauss-Legendre quadrature orders 1 to 4 against
`QUADRATURE_REL_BOUND = 1e-9`) and the round-6 single-deck SIF decoration. It keeps the pre-Docker
unchanged-mesh guard, which passes without `--allow-unchanged-mesh` here because scaling pole and
coil z element sizes together changes the shared tensor-grid z axis.

| tag | level | scale_z | pole x/y/z (mm) | coil x/y/z (mm) | hexes | nodes | cell range (mm) | pole_axial_cells | iterations | final residual | wall (s) | pole_exact_bz (T) | quad_max_rel_delta | pole_mean_bz (T, 9x5) | pole_mean_bz_refined (T, 17x9) | pole_mean_bz_rel_delta (%) | pole_exact_vs_sampled_rel_delta (%) | pole_exact_vs_refined_rel_delta (%) | elmer_nodal_force_z (N) | vtu_nodal_force_sum_z (N) | magnetic_field_energy_j (J) | magnetic_coenergy_j (J) |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 0 | 1 | 3 / 2.5 / 6 | 4 / 4 / 4 | 68850 | 74060 | 0.100-145.000 | 25 | 7 | 4.783e-06 | 231.64 | -1.744407 | 3.819e-16 | -1.744406 | -1.744575 | 0.0097 | 0.0000 | 0.0096 | -90.781160 | -90.781159 | 4.881562E+00 | 6.250035E+00 |
| L1 | 1 | 0.8 | 3 / 2.5 / 4.8 | 4 / 4 / 3.2 | 78030 | 83720 | 0.100-145.000 | 31 | 7 | 3.233e-06 | 285.89 | -1.744801 | 2.545e-16 | -1.744801 | -1.744970 | 0.0097 | 0.0000 | 0.0096 | -90.685190 | -90.685193 | 4.881195E+00 | 6.251054E+00 |
| L2 | 2 | 0.64 | 3 / 2.5 / 3.84 | 4 / 4 / 2.56 | 88740 | 94990 | 0.100-145.000 | 38 | 7 | 1.653e-06 | 256.31 | -1.439178 | 0.000e+00 | -1.439165 | -1.439312 | 0.0103 | 0.0010 | 0.0093 | -66.525550 | -66.525546 | 2.518433E+00 | 2.936005E+00 |
| L3 | 3 | 0.512 | 3 / 2.5 / 3.072 | 4 / 4 / 2.048 | 104040 | 111090 | 0.100-145.000 | 48 | 6 | 3.102e-06 | 298.66 | -1.347018 | 1.648e-16 | -1.347052 | -1.346392 | 0.0490 | 0.0025 | 0.0465 | -60.068670 | -60.068668 | 2.254764E+00 | 2.683795E+00 |

L0 reproduces the shipped baseline (and round 8 L0) exactly: 68 850 hexes / 74 060 nodes,
`pole_exact_bz` -1.744407 T, nodal force -90.781160 N, `U` 4.881562 J, `W'` 6.250035 J, old 9x5
-1.744406 T, old 17x9 -1.744575 T, grid delta 0.0097 %, exact vs 9x5 0.0000 %, exact vs 17x9
0.0096 %.

### Why the family moves the mesh and the field

Scaling the pole and four coil z element sizes together changes the shared tensor-grid z axis: the
global z cell count is 45 / 51 / 58 / 68 (46 / 52 / 59 / 69 lines) at L0 to L3, driven by the coil
boxes owning [0.0267, 0.1233] m, and `pole_axial_cells` rises 25 / 31 / 38 / 48. Region volumes
are unchanged at every level (pole 2.46e-05 m^3, `coil_py`/`coil_my` 1.3041e-04 m^3,
`coil_px`/`coil_mx` 6.7813e-05 m^3, yoke 2.8375e-04 m^3), so only the discretisation changes.

Coarse to fine on `pole_exact_bz` (spacing ratio 1.25), the successive differences (fine minus
coarse) are -0.000395, +0.305623 and +0.092160 T; the sequence is non-monotone (signs -, +, +), so
there is no observed order and no Richardson estimate, and the field spread is 0.397784 T (29.5307 %
of `|v_finest|`). The old 9x5 sampled sequence moves -0.000395, +0.305636, +0.092113 T (spread
0.397749 T, 29.5274 %) and the 17x9 sequence moves -0.000395, +0.305657, +0.092921 T (spread
0.398578 T, 29.6034 %).

The move is concentrated between L1 and L2: the L0-to-L1 difference is -0.000395 T (field
-1.744407 to -1.744801 T), while L1 to L2 is +0.305623 T (-1.744801 to -1.439178 T) and L2 to L3
is +0.092160 T (-1.439178 to -1.347018 T). The same pattern appears in nodal force (-90.781160,
-90.685190, -66.525550, -60.068670 N; L0 to L1 +0.096 N, L1 to L2 +24.160 N, L2 to L3 +6.457 N;
spread 30.712490 N, 39.88 % of the mean magnitude 77.010 N) and in the energy totals (`U` 4.881562,
4.881195, 2.518433, 2.254764 J; `W'` 6.250035, 6.251054, 2.936005, 2.683795 J). This is the same
kind of mesh sensitivity the round-6 and round-7 pole x/y families measured (round 7 `pole_exact_bz`
-1.744407, -1.632032, -1.789910, -1.835008 T; `U` 4.881562, 1.218507, 6.912018, 4.973303 J).

Signed error of `pole_exact_bz` vs -1.75 T, `(value + 1.75) / 1.75`, is +0.3196 % (L0), +0.2971 %
(L1), +17.7612 % (L2) and +23.0275 % (L3). Nodal force magnitudes sit 66.88 %, 66.70 %, 22.29 % and
10.42 % above the 54.4 N force-gate reference; the strict xfail stays.

As a measured observation, at L0 and L1 the `z = 0.075 m` sampling plane falls inside a cell (25
and 31 pole axial cells), while at L2 and L3 it lands on an exact grid plane (38 and 48 axial
cells), because the coil interval [0.0267, 0.1233] m splits into an even 38 or 48 cells. The exact
plane reduction uses the same trilinear slice at every level, and the whole-domain `U` and `W'`
move too, so plane alignment alone does not explain the L1 to L2 jump; it is recorded as an
observation for a later joint x/y plus z family to test.

- **The measured round-9 pole+coil z family moves the field strongly and non-monotonically and does
  not converge.** Across L0 to L3, `pole_exact_bz` reads -1.744407, -1.744801, -1.439178 and
  -1.347018 T, with successive differences -0.000395, +0.305623 and +0.092160 T (signs -, +, +),
  spread 0.397784 T (29.5307 % of `|v_finest|`), no observed order and no Richardson estimate. L0
  reproduces the shipped baseline exactly.
  -- prose-only: measured on the pinned image in the round-9 study; family records and verdict are not asserted in CI
- **Scaling pole and coil z element sizes together refines the shared tensor-grid z axis without
  changing geometry.** The global z cell count moves 45 / 51 / 58 / 68, driven by the coil interval
  [0.0267, 0.1233] m, `pole_axial_cells` rises 25 / 31 / 38 / 48, region volumes are unchanged, L1
  to L3 meshes match the round-8 mesh-only probe, and at L2 and L3 (38 and 48 even cells) the
  `z = 0.075 m` plane lands on an exact grid plane.
  -- prose-only: measured mesh-axis behaviour and plane-alignment observation on the TEAM 20 assembly, reported prose not asserted in CI
- **The field-gate reading is recorded, the gate is unchanged and no round 2 to 8 number is
  re-baselined.** Signed error of `pole_exact_bz` vs -1.75 T reads +0.3196 % (L0), +0.2971 % (L1),
  +17.7612 % (L2) and +23.0275 % (L3); L0 reproduces the shipped 0.32 % agreement, and the -1.75 T
  reference and 4.5 % tolerance are unchanged.
  -- prose-only: measured field-gate reading across round 9, reported and not re-baselined in CI
- **The nodal force and `U`/`W'` totals from the same solves are recorded and the force gate is
  unchanged.** Nodal force reads -90.781160, -90.685190, -66.525550 and -60.068670 N (66.88 %,
  66.70 %, 22.29 % and 10.42 % above 54.4 N), `U` reads 4.881562, 4.881195, 2.518433 and 2.254764 J
  and `W'` reads 6.250035, 6.251054, 2.936005 and 2.683795 J; the 5 % force gate and 54.4 N
  reference are unchanged.
  -- prose-only: measured round-9 force and energy totals from the same solves, not asserted in CI

### Verdict

- **The scaling helper scales only the pole and four coil regions' z element sizes together and
  validates `scale_z` and the region definitions.**
  -- enforced-by: tests/test_team20_polefield_round9.py::test_scale_pole_and_coil_z_element_size_and_validation
- **The round-9 tool re-exports the round-7 exact plane reduction and round-6 SIF decoration
  unchanged, with a round-9 refinement description.**
  -- enforced-by: tests/test_team20_polefield_round9.py::test_reexports_and_refinement_desc
- **The analyser orders by pole z spacing, reports no observed order and no Richardson estimate on
  the non-monotone sequence, keeps the sampled comparison and is hygiene-clean.**
  -- enforced-by: tests/test_team20_polefield_round9.py::test_analyse_family_branches_ordering_and_hygiene
- **One record carries exact, declared 9x5, refined 17x9, nodal force and energy totals from one
  solve and the record block displays the coil z size alongside them.**
  -- enforced-by: tests/test_team20_polefield_round9.py::test_format_record_block
- **The pre-Docker unchanged-mesh guard refuses `scale_z != 1.0` when the scaled axis lines match
  the shipped case unless `--allow-unchanged-mesh` is passed, and the pole+coil family does change
  the mesh.**
  -- enforced-by: tests/test_team20_polefield_round9.py::test_mesh_unchanged_guard
- **The force gate stays open and the strict `xfail` stays with it.** The 5 % force gate, 54.4 N
  reference and strict `xfail` are unchanged.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **The next step is a joint pole x/y and pole+coil z family (or a factorial of the two knobs) to
  separate transverse and axial resolution effects.** Each single-knob family is non-monotone on
  this saturated model.
  -- prose-only: proposed next step, not a constraint the tree can enforce

Round-9 commands (each run from the repository root; records append to the JSON list):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round9.py level --tag L0 --scale-z 1.0 --out build/team20-round9/polefield9.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round9.py level --tag L1 --scale-z 0.8 --out build/team20-round9/polefield9_L1.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round9.py level --tag L2 --scale-z 0.64 --out build/team20-round9/polefield9_L2.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round9.py level --tag L3 --scale-z 0.512 --max-iterations 120 --out build/team20-round9/polefield9_L3.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round9.py analyse --kind polefield9 --out build/team20-round9/polefield9_all.json
```

L0 and L1 ran concurrently to separate record files; L2 and L3 ran concurrently to separate record
files; the four records were combined into `build/team20-round9/polefield9_all.json` before the
analysis.

## Round 10: joint pole x/y by pole+coil z factorial is non-monotone with a J3 solver ceiling

Measured 2026-12-19 to 2026-12-20 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5, as a
joint pole x/y by pole+coil z resolution factorial: the pole region x and y element sizes (shipped
3.0 / 2.5 mm) are scaled by `scale_xy` through the round-6 helper and the pole region z element
size (shipped 6.0 mm) plus all four coil regions (`coil_py`, `coil_my`, `coil_px`, `coil_mx`) z
element size (shipped 4.0 mm) are scaled together by `scale_z` through the round-9 helper, composed
on the same case copy; coil x/y are held at shipped 4.0 / 4.0 mm, every other region is untouched,
fixed shipped clearance policy (no `layer_overrides`), and the geometry,
`examples/team20-field-3000at.json`, `src/magwave/engines/elmer/force.py`, the 4.5 % field-gate
tolerance and the 5 % force bound are unchanged. Records live in `build/team20-round10/`
(gitignored), produced by `tools/team20_polefield_round10.py`; five recorded solves (J0, J1, J2, X,
Y), total recorded solve time 2010.41 s. Cell size range is 0.100 to 145.000 mm at every level.
`pole_axial_cells` is 25 / 31 / 38 / 25 / 38 and `pole_axial_mean_m` is 3.864 / 3.116129 / 2.542105
/ 3.864 / 2.542105 mm at J0, J1, J2, X, Y. All five recorded levels converged: J0 in 7 iterations
at final relative residual 4.7833146e-06; J1 in 12 at 7.8050109e-06; J2 in 10 at 7.473374e-07; X in
11 at 9.5665706e-06; Y in 7 at 1.6534124e-06 (all with the default 40-iteration cap).

### Joint pole x/y by pole+coil z factorial and measured table

The round-10 tool reuses the round-7 exact plane reduction (`z = 0.075 m`, independently checked on
each fixed solve by tensor-product Gauss-Legendre quadrature orders 1 to 4 against
`QUADRATURE_REL_BOUND = 1e-9`) and the round-6 single-deck SIF decoration. It keeps the pre-Docker
unchanged-mesh guard, which passes without `--allow-unchanged-mesh` because every non-(1, 1)
scaling in the joint family changes the shared tensor grid.

| tag | level | scale_xy | scale_z | pole x/y/z (mm) | coil x/y/z (mm) | hexes | nodes | cell range (mm) | pole_axial_cells | iterations | final residual | wall (s) | pole_exact_bz (T) | quad_max_rel_delta | pole_mean_bz (T, 9x5) | pole_mean_bz_refined (T, 17x9) | pole_mean_bz_rel_delta (%) | pole_exact_vs_sampled_rel_delta (%) | pole_exact_vs_refined_rel_delta (%) | elmer_nodal_force_z (N) | vtu_nodal_force_sum_z (N) | magnetic_field_energy_j (J) | magnetic_coenergy_j (J) |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J0 | 0 | 1 | 1 | 3 / 2.5 / 6 | 4 / 4 / 4 | 68850 | 74060 | 0.100-145.000 | 25 | 7 | 4.783e-06 | 181.13 | -1.744407 | 3.819e-16 | -1.744406 | -1.744575 | 0.0097 | 0.0000 | 0.0096 | -90.781160 | -90.781159 | 4.881562E+00 | 6.250035E+00 |
| J1 | 1 | 0.8 | 0.8 | 2.4 / 2 / 4.8 | 4 / 4 / 3.2 | 88689 | 94848 | 0.100-145.000 | 31 | 12 | 7.805e-06 | 450.65 | -1.639714 | 0.000e+00 | -1.641753 | -1.651488 | 0.5894 | 0.1243 | 0.7180 | -81.897560 | -81.897556 | 1.255728E+00 | 1.527854E+00 |
| J2 | 2 | 0.64 | 0.64 | 1.92 / 1.6 / 3.84 | 4 / 4 / 2.56 | 123656 | 131334 | 0.100-145.000 | 38 | 10 | 7.473e-07 | 647.90 | -1.663006 | 4.006e-16 | -1.700692 | -1.667572 | 1.9861 | 2.2662 | 0.2746 | -75.517620 | -75.517617 | 1.930870E+00 | 2.139981E+00 |
| X | -1 | 0.64 | 1 | 1.92 / 1.6 / 6 | 4 / 4 / 4 | 95940 | 102396 | 0.100-145.000 | 25 | 11 | 9.567e-06 | 484.25 | -1.789910 | 2.481e-16 | -1.830270 | -1.794802 | 1.9761 | 2.2548 | 0.2733 | -92.149870 | -92.149865 | 6.912018E+00 | 9.693485E+00 |
| Y | -1 | 1 | 0.64 | 3 / 2.5 / 3.84 | 4 / 4 / 2.56 | 88740 | 94990 | 0.100-145.000 | 38 | 7 | 1.653e-06 | 246.47 | -1.439178 | 0.000e+00 | -1.439165 | -1.439312 | 0.0103 | 0.0010 | 0.0093 | -66.525550 | -66.525546 | 2.518433E+00 | 2.936005E+00 |

J0 reproduces the shipped baseline (and rounds 7, 8 and 9 L0) exactly: 68 850 hexes / 74 060 nodes,
`pole_exact_bz` -1.744407 T, nodal force -90.781160 N, `U` 4.881562 J, `W'` 6.250035 J, declared
9x5 -1.744406 T, refined 17x9 -1.744575 T, grid delta 0.0097 %, exact vs 9x5 0.0000 %, exact vs 17x9
0.0096 %.

### J3 non-convergence

J3 `(scale_xy, scale_z)` = (0.512, 0.512), the finest rung of the joint ladder with pole x/y/z
1.536 / 1.28 / 3.072 mm and coil x/y/z 4 / 4 / 2.048 mm, did not converge and is recorded as a
solver ceiling rather than a result. The first attempt hit the tool's 7200 s ElmerSolver wall-time
cap and exited with `ERROR: ElmerSolver timed out after 7200 s` (`build/team20-round10/J3.log`). A
diagnostic probe on the identical J3 mesh (`build/team20-round10/j3probe`, 170 544 elements and
180 090 nodes) ran for about 2.5 h with `Nonlinear System Max Iterations = 120` and tolerance 1e-5,
and ended with `ERROR:: ComputeChange: Nonlinear iteration did not converge to tolerance`
(`build/team20-round10/j3probe/solve.log`). From iteration 6 to iteration 119 the relative change
oscillates inside 3.711e-05 to 6.371e-05 (mean 5.325e-05): iteration 6 reads 5.588e-05, iteration 17
is the low point 3.711e-05, iteration 96 is the high point 6.371e-05, and iteration 119 reads
4.740e-05. The tolerance of 1e-5 is never reached and iteration 120 stops without printing a
residual. J2 converged in 10 iterations at 7.473374e-07 relative residual. J3 is therefore absent
from the measured table and the ladder has three converged rungs (J0, J1, J2). The tolerance stays
1e-5, the pinned image is unchanged, no solver setting was retuned, and the ceiling is a property
of this mesh on this configuration, not a slow solve.

### Joint ladder, factorial decomposition and cross-leg equivalence

Joint-ladder records are J0 `(1, 1)`, J1 `(0.8, 0.8)` and J2 `(0.64, 0.64)`; X `(0.64, 1)` and Y
`(1, 0.64)` are the cross legs at the 0.64 level and the analyser excludes them from the ladder.
The combined pole spacing geometric mean `h = (hx * hy * hz) ** (1/3)` is 3.55689 / 2.84551 /
2.27641 mm at J0 to J2 (ratio r = 1.25 per rung). Coarse to fine successive differences (fine minus
coarse) on `pole_exact_bz` are +0.104693 T (J0 to J1) and -0.023292 T (J1 to J2). The signs are +,
-, so the sequence is non-monotone, has no observed order and no Richardson estimate; the field
spread is 0.104693 T (6.2954 % of `|v_finest|`). The declared 9x5 sampled sequence moves +0.102653,
-0.058939 T (spread 0.102653 T, 6.0360 %) and the refined 17x9 sequence moves +0.093088, -0.016085
T (spread 0.093088 T, 5.5822 %).

The same ladder in nodal force reads -90.781160, -81.897560, -75.517620 N (fine minus coarse
+8.883600, +6.379940 N; spread 15.263540 N, 18.45 % of the mean magnitude 82.732 N). `U` reads
4.881562, 1.255728, 1.930870 J and `W'` reads 6.250035, 1.527854, 2.139981 J.

This is a single-level 2x2 factorial at the 0.64 spacing level with no error bar.

| quantity | f(J0) | f(X) | f(Y) | f(J2) | main xy | main z | interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pole_exact_bz (T) | -1.744407 | -1.789910 | -1.439178 | -1.663006 | -0.045503 | +0.305229 | -0.178324 |
| nodal Fz (N) | -90.781160 | -92.149870 | -66.525550 | -75.517620 | -1.368710 | +24.255610 | -7.623360 |
| U (J) | 4.881562 | 6.912018 | 2.518433 | 1.930870 | +2.030456 | -2.363129 | -2.618019 |
| W' (J) | 6.250035 | 9.693485 | 2.936005 | 2.139981 | +3.443450 | -3.314030 | -4.239474 |

Here `main xy` is `f(X)` minus `f(J0)`, `main z` is `f(Y)` minus `f(J0)` and `interaction` is `f(J2)`
minus `f(X)` minus `f(Y)` plus `f(J0)`. Transverse refinement alone moves `pole_exact_bz` by
-0.045503 T (2.6 % of baseline), axial
refinement alone moves it by +0.305229 T (17.5 % of baseline), and the interaction is -0.178324 T,
58 % of the axial main effect. The axial knob dominates the movement, but the interaction is too
large to attribute the J2 reading to a sum of the two single-knob effects. The joint ladder still
reverses direction between J1 and J2, so the joint family does not settle the field either.

X `(0.64, 1)` reproduces round-7 L2 exactly on this tool: 95 940 hexes / 102 396 nodes, 11
iterations, residual 9.567e-06, `pole_exact_bz` -1.789910 T, 9x5 -1.830270 T, 17x9 -1.794802 T,
nodal `Fz` -92.149870 N, `U` 6.912018 J, `W'` 9.693485 J. Y `(1, 0.64)` reproduces round-9 L2
exactly: 88 740 hexes / 94 990 nodes, 38 pole axial cells, 7 iterations, residual 1.653e-06,
`pole_exact_bz` -1.439178 T, 9x5 -1.439165 T, 17x9 -1.439312 T, nodal `Fz` -66.525550 N, `U`
2.518433 J, `W'` 2.936005 J. Only the wall time differs from the earlier rounds (X 484.25 s against
round-7 L2 557.67 s; Y 246.47 s against round-9 L2 256.31 s), which is an independent solve of the
same mesh.

Signed error of `pole_exact_bz` vs -1.75 T, `(value + 1.75) / 1.75`, is +0.3196 % (J0), +6.3020 %
(J1), +4.9711 % (J2), -2.2806 % (X) and +17.7612 % (Y). Nodal force magnitudes sit 66.88 %,
50.55 %, 38.82 %, 69.39 % and 22.29 % above the 54.4 N force-gate reference; the strict xfail
stays. The -1.75 T reference, 4.5 % field tolerance, 5 % force bound and all round 2 to 9 numbers
are unchanged.

- **The measured round-10 joint ladder is non-monotone and does not converge, and J0 reproduces the
  shipped baseline exactly.** Across J0, J1 and J2, `pole_exact_bz` reads -1.744407, -1.639714 and
  -1.663006 T (successive differences +0.104693 and -0.023292 T, spread 0.104693 T, 6.2954 % of
  `|v_finest|`, no observed order and no Richardson estimate), and J0 matches the shipped baseline.
  -- prose-only: measured on the pinned image in the round-10 study; family records and verdict are not asserted in CI
- **The 0.64 single-level 2x2 factorial shows axial dominance with a large interaction that
  prevents separating the two knobs.** On `pole_exact_bz`, main xy reads -0.045503 T, main z reads
  +0.305229 T and the interaction reads -0.178324 T (58 % of the axial main effect), with no error
  bar.
  -- prose-only: measured round-10 factorial decomposition on the pinned image, not asserted in CI
- **Cross legs X and Y reproduce round-7 L2 and round-9 L2 exactly.** X `(0.64, 1)` matches round-7
  L2 and Y `(1, 0.64)` matches round-9 L2 on mesh counts, iterations, residual, `pole_exact_bz`,
  sampled averages, nodal `Fz`, `U` and `W'`, differing only in independent wall time.
  -- prose-only: measured cross-round equivalence on the pinned image, not asserted in CI
- **J3 `(0.512, 0.512)` is recorded as a solver ceiling rather than a result.** The first attempt
  hit the 7200 s timeout, and a diagnostic probe on the identical 170 544-element / 180 090-node
  mesh ran 120 iterations at tolerance 1e-5 with relative change stalled in 3.711e-05 to 6.371e-05.
  -- prose-only: measured J3 non-convergence and diagnostic probe log on the pinned image, not asserted in CI
- **The field-gate reading is recorded, the gate is unchanged and no round 2 to 9 number is
  re-baselined.** Signed error of `pole_exact_bz` vs -1.75 T reads +0.3196 % (J0), +6.3020 % (J1),
  +4.9711 % (J2), -2.2806 % (X) and +17.7612 % (Y); the -1.75 T reference and 4.5 % tolerance are
  unchanged.
  -- prose-only: measured field-gate reading across round 10, reported and not re-baselined in CI
- **The nodal force and `U`/`W'` totals from the same solves are recorded and the force gate is
  unchanged.** Nodal force reads -90.781160, -81.897560, -75.517620, -92.149870 and -66.525550 N
  (66.88 %, 50.55 %, 38.82 %, 69.39 % and 22.29 % above 54.4 N), `U` reads 4.881562, 1.255728,
  1.930870, 6.912018 and 2.518433 J and `W'` reads 6.250035, 1.527854, 2.139981, 9.693485 and
  2.936005 J; the 5 % force gate and 54.4 N reference are unchanged.
  -- prose-only: measured round-10 force and energy totals from the same solves, not asserted in CI

### Verdict

- **The scaling helper composes the round-6 pole x/y helper and the round-9 pole+coil z helper on
  one case copy, owns pole x/y and pole+coil z only, is order-independent, and validates both
  scales and the region definitions.**
  -- enforced-by: tests/test_team20_polefield_round10.py::test_scale_polefield_element_sizes_and_validation
- **The round-10 tool re-exports the round-7 exact plane reduction and round-6 SIF decoration
  unchanged, with a round-10 refinement description.**
  -- enforced-by: tests/test_team20_polefield_round10.py::test_reexports_and_refinement_desc
- **The analyser orders the joint ladder by combined pole spacing, reports no observed order and no
  Richardson estimate on the non-monotone sequence, keeps the sampled comparison, prints the
  single-level 2x2 factorial decomposition at 0.64 and is hygiene-clean.**
  -- enforced-by: tests/test_team20_polefield_round10.py::test_analyse_family_branches_factorial_and_hygiene
- **One record carries exact, declared 9x5, refined 17x9, nodal force and energy totals from one
  solve and the record block displays both scales and the pole and coil sizes.**
  -- enforced-by: tests/test_team20_polefield_round10.py::test_format_record_block
- **The pre-Docker unchanged-mesh guard refuses non-1 scales when the scaled axis lines match the
  shipped case unless --allow-unchanged-mesh is passed, and the joint family does change the
  mesh.**
  -- enforced-by: tests/test_team20_polefield_round10.py::test_mesh_unchanged_guard
- **The force gate stays open and the strict xfail stays with it.** The 5 % force gate, 54.4 N
  reference and strict xfail are unchanged.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Round 10 closes on the five converged records with no solver retune and no further solve
  proposed in this round.** Tolerance stays 1e-5, the pinned image is unchanged, and J3 remains
  documented as a solver ceiling on this configuration.
  -- prose-only: closing disposition of the round-10 study, not a constraint the tree can enforce

Round-10 commands (each run from the repository root; records append to the JSON list):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round10.py level --tag J0 --scale-xy 1.0 --scale-z 1.0 --out build/team20-round10/polefield10.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round10.py level --tag J1 --scale-xy 0.8 --scale-z 0.8 --out build/team20-round10/polefield10_J1.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round10.py level --tag J2 --scale-xy 0.64 --scale-z 0.64 --out build/team20-round10/polefield10_J2.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round10.py level --tag J3 --scale-xy 0.512 --scale-z 0.512 --max-iterations 120 --out build/team20-round10/polefield10_J3.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round10.py level --tag X --scale-xy 0.64 --scale-z 1.0 --out build/team20-round10/polefield10_X.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round10.py level --tag Y --scale-xy 1.0 --scale-z 0.64 --out build/team20-round10/polefield10_Y.json
env -u PYTHONPATH .venv/bin/python tools/team20_polefield_round10.py analyse --kind polefield10 --out build/team20-round10/polefield10_all.json
```

J0, J1, J2, X and Y ran to separate record files and were combined into
`build/team20-round10/polefield10_all.json` before the analysis; the J3 attempt produced no record
and is documented above from its timeout log and probe.

## Round 11: the top-yoke slot variant moves the Maxwell force to 61.28 N and is not the cause

Measured 2026-12-26 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
clearance policy unchanged (no `layer_overrides`), with `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, the geometry, the 4.5 % field gate and the 5 % force gate
unchanged. Records are in `build/team20-round11/` (gitignored) and were produced by
`tools/team20_slot_variant.py`: V1 was built to
`build/team20-round11/team20-field-3000at-slot-v1.json` and solved once into
`build/team20-round11/slot.json`. Total recorded solve time 161.34 s.

### The audit finding this round tests

An audit after round 10 (literature plus three repo checks, 2026-12-20) found the three
independent force estimators agree with each other to 10 to 24 % but sit 51 to 75 % above the
published envelope while the pole field matches:

- Published computed `Fz` at 3000 AT is 50 to 63 N (1993 TEAM comparison about 50 to 63 N;
  modern codes 52.2 to 55.9 N: AMPERES 52.41, SimCenter 51.6 to 55.4, LS-DYNA about 53.5,
  EMWorks 54.68, SimScale 55.9 N). No published TEAM 20 force is above about 63 N.
- Ours: Maxwell stress -81.97 N at (33, 17) and -77.22 N at (9, 5) = +50.7 % and +42.0 %;
  Elmer nodal force -90.781160 N (+66.9 %); coenergy derivative -95.15 N shipped and -96.98 N
  resolved (+74.9 % and +78.3 %). Mean pole `Bz` is -1.744 T against -1.75 T (0.32 %).
- Check 1, force surface clean: on the shipped mesh the Maxwell box
  `((-0.0145, 0.0145), (-0.0070, 0.0070), (0.0258, 0.1270))` has face contributions z_min
  -78.5179 N, z_max +0.4562 N, x_min +0.92 N, x_max +1.03 N, y_min -0.54 N, y_max -0.57 N,
  net -77.221452 N.
- Check 2, the one concrete open discrepancy: the statement's top-yoke coordinate chain is
  50 + 27 + 50 = 127 mm, pixel analysis of the Fig. 1 scan put vertical lines at x about
  +/-13.5 mm, and SimScale's CAD of the same benchmark shows the top yoke split at the centre
  around the pole. Our case models the top plate as one solid box (x +/-63.5 mm) with the pole
  bonded flush to its underside at z = 125.0 mm.
- Check 3, B-H tail clean: `steel-team20` is the 38 statement points with last H = 135 000 A/m
  and B = 2.30 T, `saturation_B` 2.16 T; `_format_hb_curve_points` appends the join at
  (2.4 T, 190 986 A/m) and the exact asymptote points (2.5 T, 270 563 A/m) and
  (4.4 T, 1 782 380 A/m), so for B >= 2.4 T the curve is exactly B = mu0 H + 2.16 T in every
  estimator.

### V1 geometry, volume check and mesh

V1 replaces the single top-plate box `[-0.0635, 0.0635] x [-0.0125, 0.0125] x [0.125, 0.150]` m
with two boxes `[-0.0635, -0.0135]` and `[0.0135, 0.0635] x [-0.0125, 0.0125] x [0.125, 0.150]` m:
a 27 mm central slot through the full 25 mm top-plate thickness, 1 mm air each side of the pole
at x = +/-12.5 mm, and the pole top exposed at z = 125.0 mm. Every other region, element size,
current density, average, probe and expected value is identical to the shipped case. The shipped
example bytes are unchanged and `magwave validate` reports schema valid (`magwave.case/2`).

Volume check: shipped top plate 79 375 mm^3, split boxes 2 x 50 x 25 x 25 = 62 500 mm^3, removed
16 875 mm^3 = 27 x 25 x 25 mm^3 slot. The shipped clearance policy meshes the 1 mm slot clearance
without `layer_overrides`: 68 850 hexes, 74 060 nodes, cell size range 0.100 to 145.000 mm and 25
pole axial cells at 3.864 mm mean. The hex and node totals equal the shipped mesh because the x
axis keeps the same line count; the 7 mm pole-to-coil interval redistributes as 3 mm, 3 mm and
1 mm, and each 1 mm slot interval [-0.0135, -0.0125] and [0.0125, 0.0135] m is one cell. Region
volumes are yoke 266 875 mm^3 against 283 750 mm^3 shipped, pole 24 600 mm^3 and all four coils
unchanged.

### Measured V1 numbers and baseline comparison

V1 converged in 7 iterations at final relative residual 7.3967018e-06 and wall time 161.34 s on
Elmer 9.0 with the pinned image digest. One record carries the mesh, field, force and energy
numbers.

| quantity | shipped baseline | V1 | delta (V1 minus baseline) | relative change (% of baseline magnitude) |
| --- | ---: | ---: | ---: | ---: |
| hexes | 68850 | 68850 | +0 | +0.0000% |
| nodes | 74060 | 74060 | +0 | +0.0000% |
| pole_axial_cells | 25 | 25 | +0 | +0.0000% |
| pole_exact_bz (T) | -1.744407 | -1.546032 | +0.198375 | +11.3721% |
| pole_mean_bz 9x5 (T) | -1.744406 | -1.546018 | +0.198388 | +11.3728% |
| pole_mean_bz_refined 17x9 (T) | -1.744575 | -1.546117 | +0.198458 | +11.3757% |
| yoke_mean_bz (T) | n/a | +0.442499 | n/a | n/a |
| elmer_nodal_force_z (N) | -90.781160 | -48.314830 | +42.466330 | +46.7788% |
| maxwell_force_z (N) | -77.221452 | -61.275825 | +15.945627 | +20.6492% |
| U (J) | 4.881562 | 4.985966 | +0.104404 | +2.1387% |
| W' (J) | 6.250035 | 5.782736 | -0.467299 | -7.4767% |
| iterations | 7 | 7 | +0 | +0.0000% |
| final_relative_residual | 4.783e-06 | 7.397e-06 | +2.614e-06 | +54.6457% |
| wall_time_s | n/a | 161.34 | n/a | n/a |

V1 exact plane reduction `pole_exact_bz` is -1.546032 T (quadrature max relative delta
2.872e-16 against the 1e-9 bound), declared 9x5 is -1.546018 T, refined 17x9 is -1.546117 T
(grid relative delta 0.0064 %, exact vs sampled 0.0009 %, exact vs refined 0.0055 %). The yoke
mean `Bz` is +0.442499 T on the declared 9x9 grid and +0.443759 T on the refined 17x17 grid
(0.2839 % relative delta). The Elmer nodal force is -48.314830 N and the VTU sum is -48.314835 N.
Energy totals are `U` 4.985966 J and `W'` 5.782736 J.

The Maxwell stress `pole_force_box` `((-0.0145, 0.0145), (-0.0070, 0.0070), (0.0258, 0.1270))` at
(9, 5) reads -61.275825 N, with refined (17, 9) -52.050725 N and a quadrature relative delta of
17.7233 %.

| face | in_steel | Fz (N) | percent of abs(Fz) |
| --- | --- | ---: | ---: |
| z_min | False | -63.132816 | -103.03% |
| z_max | False | +1.759724 | +2.87% |
| x_min | False | -0.490079 | -0.80% |
| x_max | False | -0.178904 | -0.29% |
| y_min | False | +0.383539 | +0.63% |
| y_max | False | +0.382710 | +0.62% |
| total | sum | -61.275825 | -100.00% |

All six faces sample air in V1. The z_max face at z = 0.127 m now sits in the slot air above the
pole top; its x extent +/-14.5 mm includes thin steel strips at 13.5 < |x| < 14.5 mm, but the 9 x
sample centres all fall inside |x| <= 12.889 mm, so the face reports `in_steel` False.

Gate arithmetic: `|Fz| = 61.275825 N` against 54.4 N is a signed and absolute error of
+6.875825 N (12.64 %), above the 5 % gate band [51.68, 57.12] N, and above the baseline gate
value 77.2215 N (41.95 %) by a 15.945675 N, 20.6493 % change. The pre-declared rule was stated
before the solve: "Slot explains it" if `|Fz|` lands inside 52.2 to 55.9 N; "Moves it, not
enough" if the move toward 54.4 N is at least half the 22.8 N gap (`|Fz| <= 66.0 N`); "Slot is
not the cause" if the change is less than 5 % of 77.2215 N. Applied to the Maxwell
`pole_force_box` `|Fz|`, the verdict is "Moves it, not enough". The refined (17, 9) setting
reads -52.050725 N, 4.32 % from 54.4 N and 0.15 N below the 52.2 N band edge, with a 17.7233 %
quadrature delta from the (9, 5) value; it is recorded as a sensitivity, the declared (9, 5)
value carries the verdict, no setting is tuned toward 54.4 N, and no second variant is run.
The V1 pole field reads 11.6553 % from -1.75 T on `pole_exact_bz` (11.6561 % on 9x5, 11.6505 %
on 17x9); the field gate is unchanged and the shipped case still passes at +0.3196 %.

- **V1 splits only the top-plate box into the two slot boxes, and the volume identity is pinned.**
  The builder leaves every other case field identical (single diff path) and computes 79 375 mm^3
  shipped, 62 500 mm^3 split, and 16 875 mm^3 removed equal to the 27 x 25 x 25 mm^3 slot.
  -- enforced-by: tests/test_team20_slot_variant.py::test_build_variant_dict_diff_and_volumes
- **The variant validator rejects the shipped unsplit geometry and malformed yoke boxes.** It
  checks the yoke role, the exact five boxes, the absent top plate, and the slot volume identity.
  -- enforced-by: tests/test_team20_slot_variant.py::test_validate_variant_case_and_failures
- **The writer and CLI build refuse the example path and example directory and leave the shipped
  example bytes unchanged.**
  -- enforced-by: tests/test_team20_slot_variant.py::test_write_variant_and_cli_build
- **The pre-declared decision rule and the 5 % gate arithmetic are implemented and tested at
  their boundaries.** 52.2, 54.4 and 55.9 N return "Slot explains it"; 51.9, 60.0 and 66.0 N
  return "Moves it, not enough"; values within 5 % of 77.2215 N return "Slot is not the cause";
  the remaining gap returns "No pre-declared rule fired".
  -- enforced-by: tests/test_team20_slot_variant.py::test_decision_verdict_and_gate_arithmetic
- **One record carries the V1 mesh, field, nodal force, Maxwell force with per-face contributions,
  and energy totals, and the record block prints them or n/a.** The analyser prints the baseline
  against V1 table, face table, gate arithmetic and verdict, including missing-field n/a handling.
  -- enforced-by: tests/test_team20_slot_variant.py::test_format_record_block
- **The report prints the baseline-versus-V1 deltas, the Maxwell face table, the 5 % gate band and
  the decision-rule verdict from saved records without Docker.**
  -- enforced-by: tests/test_team20_slot_variant.py::test_analyse_record_and_verdicts
- **The runner validates the V1 geometry and refuses the shipped example before Docker, and
  refuses to solve unless `MAGWAVE_TEAM20_SOLVE=1` is set.**
  -- enforced-by: tests/test_team20_slot_variant.py::test_run_guards_without_docker
- **The force gate stays open and the strict `xfail` stays with it.** The 5 % force gate, 54.4 N
  reference and strict `xfail` are unchanged.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **V1 measures `|Fz| = 61.275825 N`, 12.64 % above 54.4 N, and the pre-declared rule returns
  "Moves it, not enough".** The change is 15.945675 N (20.6493 % of 77.2215 N), above the 5 %
  not-cause threshold and above the 52.2 to 55.9 N band, at or below 66.0 N.
  -- prose-only: measured on the pinned image in the single round-11 solve; records and verdict are reported, not asserted in CI
- **The V1 Maxwell force is not quadrature-settled.** The refined (17, 9) setting reads
  -52.050725 N against -61.275825 N at (9, 5), a 17.7233 % relative delta; the declared (9, 5)
  value carries the rule and no second variant is run.
  -- prose-only: measured quadrature sensitivity on the same solve, not asserted in CI
- **The slot weakens the pole field to -1.546032 T, 11.6553 % from -1.75 T, with `yoke_mean_Bz`
  +0.442499 T.** The field gate is unchanged and the shipped case still passes at +0.3196 %; V1
  is a study variant and no recorded number is re-baselined.
  -- prose-only: measured field-gate reading on the V1 variant, reported and not re-baselined in CI
- **The audit summary behind V1 states the published envelope, the three-estimator spread and the
  three checks.** Published `Fz` is 50 to 63 N with modern codes 52.2 to 55.9 N and none above
  about 63 N; Maxwell (33, 17) 81.97 N, Maxwell (9, 5) 77.22 N, nodal 90.78 N and coenergy
  95.15 N sit 51 to 75 % above the reference while mean pole `Bz` matches to 0.32 %; check 1 face
  sum -77.221452 N, check 2 top-yoke coordinate chain 50 + 27 + 50 = 127 mm with the Fig. 1 scan
  ambiguity and the SimScale split CAD, check 3 B-H tail clean.
  -- prose-only: literature and source audit summary recorded before the solve, not asserted in CI
- **The next lever is the open-boundary box-truncation measurement over the 0.25 / 0.35 / 0.5 m
  box family (ADR 0017 and 0018 context), or stopping on the written limit.** No second slot
  variant, slot width or pole-shift variant is proposed in this round.
  -- prose-only: proposed next step or written stop, not a constraint the tree can enforce

Measured commands (run from the repository root; the solve is env-gated):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_slot_variant.py build
env -u PYTHONPATH .venv/bin/python -m magwave.cli validate build/team20-round11/team20-field-3000at-slot-v1.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_slot_variant.py run --tag V1 --case build/team20-round11/team20-field-3000at-slot-v1.json --out build/team20-round11/slot.json --max-iterations 40
env -u PYTHONPATH .venv/bin/python tools/team20_slot_variant.py report --records build/team20-round11/slot.json
```

## Round 12: the TEAM 20 box-truncation family is a live contributor at fixed near mesh

Measured 2026-12-26 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
clearance policy unchanged (no `layer_overrides`), with `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, the device geometry, the 4.5 % field gate and the 5 % force
gate unchanged. Records are in `build/team20-round12/` (gitignored) and were produced by
`tools/team20_box_family.py`: five rung cases were built to
`build/team20-round12/team20-field-3000at-{b0,b1,b2,g1,g2}.json` and solved into
`build/team20-round12/boxfamily.json`. Total recorded solve time for the four converged rungs is
1287.41 s.

### The family, the guards and the mesh

The family copies the shipped case and replaces only `assembly.outer_box` with
`[[-h, h], [-h, h], [-h, h]]` where `h = 0.25 * s` m: B0 `s = 1.0`, `h = 0.250 m` (shipped
baseline); B1 `s = 0.8`, `h = 0.200 m` and B2 `s = 0.64`, `h = 0.160 m` (shrink arm); G1
`s = 1.2`, `h = 0.300 m` and G2 `s = 1.6`, `h = 0.400 m` (growth arm). Every other key is
identical: device boxes, materials, current densities, element sizes, averages, probes,
tolerance and `expected`.

Each rung passed three pre-solve guards. The device diff guard found no structural difference
from the shipped JSON for B0 and only the path `("assembly", "outer_box")` for every other rung.
The strict containment guard found every device box strictly inside the outer box, with the
minimum margin 0.100 m at B0, 0.050 m at B1, 0.010 m at B2 (the top yoke at `z = 0.150 m`
against the B2 wall at `z = 0.160 m`), 0.150 m at G1 and 0.250 m at G2. The near-mesh guard
required the graded mesher's grid lines inside the device window
`((-0.0635, 0.0635), (-0.0375, 0.0375), (0.0, 0.150))` m to match the shipped case line for line
and the pole axial cell count to stay 25; every rung passed, with 25 pole axial cells at
3.864 mm mean.

| rung | s | h (m) | arm | hexes | nodes | cell range (mm) | axis line counts (x, y, z) |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| B0 | 1.0 | 0.250 | baseline | 68 850 | 74 060 | 0.100-145.000 | 46, 35, 46 |
| B1 | 0.8 | 0.200 | shrink | 63 360 | 68 310 | 0.100-95.000 | 46, 33, 45 |
| B2 | 0.64 | 0.160 | shrink | 59 168 | 63 888 | 0.100-60.000 | 44, 33, 44 |
| G1 | 1.2 | 0.300 | growth | 71 910 | 77 280 | 0.100-131.500 | 46, 35, 48 |
| G2 | 1.6 | 0.400 | growth | 79 524 | 85 248 | 0.100-175.000 | 48, 37, 48 |

### Family table, face contributions and gate arithmetic

Four rungs converged inside the 40-iteration cap and produced records (B0, B1, B2, G1); G2 did
not converge and produced no record, with its measured ceiling reported under the growth arm
below.

| tag | pole_axial_cells | iterations | final residual | wall (s) | pole_exact_bz (T) | pole_mean_bz 9x5 (T) | pole_mean_bz_refined 17x9 (T) | yoke_mean_bz (T) | elmer_nodal_force_z (N) | maxwell_force_z (N) | maxwell_force_refined_z (N) | maxwell quad rel delta | U (J) | W' (J) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 25 | 7 | 4.783e-06 | 161.35 | -1.744407 | -1.744406 | -1.744575 | +0.376457 | -90.781160 | -77.221452 | -74.944612 | 3.0380% | 4.881562 | 6.250035 |
| B1 | 25 | 7 | 7.851e-06 | 151.05 | -1.435968 | -1.435956 | -1.436103 | +0.286162 | -67.220120 | -59.802762 | -57.932211 | 3.2289% | 3.149406 | 3.628742 |
| B2 | 25 | 26 | 8.444e-06 | 480.49 | -1.752891 | -1.752891 | -1.753060 | +0.213114 | -93.654270 | -79.354737 | -77.055109 | 2.9844% | 3.674283 | 4.665161 |
| G1 | 25 | 18 | 6.275e-06 | 494.52 | -1.733201 | -1.733199 | -1.733368 | +0.289386 | -85.845780 | -73.341392 | -71.077088 | 3.1857% | 6.426543 | 8.154783 |

The Maxwell `pole_force_box` `((-0.0145, 0.0145), (-0.0070, 0.0070), (0.0258, 0.1270))` per-face
contributions at (9, 5) in newtons:

| face | B0 | B1 | B2 | G1 |
| --- | ---: | ---: | ---: | ---: |
| z_min | -78.517859 | -59.458220 | -80.623052 | -74.759178 |
| z_max | +0.456198 | +0.033969 | +0.494069 | +0.428493 |
| x_min | +0.924483 | -0.040021 | +0.944644 | +0.916224 |
| x_max | +1.026052 | +0.284583 | +1.031643 | +1.079770 |
| y_min | -0.543302 | -0.311331 | -0.580582 | -0.493504 |
| y_max | -0.567023 | -0.311742 | -0.621459 | -0.513197 |
| total | -77.221452 | -59.802762 | -79.354737 | -73.341392 |

The z_max face samples steel (`in_steel = True`) on all four rungs; the other five faces sample
air on all four rungs. The gate arithmetic against 54.4 N with the 5 % band [51.68, 57.12] N:

| tag | abs(Fz) (N) | signed error vs 54.4 N | within 5% gate |
| --- | ---: | ---: | --- |
| B0 | 77.221452 | +41.95% | False |
| B1 | 59.802762 | +9.93% | False |
| B2 | 79.354737 | +45.87% | False |
| G1 | 73.341392 | +34.82% | False |

### B0 reproduction check

B0 is an independent solve of the shipped case through the new tool and reproduces the recorded
shipped baseline: 68 850 hexes, 74 060 nodes, 25 pole axial cells, 7 iterations at final relative
residual 4.783e-06 (4.7833146e-06), `pole_exact_bz` -1.744407 T, declared 9x5 -1.744406 T,
refined 17x9 -1.744575 T, Elmer nodal `Fz` -90.781160 N, `U` 4.881562 J, `W'` 6.250035 J and
Maxwell gate value -77.2214517 N (-77.2215 N, 41.95 %). The recorded audit faces are quoted to
mixed precision: z_min -78.5179 N and z_max +0.4562 N to four decimals measure -78.517859 N and
+0.456198 N, and the four side faces quoted to two decimals measure x_min +0.924483 N, x_max
+1.026052 N, y_min -0.543302 N and y_max -0.567023 N. The tool's B0 reproduction check passes on
every checked quantity and reports zero mismatches. The first pass of the tool compared all six
faces at a uniform 1e-3 N tolerance and flagged the four side faces, which are recorded to two
decimals; the comparator now uses the recorded precision (1e-4 N on the four-decimal z faces and
1e-2 N on the two-decimal side faces) and the recorded baseline numbers are unchanged. B0 also
records the previously unrecorded `yoke_mean_Bz` +0.376457 T (refined 17x17 +0.377508 T,
0.2783 % grid delta).

### Spread arithmetic and the pre-declared verdict

The decision rule was declared before the runs. Over B0, B1 and B2 on the Maxwell
`pole_force_box`, the force spread is `(max - min) / abs(Fz(B0))`: values -77.221452, -59.802762
and -79.354737 N, max -59.802762 N, min -79.354737 N, spread 19.551975 N, denominator
77.221452 N, spread 25.3194 %. On `pole_exact_bz`, values -1.744407, -1.435968 and -1.752891 T,
max -1.435968 T, min -1.752891 T, spread 0.316923 T, denominator 1.744407 T, spread 18.1680 %.
The rule states force spread below 2 % and field spread below 0.5 % rules truncation out as the
common-mode cause, 2 to 5 % is partial, and 5 % or more makes truncation a live contributor.
The measured force spread is 25.3194 %, above the 5 % threshold, and the field spread is
18.1680 %, so the verdict is **Truncation is a live contributor**. The shrink-arm sequence is
also non-monotone: the 0.4 m box (B1) drops the force to 59.802762 N and the pole field to
-1.435968 T, while the smaller 0.32 m box (B2) returns to 79.354737 N and -1.752891 T.

### Growth arm

G1 (`h = 0.300 m`, 71 910 hexes, 77 280 nodes) solved in 18 iterations at residual 6.275e-06 and
wall 494.52 s. Its Maxwell force is -73.341392 N, a 3.880060 N decrease in magnitude against B0
(77.221452 to 73.341392 N), so a larger box moves the force toward 54.4 N but leaves it 34.82 %
high; `pole_exact_bz` reads -1.733201 T against -1.744407 T at B0 (+0.011206 T, 0.96 % from
-1.75 T). G2 (`h = 0.400 m`, 79 524 hexes, 85 248 nodes) did not converge: at the 40-iteration
cap Elmer exited with code 1 (about 1160 s wall) and at the 120-iteration retry it again exited
with code 1 (about 3493 s wall), with the stderr tail `STOP 1 ERROR:: ComputeChange: Nonlinear
iteration did not converge to tolerance` and relative change oscillating around 3.7e-05 to
5.8e-05 rather than reaching 1e-5. The growth arm stops at G2: the measured growth ceiling is a
nonlinear convergence ceiling at 79 524 hexes on the pinned image, not a segfault. The pinned
image, solver settings, tolerance and mesh policy were not changed.

### What this settles and what it does not

**Truncation is a live contributor to the shared-model offset, and the 0.5 m box is not an open
boundary.** Varying only the outer box half-extent at fixed near mesh moves the Maxwell
`pole_force_box` force by 25.3194 % and `pole_exact_bz` by 18.1680 % over the shrink arm. Every
rung still sits 9.93 % to 45.87 % above 54.4 N, so truncation is not the whole offset and the
force gate stays open.

**This is the TEAM 20 open-boundary measurement ADR 0017 said must exist, and it does not
transfer the sphere deferral.** ADR 0017 deferred the asymptotic boundary condition on
single-sphere 10R evidence and stated that the deferral does not transfer to TEAM 20, which
must be judged by its own measurement; round 12 supplies that measurement and finds the box
dependence too large to ignore. It does not test or justify a Robin or asymptotic BC, and it
leaves ADR 0018's pinned text untouched. ADR 0018's known-limit line cites the B3a segfault
ceiling at the coarse 22 680-hex mesh; on the shipped 68 850-hex mesh the growth direction now
solves G1 at 71 910 hexes and fails G2 at 79 524 hexes by nonlinear non-convergence at 40 and
120 iterations.

**The field-gate reading is recorded, not re-baselined.** `pole_exact_bz` reads -1.744407 T
(0.32 % from -1.75 T) at B0, -1.435968 T (17.94 %) at B1, -1.752891 T (0.17 %) at B2 and
-1.733201 T (0.96 %) at G1; `yoke_mean_Bz` reads +0.376457 T, +0.286162 T, +0.213114 T and
+0.289386 T at B0, B1, B2 and G1 respectively. The sequence is non-monotone, so the shipped
0.32 % field agreement is a property of that box and mesh, not a converged value. The -1.75 T
reference, 4.5 % field tolerance and all round 2 to 11 numbers are unchanged.

**Hypothesis, recorded here only.** The non-monotone box response and the remaining 9.9 % to
45.9 % force offset are consistent with boundary truncation as one common-mode contributor,
but the measured box-size spread alone does not close the gap to 54.4 N. A converged open
boundary or an asymptotic boundary condition remains the next lever; no solver retune, image
change, mesh policy change, grid change or further solve is proposed in this round.

- **The rung builder changes only `assembly.outer_box` and enforces strict containment at every
  rung.** B0 has no structural difference from the shipped JSON and every other rung differs only
  at `("assembly", "outer_box")`; the five rung boxes are `h = 0.25 * s` m for s = 1.0, 0.8,
  0.64, 1.2 and 1.6.
  -- enforced-by: tests/test_team20_box_family.py::test_build_case_dict_and_build_case_all_rungs
- **The device window and strict containment guard are pinned on the shipped geometry.** The
  window is `((-0.0635, 0.0635), (-0.0375, 0.0375), (0.0, 0.15))` m, all five rungs are strictly
  contained with the B2 margin 0.010 m, and a box touching or clipping the wall fails.
  -- enforced-by: tests/test_team20_box_family.py::test_device_window_and_containment
- **The near-window mesh identity guard and the 25 pole axial cell check pass on every rung.** The
  mesher's grid lines inside the device window match the shipped case line for line on all five
  rungs, the pole axial cell count stays 25, and a tampered window line or changed cell count
  raises.
  -- enforced-by: tests/test_team20_box_family.py::test_mesh_identity_guard_and_near_window_helpers
- **The writer and CLI build refuse the example path and example directory and leave the shipped
  example bytes unchanged.**
  -- enforced-by: tests/test_team20_box_family.py::test_write_rung_and_cli_build
- **The pre-declared family decision rule is implemented and tested at its boundaries.** Force
  spread below 2 % with field spread below 0.5 % returns ruled out; 2 % to 5 % returns Partial;
  5 % or more returns live contributor; force below 2 % with field 0.5 % or more returns no rule.
  -- enforced-by: tests/test_team20_box_family.py::test_spread_arithmetic_and_family_verdict
- **The 5 % force-gate arithmetic is implemented and tested at 54.4 N and 77.2215 N.**
  -- enforced-by: tests/test_team20_box_family.py::test_gate_arithmetic
- **One record carries the rung mesh, field, nodal force, Maxwell force with per-face
  contributions and energy totals, and the record block prints them or n/a.**
  -- enforced-by: tests/test_team20_box_family.py::test_format_record_block
- **The analyser prints the family table, gate table, face table, B0 reproduction check, spread
  arithmetic, verdict and growth direction from saved records without Docker, including
  missing-field n/a handling.**
  -- enforced-by: tests/test_team20_box_family.py::test_analyse_family_sections_and_missing_optional_fields
- **The runner validates the rung geometry, diff guard, containment and near-mesh guard before
  Docker and refuses to solve unless `MAGWAVE_TEAM20_SOLVE=1` is set.**
  -- enforced-by: tests/test_team20_box_family.py::test_run_guards_without_docker
- **The force gate stays open and the strict `xfail` stays with it.** The 5 % force gate, 54.4 N
  reference and strict `xfail` are unchanged.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Round 12 measures the shrink-arm spread at 25.3194 % force and 18.1680 % field and returns
  "Truncation is a live contributor".** B0, B1 and B2 read -77.221452, -59.802762 and -79.354737 N
  on the Maxwell `pole_force_box` and -1.744407, -1.435968 and -1.752891 T on `pole_exact_bz`;
  the sequence is non-monotone and the B1 and B2 pole fields sit 17.94 % and 0.17 % from -1.75 T.
  -- prose-only: measured on the pinned image in the round-12 solves; records and verdict are reported, not asserted in CI
- **B0 reproduces the recorded shipped baseline on every checked quantity.** 68 850 hexes,
  74 060 nodes, 25 pole axial cells, 7 iterations at residual 4.783e-06, `pole_exact_bz`
  -1.744407 T, 9x5 -1.744406 T, 17x9 -1.744575 T, nodal `Fz` -90.781160 N, `U` 4.881562 J, `W'`
  6.250035 J and Maxwell -77.2214517 N; the side faces are recorded to two decimals and the
  comparator uses the recorded precision without changing the baseline numbers.
  -- prose-only: measured B0 reproduction check on the pinned image, reported and not asserted in CI
- **G1 solves and moves the force toward 54.4 N while G2 hits a nonlinear convergence ceiling.**
  G1 reads -73.341392 N (3.880060 N smaller in magnitude than B0, closes) and -1.733201 T;
  G2 at 79 524 hexes and 85 248 nodes exits with code 1 at both the 40- and 120-iteration caps
  with relative change oscillating around 3.7e-05 to 5.8e-05.
  -- prose-only: measured growth-arm outcome on the pinned image, not asserted in CI
- **The field-gate reading is recorded across the family and the gate is unchanged.** Signed
  error of `pole_exact_bz` vs -1.75 T reads +0.32 % (B0), +17.94 % (B1), -0.17 % (B2) and
  +0.96 % (G1); no round 2 to 11 number is re-baselined.
  -- prose-only: measured field-gate reading across round 12, reported and not re-baselined in CI
- **The force gate is unchanged and no rung enters the 5 % band.** abs(Fz) reads 77.221452,
  59.802762, 79.354737 and 73.341392 N, 41.95 %, 9.93 %, 45.87 % and 34.82 % above 54.4 N; the
  strict `xfail` stays.
  -- prose-only: measured force-gate reading across round 12, reported and not asserted in CI
- **Round 12 is the TEAM 20 open-boundary measurement ADR 0017's deferral required, and ADR 0018
  is not edited.** ADR 0017 stated the sphere deferral does not transfer to TEAM 20; round 12
  measures the TEAM 20 box-size dependence and records it, without testing or justifying an
  asymptotic BC, and cites ADR 0018's coarse-mesh segfault ceiling in place of editing its
  pinned text.
  -- prose-only: cross-ADR reference and scope statement, not a constraint the tree can enforce
- **No solver retune, image change, mesh policy change or further solve is proposed; the
  hypothesis lives in this ADR.** Truncation is recorded as one common-mode contributor, not the
  whole offset, and the next lever is a converged open boundary or asymptotic BC.
  -- prose-only: closing disposition and hypothesis, not a constraint the tree can enforce

Round-12 commands (each run from the repository root; the solves are env-gated):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py build --tag B0
env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py build --tag B1
env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py build --tag B2
env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py build --tag G1
env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py build --tag G2
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py run --tag B0 --case build/team20-round12/team20-field-3000at-b0.json --out build/team20-round12/boxfamily.json --max-iterations 40
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py run --tag B1 --case build/team20-round12/team20-field-3000at-b1.json --out build/team20-round12/boxfamily.json --max-iterations 40
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py run --tag B2 --case build/team20-round12/team20-field-3000at-b2.json --out build/team20-round12/boxfamily.json --max-iterations 40
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py run --tag G1 --case build/team20-round12/team20-field-3000at-g1.json --out build/team20-round12/boxfamily.json --max-iterations 40
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py run --tag G2 --case build/team20-round12/team20-field-3000at-g2.json --out build/team20-round12/boxfamily.json --max-iterations 40
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py run --tag G2 --case build/team20-round12/team20-field-3000at-g2.json --out build/team20-round12/boxfamily.json --max-iterations 120
env -u PYTHONPATH .venv/bin/python tools/team20_box_family.py analyse --records build/team20-round12/boxfamily.json
```

G2 produced no record on either attempt; the record file holds B0, B1, B2 and G1. The solves use
3000 AT, tolerance 1e-5, the 40-iteration cap except the documented G2 120-iteration retry, and
the unchanged pinned image.

## Round 13: the dipole-matched asymptotic outer boundary and the gauge-dependence of the shipped TEAM 20 baseline

Measured 2026-12-27 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
clearance policy unchanged, with `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, the device geometry, the shipped Dirichlet outer boundary,
the 4.5 % field gate and the 5 % force gate unchanged. Records are in `build/team20-round13/`
(gitignored) and were produced by `tools/team20_open_boundary.py`. ADR 0017 defines the magnetised
sphere truncation measurement cited in Stage 1 and ADR 0018 defines the TEAM 20 multi-body assembly
path; neither pinned text is edited. `docs/ROADMAP.md` is left for a later docs PR.

### Stage 0: the pinned image probe

The pinned image's `/usr/share/elmersolver/lib/SOLVER.KEYWORDS` contains generic boundary keywords
at lines 61 (`Electric Infinity BC`), 74 (`Infinity BC`), 354 (`Robin Coefficient`), 1550 and 1551
(`electric robin coefficient` and `electric robin coefficient im`), 1772
(`infinity bc temperature`), 1918 (`farfield potential`) and 1954 (`electric infinity bc`). None
belongs to the 3D `MagnetoDynamics` `WhitneyAVSolver`: `strings` on `MagnetoDynamics.so` returns no
infinity, Robin, asymptotic or far-field keyword, while `MagnetoDynamics2D.so` carries `Infinity BC`
and `localmatrixinfinitybc`. The 3D solver has no native open-boundary, far-field or Robin keyword
in this image.

The inhomogeneous outer vector potential was driven by MATC coordinate expressions:
`AV {e} 1/2/3 = Variable Coordinate 1, Coordinate 2, Coordinate 3` with `Real MATC "..."` using
`tx(0)=x`, `tx(1)=y`, `tx(2)=z`. Elmer 9.0 parsed the block under both gauges and logged
`EnforceDirichletConditions: Dirichlet conditions enforced for dofs: 20340` on the B0 mesh. The
tree gauge logged `WhitneyAVSolver: Volume tree edges: 74059 of total: 216844`; the Lagrange gauge
logged `WhitneyAVSolver: Utilizing Lagrange multipliers for gauge condition in steady state
computation` and `Lagrange Gauge penalization coefficient 1.0000000000000000`.

A uniform 0.01 T probe (`A = (-0.5 B0 y, 0.5 B0 x, 0)`, synthetic coil-only assembly) separated the
two gauges at equal linear settings:

| element size (m) | nodes | tree Bz centre (T) | tree error | Lagrange Bz centre (T) | Lagrange error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.025 | 343 | 0.00887191 | -11.28 % | 0.0100000000 | +6.5e-12 |
| 0.0125 | 2 197 | 0.00969472 | -3.05 % | 0.0100000000 | +2.2e-12 |
| 0.00625 | 9 261 | 0.00925919 | -7.41 % | 0.0100000000 | -6.2e-13 |

The tree gauge accepts the MATC block but does not honour it: Elmer's tree gauge zeroes tree-edge
degrees of freedom at each assembly (`SetDOFToValue(Solver,i,0._dp)` for `TreeEdges` in
`WhitneyAVSolver.F90`), so inhomogeneous boundary values on tree edges are lost. The Lagrange gauge
with `Use Piola Transform = Logical False` honours the boundary values to machine precision at all
three resolutions. Two further trials were not usable on the full 68 850-hex mesh:
`Use Piola Transform = Logical True` with the Lagrange gauge and direct MUMPS reached 16.3 GB
resident memory and was still in its first linear factorization after more than five minutes
(killed), and `Fix Input Current Density = Logical True` with the Lagrange gauge was still
oscillating at nonlinear iteration 8 with relative change 7.52e-5 against the 1e-5 tolerance (killed)
after logging `JfixPotentialSolver: Norm for Jfix computation: 3.950E+07`.

The Lagrange gauge with `Use Piola Transform = Logical False` and the shipped Dirichlet wall does
not reproduce the shipped tree-gauge baseline on the B0 mesh: it gives `pole_exact_bz` -1.975015 T
(tree -1.744407 T), Maxwell `pole_force_box` Fz -106.048451 N (tree -77.221452 N), `U` 0.885504 J
(tree 4.881562 J) and `W'` 4.603285 J (tree 6.250035 J), in 2 nonlinear iterations at residual
7.80e-7. The reason is visible in the solution's own fields: the four shipped coil boxes set a
piecewise-constant current density whose normal component is discontinuous across the shared corner
faces, so the coil current is not divergence-free, and the shipped deck sets
`Fix Input Current Density = Logical false`. On the B0 mesh the tree-gauge solution breaks
180-degree rotational symmetry about z: over 67 620 paired nodes the mean `abs(Bx + Bx_mirrored)` is
0.045196 T with maximum 2.6367 T, the steel-node mean B is (0.104336, -0.000376, -0.108175) T, and
the solution's own moment gives `m_x` 28.0266 A m^2. The Lagrange-gauge Dirichlet solution is
symmetric to 1.4e-4 T maximum (mean 5.2e-7 T) and gives `m_x` 1.2e-6 A m^2.

### Stage 1: magnetised sphere validation

The B2 sphere case (ADR 0017, `tests/test_elmer_open_boundary.py`, `mu_r = 1.0`, `R = 0.01 m`,
`Mp = 3.2e5 A/m`, 5R box, 49 probes) was solved with the shipped deck and with the analytic dipole
`A(r) = mu0/(4 pi) (m x r)/|r|^3`, `m = (4/3) pi R^3 Mp` along z. Both runs use the same 15 187 node,
14 688 element nested mesh and the Piola plus Lagrange sphere deck.

| mode | box | probes | 49-probe rel L2 | L2^2 | 42-probe exterior rel L2 | reduction vs Dirichlet |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dirichlet | 5R | 49 | 1.3758 % | 1.8929e-04 | 6.0632 % | n/a |
| dipole-matched | 5R | 49 | 0.2719 % | 7.3903e-06 | 1.2777 % | 5.06x |

The dipole-matched 5R error is below the 0.2993 % success threshold (10R Dirichlet level) and above
the 0.2703 % strong threshold (20R Dirichlet level) by 0.0016 percentage points (0.574 %). Stage 1
validates the mechanism on the sphere only; no gate moves.

### Stage 2: TEAM 20 fixed-point history

The fixed point starts from the shipped tree-gauge Dirichlet solve at iteration 0 and uses the
Lagrange gauge with `Use Piola Transform = Logical False` for every dipole boundary iteration. The
moment is `m = 0.5 * integral(r x J_free) dV + integral(M) dV` with `M = B/mu0 - H` from the VTU's
own `magnetic flux density` and `magnetic field strength` nodal vectors. The free-current term is
exact `0.5 V (c x J)` over the four coil boxes, (0, 0, -9.747000) A m^2, cross-checked against
tensor-grid cell quadrature to relative delta 5.36e-14. The steel term integrates over 7 472
tensor-grid cells inside the pole and yoke boxes (steel volume 3.08350e-4 m^3) by trilinear midpoint
sampling and a 2x2x2 sub-cell refinement; the largest quadrature relative delta across all records
is 5.59e-14. Every record carries the per-face Maxwell contributions, nodal force, `U` and `W'`.

| tag | iteration | gauge | boundary | m_x | m_y | m_z (A m^2) | abs(dm)/abs(m) | Fz (N) | dFz (N) | nl iterations | residual | wall (s) | pole_exact_bz (T) | pole 9x5 (T) | pole 17x9 (T) | yoke_mean_Bz (T) | nodal Fz (N) | U (J) | W' (J) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0 | tree | dirichlet | +28.0266 | -0.0196 | -10.8360 | n/a | -77.221452 | n/a | 7 | 4.783e-06 | 162.57 | -1.744407 | -1.744406 | -1.744575 | +0.376457 | -90.781160 | 4.881562 | 6.250035 |
| B0 | 1 | lagrange | dipole-matc | +0.5736 | -0.0001 | -15.0377 | 1.846e+00 | -106.063668 | -28.842216 | 2 | 1.122e-07 | 181.85 | -1.975035 | -1.975044 | -1.975230 | +0.331848 | -132.848400 | 0.886047 | 4.588918 |
| B0 | 2 | lagrange | dipole-matc | +0.0117 | -0.0000 | -15.1599 | 3.793e-02 | -106.070746 | -0.007077 | 2 | 5.376e-07 | 183.11 | -1.975043 | -1.975052 | -1.975238 | +0.330966 | -132.867500 | 0.883738 | 4.581575 |
| B2 | 0 | tree | dirichlet | -20.1846 | -0.0021 | -8.1448 | n/a | -79.354737 | n/a | 26 | 8.444e-06 | 482.46 | -1.752891 | -1.752891 | -1.753060 | +0.213114 | -93.654270 | 3.674283 | 4.665161 |
| B2 | 1 | lagrange | dipole-matc | -1.4439 | -0.0000 | -13.1528 | 1.466e+00 | -105.934941 | -26.580204 | 2 | 6.419e-07 | 131.23 | -1.974931 | -1.974931 | -1.975126 | +0.348770 | -132.555800 | 0.901319 | 4.744923 |
| B2 | 2 | lagrange | dipole-matc | -0.1033 | -0.0000 | -13.6251 | 1.043e-01 | -105.962456 | -0.027515 | 2 | 2.487e-07 | 130.16 | -1.974963 | -1.974972 | -1.975158 | +0.343664 | -132.633800 | 0.894674 | 4.707730 |
| B2 | 3 | lagrange | dipole-matc | -0.0074 | -0.0000 | -13.6699 | 7.741e-03 | -105.965176 | -0.002720 | 2 | 3.090e-07 | 130.77 | -1.974967 | -1.974976 | -1.975161 | +0.343196 | -132.637900 | 0.894365 | 4.704347 |

B0 stopped at iteration 2 with `converged_outer=True` and `stop_reason=force` (force change 0.007077 N
below 0.01 N; `abs(dm)/abs(m)` 3.793e-02). B2 stopped at iteration 3 with `converged_outer=True` and
`stop_reason=force` (force change 0.002720 N; `abs(dm)/abs(m)` 7.741e-03). Iteration 0 reproduces
the round-12 baselines exactly: B0 at 68 850 hexes, 74 060 nodes, 7 iterations and residual
4.783e-06 gives -77.221452 N and -1.744407 T; B2 at 59 168 hexes, 63 888 nodes, 26 iterations and
residual 8.444e-06 gives -79.354737 N and -1.752891 T. Iteration 1 carries the tree-to-Lagrange gauge
change; its `dFz` (-28.842216 N at B0, -26.580204 N at B2) is dominated by that gauge shift, not by
the dipole boundary. The moment's tree-gauge `m_x` (28.0266 A m^2 at B0, -20.1846 A m^2 at B2)
contracts under the Lagrange gauge: B0 0.5736 then 0.0117 A m^2; B2 -1.4439, -0.1033 then -0.0074
A m^2. At the final records the free-current moment is (0, 0, -9.747000) A m^2 and the steel moment
is (0.011732, -1.6e-7, -5.412933) A m^2 at B0 and (-0.007379, -8.2e-7, -3.922912) A m^2 at B2.

Maxwell `pole_force_box` per-face contributions at the last recorded iteration (newtons):

| face | B0 | B2 |
| --- | ---: | ---: |
| z_min | -113.318101 | -113.082963 |
| z_max | +2.328475 | +2.271923 |
| x_min | +1.966243 | +1.952801 |
| x_max | +1.966463 | +1.952663 |
| y_min | +0.493087 | +0.470200 |
| y_max | +0.493087 | +0.470201 |
| total | -106.070746 | -105.965176 |

### Box spread arithmetic and the pre-declared verdict

The decision rule was declared before the runs: the asymptotic boundary works on TEAM 20 if the ABC
box-size spread between B0 (`h = 0.25 m`) and B2 (`h = 0.16 m`) is at most 2 % in force and at most
0.5 % in pole field, with the round-12 Dirichlet reference spread 25.3194 % force and 18.1680 %
field; partial if the fixed point converges but the spread exceeds either; not established if the
fixed point does not converge or the image cannot impose inhomogeneous AV. Force series on the
Maxwell `pole_force_box`: B0 -106.070746 N, B2 -105.965176 N; max -105.965176 N, min -106.070746 N,
spread 0.105570 N, denominator 106.070746 N, spread 0.0995 %. Field series on `pole_exact_bz`: B0
-1.975043 T, B2 -1.974967 T; max -1.974967 T, min -1.975043 T, spread 0.000076 T, denominator
1.975043 T, spread 0.0039 %. The literal pre-declared rule fires: verdict **The asymptotic boundary
works on TEAM 20**. Gate table against 54.4 N and the 5 % band [51.68, 57.12] N:

| tag | abs(Fz) (N) | signed error vs 54.4 N | within 5 % gate |
| --- | ---: | ---: | --- |
| B0 | 106.070746 | +94.98 % | False |
| B2 | 105.965176 | +94.79 % | False |

The spread collapse is not attributable to the dipole boundary alone. The Lagrange-gauge Dirichlet
spread measured separately on the same two meshes is 0.1495 % force (B0 -106.048451 N, B2
-105.889948 N) and 0.0069 % field (B0 -1.9750145 T, B2 -1.9748787 T). The gauge change alone moves
the B0 force by 37.33 % and the pole field by 13.22 % relative to the shipped tree baseline. The
dipole boundary itself moves the converged force by -0.022295 N at B0 and -0.075228 N at B2, and the
pole field by -2.8483e-5 T and -8.8269e-5 T. The ABC reduces the Lagrange-gauge spread from 0.1495 %
to 0.0995 % force (33.4 % relative) and from 0.0069 % to 0.0039 % field (44.0 % relative). Both fixed
points stopped on the force-change criterion (0.007077 N at B0, 0.002720 N at B2), not the moment
criterion (`abs(dm)/abs(m)` 3.793e-02 and 7.741e-03). On the B0 outer boundary the dipole field for
the converged moment has mean magnitude 1.0783e-4 T against the measured boundary field 2.9266e-4 T
(ratio 0.3684) and relative L2 residual 0.9699; the next multipole term was not implemented in this
round, so dipole-only was used and the boundary residual remains large.

### What this settles for the force gate

The literal pre-declared rule fires "The asymptotic boundary works on TEAM 20" on the ABC box
spread (0.0995 % force, 0.0039 % field, against the round-12 tree Dirichlet 25.3194 % / 18.1680 %),
but the collapse is confounded with the tree-to-Lagrange gauge change and the converged force is
106.070746 N, 94.98 % above 54.4 N and outside the 5 % band. The force gate therefore stays open and
the strict `xfail` stays with it. The shipped tree-gauge baseline is not 180-degree rotationally
symmetric because the shipped coil current is not divergence-free at its box-corner interfaces
while the deck sets `Fix Input Current Density = Logical false`; that is a candidate common-mode
contributor to the box and gauge sensitivity, recorded here as a hypothesis only. No solver
retune, image change, mesh policy change, current-model change, gate move or round 2 to 12
re-baseline is made; `examples/team20-field-3000at.json`, `src/magwave/engines/elmer/force.py`,
the mesher default path, the device geometry, both gates, the strict `xfail`, ADR 0017, ADR 0018
and all recorded numbers are unchanged.

- **The dipole vector potential and sphere moment are implemented and pinned on the analytic values.**
  `dipole_A` uses `mu0/(4 pi) (m x r)/|r|^3`, agrees with `sphere_magnet_A` and reproduces the
  sphere moment `4 pi R^3 Mp/(mu_r+2)`.
  -- enforced-by: tests/test_team20_open_boundary.py::test_dipole_A_and_sphere_moment
- **The outer boundary block is the shipped Dirichlet block at zero moment and a MATC dipole block
  that switches the deck to the Lagrange gauge at non-zero moment, with the shipped deck defaults
  untouched.** Tree gauge at non-zero moment is refused at the Stage 0 finding.
  -- enforced-by: tests/test_team20_open_boundary.py::test_dipole_boundary_block_and_sif_transforms
- **The steel moment integrator sums trilinear `M = B/mu0 - H` over tensor-grid cells inside the
  steel boxes with a 2x2x2 refinement check.** Constant and linear synthetic fields and partial box
  selection are pinned.
  -- enforced-by: tests/test_team20_open_boundary.py::test_steel_moment_constant_linear_and_partial
- **The free-current moment is the exact `0.5 V (c x J)` box sum, cross-checked against tensor-grid
  cell quadrature, and the total moment is the sum of the coil and steel terms.**
  -- enforced-by: tests/test_team20_open_boundary.py::test_coil_moment_quadrature_and_dipole_moment
- **The fixed-point convergence check stops on `abs(dm)/abs(m) < 1e-3` or force change `< 0.01 N`
  at the exact boundaries.** `check_convergence` returns none, moment, force or both from the last
  two history records.
  -- enforced-by: tests/test_team20_open_boundary.py::test_outer_step_and_check_convergence
- **The pre-declared box-spread decision rule and the sphere success/strong thresholds are
  implemented and tested at their inclusive boundaries.** Force spread at most 2 % and field spread
  at most 0.5 % return `The asymptotic boundary works on TEAM 20`; either exceeded returns `Partial`;
  a non-converged outer history returns the not-established text; sphere 0.2993 % and 0.2703 %
  boundaries are pinned.
  -- enforced-by: tests/test_team20_open_boundary.py::test_spread_abc_verdict_and_sphere_verdict
- **The record block and the offline analyser print the sphere table, the per-tag fixed-point
  history, the last-iteration face table, the spread arithmetic, the gate table and the verdict,
  with n/a for missing optional fields and `box spread: not run` when B0 or B2 is absent.**
  -- enforced-by: tests/test_team20_open_boundary.py::test_format_record_block_and_analyse
- **The CLI help paths and the analyse error paths (`ERROR:` stderr, exit 1) are pinned.**
  -- enforced-by: tests/test_team20_open_boundary.py::test_cli_help_and_analyse
- **The runner validates the case, diff path, outer box, containment and near-mesh identity before
  Docker and refuses to solve unless `MAGWAVE_TEAM20_SOLVE=1` is set; the build writer refuses the
  shipped example and its directory.** The example bytes stay unchanged and no record file is
  created on a refused or gated run.
  -- enforced-by: tests/test_team20_open_boundary.py::test_guards_without_docker
- **The shipped example and the deck defaults stay byte-identical and tree-gauge Dirichlet after the
  tool runs.** `examples/team20-field-3000at.json` keeps its bytes and `assembly_sif` still emits
  `AV {e} 1 = Real 0.0` and `Use Tree Gauge = Logical True`.
  -- enforced-by: tests/test_team20_open_boundary.py::test_shipped_example_and_deck_defaults_unchanged
- **The force gate stays open and the strict `xfail` stays with it.** The 5 % force gate, 54.4 N
  reference and strict `xfail` are unchanged.
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Stage 0 finds no native 3D open-boundary keyword and separates the two gauges.** The tree gauge
  accepts MATC but zeroes tree-edge DOFs (uniform 0.01 T centre error -11.28 %, -3.05 %, -7.41 % at
  343, 2 197 and 9 261 nodes); the Lagrange gauge with `Use Piola Transform = Logical False` honours
  the boundary to machine precision; Piola plus Lagrange direct MUMPS reached 16.3 GB and did not
  finish the first factorization; `Fix Input Current Density = Logical True` was still oscillating
  at iteration 8 with relative change 7.52e-5.
  -- prose-only: measured probe on the pinned image; logs and numbers are reported, not asserted in CI
- **The magnetised sphere 5R Dirichlet versus dipole-matched table is recorded.** Dirichlet 1.3758 %
  and dipole-matched 0.2719 % 49-probe relative L2, a 5.06x reduction: success at the 0.2993 % 10R
  level, 0.0016 percentage points above the 0.2703 % strong level.
  -- prose-only: measured 5R sphere solves on the pinned image; reported, not asserted in CI
- **The TEAM 20 fixed-point history is recorded per outer iteration for B0 and B2.** B0 stops at
  iteration 2 (force change 0.007077 N, `abs(dm)/abs(m)` 3.793e-02) and B2 at iteration 3 (0.002720
  N, 7.741e-03); both stop on the force criterion. Iteration 0 reproduces the round-12 baselines
  exactly; iteration 1 carries the tree-to-Lagrange gauge change.
  -- prose-only: measured TEAM 20 solves on the pinned image; reported, not asserted in CI
- **The shipped tree-gauge baseline is not 180-degree rotationally symmetric and its own moment has
  `m_x` 28.0266 A m^2 (B0) and -20.1846 A m^2 (B2).** The tree-gauge solution has mean paired-node
  `abs(Bx + Bx_mirrored)` 0.045196 T and steel-node mean B (0.104336, -0.000376, -0.108175) T; the
  Lagrange-gauge Dirichlet solution is symmetric to 1.4e-4 T maximum and has `m_x` 1.2e-6 A m^2.
  The shipped coil current density is not divergence-free at the coil-box corner interfaces and the
  deck sets `Fix Input Current Density = Logical false`.
  -- prose-only: measured field symmetry and moment diagnostics on the shipped B0 mesh; reported, not asserted in CI
- **The box spread arithmetic and the literal pre-declared verdict are recorded with the gauge
  caveat.** ABC spread is 0.0995 % force and 0.0039 % field, so the rule fires `The asymptotic
  boundary works on TEAM 20`; the Lagrange-gauge Dirichlet spread alone is 0.1495 % / 0.0069 %, the
  gauge shift moves the B0 force by 37.33 %, and the dipole boundary moves it only -0.022295 N at B0
  and -0.075228 N at B2.
  -- prose-only: measured spread arithmetic from the round-13 records; reported, not asserted in CI
- **The dipole-only outer boundary leaves a large residual and no higher multipole was implemented.**
  On the B0 outer boundary the dipole field has mean magnitude 1.0783e-4 T against the measured
  boundary field 2.9266e-4 T (ratio 0.3684) and relative L2 residual 0.9699; dipole-only was used.
  -- prose-only: measured boundary residual on the B0 solution; reported, not asserted in CI
- **The force gate is unchanged and the converged force lands 94.98 % above 54.4 N.** B0 reads
  106.070746 N (+94.98 %) and B2 105.965176 N (+94.79 %), both outside the 5 % band [51.68, 57.12] N;
  no round 2 to 12 number is re-baselined, both gates and the strict `xfail` stay, ADR 0017 and ADR
  0018 stay untouched, ROADMAP is left to a later docs PR, and the hypothesis lives only in this ADR.
  -- prose-only: measured force-gate reading and closing disposition; reported, not asserted in CI

Round-13 commands (each run from the repository root; the solves are env-gated):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_open_boundary.py build --tag B0 --out build/team20-round13/team20-field-3000at-b0.json
env -u PYTHONPATH .venv/bin/python tools/team20_open_boundary.py build --tag B2 --out build/team20-round13/team20-field-3000at-b2.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_open_boundary.py sphere --out build/team20-round13/openboundary.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_open_boundary.py iterate --tag B0 --case build/team20-round13/team20-field-3000at-b0.json --out build/team20-round13/openboundary.json --max-outer 6 --rel-tol 1e-3 --force-tol 0.01 --max-iterations 40
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_open_boundary.py iterate --tag B2 --case build/team20-round13/team20-field-3000at-b2.json --out build/team20-round13/openboundary.json --max-outer 6 --rel-tol 1e-3 --force-tol 0.01 --max-iterations 40
env -u PYTHONPATH .venv/bin/python tools/team20_open_boundary.py analyse --records build/team20-round13/openboundary.json
```

All solves use the unchanged pinned image, 3000 AT, tolerance 1e-5 and the 40-iteration cap.

## Round 14: the coil current model: divergence-free current restores symmetry and removes the gauge sensitivity, the force lands at 82.6 N

Measured 2026-12-27 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
40-iteration cap, clearance policy unchanged, with `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, the device geometry, the shipped Dirichlet outer boundary,
the 4.5 % field gate and the 5 % force gate unchanged. Records, run logs and the Stage 0 probe log
are in `build/team20-round14/` (gitignored) and were produced by `tools/team20_coil_current.py`.
ADR 0017 defines the magnetised sphere measurement and ADR 0018 the TEAM 20 assembly path; neither
pinned text is edited. `docs/ROADMAP.md` is left for a later docs PR.

### Stage 0: the pinned image probe

The shipped coil current is four piecewise-constant boxes with J0 = 1 725 327.812284334 A/m^2.
Each box has zero net outward flux, but there are 8 normal-flux jump sheets of 3000.0 A each:
4 internal arm-junction faces at y = +/-0.0195 m (0.018 m wide) and 4 outer corner faces at
x = +/-0.0375 m (0.018 m wide). The signed sum is zero and the total absolute face-normal jump is
24 000.0 A. The per-arm mid-arm cross-section integral of the shipped J is 3000.00 A on every arm
(top +3000.0, bottom -3000.0, right -3000.0, left +3000.0; planes x = +0.0013888889 m and
y = 0.0 m, the interior grid faces nearest the axis); the arm-cut value is exactly 3000 AT and the
failure is loop closure at the corners. On the shipped B0 tensor grid (45 x 34 x 45 cells = 68 850
hexes, 46 x 35 x 46 = 74 060 nodes) the cell-face-flux divergence of the shipped J has maximum
abs(div J) 862 663 906.1421664 A/m^3, volume-weighted L1 source sum |div J| V = 21 600.0 A,
signed net 1.14e-13 A, maximum |div J| V per cell 12.0 A and face-jump L1 24 000.0 A. Coil volume
is 3.964464e-4 m^3 over 9 750 cells.

Mechanism (a), `Fix Input Current Density = Logical true` in `WhitneyAVSolver`
(`SOLVER.KEYWORDS` line 1108): the toggle runs in both gauges on the shipped B0 mesh. Elmer logs
`JfixPotentialSolver: Computing fixing potential for given current density`, `JfixBCs: Maximum
source term on boundaries: 0.000E+00`, `WARNING:: JfixPotentialSolver: No Dirichlet conditions used
to define Jfix level!`, `JfixPotentialSolver: Solving for Jfix`, `JfixPotentialSolver: Norm for Jfix
computation: 3.950E+07` and `WhitneyAVSolver: Adding the fixing potential to the r.h.s. of AV
equation`. The Jfix potential is solved once per run and saved as PointData `jfix`; the corrected
source current is `J_fixed = J_input - grad(jfix)`. The nonlinear loop does NOT reach 1e-5 within
the 40-iteration cap in either gauge and both runs exit 1 with no VTU:
tree gauge last logged `ComputeChange: NS (ITER=39) (NRM,RELC): ( 0.55068901E-05 0.97328931E-02 )
:: mgdyn`, iterations 13 to 39 RELC range 6.4537e-3 to 2.2627e-2 (wall 1121.6 s); Lagrange gauge
last logged `ComputeChange: NS (ITER=39) (NRM,RELC): ( 0.43332883E-04 0.78657943E-04 ) :: mgdyn`,
iterations 13 to 39 RELC range 6.6041e-05 to 8.2910e-05, with iteration 8 RELC 7.5211452e-05
reproducing round 13's 7.52e-5 (wall 3548.8 s). Both gauges sit in flat oscillating bands at the
cap, so no 120-iteration diagnostic was run; the ceiling at tolerance 1e-5 is recorded and
mechanism (a) is not used for Stage 1. A coarse 19 x 19 x 22 linear coil-only probe reconstructed
`J_fixed` with a mid-arm cut of 2947.13 A (-1.77 %) and L1 source 13 417.6 A against 20 000.0 A
shipped on the same coarse grid, with `J_fixed` nonzero in all cells because the correction spreads
into air; that probe is context only.

Mechanism (b), `CoilSolver` (`CoilSolver.so`; `SOLVER.KEYWORDS` has `coil closed` line 1671,
`coil normal` 1680, `desired coil current` 1630, `calculate coil current` 1792, `use elemental
coilcurrent` 1912): the four coil boxes are merged into one closed coil body `coil` with the same
four boxes, element_size [0.004, 0.004, 0.004], volume 3.964464e-4 m^3 and 9 750 cells; the tensor
grid is unchanged (B0 68 850 hexes / 74 060 nodes; B2 59 168 / 63 888). The exact Solver 4 block is:

```
Solver 4
  Exec Solver = Before Simulation
  Equation = "coil"
  Procedure = "CoilSolver" "CoilSolver"
  Desired Coil Current = Real 3000.0
  Coil Closed = Logical True
  Coil Normal(3) = Real 0.0 0.0 1.0
  Normalize Coil Current = Logical False
  Calculate Coil Current = Logical True
  Calculate Elemental Fields = Logical True
  Fix Input Current Density = Logical False
  Use Unity Conductivity = Logical True
  Linear System Solver = direct
  Linear System Direct Method = mumps
End
```

The coil body uses `Equation = 2` (Active Solvers(4) = 1 2 3 4); its Body Force line and block are
removed; Solver 1 keeps `Fix Input Current Density = Logical false` and gains `Use Elemental
CoilCurrent = Logical True`. `Coil Normal(3)` needs the dimension suffix (plain `Coil Normal =
Real 0.0 0.0 1.0` is rejected with "Mismatch of declared and given dimension"); omitting it makes
CoilSolver fit the axis by maximum inertia and pick a horizontal axis for this square annulus.
`Normalize Coil Current = Logical True` rescales |J| to the volume average and lands the mid-arm
cut at 2742.9 A, so it is False; `Use Unity Conductivity = Logical True` is required because
Material 1 has Electric Conductivity 0.0 (otherwise MUMPS fails with INFO(1) = -9 and "CoilSolver:
Crappy potentials, cannot continue!"); `Calculate Elemental Fields = Logical True` is required or
WhitneyAVSolver stops with "Elemental current requested but not found:CoilCurrent e". On the shipped
B0 mesh the solver logs `CoilSolver: Assuming that all coils are closed!`, `CoilSolver: Coil
volume:  3.9645E-04`, `CoilSolver: Choosing narrow fixing nodes for set: 1`, `... set: 2`,
`CoilSolver: Set1 : 156 +nodes and 156 -nodes`, `CoilSolver: Set2 : 156 +nodes and 156 -nodes`,
`CoilSolver: Computing the dummy potential field`, `CoilSolver: Discrepancy of start and end coil
currents:   7.1873E-13`, `CoilSolver: Initial coil current for coil 1:  9.0534E-03`, `CoilSolver:
Coil potential multiplier:  3.3137E+05`, `CoilSolver: Computing current densities`, `CoilSolver:
Minimum current components:  -3.5167E+06 -2.9996E+06 -1.1337E-07`, `CoilSolver: Maximum current
components:   3.5167E+06  2.9996E+06  1.1547E-07`, `CoilSolver: All done`, `WhitneyAVSolver: Using
precomputed field for current density: CoilCurrent e`, and converges in 8 nonlinear iterations to
`ComputeChange: NS (ITER=8) (NRM,RELC): ( 0.51208481E-05 0.83644962E-05 ) :: mgdyn` (final RELC
8.3644962e-06, wall 195.9 s in the tool record). This CoilSolver variant is the Stage 1 mechanism.

Proof of the fixed current on the shipped B0 mesh (VTU CellData `coilcurrent e`, 9 750 nonzero
cells): the cell-face-flux divergence has maximum 243 572 171.85683763 A/m^3, volume-weighted L1
source sum 6 409.049588695969 A, signed net 3.375e-14 A, maximum cell flux 7.905768125260474 A and
face-jump L1 37 727.11104466046 A; the coil-air interface has sum |J . n| A = 5 263.8959 A and
signed net outward flux 1.675e-11 A. The mid-arm cut currents are top +3000.0000000005243 A,
bottom -3000.000000000603 A, right -3000.00000000044 A and left +3000.0000000003924 A, loop
current 3000.00000000049 A (plane nets -7.8e-11 and -4.8e-11 A), so the 3000.00 AT loop current is
exact to 1e-12 relative and no excitation rescaling was applied. The CoilSolver current is
`J = -grad(phi)` of a nodal potential with natural zero-normal-flux boundary conditions: it is
divergence-free in the finite-element weak sense with zero net current through the coil boundary,
and the cell-face-flux divergence is zero only to mesh resolution (the residual above, L1 6 409 A
against 21 600 A shipped), not to round-off. The 8 x 3000 A jump sheets of the shipped J are gone
and the source L1 drops by a factor 3.37.

### Stage 1: divergence-free current on the shipped B0 mesh

Both gauges use the shipped Dirichlet outer wall, `Use Piola Transform = Logical False` and the
CoilSolver current. Per-face Maxwell `pole_force_box` values are in newtons.

| tag | gauge | nl iters | residual | wall (s) | Fz 9x5 (N) | Fz 17x9 (N) | pole_exact_bz (T) | pole 9x5 (T) | pole 17x9 (T) | yoke_mean_Bz (T) | nodal Fz (N) | U (J) | W' (J) | m_x (A m^2) | m_y (A m^2) | m_z (A m^2) | sym mean (T) | sym max (T) | paired nodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | tree | 8 | 8.364e-06 | 195.9 | -82.626307 | -80.138520 | -1.768218 | -1.768216 | -1.768388 | +0.397404 | -97.352400 | 0.475745 | 1.146884 | +0.002564 | +0.001914 | -3.095805 | 6.837264e-04 | 8.555051e-02 | 74 060 |
| B0 | lagrange | 7 | 3.783e-06 | 596.6 | -82.417779 | -79.954910 | -1.768113 | -1.768112 | -1.768283 | +0.397382 | -97.086500 | 0.475263 | 1.147218 | +2.2e-13 | +1.7e-15 | -3.095339 | 1.274903e-14 | 3.106126e-12 | 74 060 |

Maxwell `pole_force_box` per-face contributions at B0 (newtons):

| face | tree | lagrange |
| --- | ---: | ---: |
| z_min | -84.067825 | -83.846796 |
| z_max | +0.432992 | +0.434817 |
| x_min | +1.030027 | +1.026720 |
| x_max | +1.030070 | +1.026720 |
| y_min | -0.523899 | -0.529619 |
| y_max | -0.527672 | -0.529619 |
| total | -82.626307 | -82.417779 |

The symmetry diagnostic pairs all nodes under 180-degree rotation about z with the mirror map
(i, j, k) -> (nx-i, ny-j, k) and `residual = abs(Bx + Bx_mirrored)`. On the B0 tree solution the
mean over all 74 060 paired nodes is 6.837264e-04 T, the maximum 0.0855505 T; the round-13-style
|x| >= 5 mm subset has 67 620 nodes with mean 6.646069e-04 T. The Lagrange solution is symmetric to
1.27e-14 T mean and 3.106e-12 T maximum. Against the round-13 tree baseline mean 0.045196 T (max
2.6367 T, 67 620 nodes) the paired mean falls by a factor 68 and the maximum by 31. The tool
reproduces the baseline maximum 2.636736 T and the 67 620-node count on the shipped B0 baseline
with mean 0.041907 T (all nodes 0.042154 T); the round-13 mean is not re-baselined and the
threshold comparison is unchanged. Steel-node mean B falls from the round-13 baseline
(0.104336, -0.000376, -0.108175) T to (1.145e-05, 3.896e-05, -0.081456) T at tree (9 930 steel
nodes) and (1.607e-15, -1.469e-15, -0.081449) T at Lagrange. The solution's own moment has m_x
+0.002564 A m^2 at tree (round-13 baseline +28.0266) and 2.2e-13 A m^2 at Lagrange, with m_coil
(0, 0, -9.747) A m^2 and m_steel (0.0025638, 0.0019140, 6.651195) A m^2 at tree and (2.2e-13,
1.7e-15, 6.651661) A m^2 at Lagrange (steel volume 3.08350e-4 m^3, 7 472 cells, quadrature
relative delta <= 3.0e-14). The quadrature delta on the Maxwell force is 3.10 % at tree and
3.08 % at Lagrange.

### Decision-rule arithmetic and verdict

The rule was declared before the runs: the current model is the common-mode cause if the tree
symmetry mean is <= 1e-3 T and abs(m_x) <= 1 A m^2 and abs(Fz) is inside [51.68, 57.12] N with
pole_exact_bz inside [-1.82875, -1.67125] T; a live contributor if symmetry is restored (the same
two thresholds) but abs(Fz) stays outside the band, or the tree abs(Fz) moves at least 5 % of
77.221452 N (3.861 N) toward 54.4 N; not the cause if the asymmetry survives (mean >= 0.022598 T)
or the tree abs(Fz) moves less than 5 %. For the B0 tree record: symmetry mean 6.837264e-04 T
<= 1e-3 T and abs(m_x) 0.002564 A m^2 <= 1 A m^2, so symmetry is restored; abs(Fz) 82.626307 N is
outside the [51.68, 57.12] N band; pole_exact_bz -1.768218 T is inside the [-1.82875, -1.67125] T
band (1.04 % from -1.75 T). The tree abs(Fz) changed by +5.404855 N in magnitude (7.00 % of
77.221452 N), away from 54.4 N: the distance to 54.4 N grew from 22.821452 N to 28.226307 N, so the
toward-54.4 move is -5.404855 N and the 3.861 N toward criterion is not met. The literal rule fires
**A live contributor**: symmetry restored, force outside the band. The force lands at 82.626307 N
(9 x 5, +51.89 % above 54.4 N) and 80.138520 N (17 x 9, +47.31 %); B0 Lagrange reads 82.417779 N
(+51.50 %) and 79.954910 N (+46.98 %), so the divergence-free current moves the force 7.00 % away
from the shipped 77.221452 N baseline and not toward 54.4 N. The field move is 1.36 % from the
tree baseline (-1.744407 T to -1.768218 T) and lands inside the 4.5 % field gate.

### Gauge-sensitivity verdict

Tree versus Lagrange at B0: abs(Fz) relative difference 0.2524 % (threshold 5 %) and pole_exact_bz
relative difference 0.0059 % (threshold 0.5 %), both inside, so **Gauge sensitivity disappears**.
Round 13 measured a 37.33 % tree-to-Lagrange force shift and 13.22 % pole-field shift on the same
shipped current; with the CoilSolver current the two gauges agree to 0.25 % in force and 0.006 % in
field. At B2 the same comparison reads 0.3855 % force and 0.0085 % field, also inside.

### Stage 2: B2 box

The B2 rung (h = 0.16 m, 43 x 32 x 43 = 59 168 hexes, 63 888 nodes, same 9 750 coil cells) was run
with the same CoilSolver variant in both gauges.

| tag | gauge | nl iters | residual | wall (s) | Fz 9x5 (N) | Fz 17x9 (N) | pole_exact_bz (T) | pole 9x5 (T) | pole 17x9 (T) | yoke_mean_Bz (T) | nodal Fz (N) | U (J) | W' (J) | m_x (A m^2) | sym mean (T) | sym max (T) | paired nodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | tree | 8 | 7.925e-06 | 161.4 | -82.775806 | -80.281631 | -1.768220 | -1.768219 | -1.768390 | +0.400350 | -97.521040 | 0.476056 | 1.146558 | -0.011242 | 8.489910e-04 | 8.542074e-02 | 63 888 |
| B2 | lagrange | 7 | 5.464e-06 | 423.3 | -82.456704 | -79.992620 | -1.768069 | -1.768068 | -1.768239 | +0.400197 | -97.130390 | 0.475349 | 1.147046 | -2.4e-14 | 1.919448e-14 | 3.694933e-12 | 63 888 |

Box-size spreads per gauge: tree force B0 -82.626307 N against B2 -82.775806 N, spread 0.149499 N
over 82.626307 N = 0.1809 %, field B0 -1.768218 T against B2 -1.768220 T, spread 2.671e-06 T over
1.768218 T = 0.0002 %; Lagrange force B0 -82.417779 N against B2 -82.456704 N, spread 0.038925 N
over 82.417779 N = 0.0472 %, field B0 -1.768113 T against B2 -1.768069 T, spread 4.400e-05 T over
1.768113 T = 0.0025 %. Against the round-12 tree Dirichlet box spread (25.3194 % force, 18.1680 %
field) and the round-13 dipole-matched ABC spread (0.0995 %, 0.0039 %) the divergence-free current
removes the box sensitivity in both gauges. B2 has m_steel (-0.011242, 0.007147, 7.041697) A m^2
at tree and (-2.4e-14, 4.7e-14, 7.028360) A m^2 at Lagrange; steel-node mean B is (-4.249e-05,
-3.752e-06, -0.080217) T at tree and (-7.4e-16, -9.9e-16, -0.080254) T at Lagrange.

### What this settles for the force gate

The non-divergence-free four-box coil current is the cause of the round-13 tree-gauge asymmetry
(mean paired residual 0.045196 T to 6.837264e-04 T, m_x 28.0266 to 0.002564 A m^2) and of the
tree-versus-Lagrange gauge sensitivity (37.33 % force and 13.22 % field to 0.25 % and 0.006 %), on
both the B0 and B2 boxes; the Lagrange-gauge result with the shipped current was symmetric but the
force and field were not gauge-invariant. With the CoilSolver current the gauges agree and the
box spreads collapse to 0.18 % / 0.0002 % at tree and 0.047 % / 0.0025 % at Lagrange. The current
model is nevertheless **A live contributor**, not the common-mode cause of the force offset: the
force lands at 82.626307 N (9 x 5), 51.89 % above 54.4 N and outside the 5 % band, and moved away
from 54.4 N rather than toward it, while the pole field lands at -1.768218 T inside the field gate.
The 5 % force gate [51.68, 57.12] N and the strict `xfail` on
`test_team20_force_gate_at_3000at` stay open and unchanged. No default change is made:
`examples/team20-field-3000at.json`, `src/magwave/engines/elmer/force.py`, `deck.py`'s default
output (`Fix Input Current Density = Logical false`, tree gauge, `AV {e} = 0`), the mesher
defaults and policy, the device geometry, both gates, the strict `xfail`, the pinned image, round 2
to 13 numbers, ADR 0017 and ADR 0018 are unchanged; the hypothesis lives only here and in the
Stage 0 log, and ROADMAP is left to a later docs PR.

- **The merged-coil variant builder keeps the shipped four boxes, geometry, volumes and tensor grid
  and the validator refuses any other diff, the shipped example path and containment failures.**
  The B0 variant diff is `assembly.regions` only; B2 adds `assembly.outer_box`; the merged coil
  body has 4 boxes, element_size [0.004, 0.004, 0.004], volume 3.964464e-4 m^3 and 9 750 cells and
  the mesh identity guard requires identical axis lines, 68 850 / 74 060 (B0) and 59 168 / 63 888
  (B2).
  -- enforced-by: tests/test_team20_coil_current.py::test_variant_case_build_validate_and_cli_refusals
- **The SIF transform is a pure string function: the coil variant removes the Body Force, switches
  the coil body to Equation 2 with Active Solvers(4) = 1 2 3 4, adds Use Elemental CoilCurrent and
  appends the Solver 4 CoilSolver block with Coil Normal(3), Normalize Coil Current False and Use
  Unity Conductivity True; the jfix variant toggles only the Fix Input Current Density line; the
  shipped deck defaults stay tree gauge and Fix false.** Missing or duplicate markers and unknown
  mechanisms or gauges raise ValueError.
  -- enforced-by: tests/test_team20_coil_current.py::test_coil_current_sif_transforms_and_purity
- **The cell-face-flux divergence diagnostic is pinned on the shipped four-box J: max abs(div)
  862 663 906.1421664 A/m^3, L1 source 21 600.0 A, net 0, max cell flux 12.0 A, face-jump L1
  24 000.0 A, and the mid-arm cuts are +3000, -3000, -3000, +3000 A at 3000.0 AT loop current.**
  Constant synthetic fields give div 0 and a stepped field across an interface is flagged.
  -- enforced-by: tests/test_team20_coil_current.py::test_shipped_current_divergence_and_mid_arm_cuts
- **The synthetic divergence, stepped-interface, mid-arm cut and error paths are covered.**
  Wrong shapes, non-finite fields and unsorted axis lines raise ValueError.
  -- enforced-by: tests/test_team20_coil_current.py::test_synthetic_divergence_constant_step_and_errors
- **The synthetic mid-arm cut diagnostic returns the expected signs and currents.**
  -- enforced-by: tests/test_team20_coil_current.py::test_synthetic_mid_arm_cuts
- **The symmetry diagnostic pairs all nodes under the z-axis mirror, reports the round-13 |x| >= 5 mm
  subset, and computes the steel-node mean B on synthetic fields and boxes.** Non-symmetric axes
  raise ValueError.
  -- enforced-by: tests/test_team20_coil_current.py::test_symmetry_diagnostic
- **The pre-declared decision rule, the gauge-sensitivity thresholds and the box-spread arithmetic
  are pinned at their exact boundaries.** Common mode at sym mean 1e-3 T, abs(m_x) 1.0 A m^2,
  abs(Fz) 51.68 / 57.12 N and pole -1.67125 / -1.82875 T inclusive; live contributor for symmetry
  restored with force or field outside band or a >= 3.8610726 N move toward 54.4 N; not the cause
  for mean >= 0.022598 T or a move below 5 %; gauge thresholds 5 % and 0.5 % inclusive.
  -- enforced-by: tests/test_team20_coil_current.py::test_decision_rule_gauge_sensitivity_and_box_spread
- **The record block and offline analyser print the records table, per-face table, B0/B2 spreads,
  decision-rule arithmetic, verdict and gauge sensitivity with n/a for missing fields and "box
  spread: not run" without B2; the CLI help and analyse error paths are pinned.**
  -- enforced-by: tests/test_team20_coil_current.py::test_format_record_block_analyse_and_cli
- **The runner validates the variant case before Docker, refuses to solve unless
  MAGWAVE_TEAM20_SOLVE=1, records a nonlinear ceiling with converged False when Elmer aborts, and the
  build writer refuses the shipped example and its directory.** Example bytes stay unchanged and no
  record file is created on a gated or refused run.
  -- enforced-by: tests/test_team20_coil_current.py::test_env_gate_and_failure_handling
- **The VTU vector, scalar and cell-array readers parse appended-binary Elmer VTU files, slice the
  first `elements` volume tuples and reject missing arrays and DTD/entity declarations; the jfix
  reconstruction builds J_input - grad(jfix).**
  -- enforced-by: tests/test_team20_coil_current.py::test_vtu_readers_and_jfix_reconstruction
- **The shipped example and deck defaults stay byte-identical after the tool runs.**
  `examples/team20-field-3000at.json` keeps its bytes and `assembly_sif` still emits
  `Fix Input Current Density = Logical false`, `Use Tree Gauge = Logical True`,
  `Use Lagrange Gauge = Logical False` and `AV {e} 1 = Real 0.0`.
  -- enforced-by: tests/test_team20_coil_current.py::test_shipped_example_bytes_unchanged
- **The force gate stays open and the strict xfail stays with it.**
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Stage 0 records the Jfix nonlinear ceiling in both gauges on the shipped B0 mesh.**
  Tree gauge: 40 iterations, exit 1, last ITER=39 NRM 5.5068901e-06 RELC 9.7328931e-03, RELC band
  6.45e-3 to 2.26e-2 from iteration 13, wall 1121.6 s. Lagrange gauge: 40 iterations, exit 1, last
  ITER=39 NRM 4.3332883e-05 RELC 7.8657943e-05, RELC band 6.60e-5 to 8.29e-5 from iteration 13,
  iteration 8 RELC 7.5211452e-05, wall 3548.8 s. Both are solver ceilings at tolerance 1e-5 and
  no 120-iteration diagnostic was needed because the bands are flat.
  -- prose-only: measured probes on the pinned image; logs and histories are recorded, not asserted in CI
- **Stage 0 records the CoilSolver keyword block, log lines and the convergence on B0.**
  Merged closed coil body 9 750 cells, 3.964464e-4 m^3; Coil Normal(3) = Real 0.0 0.0 1.0;
  Normalize Coil Current False; Use Unity Conductivity True; Calculate Elemental Fields True;
  Use Elemental CoilCurrent True; 8 nonlinear iterations, RELC 8.3644962e-06, wall 195.9 s.
  -- prose-only: measured probe on the pinned image; keyword block and log lines are reported, not asserted in CI
- **Stage 0 proves the fixed current: L1 cell-flux divergence 6 409.05 A against 21 600.0 A shipped,
  net coil-boundary flux 1.68e-11 A, loop current 3000.0000000005 A, and the divergence is zero in
  the finite-element weak sense but only to mesh resolution in the cell-face-flux measure.** The
  shipped four-box J has 8 x 3000 A jump sheets and mid-arm cuts of 3000.00 A per arm; the failure
  is loop closure at the corners.
  -- prose-only: measured current diagnostics on the shipped B0 mesh; numbers are reported, not asserted in CI
- **The Stage 1 B0 table, per-face Maxwell breakdown, symmetry and moment numbers are recorded.**
  Tree: Fz -82.626307 N (9 x 5), -80.138520 N (17 x 9), pole -1.768218 T, symmetry mean
  6.837264e-04 T (74 060 nodes), max 0.0855505 T, m_x 0.002564 A m^2, steel-node mean B
  (1.145e-05, 3.896e-05, -0.081456) T. Lagrange: Fz -82.417779 N, pole -1.768113 T, symmetry mean
  1.274903e-14 T, max 3.106e-12 T, m_x 2.2e-13 A m^2. The round-13 baseline numbers are quoted
  unchanged.
  -- prose-only: measured TEAM 20 solves on the pinned image; reported, not asserted in CI
- **The decision-rule arithmetic and verdict are recorded as written.** Symmetry restored (mean
  <= 1e-3 T, abs(m_x) <= 1 A m^2), abs(Fz) 82.626307 N outside [51.68, 57.12] N, pole -1.768218 T
  inside [-1.82875, -1.67125] T, move toward 54.4 N -5.404855 N (away), threshold 3.861 N not met;
  verdict A live contributor with the force landing at 82.626307 N (9 x 5) and 80.138520 N
  (17 x 9).
  -- prose-only: measured decision-rule arithmetic from the Stage 1 records; reported, not asserted in CI
- **The gauge-sensitivity verdict is recorded: it disappears on both boxes.** B0 tree versus
  Lagrange force difference 0.2524 % (threshold 5 %) and field difference 0.0059 % (threshold
  0.5 %); B2 0.3855 % force and 0.0085 % field; against round 13's 37.33 % force and 13.22 % field
  gauge shift.
  -- prose-only: measured gauge comparison from the Stage 1 and 2 records; reported, not asserted in CI
- **The Stage 2 B2 table and box spreads are recorded.** Tree force spread 0.1809 %, field spread
  0.0002 %; Lagrange force spread 0.0472 %, field spread 0.0025 %; against the round-12 tree
  Dirichlet 25.3194 % / 18.1680 % and round-13 ABC 0.0995 % / 0.0039 %.
  -- prose-only: measured TEAM 20 B2 solves on the pinned image; reported, not asserted in CI
- **The force gate stays unchanged and the closing disposition is recorded.** The CoilSolver current
  removes the asymmetry and the gauge sensitivity but lands the force 51.89 % above 54.4 N outside
  the 5 % band; no default change, no gate move, no round 2 to 13 re-baseline, ADR 0017 and ADR
  0018 untouched, ROADMAP left to a later docs PR, the hypothesis recorded only in this ADR and
  the Stage 0 log.
  -- prose-only: closing disposition of the round-14 measurement; reported, not asserted in CI

Round-14 commands (each run from the repository root; the solves are env-gated):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_coil_current.py build --tag B0 --out build/team20-round14/team20-field-3000at-b0-coil.json
env -u PYTHONPATH .venv/bin/python tools/team20_coil_current.py build --tag B2 --out build/team20-round14/team20-field-3000at-b2-coil.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_coil_current.py run --tag B0 --gauge tree --out build/team20-round14/coilcurrent.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_coil_current.py run --tag B0 --gauge lagrange --out build/team20-round14/coilcurrent.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_coil_current.py run --tag B2 --gauge tree --out build/team20-round14/coilcurrent.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_coil_current.py run --tag B2 --gauge lagrange --out build/team20-round14/coilcurrent.json
env -u PYTHONPATH .venv/bin/python tools/team20_coil_current.py analyse --records build/team20-round14/coilcurrent.json
```

All solves use the unchanged pinned image, 3000 AT, tolerance 1e-5 and the 40-iteration cap.

## Round 15: convergence re-check under the divergence-free current: the ladder and the quadrature still do not converge, and the r3 solve loses symmetry

Measured 2026-12-27 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
40-iteration cap, with the round-14 divergence-free current model (merged closed coil body `coil`,
CoilSolver, Desired Coil Current 3000 A, tree gauge, shipped 0.5 m Dirichlet outer wall) applied
unchanged to the round-2 clearance ladder meshes and the round-3 face quadrature list. Records, logs
and analysis are in `build/team20-round15/` (gitignored) and were produced by
`tools/team20_current_ladder.py`. Geometry, `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, `deck.py` defaults, the mesher defaults and policy, the 4.5 %
field gate, the 5 % force gate, the strict `xfail` and all round 2 to 14 recorded numbers are
unchanged. ADR 0017 and ADR 0018 text is untouched; `docs/ROADMAP.md` is left to a later docs PR.

### Stage 0: ladder composition and mesh identity

The variant composes the round-14 merged-coil case with the round-2 ladder controls: r0 is the
shipped mesh (pole element_size [0.003, 0.0025, 0.006] m, 1 clearance layer, no override); r1, r2
and r3 set the pole x/y element size to 1.75, 1.1666666666666667 and 0.7777777777777778 mm with the
z interval [0.025, 0.0266] overridden to 3, 5 and 7 layers. The composed meshes reproduce the round-2
counts exactly: r0 68 850 hexes / 74 060 nodes; r1 99 640 / 106 272; r2 147 392 / 156 000; r3
235 467 / 247 312. Axis line counts are 46/35/46, 54/41/48, 65/48/50 and 82/58/52; merged coil
cells are 9 750 / 13 250 / 17 750 / 24 500; the cell size range is [0.0001, 0.145] m on every rung;
actual clearance layers are 1 / 3 / 5 / 7; merged coil volume is 3.964464e-4 m^3 on every rung. The
build refuses the shipped example path and its directory, and the solve is env-gated behind
`MAGWAVE_TEAM20_SOLVE=1`.

### Stage 1: face quadrature on the shipped B0 mesh with the corrected current

One r0 solve (shipped B0 mesh, 8 nonlinear iterations, residual 8.364e-06, wall 185.7 s) reproduces
the round-14 B0 record exactly: `Fz` (9,5) -82.626307 N and `pole_exact_bz` -1.768218 T with
dFz 0.0 N and dBz 0.0 T, loop current 3000.000000 A and symmetry mean 6.837264e-04 T. The same solve
evaluates the round-3 quadrature list. The old-current column is the round-3 record quoted
unchanged, with the (65,33) row being the (33,17) setting's own refined pair.

| samples | samples/face | old current Fz (N) | corrected Fz (N) | corrected - old (N) | successive rel change (%) | own quad rel delta (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | 45 | -77.221452 | -82.626307 | -5.404855 | n/a | 3.1044 |
| (13,7) | 91 | -74.627113 | -79.858976 | -5.231863 | 3.4653 | 5.8828 |
| (17,9) | 153 | -74.944612 | -80.138520 | -5.193908 | 0.3488 | 8.8756 |
| (21,11) | 231 | -77.306649 | -82.637244 | -5.330596 | 3.0237 | 5.9679 |
| (25,13) | 325 | -79.427163 | -84.850560 | -5.423397 | 2.6085 | 3.1068 |
| (33,17) | 561 | -81.972014 | -87.944101 | -5.972087 | 3.5176 | 0.5322 |
| (65,33) | 2145 | -82.627061 | -88.414661 | -5.787600 | 0.5322 | 6.5083 |

The corrected sequence is non-monotone: -82.626307, -79.858976, -80.138520, -82.637244, -84.850560,
-87.944101 and -88.414661 N. The successive relative change is abs(prev - next)/abs(next). The
(33,17) to (65,33) change is 0.5322 % against the round-3 old-current 0.7928 %, below the 1 % settle
threshold, but the sequence fails the monotone arm of the pre-declared rule, so quadrature settled
is false. The (33,17) and (65,33) values are -87.944101 N and -88.414661 N, further from 54.4 N than
the (9,5) value.

### Stage 2: clearance ladder with the corrected current

r0 is the round-14 B0 record, reproduced exactly by the Stage 1 solve above; r1, r2 and r3 were
solved on the pinned image with the merged-coil CoilSolver current, tree gauge, Dirichlet outer
wall, 3000 AT, tolerance 1e-5 and cap 40. All four rungs converged (iterations 8 / 10 / 10 / 9,
residuals 8.364e-06 / 1.423e-06 / 3.688e-06 / 1.665e-06, wall 185.7 / 495.8 / 866.0 / 1609.6 s,
total 3157.2 s). The loop current is 3000.000000 A on every rung and the mid-arm cuts are top
+3000.000 A, bottom -3000.000 A, right -3000.000 A and left +3000.000 A on every rung.

| rung | side (mm) | gap layers | hexes | nodes | iters | residual | wall (s) | converged | pole_exact_bz (T) | pole 9x5 (T) | pole 17x9 (T) | yoke_mean_Bz (T) | P1 Bz (T) | P2 Bz (T) | Fz 9x5 (N) | Fz 17x9 (N) | Fz 33x17 (N) | nodal Fz (N) | U (J) | W' (J) | sym mean (T) | sym max (T) | m_x (A m^2) | loop current (A) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r0 | shipped (3.0 x 2.5) | 1 | 68 850 | 74 060 | 8 | 8.364e-06 | 185.7 | True | -1.768218 | -1.768216 | -1.768388 | +0.397404 | -0.863581 | -0.514732 | -82.626307 | -80.138520 | -87.944101 | -97.352400 | 0.475745 | 1.146884 | 6.837264e-04 | 8.555051e-02 | +0.002564 | 3000.000000 |
| r1 | 1.7500 | 3 | 99 640 | 106 272 | 10 | 1.423e-06 | 495.8 | True | -1.836525 | -1.883352 | -1.865827 | +0.422749 | -0.882195 | -0.532957 | -69.995898 | -65.267695 | -85.619932 | -97.094970 | 0.474207 | 1.150950 | 6.801549e-04 | 9.891202e-02 | +0.003331 | 3000.000000 |
| r2 | 1.1667 | 5 | 147 392 | 156 000 | 10 | 3.688e-06 | 866.0 | True | -1.875751 | -2.054806 | -1.876142 | +0.424163 | -0.877510 | -0.551002 | -84.606235 | -90.969413 | -93.328266 | -97.023190 | 0.473362 | 1.152678 | 1.865297e-03 | 3.691856e-01 | -0.001396 | 3000.000000 |
| r3 | 0.7778 | 7 | 235 467 | 247 312 | 9 | 1.665e-06 | 1609.6 | True | -1.761769 | -1.871735 | -1.817433 | +0.529999 | -0.696223 | -0.574086 | -68.785611 | -75.322603 | -76.205932 | -78.540180 | 0.520613 | 0.961653 | 5.450271e-02 | 2.755609e+00 | -3.705779 | 3000.000000 |

Maxwell `pole_force_box` per-face contributions at (9,5), (17,9) and (33,17) for each rung (newtons):

| face | r0 9x5 | r0 17x9 | r0 33x17 | r1 9x5 | r1 17x9 | r1 33x17 | r2 9x5 | r2 17x9 | r2 33x17 | r3 9x5 | r3 17x9 | r3 33x17 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| z_min | -84.067825 | -80.493741 | -81.473523 | -85.303328 | -85.384567 | -85.420997 | -80.882977 | -83.629237 | -84.848154 | -64.368333 | -67.941470 | -67.661251 |
| z_max | +0.432992 | +0.387476 | +0.419785 | +0.395348 | +0.404762 | +0.395845 | +0.389891 | +0.379752 | +0.381525 | +0.249045 | +0.252893 | +0.255617 |
| x_min | +1.030027 | +1.176052 | -0.638386 | +3.129230 | +4.047250 | +0.237576 | -0.221102 | -0.598852 | -1.130963 | -0.388980 | -0.927533 | -0.888078 |
| x_max | +1.030070 | +1.176143 | -0.638261 | +3.129435 | +4.046833 | +0.237469 | -0.221103 | -0.598853 | -1.130961 | -1.626231 | -2.189190 | -2.114434 |
| y_min | -0.523899 | -1.190660 | -2.803776 | +4.311950 | +5.798461 | -0.552683 | -1.838456 | -3.264235 | -3.302145 | -1.396830 | -2.330897 | -2.966154 |
| y_max | -0.527672 | -1.193790 | -2.809940 | +4.341467 | +5.819566 | -0.517143 | -1.832489 | -3.257988 | -3.297569 | -1.254282 | -2.186405 | -2.831632 |
| total | -82.626307 | -80.138520 | -87.944101 | -69.995898 | -65.267695 | -85.619932 | -84.606235 | -90.969413 | -93.328266 | -68.785611 | -75.322603 | -76.205932 |

Statement field probes P1 (0, 0, 0.02575) and P2 (0.0125, 0.005, 0.02575). The statement tabulates
P1/P2 as magnitudes (0.84 T and 0.63 T) while the model's gap Bz is signed negative (flux runs from
the upper pole to the lower plate), so the 5 % test is applied to abs(Bz) and the signed raw Bz is
recorded alongside. Signed per-rung deviations below are abs(Bz) - measured.

| rung | P1 Bz (T) | abs(P1) (T) | P1 abs dev (T) | P1 rel (%) | P2 Bz (T) | abs(P2) (T) | P2 abs dev (T) | P2 rel (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r0 | -0.863581 | 0.863581 | +0.023581 | +2.8072 | -0.514732 | 0.514732 | -0.115268 | -18.2964 |
| r1 | -0.882195 | 0.882195 | +0.042195 | +5.0232 | -0.532957 | 0.532957 | -0.097043 | -15.4036 |
| r2 | -0.877510 | 0.877510 | +0.037510 | +4.4655 | -0.551002 | 0.551002 | -0.078998 | -12.5394 |
| r3 | -0.696223 | 0.696223 | -0.143777 | -17.1163 | -0.574086 | 0.574086 | -0.055914 | -8.8753 |

The measured yoke mean Bz of 0.36 T is exceeded on every rung: +0.397404, +0.422749, +0.424163 and
+0.529999 T (+10.39 %, +17.43 %, +17.82 % and +47.22 %).

Coil current divergence diagnostics (cell-face-flux measure):

| rung | max abs(div) (A/m^3) | div L1 (A) | div net (A) | max abs(div*V) (A) | face-jump L1 (A) |
| --- | ---: | ---: | ---: | ---: | ---: |
| r0 | 2.435722e+08 | 6409.050 | 3.375e-14 | 7.906 | 37727.111 |
| r1 | 3.342320e+08 | 6860.806 | -4.974e-14 | 8.136 | 37857.520 |
| r2 | 5.299904e+08 | 7410.549 | 7.522e-14 | 8.601 | 38000.824 |
| r3 | 8.424044e+08 | 7873.305 | -1.521e-13 | 9.114 | 38177.060 |

The loop-current check passes on every rung (3000.000000 A within 3000.0 +/- 1e-3 A) and the
mid-arm cuts stay +3000 / -3000 / -3000 / +3000 A. The round-14 symmetry diagnostic, however, does
not stay small on the refined rungs: the paired mean/max abs(Bx + Bx_mirrored) is 6.837264e-04 /
8.555051e-02 T at r0, 6.801549e-04 / 9.891202e-02 T at r1, 1.865297e-03 / 3.691856e-01 T at r2 and
5.450271e-02 / 2.755609e+00 T at r3, with m_x +0.002564, +0.003331, -0.001396 and -3.705779 A m^2.
The r3 Elmer nodal force has an x component of +5.08184 N against at most 2e-4 N on r0 to r2. The
round-14 symmetry restoration measured on the shipped B0 and B2 meshes therefore does not survive
the r3 refinement. Hypothesis only, recorded here and not tested this round: on the refined
non-uniform coil mesh the CoilSolver current distribution or the tree gauge's response to the
residual cell-face-flux divergence (L1 6409 to 7873 A) breaks the mirror symmetry; no cause is
claimed and no fix is attempted.

### Decision-rule arithmetic and verdicts

The rule was declared before the runs: force converges if the ladder is monotone or shows an
observed order (convergence ratio > 0 with order >= 1) and the two finest rungs differ by <= 5 % of
the finest value; field converges if the finest `pole_exact_bz` is within 4.5 % of -1.75 T and the
rung spread about the finest is <= 5 %; quadrature is settled if (33,17) to (65,33) differ by <= 1 %
and the sequence is monotone; the gap field matches if P1 and P2 are each within 5 % of 0.84 T and
0.63 T, else the signed deviations are recorded.

At (9,5) the ladder reads `F`(r1) = -69.995898 N, `F`(r2) = -84.606235 N and `F`(r3) = -68.785611 N.
The successive differences are d12 = +14.610337 N and d23 = -15.820624 N, so the convergence ratio
d12/d23 is -0.923499: it is not positive, the sequence is non-monotone, and there is no observed
order and no Richardson limit. The two finest rungs differ by 15.820624 N, 22.9999 % of the finest
value 68.785611 N, above the 5 % limit. The spread over the r1 to r3 mean 74.462582 N is
15.820624 N, 21.2464 %. The finest value is -68.785611 N, 26.44 % above 54.4 N (r1 is +28.67 %, r2
is +55.53 %). At (33,17) the same three rungs read -85.619932, -93.328266 and -76.205932 N, ratio
-0.4502, two finest rungs 22.47 % apart, also non-monotone. Verdict: **still not converged**.

`pole_exact_bz` reads -1.768218, -1.836525, -1.875751 and -1.761769 T on r0 to r3, distances from
-1.75 T of 1.0410 %, 4.9443 %, 7.1858 % and 0.6725 % (signed errors -1.0410 %, -4.9443 %, -7.1858 %
and -0.6725 %). The finest rung r3 is inside the 4.5 % field gate at 0.6725 %, but the rung spread
about the finest is (max - min)/abs(finest) = 0.113982 / 1.761769 = 6.4697 %, above 5 %. Verdict:
**field not converged** (the spread arm fails; the finest-rung agreement alone does not close it).

The corrected quadrature moves from (33,17) -87.944101 N to (65,33) -88.414661 N, a 0.5322 %
change, at or below the 1 % settle level, but the sequence is non-monotone. Verdict: **quadrature
not settled**.

At the finest rung r3 the gap probes read abs(P1) 0.696223 T (17.1163 % below 0.84 T, signed
deviation -0.143777 T) and abs(P2) 0.574086 T (8.8753 % below 0.63 T, signed deviation -0.055914 T).
Verdict: **gap field does not match** the measurement. P2 is low on every rung (-18.2964 %,
-15.4036 %, -12.5394 % and -8.8753 %); P1 is within 5 % only on r0 (+2.8072 %) and r2 (+4.4655 %),
5.0232 % high at r1 and 17.1163 % low at r3.

### What this settles for the force gate

Under the corrected divergence-free current neither the face quadrature nor the clearance ladder
converges. The quadrature reaches 0.53 % on the (33,17)/(65,33) pair but non-monotonically; the
ladder is non-monotone with convergence ratio -0.923499, the two finest rungs 23.00 % apart, and
the finest force 68.785611 N, 26.44 % above 54.4 N; the pole field reaches 0.67 % from -1.75 T at
r3 but the rung spread is 6.47 %, above the 5 % arm; the gap probes miss 0.63 T by 8.9 to 18.3 % on
every rung; and the r3 solution loses the round-14 symmetry (mean 5.450271e-02 T, max 2.755609 T,
m_x -3.705779 A m^2) while the mid-arm loop current stays 3000.000000 A on every rung. The 5 %
force gate [51.68, 57.12] N and the strict `xfail` on `test_team20_force_gate_at_3000at` stay open
and unchanged. No default change is made: `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, `deck.py`'s default output (`Fix Input Current Density =
Logical false`, tree gauge, `AV {e} = 0`), the mesher defaults and policy, the device geometry, both
gates, the strict `xfail`, the pinned image, ADR 0017, ADR 0018 and every round 2 to 14 recorded
number are unchanged; the hypothesis lives only here, and ROADMAP is left to a later docs PR.

- **The ladder variant composes the round-14 merged-coil case with the round-2 ladder controls and
  pins the mesh identity of every rung.** r0 is the shipped mesh; r1/r2/r3 use pole x/y 1.75 /
  1.1666666666666667 / 0.7777777777777778 mm and 3 / 5 / 7 clearance layers; the pinned meshes are
  68 850 / 99 640 / 147 392 / 235 467 hexes, 74 060 / 106 272 / 156 000 / 247 312 nodes, axis line
  counts 46/35/46, 54/41/48, 65/48/50 and 82/58/52, coil cells 9 750 / 13 250 / 17 750 / 24 500,
  cell size range [0.0001, 0.145] m and clearance layers 1 / 3 / 5 / 7, with the probes preserved.
  -- enforced-by: tests/test_team20_current_ladder.py::test_ladder_composition_and_mesh_identity_pins
- **The variant builder and validator preserve the shipped device and refuse bad variants and the
  shipped example path.** The merged coil is one region named `coil` with the four shipped boxes,
  element_size [0.004, 0.004, 0.004] and zero current_density; diffs stay inside `assembly.regions`;
  bad JSON, wrong coil count or volume, nonzero current density, containment failure and the example
  path are refused.
  -- enforced-by: tests/test_team20_current_ladder.py::test_variant_guards_and_refusals
- **The ladder SIF transform is pure, reuses the round-14 CoilSolver transform and validates its
  markers.** The transformed deck carries the CoilSolver block (Desired Coil Current 3000.0, Coil
  Normal(3) 0 0 1, Normalize Coil Current False, Calculate Elemental Fields True), Equation 2 on
  the coil body, Active Solvers(4) = 1 2 3 4, Use Elemental CoilCurrent True, Fix Input Current
  Density Logical false, tree gauge markers and no Body Force; the shipped example bytes and deck
  defaults stay unchanged.
  -- enforced-by: tests/test_team20_current_ladder.py::test_deck_transform_purity_and_validation
- **The quadrature lists and the successive-delta arithmetic are pinned.** The Stage 1 list is the
  seven round-3 settings and the Stage 2 list is (9,5), (17,9) and (33,17); successive changes are
  abs(prev - next)/abs(next); the old-current sequence is non-monotone and the (33,17) to (65,33)
  delta is 0.7928 %; the settle threshold is inclusive at 1 %.
  -- enforced-by: tests/test_team20_current_ladder.py::test_quadrature_list_and_successive_delta_arithmetic
- **The convergence-ratio, Richardson and force-verdict thresholds are pinned at their exact
  boundaries.** Monotone or ratio > 0 with order >= 1 and the two-finest relative difference <= 5 %
  (inclusive); ratio 1 and ratio <= 1 invalid, zero difference undefined; the gap thickness ratio
  r_h 1.4 and side ratio 1.5 Richardson arithmetic is checked by hand.
  -- enforced-by: tests/test_team20_current_ladder.py::test_richardson_and_force_verdict_thresholds
- **The field-verdict thresholds are pinned at their exact boundaries.** The finest
  `pole_exact_bz` is within 4.5 % of -1.75 T and the rung spread about the finest is <= 5 %
  (inclusive); a missing finest rung reports a missing-rung status.
  -- enforced-by: tests/test_team20_current_ladder.py::test_field_verdict_thresholds
- **The probe arithmetic compares abs(Bz) with the measured magnitudes at 5 % inclusive and records
  the signed raw deviation.** P1 and P2 bands are 0.798 to 0.882 T and 0.5985 to 0.6615 T; missing
  probes return None.
  -- enforced-by: tests/test_team20_current_ladder.py::test_probe_arithmetic_and_gap_field_verdict
- **The loop-current check passes within 3000.0 +/- 1e-3 A inclusive and the divergence diagnostics
  are carried into the analysis.** 2742.9 A fails and is printed in the analysis.
  -- enforced-by: tests/test_team20_current_ladder.py::test_loop_current_and_divergence_checks
- **The record formatter prints every section and handles ceiling records as n/a.**
  -- enforced-by: tests/test_team20_current_ladder.py::test_format_record_block_and_ceiling_record
- **The analyser prints the quadrature comparison, ladder tables, per-face table, probe table,
  loop-current and divergence checks and the pre-declared verdicts for full and partial records.**
  -- enforced-by: tests/test_team20_current_ladder.py::test_analyse_output_full_and_partial
- **The runner validates before the env gate, refuses to solve unless MAGWAVE_TEAM20_SOLVE=1, and
  records Docker failure and timeout errors.**
  -- enforced-by: tests/test_team20_current_ladder.py::test_env_gate_validation_order_and_docker_failures
- **The CLI help paths, missing-argument exit codes and analyse error paths are pinned.**
  -- enforced-by: tests/test_team20_current_ladder.py::test_cli_paths_and_errors
- **The shipped example and deck defaults stay byte-identical after the tool runs.**
  -- enforced-by: tests/test_team20_current_ladder.py::test_shipped_example_bytes_unchanged
- **The force gate stays open and the strict xfail stays with it.**
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Stage 0 reproduces the round-2 ladder mesh identity and refuses the example path.** r0 68 850 /
  74 060, r1 99 640 / 106 272, r2 147 392 / 156 000 and r3 235 467 / 247 312 hexes/nodes, clearance
  layers 1 / 3 / 5 / 7, coil cells 9 750 / 13 250 / 17 750 / 24 500, coil volume 3.964464e-4 m^3;
  the build refuses the shipped example and its directory, and the run is env-gated.
  -- prose-only: measured mesh-identity guard on the composed rungs; reported, not asserted in CI
- **Stage 1 records the corrected-current quadrature table and the not-settled verdict.** Old
  current -77.221452 / -74.627113 / -74.944612 / -77.306649 / -79.427163 / -81.972014 / -82.627061 N
  against corrected -82.626307 / -79.858976 / -80.138520 / -82.637244 / -84.850560 / -87.944101 /
  -88.414661 N; (33,17) to (65,33) 0.5322 % against 0.7928 % old; non-monotone, so not settled.
  -- prose-only: measured single-solve quadrature sweep on the pinned image; reported, not asserted in CI
- **Stage 2 records the corrected-current ladder table and the r0 reproduction.** r0 reproduces
  round 14 exactly (Fz -82.626307 N, pole -1.768218 T, dFz 0, dBz 0); r1/r2/r3 read Fz(9,5)
  -69.995898 / -84.606235 / -68.785611 N, pole -1.836525 / -1.875751 / -1.761769 T, nodal -97.094970
  / -97.023190 / -78.540180 N, U 0.474207 / 0.473362 / 0.520613 J, W' 1.150950 / 1.152678 / 0.961653
  J, all converged in 9 to 10 iterations; walls 495.8 / 866.0 / 1609.6 s, total 3157.2 s.
  -- prose-only: measured TEAM 20 ladder solves on the pinned image; reported, not asserted in CI
- **The gap-probe table and the mismatch verdict are recorded.** Model Bz is negative in the gap;
  abs(P1)/abs(P2) read 0.863581 / 0.514732 T at r0, 0.882195 / 0.532957 T at r1, 0.877510 /
  0.551002 T at r2 and 0.696223 / 0.574086 T at r3 against 0.84 / 0.63 T; P2 is low on every rung
  and the finest rung is 17.1163 % and 8.8753 % low, so the gap field does not match.
  -- prose-only: measured probe values from the ladder records; reported, not asserted in CI
- **The loop-current pass and divergence diagnostics are recorded on every rung.** Loop current
  3000.000000 A within 1e-3 A on r0 to r3; div L1 6409.050 / 6860.806 / 7410.549 / 7873.305 A,
  max abs(div) 2.435722e+08 / 3.342320e+08 / 5.299904e+08 / 8.424044e+08 A/m^3, net flux 3.375e-14 /
  -4.974e-14 / 7.522e-14 / -1.521e-13 A and face-jump L1 37727.111 / 37857.520 / 38000.824 /
  38177.060 A.
  -- prose-only: measured current diagnostics on the pinned image; reported, not asserted in CI
- **The symmetry diagnostics and the r3 symmetry breakdown are recorded.** Paired mean/max abs(Bx +
  Bx_mirrored) 6.837264e-04 / 8.555051e-02 T (r0), 6.801549e-04 / 9.891202e-02 T (r1),
  1.865297e-03 / 3.691856e-01 T (r2) and 5.450271e-02 / 2.755609e+00 T (r3); m_x +0.002564,
  +0.003331, -0.001396 and -3.705779 A m^2; r3 nodal x force +5.08184 N against at most 2e-4 N on
  r0 to r2. The hypothesis is recorded only here.
  -- prose-only: measured symmetry diagnostic from the ladder records; reported, not asserted in CI
- **The ratio, Richardson and all four pre-declared verdicts are recorded as written.** d12
  +14.610337 N, d23 -15.820624 N, ratio -0.923499, no observed order, two finest 22.9999 % apart,
  spread 21.2464 % of the r1 to r3 mean, finest 68.785611 N (+26.44 % vs 54.4 N); pole finest
  -1.761769 T (0.6725 %) but rung spread 6.4697 %; quadrature (33,17)/(65,33) 0.5322 % but
  non-monotone; gap probes 17.1163 % and 8.8753 % low at r3. Verdicts: force still not converged,
  field not converged, quadrature not settled, gap field does not match.
  -- prose-only: measured decision-rule arithmetic from the round-15 records; reported, not asserted in CI
- **The force gate stays unchanged and the closing disposition is recorded.** No default change, no
  gate move, no re-baseline of rounds 2 to 14, ADR 0017 and ADR 0018 untouched, ROADMAP left to a
  later docs PR, the hypothesis recorded only in this ADR.
  -- prose-only: closing disposition of the round-15 measurement; reported, not asserted in CI

Round-15 commands (each run from the repository root; the solves are env-gated):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py build --tag r0 --out build/team20-round15/team20-field-3000at-r0-coil.json
env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py build --tag r1 --out build/team20-round15/team20-field-3000at-r1-coil.json
env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py build --tag r2 --out build/team20-round15/team20-field-3000at-r2-coil.json
env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py build --tag r3 --out build/team20-round15/team20-field-3000at-r3-coil.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py run --tag r0 --case build/team20-round15/team20-field-3000at-r0-coil.json --out build/team20-round15/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py run --tag r1 --case build/team20-round15/team20-field-3000at-r1-coil.json --out build/team20-round15/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py run --tag r2 --case build/team20-round15/team20-field-3000at-r2-coil.json --out build/team20-round15/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py run --tag r3 --case build/team20-round15/team20-field-3000at-r3-coil.json --out build/team20-round15/records.json
env -u PYTHONPATH .venv/bin/python tools/team20_current_ladder.py analyse --records build/team20-round15/records.json
```

All solves use the unchanged pinned image, 3000 AT, tolerance 1e-5 and the 40-iteration cap.

## Round 16: the gauge test: the clearance ladder in the Lagrange gauge is also non-monotone on the completed rungs, symmetry holds to 1e-8 T, and the r3 solve hits a MUMPS memory ceiling

Measured 2026-12-27 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
40-iteration cap and a per-rung wall cap of 5400 s, with one variant only: gauge = Lagrange,
`Use Piola Transform = Logical False`, the round-14 merged-coil CoilSolver current (Desired Coil
Current 3000 A), the shipped 0.5 m Dirichlet outer wall and the round-15 ladder meshes. Records,
logs and analysis are in `build/team20-round16/` (gitignored) and were produced by
`tools/team20_gauge_ladder.py`. Geometry, `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, `deck.py` defaults, the mesher defaults and policy, the 4.5 %
field gate, the 5 % force gate, the strict `xfail`, the pinned image and all round 2 to 15 recorded
numbers are unchanged. ADR 0017 and ADR 0018 text is untouched; `docs/ROADMAP.md` is left to a later
docs PR.

### Stage 0: ladder composition, mesh identity and the Lagrange deck

The variant composes the round-14 merged-coil case with the round-2 ladder controls exactly as
round 15 did: r0 is the shipped mesh (pole element_size [0.003, 0.0025, 0.006] m, 1 clearance
layer, no override); r1, r2 and r3 set the pole x/y element size to 1.75, 1.1666666666666667 and
0.7777777777777778 mm with the z interval [0.025, 0.0266] overridden to 3, 5 and 7 layers. The
composed meshes reproduce the round-2 counts exactly: r0 68 850 hexes / 74 060 nodes; r1 99 640 /
106 272; r2 147 392 / 156 000; r3 235 467 / 247 312. Axis line counts are 46/35/46, 54/41/48,
65/48/50 and 82/58/52; merged coil cells are 9 750 / 13 250 / 17 750 / 24 500; the cell size range
is [0.0001, 0.145] m on every rung; actual clearance layers are 1 / 3 / 5 / 7; merged coil volume is
3.964464e-4 m^3 on every rung. The Lagrange deck transform calls the round-14 `coil_current_sif`
with `gauge="lagrange"` and validates every marker before a solve: the CoilSolver block is present
(Desired Coil Current 3000.0, Coil Normal(3) = 0 0 1, Normalize Coil Current False, Calculate
Elemental Fields True, Use Elemental CoilCurrent True), `Equation = 2` sits on the coil body,
`Equation 2` carries `Active Solvers(4) = 1 2 3 4`, `Fix Input Current Density = Logical false`,
`Use Tree Gauge = Logical False`, `Use Lagrange Gauge = Logical True`, `Use Piola Transform =
Logical False`, no tree-gauge marker remains, and the coil Body Force is removed. The build refuses
the shipped example path and its directory, and the solve is env-gated behind
`MAGWAVE_TEAM20_SOLVE=1`.

### Stage 1: r0 in the Lagrange gauge: reproducibility pin and face quadrature

One r0 solve (shipped B0 mesh, 7 nonlinear iterations, residual 3.783e-06, wall 611.7 s, loop
current 3000.000000 A) reproduces the round-14 B0 Lagrange record exactly: `Fz` (9,5) -82.417779 N,
`pole_exact_bz` -1.768113 T, U 0.475263 J, W' 1.147218 J, m_x +2.171488e-13 A m^2, symmetry mean
1.274903e-14 T. All six pin deltas read 0.000000e+00 (tolerances 1e-3 N, 1e-5 T, 1e-5 J, 1e-5 J,
1e-9 A m^2, 1e-9 T), so the pin status is PIN OK with no drift. The same solve evaluates the
round-3 quadrature list; the tree column is the round-15 record on the same mesh, quoted unchanged.
The (65,33) row is the explicit (65,33) setting, which equals the (33,17) setting's own refined
pair.

| samples | samples/face | tree round 15 Fz (N) | Lagrange Fz (N) | Lagrange - tree (N) | successive rel change (%) | own quad rel delta (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | 45 | -82.626307 | -82.417779 | +0.208528 | n/a | 3.0803 |
| (13,7) | 91 | -79.858976 | -79.665990 | +0.192986 | 3.4542 | 5.8954 |
| (17,9) | 153 | -80.138520 | -79.954910 | +0.183610 | 0.3614 | 8.8354 |
| (21,11) | 231 | -82.637244 | -82.443255 | +0.193989 | 3.0183 | 5.9134 |
| (25,13) | 325 | -84.850560 | -84.656855 | +0.193706 | 2.6148 | 3.0387 |
| (33,17) | 561 | -87.944101 | -87.703865 | +0.240236 | 3.4742 | 0.5589 |
| (65,33) | 2145 | -88.414661 | -88.196777 | +0.217885 | 0.5589 | 6.4832 |

The Lagrange sequence is non-monotone: -82.417779, -79.665990, -79.954910, -82.443255, -84.656855,
-87.703865 and -88.196777 N. The (33,17) to (65,33) change is 0.5589 % (round-15 tree 0.5322 %),
below the 1 % settle level, but the monotone arm fails, so quadrature settled is false in the
Lagrange gauge too. Each Lagrange setting sits 0.18 to 0.24 N from the tree value on the same mesh,
including (9,5) at 0.2524 %.

### Stage 2: clearance ladder in the Lagrange gauge

r0 is the Stage 1 solve; r1 and r2 solved on the pinned image in the Lagrange gauge with the
CoilSolver current at 3000 AT, Dirichlet outer wall, tolerance 1e-5 and cap 40 (6 and 7 iterations,
residuals 6.078e-06 and 4.341e-06, walls 744.4 s and 1684.4 s). r3 did not produce a field. After
53.15 s the WhitneyAVSolver direct MUMPS factorisation returned
`** ERROR RETURN ** FROM DMUMPS INFO(1)=  -13` with `** INFO(2)=           -4211` and then
`INFO(1) = -3` with `INFO(2) = 3`: the factorisation asked for about 4.2 GB more memory than the
23.36 GiB host could supply. Elmer logged `ComputeChange: NS (ITER=1) (NRM,RELC): ( 0.0000000
0.0000000 ) :: mgdyn`, wrote an all-zero field VTU (magnetic energy 4.2e-17 J, steel moment 0) and
exited 0. The CoilSolver step itself completed normally on r3 (loop current 3000.000000 A, div L1
7873.305 A, matching the round-15 tree r3 current diagnostics). The zero-field exit is recorded as
a ceiling, not a converged solve: r3 `converged=False`, `ceiling_reason="linear_solver_failed:
** ERROR RETURN ** FROM DMUMPS INFO(1)= -13 (INFO(2)= -4211)"`. No solver setting, tolerance, cap
or mesh was weakened, and the ladder is analysed on the three rungs that completed (r0, r1, r2).
The completed solves total 3040.5 s of wall time.

| rung | side (mm) | gap layers | hexes | nodes | iters | residual | wall (s) | converged | pole_exact_bz (T) | pole 9x5 (T) | pole 17x9 (T) | yoke_mean_Bz (T) | P1 Bz (T) | P2 Bz (T) | Fz 9x5 (N) | Fz 17x9 (N) | Fz 33x17 (N) | Fz 65x33 (N) | nodal Fz (N) | U (J) | W' (J) | sym mean (T) | sym max (T) | m_x (A m^2) | loop current (A) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r0 | shipped (3.0 x 2.5) | 1 | 68 850 | 74 060 | 7 | 3.783e-06 | 611.7 | True | -1.768113 | -1.768112 | -1.768283 | +0.397382 | -0.862302 | -0.513962 | -82.417779 | -79.954910 | -87.703865 | -88.196777 | -97.086500 | 0.475263 | 1.147218 | 1.275e-14 | 3.106e-12 | +2.171e-13 | 3000.000000 |
| r1 | 1.7500 | 3 | 99 640 | 106 272 | 6 | 6.078e-06 | 744.4 | True | -1.836463 | -1.883288 | -1.865764 | +0.422735 | -0.880958 | -0.532169 | -69.699652 | -64.938607 | -85.027556 | -74.887634 | -96.858110 | 0.473809 | 1.151828 | 1.114e-08 | 1.134e-06 | +3.168e-12 | 3000.000000 |
| r2 | 1.1667 | 5 | 147 392 | 156 000 | 7 | 4.341e-06 | 1684.4 | True | -1.875709 | -2.054761 | -1.876100 | +0.423521 | -0.876649 | -0.550450 | -84.476245 | -90.821109 | -93.203644 | -97.750049 | -96.847260 | 0.473030 | 1.153057 | 6.043e-09 | 5.821e-07 | -2.996e-12 | 3000.000000 |
| r3 | 0.7778 | 7 | 235 467 | 247 312 | 1 | n/a | 53.2 | False | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

CEILING RUNG: r3 (`converged=False`, `ceiling_reason="linear_solver_failed: ** ERROR RETURN **
FROM DMUMPS INFO(1)= -13 (INFO(2)= -4211)"`); every field value is None in the record.

Maxwell `pole_force_box` per-face contributions at (9,5), (17,9), (33,17) and (65,33) for r0, r1
and r2 (newtons):

| face | r0 9x5 | r0 17x9 | r0 33x17 | r0 65x33 | r1 9x5 | r1 17x9 | r1 33x17 | r1 65x33 | r2 9x5 | r2 17x9 | r2 33x17 | r2 65x33 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| z_min | -83.846796 | -80.294986 | -81.266511 | -80.982083 | -85.120875 | -85.184421 | -85.217522 | -85.052417 | -80.724824 | -83.469223 | -84.686031 | -84.479069 |
| z_max | +0.434817 | +0.388945 | +0.421274 | +0.410326 | +0.380953 | +0.395877 | +0.386845 | +0.381204 | +0.389032 | +0.377347 | +0.379340 | +0.380645 |
| x_min | +1.026720 | +1.172093 | -0.634373 | -0.135434 | +3.119357 | +4.093418 | +0.211316 | +2.395968 | -0.219065 | -0.596222 | -1.123832 | -1.554694 |
| x_max | +1.026720 | +1.172093 | -0.634373 | -0.135434 | +3.119357 | +4.093418 | +0.211316 | +2.395968 | -0.219065 | -0.596222 | -1.123832 | -1.554694 |
| y_min | -0.529619 | -1.196527 | -2.794941 | -3.677076 | +4.400778 | +5.831550 | -0.309755 | +2.495822 | -1.851162 | -3.268395 | -3.324644 | -5.271118 |
| y_max | -0.529619 | -1.196527 | -2.794941 | -3.677076 | +4.400778 | +5.831551 | -0.309755 | +2.495822 | -1.851162 | -3.268395 | -3.324644 | -5.271118 |
| total | -82.417779 | -79.954910 | -87.703865 | -88.196777 | -69.699652 | -64.938607 | -85.027556 | -74.887634 | -84.476245 | -90.821109 | -93.203644 | -97.750049 |

The paired faces x_min and x_max, and y_min and y_max, are equal to every printed digit on every
completed rung, against the tree gauge's left-right difference (for example r0 (9,5) x_min
+1.030027 against x_max +1.030070 N). The Lagrange solution is mirror-symmetric in the stress
surface sums as well as in the nodal field.

Statement field probes P1 (0, 0, 0.02575) and P2 (0.0125, 0.005, 0.02575). The statement tabulates
P1/P2 as magnitudes (0.84 T and 0.63 T) while the model's gap Bz is signed negative, so the 5 %
test is applied to abs(Bz) and the signed raw Bz is recorded alongside. Signed deviations below are
abs(Bz) - measured.

| rung | P1 Bz (T) | abs(P1) (T) | P1 abs dev (T) | P1 rel (%) | P2 Bz (T) | abs(P2) (T) | P2 abs dev (T) | P2 rel (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r0 | -0.862302 | 0.862302 | +0.022302 | +2.6550 | -0.513962 | 0.513962 | -0.116038 | -18.4187 |
| r1 | -0.880958 | 0.880958 | +0.040958 | +4.8760 | -0.532169 | 0.532169 | -0.097831 | -15.5287 |
| r2 | -0.876649 | 0.876649 | +0.036649 | +4.3629 | -0.550450 | 0.550450 | -0.079550 | -12.6270 |

The measured yoke mean Bz of 0.36 T is exceeded on every completed rung: +0.397382, +0.422735 and
+0.423521 T (+10.38 %, +17.43 % and +17.64 %). Coil current divergence diagnostics (cell-face-flux
measure), identical to the round-15 tree records on the same meshes because the CoilSolver current
does not depend on the gauge:

| rung | max abs(div) (A/m^3) | div L1 (A) | div net (A) | max abs(div*V) (A) | face-jump L1 (A) |
| --- | ---: | ---: | ---: | ---: | ---: |
| r0 | 2.435722e+08 | 6409.050 | 3.375e-14 | 7.906 | 37727.111 |
| r1 | 3.342320e+08 | 6860.806 | -4.974e-14 | 8.136 | 37857.520 |
| r2 | 5.299904e+08 | 7410.549 | 7.522e-14 | 8.601 | 38000.824 |

The loop-current check passes on r0, r1 and r2 (3000.000000 A within 3000.0 +/- 1e-3 A) and the
mid-arm cuts stay +3000 / -3000 / -3000 / +3000 A; r3 is skipped as a ceiling. Symmetry holds to
machine precision on the completed rungs in the Lagrange gauge: paired mean/max abs(Bx +
Bx_mirrored) is 1.274903e-14 / 3.106126e-12 T at r0, 1.114315e-08 / 1.133909e-06 T at r1 and
6.043320e-09 / 5.820586e-07 T at r2, with m_x +2.171488e-13, +3.168159e-12 and -2.996515e-12 A m^2.
The same meshes in the tree gauge read 6.837264e-04 T (r0), 6.801549e-04 T (r1), 1.865297e-03 T
(r2) and 5.450271e-02 T (r3).

### Tree-vs-Lagrange contrast per rung

The round-14 r0 gap was 0.25 % in Fz and 0.006 % in pole field. On the completed rungs the gap does
not grow with refinement: it stays below 0.5 % in Fz and below 0.01 % in pole field, and the
largest force gap is at r1, not at the finest rung. r3 has no Lagrange measurement because of the
solver ceiling.

| rung | tree Fz (9,5) (N) | Lagrange Fz (9,5) (N) | L - T (N) | force_rel (%) | tree pole_exact_bz (T) | Lagrange pole_exact_bz (T) | L - T (T) | field_rel (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r0 | -82.626307 | -82.417779 | +0.208528 | 0.2524 | -1.768218 | -1.768113 | +0.000104 | 0.0059 |
| r1 | -69.995898 | -69.699652 | +0.296246 | 0.4232 | -1.836525 | -1.836463 | +0.000062 | 0.0034 |
| r2 | -84.606235 | -84.476245 | +0.129990 | 0.1536 | -1.875751 | -1.875709 | +0.000042 | 0.0022 |
| r3 | -68.785611 | n/a | n/a | n/a | -1.761769 | n/a | n/a | n/a |

The r3 Lagrange gauge was not measured (CEILING: `linear_solver_failed`), so the r3 symmetry loss
recorded in round 15 in the tree gauge (mean 5.450271e-02 T, max 2.755609 T, m_x -3.705779 A m^2)
could not be tested in the Lagrange gauge. Whether that r3 symmetry break is gauge-specific or mesh
specific remains open. Hypothesis only, recorded here and not tested this round: because the
Lagrange gauge removes the tree-gauge DOF nullspace and honours the outer-wall constraint to machine
precision, yet the completed r1/r2 ladder still swings by 17.5 %, the non-convergence on r0 to r2 is
more consistent with the steel nonlinearity and the air-gap discretisation response than with the
gauge; no cause is claimed and no fix is attempted.

### Decision-rule arithmetic and verdicts

The rule was declared before the runs: the tree gauge was the cause of the ladder non-convergence if
the Lagrange ladder is monotone or shows an observed order (convergence ratio > 0, order >= 1) with
the two finest rungs <= 5 % of the finest value apart (Richardson limit F_inf reported against
54.4 N), the round-15 tree ladder being non-monotone (ratio -0.923499); the gauge is not the cause
if the Lagrange ladder is also non-monotone (ratio <= 0) or the two finest rungs differ by more than
5 %; and the ladder is analysed on the rungs that completed.

At (9,5) the completed rungs read `F`(r0) = -82.417779 N, `F`(r1) = -69.699652 N and `F`(r2) =
-84.476245 N: the ladder is non-monotone (rise from r0 to r1, fall from r1 to r2). The r1, r2 and
r3 convergence ratio, the observed order and the Richardson limit are not computable because r3 is
a solver ceiling. The two finest completed rungs, r1 and r2, differ by 14.776593 N, 17.4920 % of the
finest completed value 84.476245 N, above the 5 % limit; the spread over the completed r1 to r2
mean 77.087949 N is 14.776593 N, 19.1685 %. The finest completed value -84.476245 N is 55.29 %
above 54.4 N (r0 +51.50 %, r1 +28.12 %). At (33,17) the completed rungs read -87.703865, -85.027556
and -93.203644 N, also non-monotone, with r1 and r2 8.7723 % apart; at (65,33) they read -88.196777,
-74.887634 and -97.750049 N, non-monotone, with r1 and r2 23.3886 % apart. Verdict: **the gauge is
not the cause** of the clearance-ladder non-convergence on the completed rungs, by the second arm
of the rule (non-monotone ladder and the two finest completed rungs more than 5 % apart), with r3
recorded as a solver ceiling rather than a measurement.

`pole_exact_bz` reads -1.768113, -1.836463 and -1.875709 T on r0 to r2, distances from -1.75 T of
1.0350 %, 4.9407 % and 7.1834 %. The finest completed rung r2 is outside the 4.5 % field gate, and
the rung spread about it is (max - min)/abs(finest) = 0.107596 / 1.875709 = 5.7363 %, above the
5 % arm. Verdict: **field not converged** on the completed rungs; r3 not measured.

At the finest completed rung r2 the gap probes read abs(P1) 0.876649 T (4.3629 % above 0.84 T,
signed deviation +0.036649 T) and abs(P2) 0.550450 T (12.6270 % below 0.63 T, signed deviation
-0.079550 T). Verdict: **gap field does not match** the measurement. P1 is inside 5 % on r0 to r2
(+2.6550 %, +4.8760 %, +4.3629 %); P2 is low on every completed rung (-18.4187 %, -15.5287 %,
-12.6270 %).

Symmetry holds on every completed rung in the Lagrange gauge (mean <= 1.0e-3 T and abs(m_x) <=
1.0 A m^2: 1.275e-14 T and +2.171e-13 A m^2 at r0, 1.114e-08 T and +3.168e-12 A m^2 at r1, 6.043e-09
T and -2.997e-12 A m^2 at r2). The r3 symmetry loss is not measured in the Lagrange gauge because
r3 is a solver ceiling, so this round does not attribute the round-15 r3 symmetry loss to the gauge
or exclude the gauge.

### What this settles for the force gate

The gauge is not the cause of the clearance-ladder non-convergence on the rungs that completed. In
the Lagrange gauge the ladder is non-monotone (r0 -82.417779 N, r1 -69.699652 N, r2 -84.476245 N),
the two finest completed rungs are 17.49 % apart, and the force sits 28.1 % to 55.3 % above 54.4 N,
the same picture as the tree gauge within 0.43 %. Switching the gauge restores mirror symmetry on
r0 to r2 to 1.2e-08 T or better (against 6.8e-04 to 1.9e-03 T in the tree gauge) and moves the
force by at most 0.42 %, consistent with round 14. It does not converge the ladder, does not move
the force toward 54.4 N, does not bring the r2 pole field inside 4.5 % (7.18 %, spread 5.74 %), and
does not fix P2 (-12.63 % at r2) or the yoke (+17.64 % at r2). The r3 rung could not be measured in
the Lagrange gauge: the direct MUMPS factorisation of the 247 312-node Lagrange system exceeded the
23.36 GiB host memory (DMUMPS INFO(1) = -13, INFO(2) = -4211), so the round-15 r3 symmetry loss
remains unattributed and the r3 force in either gauge remains unmeasured by this round. The 5 %
force gate [51.68, 57.12] N and the strict `xfail` on `test_team20_force_gate_at_3000at` stay open
and unchanged. No default change is made: `examples/team20-field-3000at.json`,
`src/magwave/engines/elmer/force.py`, `deck.py`'s default output (`Fix Input Current Density =
Logical false`, tree gauge, `AV {e} = 0`), the mesher defaults and policy, the device geometry,
both gates, the strict `xfail`, the pinned image, ADR 0017, ADR 0018 and every round 2 to 15
recorded number are unchanged; the hypothesis lives only here, and ROADMAP is left to a later docs
PR.

- **The gauge ladder variant and validator reuse the round-15 ladder composition and pin every rung's mesh identity.** r0 68 850 / 74 060, r1 99 640 / 106 272, r2 147 392 / 156 000 and r3 235 467 / 247 312 hexes/nodes, axis counts 46/35/46, 54/41/48, 65/48/50 and 82/58/52, coil cells 9 750 / 13 250 / 17 750 / 24 500, cell size [0.0001, 0.145] m, clearance layers 1 / 3 / 5 / 7, coil volume 3.964464e-4 m^3.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_gauge_ladder_composition_and_mesh_identity_pins
- **The variant guards preserve the shipped device and refuse bad variants and the shipped example path.** One merged `coil` region with the four shipped boxes, coil element_size [0.004]*3 and zero current_density; diffs stay inside `assembly.regions`; build and run refuse the example path and its directory.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_variant_guards_and_example_path_refusals
- **The Lagrange SIF transform is pure, calls the round-14 transform and validates every gauge and CoilSolver marker.** Tree False, Lagrange True, Piola False, CoilSolver block, Equation 2 on the coil body, Active Solvers(4) = 1 2 3 4, Fix Input Current Density Logical false, Use Elemental CoilCurrent True, no Body Force; a tree-gauge deck, a Piola True deck and missing markers are rejected; the shipped example bytes and deck defaults stay unchanged.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_lagrange_deck_transform_purity_and_validation
- **The quadrature lists, successive-delta arithmetic and tree-vs-Lagrange contrast arithmetic are pinned.** The Stage 1 list is the seven round-3 settings, the Stage 2 record list is (9,5), (17,9), (33,17) and (65,33); the round-15 tree (33,17) to (65,33) delta is 0.5322 %; the contrast computes force_rel and field_rel against the round-15 tree reference and detects a growing gap.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_quadrature_lists_deltas_and_contrast_arithmetic
- **The convergence-ratio, Richardson and gauge-cause verdict thresholds are pinned at their exact boundaries.** Monotone or ratio > 0 with order >= 1 and the two finest rungs <= 5 % (inclusive) is the cause; non-monotone, ratio <= 0, ratio 1 invalid, F2 - F3 = 0 undefined, and above 5 % is not the cause; the gap thickness ratio r_h 1.4 and side ratio 1.5 Richardson arithmetic is checked by hand against 54.4 N.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_richardson_and_gauge_cause_verdict_thresholds
- **The field and gap-probe verdict thresholds are pinned at their exact boundaries.** Finest pole field within 4.5 % of -1.75 T, rung spread about the finest <= 5 % inclusive, P1 and P2 magnitude bands 0.798 to 0.882 T and 0.5985 to 0.6615 T inclusive, missing probes None.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_field_and_probe_thresholds
- **The symmetry verdict thresholds are pinned at their exact boundaries.** Mean <= 1.0e-3 T and abs(m_x) <= 1.0 A m^2 inclusive per rung; a lost r3 reports the symmetry loss is not the gauge; all-rung machine precision reports the tree r3 loss as gauge-specific.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_symmetry_verdict_thresholds
- **The r0 reproducibility pin reports PIN OK within tolerance and DRIFT beyond it.** The six deltas against the round-14 B0 Lagrange record and their tolerances are evaluated without raising or tuning.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_reproducibility_pin_evaluation_and_drift
- **The loop-current check passes within 3000.0 +/- 1e-3 A inclusive and the divergence diagnostics are carried into the analysis.** 3000.01 A and 2742.9 A fail.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_loop_current_and_divergence_checks
- **The record formatter prints every section and handles ceiling records as n/a with the ceiling reason.** Missing fields never crash the formatter.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_format_record_block_and_ceiling_record
- **The analyser prints the pin, quadrature, ladder, contrast, field, probe, loop-current and verdict sections for complete and partial records.** Missing rungs print explicit MISSING RUNG lines.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_analyse_output_full_and_partial
- **The runner validates before the env gate, enforces the wall cap and records Docker failures.** Unset MAGWAVE_TEAM20_SOLVE returns 3 without Docker contact, invalid input returns 1 first, a subprocess timeout records a ceiling record and attempts container cleanup, and a non-ceiling failure returns 1.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_env_gate_validation_order_wall_cap_and_docker_failures
- **The r0 run path records the six pin-delta fields and the Lagrange gauge markers in the record.** The pin deltas are None on r1 to r3 and populated on r0.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_run_rung_r0_records_pin_fields
- **The CLI help paths, missing-argument exit codes and analyse error paths are pinned.** Missing file, bad JSON, empty list, wrong study and example-path builds exit non-zero with ERROR on stderr.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_cli_paths_and_errors
- **The shipped example and deck defaults stay byte-identical after the tool runs.**
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_shipped_example_bytes_unchanged
- **The solver-failure log parser extracts the DMUMPS error line with its INFO values and returns None on a clean log.**
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_solver_failure_from_log
- **The zero-field detector flags an all-zero nodal B field and rejects non-finite input.**
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_is_null_field
- **A solver failure on exit code 0 and an all-zero field solution are recorded as ceiling records, not converged solves.** Returncode is preserved, final residual is None, and the ceiling reason names the DMUMPS error or the zero field.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_run_rung_solver_failure_and_zero_field_ceilings
- **The analyser treats a ceiling rung as not completed.** Ceiling rungs print CEILING RUNG and n/a, are excluded from numeric contrast, field, probe, symmetry and loop-current aggregates, the ratio/Richardson block reports the missing rung with its ceiling reason, and both the ceiling-r3 and all-completed verdict paths are pinned.
  -- enforced-by: tests/test_team20_gauge_ladder.py::test_analyse_ceiling_r3_and_all_completed_paths
- **The force gate stays open and the strict xfail stays with it.**
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Stage 0 reproduces the round-2 ladder mesh identity and the Lagrange deck markers and refuses the example path.** r0 to r3 hexes and nodes match the round-2 counts; the Lagrange deck carries the CoilSolver block, Equation 2, Active Solvers(4) = 1 2 3 4, Use Lagrange Gauge True, Use Piola Transform False and no Body Force; the build refuses examples/ and the solve is env-gated.
  -- prose-only: measured mesh-identity and deck-marker guard on the Lagrange-gauge rungs; reported, not asserted in CI
- **Stage 1 reproduces the round-14 B0 Lagrange record exactly.** Fz -82.41777916693293 N, pole_exact_bz -1.768113336133054 T, U 0.4752628 J, W' 1.147218 J, m_x +2.1714878159495576e-13 A m^2 and symmetry mean 1.2749028437724169e-14 T, all six pin deltas 0.0; 7 iterations, residual 3.783e-06, wall 611.7 s.
  -- prose-only: measured r0 Lagrange solve on the pinned image; reported, not asserted in CI
- **Stage 1 records the Lagrange face quadrature table and the not-settled verdict.** Lagrange -82.417779 / -79.665990 / -79.954910 / -82.443255 / -84.656855 / -87.703865 / -88.196777 N against round-15 tree -82.626307 / -79.858976 / -80.138520 / -82.637244 / -84.850560 / -87.944101 / -88.414661 N; (33,17) to (65,33) 0.5589 % against 0.5322 % tree; non-monotone, so not settled.
  -- prose-only: measured single-solve quadrature sweep on the pinned image; reported, not asserted in CI
- **Stage 2 records the Lagrange ladder r0 to r2 and the r3 MUMPS ceiling.** r1/r2 Fz(9,5) -69.699652 / -84.476245 N, pole -1.836463 / -1.875709 T, nodal -96.858110 / -96.847260 N, U 0.473809 / 0.473030 J, W' 1.151828 / 1.153057 J, walls 744.4 / 1684.4 s; r3 recorded as a ceiling with DMUMPS INFO(1) = -13, INFO(2) = -4211, INFO(1) = -3, INFO(2) = 3 and all fields None.
  -- prose-only: measured TEAM 20 Lagrange ladder solves on the pinned image; reported, not asserted in CI
- **The gap-probe table and the mismatch verdict are recorded.** abs(P1)/abs(P2) 0.862302 / 0.513962 T at r0, 0.880958 / 0.532169 T at r1 and 0.876649 / 0.550450 T at r2 against 0.84 / 0.63 T; P2 is low on every completed rung by 12.6 to 18.4 % and P1 is within 5 % on all three; the yoke mean Bz exceeds 0.36 T by 10.38 to 17.64 %.
  -- prose-only: measured probe and yoke values from the ladder records; reported, not asserted in CI
- **The loop-current pass and divergence diagnostics are recorded on every completed rung.** Loop current 3000.000000 A on r0 to r2; div L1 6409.050 / 6860.806 / 7410.549 A, max abs(div) 2.435722e+08 / 3.342320e+08 / 5.299904e+08 A/m^3, net flux 3.375e-14 / -4.974e-14 / 7.522e-14 A, face-jump L1 37727.111 / 37857.520 / 38000.824 A; r3 skipped as a ceiling.
  -- prose-only: measured current diagnostics on the pinned image; reported, not asserted in CI
- **The tree-vs-Lagrange contrast is recorded per rung and does not grow with refinement.** Gap 0.2524 % / 0.4232 % / 0.1536 % in Fz and 0.0059 % / 0.0034 % / 0.0022 % in pole field on r0 to r2; r3 has no Lagrange measurement.
  -- prose-only: measured gap between the round-15 tree records and the round-16 Lagrange records; reported, not asserted in CI
- **The symmetry contrast is recorded and the r3 symmetry question stays open.** Lagrange symmetry mean/max 1.274903e-14 / 3.106126e-12 T (r0), 1.114315e-08 / 1.133909e-06 T (r1) and 6.043320e-09 / 5.820586e-07 T (r2) with m_x +2.171488e-13, +3.168159e-12 and -2.996515e-12 A m^2; the round-15 tree r3 loss (mean 5.450271e-02 T, max 2.755609 T, m_x -3.705779 A m^2) is untested in the Lagrange gauge because r3 is a solver ceiling; the hypothesis is recorded only here.
  -- prose-only: measured symmetry diagnostic from the ladder records; reported, not asserted in CI
- **The ratio, spread and verdicts are recorded per the pre-declared rule.** Completed ladder at (9,5) -82.417779 / -69.699652 / -84.476245 N, non-monotone, ratio and Richardson not computable (r3 ceiling), two finest completed rungs 17.4920 % apart, spread 19.1685 % of the completed mean, finest 55.29 % above 54.4 N; verdict the gauge is not the cause on the completed rungs. Field not converged (r2 7.1834 %, spread 5.7363 %), probes do not match (P1 +4.3629 %, P2 -12.6270 %), symmetry holds on completed rungs.
  -- prose-only: measured decision-rule arithmetic from the round-16 records; reported, not asserted in CI
- **The force gate stays unchanged and the closing disposition is recorded.** No default change, no gate move, no re-baseline of rounds 2 to 15, ADR 0017 and ADR 0018 untouched, ROADMAP left to a later docs PR, the hypothesis recorded only in this ADR.
  -- prose-only: closing disposition of the round-16 measurement; reported, not asserted in CI

Round-16 commands (each run from the repository root; the solves are env-gated):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py build --tag r0 --out build/team20-round16/r0-case.json
env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py build --tag r1 --out build/team20-round16/r1-case.json
env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py build --tag r2 --out build/team20-round16/r2-case.json
env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py build --tag r3 --out build/team20-round16/r3-case.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py run --tag r0 --case build/team20-round16/r0-case.json --out build/team20-round16/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py run --tag r1 --case build/team20-round16/r1-case.json --out build/team20-round16/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py run --tag r2 --case build/team20-round16/r2-case.json --out build/team20-round16/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py run --tag r3 --case build/team20-round16/r3-case.json --out build/team20-round16/records.json
env -u PYTHONPATH .venv/bin/python tools/team20_gauge_ladder.py analyse --records build/team20-round16/records.json
```

All solves use the unchanged pinned image, 3000 AT, tolerance 1e-5, the 40-iteration cap and the
5400 s per-rung wall cap.

## Round 17: stress-surface quadrature in the Lagrange gauge: commensurate sampling settles the gap faces, side faces stay non-monotone, and the surface force misses the nodal force

Measured 2026-12-27 at 3000 AT on the pinned image
(`sha256:c8c887f659d01b358e4a28bc550106e8d0ad16d0b2988fec96d207b9f44c3d17`), tolerance 1e-5,
40-iteration cap and 5400 s per-rung wall cap, with one variant only: the round-16 Lagrange gauge
(`Use Lagrange Gauge = Logical True`, `Use Piola Transform = Logical False`), the divergence-free
merged-coil CoilSolver current (3000 A), the shipped 0.5 m Dirichlet outer wall and rungs r0, r1
and r2 (r3 remains the round-16 MUMPS memory ceiling and is out of scope). Study outputs are in
`build/team20-round17/` (gitignored) and were produced by `tools/team20_stress_quadrature.py`,
covered by 16 unit tests in `tests/test_team20_stress_quadrature.py`. Geometry,
`examples/team20-field-3000at.json`, `src/magwave/engines/elmer/force.py` (including its default
surface, sampling and nodal-force definition), `deck.py` defaults, the mesher defaults and policy,
the 4.5 % field gate, the 5 % force gate, the strict `xfail` on `test_team20_force_gate_at_3000at`,
the pinned image, the stress box definition and all round 2 to 16 recorded numbers are unchanged.
ADR 0017 and ADR 0018 text is untouched, `docs/ROADMAP.md` is left to a later docs PR, and the
hypothesis recorded below lives only in this ADR.

### Stage 0: mesh identity, Lagrange deck and quadrature lists

The rung meshes reproduce the round-2 counts exactly: r0 has 68 850 hexes and 74 060 nodes (axis
lines 46/35/46, coil cells 9 750, 1 clearance layer, pole `element_size` [0.003, 0.0025, 0.006] m);
r1 has 99 640 hexes and 106 272 nodes (axis lines 54/41/48, coil cells 13 250, 3 clearance layers,
pole x/y 1.75 mm with z [0.025, 0.0266] overridden to 3 layers); r2 has 147 392 hexes and 156 000
nodes (axis lines 65/48/50, coil cells 17 750, 5 clearance layers, pole x/y 1.1667 mm with z
[0.025, 0.0266] overridden to 5 layers). Every rung keeps cell size range [0.0001, 0.145] m and
merged coil volume 3.964464e-4 m^3. The Lagrange SIF transform validation reuses round 16: tree
False, Lagrange True, Piola False, CoilSolver block, Equation 2 on the coil body,
`Active Solvers(4) = 1 2 3 4`, `Fix Input Current Density = Logical false`,
`Use Elemental CoilCurrent = Logical True` and no Body Force. The build subcommand refuses
`examples/` and the shipped example path, and the run subcommand is env-gated behind
`MAGWAVE_TEAM20_SOLVE=1` (unset returns SKIP exit 3 without touching Docker).

The uniform quadrature list spans nine settings: `(9,5)`, `(13,7)`, `(17,9)`, `(21,11)`, `(25,13)`,
`(33,17)`, `(65,33)`, `(129,65)` and `(257,129)`, where every face receives the same `(nx, ny)`
grid. The stress box (`pole_force_box`) has bounds x (-0.0145, 0.0145) m (29 mm), y (-0.007, 0.007)
m (14 mm) and z (0.0258, 0.127) m (101.2 mm): the gap faces `z_min`/`z_max` span 29 x 14 mm, the x
faces span y 14 x z 101.2 mm and the y faces span x 29 x z 101.2 mm. At uniform `(9,5)` the gap
face spacing is 3.2222 x 2.8 mm while the side-face z spacing is 20.2400 mm. The commensurate
sampling fixes that spacing mismatch by keeping `z_min`/`z_max` at `(nx, ny)`, keeping the gap-face
spacing along each side face's shared axis and carrying it along z:
`x_min`/`x_max = (ny, ceil(Lz * ny / Ly))` and `y_min`/`y_max = (nx, ceil(Lz * nx / Lx))`. The nine
commensurate grids are: `(9,5)` z 9x5, x 5x37, y 9x32 (total 1 036 samples, max spacing 3.2222 mm);
`(13,7)` z 13x7, x 7x51, y 13x46 (2 092, 2.2308 mm); `(17,9)` z 17x9, x 9x66, y 17x60 (3 534,
1.7059 mm); `(21,11)` z 21x11, x 11x80, y 21x74 (5 330, 1.3810 mm); `(25,13)` z 25x13, x 13x94, y
25x88 (7 494, 1.1600 mm); `(33,17)` z 33x17, x 17x123, y 33x116 (12 960, 0.8788 mm); `(65,33)` z
65x33, x 33x239, y 65x227 (49 574, 0.4462 mm); `(129,65)` z 129x65, x 65x470, y 129x451 (194 228,
0.2248 mm); `(257,129)` z 257x129, x 129x933, y 257x897 (768 078, 0.1128 mm).

### Stage 1: reproducibility pin against round 16 and single-solve cost

All three rungs reproduce the round-16 Lagrange records bit-for-bit; every pin delta reads
`+0.000000e+00` and the overall pin status is PIN OK.

| rung | quantity | measured | round-16 ref | delta | tol | status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| r0 | maxwell_force_z (N) | -82.417779 | -82.417779 | +0.000000e+00 | 1.0e-03 | PIN OK |
| r0 | pole_exact_bz (T) | -1.768113 | -1.768113 | +0.000000e+00 | 1.0e-05 | PIN OK |
| r0 | magnetic_field_energy_j (J) | 0.475263 | 0.475263 | +0.000000e+00 | 1.0e-05 | PIN OK |
| r0 | magnetic_coenergy_j (J) | 1.147218 | 1.147218 | +0.000000e+00 | 1.0e-05 | PIN OK |
| r0 | m_x (A m^2) | +2.171488e-13 | +2.171488e-13 | +0.000000e+00 | 1.0e-09 | PIN OK |
| r0 | symmetry_mean_abs_bx_plus_mirror_t (T) | 1.274903e-14 | 1.274903e-14 | +0.000000e+00 | 1.0e-09 | PIN OK |
| r1 | maxwell_force_z (N) | -69.699652 | -69.699652 | +0.000000e+00 | 1.0e-03 | PIN OK |
| r1 | pole_exact_bz (T) | -1.836463 | -1.836463 | +0.000000e+00 | 1.0e-05 | PIN OK |
| r2 | maxwell_force_z (N) | -84.476245 | -84.476245 | +0.000000e+00 | 1.0e-03 | PIN OK |
| r2 | pole_exact_bz (T) | -1.875709 | -1.875709 | +0.000000e+00 | 1.0e-05 | PIN OK |

Exact per-rung solve records and saved VTU hashes:

- r0: `Fz(9,5)` -82.41777916693293 N, `pole_exact_bz` -1.768113336133054 T, nodal -97.0865 N,
  `U` 0.4752628 J, `W'` 1.147218 J, `m_x` +2.1714878159495576e-13 A m^2, symmetry mean
  1.2749028437724169e-14 T (max 3.1061264671450317e-12 T), 7 iterations, residual 3.7833236e-06,
  solve wall 575.3 s, loop current 3000.000000 A, VTU `build/team20-round17/r0.vtu` sha256
  `4e3eccdb241ee2aae16b08ec4d567fc6692f43fd228fff731aa6d2d9d37f9b0b`.
- r1: `Fz(9,5)` -69.6996524940518 N, `pole_exact_bz` -1.8364628751411953 T, nodal -96.85811 N,
  `U` 0.4738086 J, `W'` 1.151828 J, `m_x` +3.168159365494333e-12 A m^2, symmetry mean
  1.1143149103681705e-08 T (max 1.1339091017248393e-06 T), 6 iterations, residual 6.0777088e-06,
  solve wall 746.9 s, loop current 3000.000000 A, VTU `build/team20-round17/r1.vtu` sha256
  `fc23bbcc64a5aecb645fee88f3a1b7b3b8bb8dc848ad1fa06bf4333a9422aa81`.
- r2: `Fz(9,5)` -84.47624513013582 N, `pole_exact_bz` -1.8757091020984236 T, nodal -96.84726 N,
  `U` 0.4730304 J, `W'` 1.153057 J, `m_x` -2.9965151182847344e-12 A m^2, symmetry mean
  6.0433196112317215e-09 T (max 5.820586148619356e-07 T), 7 iterations, residual 4.3411408e-06,
  solve wall 1673.1 s, loop current 3000.000000 A, VTU `build/team20-round17/r2.vtu` sha256
  `706d596e724eb5696525dc2a117baa64b685a2a37c6931f76b246755f8e4f13e`.

Each rung runs one Elmer solve (total solve wall time 575.3 + 746.9 + 1673.1 = 2995.3 s). The tool
keeps the VTU and re-samples all 9 uniform plus 9 commensurate settings from that single nodal
field in 4.22 s (r0), 4.32 s (r1) and 4.27 s (r2), with no re-solve per quadrature setting.

### Uniform face-grid quadrature per rung

#### r0 (uniform)

| gap | samples/face | total | Fz (N) | z_min | z_max | x_min | x_max | y_min | y_max | succ rel (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | 45 | 270 | -82.417779 | -83.846796 | +0.434817 | +1.026720 | +1.026720 | -0.529619 | -0.529619 | n/a |
| (13,7) | 91 | 546 | -79.665990 | -80.360367 | +0.427375 | +0.906774 | +0.906774 | -0.773272 | -0.773272 | 3.4542% |
| (17,9) | 153 | 918 | -79.954910 | -80.294986 | +0.388945 | +1.172093 | +1.172093 | -1.196527 | -1.196527 | 0.3614% |
| (21,11) | 231 | 1386 | -82.443255 | -81.766801 | +0.434912 | +1.107431 | +1.107431 | -1.663115 | -1.663115 | 3.0183% |
| (25,13) | 325 | 1950 | -84.656855 | -80.631561 | +0.407168 | +0.617669 | +0.617669 | -2.833900 | -2.833900 | 2.6148% |
| (33,17) | 561 | 3366 | -87.703865 | -81.266511 | +0.421274 | -0.634373 | -0.634373 | -2.794941 | -2.794941 | 3.4742% |
| (65,33) | 2145 | 12870 | -88.196777 | -80.982083 | +0.410326 | -0.135434 | -0.135434 | -3.677076 | -3.677076 | 0.5589% |
| (129,65) | 8385 | 50310 | -82.826921 | -80.926802 | +0.408503 | +0.894809 | +0.894809 | -2.049120 | -2.049120 | 6.4832% |
| (257,129) | 33153 | 198918 | -86.700470 | -80.943443 | +0.409033 | +0.022347 | +0.022347 | -3.105378 | -3.105378 | 4.4677% |

r0 uniform summary: monotone False, finest-pair relative change 4.4677 %, converged False;
two-finest gap change -0.016110 N, sides change -3.857439 N, largest face `y_max` (-1.056258 N).

#### r1 (uniform)

| gap | samples/face | total | Fz (N) | z_min | z_max | x_min | x_max | y_min | y_max | succ rel (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | 45 | 270 | -69.699652 | -85.120875 | +0.380953 | +3.119357 | +3.119357 | +4.400778 | +4.400778 | n/a |
| (13,7) | 91 | 546 | -69.363467 | -84.588982 | +0.374836 | +2.990084 | +2.990084 | +4.435255 | +4.435255 | 0.4847% |
| (17,9) | 153 | 918 | -64.938607 | -85.184421 | +0.395877 | +4.093418 | +4.093418 | +5.831550 | +5.831551 | 6.8139% |
| (21,11) | 231 | 1386 | -63.810703 | -85.001791 | +0.370538 | +4.348367 | +4.348367 | +6.061909 | +6.061909 | 1.7676% |
| (25,13) | 325 | 1950 | -66.801588 | -85.009552 | +0.384171 | +3.919981 | +3.919981 | +4.991915 | +4.991916 | 4.4773% |
| (33,17) | 561 | 3366 | -85.027556 | -85.217522 | +0.386845 | +0.211316 | +0.211316 | -0.309755 | -0.309755 | 21.4354% |
| (65,33) | 2145 | 12870 | -74.887634 | -85.052417 | +0.381204 | +2.395968 | +2.395968 | +2.495822 | +2.495822 | 13.5402% |
| (129,65) | 8385 | 50310 | -78.441840 | -85.024325 | +0.380464 | +1.573315 | +1.573315 | +1.527695 | +1.527695 | 4.5310% |
| (257,129) | 33153 | 198918 | -76.951690 | -85.032516 | +0.380594 | +1.921473 | +1.921473 | +1.928643 | +1.928643 | 1.9365% |

r1 uniform summary: monotone False, finest-pair relative change 1.9365 %, converged False;
two-finest gap change -0.008062 N, sides change +1.498212 N, largest face `y_max` (+0.400948 N).

#### r2 (uniform)

| gap | samples/face | total | Fz (N) | z_min | z_max | x_min | x_max | y_min | y_max | succ rel (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | 45 | 270 | -84.476245 | -80.724824 | +0.389032 | -0.219065 | -0.219065 | -1.851162 | -1.851162 | n/a |
| (13,7) | 91 | 546 | -90.396431 | -85.648217 | +0.385931 | -0.346861 | -0.346861 | -2.220211 | -2.220211 | 6.5491% |
| (17,9) | 153 | 918 | -90.821109 | -83.469223 | +0.377347 | -0.596222 | -0.596222 | -3.268395 | -3.268395 | 0.4676% |
| (21,11) | 231 | 1386 | -94.455413 | -85.230013 | +0.383178 | -0.825052 | -0.825052 | -3.979237 | -3.979237 | 3.8476% |
| (25,13) | 325 | 1950 | -96.774489 | -84.367198 | +0.374464 | -1.301007 | -1.301007 | -5.089870 | -5.089870 | 2.3964% |
| (33,17) | 561 | 3366 | -93.203644 | -84.686031 | +0.379340 | -1.123832 | -1.123832 | -3.324644 | -3.324644 | 3.8312% |
| (65,33) | 2145 | 12870 | -97.750049 | -84.479069 | +0.380645 | -1.554694 | -1.554694 | -5.271118 | -5.271118 | 4.6511% |
| (129,65) | 8385 | 50310 | -94.010598 | -84.468380 | +0.380891 | -1.128044 | -1.128044 | -3.833511 | -3.833511 | 3.9777% |
| (257,129) | 33153 | 198918 | -96.159826 | -84.455342 | +0.380698 | -1.398833 | -1.398833 | -4.643758 | -4.643758 | 2.2351% |

r2 uniform summary: monotone False, finest-pair relative change 2.2351 %, converged False;
two-finest gap change +0.012845 N, sides change -2.162072 N, largest face `y_max` (-0.810247 N).

### Commensurate per-face sampling per rung

#### r0 (commensurate)

| gap | per-face counts | total | max spacing (mm) | Fz (N) | z_min | z_max | x_min | x_max | y_min | y_max | succ rel (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | z:9x5, x:5x37, y:9x32 | 1036 | 3.2222 | -91.062033 | -83.846796 | +0.434817 | -0.159540 | -0.159540 | -3.665487 | -3.665487 | n/a |
| (13,7) | z:13x7, x:7x51, y:13x46 | 2092 | 2.2308 | -88.229774 | -80.360367 | +0.427375 | -0.392398 | -0.392398 | -3.755993 | -3.755993 | 3.2101% |
| (17,9) | z:17x9, x:9x66, y:17x60 | 3534 | 1.7059 | -83.547382 | -80.294986 | +0.388945 | +0.845278 | +0.845278 | -2.665948 | -2.665948 | 5.6045% |
| (21,11) | z:21x11, x:11x80, y:21x74 | 5330 | 1.3810 | -84.309199 | -81.766801 | +0.434912 | +0.623943 | +0.623943 | -2.112598 | -2.112598 | 0.9036% |
| (25,13) | z:25x13, x:13x94, y:25x88 | 7494 | 1.1600 | -85.022767 | -80.631561 | +0.407168 | +0.322667 | +0.322667 | -2.721854 | -2.721854 | 0.8393% |
| (33,17) | z:33x17, x:17x123, y:33x116 | 12960 | 0.8788 | -86.604505 | -81.266511 | +0.421274 | -0.071091 | -0.071091 | -2.808542 | -2.808542 | 1.8264% |
| (65,33) | z:65x33, x:33x239, y:65x227 | 49574 | 0.4462 | -86.151870 | -80.982083 | +0.410326 | +0.030116 | +0.030116 | -2.820173 | -2.820173 | 0.5254% |
| (129,65) | z:129x65, x:65x470, y:129x451 | 194228 | 0.2248 | -86.313210 | -80.926802 | +0.408503 | +0.003892 | +0.003892 | -2.901347 | -2.901347 | 0.1869% |
| (257,129) | z:257x129, x:129x933, y:257x897 | 768078 | 0.1128 | -86.444954 | -80.943443 | +0.409033 | -0.002906 | -0.002906 | -2.952366 | -2.952366 | 0.1524% |

r0 commensurate summary: monotone False, finest-pair relative change 0.1524 %, converged False;
two-finest gap change -0.016110 N, sides change -0.115634 N, largest face `y_max` (-0.051019 N).

#### r1 (commensurate)

| gap | per-face counts | total | max spacing (mm) | Fz (N) | z_min | z_max | x_min | x_max | y_min | y_max | succ rel (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | z:9x5, x:5x37, y:9x32 | 1036 | 3.2222 | -74.820079 | -85.120875 | +0.380953 | +2.516899 | +2.516899 | +2.443022 | +2.443023 | n/a |
| (13,7) | z:13x7, x:7x51, y:13x46 | 2092 | 2.2308 | -77.562376 | -84.588982 | +0.374836 | +1.549329 | +1.549329 | +1.776557 | +1.776557 | 3.5356% |
| (17,9) | z:17x9, x:9x66, y:17x60 | 3534 | 1.7059 | -79.051007 | -85.184421 | +0.395877 | +1.551863 | +1.551863 | +1.316905 | +1.316905 | 1.8831% |
| (21,11) | z:21x11, x:11x80, y:21x74 | 5330 | 1.3810 | -78.191874 | -85.001791 | +0.370538 | +2.154148 | +2.154148 | +1.065542 | +1.065541 | 1.0987% |
| (25,13) | z:25x13, x:13x94, y:25x88 | 7494 | 1.1600 | -76.678210 | -85.009552 | +0.384171 | +1.928980 | +1.928980 | +2.044606 | +2.044606 | 1.9740% |
| (33,17) | z:33x17, x:17x123, y:33x116 | 12960 | 0.8788 | -79.602948 | -85.217522 | +0.386845 | +1.332169 | +1.332169 | +1.281696 | +1.281696 | 3.6742% |
| (65,33) | z:65x33, x:33x239, y:65x227 | 49574 | 0.4462 | -78.390964 | -85.052417 | +0.381204 | +1.786873 | +1.786873 | +1.353252 | +1.353252 | 1.5461% |
| (129,65) | z:129x65, x:65x470, y:129x451 | 194228 | 0.2248 | -77.986396 | -85.024325 | +0.380464 | +1.646847 | +1.646847 | +1.681885 | +1.681885 | 0.5188% |
| (257,129) | z:257x129, x:129x933, y:257x897 | 768078 | 0.1128 | -78.001821 | -85.032516 | +0.380594 | +1.658095 | +1.658095 | +1.666956 | +1.666956 | 0.0198% |

r1 commensurate summary: monotone False, finest-pair relative change 0.0198 %, converged False;
two-finest gap change -0.008062 N, sides change -0.007364 N, largest face `y_max` (-0.014930 N).

#### r2 (commensurate)

| gap | per-face counts | total | max spacing (mm) | Fz (N) | z_min | z_max | x_min | x_max | y_min | y_max | succ rel (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (9,5) | z:9x5, x:5x37, y:9x32 | 1036 | 3.2222 | -94.138699 | -80.724824 | +0.389032 | -1.702329 | -1.702329 | -5.199125 | -5.199125 | n/a |
| (13,7) | z:13x7, x:7x51, y:13x46 | 2092 | 2.2308 | -98.562457 | -85.648217 | +0.385931 | -1.500208 | -1.500208 | -5.149877 | -5.149877 | 4.4883% |
| (17,9) | z:17x9, x:9x66, y:17x60 | 3534 | 1.7059 | -93.681519 | -83.469223 | +0.377347 | -1.143314 | -1.143314 | -4.151508 | -4.151508 | 5.2101% |
| (21,11) | z:21x11, x:11x80, y:21x74 | 5330 | 1.3810 | -94.717800 | -85.230013 | +0.383178 | -1.341346 | -1.341346 | -3.594136 | -3.594136 | 1.0941% |
| (25,13) | z:25x13, x:13x94, y:25x88 | 7494 | 1.1600 | -95.633965 | -84.367198 | +0.374464 | -1.343877 | -1.343877 | -4.476738 | -4.476738 | 0.9580% |
| (33,17) | z:33x17, x:17x123, y:33x116 | 12960 | 0.8788 | -95.163340 | -84.686031 | +0.379340 | -1.279106 | -1.279106 | -4.149218 | -4.149218 | 0.4945% |
| (65,33) | z:65x33, x:33x239, y:65x227 | 49574 | 0.4462 | -95.053139 | -84.479069 | +0.380645 | -1.326321 | -1.326321 | -4.151036 | -4.151036 | 0.1159% |
| (129,65) | z:129x65, x:65x470, y:129x451 | 194228 | 0.2248 | -95.382008 | -84.468380 | +0.380891 | -1.300633 | -1.300633 | -4.346626 | -4.346626 | 0.3448% |
| (257,129) | z:257x129, x:129x933, y:257x897 | 768078 | 0.1128 | -95.430923 | -84.455342 | +0.380698 | -1.305058 | -1.305058 | -4.373081 | -4.373081 | 0.0513% |

r2 commensurate summary: monotone False, finest-pair relative change 0.0513 %, converged False;
two-finest gap change +0.012845 N, sides change -0.061760 N, largest face `y_max` (-0.026455 N).

### Convergence arithmetic and verdicts

The pre-declared decision rule (`PREDECLARED_RULE_TEXT` in `tools/team20_stress_quadrature.py`):

> Surface integral converged if the successive relative change between the two finest settings (and
> between the finest commensurate setting and its next-finer pair) is <= 1 % and the sequence is
> monotone; report the converged value Fc in N. Estimators agree if |Fc - F_nodal| / |F_nodal| <=
> 1 %. If they do not, record the gap and which faces carry it (gap face vs sides). Report Fc
> against 54.4 N at each rung and the rung-to-rung spread of Fc; the 5 % force gate [51.68, 57.12]
> N and the strict xfail on test_team20_force_gate_at_3000at stay unchanged whatever the numbers
> read (a pass inside the band is recorded, not applied); the field gate (-1.75 T, 4.5 %) is
> unchanged. If the sweep shows the per-face sampling cannot converge within the list, say so and
> record the ceiling - do not tune toward 54.4 N and do not narrow the box.

Every rung is NOT CONVERGED because both the uniform and commensurate sequences are non-monotone,
even though the commensurate finest-pair relative changes sit well below the 1 % threshold:

- r0: NOT CONVERGED; uniform finest -86.700470 N (finest-pair 4.4677 %, monotone False),
  commensurate finest -86.444954 N (finest-pair 0.1524 %, monotone False).
- r1: NOT CONVERGED; uniform finest -76.951690 N (finest-pair 1.9365 %, monotone False),
  commensurate finest -78.001821 N (finest-pair 0.0198 %, monotone False).
- r2: NOT CONVERGED; uniform finest -96.159826 N (finest-pair 2.2351 %, monotone False),
  commensurate finest -95.430923 N (finest-pair 0.0513 %, monotone False).

Under the rule no converged `Fc` exists, so the ceiling values are the finest commensurate values
(-86.444954, -78.001821 and -95.430923 N). Between `(129,65)` and `(257,129)` in commensurate mode:
r0 moves by -0.131744 N total, with gap faces (`z_min + z_max`) changing -0.016110 N (0.0200 %) to
-80.534409 N, sides changing -0.115634 N to -5.910545 N and the largest single face change on
`y_max` at -0.051019 N; r1 moves by -0.015425 N total, with gap faces changing -0.008062 N
(0.0095 %) to -84.651922 N, sides changing -0.007364 N to +6.650101 N and largest face `y_max` at
-0.014930 N; r2 moves by -0.048915 N total, with gap faces changing +0.012845 N (0.0153 %) to
-84.074644 N, sides changing -0.061760 N to -11.356278 N and largest face `y_max` at -0.026455 N.
The gap faces are stable to <= 0.02 % on every rung while the remaining non-monotone motion sits on
the side faces. Neither the 1 % nor the monotonicity threshold is relaxed, nothing is tuned toward
54.4 N, and the box is not narrowed.

### Nodal-force comparison, 54.4 N reference and field gate reading

Per the rule, the nodal comparison below is tentative because no converged `Fc` exists:

| rung | status | F_ref (N) | F_nodal (N) | gap (N) | gap (%) | agree (<=1%) | gap faces (N) | sides (N) | two-finest largest face |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| r0 | tentative (not converged) | -86.444954 | -97.086500 | +10.641546 | 10.9609% | n/a (not converged) | -80.534409 | -5.910545 | y_max (-0.051019 N) |
| r1 | tentative (not converged) | -78.001821 | -96.858110 | +18.856289 | 19.4680% | n/a (not converged) | -84.651922 | +6.650101 | y_max (-0.014930 N) |
| r2 | tentative (not converged) | -95.430923 | -96.847260 | +1.416337 | 1.4624% | n/a (not converged) | -84.074644 | -11.356278 | y_max (-0.026455 N) |

Agreement is `n/a` under the rule because no rung converged; even the tentative finest commensurate
values miss the 1 % agreement threshold against `F_nodal` (-97.086500, -96.858110 and -96.847260 N)
on every rung, and only r2 comes close at 1.4624 %. At `(257,129)` commensurate, the gap faces
total -80.534409, -84.651922 and -84.074644 N and the sides total -5.910545, +6.650101 and
-11.356278 N: the gap faces dominate the force and the sides carry the quadrature drift.

Against 54.4 N, `Fc` is `n/a` on every rung and the rung-to-rung spread of `Fc` is `n/a`. The
recorded ceiling values stand 58.91 % (r0), 43.39 % (r1) and 75.42 % (r2) above 54.4 N, all outside
the [51.68, 57.12] N gate band. The rung-to-rung spread of the ceiling values is 17.429102 N,
20.12 % of the mean ceiling magnitude 86.625899 N (18.26 % of the r2 ceiling magnitude). The 5 %
force gate [51.68, 57.12] N and the strict `xfail` on `test_team20_force_gate_at_3000at` stay
unchanged whatever the numbers read.

Field gate reading on the unchanged 4.5 % band [-1.82875, -1.67125] T around -1.75 T:

| rung | pole_exact_bz (T) | vs -1.75 T abs rel (%) | in [-1.82875, -1.67125] T |
| --- | ---: | ---: | --- |
| r0 | -1.768113 | 1.0350% | True |
| r1 | -1.836463 | 4.9407% | False |
| r2 | -1.875709 | 7.1834% | False |

### What this settles

The closed-surface Maxwell integral on the round-16 Lagrange solutions does not settle to the
roughly -97.0 N volume force. With commensurate sampling the finest-pair changes fall to 0.15 %
(r0), 0.02 % (r1) and 0.05 % (r2) and the gap faces are stable to <= 0.02 %, which removes the
tall-face sampling defect isolated in round 16. However, the sequence on the 101.2 mm side faces
remains non-monotone, so the pre-declared rule records ceilings at -86.444954, -78.001821 and
-95.430923 N rather than a converged `Fc`. Those ceiling values differ from the nodal force by
10.96 %, 19.47 % and 1.46 % and span 17.429102 N across the ladder, so the surface and volume
estimators do not agree and the surface value is not mesh-stable across r0 to r2. Hypothesis only,
recorded solely in this ADR: the remaining non-monotone component on the side faces is consistent
with the field concentrated in the bottom 10 to 20 mm of the 101.2 mm tall side faces, now sampled
at the gap-face spacing, while the gap faces carry the bulk of the force and have converged. All
round 2 to 16 numbers stay unchanged, the force gate stays open, the strict `xfail` stays unchanged,
ADR 0017 and ADR 0018 stay untouched, and `docs/ROADMAP.md` is left to a later docs PR.

- **Quadrature lists must be non-empty, strictly increasing in `(n0*n1, n0, n1)` order, duplicate-free and at least 3 per axis.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_quadrature_list_validation
- **Commensurate sampling preserves `(nx, ny)` on the gap faces, computes `(ny, ceil(Lz*ny/Ly))` on `x_min`/`x_max` and `(nx, ceil(Lz*nx/Lx))` on `y_min`/`y_max`, and matches all nine hand-checked maps on `pole_force_box`.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_commensurate_sampling_arithmetic
- **The per-face integrator matches `force.box_force` in uniform mode and sums its six face contributions to the reported `Fz` in both modes.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_per_face_integrator_parity_and_summation
- **Convergence-rule thresholds are pinned at exact boundaries for monotonicity and the inclusive 1 % finest-pair limit.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_sweep_convergence_boundaries
- **Two-finest face-group attribution splits changes into gap faces versus side faces and sums back to the total `Fz` delta.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_face_group_attribution_and_summation
- **Verdict arithmetic pins estimator agreement (<= 1 % inclusive), 54.4 N deviation, the [51.68, 57.12] N gate band, rung-to-rung spread and the 4.5 % field gate.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_verdicts_agreement_measured_spread_and_field_gate
- **Rung builders pin the exact round-2 mesh identity for r0, r1 and r2 and reject r3 as out of scope.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_mesh_identity_pins_r0_r1_r2_and_r3_rejected
- **The Lagrange SIF transform stays pure, validates all round-16 gauge and CoilSolver markers, and refuses `examples/` and the shipped example path.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_sif_transform_purity_and_example_refusal
- **Reproducibility pin evaluation checks every delta against the round-16 Lagrange reference tolerances and flags drift outside tolerance.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_reproducibility_pin_evaluation_and_drift
- **The runner validates inputs before the `MAGWAVE_TEAM20_SOLVE=1` env gate and exits 3 without Docker when the env var is unset.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_runner_env_gate_and_validation_order
- **Wall-cap timeouts, linear solver failures and zero-field exits are recorded as ceiling records rather than converged solves.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_runner_wall_cap_solver_failure_and_zero_field_ceilings
- **A successful run saves the VTU with its sha256, writes both uniform and commensurate sweeps from that single nodal field and populates the reproducibility pin deltas.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_runner_success_writes_sweeps_vtu_and_pins
- **The record formatter prints full and ceiling records cleanly with `n/a` for absent fields.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_format_record_block_full_and_ceiling
- **The offline analyser handles full, partial and empty record lists and emits every required table and verdict section.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_analyse_output_full_partial_and_empty
- **CLI help paths, argument errors, analyse failure paths and example-path refusals exit non-zero with clear stderr messages.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_cli_paths_and_errors
- **The shipped example file bytes stay unchanged after the round-17 tool runs.**
  -- enforced-by: tests/test_team20_stress_quadrature.py::test_shipped_example_bytes_unchanged
- **The 5 % force gate stays open and the strict `xfail` on `test_team20_force_gate_at_3000at` stays untouched.**
  -- enforced-by: tests/test_elmer_team20.py::test_team20_force_gate_at_3000at
- **Stage 0 reproduces the round-2 mesh counts and Lagrange deck markers for r0 to r2 and fixes the nine-setting uniform and commensurate quadrature lists.** r0 68 850 / 74 060, r1 99 640 / 106 272 and r2 147 392 / 156 000 hexes/nodes, clearance layers 1 / 3 / 5, coil volume 3.964464e-4 m^3, commensurate total samples 1 036 to 768 078 and max spacing 3.2222 down to 0.1128 mm against 20.2400 mm uniform side-face z spacing at `(9,5)`.
  -- prose-only: measured Stage 0 guard output and quadrature schedule; reported, not asserted in CI
- **Stage 1 reproduces the round-16 Lagrange records bit-for-bit on r0, r1 and r2 and pins the saved VTU hashes.** Every pin delta is `+0.000000e+00` (PIN OK); `r0.vtu`, `r1.vtu` and `r2.vtu` hashes are recorded in full alongside iterations, residuals, energies, moments and symmetry diagnostics.
  -- prose-only: measured Stage 1 reproducibility run on the pinned image; reported, not asserted in CI
- **The uniform quadrature tables are non-monotone on every rung and record ceilings rather than converged values.** Finest uniform `Fz` values are -86.700470 N (r0, finest-pair 4.4677 %), -76.951690 N (r1, 1.9365 %) and -96.159826 N (r2, 2.2351 %), all with `monotone=False` and `converged=False`.
  -- prose-only: measured uniform quadrature sweeps from the saved VTU fields; reported, not asserted in CI
- **The commensurate quadrature tables match gap-face spacing on the tall side faces but remain non-monotone on every rung.** Per-face grids reach z 257x129, x 129x933, y 257x897 (768 078 samples, 0.1128 mm max spacing) with finest `Fz` -86.444954 N (r0, 0.1524 %), -78.001821 N (r1, 0.0198 %) and -95.430923 N (r2, 0.0513 %), all `monotone=False` and `converged=False`.
  -- prose-only: measured commensurate quadrature sweeps from the saved VTU fields; reported, not asserted in CI
- **Convergence arithmetic records ceiling values on all three rungs and attributes the remaining drift to the side faces.** Two-finest commensurate gap-face moves are -0.016110 N (r0, 0.0200 %), -0.008062 N (r1, 0.0095 %) and +0.012845 N (r2, 0.0153 %) against side-face moves of -0.115634, -0.007364 and -0.061760 N, with `y_max` carrying the largest single-face change on every rung.
  -- prose-only: measured convergence-rule and face-group attribution arithmetic; reported, not asserted in CI
- **Tentative nodal comparisons show the surface ceiling values do not match the volume nodal force.** Against `F_nodal` (-97.086500, -96.858110 and -96.847260 N), the finest commensurate values leave gaps of +10.641546 N (10.9609 %), +18.856289 N (19.4680 %) and +1.416337 N (1.4624 %), with agreement `n/a` under the rule and all three tentative gaps exceeding 1 %.
  -- prose-only: measured surface-versus-nodal comparison from the saved records; reported, not asserted in CI
- **No converged `Fc` exists for the 54.4 N reference and the ceiling values sit 43.39 % to 75.42 % high with a 17.429102 N rung spread.** Ceiling values sit 58.91 % (r0), 43.39 % (r1) and 75.42 % (r2) above 54.4 N, outside [51.68, 57.12] N, and span 20.12 % of the mean ceiling magnitude (18.26 % of r2).
  -- prose-only: measured comparison against 54.4 N and ladder spread; reported, not asserted in CI
- **The unchanged 4.5 % field gate passes on r0 and fails on r1 and r2.** `pole_exact_bz` reads -1.768113 T (1.0350 %, inside [-1.82875, -1.67125] T) at r0, -1.836463 T (4.9407 %, outside) at r1 and -1.875709 T (7.1834 %, outside) at r2.
  -- prose-only: measured field-gate readings on the three Lagrange rungs; reported, not asserted in CI
- **Single-solve post-processing keeps the quadrature sweep cost to a few seconds per rung.** Each rung runs one nonlinear Elmer solve (575.3, 746.9 and 1673.1 s; 2995.3 s total) and re-samples all 18 quadrature settings from the saved VTU in 4.22, 4.32 and 4.27 s without re-solving.
  -- prose-only: measured wall times for solves and VTU re-sampling; reported, not asserted in CI
- **Closing disposition leaves all gates, defaults, earlier rounds and related documents unchanged and keeps the side-face hypothesis inside this ADR.** The 5 % force gate, strict `xfail`, 4.5 % field gate, `force.py`, `deck.py`, mesher policy, round 2 to 16 numbers, ADR 0017 and ADR 0018 remain untouched; `docs/ROADMAP.md` waits for a later docs PR; the side-face bottom-band concentration hypothesis lives only here.
  -- prose-only: closing disposition of the round-17 measurement; reported, not asserted in CI

Round-17 commands (each run from the repository root; the solves are env-gated):

```bash
env -u PYTHONPATH .venv/bin/python tools/team20_stress_quadrature.py build --tag r0 --out build/team20-round17/r0-case.json
env -u PYTHONPATH .venv/bin/python tools/team20_stress_quadrature.py build --tag r1 --out build/team20-round17/r1-case.json
env -u PYTHONPATH .venv/bin/python tools/team20_stress_quadrature.py build --tag r2 --out build/team20-round17/r2-case.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_stress_quadrature.py run --tag r0 --case build/team20-round17/r0-case.json --out build/team20-round17/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_stress_quadrature.py run --tag r1 --case build/team20-round17/r1-case.json --out build/team20-round17/records.json
MAGWAVE_TEAM20_SOLVE=1 env -u PYTHONPATH .venv/bin/python tools/team20_stress_quadrature.py run --tag r2 --case build/team20-round17/r2-case.json --out build/team20-round17/records.json
env -u PYTHONPATH .venv/bin/python tools/team20_stress_quadrature.py analyse --records build/team20-round17/records.json
```

All solves use the unchanged pinned image, 3000 AT, tolerance 1e-5, the 40-iteration cap and the
5400 s per-rung wall cap.

## Consequences

- Rounds 2 to 12 establish that the TEAM 20 force does not converge in this model family.
  Resolution ladders over clearance layers, quadrature, pole axial cells, pole x/y element size,
  pole plus coil z element size and the joint x/y by z factorial all move `pole_exact_bz`,
  `pole_mean_Bz`, nodal `Fz`, `U` and `W'` non-monotonically (round 6 to 10 spreads; round 9
  29.53 % on `pole_exact_bz`, round 10 6.30 % over the joint ladder), and round 12 measures the
  outer box half-extent moving the Maxwell force by 25.3194 % and `pole_exact_bz` by 18.1680 %
  over the shrink arm. The shipped mesh's 0.32 % field agreement is a property of that box and
  mesh, not a converged value.
- The three force estimators disagree by 10 to 24 % with each other and sit 51 to 75 % above the
  54.4 N reference: Maxwell stress 77.2215 N at (9, 5) and 81.972014 N at (33, 17), Elmer nodal
  force 90.781160 N, coenergy derivative 95.150000 N shipped and 96.975000 N on the
  resolved-clearance mesh. They share one geometry and boundary assumption.
- Round 11 tested the geometry assumption with the single V1 top-yoke slot variant. The slot
  moves the Maxwell `pole_force_box` `abs(Fz)` from 77.2215 N to 61.275825 N, a 15.945675 N and
  20.65 % move toward 54.4 N, which is the pre-declared "Moves it, not enough" verdict: not
  inside the 52.2 to 55.9 N published band, above the 5 % gate band, and above the 5 %
  not-cause threshold. The force is still 12.64 % high at (9, 5) and the refined (17, 9) setting
  reads 52.050725 N, a 17.72 % quadrature delta, so the force stays quadrature-sensitive. The
  slot weakens the pole field to -1.546032 T, 11.6553 % from -1.75 T.
- Round 12 tested the last shared assumption with the box-truncation family at fixed near mesh.
  The shrink arm (B0, B1, B2) gives a force spread of 25.3194 % and a pole-field spread of
  18.1680 %, so the pre-declared verdict is "Truncation is a live contributor"; the sequence is
  non-monotone, with B1 at 59.802762 N and -1.435968 T and B2 at 79.354737 N and -1.752891 T.
  The growth rung G1 solves at 71 910 hexes and moves the force to 73.341392 N (3.880060 N
  toward 54.4 N) and the field to -1.733201 T; G2 at 79 524 hexes fails nonlinear convergence at
  both the 40- and 120-iteration caps with exit code 1. Every converged rung remains 9.93 % to
  45.87 % above 54.4 N, so truncation is one common-mode contributor and not the whole offset.
  Round 12 is the TEAM 20 open-boundary measurement ADR 0017's deferral required; it does not
  test or justify an asymptotic BC, and ADR 0018's pinned text is untouched.
- Round 13 imposed the assembly's own dipole field on the outer boundary and iterated to a
  force-converged fixed point. The literal pre-declared rule fires "The asymptotic boundary works
  on TEAM 20" on the ABC box spread (0.0995 % force, 0.0039 % field against the round-12 tree
  Dirichlet 25.3194 % / 18.1680 %), but the collapse is dominated by the gauge change: the
  Lagrange-gauge Dirichlet spread alone is 0.1495 % / 0.0069 %, the gauge shift moves the B0 force by
  37.33 %, and the converged force is 106.070746 N, 94.98 % above 54.4 N. The shipped tree baseline
  is not 180-degree symmetric because the coil current is not divergence-free in the shipped deck.
- Round 14 made the coil current divergence-free with CoilSolver on the merged closed coil body.
  It restores tree-gauge symmetry (mean paired 6.837264e-04 T, m_x 0.002564 A m^2), removes the
  gauge sensitivity (tree versus Lagrange 0.2524 % force / 0.0059 % field at B0 and 0.3855 % /
  0.0085 % at B2), and collapses the box spreads to 0.1809 % force / 0.0002 % field at tree and
  0.0472 % / 0.0025 % at Lagrange. The force lands at 82.626307 N (9 x 5) and 80.138520 N
  (17 x 9), 51.89 % and 47.31 % above 54.4 N and further from 54.4 N than the shipped 77.221452 N,
  so the pre-declared verdict is A live contributor, not the common-mode cause; the pole field
  lands at -1.768218 T inside the field gate. The Jfix mechanism does not converge to 1e-5 in
  either gauge within the 40-iteration cap and is recorded as a solver ceiling.
- Round 15 re-measured the round-2 clearance ladder and the round-3 face quadrature under the
  round-14 divergence-free current. The quadrature sequence remains non-monotone (-82.626307,
  -79.858976, -80.138520, -82.637244, -84.850560, -87.944101, -88.414661 N) though (33,17) to
  (65,33) settles at 0.5322 %; the ladder is non-monotone with convergence ratio -0.923499, rungs
  -69.995898 / -84.606235 / -68.785611 N, two finest rungs 23.00 % apart and the finest 68.785611 N,
  26.44 % above 54.4 N; pole_exact_bz lands at -1.761769 T at r3 (0.67 % from -1.75 T) but the rung
  spread is 6.47 % > 5 %; the gap probes miss the measured 0.63 T by 8.9 to 18.3 % on every rung;
  loop current stays 3000.000000 A on every rung but the r3 solution loses the round-14 symmetry
  (mean 5.450271e-02 T, max 2.755609 T, m_x -3.705779 A m^2), so the symmetry restoration does not
  survive that refinement. Pre-declared verdicts: force still not converged, field not converged,
  quadrature not settled, gap field does not match.
- The force gate stays open and the strict `xfail` stays with it. The shipped geometry, both
  gates, the strict `xfail` and all recorded numbers are unchanged. Round 13 tested the asymptotic
  (dipole-matched) outer boundary and measured a Lagrange-gauge spread collapse confounded with the
  tree-to-Lagrange gauge change; round 14 made the coil current divergence-free, which restores
  symmetry on the shipped and B2 meshes and removes the gauge sensitivity but lands the force at
  82.626307 N (51.89 % above 54.4 N); round 15 re-measured the ladder and quadrature under that
  corrected current and neither converges (finest ladder force 68.785611 N, 26.44 % above 54.4 N;
  quadrature (33,17)/(65,33) 0.5322 % but non-monotone; field rung spread 6.47 %), so the force gate
  stays open. `src/magwave/engines/elmer/force.py`, the mesher default path, the geometry and the
  27 benchmarks are unchanged by this ADR; the round-11, round-12, round-13, round-14 and round-15
  tools and the round-2 mesher control are opt-in.

