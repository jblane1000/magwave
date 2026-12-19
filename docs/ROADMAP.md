# Roadmap

Milestones are gates, not dates. A milestone closes only when its exit criterion is demonstrated.

| # | Milestone | Contents | Exit criterion |
|---|---|---|---|
| **M0** | Specifications | this repository: research, PRD, architecture, ADRs, checklists | owner review of Phase 0 |
| **M1** | Skeleton + harness | package layout, case model, units, CLI stub, **benchmark harness**, CI | 12 analytic cases green in CI; case round-trip test |
| **M2** | Tier 0 solver | Magpylib engine, magnet/coil sources, sampling, forces, CSV/JSON export | FR-030/031/032/050/052 satisfied; 10⁴ points ≤ 100 ms |
| **M3** | Desktop UI v1 | open case, assign roles, run, B-vector glyphs, report export (slice planes, streamlines and iso-surfaces are FR-051 and were carved out of v1 by the FR-061 acceptance text; the GUI says so on screen) | a new user completes the README walkthrough unassisted |
| **M4** | CAD import | STEP/IGES/mesh import, manifest, defeaturing, role assignment | PRD §6.2 satisfied; broken-assembly regression test |
| **M5** | Tier 1 FEM | axisymmetric/planar solver, nonlinear steel, PM demag, forces, mesh density control | FEMM/analytic agreement; mesh-independence checks |
| **M6** | v0.1 release | packaging (Linux/Windows), docs, first public release | PRD §9 acceptance gate |
| **M7** | Tier 2 3D | Elmer/NGSolve adapter, TEAM 20, open boundary | TEAM 20 field within the published envelope (4.5 %); force gate recorded open (`docs/adr/0019-tier2-force-surface.md`) |
| **M8** | Visual UI | FR-051 slice planes, streamlines and iso-surfaces (Phase A); viewport interaction (Phase B); report figures and panel polish (Phase C) | FR-051 satisfied and the offscreen walkthrough shows all three layers on a shipped example case |

FR-012 closed 2026-11-19 with `src/magwave/cad/defeature.py` (`boolean_union`, `boolean_subtract`, `defeature`), manifest `DefeatureRecord` reporting, `--defeature-below` CLI wiring, and the 40-fillet regression test in `tests/test_defeature.py` (completing M4).

## Status

As of 2026-12-17:

| # | State |
|---|---|
| M0–M4 | closed |
| M5 | closed; every stage delivered (M5.4b not adopted, recorded as superseded history in ADR 0009) |
| M6 | **released**: v0.1.0 tagged 2026-11-29, v0.1.1 tagged 2026-12-01 (universal `py3-none-any` wheel plus sdist on the GitHub release; the Windows CI job installs the built wheel and drives `--version`, `validate`, `solve` and `bench` through the console script) |
| M7 | Phase A1 (adapter plumbing, uniform field, loop) delivered on `feat/m7-phase-a1`; Phase A2 linear permeable sphere (body-fitted meshing) delivered on `feat/m7-phase-a2`; Phase B1 nonlinear steel delivered (PR #51); Phase B2 open-boundary measurement delivered (PR #52, `8c8afc7`); Phase B3a TEAM 20 geometry, coil drive and field model delivered (PR #53, `36b17f7`; field gate at 0.32 % against `-1.75 T` at 3000 AT on a 4.5 % gate); Phase B3b TEAM 20 force delivered with the force gate open (`41.95 %`: `\|Fz\| = 77.2215 N` against the measured `54.4 N` on a `5 %` gate), pinned as a strict `xfail` pending the mesh work (PR #58; `docs/adr/0019-tier2-force-surface.md`); Phase B3b round 2 resolved the 1.6 mm clearance in the mesh (3, 5, 7 layers, the surface at the centre of the middle layer) and measured a ladder of `\|Fz\| = 63.6756, 85.4589, 68.3037 N` on 99 640, 147 392 and 235 467 hexes: the convergence ratio is `-1.2698`, so the force does not converge and the force gate stays open (PR #59); Phase B3b round 3 ran the ADR 0019 ordering on one fixed mesh and measured no convergence (PR #73, `d53f2af`); Phase B3b round 4 added an independent Elmer nodal-force estimator (`10.75 %` from the Maxwell number, deterministic to `1.5e-06 N`) and the saturated operating point at 5000 AT (`pole_mean_Bz` `6.17 %` apart between two meshes), so the force gate stays open (PR #74, `1ab8798`) |
| Release | **v0.2.0** tagged 2026-12-16: Tier 2 ships (release workflow green; universal `py3-none-any` wheel plus sdist on the GitHub release), with the two measured limits stated in its notes — the TEAM 20 field gate holds on the shipped mesh only, and the force gate is open (`docs/adr/0019-tier2-force-surface.md`) |
| M8 | **closed** as of v0.3.0 (exit criterion met: FR-051 satisfied and the offscreen walkthrough shows all three layers on `examples/solve-dipole.json`): Phase A delivered (PR #63, `2d328c0`; follow-ups PR #65, `bcf8edf`), Phase B delivered (PR #67, `f59479c`), Phase C-1 delivered (PR #69, `3a2d265`), and Phase C-2 report figures delivered (PR #71, `189e545`) |
| Release | **v0.3.0** tagged 2026-12-17 (release workflow green, universal `py3-none-any` wheel plus sdist on the GitHub release, closing M8): desktop GUI workbench with FR-051 layers, viewport pick/role/parameter edit and re-run, Browser Canvas layout, and sidecar report figures; M8 limits and unchanged v0.2.0 Tier 2 limits stated in `docs/RELEASE-NOTES.md` |

One M6 criterion is outstanding and is recorded here rather than claimed as met. PRD §9.5 asks for the
first-run walkthrough to be performed by a second person or on a fresh VM. The fresh-VM leg is done
and evidenced; the second-person leg has not been performed — v0.1.0, v0.1.1, and v0.2.0 shipped
without it, and as of v0.3.0 (2026-12-17) it remains not met and not waived (scheduled for the
evening of 2026-12-17).

M7 Phase A1 (adapter plumbing, uniform field, and single-turn loop in air) is delivered on `feat/m7-phase-a1`; the loop closed form is met within the measured accuracy stated in the phase report (see `docs/briefs/m7-phase-a1-report.md`). Phase A2 (`feat/m7-phase-a2`, PR #50) delivered loop refinement and the body-fitted linear permeable sphere. Phase B1 (`feat/m7-phase-b1-nonlinear`, PR #51) delivered nonlinear `H-B Curve` steel (`steel-team20`) on the Tier 2 sphere path with Newton–Raphson convergence reporting and Tier 1 (`fem2d`) cross-checking. Phase B2 (`feat/m7-phase-b2-open-boundary`, PR #52, merged as `8c8afc7`) adds the analytic sphere magnet yardstick, the Tier 2 magnetised sphere body path, and the `5R`/`10R`/`20R` box-truncation measurement (`docs/adr/0017-open-boundary-measurement.md`). Phase B3a (`36b17f7`, PR #53) delivered the axis-aligned multi-body mesher, the four-rectangle rectangular-ring coil drive, nonlinear steel on the pole and the yoke, the `magwave.case/2` `assembly`/`averages` keys and the TEAM 20 case (`docs/adr/0018-tier2-multibody-team20.md`), passing the field gate at 0.32 % against the measured `-1.75 T` at 3000 AT on a 4.5 % gate. Phase B3b (TEAM 20 force: Maxwell stress on the centre pole) is delivered on `feat/m7-phase-b3b-team20-force` (PR #58) **with the force gate open**: `|Fz| = 77.2215 N` at 3000 AT against the measured `54.4 N`, a `41.95 %` error on a `5 %` gate, with a `3.04 %` quadrature spread, a `5.93 %` change under pole-only refinement and a surface that sits inside the first cell off the pole in air gaps 1-3 cells wide. The gate test is pinned as a strict `xfail` carrying that number, the one-hex-layer cause and both convergence measurements in its reason, and the constraint is recorded in `docs/adr/0019-tier2-force-surface.md`; a pass under 5 % turns the marker into a failure, so the miss is tracked rather than tuned away. The Elmer binaries in `tools/elmer_force.py` and `tools/elmer_permeable.py` remain M5 verification oracles.

### M7 stage detail

| stage | contents | state |
|---|---|---|
| Phase A1 | Tier 2 Elmer adapter plumbing, uniform field, single-turn circular loop in air (`docs/adr/0014-tier2-elmer-adapter.md`) | delivered (PR #49) |
| Phase A2 | loop `mesh_resolution` refinement and body-fitted linear permeable sphere (`docs/adr/0015-tier2-permeable-sphere.md`) | delivered (PR #50) |
| Phase B1 | nonlinear steel (`steel-team20` `H-B Curve`, Newton–Raphson, FR-042 convergence reporting, Tier 1 cross-check, `docs/adr/0016-tier2-nonlinear-material.md`) | delivered (PR #51) |
| Phase B2 | open-boundary truncation measurement on magnetised sphere (`5R`/`10R`/`20R` sweep, analytic yardstick, `docs/adr/0017-open-boundary-measurement.md`) | delivered (PR #52, `8c8afc7`) |
| Phase B3a | TEAM 20 geometry, axis-aligned multi-body mesher, four-rectangle rectangular-ring coil drive, nonlinear steel on pole and yoke, sampled pole/yoke `Bz` averages, field validation against the measured `-1.75 T` at 3000 AT (`docs/adr/0018-tier2-multibody-team20.md`) | delivered (PR #53, `36b17f7`; field gate at 0.32 % against `-1.75 T` at 3000 AT on a 4.5 % gate) |
| Phase B3b | TEAM 20 force: Maxwell stress on the centre pole, `Fz` at 1000/3000/4500/5000 AT against the measured `54.4 N` at 3000 AT, mesh-refinement gate on the force (`docs/adr/0019-tier2-force-surface.md`) | delivered with the force gate open (`41.95 %`): `\|Fz\| = 77.2215 N` against the measured `54.4 N`, a `41.95 %` error on a `5 %` gate, pinned as a strict `xfail` pending the mesh work (PR #58). Quadrature moves the number by `3.04 %`, pole-only refinement by `5.93 %`; the integration surface sits inside the first cell off the pole in air gaps 1-3 cells wide, so the number is not mesh-settled. The post-processor arithmetic is pinned by synthetic tests |
| Phase B3b round 2 | Force convergence study: resolve the 1.6 mm clearance, hold one surface rule, run three densities and report the observed order and a Richardson extrapolation (`docs/adr/0019-tier2-force-surface.md`) | delivered as a miss with its ladder (PR #59): the clearance now carries 3, 5 and 7 layers with the surface at the centre of the middle layer, and `\|Fz\|` reads `63.6756`, `85.4589` and `68.3037 N` on 99 640, 147 392 and 235 467 hexes (17.05 %, 57.09 %, 25.56 % against the measured `54.4 N`). The convergence ratio is `-1.2698`, so there is no observed order and no extrapolation; the `xfail` stays. The field gate moves with the mesh in the same way (`0.3196 %` shipped, `6.17 / 14.97 / 6.91 %` on the ladder), so the `0.32 %` agreement is a single-mesh result |
| Phase B3b round 3 | The ADR 0019 next-step ordering as a measurement study: converge the face quadrature on one fixed mesh, refine the pole axial element size, resolve the two remaining one-layer air gaps (`docs/adr/0019-tier2-force-surface.md`) | delivered as a miss (PR #73, `d53f2af`): the face quadrature is non-monotone on the shipped mesh (\\|Fz\\| `77.22`, `74.63`, `74.94`, `77.31`, `79.43`, `81.97 N` at `(9,5)` through `(33,17)`; `8.57 %` between `(17,9)` and `(33,17)`, not converged at the round-2 setting); the pole axial ladder at the finest quadrature `(97,49)` reads `71.62`, `71.89`, `72.29 N` on 17/33/65 cells (ratio `0.699`, no observed order, no extrapolation); resolving both remaining gaps (1 mm coil-to-leg, 1.7 mm coil-to-plate) moves \\|Fz\\| from a `-71.76 N` baseline to `-69.43 N` (27.6 % high). `pole_mean_Bz` reads `-1.8569` to `-1.8614 T` (6.11-6.37 % from `-1.75 T`). The `xfail` stays; the 41.95 % record is not re-baselined |
| Phase B3b round 4 | The ADR 0019 next step: an independent force estimator on a fixed mesh and the saturated operating point (`docs/adr/0019-tier2-force-surface.md`) | delivered as a miss (PR #74, `1ab8798`): the Elmer nodal-force estimator (volume virtual work, no quadrature) reads `-90.781160 N` against the `(33,17)` Maxwell number `-81.972014 N` in the same solve, `10.75 %` apart and deterministic to `1.5e-06 N` (VTU sum against Elmer's reduced value); at the saturated operating point (5000 AT, `\\|pole_mean_Bz\\| >= 0.85 Ms` and incremental `mu_r <= 5 %` of the low-field value) `pole_mean_Bz` reads `-1.8757 T` on the shipped mesh and `-1.9952 T` on the resolved-clearance mesh (`6.17 %` apart), `Fz` `-106.84` vs `-103.53 N`, and the surface read does not stabilise. Both closing conditions remain unmet; the `xfail` stays |
| Phase B3b round 5 | The ADR 0019 second closing path: the force as a derivative of the magnetic coenergy with its own measured discretisation error (`docs/adr/0019-tier2-force-surface.md`) | delivered as a miss (PR #77, `6c1642f`): the coenergy derivative (`+dW'/dz`) reads `-95.150000 N` on the shipped mesh at a chosen `0.04 mm` step (step-size spread `0.13 %` over 0.01–0.08 mm) and `-96.975000 N` on the resolved-clearance mesh (`1.90 %` cross-mesh); the gate stays open (`74.91 %` high against `54.4 N`) — neither closing condition met, the strict xfail stays |

### M8 stage detail

| stage | contents | state |
|---|---|---|
| Phase A | FR-051 visualisation: slice planes with a B-magnitude colour map and units, streamlines, iso-surfaces, one control per layer (`docs/briefs/m8-phase-a-visualisation-brief.md`) | delivered (PR #63, `2d328c0`): offscreen walkthrough PASS with slice 1681 pts / streamlines / iso steps; slice and volume values equal `engine.sample()` at `rtol 1e-12`, axisymmetric slice mirror-symmetric at `1e-9` with title `B (T)` in the colour bar; README "what it does not show" now names only the later-phase gaps. Known rough edge: the iso "auto" value on the shipped dipole example is half the singular centre max (3.2768 T → a 6-point blob). Follow-up PR #65 (`bcf8edf`): iso auto is now the 90th percentile of the finite volume samples (dipole example 541 pts / 1036 cells at 6.56e-05 T), and the offscreen walkthrough renders the layers through PyVista's off-screen plotter with a flat-PNG rejection test |
| Phase B | viewport interaction: pick bodies, assign roles in the viewport, edit parameters, re-run from the GUI | delivered (PR #67, `f59479c`; FR-061): pure `pick_component` / `pick_component_along_ray` seam with containment and closest-point fallback, viewport highlight + table sync, role assignment through the same `assign_role` refusals, parameter edit and re-run (dipole moment 1→2 A·m² solves 3.2e-06 T against the closed form, restore bit-identical); walkthrough gains `07-selected.png` and `08-edit-rerun.png`; 604 tests (597 passed, 7 skipped); stated limit: geometry-only picking on placeholder meshes, live OpenGL click path wired but not exercised offscreen |
| Phase C-1 | panel polish: the Fusion-360-like layout from the three Crea mockups (direction A "Browser Canvas": app bar, toolbar, model-tree browser, inspector) | delivered (PR #69, `3a2d265`): app bar with document tab and engine/rung chips, toolbar with live solved pill, `QTreeWidget` browser with five counted nodes over a `QStackedWidget` of the existing tables, Inspector ordered FR-051 → Provenance → Solve, dark charcoal/amber stylesheet on the MainWindow only, timeline strip dropped; Components table 4 columns with the role combo folded into the Role cell and the `assign_role` path unchanged; 7 structure tests in `tests/test_gui_layout.py` (604 passed, 7 skipped); solver, CLI, schema, benchmarks and `FieldViewport` untouched |
| Phase C-2 | report figures (`src/magwave/figures.py`, `magwave report --figures`, GUI Export figures) | delivered (PR #71, `189e545`): Qt-free, PyVista-lazy `magwave.figures` seam shared by `FieldViewport`, `magwave report --figures DIR` (sidecar PNGs + `## Figures` section, exit 2 on engines without a point sampler, default headless CLI paths free of `PySide6`/`pyvista`/`matplotlib`), and GUI **Export Report...** writing `<stem>-figures/` beside the report; stated limits: CLI figure set is the GUI defaults only (`z` mid-plane slice, 90th-percentile auto iso, probe-seeded streamlines), and offscreen rendering emits EGL/VTK warnings on hosts without a render device |

### M5 stage detail

Briefs and PRs number M5 sub-stages; this is the authoritative list, so a stage number never drifts.

| stage | contents | state |
|---|---|---|
| M5.1 | axisymmetric Tier 1 solver, linear media | delivered (PR #14) |
| M5.2 | permeable steel, linear + nonlinear B–H (FR-041) | delivered (PR #17) |
| M5.3 | permanent magnet with demagnetisation curve (FR-020) | delivered (PR #18) |
| M5.4 | force and torque: Maxwell stress + coenergy/virtual work | delivered (PR #19) |
| M5.4b | delta-extrapolation attempt | not adopted — sub-cell shifts remeshed, ladder invalid; recorded as superseded history in ADR 0009 (PR #20 closed) |
| M5.4c | cell-aligned virtual-work shift (`E_FORCE_DELTA_NOT_ALIGNED`) | delivered (PR #21) |
| M5.5 | mesh density control: per-case `mesh.element_size`, CLI override, convergence table | delivered (PR #25) |

**Open boundary is not an M5 stage.** Infinite-domain handling belongs to **M7** with TEAM 20 and the
Elmer/NGSolve adapter. The analytic sphere references for it (arXiv:2611.15453) are captured in
`docs/briefs/lit-note-open-boundary-and-newton.md` and land with M7. Planar geometry remains M5 work.

Deferred past v0.1 is now closed for FR-051 and all of M8 (Phases A, B, C-1, and C-2) as of v0.3.0:
slice planes with a `|B| (T)` colour map, field streamlines, iso-surfaces, viewport interaction,
Browser Canvas layout, and sidecar report figures are shipped (`B`-vector glyphs shipped in v1).
Still not started: parametric sweeps UI, coil editor, phasor/eddy (Tier 3), scripting recipes.
