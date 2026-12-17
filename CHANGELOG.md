# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-17

Closes milestone M8, turning the desktop GUI into a full workbench. Tier 0, Tier 1, and Tier 2
solvers, the CLI (apart from the new `--figures` flag on `report`), the `magwave.case/2` schema,
and all 27 analytic benchmarks are unchanged.

### Added

- **FR-051 3D field visualisation (`src/magwave/gui.py`, `tools/gui_walkthrough.py`, `tests/test_gui_visualisation.py`, PR #63, follow-ups PR #65)**: added opt-in controls under **Visualisation (FR-051)** for a slice plane (`x`/`y`/`z` axis and offset, `41 x 41` `StructuredGrid`, `|B| (T)` colour map and units), batched RK4 field-line streamlines (`PolyData`), and `|B| (T)` iso-surfaces (`21 x 21 x 21` `ImageData` + `.contour`), all sampled through `engine.sample(case, points)`. The iso "auto" value is the 90th percentile of the finite volume samples; the offscreen walkthrough renders real imagery through PyVista's off-screen plotter and rejects flat PNGs; engines without a point sampler (`fem2d`, `elmer`) report `not available on this engine`.
- **FR-061 viewport interaction (`src/magwave/gui.py`, `tools/gui_walkthrough.py`, `tests/test_gui_interaction.py`, `tests/test_gui_walkthrough.py`, PR #67)**: added pure, GL-independent point/ray picking (`pick_component`, `pick_component_along_ray`) with selected-component highlighting and table selection sync, role assignment from the viewport through the same `assign_role` validation and refusals (`E_ROLE_FORBIDDEN`) as the table, and a **Selected Component** parameter editor (`E_PARAM_INVALID` validation) with re-run (dipole moment `1 -> 2 A m^2` solves `3.2e-06 T` against the closed form; restoring the original moment re-solves bit-identically; walkthrough steps `07-selected.png` and `08-edit-rerun.png`).
- **Browser Canvas layout (`src/magwave/gui.py`, `tests/test_gui_layout.py`, PR #69)**: rebuilt `MainWindow` (`1600 x 1000`) with a dark charcoal/amber theme, an application bar (`File`/`Simulation` menus, document tab, engine and rung chips), a toolbar (`Open Case...`, primary amber `Run`, `Export Report...`, live `solved_pill`), a `QTreeWidget` model-tree browser with five counted expandable nodes (`Case`, `Components / Role Assignment`, `Probes`, `Expected Values`, and `Validation & Solver Problems` last) over the existing tables, a 4-column `components_table` folding the role combo into the `Role` cell, a centre `3D Field View (PyVista)` viewport, and a right Inspector ordered `Visualisation (FR-051)` -> `Provenance (Engine & Rung)` -> `Solve`, with no timeline strip (MagWave has no timeline feature).
- **Report figures and headless seam (`src/magwave/figures.py`, `src/magwave/report.py`, `src/magwave/cli.py`, `src/magwave/gui.py`, `tools/gui_walkthrough.py`, `tests/test_report_figures.py`, PR #71)**: extracted FR-051 geometry/bounds, slice/streamline/iso-surface dataset builders, plotter population (`populate_plotter`), and flat-PNG check (`png_is_flat`) into the Qt-free, PyVista-lazy `magwave.figures` module with `render_figures`; added `magwave report <case> --out FILE --figures DIR` writing sidecar PNGs (`<stem>-slice.png`, `<stem>-streamlines.png`, `<stem>-iso.png`) and a relative-link `## Figures` section (refusing engines with no point sampler cleanly with exit 2); wired GUI **Export Report...** (`MainWindow.export_report(..., figures=True)`) to write `<stem>-figures/` beside `<stem>-report.md`; default headless CLI paths (`validate`, `run`, `export`, and `report` without `--figures`) still import no `PySide6`, `pyvista`, or `matplotlib`.

### Notes

- **Picking is geometry-only on placeholder meshes**, and the live OpenGL click path is wired in `FieldViewport` but only exercised through the same handlers offscreen.
- **The CLI figure set (`magwave report --figures`) is the GUI defaults only**: `z` mid-plane slice, 90th-percentile auto iso-surface, and probe-seeded streamlines.
- **Offscreen rendering needs no GPU**, but emits EGL/VTK warnings on hosts without a render device.
- **The v0.2.0 Tier 2 limits are unchanged**: the TEAM 20 force gate remains open (force does not converge under refinement; quote to no better than about ±15 %, ADR 0019), and the TEAM 20 field gate's `0.32 %` remains a single-mesh result (`6.17 / 14.97 / 6.91 %` on finer meshes).
- **PRD section 9.5 remains open**: the second-person README walkthrough is not met and not waived (scheduled for the evening of 2026-12-17).

## [0.2.0] - 2026-12-16

Tier 2 lands: 3D magnetostatics through the Elmer engine adapter, closing milestone M7. Tier 0 and
Tier 1 are unchanged and remain the default where they apply. Two measured limits ship with it, and
both are stated under Notes below rather than in a footnote.

### Added

- **Tier 2 TEAM 20 field model (`--engine elmer`, assembly cases, ADR 0018)**: added the TEAM 20 magnet geometry with its axis-aligned multi-body assembly mesher, the four-rectangle rectangular-ring coil drive (integrating `J` over each arm's cross-section recovers `3000 AT` within `0.1 %`), nonlinear `steel-team20` steel on the centre pole and the yoke, and sampled uniform-grid means of `Bz` over the pole and yoke volumes. At 3000 AT the mean pole field reads `-1.744406 T` against the measured `-1.75 T`, which is `0.3196 %` on the `4.5 %` field gate (`tests/test_elmer_team20.py::test_team20_field_gate1`). That `0.32 %` belongs to the shipped mesh, not to the model: see the mesh-sensitivity note under `[0.2.0]` Notes.
- **Tier 2 TEAM 20 force via Maxwell stress (`pole_force_box`, `magwave.engines.elmer.force`, ADR 0019)**: added a six-face closed integration surface around the centre pole, sampled trilinearly from the solved field, reporting the total `Fz` with a per-face breakdown and `quadrature_rel_delta`, the change under fourfold finer face sampling, and wired it to `ElmerEngine.solve_with_report(force_box=...)` while leaving field samples, averages and probes unchanged. The force gate ships **open**: `|Fz| = 77.2215 N` at 3000 AT against the measured `54.4 N`, `41.95 %` high on a `5 %` gate, pinned as a strict `xfail` that turns into a CI failure if the number ever passes.
- **Analytic identity self-consistency gate (`tools/analytic_identities.py`, `tests/test_analytic_identities.py`, CI `Analytic identities (B4-prep)`)**: added a standalone stdlib + NumPy checker verifying Maxwell identities (`div B = 0`, `curl B = 0` for `dipole_B`, `div B = 0` across all three magnetisation axes and interior/exterior probes for `cuboid_B`) and closed-form limits (`thick_solenoid_Bz` to `thin_solenoid_Bz`, `cylinder_Bz_axis` to `loop_B`, and `cylinder_B` to `cylinder_Bz_axis` as `rho -> 0`) using two-part step-derived truncation tolerances `100*(h/2/L)^2` and observed convergence orders, with anti-vacuity pytest coverage and a dedicated CI step while leaving everything under `src/` untouched.
- **Optional `frame.symmetry` case declaration (`magwave.cases`, `magwave.validate`, `Fem2dEngine`)**: added `SYMMETRIES = ("axisymmetric", "none")` and `FrameSpec.symmetry` (omitted from `to_dict()` when `"axisymmetric"` so existing cases and benchmarks round-trip unchanged); `Fem2dEngine.validate()` refuses `symmetry != "axisymmetric"` with `E_NOT_AXISYMMETRIC`.
- **Tier 2 Elmer 3D adapter plumbing (`magwave.engines.elmer`, `--engine elmer`, ADR 0014)**: added Docker subprocess runtime helpers (shared with `tools/elmer_permeable.py`), deterministic pure-Python box and all-hex O-grid mesh writers with canonical boundary faces, 3D `WhitneyAVSolver` + Lagrange-gauge SIF builders, appended-binary VTU vector reader, pinned `ElmerSolver <version>; image <ref>@<digest>` provenance, and CLI wiring for `run` (including `--dry-run`) and `solve` while refusing `--element-size`, `--max-iterations`, `--grid`, `--points`, and `--format`.
- **Tier 2 Elmer near-field mesh refinement (`ElmerEngine(..., mesh_resolution=...)`, `test_elmer_loop_error_falls_under_refinement`)**: added the keyword-only `mesh_resolution: int = 1` refinement factor to `ElmerEngine` (preserving Phase A1's mesh byte-for-byte at `mesh_resolution=1`) and a Docker-gated loop refinement convergence test asserting that on-axis relative error falls with refinement.
- **Tier 2 Elmer linear permeable sphere (`linear_permeable`, `write_sphere_box_mesh`, `sphere_uniform_field_sif`, ADR 0015)**: added the pure-Python body-fitted cubed-sphere all-hex mesh writer, the two-body Piola-transformed `WhitneyAVSolver` SIF builder, `ElmerEngine` validation/dispatch for a linear permeable sphere in a uniform applied field, and closed-form 1 % / refinement acceptance tests.
- **Tier 2 Elmer nonlinear steel (`nonlinear_permeable`, `sphere_nonlinear_uniform_field_sif`, ADR 0016)**: added table-driven `Real Cubic Monotone` `H-B Curve` deck generation with `saturation_B` asymptote continuation, Newton–Raphson solver controls (`max_iterations`, `tol`, `newton_after_iterations`, `relaxation_factor`), `E_UNSUPPORTED_MATERIAL` / `validate_bh_table` validation gates without silent linear downgrade, fail-closed `E_NOT_CONVERGED` handling and FR-042 convergence reporting in nonlinear results artefacts and CLI summaries, and `--max-iterations` wiring for `--engine elmer`.
- **Tier 2 Elmer open-boundary truncation measurement (`Magnet(kind="sphere")`, `sphere_magnet_B`/`A`/`energies`, ADR 0017)**: added closed-form uniformly magnetised sphere field, potential, effective dipole moment, and energy helpers in `magwave.analytic`, added `Magnet(kind="sphere")` with optional `mu_r` to `magwave.cases` and `magwave.validate` (with honest Tier 0/Tier 1 refusals), added `sphere_magnet_sif` (`Magnetization 1..3 = Mp / mu_r`) and nested `inner_box_half` cubed-sphere meshing in `magwave.engines.elmer`, and measured `5R`/`10R`/`20R` truncation over a deterministic 49-probe set inside `Omega_b = {|r| < 5R}` while keeping air-only and `linear_permeable` defaults byte-identical.

- **Assembly mesher layer overrides and the TEAM 20 force ladder runner (`write_assembly_mesh(layer_overrides=...)`, `ElmerEngine(assembly_layer_overrides=...)`, `tools/team20_force_ladder.py`, ADR 0019)**: added an opt-in meshing control that forces one axis interval to a fixed number of cells, because an air clearance between two body faces inherits its cell size from the adjacent bodies and global refinement leaves it at one layer; wired it through the assembly path as `assembly_layer_overrides`, recorded it in the solve report as `layer_overrides`, and added a runner that solves the TEAM 20 force ladder in Docker and prints the observed order, the Richardson extrapolation and the Roache grid convergence index. The default path stays byte-identical at 68 850 hexes with one layer across the 1.6 mm clearance, pinned by `tests/test_team20_force_mesh.py`.

### Changed

### Fixed

- **Numeric FAIL surface for `check_cuboid_div_zero` (`tools/analytic_identities.py`, `tests/test_analytic_identities_mutations.py`)**: `check_cuboid_div_zero` now reports a numeric `FAIL` naming the `div B` identity, measured residual, and tolerance (with a separate unresolvable-noise-floor `FAIL` when residuals pass but the 10x floor check does not) instead of raising `AssertionError` on a flipped-sign cuboid field, backed by negative mutation tests in `tests/test_analytic_identities_mutations.py`.

### Notes

Two findings ship with this release and both are stated here rather than in a footnote, because a release note that omitted them would be the one dishonest document in the repository.

- **The TEAM 20 force does not converge under refinement, so no TEAM 20 force from this model family should be quoted to better than about ±15 %.** The shipped mesh puts the integration surface inside the single hex layer that spans the 1.6 mm pole-to-plate clearance. Round 2 moved it into resolved air on all six faces and measured a ladder above that mesh, and across all four densities under one surface rule `|Fz|` reads `77.2215`, `63.6756`, `85.4589` and `68.3037 N` on `68 850`, `99 640`, `147 392` and `235 467` hexes, which is `41.95 %`, `17.05 %`, `57.09 %` and `25.56 %` from the measured `54.4 N`. The sequence overshoots and comes back, so the convergence ratio `(F1-F2)/(F2-F3)` is `-1.2698`: there is no observed order, no Richardson extrapolation and therefore no discretisation estimate. Fourfold finer face quadrature does not settle it (`-59.2007`, `-91.38` and `-75.07 N` on the three refined meshes, ratio `-1.9737`). The three refined rungs spread `21.78 N` around a mean of `72.48 N`, and that spread, not the `5 %` gate, is the honest error bar today. The gate stays a strict `xfail`, the `5 %` assertion is untouched, and the ladder, its cause and the proposed next steps are recorded in `docs/adr/0019-tier2-force-surface.md`.
- **The TEAM 20 field gate's `0.32 %` is one mesh's result, not a general accuracy claim.** On the shipped mesh the sampled mean pole `Bz` is `-1.744406 T`, `0.3196 %` from the measured `-1.75 T`. On the three ladder meshes the same average reads `-1.857908 T` (`6.17 %`), `-2.011970 T` (`14.97 %`) and `-1.870937 T` (`6.91 %`). The recorded value and its `4.5 %` gate are unchanged, because moving a gate to match a mesh is not a measurement. Anyone quoting `0.32 %` should read this sentence next to it.

## [0.1.1] - 2026-12-01

### Added

- **CAD manifest defect helpers and CLI gate (`magwave.cad.roles`, `--allow-cad-defects`)**: added `describe_defect`, `defects_present`, `require_no_defects`, and `ManifestDefectsError`; added `--allow-cad-defects` for `run`, `solve`, `report`, and `converge`, while `gui` refuses defect-carrying manifests unconditionally before launching.
- **Engine defect surfacing and Tier 0 manifest force refusal (`E_CAD_MANIFEST_DEFECTS`, `E_UNSUPPORTED_FORCE_MANIFEST`)**: added `E_CAD_MANIFEST_DEFECTS` to `magwave.engines.base` and surfaced manifest defects in both `MagpylibEngine.validate()` (with per-kind error/warning severities across `DEFECT_KINDS`) and `Fem2dEngine.validate()` (as warnings); added `E_UNSUPPORTED_FORCE_MANIFEST` in `MagpylibEngine.validate()` whenever a force probe co-occurs with any CAD manifest bodies regardless of assigned role.
- **Manifest tamper evidence (`import_digest`, `source_sha256`, `compute_import_digest`, `stamp_import_digest`)**: `magwave import` now stamps SHA-256 tamper evidence over the final manifest and source CAD bytes, `Case.from_dict` and `validate_case_data` reject tampered digests, `magwave solve` (Tier 0) warns on unattested manifests, and `write_results` stamps `manifest` / `manifest_attested` (plus CSV `# cad defects` provenance when `--allow-cad-defects` is used).
- **Linear FEM refusal type (`magwave.fem2d.solve.SolveError`)**: added `SolveError(ValueError)` for non-finite linear FEM solutions and relative residuals.

### Changed

- **Manifest defects fail closed in `magwave validate` and CLI consumers**: `magwave validate` reports each blocking defect as an error at `case.manifest.defects[i]` and each advisory defect in the new `warnings` list, and `run`, `solve`, `report`, `converge`, and `export` exit `1` before solving when a manifest carries blocking defects unless overridden with `--allow-cad-defects` (`gui` refuses unconditionally).
- **CAD defect severities are split (`DEFECT_BLOCKING_KINDS`, `DEFECT_ADVISORY_KINDS`)**: blocking kinds still refuse, advisory kinds (`unnamed_body`, `defeature_failed`, `defeature_invalid`) warn and continue without blocking a solve; `validate` reports them in `warnings` instead of `errors`.
- **`magwave export` gated and `--allow-cad-defects` misuse rejected**: `magwave export` is gated like `run`/`solve`/`report`/`converge` with `--allow-cad-defects` and the same attestation stamping, while passing `--allow-cad-defects` to commands where it does not apply (`validate`, `bench`, `import`, `gui`) is rejected.
- **`Fem2dEngine` engine version moved to `+m5.4d`**: bumped for the semantic change in the linear solve refusal (`0.1.0+m5.4d` in PR #44; `0.1.1+m5.4d` in this release).

### Fixed

- **Record manifest defects in results artefacts for attested cases (#45)**: `write_results` now writes the `manifest` block (`attestation: null`, `attested: true`, `defects`) and `manifest_attested: true` whenever `case.manifest.defects` is non-empty, including attested cases with advisory-only defects, while keeping clean attested and `--allow-cad-defects` artefacts byte-identical; when `allow_cad_defects` is false and defects are present, the results CSV appends `# manifest_attested: {true|false}` and `# manifest_defects: {n} (advisory: {kinds})` after `# case_sha256:`.
- **Refuse non-finite input/output on the linear FEM and results paths**: `solve_axisymmetric` now refuses non-finite load vectors (`"load vector must be finite"`), non-finite `a_phi` solutions (`SolveError`), and non-finite relative residuals (`SolveError`); `Fem2dEngine._solve_core` guards `ConvergenceInfo` construction against non-finite linear reports; `write_results` refuses non-finite sample numbers before writing any files.

## [0.1.0] - 2026-11-29

First release. Tier 0 analytic solver, Tier 1 axisymmetric finite-element solver with
nonlinear steel and permanent-magnet demagnetization, forces, mesh-density control, the desktop GUI,
CAD import, the full CLI, and a benchmark corpus of 27 analytic cases. The PRD section 9 gate is
evidenced requirement by requirement in `docs/FR-COVERAGE.md`.

### Fixed

- **Truthful GUI dependency diagnosis (`magwave.gui.require_gui`, FR-061)**: split `MissingGuiError` messages between a genuinely absent `[gui]` extra (`ModuleNotFoundError`) and a missing OS shared library (`ImportError` naming a `.so` file such as `libGL.so.1` or `libglib-2.0.so.0`), preserving the original error as `__cause__`, forwarding the diagnosis through `magwave gui`, and documenting Ubuntu 24.04 base and Qt 6 prerequisites in `README.md`.
- **Refuse off-axis `permeable` bodies in Tier 1 (`E_UNSUPPORTED_OFF_AXIS_PERMEABLE`)**: `Fem2dEngine.validate()` now rejects any `permeable` component with `hypot(x, y) > 1e-12` before solving or writing results artefacts, rather than silently revolving it into an off-axis torus in axisymmetric `A_phi`.
- **Remove tautological 8-sector axisymmetry check in `maxwell_force`**: removed the dead `mean(cos(phis))` / `mean(sin(phis))` assertion and updated the `magwave.fem2d.force` docstring and `ForceResult.notes` so they no longer claim a numerical 8-sector check. `F_x = F_y = 0` hold identically because the transverse components of `T.n` carry `cos(phi)`/`sin(phi)` and integrate to zero over the azimuth; the azimuthally summed radial traction is not a force component and is non-zero on every shipped case (`|F_r|/|F_z|` in `0.360`-`1.055`), so no tolerance gate is applied to it and the notes report it as a diagnostic only.
- **Surface `E_PROBE_OUTSIDE_DOMAIN` from `Fem2dEngine.validate()`**: `validate()` now extends `problems` with the `probe_problems` returned by `_mesh_parameters(case)` before the accuracy gate rather than discarding them, so validate-only callers and `solve()` enforce identical domain bounds.

### Added

- **Engine pre-flight via `magwave run --dry-run` (FR-060, #41)**: added `--dry-run` to `magwave run` to validate a case against the selected engine (`engine.validate(case)`) without building a mesh, solving, checking results paths, or writing `.results.json`/`.results.csv` artefacts (`0` if accepted, `2` if refused); updated `magwave validate` output to state `(schema: magwave.case/2; structural only — no engine checked)` while keeping `--json` unchanged, and updated `validate --engine` refusal to direct callers to `magwave run CASE --engine ID --dry-run`.
- **Headless CLI commands `validate`, `run`, and `export` (FR-060, FR-002, FR-050)**:
  - `magwave validate CASE.json [--json PATH]` performs multi-error structural validation of
    `magwave.case/2` documents (schema, required/unknown keys, units/frame declarations, component
    dims and materials, probes, expected value units, tightest-tolerance gate, manifest roles,
    and mesh spec) without solving or importing GUI/CAD packages, reporting all defects on stderr
    (exit `1`) or `valid: true` (exit `0`).
  - `magwave run CASE.json [--engine magpylib|fem2d] [--element-size METRES] [--results-dir DIR]`
    loads, validates, evaluates the case's own probes, writes deterministic FR-002 `.results.json`
    and `.results.csv` provenance artefacts, and prints a concise summary (`0` success, `1`
    load/validation failure, `2` engine refusal).
  - `magwave export CASE.json (--points SPEC | --grid SPEC) [--out PATH|-] [--format csv|json]`
    samples `B` with Tier 0 using the existing samplers and formatters and writes to `PATH` or
    stdout (`-`), refusing unwritable `--out` paths with `E_OUTPUT_PATH` (exit `1`) before solving.
- **Case unit system and frame declaration (`magwave.case/2`, FR-003)**: bumped the case schema
  from `magwave.case/1` to `magwave.case/2` (no dual reader) with required `units` (`UnitSpec`:
  `length` in `m`/`mm`, `field` in `T`/`mT`, `current` in `A`, `force` in `N`/`mN`) and
  `frame` (`FrameSpec`: `axis` in `z`, optional `datum_face` omitted when empty); added exact
  power-of-ten boundary conversion via `Decimal.scaleb` into internal SI (`m`, `T`, `A`, `N`) on
  load and back on serialisation for byte-identical round-trips (`coil.current`,
  `uniform_field.h0`, and `dipole.moment` remain SI); refused `magwave.case/1`, unsupported units
  (including inches), `frame.axis` `x`/`y`, and `expected[i].unit` contradictions with `CaseError`
  naming exact JSON paths; migrated all five `examples/*.json` files and all 27 cases in
  `src/magwave/benchmarks/cases.json` with zero numeric changes (`docs/adr/0012-units-and-frame-declaration.md`).
- **Results artefact with provenance (FR-002)**: added `magwave.results.write_results` and wired
  both Tier 0 and Tier 1 `magwave solve` paths (with optional `--results-dir DIR`) to emit
  deterministic `<stem>.results.json` (`magwave.results/1`) and `<stem>.results.csv` files
  carrying `app_version`, `engine` id/version, `case` name/basename/`sha256`, `units`, and
  `samples`, announcing both written paths on `stderr` while keeping `stdout` byte-identical.
- **M6 — Generated `docs/BENCHMARKS.md` and CI staleness gate (FR-071)**: added
  `tools/render_benchmarks.py` (stdlib-only) to render `docs/BENCHMARKS.md` deterministically from
  `python -m magwave bench --json` and fail CI via `--check` whenever the committed table drifts.
- **M6 — Engine version stamped into the generated benchmarks table (FR-071)**: the renderer now emits
  the installed `magwave.__version__` in the `docs/BENCHMARKS.md` header (`Engine: magwave 0.0.1 · bench
  schema `magwave.bench/1`) and the header prose records that release builds add the release commit
  stamp; `tests/test_render_benchmarks.py` asserts the committed copy matches `magwave.__version__`.
- **M5.5 — Per-case mesh density control (`mesh.element_size`), `--element-size`, and `converge`**:
  added frozen `MeshSpec(element_size)` and optional trailing `Case.mesh` to `magwave.case/1`
  (`src/magwave/cases.py`, omitted from `Case.to_dict()` when `None`, strict `_keys` and
  positive-finite validation refusing `bool`, non-finite, `<= 0`, and unknown keys without
  clamping); added global `--element-size METRES` (validated before command/engine coupling with
  exit `1`, precedence `--element-size` > `case.mesh.element_size` > engine default),
  `solve --engine fem2d` direct case-probe output (refusing `--grid`/`--points` with exit `2`),
  and `magwave converge` (`src/magwave/converge.py`, Richardson order `p` and discretisation error
  on uniform ladders, honest `not estimable` on two-rung/non-uniform ladders, and `WARNING` on
  non-falling deltas); set `"mesh": {"element_size": 0.001}` on
  `examples/steel-cylinder-solenoid-nonlinear.json` as the coarsest rung within `1 %` of Elmer
  (`Bz(0, 0, 0) = 0.14391693899251826 T`, `8 478` nodes / `16 536` elements, `0.0563 %` vs Elmer
  `0.143836 T`, 3-rung Richardson error `0.8068 %` at `p = 1.2514`), leaving
  `examples/magnet-n42-air.json` and the default solver path bit-identical (`docs/adr/0011-mesh-density-control.md`).
- **M5.4c — Cell-aligned virtual-work shift (`+m5.4c`)**:
  enforced exact cell-aligned virtual displacements (`delta = k * h`, integer `k >= 1`) in
  `magwave.fem2d.force.coenergy_force`, refusing sub-cell/non-aligned steps with
  `E_FORCE_DELTA_NOT_ALIGNED` before clearance checks or solving and removing the silent
  `0.25 * max_shift` clamp; added `DeltaStep`, `DeltaStudyResult`, and `coenergy_delta_study`
  (default `(h, 2h, 3h)`) with separate `+delta`/`-delta` mesh-count and gap-cell split
  invariance verification; confirmed asymptotic `O(delta^2)` convergence on the Gate 3 magnet +
  steel plate case at `h = 2.5e-4 m` (`p_per_pair = +2.15022`, `p_fit = +2.15022`,
  `asymptotic = YES`, `F_extrap = 101.37869 +/- 0.25583 N`, `0.8844%` vs Maxwell `102.28330 N`,
  `0.345%` vs Elmer `101.72932 N`) alongside Gate 3 Basis (i) `delta = h = 5.0e-4 m`
  (`102.81233 N`, `0.5146%` vs Maxwell), both PASS on the unchanged `2%` gate; re-based
  `tools/force_report.py` §4 coenergy column to cell-aligned `delta = h` (explicit refusal at
  `h = 1.0e-3 m`); documented findings in `docs/adr/0009-tier1-force-torque.md`.
- **M5.4 — Tier 1 forces (Maxwell stress + coenergy), torque refusal, Tier 0 permeable force gate**:
  `magwave.fem2d.force` (`maxwell_force`, `coenergy_force`, `magnetic_coenergy`, `torque`
  refusing with `E_TORQUE_NOT_MEANINGFUL`) wired into `Fem2dEngine.force` (`+m5.4`), exact
  `BhCurve.magnetic_energy_density`, Tier 0 (`magpylib`) `E_UNSUPPORTED_FORCE_PERMEABLE` refusal,
  Elmer virtual-work cross-check (`tools/elmer_force.py`, `0.545 %` vs Maxwell / `1.065 %` vs
  coenergy), and 7-gate report (`tools/force_report.py`).
- **M5.2 Phase A — Linear permeable steel & FR-041 gate**: versioned material library
  (`magwave.materials` v1 with TEAM 20 `steel-team20` and per-case `mu_r` overrides), additive
  `permeable` and `uniform_field` components in `magwave.case/1`, Tier 0 (`magpylib`) FR-041
  refusal (`E_UNSUPPORTED_PERMEABLE`), and Tier 1 (`fem2d` `+m5.2a`) element-wise linear `nu` and
  Dirichlet applied-field solves validated against the analytic permeable sphere within 1 %.
- **M5.2 Phase B — Nonlinear B–H, consistent Newton, FR-042 convergence reporting, Elmer cross-check**:
  monotone `BhCurve` (`PchipInterpolator` + `MU0`-sloped `Ms` saturation asymptote), consistent
  tangent Newton–Raphson with Armijo backtracking (`magwave.fem2d.nonlinear`), `ConvergenceInfo`
  attached to `Result` and surfaced in `magwave report` and `--max-iterations` (`E_NOT_CONVERGED`),
  plus external Elmer `MagnetoDynamics2D` nonlinear cross-comparison (`tools/elmer_permeable.py`,
  `0.0665 %` agreement at `1.0 A`).

### Changed

- **FR-061 v0.1 acceptance text stops at "export report"**: the desktop GUI requirement now reads
  "import → assign → run → export report" for v0.1; slice planes, iso-surfaces and streamlines remain
  FR-051 and are not in v0.1.

## [0.0.1] — 2026-11-17

### Added

- Phase 0 specification set: research dossier, PRD with requirement IDs and acceptance criteria,
  architecture with the engine protocol, five decision records, four checklists, roadmap, glossary.
- Repository scaffold: `src/magwave` package with version and CLI stub, contract tests, CI
  (lint, format, tests, licence boundary), Apache-2.0 licence, contributing and security policies.

### Notes

- No solver code yet. Nothing in this release computes a field; every capability is specified,
  not implemented. First code lands with milestone M1.
