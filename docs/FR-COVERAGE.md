# FR coverage against PRD section 9

This page records what the v0.1 acceptance gate can actually claim, requirement by requirement.
It exists because a green test suite is not the same as an evidenced requirement: three of the
fourteen FRs in the gate had no implementation at all until 2026-11-25, and the CLI's own help text
was the evidence.

Commit this describes: `d3af309` on `main`.
Method: each requirement was read from `docs/PRD.md`, then matched to a named test or a command I
ran. Where nothing could be found, the row says so rather than citing something adjacent.

Column meanings:

- **Satisfied** means a test in CI exercises the acceptance criterion, or I ran the command and saw
  the criterion hold.
- **Unverified** means the behaviour may exist but nothing in CI proves it.
- **Not satisfied** means no implementation exists.

## 9.1 The fourteen requirements

| FR | Requirement | Evidence | Status |
|----|-------------|----------|--------|
| FR-001 | Case round-trips through JSON without loss | `tests/test_cases_roundtrip.py` (23 tests), plus byte-identity asserted for every example | Satisfied |
| FR-002 | Results artefact (JSON and CSV) carries app version, engine name and version, and a hash of the case inputs | `tests/test_results_artefact.py` (9 tests); verified by hand 2026-11-25: artefact beside the case, sha256 equals `sha256sum` of the case, survives deleting the case, byte-identical on re-run | Satisfied |
| FR-003 | Case file declares its unit system and frame; mixed units fail naming the offending field | `tests/test_units_declaration.py` (9 tests); verified by hand: `mm` and `m` cases solve to a bit-identical field, and the error names `case.expected[0].unit` with both values | Satisfied |
| FR-010 | Three-body STEP import with volumes within 0.1 % | `tests/test_cad_import.py` (20 tests) | Satisfied |
| FR-011 | Manifest records skipped bodies and defects | `tests/test_cad_import.py`, `tests/test_defeature.py` (15 tests) | Satisfied |
| FR-020 | NdFeB datasheet Br, Hcb, BHmax within 2 % | `tests/test_materials_magnets.py` (7 tests) | Satisfied |
| FR-030 | Solenoid on-axis field within 1 % at ten points against the closed form | `src/magwave/benchmarks/cases.json` (27 cases) via `magwave bench`, and the residual table in `docs/BENCHMARKS.md` | Satisfied |
| FR-040 | Engine protocol: a dummy engine can be driven end to end | `tests/test_engine_protocol.py` (8 tests) | Satisfied |
| FR-041 | A case needing steel on Tier 0 exits non-zero and names the capability | `tests/test_fr041_gate.py` (4 tests); also observed by hand when `run --engine magpylib` refused the N42 demag case with `E_UNSUPPORTED_DEMAG_CURVE` and exit 2 | Satisfied |
| FR-050 | Sampling at points, lines, planes and volumes, exported as CSV and JSON, matching in-app values exactly | `--grid` covers volumes, planes and lines as degenerate axes; `tests/test_solve_cli.py` (7 tests); `export` byte-identical to `solve` proven in `tests/test_cli_commands.py` and by hand on 2026-11-25 | Satisfied |
| FR-051 | Visualisation: slice planes with \|B\| colour map, vector glyphs, streamlines and iso-surfaces | `tests/test_gui_visualisation.py` (11 tests: slice values vs `engine.sample`, axisymmetric `x=0` mirror symmetry + `\|B\| (T)` unit bar, RK4 streamline direction, `\|B\|` iso-surface bounds/values, Tier 1 capability refusal, headless/opt-in honesty, 10⁴ budget ≤ 100 ms, p90 iso auto value, dipole auto surface not the 6-point blob, user iso value preserved, offscreen render PNG non-flat); `tests/test_report_figures.py` (Qt-free, PyVista-lazy `src/magwave/figures.py` seam shared by `FieldViewport`, `magwave report --figures`, and GUI export; dataset invariants, non-flat sidecar PNGs, `png_is_flat`); `tests/test_gui_walkthrough.py` + `tools/gui_walkthrough.py` (`04-slice.png`, `05-streamlines.png`, `06-iso.png` and the off-screen renders `04-slice-render.png`, `05-streamlines-render.png`, `06-iso-render.png`; flat-PNG rejection test) | Satisfied |
| FR-060 | `run`, `validate`, `export`, `bench` all work headless in CI with no display | `tests/test_cli_commands.py` (15 tests); `tests/test_report_figures.py` (`magwave report --figures DIR` offscreen PNGs + relative `## Figures` links, unsupported-sampler exit 2 refusal, and fresh-subprocess proof that `validate`, `run`, `export`, and `report` without `--figures` import none of `PySide6`/`pyvista`/`matplotlib`); verified by hand with `DISPLAY` unset: `validate` reports every defect at once, `run` writes the artefact and uses exit codes 0/1/2, `export --out -` matches `solve` byte for byte | Satisfied |
| FR-061 | Desktop GUI: open case, assign roles, run, view, export | `tests/test_gui_walkthrough.py` with `tools/gui_walkthrough.py`, offscreen Qt, clicks the real Run button and exercises FR-051 visual layers and the M8 Phase B select / edit-and-rerun steps (`07-selected.png`, `08-edit-rerun.png`); `tests/test_gui_interaction.py` (9 tests: `pick_component` / ray pick on a dipole, viewport highlight + table sync, role change through the shared `assign_role` refusals, parameter edit and re-run against the closed form, bit-identical restore); `tests/test_gui_layout.py` (7 tests: browser tree structure and node order, live node counts, 4-column Components table with the embedded role combo, inspector order FR-051 → Provenance → Solve, toolbar actions and solved pill, solve summary before/after run, no timeline widget); `tests/test_report_figures.py` (`Export Report...` / `export_report(..., figures=True)` writing `<stem>-figures/` beside `<stem>-report.md` and skipping figures cleanly when the engine has no point sampler) | Satisfied as an automated gate (the v0.1 acceptance text ended at "export report"; slice planes, streamlines and iso-surfaces are now also implemented and evidenced under FR-051). The human "new user from the README alone" part is item 9.5 |
| FR-062 | Python API importable without Qt | `tests/test_cad_import.py` asserts that importing `magwave` and `magwave.cad` loads none of OCP, trimesh or PySide6; `tests/test_cli_commands.py` bans PySide6, pyvista and matplotlib on the CLI paths; `tests/test_report_figures.py` verifies `import magwave.figures` and `magwave report` without `--figures` import none of `PySide6`, `pyvista`, or `matplotlib` | Satisfied |
| FR-070 | Benchmark suite runs on every push; a 1 % perturbation to any expected value fails it | `tests/test_benchmarks.py` (15 tests); `magwave bench` runs in CI on Python 3.12 and 3.13 and on the `cad` job | Satisfied |

## 9.2 Benchmark thresholds

27 analytic cases are green (the gate asks for at least 12). Solenoid and cuboid residuals in
`docs/BENCHMARKS.md` are between 1e-12 and 1.4e-5 relative, far inside the 1 % requirement. The
two-magnet force case is gated through the delta-convergence work recorded in ADR 0009, where the
extrapolated value carries a stated uncertainty band rather than a single hand-picked step.

Status: Satisfied.

## 9.3 BENCHMARKS.md regenerated by CI and committed by the release workflow

`.github/workflows/release.yml` regenerates the table with `tools/render_benchmarks.py` and then
runs `git diff --exit-code docs/BENCHMARKS.md`, so a committed table that differs from a fresh render
fails the release build. The gate was proved by breaking it on purpose: run 45741827205 carried a
hand-edited benchmark number and failed on exactly that step, with the `windows` and `publish` jobs
skipped. The following run, 45742031877, was green after the revert.

Status: Satisfied.

## 9.4 Licence clean, no network at runtime

Licence: `tools/check_licence_boundary.py` runs in CI and reports no GPL linkage.

Network: `tests/test_offline_runtime.py` replaces `socket.socket`, `socket.create_connection` and
`socket.getaddrinfo` with a raising stub, then runs the `validate`, `run` and `solve` paths inside
that block. A second test proves the stub itself trips on all three calls, so the test cannot pass by
being inert. It runs in the CI `build` job on every push.

Status: Satisfied.

## 9.5 First-run walkthrough executed by a second person or fresh VM

A fresh-VM equivalent was run on 2026-11-25: a clean `ubuntu:24.04` container, `git clone` from
GitHub, and nothing but the README. It failed three times before it passed, and each failure was a
real first-run defect:

1. A bare Ubuntu 24.04 image has no `git`, `python3`, `pip3` or compiler. The Quickstart started at
   `git clone` and listed no prerequisites.
2. With the `[gui]` extra correctly installed, the GUI reported that the extra was missing, because
   `require_gui()` turned every `ImportError` into that one message. The real error was
   `libGL.so.1: cannot open shared object file`.
3. Installing the five packages CI installs was still not enough on a minimal image; the next failure
   was `libglib-2.0.so.0`.

The fixes are in PR #37: a Prerequisites section with the verified package list, and a
`require_gui()` that separates "extra absent" from "system library missing" and names the library and
its Ubuntu package. After them, the same bare-image run installs the README's seven packages and
`tools/gui_walkthrough.py` prints PASS with `1.6000000000000004e-06` against `1.6e-06`, exit 0.

Status: Satisfied for the fresh-VM leg. PR #37 merged as `3f429c6`, and the leg was re-proven on
2026-11-29 at `d3af309` in a bare `ubuntu:24.04` container with `git`, `python3`, `pip3` and `cc`
absent, installing only the README's two package blocks and then `pip install -e ".[gui]"`. With
no display, `QT_QPA_PLATFORM=offscreen tools/gui_walkthrough.py` printed
`PASS: Bz solved 1.6000000000000004e-06 vs expected 1.6e-06`, and `magwave report` printed the probe
row the README promises. The second-person leg is still open: nobody has yet followed the README
cold without help from someone who knows the answers.

Resolved 2026-11-25: FR-061's acceptance text now reads "import STEP, assign, run, export report" for
v0.1, with slice planes left to FR-051. The PRD no longer promises a step this release cannot perform.

## What stands between this page and a v0.1 tag

1. The 9.5 second-person leg. Someone who has never seen the repository follows the README from a
   fresh clone through import, assign, run and export report, without help from someone who knows the
   answers. The fresh-VM leg is done; this one is a process step, not code.
2. The release itself: tag `v0.1.0` at the reviewed commit, publish the notes in
   `docs/RELEASE-NOTES.md` as the release body, and attach the wheel to the release. The version bump
   is already done: `pyproject.toml`, `src/magwave/__init__.py` and the `docs/BENCHMARKS.md` header
   all read 0.1.0.

Everything else in section 9 is now evidenced by a test or a run.
