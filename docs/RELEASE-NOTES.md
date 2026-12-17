# magwave 0.3.0

`magwave 0.3.0` closes milestone M8, turning the desktop GUI into a full workbench. It adds FR-051
3D field visualisation (slice planes with a `|B| (T)` colour map, RK4 streamlines, and iso-surfaces),
viewport component picking, role assignment and live parameter editing/re-run (FR-061), the Browser
Canvas layout, and sidecar report figures (`magwave report --figures` and GUI **Export Report...**).
It supersedes `0.2.0` (whose notes remain in `CHANGELOG.md`).

The physics engines (Tier 0, Tier 1, Tier 2), the `magwave.case/2` schema, the CLI (apart from the
new `--figures` option on `report`), and all 27 analytic benchmarks are unchanged. Both measured Tier 2
limits from `0.2.0` remain unchanged and are restated under Known limitations below.

## A short tour

1. **Open a case:** launch `magwave gui examples/solve-dipole.json` (or use **Open Case...** in the
   toolbar). The Browser Canvas shell shows the counted model tree on the left (`Case`,
   `Components / Role Assignment`, `Probes`, `Expected Values`, `Validation & Solver Problems`), the
   3D Field View in the centre, and the Inspector (`Visualisation (FR-051)` → `Provenance (Engine &
   Rung)` → `Solve`) on the right.
2. **Assign roles:** change a component's role from the `Role` column in **Components / Role
   Assignment** or from the viewport role selector when a component is picked. Both paths share the
   same validation and surface refusals (such as `E_ROLE_FORBIDDEN`) in **Validation & Solver
   Problems**.
3. **Run:** click **Run** (or press `F5`). The engine validates first, solves the probes, updates the
   live solved pill in the toolbar, and colours probe points with 3D `B`-vector arrow glyphs.
4. **Visual layers (FR-051):** toggle opt-in controls under **Visualisation (FR-051)** for a slice
   plane (`x`/`y`/`z` axis and offset, `|B| (T)` colour bar), batched RK4 field-line streamlines, and
   `|B| (T)` iso-surfaces (default auto level: 90th percentile of finite volume samples). Engines
   without a point sampler (`fem2d`, `elmer`) keep the geometry/probe view and report `not available
   on this engine`.
5. **Select, edit, and re-run:** pick a component in the viewport to highlight its mesh and sync the
   table row, edit parameters (such as dipole moment, magnet `Br`, coil current/turns, or centre)
   under **Selected Component**, and click **Run** again to re-solve.
6. **Export report with figures:** click **Export Report...** (`Ctrl+E`) to write
   `<stem>-report.md` and, on engines with a point sampler, `<stem>-figures/` (`<stem>-slice.png`,
   `<stem>-streamlines.png`, `<stem>-iso.png`) beside it with a `## Figures` section.

## How to launch

Desktop GUI:

```bash
magwave gui examples/solve-dipole.json
```

Headless CLI report with sidecar PNG figures:

```bash
magwave report examples/solve-dipole.json --out dipole-report.md --figures dipole-figures
```

Default headless CLI paths (`validate`, `run`, `export`, and `report` without `--figures`) still
import no `PySide6`, `pyvista`, or `matplotlib`. Requesting `--figures` on an engine without a
point sampler exits cleanly with status `2`.

## What is unchanged

- **Solvers and schema:** Tier 0 (`magpylib`), Tier 1 (`fem2d`), Tier 2 (`elmer`), and the
  `magwave.case/2` schema are unchanged; existing case files solve with unchanged numbers.
- **Benchmarks:** 27 of 27 analytic cases pass (`python -m magwave bench`).
- **Tier 2 limits:** the TEAM 20 force gate remains open (force does not converge under refinement;
  treat any Tier 2 force as good to about ±15 %, `docs/adr/0019-tier2-force-surface.md`), and the
  TEAM 20 field gate's `0.32 %` figure remains a single-mesh result (`6.17 %`, `14.97 %`, and
  `6.91 %` on the three refined ladder meshes).

## Verification on this branch

Every gate was run on this branch at the commit that carries these notes:

- `pytest -q`: 622 tests collected, 615 passed, 7 skipped (cases gated behind opt-in environment
  flags), 0 failed, 0 errors, exit code 0.
- `python -m magwave.cli bench`: passes 27 of 27 cases.
- `ruff check --no-cache .` and `ruff format --check .`: all checks passed (121 files already
  formatted).
- `tools/check_licence_boundary.py`: licence boundary OK (no GPL linkage).
- `tools/adr_check_map.py`: 0 dangling ADR links, with 106 of 136 constraints enforced and 30
  prose-only across 18 ADRs.
- `tools/render_benchmarks.py --check`: `docs/BENCHMARKS.md: up to date`.
- A wheel (`magwave-0.3.0-py3-none-any.whl`) built from this tree and installed into a fresh
  Python 3.12 virtual environment prints `magwave 0.3.0` through the console script.

`docs/FR-COVERAGE.md` holds the per-requirement evidence for PRD section 9, and `docs/PRD.md` section
9.2 records the v0.3.0 walk against that gate.

## Upgrade from 0.2.0

- `magwave --version` prints `magwave 0.3.0`, and the `docs/BENCHMARKS.md` header carries the same.
- The case schema is still `magwave.case/2`. No case file needs editing, and existing cases solve
  through the same default engine paths with unchanged numbers.
- Tier 1 results artefacts now record the `Fem2dEngine` version as `0.3.0+m5.4d`, because that string
  tracks the package version. The numeric content of the artefacts is unchanged.
- New in this release: FR-051 visual layers, viewport picking/role assignment/parameter editing and
  re-run, the Browser Canvas layout, `magwave report --figures DIR`, and sidecar figures from GUI
  **Export Report...**.
- No new core runtime dependencies were added. `magwave report --figures` renders through `pyvista`
  from the `[gui]` extra; default headless CLI paths remain free of `PySide6`, `pyvista`, and
  `matplotlib`.

## Known limitations in v0.3.0

- **PRD section 9.5 is not met and is not waived.** The fresh-VM leg of the first-run walkthrough is
  proven; the second-person leg is **not met** and is not waived. Nobody who has never seen this
  repository has followed the README cold; that step is scheduled for the evening of 2026-12-17.
  This release ships with it open.
- **Viewport picking is geometry-only on placeholder meshes.** The live OpenGL click path is wired
  in `FieldViewport`, but is only exercised through the same pick handlers offscreen.
- **The CLI figure set is the GUI defaults only.** `magwave report --figures DIR` renders the `z`
  mid-plane slice, the 90th-percentile auto iso-surface, and probe-seeded streamlines.
- **Offscreen rendering warnings on GPU-less hosts.** Offscreen rendering needs no GPU, but emits
  EGL/VTK warnings on hosts without a render device.
- **TEAM 20 force is not validated (unchanged from 0.2.0):** about ±15 %, gate pinned as a strict
  `xfail` (`docs/adr/0019-tier2-force-surface.md`).
- **TEAM 20 field gate's 0.32 % is a single-mesh result (unchanged from 0.2.0):** `6.17 %`,
  `14.97 %`, and `6.91 %` on the three finer ladder meshes.
- **Tier 2 geometry and domain limits (unchanged from 0.2.0):** axis-aligned bodies built from the
  case file (STEP import feeds Tiers 0 and 1, not the Tier 2 assembly mesher); TEAM 20's corner
  radii are omitted (copper volume 11.78 % low, ADR 0018); the TEAM 20 box is a 0.5 m cube rather
  than a 1.5 m cube.
- **Tier 1 axis limit:** axisymmetric only, `frame.axis: z`.
- **Desktop GUI on Windows:** untested on Windows. The release workflow proves the CLI on
  `windows-latest`; it does not start the GUI.
- **Security audit scope:** the sealed `hermes-security` assessment covers revision `24ac120` (prior
  to `0.1.0`), not this tree, and is partial as published (74 of 74 review units read, 19 gaps
  recorded, 12 findings: 1 medium, 11 low; no critical or high). Tier 2 and M8 have not been audited
  by that assessment.
- **Distribution:** this release is not published to PyPI. The wheel and sdist are attached to the
  GitHub release.

## Install

Install the wheel attached to this release:

```bash
pip install magwave-0.3.0-py3-none-any.whl
```

Or install from a source checkout, following the README:

```bash
pip install -e ".[gui]"
```

Tier 2 additionally needs Docker. The Elmer image is pulled on first use, and each solve records the
`ElmerSolver` version and image digest it ran under.

## Licence

The core package is Apache-2.0. GPL tooling is confined to subprocesses and is never linked into the
package.
