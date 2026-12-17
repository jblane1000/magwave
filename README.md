# MagWave

Open-source 3D magnetic field simulator for **permanent magnets, coils and steel**.

MagWave is built for the case the existing tools get wrong: you have a **CAD assembly**, you need to know
the field, and you do not want to spend five figures or a weekend on solver input files.

> **Status: v0.3.0 (2026-12-17), milestones M0–M8 complete.** Milestone M8 turns the desktop GUI
> into a workbench: FR-051 3D visual layers (`|B| (T)` slice planes, RK4 streamlines, and
> 90th-percentile auto iso-surfaces), viewport component picking, role assignment and parameter
> editing/re-run, the Browser Canvas layout, and sidecar report figures (`magwave report --figures`
> and GUI **Export Report...**). Tier 0, Tier 1, and Tier 2 solvers, schema, and benchmarks are
> unchanged. Two Tier 2 limits from v0.2.0 remain unchanged: the TEAM 20 field gate passes at
> 0.32 % on the shipped mesh only (6.17 / 14.97 / 6.91 % on finer meshes), and the TEAM 20 force gate
> is open because `|Fz|` does not converge under refinement, so no TEAM 20 force from this model is
> quoted to better than about ±15 %. M8 ships with three stated limits: picking is geometry-only on
> placeholder meshes and the live OpenGL click path is wired but only exercised through the same
> handlers offscreen; the CLI figure set is the GUI defaults only; and offscreen rendering needs no GPU
> but emits EGL/VTK warnings on hosts without a render device. A universal wheel (`py3-none-any`) and
> sdist are attached to GitHub releases. Details in [docs/RELEASE-NOTES.md](docs/RELEASE-NOTES.md) and
> [docs/ROADMAP.md](docs/ROADMAP.md).

## Why this exists

In roughly 2022 the author's employer evaluated a commercial 3D magnetostatics package over a video
demo, sending one assembly STEP file as the test piece. The demo produced a picture and no recoverable
number; the tool was never purchased. Four years later there is still nothing to re-run.

That is the failure MagWave is designed against: a result you cannot re-run is not a result. Every case
is a versioned file, every number is written to disk, and every claim in the docs names the benchmark it
rests on.

## Scope, honestly

| Tier | Answers | Cannot answer | Status |
|---|---|---|---|
| **0 — analytic** | field of block/cylinder/ring magnets and coils anywhere, instantly; forces between magnets | anything containing permeable (steel) material | implemented |
| **1 — 2D / axisymmetric FEM** | steel, saturation, forces on round or constant-section parts: solenoids, pot magnets, magnetizing fixtures, speakers | arbitrary 3D assemblies | implemented — linear and nonlinear steel, permanent-magnet demagnetization, forces, mesh-density control |
| **2 — 3D FEM** | arbitrary assemblies with iron, saturation, forces | speed of a 40-year commercial BEM kernel; force validated to no better than about ±15 % today | implemented for assemblies of axis-aligned bodies through the Elmer adapter (Docker); TEAM 20 field and force measured, force gate open |
| **3 — transient / eddy** | capacitor-discharge pulses, eddy currents, motion | — | research |

Tier 0 cannot answer a magnetizing fixture, because a fixture has a steel body. Tier 0 exists to prove
the whole pipeline — CAD view, materials, results, report, tests — cheaply and exactly, so that the
first real solver drops into a tested frame.

## Method is chosen by the physics, not by taste

- **Analytic** — canonical shapes only. Exact, instant, no mesh, blind to permeable material.
- **FEM** (volume mesh) — nonlinear steel, arbitrary geometry. Needs a bounded air region.
- **BEM / integral** — open regions and exact boundaries come free; nonlinear iteration is the hard part.
  This is why commercial magnetostatics is BEM.

## Validation is the product

No feature is "done" because it looks right. Each claim is tied to one of four rungs:

1. **Closed-form analytics** — dipole, loop, finite solenoid (elliptic integrals), magnetized cuboid and
   cylinder.
2. **Published benchmarks** — Compumag **TEAM** problems with cross-code results in the open literature
   (**TEAM 20** is the 3D static-force problem).
3. **An independent second code** agreeing on the same geometry to a stated tolerance.
4. **A calibrated Hall probe** on a real part.

See [docs/CHECKLISTS/validation.md](docs/CHECKLISTS/validation.md).

## Licence

**Apache-2.0.** Note the deliberate boundary: `gmsh` and Elmer are **GPL** and are only ever invoked as
external processes — never linked, never bundled. Qt (PySide6) is LGPL and is dynamically linked.
See [docs/adr/0002-licence-strategy.md](docs/adr/0002-licence-strategy.md).

## Documentation

- [docs/RESEARCH.md](docs/RESEARCH.md) — the tool landscape, the priced reference, verified licences.
- [docs/PRD.md](docs/PRD.md) — requirements with IDs and acceptance criteria; the parity matrix.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — layers, the engine protocol, the case file.
- [docs/ROADMAP.md](docs/ROADMAP.md) — milestones M0–M8.
- [docs/adr/](docs/adr/) — decision records (stack, licence, engines, UI, validation).
- [docs/CHECKLISTS/](docs/CHECKLISTS/) — release, validation, mesh quality, CAD import.

## Prerequisites

Before cloning and creating a virtual environment:

- **Base tools:** Python 3.12 or newer, `git`, and `python3-venv`. On Ubuntu / Debian:

  ```bash
  sudo apt-get update && sudo apt-get install -y git python3-venv
  ```

- **Desktop GUI system libraries:** Installing the Python `[gui]` extra (`pip install -e ".[gui]"`) alone is **not** sufficient on a minimal Linux or container image, because Qt 6 (`PySide6`) and VTK (`pyvista`) dynamically link system OpenGL, GLib, font, and windowing shared libraries. On Ubuntu 24.04 (verified in a clean `ubuntu:24.04` container running `tools/gui_walkthrough.py`), install:

  ```bash
  sudo apt-get install -y --no-install-recommends \
    libgl1 libegl1 libglib2.0-0 libfontconfig1 libxkbcommon0 libdbus-1-3 libxrender1
  ```

  In particular, `libgl1` provides `libGL.so.1`, `libglib2.0-0` provides `libglib-2.0.so.0`, and `libfontconfig1` pulls `libfontconfig.so.1` and `libfreetype.so.6`.

- **Headless / CLI users:** None of these GUI system libraries (or the `[gui]` extra) are needed for the CLI (`validate`, `run`, `solve`, `export`, `report`, `bench`, `converge`). If you are running headless without the desktop window, you can skip the GUI system packages entirely.

## Quickstart

This walkthrough uses the shipped point-dipole example (`examples/solve-dipole.json`) and runs offline from a fresh checkout.

1. **Create a virtual environment and install MagWave with the `gui` extra:**

   ```bash
   git clone https://github.com/jblane1000/magwave.git
   cd magwave
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -e ".[gui]"
   ```

2. **Open the shipped example case in the desktop window:**

   ```bash
   magwave gui examples/solve-dipole.json
   ```

   The window uses the Browser Canvas layout: an application bar (`File`/`Simulation` menus, document tab, engine and rung chips), a toolbar (`Open Case...`, `Run`, `Export Report...`, and a live solved pill), a left model-tree browser with five counted nodes over the detail tables, the centre `3D Field View (PyVista)`, and a right Inspector (`Visualisation (FR-051)` → `Provenance (Engine & Rung)` → `Solve`). With `examples/solve-dipole.json` loaded you will see:
   - **Case**: `dipole_axis_Bz` (`examples/solve-dipole.json`)
   - **Provenance (Engine & Rung)**: `Engine ID: magpylib`, the installed `Engine Version`, `Rung: second-code`, and the solver `Method`
   - **Components / Role Assignment**: `m1` (`dipole`, `moment=(0.0, 0.0, 1.0) A m^2`) — switching a component's kind works where `magwave.case/2` permits it (e.g. magnet `cuboid` ↔ `cylinder`, coil `loop` ↔ `solenoid`); unsupported assignments such as `steel (permeable)` report a blocking explanation in **Validation & Solver Problems**
   - **Probes**: `probe #0` at `(0.0, 0.0, 0.5)` m requesting `B`, component `z` (`T`)
   - **Expected Values**: check `dipole_B`, `Bz = 1.6e-06 T`, tolerance `1e-09`

3. **Run the solve:** click **Run** (or press `F5`). The engine runs `validate()` first and then solves `probe #0`, showing `1.6000000000000004e-06` `T` under `rung: second-code`.

4. **Read and interact with the 3D Field View (PyVista):**
   - **What it shows**: 3D component geometry (a sphere for a dipole, box/cylinder for magnets, circle/cylinder for coils), probe points coloured by the solved scalar (`B (T)`), 3D `B`-vector arrow glyphs at each solved probe point, opt-in FR-051 field layers under **Visualisation (FR-051)** (a slice plane on `x`/`y`/`z` coloured by `|B| (T)`, batched RK4 field streamlines, and `|B| (T)` iso-surfaces whose auto level is the 90th percentile of finite volume samples), real offscreen PyVista renders when running headless, and viewport interaction (pick a component to highlight it and sync the table selection, assign its role through the same validation as the table, and edit parameters in **Selected Component** before re-running). Engines without a point sampler (Tier 1 `fem2d`, Tier 2 `elmer`) keep the geometry/probe view and report `not available on this engine` instead of drawing an empty layer.
   - **Limits**: picking is geometry-only on placeholder meshes, and the live OpenGL click path is wired in `FieldViewport` but only exercised through the same handlers offscreen; offscreen rendering needs no GPU, but emits EGL/VTK warnings on hosts without a render device.

5. **Export the Markdown report:** click **Export Report...** (or press `Ctrl+E`) and save to the default filename `dipole_axis_Bz-report.md`. On engines that support point sampling, the GUI export also writes `<stem>-figures/` (`<stem>-slice.png`, `<stem>-streamlines.png`, `<stem>-iso.png`) beside the report and appends a `## Figures` section (skipping figures cleanly on engines without a point sampler). Headless CLI equivalents: `magwave report examples/solve-dipole.json --out dipole_axis_Bz-report.md` (no figures) or with `--figures dipole_axis_Bz-figures` (sidecar figures).

   Open `dipole_axis_Bz-report.md` (for example with `cat dipole_axis_Bz-report.md`). You should see the provenance header (`engine: magpylib`, `rung: second-code`), the fenced JSON summary at the bottom, and this probe table line:

   ```text
   | probe #0 (0.0, 0.0, 0.5) m | B | z | 1.6000000000000004e-06 | T | 1.6e-06 | 1e-09 | PASS |
   ```

### Automated offscreen GUI walkthrough

To verify the desktop window end-to-end without a display server (PRD FR-061), run the offscreen walkthrough script against the shipped example:

```bash
python tools/gui_walkthrough.py --case examples/solve-dipole.json --shots /tmp/gw
```

- **Screenshots written to `--shots`:** `01-loaded.png` (window immediately after loading the case), optional `02-dialog.png` / `02-dialog-<n>.png` (if clicking **Run** opens any visible dialog), `03-after-run.png` (window after solving and closing any dialogs), `04-slice.png` (after enabling the `|B| (T)` slice plane), `05-streamlines.png` (after enabling streamlines), `06-iso.png` (after enabling and contouring a `|B|` iso-surface), the offscreen PyVista renders `04-slice-render.png`, `05-streamlines-render.png`, and `06-iso-render.png`, `07-selected.png` (after picking the component in the viewport), and `08-edit-rerun.png` (after editing the dipole moment and re-running, followed by a bit-identical restore check).
- **`PASS` / `FAIL` and exit status:** prints a single `PASS:` or `FAIL:` summary line comparing the solved value read from `probes_table` against the case's expected value and tolerance. Pass/fail checks read live Qt widget state (`probes_table` column 4), in-memory PyVista datasets, and verify that each offscreen-rendered PNG is non-flat. Exit status `0` means the **Run** button was enabled, every solved probe was within tolerance, and the FR-051/FR-061 checks passed.
- **Qt offscreen stderr noise:** `This plugin does not support propagateSizeHints()` on stderr comes from Qt's `offscreen` platform plugin, and EGL/VTK warnings may appear on GPU-less hosts; neither is a failure when the walkthrough exits `0`.

## CLI usage

All CLI commands run headless with no display server (`DISPLAY` unset). Default headless paths (`validate`, `run`, `export`, and `report` without `--figures`) import no `PySide6`, `pyvista`, or `matplotlib`:

```bash
# Validate a case JSON structurally only (no engine is checked; exits 0 when valid, 1 on errors)
magwave validate examples/solve-dipole.json [--json report.json]

# Pre-flight whether a specific engine will accept the case without solving or writing artefacts
magwave run examples/solve-dipole.json --engine fem2d --dry-run

# Load, validate, evaluate the case probes, write .results.json/.results.csv, and print summary
magwave run examples/solve-dipole.json [--engine magpylib|fem2d] [--element-size METRES] [--results-dir DIR] [--dry-run]

# Sample B on points or a grid and write CSV or JSON to a file or stdout ('-')
magwave export examples/solve-dipole.json --points "0,0,0.5" [--format csv|json] [--out PATH|-]

# Render a Markdown report, optionally with default FR-051 sidecar PNG figures and a '## Figures' section
magwave report examples/solve-dipole.json --out dipole-report.md [--figures dipole-figures]
```

Exit codes for `magwave run`: `0` on success (or with `--dry-run`, the engine would accept the case and nothing was solved), `1` when the case fails to load or validate, and `2` when the selected engine refuses the case.

For `magwave report --figures DIR`: renders the GUI default figure set only (`z` mid-plane slice, 90th-percentile auto iso-surface, and probe-seeded streamlines) and exits `2` when `--figures` is requested on an engine with no point sampler (`fem2d`, `elmer`).

## Tier 2: 3D magnetostatics

Tier 2 runs a 3D magnetostatic solve through the Elmer adapter. It needs Docker and an Elmer image
(`scimulate/elmer:latest` by default); Elmer is GPL and is invoked as an external process, never
linked or bundled (see [docs/adr/0002-licence-strategy.md](docs/adr/0002-licence-strategy.md)). The
solve report records the `ElmerSolver` version and the digest of the image it ran under, so a result
can be traced back to the exact binary that produced it.

```bash
magwave run examples/team20-field-3000at.json --engine elmer --dry-run
magwave solve examples/team20-field-3000at.json --engine elmer --max-iterations 50
```

Reach for Tier 2 when the part is not axisymmetric, or when the assembly is genuinely
three-dimensional. Reach for Tier 1 when the problem is round and axisymmetric: it is faster, it has
no Docker dependency, and its forces pass their gate, which the Tier 2 force does not. Tier 0 stays
the answer for closed-form shapes and coils.

What it does today: single magnets, air-only coils, linear permeable spheres, nonlinear steel with a
Newton iteration on a measured B-H curve, multi-body axis-aligned assemblies with a coil drive, and
Maxwell-stress force on a body face set.

What it does not do, measured rather than assumed:

- **Forces are not validated.** TEAM 20 `|Fz|` does not converge under mesh refinement: 77.2215,
  63.6756, 85.4589 and 68.3037 N across four densities against a measured 54.4 N, convergence ratio
  -1.2698, so no observed order and no extrapolation exist. Treat any Tier 2 force as good to about
  ±15 % and no better ([docs/adr/0019-tier2-force-surface.md](docs/adr/0019-tier2-force-surface.md)).
- **The TEAM 20 field gate's 0.32 % is a single-mesh result.** The same average reads 6.17, 14.97 and
  6.91 % on the three finer ladder meshes.
- Geometry is limited to axis-aligned bodies meshed from the case file; STEP import feeds Tiers 0 and
  1, not the Tier 2 assembly mesher. TEAM 20's corner radii are omitted, which puts the copper volume
  11.78 % low (ADR 0018).
- The TEAM 20 box is a 0.5 m cube, not the 1.5 m cube the 10R truncation point would justify, because
  the pinned image cannot solve the larger grid. That truncation residual is a recorded known limit.

## Development

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
```

The tier-2 field gate is a real solve and is not part of the default suite: it is gated behind an env
var, and CI runs it as a separate path-filtered workflow (`team20-solve`) only when a change can move the
answer. Run it yourself with:

```bash
MAGWAVE_TEAM20_SOLVE=1 pytest -q -k team20
```

The GUI and CAD extras are optional and heavier (`[step]` pulls `cadquery-ocp`/VTK at ~1.2 GB installed; `[mesh]` pulls `trimesh` at ~15 MB):

```bash
uv pip install -e ".[dev,gui,step,mesh]"
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bring a benchmark, not an opinion.
