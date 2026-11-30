# magwave 0.1.0

magwave 0.1.0 is the first release. It ships the Tier 0 analytic solver and the Tier 1 axisymmetric
finite-element solver with nonlinear steel and permanent-magnet demagnetization, forces, mesh-density
control, the desktop GUI, CAD import, the full headless CLI, and a benchmark corpus of 27 analytic
cases.

## Gate

Every gate was green at the tagged commit:

- 397 tests pass with 0 failures, 0 errors and 0 skipped (`pytest --junit-xml`).
- `python -m magwave bench` passes 27 of 27 cases.
- `ruff check .` and `ruff format --check .` report nothing.
- `tools/check_licence_boundary.py` reports no GPL linkage.
- `tools/adr_check_map.py` reports 0 dangling ADR links (26 of 91 constraints are machine-enforced; the other 65 rely on prose alone).
- `tools/render_benchmarks.py --check` reports no drift against `docs/BENCHMARKS.md`.

`docs/FR-COVERAGE.md` in the repository holds the per-requirement evidence for PRD section 9.

## Security audit

The sealed `hermes-security` assessment of this repository covers revision `24ac120`. It is partial
as published: 74 of 74 review units read (the tree holds 143 files), 9 of the 10 OWASP Top 10
categories closed, 19 gaps recorded, and
12 findings (1 medium, 11 low; no critical or high). The off-axis and probe-domain refusals in the
following commit (the medium finding and two low ones) are its fixes; the run pre-flight added after
the audit is not itself audited. A fresh scan of this tree is queued and will be published when it
completes.

## Known limitations in v0.1.0

- The desktop GUI is untested on Windows. The release workflow proves the CLI on `windows-latest`; it
  does not start the GUI.
- Slice planes, iso-surfaces and field streamlines are not implemented (FR-051).
- Tier 1 is axisymmetric only, `frame.axis: z`. Any other axis is refused by design.
- The README walkthrough has been proven from a fresh VM, not yet by a second person.

## Install

This release is not published to PyPI. Install the wheel attached to this release:

```
pip install magwave-0.1.0-py3-none-any.whl
```

Or install from a source checkout, following the README:

```
pip install -e ".[gui]"
```

## Licence

The core package is Apache-2.0. GPL tooling is confined to subprocesses and is never linked into the
package.
