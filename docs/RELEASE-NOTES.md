# magwave 0.1.1

`magwave 0.1.1` is a fix release over `0.1.0`. The published `0.1.0` artefacts contain the CAD manifest-defect and non-finite-FEM defects fixed in PR #44 and issue #45, so `0.1.1` supersedes `0.1.0`.

This release builds on PR #44 (which split CAD manifest defects into blocking and advisory kinds, failed closed on blocking defects across CLI commands including `export`, added SHA-256 import-digest tamper evidence, and refused non-finite load, solution, residual, and sample values with `Fem2dEngine` bumped to `+m5.4d`) and closes issue #45 (results JSON and CSV artefacts now record manifest defects for attested cases too, while clean attested artefacts remain unchanged). No claim of parity with any commercial package is made; `docs/PRD.md` section 8 records the capability comparison against AMPERES, including the gaps.

## Gate

Every gate was run on this branch at the commit that carries these notes:

- 454 tests pass with 0 failures, 0 errors and 0 skipped (`pytest -q --junit-xml`).
- `python -m magwave bench` passes 27 of 27 cases.
- `ruff check .` and `ruff format --check .` report nothing (93 files already formatted).
- `tools/check_licence_boundary.py` reports no GPL linkage.
- `tools/adr_check_map.py` reports 0 dangling ADR links (26 of 91 constraints are machine-enforced; the other 65 rely on prose alone).
- `tools/render_benchmarks.py --check` reports no drift against `docs/BENCHMARKS.md`.
- `python -m magwave --version` prints `magwave 0.1.1`.

`docs/FR-COVERAGE.md` in the repository holds the per-requirement evidence for PRD section 9.

## Security audit

The sealed `hermes-security` assessment of this repository covers revision `24ac120` (prior to `0.1.0`), not this `0.1.1` tree. It is **partial** as published: 74 of 74 review units read (the tree at `24ac120` holds 143 files), 9 of the 10 OWASP Top 10 categories closed, 19 gaps recorded, and 12 findings (1 medium, 11 low; no critical or high). The off-axis and probe-domain refusals in `0.1.0` addressed the medium finding and two low ones; neither the `0.1.0` run pre-flight nor the PR #44 and issue #45 fixes in `0.1.1` have been audited by that assessment, so this tree is not fully audited. A fresh scan is queued and will be published when it completes.

## Known limitations in v0.1.1

- The sealed security review (`hermes-security`) still covers the `24ac120` (`0.1.0`-era) revision, not this tree, and is partial as published; the `0.1.1` tree is not fully audited.
- The desktop GUI is untested on Windows. The release workflow proves the CLI on `windows-latest`; it does not start the GUI.
- Slice planes, iso-surfaces and field streamlines are not implemented (FR-051).
- Tier 1 is axisymmetric only, `frame.axis: z`. Any other axis is refused by design.
- The README walkthrough has been proven from a fresh VM, not yet by a second person.

## Install

This release is not published to PyPI. Install the wheel attached to this release:

```
pip install magwave-0.1.1-py3-none-any.whl
```

Or install from a source checkout, following the README:

```
pip install -e ".[gui]"
```

## Licence

The core package is Apache-2.0. GPL tooling is confined to subprocesses and is never linked into the package.
