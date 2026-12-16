# magwave 0.2.0

`magwave 0.2.0` adds Tier 2: 3D magnetostatics through the Elmer engine adapter. It closes milestone
M7 and supersedes `0.1.1`, which had no 3D solver. Tier 0 and Tier 1 are unchanged and remain the
default where they apply.

This release also carries two measured findings that limit what Tier 2 can be claimed to do. They are
stated in full below, in `CHANGELOG.md`, and in the decision records. A release note that hid them
would be the one dishonest document in the repository.

## Tier 2: what it is, and when to reach for it

Tier 2 solves 3D magnetostatics on a body-fitted volume mesh by driving Elmer as an external process
inside Docker. Elmer is GPL and is never linked or bundled; the boundary is enforced in CI by
`tools/check_licence_boundary.py`. Every solve records the `ElmerSolver` version and the image digest
it ran under, so a result can be re-run.

| Capability | Evidence | Record |
|---|---|---|
| Adapter, pure-Python mesh writers, pinned provenance | air-only loop, refinement | ADR 0014 |
| Linear permeable sphere in a uniform field | closed form, 1 % gate, interior and exterior | ADR 0015 |
| Nonlinear steel, Newton iteration on a measured B-H curve | two-code agreement with Tier 1 | ADR 0016 |
| Open-boundary truncation on a magnetised sphere | `5R`/`10R`/`20R` sweep, 49 probes | ADR 0017 |
| TEAM 20 assembly, coil drive, field | field gate met at `0.3196 %` on the shipped mesh | ADR 0018 |
| TEAM 20 force, Maxwell stress on the pole | gate open, numbers below | ADR 0019 |

Reach for Tier 2 when the problem is genuinely three-dimensional: a multi-body iron assembly, a pole
and yoke, a coil drive that does not reduce to a surface of revolution. Reach for Tier 1 when the
part is round and axisymmetric: it is faster, it has no Docker dependency, and its force computation
passes its gate, which the Tier 2 force does not. Reach for Tier 0 for closed-form shapes and coils,
where it is exact and instant.

## Gates that passed

- **Analytic benchmarks:** 27 of 27 cases pass (`python -m magwave bench`), the same corpus `0.1.1`
  passed.
- **Linear permeable sphere:** the interior uniform field and the on-axis exterior dipole agree with
  their closed forms within the 1 % gate at `mesh_resolution` 1 and 2, with the error falling under
  refinement.
- **Nonlinear steel sphere at `B0 = 0.6 T`:** Tier 2 agrees with Tier 1 `fem2d` within 2 % at the
  centre probe and 5 % at exterior probes, the answer is invariant between 25 and 50 Newton
  iterations, and at low applied field it matches the closed-form linear sphere within 2 %.
  The air-only and linear default decks stay byte-identical to `0.1.1`.
- **Open-boundary truncation,** 49 probes inside `|r| < 5R`, relative L2 error: `1.3758 %` at `5R`,
  `0.2993 %` at `10R`, `0.2703 %` at `20R`, decreasing monotonically against a 2 % ceiling at `20R`.
- **TEAM 20 field:** the sampled mean pole `Bz` reads `-1.744406 T` at 3000 AT against the measured
  `-1.75 T`, which is `0.3196 %` on a 4.5 % gate. Read the field caveat below: that figure is one
  mesh's result.

## The force gate that did not pass

The TEAM 20 force gate asks for `|Fz|` within 5 % of the measured `54.4 N` at 3000 AT. It is open, and
this release ships with it open rather than with the number tuned or the tolerance widened.

| rung | hexes | `Fz` (N) | error vs `54.4 N` | face quadrature spread |
|---|---:|---:|---:|---:|
| shipped | 68 850 | -77.2215 | 41.95 % | 3.04 % |
| r1 | 99 640 | -63.6756 | 17.05 % | 7.56 % |
| r2 | 147 392 | -85.4589 | 57.09 % | 6.48 % |
| r3 | 235 467 | -68.3037 | 25.56 % | 9.02 % |

All four were measured with one integration-surface rule, and on the three refined rungs the surface
sits in resolved air on all six faces rather than inside a single hex layer.

The sequence overshoots and comes back, so the convergence ratio `(F1-F2)/(F2-F3)` is `-1.2698`. A
negative ratio with no sign of settling means there is no observed order, no Richardson
extrapolation, and therefore no discretisation estimate at all. Refining the face quadrature fourfold,
from `(9, 5)` to `(17, 9)` samples per face, does not settle it either: the three refined meshes read
`-59.2007`, `-91.38` and `-75.07 N`, ratio `-1.9737`. The three rungs spread `21.78 N` around a mean
of `72.48 N`, and that spread is the error bar that applies today.

What this means if you model force with Tier 2 now: **the field is trustworthy at the measured
tolerance; the force is not yet validated, and its error is known and reproducible.** A single TEAM 20
force number from this model family is bounded at about **±15 %**. Quote the number with that band,
or do not quote it. The gate test stays a strict `xfail` carrying the pinned failure, so a pass under
5 % would turn the marker into a CI failure and be investigated rather than celebrated.

The ladder, the cause, the quadrature study and the proposed next steps are recorded in
`docs/adr/0019-tier2-force-surface.md`.

## The field gate's caveat

The `0.32 %` figure above is a property of one mesh, not of the model. On the three refined ladder
meshes the same sampled mean pole `Bz` reads `-1.857908 T` (`6.17 %`), `-2.011970 T` (`14.97 %`) and
`-1.870937 T` (`6.91 %`) off the measured `-1.75 T`. The recorded value and its 4.5 % gate are
unchanged, because moving a gate to match a mesh is not a measurement. Anyone quoting `0.32 %` should
quote this paragraph with it.

## Verification on this branch

Every gate was run on this branch at the commit that carries these notes:

- `pytest -q` on this tree: 572 tests collected, 565 passed, 7 skipped (cases gated behind opt-in
  environment flags), 0 failed, 0 errors, exit code 0.
- `python -m magwave bench` passes 27 of 27 cases.
- `ruff check --no-cache .` and `ruff format --check .` report nothing (113 files already formatted).
- `tools/check_licence_boundary.py` reports no GPL linkage.
- `tools/adr_check_map.py` reports 0 dangling ADR links, with 104 of 132 constraints machine-enforced
  and 28 prose-only.
- `tools/render_benchmarks.py --check` reports no drift against `docs/BENCHMARKS.md`.
- A wheel built from this tree prints `magwave 0.2.0` through the console script.

`docs/FR-COVERAGE.md` holds the per-requirement evidence for PRD section 9, and `docs/PRD.md` section
9.1 records the v0.2.0 walk against that gate.

## Upgrade from 0.1.1

- `magwave --version` prints `magwave 0.2.0`, and the `docs/BENCHMARKS.md` header carries the same.
- The case schema is still `magwave.case/2`. No case file needs editing, and existing cases solve
  through the same default engine paths with unchanged numbers.
- Tier 1 results artefacts now record the `Fem2dEngine` version as `0.2.0+m5.4d`, because that string
  tracks the package version. The numeric content of the artefacts is unchanged.
- New in this release: `--engine elmer` for Tier 2, assembly cases with a coil drive and sampled
  averages, `--max-iterations` on the Elmer path, and `force_box` on `ElmerEngine.solve_with_report`.
- Tier 2 needs Docker and the pinned Elmer image. Nothing else in the package acquired a runtime
  dependency, and the core import still pulls no Qt, VTK or CAD package.

## Known limitations in v0.2.0

- **PRD section 9.5 is not met and is not waived.** The fresh-VM leg of the first-run walkthrough is
  proven; the second-person leg is outstanding. Nobody who has never seen this repository has
  followed the README cold, and that step is assigned to the repository owner. This release ships
  with it open.
- The TEAM 20 force is not validated, as set out above: about ±15 %.
- The TEAM 20 field gate's 0.32 % is a single-mesh result.
- Tier 2 geometry is limited to axis-aligned bodies built from the case file. STEP import feeds
  Tiers 0 and 1, not the Tier 2 assembly mesher. TEAM 20's corner radii are omitted, which puts the
  copper volume 11.78 % low (ADR 0018).
- The TEAM 20 box is a 0.5 m cube, not the 1.5 m cube the `10R` truncation point would justify: the
  pinned image cannot solve the larger grids. That truncation residual is a recorded known limit.
- Tier 1 is axisymmetric only, `frame.axis: z`. Any other axis is refused by design.
- The desktop GUI is untested on Windows. The release workflow proves the CLI on `windows-latest`;
  it does not start the GUI.
- Slice planes, iso-surfaces and field streamlines are not implemented (FR-051).
- The sealed `hermes-security` assessment covers revision `24ac120` (prior to `0.1.0`), not this tree,
  and is partial as published: 74 of 74 review units read, 19 gaps recorded, 12 findings (1 medium,
  11 low; no critical or high). Tier 2 has not been audited by that assessment.
- This release is not published to PyPI. The wheel and sdist are attached to the GitHub release.

## Install

Install the wheel attached to this release:

```
pip install magwave-0.2.0-py3-none-any.whl
```

Or install from a source checkout, following the README:

```
pip install -e ".[gui]"
```

Tier 2 additionally needs Docker. The Elmer image is pulled on first use, and each solve records the
`ElmerSolver` version and image digest it ran under.

## Licence

The core package is Apache-2.0. GPL tooling is confined to subprocesses and is never linked into the
package.
