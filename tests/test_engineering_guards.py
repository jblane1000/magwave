"""Tests for tools/engine_guard.py and tools/adr_check_map.py.

These two tools are the deterministic replacements for prose rules, so they are
tested the way a rule should be: with a positive case that proves they fire and a
negative case that proves they stay quiet. A guard that never blocks is worse than
no guard, because it creates the impression of enforcement.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GUARD = REPO / "tools" / "engine_guard.py"
MAPPER = REPO / "tools" / "adr_check_map.py"


def _run(args, cwd=None, timeout=60):
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd,
    )


# --------------------------------------------------------------------------- guard


def test_guard_is_clear_on_a_quiet_repository(tmp_path):
    (tmp_path / ".git").mkdir()
    proc = _run([str(GUARD), "--repo", str(tmp_path), "--json"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["clear"] is True
    assert payload["engines"] == []


def test_guard_blocks_when_an_engine_already_owns_the_repo(tmp_path):
    """Positive control: a process named `agy` running in the tree must block."""
    (tmp_path / ".git").mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    engine = fake_bin / "agy"
    engine.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n", encoding="utf-8")
    engine.chmod(0o755)

    child = subprocess.Popen([str(engine)], cwd=tmp_path)
    try:
        proc = _run([str(GUARD), "--repo", str(tmp_path), "--json"])
        payload = json.loads(proc.stdout)
        assert proc.returncode == 3, f"expected block, got {proc.returncode}: {proc.stderr}"
        assert payload["blocked"] is True
        assert any(row["pid"] == child.pid for row in payload["engines"])
        assert payload["engines"][0]["matched_by"] in {"cwd", "cmdline"}
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_guard_ignores_an_engine_in_a_different_repository(tmp_path):
    """Negative control: the bake-off runs two engines on two clones, which is legal."""
    other = tmp_path / "other"
    target = tmp_path / "target"
    for path in (other, target):
        (path / ".git").mkdir(parents=True)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    engine = fake_bin / "agy"
    engine.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n", encoding="utf-8")
    engine.chmod(0o755)

    child = subprocess.Popen([str(engine)], cwd=other)
    try:
        proc = _run([str(GUARD), "--repo", str(target), "--json"])
        assert proc.returncode == 0, f"cross-repo engine must not block: {proc.stderr}"
        assert json.loads(proc.stdout)["clear"] is True
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_guard_detects_the_repo_path_inside_a_prompt(tmp_path):
    """Real incident shape: the engine's cwd was the tree but the prompt named it too."""
    (tmp_path / ".git").mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    engine = fake_bin / "agy"
    engine.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n", encoding="utf-8")
    engine.chmod(0o755)

    child = subprocess.Popen([str(engine), "--print", f"work in {tmp_path} please"], cwd=tmp_path)
    try:
        payload = json.loads(_run([str(GUARD), "--repo", str(tmp_path), "--json"]).stdout)
        assert payload["blocked"] is True
        row = next(r for r in payload["engines"] if r["pid"] == child.pid)
        assert row["matched_by"] in {"cwd", "cmdline"}
    finally:
        child.terminate()
        child.wait(timeout=10)


def test_guard_force_overrides_with_a_warning(tmp_path):
    (tmp_path / ".git").mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    engine = fake_bin / "agy"
    engine.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n", encoding="utf-8")
    engine.chmod(0o755)

    child = subprocess.Popen([str(engine)], cwd=tmp_path)
    try:
        proc = _run([str(GUARD), "--repo", str(tmp_path), "--force"])
        assert proc.returncode == 0
        assert "WARNING" in proc.stderr
    finally:
        child.terminate()
        child.wait(timeout=10)


# -------------------------------------------------------------------------- mapper


def _write_adr(root: Path, name: str, body: str) -> None:
    adr_dir = root / "docs" / "adr"
    adr_dir.mkdir(parents=True, exist_ok=True)
    (adr_dir / name).write_text(body, encoding="utf-8")


def test_mapper_accepts_a_resolvable_link(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "def test_guard_case():\n    assert True\n", encoding="utf-8"
    )
    _write_adr(
        tmp_path,
        "0001-demo.md",
        "# Demo\n\n- **Rule one.** Do the thing. — enforced-by: tests/test_x.py::test_guard_case\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path), "--json"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["enforced"] == 1
    assert payload["dangling"] == []


def test_mapper_fails_on_a_dangling_link(tmp_path):
    """A constraint claiming a test that does not exist is a false claim, so it fails."""
    _write_adr(
        tmp_path,
        "0002-demo.md",
        "# Demo\n\n- **Rule two.** Do the thing. — enforced-by: tests/test_nope.py::test_missing\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path)])
    assert proc.returncode == 1
    assert "DANGLING" in proc.stdout
    assert "tests/test_nope.py" in proc.stdout


def test_mapper_fails_on_a_symbol_that_is_not_defined(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "def test_present():\n    pass\n", encoding="utf-8"
    )
    _write_adr(
        tmp_path,
        "0003-demo.md",
        "# Demo\n\n- **Rule three.** — enforced-by: tests/test_x.py::test_absent\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path)])
    assert proc.returncode == 1
    assert "test_absent" in proc.stdout


def test_mapper_reports_untagged_constraints_and_strict_fails(tmp_path):
    _write_adr(
        tmp_path,
        "0004-demo.md",
        "- **Untagged rule.** Nobody checks this.\n- **Tagged rule.** Checked. — enforced-by: docs/adr/0004-demo.md\n",
    )
    lenient = _run([str(MAPPER), "--root", str(tmp_path)])
    assert lenient.returncode == 0
    assert "untagged 1" in lenient.stdout

    strict = _run([str(MAPPER), "--root", str(tmp_path), "--strict"])
    assert strict.returncode == 1


def test_mapper_on_this_repository_has_no_dangling_links():
    """The real repository must not claim an enforcement that does not exist."""
    proc = _run([str(MAPPER), "--root", str(REPO), "--json"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dangling"] == []
    assert payload["constraints"] > 0


def test_mapper_reads_a_tag_on_a_continuation_line(tmp_path):
    """A constraint wraps in prose; the tag may sit on the line that continues it."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_y.py").write_text(
        "def test_wrapped() -> None:\n    pass\n", encoding="utf-8"
    )
    _write_adr(
        tmp_path,
        "0005-demo.md",
        "# Demo\n\n- **A long rule that wraps across lines** because the sentence keeps going\n"
        "  and the enforcement tag ends up here. -- enforced-by: tests/test_y.py::test_wrapped\n",
    )
    payload = json.loads(_run([str(MAPPER), "--root", str(tmp_path), "--json"]).stdout)
    assert payload["enforced"] == 1
    assert payload["untagged"] == 0


def test_mapper_prose_only_with_a_reason_is_not_untagged(tmp_path):
    """Breaks if a valid prose-only marker is still counted as untagged or fails --strict."""
    _write_adr(
        tmp_path,
        "0006-demo.md",
        "# Demo\n\n"
        "- **Step rule.** Explanation. -- prose-only: needs real STEP bodies; fixtures do not exist\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path), "--json"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["prose_only"] == 1
    assert payload["untagged"] == 0
    assert payload["enforced"] == 0
    assert payload["dangling"] == []
    assert payload["prose_only_items"][0]["reason"] == (
        "needs real STEP bodies; fixtures do not exist"
    )

    strict = _run([str(MAPPER), "--root", str(tmp_path), "--strict"])
    assert strict.returncode == 0, strict.stdout + strict.stderr


def test_mapper_prose_only_without_a_reason_is_untagged(tmp_path):
    """Breaks if an empty or punctuation-only prose-only marker is accepted as valid."""
    for idx, marker in enumerate(["prose-only:", "prose-only:   ", "prose-only: **"]):
        case_dir = tmp_path / f"case_{idx}"
        _write_adr(
            case_dir,
            "0007-demo.md",
            f"# Demo\n\n- **Bare marker.** Explanation. -- {marker}\n",
        )
        proc = _run([str(MAPPER), "--root", str(case_dir), "--json"])
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["untagged"] == 1, marker
        assert payload["prose_only"] == 0, marker

        strict = _run([str(MAPPER), "--root", str(case_dir), "--strict"])
        assert strict.returncode == 1, marker


def test_mapper_prose_only_marker_on_a_continuation_line(tmp_path):
    """Breaks if the continuation window fails to scan prose-only markers on following lines."""
    _write_adr(
        tmp_path,
        "0008-demo.md",
        "# Demo\n\n"
        "- **Wrapped rule.** Explanation that wraps across lines\n"
        "  before naming its status. -- prose-only: requires human design review\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path), "--json"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["prose_only"] == 1
    assert payload["untagged"] == 0
    assert payload["prose_only_items"][0]["reason"] == "requires human design review"


def test_mapper_dangling_tag_still_exits_one(tmp_path):
    """Breaks if a prose-only marker rescues a dangling enforced-by reference on the same rule."""
    _write_adr(
        tmp_path,
        "0009-demo.md",
        "# Demo\n\n"
        "- **Broken claim.** -- enforced-by: tests/test_missing.py::test_nope "
        "-- prose-only: human review excuse\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path), "--json"])
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert len(payload["dangling"]) == 1
    assert payload["prose_only"] == 0
    assert payload["enforced"] == 0
    assert payload["untagged"] == 0


def test_mapper_counts_add_up_on_this_repository():
    """Breaks if any constraint is dropped or double-counted across states on the real tree."""
    proc = _run([str(MAPPER), "--root", str(REPO), "--json"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert (
        payload["enforced"] + payload["untagged"] + payload["prose_only"] + len(payload["dangling"])
        == payload["constraints"]
    )
    for row in payload["per_adr"]:
        assert (
            row["enforced"] + row["untagged"] + row["prose_only"] + row["dangling"]
            == row["constraints"]
        ), row


def test_mapper_states_are_disjoint_on_a_mixed_tree(tmp_path):
    """Breaks if enforced, untagged, prose-only, and dangling states overlap or miscount."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text("def test_real():\n    pass\n", encoding="utf-8")
    _write_adr(
        tmp_path,
        "0010-demo.md",
        "# Demo\n\n"
        "- **Enforced.** -- enforced-by: tests/test_ok.py::test_real\n"
        "- **Untagged.** No marker at all.\n"
        "- **Prose-only.** -- prose-only: needs manual inspection\n"
        "- **Dangling.** -- enforced-by: tests/test_ok.py::test_missing\n"
        "- **Empty prose-only.** -- prose-only:\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path), "--json"])
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert (
        payload["enforced"],
        payload["untagged"],
        payload["prose_only"],
        len(payload["dangling"]),
    ) == (1, 2, 1, 1)
    assert payload["constraints"] == 5
    assert len(payload["untagged_items"]) == 2
    assert len(payload["prose_only_items"]) == 1
    row = payload["per_adr"][0]
    assert (row["enforced"], row["untagged"], row["prose_only"], row["dangling"]) == (1, 2, 1, 1)
    assert row["constraints"] == 5


def test_mapper_list_prose_only_prints_the_reason(tmp_path):
    """Breaks if --list-prose-only omits the reason text for prose-only constraints."""
    _write_adr(
        tmp_path,
        "0011-demo.md",
        "# Demo\n\n"
        "- **Step rule.** Explanation. -- prose-only: needs real STEP bodies; fixtures do not exist\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path), "--list-prose-only"])
    assert proc.returncode == 0, proc.stderr
    assert "needs real STEP bodies; fixtures do not exist" in proc.stdout


def test_mapper_enforced_by_wins_over_prose_only(tmp_path):
    """Breaks if a prose-only marker overrides a valid enforced-by link on the same constraint."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text("def test_real():\n    pass\n", encoding="utf-8")
    _write_adr(
        tmp_path,
        "0012-demo.md",
        "# Demo\n\n"
        "- **Both markers.** -- enforced-by: tests/test_ok.py::test_real "
        "-- prose-only: human review excuse\n",
    )
    proc = _run([str(MAPPER), "--root", str(tmp_path), "--json"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["enforced"] == 1
    assert payload["prose_only"] == 0
    assert payload["untagged"] == 0


def test_mapper_reads_a_tag_at_the_end_of_a_long_bullet(tmp_path):
    """Breaks if the continuation window stops before the end of a bullet that wraps past three lines."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_long.py").write_text(
        "def test_tail() -> None:\n    pass\n", encoding="utf-8"
    )
    _write_adr(
        tmp_path,
        "0013-demo.md",
        "# Demo\n\n"
        "- **A rule that wraps for six lines** because the sentence keeps explaining itself\n"
        "  and does not finish quickly, which is normal for a rule that carries its own\n"
        "  measured numbers, a parenthetical qualification, and a reference to another\n"
        "  document, so the marker sits at the end of the wrapped bullet rather than\n"
        "  interrupting the sentence in the middle. -- enforced-by: "
        "tests/test_long.py::test_tail\n",
    )
    payload = json.loads(_run([str(MAPPER), "--root", str(tmp_path), "--json"]).stdout)
    assert payload["enforced"] == 1
    assert payload["untagged"] == 0


def test_mapper_does_not_borrow_a_tag_across_a_blank_line(tmp_path):
    """Breaks if the window runs past a paragraph break and steals the next paragraph's tag."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_p.py").write_text(
        "def test_other() -> None:\n    pass\n", encoding="utf-8"
    )
    _write_adr(
        tmp_path,
        "0014-demo.md",
        "# Demo\n\n"
        "- **Untagged rule.** Nothing checks this.\n"
        "\n"
        "  A following paragraph mentions -- enforced-by: tests/test_p.py::test_other\n",
    )
    payload = json.loads(_run([str(MAPPER), "--root", str(tmp_path), "--json"]).stdout)
    assert payload["untagged"] == 1
    assert payload["enforced"] == 0


def test_mapper_does_not_borrow_the_next_constraints_tag(tmp_path):
    """Breaks if the window continues into the next constraint line and steals its marker."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_q.py").write_text(
        "def test_next() -> None:\n    pass\n", encoding="utf-8"
    )
    _write_adr(
        tmp_path,
        "0015-demo.md",
        "# Demo\n\n"
        "- **Untagged rule.** Nothing checks this.\n"
        "- **Tagged rule.** Checked. -- enforced-by: tests/test_q.py::test_next\n",
    )
    payload = json.loads(_run([str(MAPPER), "--root", str(tmp_path), "--json"]).stdout)
    assert payload["untagged"] == 1
    assert payload["enforced"] == 1


def test_mapper_counts_on_this_tree():
    """Breaks if any ADR constraint count drifts from the tagged repository state."""
    # Pinned repository ADR constraint counts after triaging ADRs 0006-0009 and adding ADRs
    # 0014-0018. ADR 0018 (TEAM 20 multi-body assembly) adds 14 constraints: 10 enforced, 4
    # prose-only, so the pin moves 115/92/23 -> 129/102/27 in the same commit that adds it.
    # ADR 0019 (TEAM 20 force surface) adds 3 constraints: 2 enforced, 1 prose-only, so the
    # pin moves 129/102/27 -> 132/104/28 in the same commit that adds it.
    # ADR 0019's round-2 section adds 4 constraints: 2 enforced (the clearance control and the open
    # force gate) and 2 prose-only (the field-gate mesh sensitivity and the next-step ordering), so
    # the pin moves 132/104/28 -> 136/106/30 in the same commit that adds them.
    # ADR 0019's round-3 section adds 6 constraints: 1 enforced (the open force gate
    # reference) and 5 prose-only (quadrature, axial ladder, air gaps, field-gate note
    # and next step), so the pin moves 136/106/30 -> 142/107/35 in the same commit.
    # ADR 0019's round-4 section adds 5 constraints: 1 enforced (the open force gate
    # reference) and 4 prose-only (nodal-force disagreement, saturated pole_mean_Bz
    # stability, saturated force stability and the next step), so the pin moves
    # 142/107/35 -> 147/108/39 in the same commit.
    # ADR 0019's round-5 section adds 7 constraints: 3 enforced (the coenergy
    # differentiation formula, the air-gap-face displacement convention and the open
    # force gate reference) and 4 prose-only (step-size ladder, chosen step, cross-mesh
    # error bar and next step), so the pin moves 147/108/39 -> 154/111/43 in the same
    # commit.
    # ADR 0019's round-6 section adds 10 constraints: 4 enforced (the one-parameter
    # family, the single-deck dual output decoration, the analyser's non-monotone
    # branch and the open force gate reference) and 6 prose-only (the measured family
    # verdict, the sampling-grid delta, the field-gate reading, the resolved-clearance
    # comparison, the non-converged L4 level and the next step), so the pin moves
    # 154/111/43 -> 164/115/49 in the same commit.
    # ADR 0019's round-7 section adds 11 constraints: 6 enforced (the exact plane
    # reduction, the quadrature order 1-4 bound, the round-6 family and deck reuse,
    # the single-solve exact/sampled/force/energy recording, the analyser's
    # non-monotone branch and the open force gate reference) and 5 prose-only (the
    # measured family table and non-monotone verdict, the sampling-confound removal,
    # the field-gate reading, the force and U/W' equivalence to round 6 and the next
    # step), so the pin moves 164/115/49 -> 175/121/54 in the same commit.
    # ADR 0019's round-8 section adds 11 constraints: 6 enforced (the pole-z scaling
    # helper and validation, the round-7/round-6 re-exports and refinement
    # description, the analyser's ordering/zero-difference/hygiene checks, the
    # single-solve record block formatting, the pre-Docker unchanged-mesh guard and
    # the open force gate reference) and 5 prose-only (the measured identical-solve
    # verdict, the shared tensor-grid mechanism, the field-gate reading, the force
    # and U/W' equivalence to round 7 L0 and the next step), so the pin moves
    # 175/121/54 -> 186/127/59 in the same commit.
    # ADR 0019's round-9 section adds 11 constraints: 6 enforced (the pole+coil-z
    # scaling helper and validation, the round-7/round-6 re-exports and refinement
    # description, the analyser's ordering/non-monotone/hygiene checks, the
    # single-solve record block formatting with coil z size, the pre-Docker
    # unchanged-mesh guard and the open force gate reference) and 5 prose-only (the
    # measured non-monotone verdict, the shared tensor-grid refinement and plane
    # alignment observation, the field-gate reading, the force and U/W' totals and
    # the next step), so the pin moves 186/127/59 -> 197/133/64 in the same commit.
    # ADR 0019's round-10 section adds 13 constraints: 6 enforced (the composed
    # pole x/y and pole+coil z scaling helper and validation, the round-7/round-6
    # re-exports and refinement description, the analyser's ordering/non-monotone/
    # factorial/hygiene checks, the single-solve record block formatting, the
    # pre-Docker unchanged-mesh guard and the open force gate reference) and 7
    # prose-only (the measured non-monotone joint ladder and J0 baseline, the 0.64
    # 2x2 factorial reading, cross-leg X and Y equivalence, the J3 solver ceiling,
    # the field-gate reading, the nodal force and U/W' totals and the round close
    # with no retune or further solve), so the pin moves 197/133/64 -> 210/139/71
    # in the same commit.
    # ADR 0019's round-11 section adds 13 constraints: 8 enforced (the V1 builder
    # single-diff and volume identity, the variant validator, the writer and CLI
    # build example-path guards, the decision rule and 5% gate arithmetic, the
    # single-record formatting, the offline report deltas/face table/verdicts, the
    # pre-Docker validation and solve env gate and the open force gate reference)
    # and 5 prose-only (the V1 61.275825 N verdict, the quadrature sensitivity, the
    # V1 pole field reading, the pre-solve audit summary and the next lever), so
    # the pin moves 210/139/71 -> 223/147/76 in the same commit.
    # ADR 0019's round-12 section adds 17 constraints: 10 enforced (the rung
    # builder outer_box diff, the device window and containment guard, the
    # near-window mesh identity and pole axial cell guard, the writer and CLI
    # build example-path guards, the family decision rule, the 5% force-gate
    # arithmetic, the single-record formatting, the offline analyser tables and
    # checks, the pre-Docker validation and solve env gate and the open force
    # gate reference) and 7 prose-only (the shrink-arm spread and live
    # contributor verdict, the B0 baseline reproduction, the G1/G2 growth-arm
    # outcome, the field-gate reading, the open force-gate reading, the ADR 0017
    # open-boundary measurement and ADR 0018 scope note and the closing
    # hypothesis), so the pin moves 223/147/76 -> 240/157/83 in the same commit.
    # ADR 0019's round-13 section adds 18 constraints: 11 enforced (the dipole
    # potential and sphere moment, the MATC dipole boundary and Lagrange-gauge
    # SIF transform, the steel moment integrator, the coil and total moment
    # sum, the fixed-point convergence check, the box-spread and sphere
    # decision rules, the record block and offline analyser, the CLI help and
    # analyse errors, the pre-Docker validation and solve env gate, the
    # unchanged shipped example and deck defaults and the open force gate
    # reference) and 7 prose-only (the Stage 0 image probe and gauge split,
    # the 5R sphere validation table, the TEAM 20 fixed-point history, the
    # tree-gauge symmetry and moment diagnostic, the box spread arithmetic
    # with the gauge caveat, the dipole-only outer boundary residual and the
    # open force-gate closing disposition), so the pin moves 240/157/83 ->
    # 258/168/90 in the same commit.
    # ADR 0019's round-14 section adds 20 constraints: 12 enforced (the
    # merged-coil variant builder/validator/CLI refusals, the pure SIF
    # transforms, the shipped-current divergence and mid-arm cuts, the
    # synthetic divergence and error paths, the synthetic mid-arm cuts, the
    # symmetry diagnostic, the decision-rule/gauge-sensitivity/box-spread
    # boundaries, the record block/analyser/CLI, the env gate and failure
    # handling, the VTU readers and jfix reconstruction, the unchanged shipped
    # example and deck defaults and the open force gate reference) and 8
    # prose-only (the Stage 0 Jfix nonlinear ceiling, the Stage 0 CoilSolver
    # block and B0 convergence, the Stage 0 fixed-current proof, the Stage 1
    # B0 table/symmetry/moment record, the decision-rule arithmetic and
    # verdict, the gauge-sensitivity verdict, the Stage 2 B2 table and box
    # spreads and the open force-gate closing disposition), so the pin moves
    # 258/168/90 -> 278/180/98 in the same commit.
    # ADR 0019's round-15 section adds 22 constraints: 14 enforced (the
    # ladder composition and mesh identity pins, the variant guards and
    # refusals, the pure CoilSolver SIF transform and validation, the
    # quadrature list and successive-delta arithmetic, the convergence-ratio/
    # Richardson/force-verdict thresholds, the field-verdict thresholds, the
    # gap-probe arithmetic and verdict, the loop-current and divergence
    # checks, the record formatter and ceiling handling, the full/partial
    # analyser output, the env-gate/validation-order/Docker-failure runner
    # guards, the CLI help and error paths, the unchanged shipped example and
    # deck defaults and the open force gate reference) and 8 prose-only (the
    # Stage 0 mesh identity and example-path refusal, the Stage 1
    # corrected-current quadrature table and not-settled verdict, the Stage 2
    # corrected-current ladder table and r0 reproduction, the gap-probe table
    # and mismatch verdict, the loop-current pass and divergence diagnostics,
    # the symmetry diagnostics and r3 symmetry breakdown, the decision-rule
    # ratio/Richardson/verdicts and the open force-gate closing disposition),
    # so the pin moves 278/180/98 -> 300/194/106 in the same commit.
    # ADR 0019's round-16 section adds 30 constraints: 20 enforced (the 19
    # gauge-ladder tests covering the composition/mesh pins, variant guards and
    # refusals, the pure Lagrange SIF transform and validation, the
    # quadrature/contrast arithmetic, the ratio/Richardson/gauge-cause
    # thresholds, the field/probe thresholds, the symmetry thresholds, the pin
    # evaluation, loop current and divergence, the record formatter and ceilings,
    # the full/partial analyser, the env gate/wall-cap runner guards, the r0 run
    # pin fields, the CLI paths, the unchanged shipped example, the DMUMPS log
    # parser, the zero-field detector, the run-time solver-failure and zero-field
    # ceilings and the ceiling-rung analyser, plus the open force gate reference)
    # and 10 prose-only (the Stage 0 mesh identity and Lagrange deck markers, the
    # Stage 1 r0 reproduction, the Stage 1 quadrature table, the Stage 2 ladder
    # and r3 MUMPS ceiling, the gap-probe and yoke table, the loop-current and
    # divergence diagnostics, the tree-vs-Lagrange contrast, the symmetry
    # contrast and open r3 symmetry question, the decision-rule arithmetic and
    # the closing force-gate disposition), so the pin moves 300/194/106 ->
    # 330/214/116 in the same commit.
    # ADR 0019's round-17 section adds 27 constraints: 17 enforced (the 16
    # stress-quadrature tests covering quadrature-list validation, commensurate
    # sampling arithmetic, per-face integrator parity and summation, convergence
    # boundary thresholds, face-group attribution, verdict/agreement/spread/field
    # arithmetic, r0..r2 mesh pins and r3 rejection, SIF transform purity and
    # example refusal, reproducibility pin evaluation, runner env-gate and
    # validation order, wall-cap/solver-failure/zero-field ceilings, runner
    # success VTU/sweep/pin outputs, record formatter, full/partial/empty
    # analyser, CLI paths and unchanged shipped example bytes, plus the open
    # force gate reference) and 10 prose-only (Stage 0 guards and quadrature
    # lists, Stage 1 reproducibility pins and VTU hashes, uniform quadrature
    # tables and ceilings, commensurate quadrature tables and ceilings,
    # convergence arithmetic and face-group attribution, tentative nodal
    # comparison, ceiling values vs 54.4 N and rung spread, field gate reading,
    # single-solve re-sample cost and closing disposition), so the pin moves
    # 330/214/116 -> 357/231/126 in the same commit.
    proc = _run([str(MAPPER), "--root", str(REPO), "--json"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["constraints"] == 357
    assert payload["enforced"] == 231
    assert payload["untagged"] == 0
    assert payload["prose_only"] == 126
    assert payload["dangling"] == []
