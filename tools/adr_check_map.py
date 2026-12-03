#!/usr/bin/env python3
"""Map every ADR constraint to the check that enforces it.

Why this exists
---------------
An ADR states constraints in prose, and prose cannot stop the next change. A rule
that lives only in a document is a rule the next agent will read once, interpret
generously, and violate in a way no test notices -- which is exactly how the
"REGRESSION SNAPSHOT" labelling and the stale `+m5.2b` provenance line survived
review passes.

So each constraint names its enforcement, or explicitly records why it stays in prose:

    - **Cell-aligned shifts only.** ... -- enforced-by: tests/test_m54_forces.py::test_coenergy_refuses_non_aligned_delta_and_insufficient_clearance
    - **Some rule.** ... -- prose-only: needs real STEP bodies; fixtures do not exist

Three non-enforced states this catches, and they are distinct:

  * **Dangling** -- the named file or test does not exist. This is a false claim in
    the documentation: worse than no link, because it reads as enforced. Fails.
  * **Untagged** -- the constraint names neither a check nor a valid `prose-only:`
    reason. Reported and counted, not fatal, until `--strict` is used to drive
    adoption down.
  * **Prose-only** -- the constraint carries `prose-only: <reason>` with a non-empty
    reason, deliberately left to human review. Counted separately from untagged
    and passes `--strict`.

Usage
-----
    adr_check_map.py                   # summary; fails only on dangling links
    adr_check_map.py --strict          # also fail on genuinely untagged constraints
    adr_check_map.py --list-untagged   # print each untagged constraint
    adr_check_map.py --list-prose-only # print each prose-only constraint and reason
    adr_check_map.py --json

Exit codes
----------
    0  no dangling enforcement links (and no untagged constraints under --strict)
    1  at least one dangling link (or genuinely untagged constraints under --strict)
    2  usage error
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TAG_RE = re.compile(r"enforced-by:?\s*`?([A-Za-z0-9_./\-]+(?:::[A-Za-z0-9_]+)?)`?", re.IGNORECASE)
PROSE_ONLY_RE = re.compile(r"prose-only:\s*(.*)$", re.IGNORECASE)
CONSTRAINT_RE = re.compile(r"^\s*(?:[-*]\s+\*\*|\d+\.\s+\*\*)")
EXIT_USAGE = 2


def find_adrs(root: Path) -> list[Path]:
    adr_dir = root / "docs" / "adr"
    if not adr_dir.is_dir():
        return []
    return sorted(p for p in adr_dir.glob("*.md") if p.is_file())


def _resolve_ref(root: Path, ref: str) -> tuple[bool, str]:
    """Return (ok, reason) for a `path` or `path::symbol` enforcement reference."""
    path_part, _, symbol = ref.partition("::")
    target = (root / path_part).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError:
        return False, "points outside the repository"
    if not target.exists():
        return False, "file not found"
    if symbol:
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # pragma: no cover - unreadable file
            return False, f"unreadable: {exc}"
        if not re.search(rf"\b(?:def|class)\s+{re.escape(symbol)}\b", text):
            return False, f"symbol '{symbol}' not defined in {path_part}"
    return True, "ok"


def _extract_prose_only_reason(line: str) -> str | None:
    """Return the non-empty prose-only reason on *line*, or None if absent/invalid."""
    match = PROSE_ONLY_RE.search(line.rstrip())
    if not match:
        return None
    raw = match.group(1).strip()
    if len(raw) >= 2 and raw.startswith("`") and raw.endswith("`"):
        raw = raw[1:-1].strip()
    if not raw.strip("*_` \t"):
        return None
    return raw


def _constraint_window(lines: list[str], number: int) -> list[str]:
    """Return the constraint line plus the continuation lines of its own paragraph.

    The window stops at the next constraint, at a blank line, or after 20 lines. The
    three-line cap this replaced clipped markers on bullets that wrap further than three
    lines, which pushed authors into inserting the marker mid-sentence; the paragraph
    rule keeps the marker at the end of the rule it belongs to and still cannot borrow a
    neighbouring rule's marker (a blank line or the next constraint ends the search).
    """
    window = [lines[number - 1]]
    for follow in lines[number : number + 20]:
        # Stop at the next constraint or a paragraph break: a wrapped rule may
        # borrow its own continuation, never the following rule's tag.
        if CONSTRAINT_RE.match(follow) or not follow.strip():
            break
        window.append(follow)
    return window


def scan(root: Path) -> dict:
    total = enforced = 0
    dangling: list[dict] = []
    untagged: list[dict] = []
    prose_only_items: list[dict] = []
    per_adr: list[dict] = []

    for adr in find_adrs(root):
        lines = adr.read_text(encoding="utf-8", errors="replace").splitlines()
        a_total = a_enforced = a_untagged = a_prose_only = a_dangling = 0
        for number, line in enumerate(lines, start=1):
            if not CONSTRAINT_RE.match(line):
                continue
            a_total += 1
            total += 1
            # A constraint is prose and wraps: accept a marker on the constraint line or on
            # the continuation lines, otherwise every wrapped rule reads as untagged.
            window = _constraint_window(lines, number)
            tag = None
            for wline in window:
                tag = TAG_RE.search(wline)
                if tag:
                    break
            if tag:
                ref = tag.group(1)
                ok, reason = _resolve_ref(root, ref)
                if ok:
                    a_enforced += 1
                    enforced += 1
                else:
                    a_dangling += 1
                    dangling.append(
                        {
                            "adr": adr.name,
                            "line": number,
                            "ref": ref,
                            "reason": reason,
                        }
                    )
                continue

            prose_reason = None
            for wline in window:
                prose_reason = _extract_prose_only_reason(wline)
                if prose_reason is not None:
                    break
            if prose_reason is not None:
                a_prose_only += 1
                prose_only_items.append(
                    {
                        "adr": adr.name,
                        "line": number,
                        "text": line.strip()[:160],
                        "reason": prose_reason,
                    }
                )
            else:
                a_untagged += 1
                untagged.append(
                    {
                        "adr": adr.name,
                        "line": number,
                        "text": line.strip()[:160],
                    }
                )
        per_adr.append(
            {
                "adr": adr.name,
                "constraints": a_total,
                "enforced": a_enforced,
                "untagged": a_untagged,
                "prose_only": a_prose_only,
                "dangling": a_dangling,
            }
        )

    return {
        "constraints": total,
        "enforced": enforced,
        "untagged": len(untagged),
        "prose_only": len(prose_only_items),
        "dangling": dangling,
        "untagged_items": untagged,
        "prose_only_items": prose_only_items,
        "per_adr": per_adr,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Map ADR constraints to the checks that enforce them."
    )
    parser.add_argument("--root", default=".", help="repository root (default: cwd)")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--strict", action="store_true", help="fail when constraints are untagged")
    parser.add_argument(
        "--list-untagged", action="store_true", help="print each untagged constraint"
    )
    parser.add_argument(
        "--list-prose-only",
        action="store_true",
        help="print each prose-only constraint and its reason",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    if not find_adrs(root):
        print(f"adr_check_map: no ADRs under {root / 'docs' / 'adr'}", file=sys.stderr)
        return EXIT_USAGE

    result = scan(root)

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"ADR enforcement map — {result['constraints']} constraints across {len(result['per_adr'])} ADRs"
        )
        for row in result["per_adr"]:
            suffixes: list[str] = []
            if row["untagged"]:
                suffixes.append(f"({row['untagged']} untagged)")
            if row["prose_only"]:
                suffixes.append(f"({row['prose_only']} prose-only)")
            suffix = f"  {' '.join(suffixes)}" if suffixes else ""
            print(f"  {row['adr']:<38} {row['enforced']}/{row['constraints']} enforced{suffix}")
        print(
            f"\n  enforced {result['enforced']}/{result['constraints']}"
            f" · untagged {result['untagged']}"
            f" · prose-only {result['prose_only']}"
            f" · dangling {len(result['dangling'])}"
        )
        if result["dangling"]:
            print(
                "\nDANGLING enforcement links — the documentation claims a check that does not exist:"
            )
            for item in result["dangling"]:
                print(f"  {item['adr']}:{item['line']}  {item['ref']}  -> {item['reason']}")
        if args.list_untagged and result["untagged_items"]:
            print("\nUntagged constraints (review, enforce, or mark prose-only):")
            for item in result["untagged_items"]:
                print(f"  {item['adr']}:{item['line']}  {item['text']}")
        if args.list_prose_only and result["prose_only_items"]:
            print("\nProse-only constraints (deliberately left to human review):")
            for item in result["prose_only_items"]:
                print(f"  {item['adr']}:{item['line']}  {item['text']}")
                print(f"      reason: {item['reason']}")
        if not args.list_untagged and not args.list_prose_only:
            hints: list[str] = []
            if result["untagged"]:
                hints.append("  (use --list-untagged to see untagged constraints)")
            if result["prose_only"]:
                hints.append("  (use --list-prose-only to see prose-only constraints and reasons)")
            if hints:
                print("\n" + "\n".join(hints))

    if result["dangling"]:
        return 1
    if args.strict and result["untagged"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
