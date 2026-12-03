"""Release paperwork contract tests.

NOTICE and ADR 0006 make packaging promises about third-party licence text shipped with MagWave.
These tests exist so a promise that stops being true fails the test suite instead of shipping.
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notice_paths_resolve_to_real_files() -> None:
    # Bites: deleting docs/licenses/ files or breaking a backticked docs/ path in NOTICE
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    paths = re.findall(r"`(docs/[^`]+)`", text)
    assert len(paths) >= 2, f"expected at least 2 backticked docs/ paths in NOTICE, found {paths!r}"

    missing = [rel for rel in paths if not ((ROOT / rel).is_file() or (ROOT / rel).is_dir())]
    assert not missing, f"NOTICE references missing docs/ path(s): {missing}"


def test_vendored_licence_texts_match_pinned_hashes() -> None:
    # Bites: editing a vendored licence file, adding/removing a .txt without updating README.md, or stale sha256 pin
    readme = (ROOT / "docs/licenses/README.md").read_text(encoding="utf-8")
    pinned: dict[str, str] = {}
    for line in readme.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        match = re.search(r"`(docs/licenses/[^`]+)`.*?\b([0-9a-f]{64})\b", line)
        if match:
            pinned[match.group(1)] = match.group(2)

    assert pinned, "no pinned docs/licenses/ sha256 rows found in docs/licenses/README.md"

    actual_files = {
        path.relative_to(ROOT).as_posix() for path in (ROOT / "docs/licenses").glob("*.txt")
    }
    assert set(pinned) == actual_files, (
        f"pinned licence set {sorted(pinned)} != actual files {sorted(actual_files)}"
    )

    for rel, expected_hash in pinned.items():
        actual_hash = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, (
            f"{rel}: sha256 {actual_hash} != pinned {expected_hash}"
        )

    lgpl = (ROOT / "docs/licenses/occt-LGPL-2.1.txt").read_text(encoding="ascii")
    exception = (ROOT / "docs/licenses/occt-exception-1.0.txt").read_text(encoding="ascii")
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in lgpl
    assert "Open CASCADE exception" in exception


def test_sdist_manifest_includes_licence_directory() -> None:
    # Bites: dropping recursive-include docs/licenses * from MANIFEST.in or adding prune/exclude docs/licenses
    manifest_text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    exact_includes: set[str] = set()
    recursive_patterns: list[str] = []
    graft_prefixes: list[str] = []

    for raw_line in manifest_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        assert not re.match(r"^(?:prune|exclude)\s+docs/licenses\b", line), (
            f"MANIFEST.in excludes vendored licences via: {line!r}"
        )
        parts = line.split()
        directive = parts[0]
        if directive == "include":
            exact_includes.update(parts[1:])
        elif directive == "recursive-include" and len(parts) >= 3:
            directory = parts[1].rstrip("/")
            for pattern in parts[2:]:
                recursive_patterns.append(f"{directory}/{pattern}")
        elif directive == "graft" and len(parts) >= 2:
            graft_prefixes.append(f"{parts[1].rstrip('/')}/")

    assert "prune docs/licenses" not in pyproject_text, (
        "pyproject.toml must not prune docs/licenses"
    )

    required_members = [
        "docs/licenses/occt-LGPL-2.1.txt",
        "docs/licenses/occt-exception-1.0.txt",
    ]
    for member in required_members:
        covered = (
            member in exact_includes
            or any(fnmatch.fnmatch(member, pat) for pat in recursive_patterns)
            or any(member.startswith(prefix) for prefix in graft_prefixes)
        )
        assert covered, f"{member} is not covered by MANIFEST.in"
