"""Docker runtime and provenance helpers for the Tier 2 Elmer adapter."""

from __future__ import annotations

import math
import re
import shutil
import subprocess

DEFAULT_IMAGE = "scimulate/elmer:latest"

_VERSION_RE = re.compile(r"^\s*MAIN:\s*Version:\s*(.+?)\s*$", re.MULTILINE)
_ITER_LINE_RE = re.compile(r"^\s*(\d+)\s+([0-9.]+[eEdD][+-]?\d+)\s*$")
_CONVERGE_MGDYN_RE = re.compile(r"ComputeChange:\s*NS\b.*::\s*mgdyn\b")
_NONLIN_ITER_MGDYN_RE = re.compile(
    r"ComputeChange:\s*NS\s*\(\s*ITER\s*=\s*(\d+)\s*\)\s*"
    r"\(\s*NRM\s*,\s*RELC\s*\)\s*:\s*"
    r"\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)\s*\)\s*::\s*mgdyn\b"
)


class ElmerUnavailableError(RuntimeError):
    """Raised when Docker or the Elmer image cannot be launched."""


def _one_line(text: str) -> str:
    return " ".join(text.strip().splitlines()) or "unknown error"


def ensure_docker_image(image: str, *, allow_pull: bool = False) -> None:
    """Verify Docker is available and ``image`` is present locally (or pull if allowed)."""
    if shutil.which("docker") is None:
        raise ElmerUnavailableError("docker binary not found on PATH")

    inspect = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        check=False,
    )
    if inspect.returncode == 0:
        return

    if not allow_pull:
        reason = _one_line(inspect.stderr)
        raise ElmerUnavailableError(
            f"docker image {image!r} is not present locally ({reason}); "
            "run with --allow-pull to fetch it"
        )

    pull = subprocess.run(
        ["docker", "pull", image],
        capture_output=True,
        text=True,
        check=False,
    )
    if pull.returncode != 0:
        raise ElmerUnavailableError(f"docker pull {image!r} failed: {_one_line(pull.stderr)}")


def image_digest(image: str) -> str:
    """Return the pinned ``sha256:...`` digest for ``image``."""
    if shutil.which("docker") is None:
        raise ElmerUnavailableError("docker binary not found on PATH")

    repo_inspect = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", image],
        capture_output=True,
        text=True,
        check=False,
    )
    raw = repo_inspect.stdout.strip() if repo_inspect.returncode == 0 else ""
    if not raw or "<no value>" in raw:
        id_inspect = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            check=False,
        )
        if id_inspect.returncode != 0:
            raise ElmerUnavailableError(
                f"docker image inspect failed for {image!r}: {_one_line(id_inspect.stderr)}"
            )
        raw = id_inspect.stdout.strip()
    if not raw:
        raise ElmerUnavailableError(f"docker image {image!r} returned an empty digest")
    if "@" in raw:
        return raw.split("@", 1)[1].strip()
    return raw


def solver_version_from_log(text: str) -> str | None:
    """Extract the ``MAIN: Version: ...`` string from an Elmer solve log."""
    match = _VERSION_RE.search(text)
    if match is None:
        return None
    version = match.group(1).strip()
    return version or None


def format_provenance(solver_version: str, image: str, digest: str) -> str:
    """Build deterministic provenance string ``ElmerSolver <version>; image <ref>@<digest>``."""
    clean_digest = digest.strip()
    if "@" in clean_digest:
        image_ref = clean_digest
    else:
        repo = image.strip()
        if "@" in repo:
            repo = repo.split("@", 1)[0]
        last_slash = repo.rfind("/")
        last_colon = repo.rfind(":")
        if last_colon > last_slash:
            repo = repo[:last_colon]
        image_ref = f"{repo}@{clean_digest}"
    return f"ElmerSolver {solver_version}; image {image_ref}"


def solver_convergence_from_log(text: str) -> tuple[int, float, tuple[float, ...]]:
    """Parse primary WhitneyAVSolver iteration count and residual history from log text."""
    in_mgdyn = False
    history: list[float] = []
    last_iter = 1
    for line in text.splitlines():
        if "WhitneyAVSolver:" in line:
            in_mgdyn = True
            continue
        if in_mgdyn and _CONVERGE_MGDYN_RE.search(line):
            break
        if not in_mgdyn:
            continue
        match = _ITER_LINE_RE.match(line)
        if match is not None:
            last_iter = int(match.group(1))
            val = float(match.group(2).replace("D", "E").replace("d", "E"))
            history.append(val)
    if not history:
        return 1, 0.0, ()
    return last_iter, history[-1], tuple(history)


def nonlinear_convergence_from_log(
    text: str,
    *,
    tol: float,
    max_iterations: int,
) -> tuple[bool, int, float, tuple[float, ...]]:
    """Parse nonlinear ``mgdyn`` iterations/RELC from an Elmer solve log and check convergence."""
    entries: list[tuple[int, float]] = []
    for match in _NONLIN_ITER_MGDYN_RE.finditer(text):
        iter_num = int(match.group(1))
        relc = float(match.group(3).replace("D", "E").replace("d", "E"))
        entries.append((iter_num, relc))

    lower_text = text.lower()
    has_abort_msg = (
        "nonlinear iteration did not converge" in lower_text
        or "linear iteration did not converge" in lower_text
        or "converged: no" in lower_text
    )

    if not entries:
        return False, 0, math.inf, ()

    history = tuple(relc for _, relc in entries)
    last_iter = entries[-1][0]
    final_relc = history[-1]
    if has_abort_msg and "nonlinear iteration did not converge" in lower_text:
        iterations = max(last_iter, min(int(max_iterations), last_iter + 1))
    else:
        iterations = last_iter

    converged = (not has_abort_msg) and math.isfinite(final_relc) and (final_relc <= tol)
    return converged, iterations, final_relc, history
