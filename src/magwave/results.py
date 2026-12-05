"""Deterministic results artefact writer with provenance (PRD FR-002).

Writes ``<case-stem>.results.json`` (schema ``magwave.results/1``) and
``<case-stem>.results.csv`` with provenance metadata (app version, engine id and
version, case name, file basename, and SHA-256 hex digest of the case bytes).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .cases import Case
from .engines.base import Capabilities, ConvergenceInfo, Result, Sample
from .report import _units_summary

RESULTS_SCHEMA = "magwave.results/1"


def results_paths(
    case_path: str | Path,
    results_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Return ``(json_path, csv_path)`` for ``case_path`` in ``results_dir`` or beside it."""
    source = Path(case_path)
    target_dir = source.parent if results_dir is None else Path(results_dir)
    return (
        target_dir / f"{source.stem}.results.json",
        target_dir / f"{source.stem}.results.csv",
    )


def write_results(
    case_path: str | Path,
    case: Case,
    capabilities: Capabilities,
    samples: Sequence[Sample],
    *,
    results_dir: str | Path | None = None,
    allow_cad_defects: bool = False,
    convergence: ConvergenceInfo | None = None,
) -> tuple[Path, Path]:
    """Write deterministic JSON and CSV results artefacts with provenance.

    Returns ``(json_path, csv_path)``.
    """
    sample_tuple = tuple(samples)
    for idx, sample in enumerate(sample_tuple):
        if not all(math.isfinite(float(val)) for val in (*sample.point, *sample.vector)):
            raise ValueError(
                f"sample #{idx} contains non-finite values; all sample values must be finite"
            )
        if not math.isfinite(float(sample.value("magnitude"))):
            raise ValueError(
                f"sample #{idx} magnitude is non-finite; all sample values must be finite"
            )

    source = Path(case_path)
    json_path, csv_path = results_paths(source, results_dir)
    case_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()

    units = _units_summary(
        Result(
            engine_id=capabilities.engine_id,
            engine_version=capabilities.engine_version,
            rung=capabilities.rung,
            method="",
            samples=sample_tuple,
        )
    )

    payload: dict[str, Any] = {
        "app_version": __version__,
        "case": {
            "file": source.name,
            "name": case.name,
            "sha256": case_sha256,
        },
        "engine": {
            "id": capabilities.engine_id,
            "version": capabilities.engine_version,
        },
        "samples": [
            {
                "B": [float(coord) for coord in sample.vector],
                "Bmag": float(sample.value("magnitude")),
                "point": [float(coord) for coord in sample.point],
            }
            for sample in sample_tuple
        ],
        "schema": RESULTS_SCHEMA,
        "units": units,
    }
    if convergence is not None:
        payload["convergence"] = {
            "converged": True,
            "elements": int(convergence.elements),
            "final_relative_residual": float(convergence.final_relative_residual),
            "iterations": int(convergence.iterations),
            "material_model": convergence.material_model,
            "nodes": int(convergence.nodes),
            "relaxation": convergence.relaxation,
            "residual_history": [float(val) for val in convergence.residual_history],
            "solver": convergence.solver,
        }
    attestation: str | None = None
    if case.manifest is not None:
        attested = case.manifest.import_digest is not None
        if allow_cad_defects and case.manifest.defects:
            attestation = "defects_allowed_by_cli"
        elif not attested:
            attestation = "unattested"
        if attestation is not None or case.manifest.defects:
            payload["manifest"] = {
                "attestation": attestation,
                "attested": attested,
                "defects": [defect.to_dict() for defect in case.manifest.defects],
            }
            payload["manifest_attested"] = attested

    json_text = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    csv_lines = [
        f"# app_version: {__version__}",
        f"# engine: {capabilities.engine_id}",
        f"# engine_version: {capabilities.engine_version}",
        f"# case: {case.name}",
        f"# case_sha256: {case_sha256}",
    ]
    if convergence is not None:
        csv_lines.append(
            "# convergence: converged=YES "
            f"iterations={int(convergence.iterations)} "
            f"final_relative_residual={float(convergence.final_relative_residual):.6e} "
            f"nodes={int(convergence.nodes)} "
            f"elements={int(convergence.elements)}"
        )
    if case.manifest is not None and case.manifest.defects:
        if allow_cad_defects:
            csv_lines.append(
                f"# cad defects: {len(case.manifest.defects)} (allowed by --allow-cad-defects)"
            )
        else:
            attested_text = "true" if case.manifest.import_digest is not None else "false"
            kinds = ", ".join(dict.fromkeys(defect.kind for defect in case.manifest.defects))
            csv_lines.append(f"# manifest_attested: {attested_text}")
            csv_lines.append(
                f"# manifest_defects: {len(case.manifest.defects)} (advisory: {kinds})"
            )
    csv_lines.append("x_m,y_m,z_m,Bx_T,By_T,Bz_T,Bmag_T")
    for sample in sample_tuple:
        values = [*sample.point, *sample.vector, sample.value("magnitude")]
        csv_lines.append(",".join(repr(float(value)) for value in values))
    csv_text = "\n".join(csv_lines) + "\n"

    json_path.write_text(json_text, encoding="utf-8", newline="\n")
    csv_path.write_text(csv_text, encoding="utf-8", newline="\n")
    return json_path, csv_path
