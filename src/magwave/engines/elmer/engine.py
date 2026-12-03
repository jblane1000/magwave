"""Tier 2 3D Elmer finite-element engine implementing the MagWave Engine protocol."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from ...cad.manifest import DEFECT_BLOCKING_KINDS
from ...cad.roles import describe_defect
from ...cases import Case, Coil, UniformField
from ...units import MU0
from ..base import (
    E_CAD_MANIFEST_DEFECTS,
    Capabilities,
    ConvergenceInfo,
    EngineError,
    Problem,
    Result,
    Sample,
    pick,
    raise_on_errors,
)
from .deck import loop_sif, uniform_field_sif
from .mesh import node_at, write_box_mesh, write_ogrid_mesh
from .runtime import (
    DEFAULT_IMAGE,
    ElmerUnavailableError,
    _one_line,
    ensure_docker_image,
    format_provenance,
    image_digest,
    solver_convergence_from_log,
    solver_version_from_log,
)
from .vtu import read_nodal_vectors

ENGINE_ID = "elmer"
RUNG = "Tier 2"

E_REQUIRES_FULL_3D = "E_REQUIRES_FULL_3D"
E_UNSUPPORTED_SOURCE = "E_UNSUPPORTED_SOURCE_TYPE"
E_UNSUPPORTED_QUANTITY = "E_UNSUPPORTED_QUANTITY"
E_UNSUPPORTED_MATERIAL = "E_UNSUPPORTED_MATERIAL"
E_PROBE_OFF_MESH = "E_PROBE_OFF_MESH"
E_ELMER_UNAVAILABLE = "E_ELMER_UNAVAILABLE"
E_ELMER_FAILED = "E_ELMER_FAILED"

_RADIAL_FACTORS: tuple[float, ...] = (
    0.42,
    0.60,
    0.80,
    0.90,
    0.95,
    1.00,
    1.05,
    1.10,
    1.25,
    1.50,
    1.90,
    2.40,
    3.00,
    3.80,
    5.00,
    6.50,
    8.50,
    11.0,
    14.5,
    20.0,
)
_AXIAL_FACTORS: tuple[float, ...] = (
    0.20,
    0.35,
    0.50,
    0.75,
    1.00,
    1.30,
    1.70,
    2.20,
    2.90,
    3.80,
    5.00,
    6.50,
    8.50,
    11.0,
    14.5,
    20.0,
)


def _merge_levels(
    base: list[float],
    required: list[float],
    *,
    min_gap: float,
    tol: float = 1e-12,
) -> list[float]:
    clean_req: list[float] = []
    for val in sorted(required):
        if not clean_req or abs(val - clean_req[-1]) > tol:
            clean_req.append(val)

    merged = list(clean_req)
    for val in base:
        if any(abs(val - req) < min_gap for req in clean_req):
            continue
        merged.append(val)

    merged.sort()
    deduped: list[float] = []
    for val in merged:
        if not deduped or abs(val - deduped[-1]) > tol:
            deduped.append(val)
    return deduped


class ElmerEngine:
    """Tier 2 3D magnetostatics solver driving Elmer WhitneyAVSolver via Docker."""

    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        *,
        allow_pull: bool = False,
        wire_half_thickness: float | None = None,
        n_side: int = 12,
    ) -> None:
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"image must be a non-empty string, got {image!r}")
        if wire_half_thickness is not None and (
            isinstance(wire_half_thickness, bool)
            or not isinstance(wire_half_thickness, int | float)
            or not math.isfinite(float(wire_half_thickness))
            or float(wire_half_thickness) <= 0.0
        ):
            raise ValueError(
                f"wire_half_thickness must be positive and finite, got {wire_half_thickness!r}"
            )
        if isinstance(n_side, bool) or not isinstance(n_side, int) or n_side < 2 or n_side % 2 != 0:
            raise ValueError(f"n_side must be an even integer >= 2, got {n_side!r}")

        self._image = image.strip()
        self._allow_pull = bool(allow_pull)
        self._wire_half_thickness = (
            None if wire_half_thickness is None else float(wire_half_thickness)
        )
        self._n_side = int(n_side)
        self._version = "ElmerSolver (pinned at solve time)"

    def capabilities(self) -> Capabilities:
        return Capabilities(
            engine_id=ENGINE_ID,
            rung=RUNG,
            source_types=frozenset({"coil", "uniform_field"}),
            magnet_kinds=frozenset(),
            coil_kinds=frozenset({"loop"}),
            quantities=frozenset({"B"}),
            force_methods=(),
            engine_version=self._version,
            materials=frozenset({"air"}),
        )

    def validate(self, case: Case) -> list[Problem]:
        """Validate ``case`` against Tier 2 Phase A1 capabilities."""
        problems: list[Problem] = []

        # 1. Explicit full-3D symmetry requirement.
        if case.frame.symmetry != "none":
            problems.append(
                Problem(
                    E_REQUIRES_FULL_3D,
                    f"{case.name}: case declares frame.symmetry={case.frame.symmetry!r}; "
                    "the Elmer adapter meshes a fully 3D domain and will not revolve an "
                    "axisymmetric case. Declare frame.symmetry='none' to run --engine elmer.",
                    "error",
                )
            )

        # 2. Manifest defects and unsupported manifest body roles.
        if case.manifest is not None:
            for defect in case.manifest.defects:
                severity = "error" if defect.kind in DEFECT_BLOCKING_KINDS else "warning"
                problems.append(
                    Problem(
                        E_CAD_MANIFEST_DEFECTS,
                        f"{case.name}: CAD manifest defect: {describe_defect(case.manifest, defect)}",
                        severity,
                    )
                )
            for body in case.manifest.bodies:
                if body.role not in ("air", "symmetry_plane"):
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_MATERIAL,
                            f"{case.name}: manifest body #{body.index} ({body.display_name}) has "
                            f"role {body.role!r}; Phase A1 supports air-only domains",
                            "error",
                        )
                    )

        # 3. Component kinds (UniformField or Coil(kind='loop') only).
        component_kind_errors = False
        for index, component in enumerate(case.components):
            if isinstance(component, UniformField):
                continue
            if isinstance(component, Coil):
                if component.kind != "loop":
                    component_kind_errors = True
                    problems.append(
                        Problem(
                            E_UNSUPPORTED_SOURCE,
                            f"{case.name}: component #{index} ({type(component).__name__}) has "
                            f"kind={component.kind!r}; Phase A1 supports 'loop' coils only",
                            "error",
                        )
                    )
                continue
            component_kind_errors = True
            problems.append(
                Problem(
                    E_UNSUPPORTED_SOURCE,
                    f"{case.name}: component #{index} ({type(component).__name__}) is not "
                    "supported in Phase A1 (supports UniformField and single-turn loop Coil only)",
                    "error",
                )
            )
        if not component_kind_errors and len(case.components) != 1:
            problems.append(
                Problem(
                    E_UNSUPPORTED_SOURCE,
                    f"{case.name}: Phase A1 supports exactly one source component, "
                    f"got {len(case.components)}",
                    "error",
                )
            )

        # 4. Probe quantities ('B' only).
        for index, probe in enumerate(case.probes):
            if probe.quantity != "B":
                problems.append(
                    Problem(
                        E_UNSUPPORTED_QUANTITY,
                        f"{case.name}: probe #{index} asks for {probe.quantity!r}; "
                        "ElmerEngine Phase A1 samples magnetic flux density 'B' only",
                        "error",
                    )
                )

        # 5. Loop turns == 1 only in Phase A1.
        for index, component in enumerate(case.components):
            if isinstance(component, Coil) and component.kind == "loop" and component.turns != 1:
                problems.append(
                    Problem(
                        E_UNSUPPORTED_SOURCE,
                        f"{case.name}: component #{index} (Coil) has turns={component.turns}; "
                        "Phase A1 supports single-turn loops (turns=1) only",
                        "error",
                    )
                )

        return problems

    def _prepare_uniform_field(
        self, case: Case, component: UniformField, mesh_dir: Path
    ) -> tuple[dict[str, int], str, str]:
        max_coord = max(
            (max(abs(p.point[0]), abs(p.point[1]), abs(p.point[2])) for p in case.probes),
            default=0.0,
        )
        half_extent = max(4.0 * max_coord, 0.05)
        extra_coords = (
            [p.point[0] for p in case.probes],
            [p.point[1] for p in case.probes],
            [p.point[2] for p in case.probes],
        )
        mesh_info = write_box_mesh(mesh_dir, half_extent, 10, extra_coords=extra_coords)
        b0_z = MU0 * float(component.h0)
        sif_text = uniform_field_sif(
            b0_z=b0_z,
            outer_boundary_ids=(1, 2, 3, 4, 5, 6),
            output_name="result",
            mesh_dir="mesh",
        )
        return mesh_info, sif_text, "box"

    def _prepare_loop(
        self, case: Case, component: Coil, mesh_dir: Path
    ) -> tuple[dict[str, int], str, str]:
        a = float(component.dims["radius"])
        w = (
            self._wire_half_thickness
            if self._wire_half_thickness is not None
            else max(2e-4 * a, a / 20.0)
        )
        if w >= 0.5 * a:
            raise EngineError(
                ENGINE_ID,
                [
                    Problem(
                        E_UNSUPPORTED_SOURCE,
                        f"{case.name}: wire_half_thickness={w!r} must be < 0.5 * radius ({0.5 * a!r})",
                        "error",
                    )
                ],
            )
        cx, cy, cz = component.center
        core_half = min(0.25 * a, 0.45 * (a - w))
        r_first = min(0.42 * a, 0.5 * (core_half * math.sqrt(2.0) * 1.15 + (a - w)))
        if r_first <= core_half * math.sqrt(2.0) * 1.001:
            r_first = core_half * math.sqrt(2.0) * 1.05

        max_probe_r = max(
            (math.hypot(p.point[0] - cx, p.point[1] - cy) for p in case.probes),
            default=0.0,
        )
        max_probe_z = max((abs(p.point[2] - cz) for p in case.probes), default=0.0)
        r_outer = max(20.0 * a, 4.0 * max_probe_r, 4.0 * max_probe_z)
        z_outer = max(20.0 * a, 4.0 * max_probe_z, 4.0 * max_probe_r)

        base_r = [r_first, *(f * a for f in _RADIAL_FACTORS if f * a > r_first + 1e-12)]
        while base_r[-1] < r_outer * (1.0 - 1e-12):
            next_r = base_r[-1] * 1.35
            base_r.append(min(next_r, r_outer))
        req_r = [a - w, a, a + w]
        for probe in case.probes:
            pr = math.hypot(probe.point[0] - cx, probe.point[1] - cy)
            if pr > r_first + 1e-12:
                req_r.append(pr)
        r_nodes = _merge_levels(base_r, req_r, min_gap=0.15 * w)
        if r_nodes[0] != r_first:
            r_nodes = [r_first, *(r for r in r_nodes if r > r_first + 1e-12)]

        wire_z = [-w, -0.5 * w, 0.0, 0.5 * w, w]
        field_z_pos = [f * a for f in _AXIAL_FACTORS if f * a > w + 1e-12]
        while field_z_pos[-1] < z_outer * (1.0 - 1e-12):
            next_z = field_z_pos[-1] * 1.35
            field_z_pos.append(min(next_z, z_outer))
        base_z = [*(-z for z in reversed(field_z_pos)), *wire_z, *field_z_pos]
        req_z = [-z_outer, *wire_z, z_outer]
        for probe in case.probes:
            req_z.append(probe.point[2] - cz)
        z_rel = _merge_levels(base_z, req_z, min_gap=0.15 * w)
        z_nodes = [z + cz for z in z_rel]

        mesh_info = write_ogrid_mesh(
            mesh_dir,
            loop_radius=a,
            wire_half_thickness=w,
            core_half=core_half,
            n_side=self._n_side,
            radial_nodes=r_nodes,
            axial_nodes=z_nodes,
            body_ids=(1, 2),
            center=component.center,
        )
        wire_area = (2.0 * w) ** 2
        sif_text = loop_sif(
            current=float(component.current),
            wire_area=wire_area,
            outer_boundary_ids=(1, 2, 3),
            output_name="result",
            mesh_dir="mesh",
            center=component.center,
        )
        return mesh_info, sif_text, "ogrid"

    def solve(self, case: Case) -> Result:
        """Validate ``case``, invoke Elmer in Docker, and return nodal probe samples."""
        result, _ = self.solve_with_report(case)
        return result

    def solve_with_report(self, case: Case) -> tuple[Result, dict[str, Any]]:
        """Solve ``case`` and return ``(Result, report_dict)``."""
        warnings = raise_on_errors(ENGINE_ID, self.validate(case))

        try:
            ensure_docker_image(self._image, allow_pull=self._allow_pull)
            digest = image_digest(self._image)
        except ElmerUnavailableError as exc:
            raise EngineError(
                ENGINE_ID,
                [Problem(E_ELMER_UNAVAILABLE, str(exc), "error")],
            ) from exc

        with tempfile.TemporaryDirectory(prefix="magwave-elmer-3d-") as tmp:
            workdir = Path(tmp)
            # Required on userns-remapped Docker hosts so the container process can chdir and write logs/VTU.
            os.chmod(workdir, 0o777)  # noqa: S103
            mesh_dir = workdir / "mesh"
            mesh_dir.mkdir()
            os.chmod(mesh_dir, 0o777)  # noqa: S103

            component = case.components[0]
            if isinstance(component, UniformField):
                mesh_info, sif_text, mesh_kind = self._prepare_uniform_field(
                    case, component, mesh_dir
                )
            elif isinstance(component, Coil):
                mesh_info, sif_text, mesh_kind = self._prepare_loop(case, component, mesh_dir)
            else:  # pragma: no cover - guarded by validate()
                raise EngineError(
                    ENGINE_ID,
                    [
                        Problem(
                            E_UNSUPPORTED_SOURCE,
                            f"unsupported source {type(component).__name__}",
                            "error",
                        )
                    ],
                )

            (workdir / "case.sif").write_text(sif_text, encoding="utf-8")

            script = (
                "trap 'rm -f /w/mesh/*.vtu; chmod 666 /w/solve.log /w/result.vtu 2>/dev/null' EXIT && "
                "cd /w && "
                "ElmerSolver case.sif > solve.log 2>&1 && "
                "cp /w/mesh/result_t0001.vtu /w/result.vtu && "
                "echo SOLVED"
            )
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "-v",
                        f"{workdir}:/w",
                        "-w",
                        "/w",
                        self._image,
                        "bash",
                        "-lc",
                        script,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=900,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise EngineError(
                    ENGINE_ID,
                    [Problem(E_ELMER_FAILED, "ElmerSolver timed out after 900 s", "error")],
                ) from exc
            wall_time_s = time.perf_counter() - t0

            solve_log_path = workdir / "solve.log"
            has_log = solve_log_path.exists()
            if proc.returncode != 0 and not has_log:
                detail = _one_line(proc.stderr or proc.stdout)
                raise EngineError(
                    ENGINE_ID,
                    [
                        Problem(
                            E_ELMER_UNAVAILABLE,
                            f"docker container execution failed: {detail}",
                            "error",
                        )
                    ],
                )

            log_text = (
                solve_log_path.read_text(encoding="utf-8", errors="replace") if has_log else ""
            )
            vtu_path = workdir / "result.vtu"
            if "SOLVED" not in proc.stdout or not vtu_path.exists():
                tail = log_text[-1200:] if log_text else _one_line(proc.stderr or proc.stdout)
                raise EngineError(
                    ENGINE_ID,
                    [Problem(E_ELMER_FAILED, f"ElmerSolver failed: {_one_line(tail)}", "error")],
                )

            solver_version = solver_version_from_log(log_text) or "unknown"
            iterations, final_rel_res, res_history = solver_convergence_from_log(log_text)
            points, vectors = read_nodal_vectors(vtu_path)
            b_nodal = vectors["magnetic flux density"]

        points_list = points.tolist()
        samples: list[Sample] = []
        probe_reports: list[dict[str, Any]] = []
        for probe in case.probes:
            try:
                idx = node_at(points_list, probe.point)
            except RuntimeError as exc:
                raise EngineError(
                    ENGINE_ID,
                    [Problem(E_PROBE_OFF_MESH, str(exc), "error")],
                ) from exc
            vec = (float(b_nodal[idx, 0]), float(b_nodal[idx, 1]), float(b_nodal[idx, 2]))
            samples.append(
                Sample(
                    point=probe.point,
                    quantity="B",
                    vector=vec,
                    unit="T",
                    component=probe.component,
                )
            )
            probe_reports.append(
                {
                    "point": list(probe.point),
                    "component": probe.component,
                    "value": float(pick(vec, probe.component)),
                    "unit": "T",
                }
            )

        self._version = format_provenance(solver_version, self._image, digest)
        convergence = ConvergenceInfo(
            iterations=iterations,
            final_relative_residual=final_rel_res,
            residual_history=res_history,
            nodes=int(mesh_info["nodes"]),
            elements=int(mesh_info["elements"]),
            interface_nodes=0,
            solver="Elmer WhitneyAVSolver 3D",
            relaxation="none",
            material_model="linear",
        )
        result = Result(
            engine_id=ENGINE_ID,
            engine_version=self._version,
            rung=RUNG,
            method="Elmer 3D WhitneyAVSolver + Lagrange gauge (iterative bicgstab2)",
            samples=tuple(samples),
            problems=tuple(warnings),
            convergence=convergence,
        )
        report = {
            "nodes": int(mesh_info["nodes"]),
            "elements": int(mesh_info["elements"]),
            "mesh_kind": mesh_kind,
            "solver_version": solver_version,
            "image_digest": digest,
            "wall_time_s": wall_time_s,
            "probes": probe_reports,
        }
        return result, report

    def close(self) -> None:
        """Release any engine resources (no persistent state in Phase A1)."""
        return None
