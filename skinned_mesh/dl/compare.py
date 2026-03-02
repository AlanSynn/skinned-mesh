from __future__ import annotations

import json
import time
from pathlib import Path

from skinned_mesh.algorithms.scale_axis import ScaleAxisConfig
from skinned_mesh.app.config_schema import PipelineConfig
from skinned_mesh.app.pipeline import run_pipeline
from skinned_mesh.app.policy_schema import (
    default_adaptive_scale_policy,
    default_auto_model_policy,
    default_collision_policy,
)
from skinned_mesh.core.domain import AdaptiveScalePolicy, AMProfile, JointDefaults, JointOverrideSet
from skinned_mesh.core.result import Result
from skinned_mesh.dl.backends.base import BackendRunInput
from skinned_mesh.dl.config import load_dl_comparison_config
from skinned_mesh.dl.errors import DLError
from skinned_mesh.dl.registry import build_backend_adapter
from skinned_mesh.dl.spec import (
    BackendComparisonMetrics,
    BackendKind,
    BackendRunResult,
    BackendStatus,
    DLComparisonConfig,
    DLComparisonSummary,
)


def _execute_backend(kind: BackendKind, cfg: DLComparisonConfig) -> BackendRunResult:
    adapter = build_backend_adapter(kind, cfg)
    out_dir = str(Path(cfg.output_dir) / "backends")
    run_input = BackendRunInput(mesh_path=cfg.mesh_path, output_dir=out_dir, seed=cfg.seed)

    start = time.perf_counter()
    result = adapter.run(run_input)
    elapsed = time.perf_counter() - start
    if result.is_err:
        err = result.error
        status: BackendStatus
        if err.stage == "preflight":
            status = "unavailable"
        else:
            status = "failed"
        return BackendRunResult(
            backend=kind,
            status=status,
            message=f"[{err.stage}] {err.message}",
            skin_json_path=None,
            raw_prediction_path=None,
            elapsed_sec=elapsed,
            fallback_used=False,
            fallback_reason=None,
        )

    fallback_reason = next(
        (note for note in result.value.notes if note.startswith("fallback_reason=")),
        None,
    )
    return BackendRunResult(
        backend=kind,
        status="ok",
        message="; ".join(result.value.notes) if len(result.value.notes) > 0 else "ok",
        skin_json_path=result.value.skin_json_path,
        raw_prediction_path=result.value.raw_prediction_path,
        elapsed_sec=elapsed,
        fallback_used=fallback_reason is not None,
        fallback_reason=fallback_reason,
    )


def _pipeline_cfg_for_skin(
    cfg: DLComparisonConfig,
    skin_json_path: str,
    output_dir: str,
) -> PipelineConfig:
    adaptive = default_adaptive_scale_policy()
    return PipelineConfig(
        input_mesh_path=cfg.mesh_path,
        input_skin_path=skin_json_path,
        output_dir=output_dir,
        target_height_mm=cfg.pipeline.target_height_mm,
        height_axis=cfg.pipeline.height_axis,
        output_format=cfg.pipeline.output_format,
        csg_backend=cfg.pipeline.csg_backend,
        enable_friction_bumps=cfg.pipeline.enable_friction_bumps,
        enable_range_geometry=cfg.pipeline.enable_range_geometry,
        close_boundaries=cfg.pipeline.close_boundaries,
        seed=cfg.seed,
        degeneracy_factor=cfg.pipeline.degeneracy_factor,
        sat=ScaleAxisConfig(
            grid_steps=cfg.pipeline.sat_grid_steps,
            boundary_samples=cfg.pipeline.sat_boundary_samples,
            scale_factor=cfg.pipeline.sat_scale_factor,
            rmax_rays=cfg.pipeline.sat_rmax_rays,
        ),
        am_profile=AMProfile(
            min_clearance_mm=cfg.pipeline.min_clearance_mm,
            amin_mm2=cfg.pipeline.amin_mm2,
            friction_bump_radius_mm=cfg.pipeline.friction_bump_radius_mm,
            resolution_hint_mm=cfg.pipeline.resolution_hint_mm,
        ),
        defaults=JointDefaults(
            default_model=cfg.pipeline.default_model,
            default_beta_deg=cfg.pipeline.default_beta_deg,
        ),
        overrides=JointOverrideSet(overrides=tuple()),
        normal_map_path=None,
        adaptive_scale=AdaptiveScalePolicy(
            enabled=True,
            max_height_mm=adaptive.max_height_mm,
            require_arm_per_side=adaptive.require_arm_per_side,
            require_neck_joint=adaptive.require_neck_joint,
            hard_fail_if_unsatisfied=adaptive.hard_fail_if_unsatisfied,
        ),
        auto_model=default_auto_model_policy(),
        collision=default_collision_policy(),
    )


def _run_pipeline_for_backend(
    cfg: DLComparisonConfig,
    backend: BackendRunResult,
) -> BackendComparisonMetrics:
    if backend.status != "ok" or backend.skin_json_path is None:
        return BackendComparisonMetrics(
            backend=backend.backend,
            status=backend.status,
            transition_count=None,
            optimized_joint_count=None,
            excluded_joint_count=None,
            rejected_transition_count=None,
            report_path=None,
            message=backend.message,
            fallback_used=backend.fallback_used,
            fallback_reason=backend.fallback_reason,
        )

    out_dir = str(Path(cfg.output_dir) / "pipeline" / backend.backend)
    run_cfg = _pipeline_cfg_for_skin(cfg, backend.skin_json_path, out_dir)
    run = run_pipeline(run_cfg)
    if run.is_err:
        return BackendComparisonMetrics(
            backend=backend.backend,
            status="failed",
            transition_count=None,
            optimized_joint_count=None,
            excluded_joint_count=None,
            rejected_transition_count=None,
            report_path=None,
            message=f"pipeline failed: {run.error.stage} {run.error.message}",
            fallback_used=backend.fallback_used,
            fallback_reason=backend.fallback_reason,
        )

    report_path = Path(run.value.report_path)
    data = json.loads(report_path.read_text())

    return BackendComparisonMetrics(
        backend=backend.backend,
        status="ok",
        transition_count=int(data["transition_count"]),
        optimized_joint_count=int(data["optimized_joint_count"]),
        excluded_joint_count=int(data["excluded_joint_count"]),
        rejected_transition_count=int(data["rejected_transition_count"]),
        report_path=str(report_path),
        message=backend.message,
        fallback_used=backend.fallback_used,
        fallback_reason=backend.fallback_reason,
    )


def _as_row(metric: BackendComparisonMetrics) -> str:
    rejected = (
        metric.rejected_transition_count
        if metric.rejected_transition_count is not None
        else "-"
    )
    return (
        f"| {metric.backend} | {metric.status} | "
        f"{metric.transition_count if metric.transition_count is not None else '-'} | "
        f"{metric.optimized_joint_count if metric.optimized_joint_count is not None else '-'} | "
        f"{metric.excluded_joint_count if metric.excluded_joint_count is not None else '-'} | "
        f"{rejected} | "
        f"{metric.message} |"
    )


def _make_markdown(metrics: tuple[BackendComparisonMetrics, ...]) -> str:
    lines = [
        (
            "| backend | status | transitions | optimized_joints | "
            "excluded_joints | rejected_transitions | message |"
        ),
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    lines.extend(_as_row(m) for m in metrics)
    return "\n".join(lines)


def run_dl_comparison(config: DLComparisonConfig) -> Result[DLComparisonSummary, DLError]:
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    backend_runs = tuple(_execute_backend(kind, config) for kind in config.backends)
    metrics = tuple(_run_pipeline_for_backend(config, item) for item in backend_runs)
    markdown = _make_markdown(metrics)

    summary = {
        "mesh_path": config.mesh_path,
        "backend_runs": [item.__dict__ for item in backend_runs],
        "metrics": [item.__dict__ for item in metrics],
        "markdown": markdown,
    }

    out_json = Path(config.output_dir) / "comparison_summary.json"
    out_md = Path(config.output_dir) / "comparison_summary.md"
    out_json.write_text(json.dumps(summary, indent=2))
    out_md.write_text(markdown + "\n")

    return Result.ok(
        DLComparisonSummary(
            mesh_path=config.mesh_path,
            results=metrics,
            markdown_table=markdown,
        )
    )


def run_dl_comparison_from_path(config_path: str) -> Result[DLComparisonSummary, DLError]:
    loaded = load_dl_comparison_config(config_path)
    if loaded.is_err:
        return Result.err(
            DLError(
                code=loaded.error.code,
                message=loaded.error.message,
                backend="all",
                stage="config",
            )
        )
    return run_dl_comparison(loaded.value)
