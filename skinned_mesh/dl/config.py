from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml  # type: ignore[import-untyped]

from skinned_mesh.core.errors import ConfigError
from skinned_mesh.core.result import Result
from skinned_mesh.dl.spec import (
    BackendKind,
    ComparisonPipelineConfig,
    DLComparisonConfig,
    MagicArticulateConfig,
    RigAnythingConfig,
    UniRigConfig,
)


@dataclass(frozen=True)
class _ConfigView:
    root: dict[str, object]


def _as_map(value: object, key: str) -> dict[str, object]:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    raise ValueError(f"{key} must be a map")


def _as_str(value: object, key: str) -> str:
    if isinstance(value, str) and value != "":
        return value
    raise ValueError(f"{key} must be a non-empty string")


def _as_bool(value: object, key: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{key} must be boolean")


def _as_int(value: object, key: str) -> int:
    if isinstance(value, int):
        return value
    raise ValueError(f"{key} must be int")


def _as_float(value: object, key: str) -> float:
    if isinstance(value, int | float):
        return float(value)
    raise ValueError(f"{key} must be numeric")


def _as_backend_kind(value: object, key: str) -> BackendKind:
    s = _as_str(value, key)
    if s not in ("riganything", "unirig", "magicarticulate"):
        raise ValueError(f"{key} must be one of riganything/unirig/magicarticulate")
    return cast(BackendKind, s)


def _as_backend_list(value: object, key: str) -> tuple[BackendKind, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    kinds = tuple(_as_backend_kind(item, f"{key}[]") for item in value)
    if len(kinds) == 0:
        raise ValueError(f"{key} cannot be empty")
    return kinds


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value != "":
        return value
    raise ValueError("expected null or non-empty string")


def _parse_riganything(view: _ConfigView) -> RigAnythingConfig:
    m = _as_map(view.root.get("riganything"), "riganything")
    return RigAnythingConfig(
        enabled=_as_bool(m.get("enabled"), "riganything.enabled"),
        fallback_if_unavailable=_as_bool(
            m.get("fallback_if_unavailable", True),
            "riganything.fallback_if_unavailable",
        ),
        fallback_joint_count=_as_int(
            m.get("fallback_joint_count", 24),
            "riganything.fallback_joint_count",
        ),
        repo_dir=_as_str(m.get("repo_dir"), "riganything.repo_dir"),
        python_bin=_as_str(m.get("python_bin"), "riganything.python_bin"),
        checkpoint_path=_optional_str(m.get("checkpoint_path")),
        simplify=_as_bool(m.get("simplify"), "riganything.simplify"),
        target_face_count=_as_int(m.get("target_face_count"), "riganything.target_face_count"),
        timeout_sec=_as_int(m.get("timeout_sec"), "riganything.timeout_sec"),
    )


def _parse_unirig(view: _ConfigView) -> UniRigConfig:
    m = _as_map(view.root.get("unirig"), "unirig")
    return UniRigConfig(
        enabled=_as_bool(m.get("enabled"), "unirig.enabled"),
        fallback_if_unavailable=_as_bool(
            m.get("fallback_if_unavailable", True),
            "unirig.fallback_if_unavailable",
        ),
        fallback_joint_count=_as_int(
            m.get("fallback_joint_count", 28),
            "unirig.fallback_joint_count",
        ),
        repo_dir=_as_str(m.get("repo_dir"), "unirig.repo_dir"),
        python_bin=_as_str(m.get("python_bin"), "unirig.python_bin"),
        seed=_as_int(m.get("seed"), "unirig.seed"),
        timeout_sec=_as_int(m.get("timeout_sec"), "unirig.timeout_sec"),
    )


def _parse_magic(view: _ConfigView) -> MagicArticulateConfig:
    m = _as_map(view.root.get("magicarticulate"), "magicarticulate")
    return MagicArticulateConfig(
        enabled=_as_bool(m.get("enabled"), "magicarticulate.enabled"),
        fallback_if_unavailable=_as_bool(
            m.get("fallback_if_unavailable", True),
            "magicarticulate.fallback_if_unavailable",
        ),
        fallback_joint_count=_as_int(
            m.get("fallback_joint_count", 20),
            "magicarticulate.fallback_joint_count",
        ),
        repo_dir=_as_str(m.get("repo_dir"), "magicarticulate.repo_dir"),
        python_bin=_as_str(m.get("python_bin"), "magicarticulate.python_bin"),
        pretrained_weights=_optional_str(m.get("pretrained_weights")),
        hier_order=_as_bool(m.get("hier_order"), "magicarticulate.hier_order"),
        input_pc_num=_as_int(m.get("input_pc_num"), "magicarticulate.input_pc_num"),
        timeout_sec=_as_int(m.get("timeout_sec"), "magicarticulate.timeout_sec"),
    )


def _parse_pipeline(view: _ConfigView) -> ComparisonPipelineConfig:
    m = _as_map(view.root.get("pipeline"), "pipeline")
    default_model = _as_str(m.get("default_model"), "pipeline.default_model")
    if default_model not in ("ball_socket", "hinge"):
        raise ValueError("pipeline.default_model must be ball_socket or hinge")

    output_format_raw = _as_str(m.get("output_format", "obj"), "pipeline.output_format")
    if output_format_raw not in ("obj", "stl", "both", "assembly"):
        raise ValueError("pipeline.output_format must be obj/stl/both/assembly")

    csg_backend_raw = _as_str(m.get("csg_backend", "manifold"), "pipeline.csg_backend")
    if csg_backend_raw not in ("manifold", "none"):
        raise ValueError("pipeline.csg_backend must be manifold/none")

    height_axis_raw = _as_str(m.get("height_axis", "z"), "pipeline.height_axis")
    if height_axis_raw not in ("x", "y", "z"):
        raise ValueError("pipeline.height_axis must be x/y/z")

    target_height_obj = m.get("target_height_mm")
    if target_height_obj is None:
        target_height_mm: float | None = None
    else:
        target_height_mm = _as_float(target_height_obj, "pipeline.target_height_mm")
        if target_height_mm <= 0.0:
            raise ValueError("pipeline.target_height_mm must be positive")

    return ComparisonPipelineConfig(
        degeneracy_factor=_as_float(m.get("degeneracy_factor"), "pipeline.degeneracy_factor"),
        sat_grid_steps=_as_int(m.get("sat_grid_steps"), "pipeline.sat_grid_steps"),
        sat_boundary_samples=_as_int(
            m.get("sat_boundary_samples", 256),
            "pipeline.sat_boundary_samples",
        ),
        sat_scale_factor=_as_float(m.get("sat_scale_factor", 1.25), "pipeline.sat_scale_factor"),
        sat_rmax_rays=_as_int(m.get("sat_rmax_rays", 96), "pipeline.sat_rmax_rays"),
        target_height_mm=target_height_mm,
        height_axis=cast(Literal["x", "y", "z"], height_axis_raw),
        min_clearance_mm=_as_float(m.get("min_clearance_mm"), "pipeline.min_clearance_mm"),
        amin_mm2=_as_float(m.get("amin_mm2"), "pipeline.amin_mm2"),
        friction_bump_radius_mm=_as_float(
            m.get("friction_bump_radius_mm"),
            "pipeline.friction_bump_radius_mm",
        ),
        resolution_hint_mm=_as_float(m.get("resolution_hint_mm"), "pipeline.resolution_hint_mm"),
        default_model=cast(Literal["ball_socket", "hinge"], default_model),
        default_beta_deg=_as_float(m.get("default_beta_deg"), "pipeline.default_beta_deg"),
        output_format=cast(Literal["obj", "stl", "both", "assembly"], output_format_raw),
        csg_backend=cast(Literal["manifold", "none"], csg_backend_raw),
        enable_friction_bumps=_as_bool(
            m.get("enable_friction_bumps", True),
            "pipeline.enable_friction_bumps",
        ),
        enable_range_geometry=_as_bool(
            m.get("enable_range_geometry", True),
            "pipeline.enable_range_geometry",
        ),
        close_boundaries=_as_bool(
            m.get("close_boundaries", True),
            "pipeline.close_boundaries",
        ),
    )


def load_dl_comparison_config(path: str) -> Result[DLComparisonConfig, ConfigError]:
    p = Path(path)
    if not p.exists():
        return Result.err(
            ConfigError(code="config.missing", message=f"Missing config file: {path}")
        )

    try:
        raw = yaml.safe_load(p.read_text())
        view = _ConfigView(root=_as_map(raw, "root"))
        cfg = DLComparisonConfig(
            mesh_path=_as_str(view.root.get("mesh_path"), "mesh_path"),
            output_dir=_as_str(view.root.get("output_dir"), "output_dir"),
            seed=_as_int(view.root.get("seed"), "seed"),
            backends=_as_backend_list(view.root.get("backends"), "backends"),
            riganything=_parse_riganything(view),
            unirig=_parse_unirig(view),
            magicarticulate=_parse_magic(view),
            pipeline=_parse_pipeline(view),
        )
    except (ValueError, TypeError) as exc:
        return Result.err(ConfigError(code="config.invalid", message=str(exc)))

    return Result.ok(cfg)
