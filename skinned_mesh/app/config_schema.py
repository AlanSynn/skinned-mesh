from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import yaml  # type: ignore[import-untyped]

from skinned_mesh.algorithms.scale_axis import ScaleAxisConfig
from skinned_mesh.app.optimizer_policy_schema import (
    default_global_optimizer_policy,
    default_material_profile,
    default_motion_source_config,
    parse_global_optimizer_policy,
    parse_material_profile,
    parse_motion_source_config,
)
from skinned_mesh.app.policy_schema import (
    parse_adaptive_scale_policy,
    parse_auto_model_policy,
    parse_collision_policy,
)
from skinned_mesh.core.domain import (
    AdaptiveScalePolicy,
    AMProfile,
    AutoModelPolicy,
    BallSocketRange,
    CollisionPolicy,
    HingeRange,
    JointDefaults,
    JointModelKind,
    JointOverride,
    JointOverrideSet,
    JointRangeSpec,
)
from skinned_mesh.core.errors import ConfigError
from skinned_mesh.core.optimizer_domain import (
    GlobalOptimizerPolicy,
    MaterialProfile,
    MotionSourceConfig,
)
from skinned_mesh.core.result import Result
from skinned_mesh.geometry.csg.adapter import CsgBackendKind


@dataclass(frozen=True)
class PipelineConfig:
    input_mesh_path: str
    input_skin_path: str | None
    output_dir: str
    target_height_mm: float | None
    height_axis: str
    output_format: str
    csg_backend: CsgBackendKind
    enable_friction_bumps: bool
    enable_range_geometry: bool
    close_boundaries: bool
    seed: int
    degeneracy_factor: float
    sat: ScaleAxisConfig
    am_profile: AMProfile
    defaults: JointDefaults
    overrides: JointOverrideSet
    normal_map_path: str | None
    adaptive_scale: AdaptiveScalePolicy
    auto_model: AutoModelPolicy
    collision: CollisionPolicy
    motion: MotionSourceConfig = field(default_factory=default_motion_source_config)
    material: MaterialProfile = field(default_factory=default_material_profile)
    optimizer: GlobalOptimizerPolicy = field(default_factory=default_global_optimizer_policy)


def _as_float(data: object, key: str) -> float:
    if isinstance(data, int | float):
        return float(data)
    raise ValueError(f"{key} must be numeric")


def _as_str(data: object, key: str) -> str:
    if isinstance(data, str) and data:
        return data
    raise ValueError(f"{key} must be a non-empty string")


def _as_kind(value: object, key: str) -> JointModelKind:
    s = _as_str(value, key)
    if s not in ("ball_socket", "hinge"):
        raise ValueError(f"{key} must be 'ball_socket' or 'hinge'")
    return cast(JointModelKind, s)


def _as_bool(data: object, key: str) -> bool:
    if isinstance(data, bool):
        return data
    raise ValueError(f"{key} must be boolean")


def _parse_am_profile(raw: object) -> AMProfile:
    if not isinstance(raw, dict):
        raise ValueError("am_profile must be a map")
    return AMProfile(
        min_clearance_mm=_as_float(raw.get("min_clearance_mm"), "am_profile.min_clearance_mm"),
        amin_mm2=_as_float(raw.get("amin_mm2"), "am_profile.amin_mm2"),
        friction_bump_radius_mm=_as_float(
            raw.get("friction_bump_radius_mm"), "am_profile.friction_bump_radius_mm"
        ),
        resolution_hint_mm=_as_float(
            raw.get("resolution_hint_mm", 0.1),
            "am_profile.resolution_hint_mm",
        ),
    )


def _parse_defaults(raw: object) -> JointDefaults:
    if not isinstance(raw, dict):
        raise ValueError("defaults must be a map")
    return JointDefaults(
        default_model=_as_kind(raw.get("default_model"), "defaults.default_model"),
        default_beta_deg=_as_float(raw.get("default_beta_deg"), "defaults.default_beta_deg"),
    )


def _parse_ball_range(raw: object | None) -> BallSocketRange | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("ball_range must be a map")
    constant_beta = raw.get("constant_beta_deg")
    phi_a = raw.get("phi_a_deg")
    phi_b = raw.get("phi_b_deg")
    return BallSocketRange(
        constant_beta_deg=None if constant_beta is None else float(constant_beta),
        phi_a_deg=None if phi_a is None else float(phi_a),
        phi_b_deg=None if phi_b is None else float(phi_b),
    )


def _parse_hinge_range(raw: object | None) -> HingeRange | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("hinge_range must be a map")
    return HingeRange(
        forward_deg=_as_float(raw.get("forward_deg"), "hinge_range.forward_deg"),
        backward_deg=_as_float(raw.get("backward_deg"), "hinge_range.backward_deg"),
        frame_angle_deg=_as_float(raw.get("frame_angle_deg", 0.0), "hinge_range.frame_angle_deg"),
    )


def _parse_override(entry: object) -> JointOverride:
    if not isinstance(entry, dict):
        raise ValueError("override entries must be maps")

    tid = _as_str(entry.get("transition_id"), "overrides[].transition_id")
    model_raw = entry.get("model")
    model = _as_kind(model_raw, "overrides[].model") if model_raw is not None else None

    return JointOverride(
        transition_id=tid,
        model_kind=model,
        hinge_range=_parse_hinge_range(entry.get("hinge_range")),
        ball_range=_parse_ball_range(entry.get("ball_range")),
    )


def _parse_overrides(raw: object) -> JointOverrideSet:
    if raw is None:
        return JointOverrideSet(overrides=tuple())
    if not isinstance(raw, list):
        raise ValueError("overrides must be a list")
    parsed = [_parse_override(item) for item in raw]
    return JointOverrideSet(overrides=tuple(parsed))


def _parse_sat(raw: object) -> ScaleAxisConfig:
    if not isinstance(raw, dict):
        raise ValueError("sat must be a map")
    grid_steps_obj = raw.get("grid_steps")
    if not isinstance(grid_steps_obj, int):
        raise ValueError("sat.grid_steps must be an integer")
    boundary_samples_obj = raw.get("boundary_samples", 256)
    if not isinstance(boundary_samples_obj, int):
        raise ValueError("sat.boundary_samples must be an integer")
    scale_factor_obj = raw.get("scale_factor", 1.25)
    if not isinstance(scale_factor_obj, int | float):
        raise ValueError("sat.scale_factor must be numeric")
    rmax_rays_obj = raw.get("rmax_rays", 96)
    if not isinstance(rmax_rays_obj, int):
        raise ValueError("sat.rmax_rays must be an integer")
    return ScaleAxisConfig(
        grid_steps=grid_steps_obj,
        boundary_samples=boundary_samples_obj,
        scale_factor=float(scale_factor_obj),
        rmax_rays=rmax_rays_obj,
    )


def _parse_output_format(raw: object) -> str:
    if raw is None:
        return "obj"
    if isinstance(raw, str) and raw in ("obj", "stl", "both", "assembly"):
        return raw
    raise ValueError("output_format must be one of: obj, stl, both, assembly")


def _parse_csg_backend(raw: object) -> CsgBackendKind:
    if raw is None:
        return "manifold"
    if isinstance(raw, str) and raw in ("manifold", "none"):
        return cast(CsgBackendKind, raw)
    raise ValueError("csg_backend must be one of: manifold, none")


def _parse_optional_height(raw: object) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, int | float):
        value = float(raw)
        if value <= 0.0:
            raise ValueError("target_height_mm must be positive")
        return value
    raise ValueError("target_height_mm must be numeric or null")


def _parse_height_axis(raw: object) -> str:
    if raw is None:
        return "z"
    if isinstance(raw, str) and raw in ("x", "y", "z"):
        return raw
    raise ValueError("height_axis must be one of: x, y, z")


def load_config(path: str) -> Result[PipelineConfig, ConfigError]:
    p = Path(path)
    if not p.exists():
        return Result.err(
            ConfigError(code="config.missing", message=f"Missing config file: {path}")
        )

    try:
        data = yaml.safe_load(p.read_text())
        if not isinstance(data, dict):
            raise ValueError("Config root must be a map")

        cfg = PipelineConfig(
            input_mesh_path=_as_str(data.get("input_mesh_path"), "input_mesh_path"),
            input_skin_path=(
                None
                if data.get("input_skin_path") is None
                else _as_str(data.get("input_skin_path"), "input_skin_path")
            ),
            output_dir=_as_str(data.get("output_dir"), "output_dir"),
            target_height_mm=_parse_optional_height(data.get("target_height_mm")),
            height_axis=_parse_height_axis(data.get("height_axis")),
            output_format=_parse_output_format(data.get("output_format")),
            csg_backend=_parse_csg_backend(data.get("csg_backend")),
            enable_friction_bumps=_as_bool(
                data.get("enable_friction_bumps", True),
                "enable_friction_bumps",
            ),
            enable_range_geometry=_as_bool(
                data.get("enable_range_geometry", True),
                "enable_range_geometry",
            ),
            close_boundaries=_as_bool(data.get("close_boundaries", True), "close_boundaries"),
            seed=int(data.get("seed", 1234)),
            degeneracy_factor=_as_float(data.get("degeneracy_factor"), "degeneracy_factor"),
            sat=_parse_sat(data.get("sat")),
            am_profile=_parse_am_profile(data.get("am_profile")),
            defaults=_parse_defaults(data.get("defaults")),
            overrides=_parse_overrides(data.get("overrides")),
            normal_map_path=data.get("normal_map_path"),
            adaptive_scale=parse_adaptive_scale_policy(data.get("adaptive_scale")),
            auto_model=parse_auto_model_policy(data.get("auto_model")),
            collision=parse_collision_policy(data.get("collision")),
            motion=parse_motion_source_config(data.get("motion")),
            material=parse_material_profile(data.get("material")),
            optimizer=parse_global_optimizer_policy(data.get("optimizer")),
        )
    except (ValueError, TypeError) as exc:
        return Result.err(ConfigError(code="config.invalid", message=str(exc)))

    return Result.ok(cfg)


def resolve_range_spec(
    transition_id: str,
    defaults: JointDefaults,
    overrides: JointOverrideSet,
    forced_model_kind: JointModelKind | None = None,
) -> JointRangeSpec:
    by_id = overrides.by_transition()
    override = by_id.get(transition_id)

    model = forced_model_kind if forced_model_kind is not None else defaults.default_model
    if forced_model_kind is None and override is not None and override.model_kind is not None:
        model = override.model_kind

    if model == "ball_socket":
        ball_range = (
            override.ball_range
            if override is not None and override.ball_range is not None
            else BallSocketRange(
                constant_beta_deg=defaults.default_beta_deg,
                phi_a_deg=None,
                phi_b_deg=None,
            )
        )
        return JointRangeSpec(kind="ball_socket", ball_range=ball_range, hinge_range=None)

    hinge = (
        override.hinge_range
        if override is not None and override.hinge_range is not None
        else HingeRange(forward_deg=15.0, backward_deg=15.0, frame_angle_deg=0.0)
    )
    return JointRangeSpec(kind="hinge", ball_range=None, hinge_range=hinge)
