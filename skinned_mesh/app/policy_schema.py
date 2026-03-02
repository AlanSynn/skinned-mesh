from __future__ import annotations

from typing import cast

from skinned_mesh.core.domain import AdaptiveScalePolicy, AutoModelPolicy, CollisionPolicy


def default_adaptive_scale_policy() -> AdaptiveScalePolicy:
    return AdaptiveScalePolicy(
        enabled=False,
        max_height_mm=300.0,
        require_arm_per_side=2,
        require_neck_joint=True,
        hard_fail_if_unsatisfied=True,
    )


def default_auto_model_policy() -> AutoModelPolicy:
    return AutoModelPolicy(
        limb_hinge_preferred=True,
        arm_lateral_ratio_min=0.45,
        arm_height_ratio_min=0.35,
        arm_height_ratio_max=0.80,
        neck_lateral_ratio_max=0.18,
        neck_height_ratio_min=0.62,
    )


def default_collision_policy() -> CollisionPolicy:
    return CollisionPolicy(
        preserve_core_first=True,
        core_rmax_decay_schedule=(0.85, 0.70, 0.55, 0.40),
        allow_model_flip_for_core=True,
    )


def _as_map(value: object, key: str) -> dict[str, object]:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    raise ValueError(f"{key} must be a map")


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


def parse_adaptive_scale_policy(raw: object) -> AdaptiveScalePolicy:
    default = default_adaptive_scale_policy()
    if raw is None:
        return default
    m = _as_map(raw, "adaptive_scale")
    out = AdaptiveScalePolicy(
        enabled=_as_bool(m.get("enabled", default.enabled), "adaptive_scale.enabled"),
        max_height_mm=_as_float(
            m.get("max_height_mm", default.max_height_mm),
            "adaptive_scale.max_height_mm",
        ),
        require_arm_per_side=_as_int(
            m.get("require_arm_per_side", default.require_arm_per_side),
            "adaptive_scale.require_arm_per_side",
        ),
        require_neck_joint=_as_bool(
            m.get("require_neck_joint", default.require_neck_joint),
            "adaptive_scale.require_neck_joint",
        ),
        hard_fail_if_unsatisfied=_as_bool(
            m.get("hard_fail_if_unsatisfied", default.hard_fail_if_unsatisfied),
            "adaptive_scale.hard_fail_if_unsatisfied",
        ),
    )
    if out.max_height_mm <= 0.0:
        raise ValueError("adaptive_scale.max_height_mm must be positive")
    if out.require_arm_per_side <= 0:
        raise ValueError("adaptive_scale.require_arm_per_side must be positive")
    return out


def parse_auto_model_policy(raw: object) -> AutoModelPolicy:
    default = default_auto_model_policy()
    if raw is None:
        return default
    m = _as_map(raw, "auto_model")
    out = AutoModelPolicy(
        limb_hinge_preferred=_as_bool(
            m.get("limb_hinge_preferred", default.limb_hinge_preferred),
            "auto_model.limb_hinge_preferred",
        ),
        arm_lateral_ratio_min=_as_float(
            m.get("arm_lateral_ratio_min", default.arm_lateral_ratio_min),
            "auto_model.arm_lateral_ratio_min",
        ),
        arm_height_ratio_min=_as_float(
            m.get("arm_height_ratio_min", default.arm_height_ratio_min),
            "auto_model.arm_height_ratio_min",
        ),
        arm_height_ratio_max=_as_float(
            m.get("arm_height_ratio_max", default.arm_height_ratio_max),
            "auto_model.arm_height_ratio_max",
        ),
        neck_lateral_ratio_max=_as_float(
            m.get("neck_lateral_ratio_max", default.neck_lateral_ratio_max),
            "auto_model.neck_lateral_ratio_max",
        ),
        neck_height_ratio_min=_as_float(
            m.get("neck_height_ratio_min", default.neck_height_ratio_min),
            "auto_model.neck_height_ratio_min",
        ),
    )
    if out.arm_height_ratio_min > out.arm_height_ratio_max:
        raise ValueError("auto_model.arm_height_ratio_min must be <= arm_height_ratio_max")
    return out


def parse_collision_policy(raw: object) -> CollisionPolicy:
    default = default_collision_policy()
    if raw is None:
        return default
    m = _as_map(raw, "collision")
    schedule_obj = m.get("core_rmax_decay_schedule", list(default.core_rmax_decay_schedule))
    if not isinstance(schedule_obj, list) or len(schedule_obj) == 0:
        raise ValueError("collision.core_rmax_decay_schedule must be a non-empty list")
    schedule = tuple(_as_float(x, "collision.core_rmax_decay_schedule[]") for x in schedule_obj)
    if any(x <= 0.0 or x > 1.0 for x in schedule):
        raise ValueError("collision.core_rmax_decay_schedule values must be in (0, 1]")
    return CollisionPolicy(
        preserve_core_first=_as_bool(
            m.get("preserve_core_first", default.preserve_core_first),
            "collision.preserve_core_first",
        ),
        core_rmax_decay_schedule=schedule,
        allow_model_flip_for_core=_as_bool(
            m.get("allow_model_flip_for_core", default.allow_model_flip_for_core),
            "collision.allow_model_flip_for_core",
        ),
    )
