from __future__ import annotations

from typing import cast

from skinned_mesh.core.optimizer_domain import (
    GlobalOptimizerPolicy,
    MaterialProfile,
    MotionSourceConfig,
    MotionSourceKind,
    ObjectivePriority,
    OptimizationMode,
    SolverKind,
)


def default_motion_source_config() -> MotionSourceConfig:
    return MotionSourceConfig(
        source="none",
        anytop_cond_path=None,
        anytop_motion_glob=None,
        anytop_object_type=None,
        anytop_fps=20.0,
    )


def default_material_profile() -> MaterialProfile:
    return MaterialProfile(
        density_kg_m3=1240.0,
        allowable_shear_mpa=18.0,
        safety_factor=1.8,
    )


def default_global_optimizer_policy() -> GlobalOptimizerPolicy:
    return GlobalOptimizerPolicy(
        mode="global_opt",
        objective_priority="collision_first",
        solver="scipy_milp",
        milp_time_limit_sec=120.0,
        refine_max_iter=80,
        runtime_budget_min=10.0,
        collision_margin_mm=0.15,
    )


def _as_map(value: object, key: str) -> dict[str, object]:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    raise ValueError(f"{key} must be a map")


def _as_str(value: object, key: str) -> str:
    if isinstance(value, str) and value != "":
        return value
    raise ValueError(f"{key} must be a non-empty string")


def _as_float(value: object, key: str) -> float:
    if isinstance(value, int | float):
        return float(value)
    raise ValueError(f"{key} must be numeric")


def _as_int(value: object, key: str) -> int:
    if isinstance(value, int):
        return int(value)
    raise ValueError(f"{key} must be int")


def _as_motion_source(value: object, key: str) -> MotionSourceKind:
    out = _as_str(value, key)
    if out not in ("none", "anytop"):
        raise ValueError(f"{key} must be one of: none, anytop")
    return cast(MotionSourceKind, out)


def _as_opt_mode(value: object, key: str) -> OptimizationMode:
    out = _as_str(value, key)
    if out not in ("paper_baseline", "global_opt"):
        raise ValueError(f"{key} must be one of: paper_baseline, global_opt")
    return cast(OptimizationMode, out)


def _as_objective(value: object, key: str) -> ObjectivePriority:
    out = _as_str(value, key)
    if out not in ("collision_first", "strength_first", "coverage_first"):
        raise ValueError(
            f"{key} must be one of: collision_first, strength_first, coverage_first"
        )
    return cast(ObjectivePriority, out)


def _as_solver(value: object, key: str) -> SolverKind:
    out = _as_str(value, key)
    if out != "scipy_milp":
        raise ValueError(f"{key} must be scipy_milp")
    return cast(SolverKind, out)


def parse_motion_source_config(raw: object) -> MotionSourceConfig:
    default = default_motion_source_config()
    if raw is None:
        return default
    m = _as_map(raw, "motion")
    source = _as_motion_source(m.get("source", default.source), "motion.source")
    fps = _as_float(m.get("anytop_fps", default.anytop_fps), "motion.anytop_fps")
    if fps <= 0.0:
        raise ValueError("motion.anytop_fps must be positive")
    cond_path = m.get("anytop_cond_path")
    glob_pat = m.get("anytop_motion_glob")
    object_type = m.get("anytop_object_type")
    cond_path_out = (
        None
        if cond_path is None
        else _as_str(cond_path, "motion.anytop_cond_path")
    )
    glob_pat_out = (
        None
        if glob_pat is None
        else _as_str(glob_pat, "motion.anytop_motion_glob")
    )
    object_type_out = (
        None
        if object_type is None
        else _as_str(object_type, "motion.anytop_object_type")
    )
    if source == "anytop":
        if cond_path_out is None:
            raise ValueError("motion.anytop_cond_path is required when motion.source=anytop")
        if glob_pat_out is None:
            raise ValueError("motion.anytop_motion_glob is required when motion.source=anytop")
        if object_type_out is None:
            raise ValueError("motion.anytop_object_type is required when motion.source=anytop")
    return MotionSourceConfig(
        source=source,
        anytop_cond_path=cond_path_out,
        anytop_motion_glob=glob_pat_out,
        anytop_object_type=object_type_out,
        anytop_fps=fps,
    )


def parse_material_profile(raw: object) -> MaterialProfile:
    default = default_material_profile()
    if raw is None:
        return default
    m = _as_map(raw, "material")
    out = MaterialProfile(
        density_kg_m3=_as_float(
            m.get("density_kg_m3", default.density_kg_m3),
            "material.density_kg_m3",
        ),
        allowable_shear_mpa=_as_float(
            m.get("allowable_shear_mpa", default.allowable_shear_mpa),
            "material.allowable_shear_mpa",
        ),
        safety_factor=_as_float(
            m.get("safety_factor", default.safety_factor),
            "material.safety_factor",
        ),
    )
    if out.density_kg_m3 <= 0.0:
        raise ValueError("material.density_kg_m3 must be positive")
    if out.allowable_shear_mpa <= 0.0:
        raise ValueError("material.allowable_shear_mpa must be positive")
    if out.safety_factor < 1.0:
        raise ValueError("material.safety_factor must be >= 1.0")
    return out


def parse_global_optimizer_policy(raw: object) -> GlobalOptimizerPolicy:
    default = default_global_optimizer_policy()
    if raw is None:
        return default
    m = _as_map(raw, "optimizer")
    out = GlobalOptimizerPolicy(
        mode=_as_opt_mode(m.get("mode", default.mode), "optimizer.mode"),
        objective_priority=_as_objective(
            m.get("objective_priority", default.objective_priority),
            "optimizer.objective_priority",
        ),
        solver=_as_solver(m.get("solver", default.solver), "optimizer.solver"),
        milp_time_limit_sec=_as_float(
            m.get("milp_time_limit_sec", default.milp_time_limit_sec),
            "optimizer.milp_time_limit_sec",
        ),
        refine_max_iter=_as_int(
            m.get("refine_max_iter", default.refine_max_iter),
            "optimizer.refine_max_iter",
        ),
        runtime_budget_min=_as_float(
            m.get("runtime_budget_min", default.runtime_budget_min),
            "optimizer.runtime_budget_min",
        ),
        collision_margin_mm=_as_float(
            m.get("collision_margin_mm", default.collision_margin_mm),
            "optimizer.collision_margin_mm",
        ),
    )
    if out.milp_time_limit_sec <= 0.0:
        raise ValueError("optimizer.milp_time_limit_sec must be positive")
    if out.refine_max_iter < 0:
        raise ValueError("optimizer.refine_max_iter must be >= 0")
    if out.runtime_budget_min <= 0.0:
        raise ValueError("optimizer.runtime_budget_min must be positive")
    if out.collision_margin_mm < 0.0:
        raise ValueError("optimizer.collision_margin_mm must be >= 0")
    return out
