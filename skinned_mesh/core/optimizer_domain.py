from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

MotionSourceKind = Literal["none", "anytop"]
OptimizationMode = Literal["paper_baseline", "global_opt"]
ObjectivePriority = Literal["collision_first", "strength_first", "coverage_first"]
SolverKind = Literal["scipy_milp"]


@dataclass(frozen=True)
class MotionSourceConfig:
    source: MotionSourceKind
    anytop_cond_path: str | None
    anytop_motion_glob: str | None
    anytop_object_type: str | None
    anytop_fps: float


@dataclass(frozen=True)
class MaterialProfile:
    density_kg_m3: float
    allowable_shear_mpa: float
    safety_factor: float


@dataclass(frozen=True)
class GlobalOptimizerPolicy:
    mode: OptimizationMode
    objective_priority: ObjectivePriority
    solver: SolverKind
    milp_time_limit_sec: float
    refine_max_iter: int
    runtime_budget_min: float
    collision_margin_mm: float


@dataclass(frozen=True)
class MotionTrace:
    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    positions_xyz: NDArray[np.float64]  # shape = (F, J, 3)
    fps: float


@dataclass(frozen=True)
class TransitionEvidence:
    transition_id: str
    motion_energy: float
    torque_proxy_nmm: float
    required_area_mm2: float
    chain_id: str


@dataclass(frozen=True)
class GlobalSelectionResult:
    selected_transition_ids: tuple[str, ...]
    dropped_transition_ids: tuple[str, ...]
    objective_value: float
    status: str
