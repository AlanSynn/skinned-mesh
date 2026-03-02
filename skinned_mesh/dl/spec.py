from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BackendKind = Literal["riganything", "unirig", "magicarticulate"]
BackendStatus = Literal["ok", "unavailable", "failed"]


@dataclass(frozen=True)
class RigAnythingConfig:
    enabled: bool
    fallback_if_unavailable: bool
    fallback_joint_count: int
    repo_dir: str
    python_bin: str
    checkpoint_path: str | None
    simplify: bool
    target_face_count: int
    timeout_sec: int


@dataclass(frozen=True)
class UniRigConfig:
    enabled: bool
    fallback_if_unavailable: bool
    fallback_joint_count: int
    repo_dir: str
    python_bin: str
    seed: int
    timeout_sec: int


@dataclass(frozen=True)
class MagicArticulateConfig:
    enabled: bool
    fallback_if_unavailable: bool
    fallback_joint_count: int
    repo_dir: str
    python_bin: str
    pretrained_weights: str | None
    hier_order: bool
    input_pc_num: int
    timeout_sec: int


@dataclass(frozen=True)
class ComparisonPipelineConfig:
    degeneracy_factor: float
    sat_grid_steps: int
    sat_boundary_samples: int
    sat_scale_factor: float
    sat_rmax_rays: int
    target_height_mm: float | None
    height_axis: Literal["x", "y", "z"]
    min_clearance_mm: float
    amin_mm2: float
    friction_bump_radius_mm: float
    resolution_hint_mm: float
    default_model: Literal["ball_socket", "hinge"]
    default_beta_deg: float
    output_format: Literal["obj", "stl", "both", "assembly"]
    csg_backend: Literal["manifold", "none"]
    enable_friction_bumps: bool
    enable_range_geometry: bool
    close_boundaries: bool


@dataclass(frozen=True)
class DLComparisonConfig:
    mesh_path: str
    output_dir: str
    seed: int
    backends: tuple[BackendKind, ...]
    riganything: RigAnythingConfig
    unirig: UniRigConfig
    magicarticulate: MagicArticulateConfig
    pipeline: ComparisonPipelineConfig


@dataclass(frozen=True)
class PredictedSkinArtifact:
    backend: BackendKind
    skin_json_path: str
    raw_prediction_path: str | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class BackendRunResult:
    backend: BackendKind
    status: BackendStatus
    message: str
    skin_json_path: str | None
    raw_prediction_path: str | None
    elapsed_sec: float
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class BackendComparisonMetrics:
    backend: BackendKind
    status: BackendStatus
    transition_count: int | None
    optimized_joint_count: int | None
    excluded_joint_count: int | None
    rejected_transition_count: int | None
    report_path: str | None
    message: str
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class DLComparisonSummary:
    mesh_path: str
    results: tuple[BackendComparisonMetrics, ...]
    markdown_table: str
