from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Vector3 = tuple[float, float, float]
Face3 = tuple[int, int, int]

JointModelKind = Literal["ball_socket", "hinge"]


@dataclass(frozen=True)
class FabricationMesh:
    vertices: tuple[Vector3, ...]
    faces: tuple[Face3, ...]

    def bounds(self) -> tuple[Vector3, Vector3]:
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        zs = [v[2] for v in self.vertices]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


@dataclass(frozen=True)
class LinkNode:
    name: str
    parent: str | None


@dataclass(frozen=True)
class LinkTree:
    links: tuple[LinkNode, ...]

    def parent_map(self) -> dict[str, str | None]:
        return {link.name: link.parent for link in self.links}

    def depth_map(self) -> dict[str, int]:
        parents = self.parent_map()
        depths: dict[str, int] = {}

        def depth(name: str) -> int:
            if name in depths:
                return depths[name]
            parent = parents[name]
            if parent is None:
                depths[name] = 0
                return 0
            d = 1 + depth(parent)
            depths[name] = d
            return d

        for link in self.links:
            depth(link.name)
        return depths

    def is_valid(self) -> bool:
        names = {node.name for node in self.links}
        roots = [node.name for node in self.links if node.parent is None]
        if len(roots) != 1:
            return False
        for node in self.links:
            if node.parent is not None and node.parent not in names:
                return False
        depths = self.depth_map()
        return len(depths) == len(self.links)


@dataclass(frozen=True)
class SkinWeights:
    link_names: tuple[str, ...]
    weights: tuple[tuple[float, ...], ...]

    def validate(self, vertex_count: int) -> bool:
        if len(self.weights) != vertex_count:
            return False
        link_len = len(self.link_names)
        if link_len == 0:
            return False
        for row in self.weights:
            if len(row) != link_len:
                return False
            if any(w < 0.0 for w in row):
                return False
        return True


@dataclass(frozen=True)
class RigidSegmentation:
    dominant_link_index: tuple[int, ...]
    transition_edges: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Transition:
    transition_id: str
    root_side_link: str
    leaf_side_link: str
    center: Vector3
    normal: Vector3
    eigenvalues: tuple[float, float, float]
    points: tuple[Vector3, ...]


@dataclass(frozen=True)
class OrientedJointLocation:
    transition_id: str
    center: Vector3
    normal: Vector3
    rmax: float


@dataclass(frozen=True)
class BallSocketRange:
    constant_beta_deg: float | None
    phi_a_deg: float | None
    phi_b_deg: float | None


@dataclass(frozen=True)
class HingeRange:
    forward_deg: float
    backward_deg: float
    frame_angle_deg: float


@dataclass(frozen=True)
class JointRangeSpec:
    kind: JointModelKind
    ball_range: BallSocketRange | None
    hinge_range: HingeRange | None


@dataclass(frozen=True)
class JointDefaults:
    default_model: JointModelKind
    default_beta_deg: float


@dataclass(frozen=True)
class AdaptiveScalePolicy:
    enabled: bool
    max_height_mm: float
    require_arm_per_side: int
    require_neck_joint: bool
    hard_fail_if_unsatisfied: bool


@dataclass(frozen=True)
class AutoModelPolicy:
    limb_hinge_preferred: bool
    arm_lateral_ratio_min: float
    arm_height_ratio_min: float
    arm_height_ratio_max: float
    neck_lateral_ratio_max: float
    neck_height_ratio_min: float


@dataclass(frozen=True)
class CollisionPolicy:
    preserve_core_first: bool
    core_rmax_decay_schedule: tuple[float, ...]
    allow_model_flip_for_core: bool


@dataclass(frozen=True)
class CoreTransitionSet:
    arm_left_ids: tuple[str, ...]
    arm_right_ids: tuple[str, ...]
    neck_id: str | None

    def protected_transition_ids(self) -> tuple[str, ...]:
        out: list[str] = []
        out.extend(self.arm_left_ids)
        out.extend(self.arm_right_ids)
        if self.neck_id is not None:
            out.append(self.neck_id)
        return tuple(out)


@dataclass(frozen=True)
class AMProfile:
    min_clearance_mm: float
    amin_mm2: float
    friction_bump_radius_mm: float
    resolution_hint_mm: float


@dataclass(frozen=True)
class BallSocketParameters:
    r: float
    h: float


@dataclass(frozen=True)
class HingeParameters:
    R: float
    r: float
    b: float


@dataclass(frozen=True)
class OptimizedJoint:
    transition_id: str
    model_kind: JointModelKind
    center: Vector3
    normal: Vector3
    rmax: float
    min_critical_area: float
    critical_areas: tuple[float, float, float]
    parameters_ball: BallSocketParameters | None
    parameters_hinge: HingeParameters | None
    feasible: bool


@dataclass(frozen=True)
class JointHull:
    transition_id: str
    center: Vector3
    bounding_radius: float
    model_kind: JointModelKind
    bump_centers: tuple[Vector3, ...]


@dataclass(frozen=True)
class JointOverride:
    transition_id: str
    model_kind: JointModelKind | None
    hinge_range: HingeRange | None
    ball_range: BallSocketRange | None


@dataclass(frozen=True)
class JointOverrideSet:
    overrides: tuple[JointOverride, ...]

    def by_transition(self) -> dict[str, JointOverride]:
        return {o.transition_id: o for o in self.overrides}


@dataclass(frozen=True)
class PipelineArtifacts:
    output_mesh_path: str
    report_path: str
    transitions_path: str
    joints_path: str
    output_format: str = "obj"
    assembly_manifest_path: str | None = None
    part_mesh_paths: tuple[str, ...] = tuple()


@dataclass(frozen=True)
class MeshInputData:
    mesh: FabricationMesh
    skin: SkinWeights
    links: LinkTree


@dataclass(frozen=True)
class CollisionEvent:
    step: int
    action: Literal["reduce", "split", "exclude", "done"]
    group_members: tuple[str, ...]
    target_transition_id: str | None


@dataclass(frozen=True)
class CollisionResolutionReport:
    events: tuple[CollisionEvent, ...]
    excluded_transition_ids: tuple[str, ...]


@dataclass(frozen=True)
class PipelineReport:
    transition_count: int
    optimized_joint_count: int
    excluded_joint_count: int
    rejected_transition_count: int
    collision_report: CollisionResolutionReport
    notes: tuple[str, ...]


@dataclass(frozen=True)
class JointGeometryBundle:
    transition_id: str
    root_side_link: str
    leaf_side_link: str
    pin_mesh: FabricationMesh
    socket_subtract_mesh: FabricationMesh
