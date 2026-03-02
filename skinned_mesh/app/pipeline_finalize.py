from __future__ import annotations

from skinned_mesh.algorithms.adaptive_scale import CoreSatisfaction
from skinned_mesh.algorithms.joint_hulls import build_joint_hull
from skinned_mesh.app.config_schema import PipelineConfig
from skinned_mesh.app.io_writers import write_outputs, write_stage_artifacts
from skinned_mesh.app.pipeline_joints import RejectedJointCandidate, build_joint_geometry_bundles
from skinned_mesh.app.pipeline_policies import CoreDiagnostics, CoreJointCount
from skinned_mesh.app.pipeline_utils import core_count, pipe_error
from skinned_mesh.app.stage_diagnostics import build_stage_diagnostics
from skinned_mesh.app.visualize_debug import write_debug_summary
from skinned_mesh.core.domain import (
    CollisionResolutionReport,
    CoreTransitionSet,
    FabricationMesh,
    JointModelKind,
    JointRangeSpec,
    MeshInputData,
    OptimizedJoint,
    OrientedJointLocation,
    PipelineArtifacts,
    PipelineReport,
    Transition,
)
from skinned_mesh.core.errors import PipelineError
from skinned_mesh.core.result import Result
from skinned_mesh.geometry import close_mesh_boundaries, merge_part_meshes
from skinned_mesh.geometry.csg import build_boolean_backend, carve_parts_with_joints


def finalize_pipeline_outputs(
    config: PipelineConfig,
    scaled_mesh: FabricationMesh,
    fab_mesh: FabricationMesh,
    pre_csg_parts: dict[str, FabricationMesh],
    sat_locations: tuple[OrientedJointLocation, ...],
    optimized_after_sat: tuple[OptimizedJoint, ...],
    optimized_pre_collision: tuple[OptimizedJoint, ...],
    final_joints: tuple[OptimizedJoint, ...],
    transitions: tuple[Transition, ...],
    ranges_by_transition: dict[str, JointRangeSpec],
    model_kinds: dict[str, JointModelKind],
    core: CoreTransitionSet,
    adaptive_factor: float,
    base_status: CoreSatisfaction,
    chosen_status: CoreSatisfaction,
    final_counts: CoreJointCount,
    loaded: MeshInputData,
    rejected_transition_count: int,
    rejected_optimize: tuple[RejectedJointCandidate, ...],
    rejected_global_opt: tuple[RejectedJointCandidate, ...],
    notes: tuple[str, ...],
    collision_report: CollisionResolutionReport,
    global_opt_diagnostics: object | None = None,
) -> Result[PipelineArtifacts, PipelineError]:
    stage_diagnostics = build_stage_diagnostics(
        transitions=transitions,
        sat_locations=sat_locations,
        optimized_after_sat=optimized_after_sat,
        optimized_pre_collision=optimized_pre_collision,
        final_joints=final_joints,
        rejected_transition_count=rejected_transition_count,
        rejected_optimize=rejected_optimize,
        rejected_global_opt=rejected_global_opt,
    )
    write_stage_artifacts(
        output_dir=config.output_dir,
        scaled_mesh=scaled_mesh,
        fabrication_mesh=fab_mesh,
        pre_csg_parts=pre_csg_parts,
        sat_locations=sat_locations,
        optimized_pre_collision=optimized_pre_collision,
        skin=loaded.skin,
        links=loaded.links,
        height_axis=config.height_axis,
        core_diagnostics=CoreDiagnostics(
            arm_left_ids=core.arm_left_ids,
            arm_right_ids=core.arm_right_ids,
            neck_id=core.neck_id,
            model_kinds=model_kinds,
            scale_factor=adaptive_factor,
            base_counts=core_count(base_status),
            scaled_counts=core_count(chosen_status),
            final_counts=final_counts,
        ),
        stage_diagnostics=stage_diagnostics,
        global_opt_diagnostics=global_opt_diagnostics,
    )

    transition_by_id = {t.transition_id: t for t in transitions}
    joint_geo = build_joint_geometry_bundles(
        final_joints=final_joints,
        transition_by_id=transition_by_id,
        ranges_by_transition=ranges_by_transition,
        am=config.am_profile,
        enable_friction_bumps=config.enable_friction_bumps,
        enable_range_geometry=config.enable_range_geometry,
    )
    if joint_geo.is_err:
        return Result.err(joint_geo.error)

    backend = build_boolean_backend(config.csg_backend)
    csg_out = carve_parts_with_joints(pre_csg_parts, joint_geo.value, backend)
    if csg_out.is_err:
        return Result.err(pipe_error("csg", csg_out.error.code, csg_out.error.message))
    post_parts = csg_out.value
    if config.close_boundaries:
        post_parts = {k: close_mesh_boundaries(v) for k, v in post_parts.items()}
    merged = merge_part_meshes(post_parts)

    report = PipelineReport(
        transition_count=len(transitions),
        optimized_joint_count=len(final_joints),
        excluded_joint_count=len(collision_report.excluded_transition_ids),
        rejected_transition_count=rejected_transition_count,
        collision_report=collision_report,
        notes=notes,
    )
    hulls = tuple(build_joint_hull(j, config.am_profile) for j in final_joints)
    artifacts = write_outputs(
        output_dir=config.output_dir,
        mesh_vertices=merged.vertices,
        mesh_faces=merged.faces,
        transitions=transitions,
        joints=final_joints,
        hulls=hulls,
        report=report,
        output_format=config.output_format,
        part_meshes=post_parts,
    )
    write_debug_summary(
        path=f"{config.output_dir}/debug_summary.md",
        transitions=transitions,
        joints=final_joints,
    )
    return Result.ok(artifacts)
