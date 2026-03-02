from __future__ import annotations

from glob import glob

from skinned_mesh.adapters.anytop_motion import load_anytop_motion
from skinned_mesh.algorithms.adaptive_scale import (
    solve_scale_factor_for_core_feasibility,
)
from skinned_mesh.algorithms.core_transition_selection import select_core_transitions
from skinned_mesh.algorithms.joint_global_opt import (
    optimize_candidates_continuous,
    refine_selected_continuous,
    select_joints_milp,
)
from skinned_mesh.algorithms.mesh_repair import repair_mesh
from skinned_mesh.algorithms.model_selection import build_model_kind_map
from skinned_mesh.algorithms.normal_inversion import invert_normal_mapping_weighted_ls
from skinned_mesh.algorithms.scale_axis import place_joint_centers_on_scale_axis
from skinned_mesh.algorithms.segmentation import segment_rigid_parts
from skinned_mesh.algorithms.strength_targets import estimate_per_joint_required_area
from skinned_mesh.algorithms.transition_estimation import estimate_oriented_transitions
from skinned_mesh.app.config_schema import PipelineConfig
from skinned_mesh.app.io_loaders import load_input
from skinned_mesh.app.pipeline_finalize import finalize_pipeline_outputs
from skinned_mesh.app.pipeline_joints import (
    RejectedJointCandidate,
    build_alternate_specs,
    optimize_joints,
    resolve_collisions_for_joints,
)
from skinned_mesh.app.pipeline_policies import (
    build_ranges_by_transition,
    count_core_final_joints,
    scale_sat_locations,
    scale_transitions,
)
from skinned_mesh.app.pipeline_utils import (
    mesh_extent,
    pipe_error,
    scale_mesh,
    scale_mesh_to_target_height,
)
from skinned_mesh.core.domain import OptimizedJoint, PipelineArtifacts
from skinned_mesh.core.errors import PipelineError
from skinned_mesh.core.result import Result
from skinned_mesh.geometry import ensure_watertight_volume, split_mesh_by_links


def _resolve_motion_files(glob_pattern: str | None) -> tuple[str, ...]:
    if glob_pattern is None:
        return tuple()
    return tuple(sorted(path for path in glob(glob_pattern) if path.endswith(".npy")))


def run_pipeline(config: PipelineConfig) -> Result[PipelineArtifacts, PipelineError]:
    notes: list[str] = []

    loaded = load_input(config.input_mesh_path, config.input_skin_path)
    if loaded.is_err:
        return Result.err(pipe_error("load", loaded.error.code, loaded.error.message))

    repaired = repair_mesh(loaded.value.mesh)
    if repaired.is_err:
        return Result.err(pipe_error("mesh_repair", repaired.error.code, repaired.error.message))

    scaled_out = scale_mesh_to_target_height(
        repaired.value,
        target_height_mm=config.target_height_mm,
        height_axis=config.height_axis,
    )
    if scaled_out.is_err:
        return Result.err(scaled_out.error)
    scaled_mesh, initial_scale_factor = scaled_out.value
    if abs(initial_scale_factor - 1.0) > 1e-9:
        notes.append(
            f"Input mesh scaled by factor {initial_scale_factor:.6f} to target "
            f"{config.target_height_mm:.3f} mm along {config.height_axis}-axis."
        )

    normal_inv = invert_normal_mapping_weighted_ls(
        scaled_mesh,
        normal_map_path=config.normal_map_path,
    )
    if normal_inv.is_err:
        return Result.err(pipe_error("normal_inversion", "normal.error", str(normal_inv.error)))
    fab_mesh, normal_info = normal_inv.value
    if not normal_info.applied:
        notes.append("Normal-map inversion not applied (optional stage).")

    segmentation = segment_rigid_parts(fab_mesh, loaded.value.skin)
    if segmentation.is_err:
        return Result.err(
            pipe_error(
                "segmentation",
                segmentation.error.code,
                segmentation.error.message,
            )
        )

    transitions_out = estimate_oriented_transitions(
        mesh=fab_mesh,
        skin=loaded.value.skin,
        seg=segmentation.value,
        links=loaded.value.links,
        degeneracy_factor=config.degeneracy_factor,
        seed=config.seed,
        allow_non_adjacent_links=(config.optimizer.mode == "paper_baseline"),
    )
    if transitions_out.is_err:
        return Result.err(
            pipe_error(
                "transition_estimation",
                transitions_out.error.code,
                transitions_out.error.message,
            )
        )
    transitions = transitions_out.value.transitions
    if len(transitions) == 0:
        return Result.err(
            pipe_error(
                "transition_estimation",
                "transition.none",
                "No valid transitions found",
            )
        )

    locations_out = place_joint_centers_on_scale_axis(
        mesh=fab_mesh,
        transitions=transitions,
        sat_cfg=config.sat,
    )
    if locations_out.is_err:
        return Result.err(
            pipe_error(
                "scale_axis",
                locations_out.error.code,
                locations_out.error.message,
            )
        )
    sat_locations = locations_out.value

    core = select_core_transitions(
        transitions=transitions,
        sat_locations=sat_locations,
        mesh=fab_mesh,
        axis_height=config.height_axis,
        policy=config.auto_model,
        arm_per_side=config.adaptive_scale.require_arm_per_side,
    )
    if (
        config.adaptive_scale.enabled
        and config.adaptive_scale.hard_fail_if_unsatisfied
        and (
            len(core.arm_left_ids) < config.adaptive_scale.require_arm_per_side
            or len(core.arm_right_ids) < config.adaptive_scale.require_arm_per_side
        )
    ):
        return Result.err(
            pipe_error(
                "core_select",
                "scale.core_candidate_missing",
                "Could not find enough arm core transitions from SAT/transitions",
            )
        )

    model_kinds = build_model_kind_map(
        transitions=transitions,
        core=core,
        defaults=config.defaults,
        overrides=config.overrides,
        policy=config.auto_model,
    )
    ranges_by_transition = build_ranges_by_transition(
        transitions=transitions,
        model_kinds=model_kinds,
        defaults=config.defaults,
        overrides=config.overrides,
    )

    base_height = mesh_extent(fab_mesh, config.height_axis)
    solve = solve_scale_factor_for_core_feasibility(
        base_height_mm=base_height,
        policy=config.adaptive_scale,
        am=config.am_profile,
        locations=sat_locations,
        ranges_by_transition=ranges_by_transition,
        core=core,
    )
    if solve.is_err:
        return Result.err(pipe_error("adaptive_scale", solve.error.code, solve.error.message))

    adaptive_factor = solve.value.scale_factor
    if abs(adaptive_factor - 1.0) > 1e-9:
        notes.append(
            f"Adaptive scale applied with factor {adaptive_factor:.6f} "
            f"(cap={config.adaptive_scale.max_height_mm:.3f}mm)."
        )
        scaled_mesh = scale_mesh(scaled_mesh, adaptive_factor)
        fab_mesh = scale_mesh(fab_mesh, adaptive_factor)
        transitions = scale_transitions(transitions, adaptive_factor)
        sat_locations = scale_sat_locations(sat_locations, adaptive_factor)

    optimized: tuple[OptimizedJoint, ...] = tuple()
    optimized_after_sat: tuple[OptimizedJoint, ...] = tuple()
    rejected_optimize: tuple[RejectedJointCandidate, ...]
    rejected_global_opt: tuple[RejectedJointCandidate, ...] = tuple()
    global_opt_diagnostics: dict[str, object] | None = None
    if config.optimizer.mode == "global_opt":
        if config.motion.source != "anytop":
            return Result.err(
                pipe_error(
                    "motion_source",
                    "motion.anytop_required",
                    "optimizer.mode=global_opt requires motion.source=anytop",
                )
            )
        if config.motion.anytop_cond_path is None:
            return Result.err(
                pipe_error(
                    "motion_source",
                    "motion.cond_missing",
                    "motion.anytop_cond_path is required when motion.source=anytop",
                )
            )
        if config.motion.anytop_object_type is None:
            return Result.err(
                pipe_error(
                    "motion_source",
                    "motion.object_type_required",
                    "motion.anytop_object_type is required when motion.source=anytop",
                )
            )
        motion_files = _resolve_motion_files(config.motion.anytop_motion_glob)
        if len(motion_files) == 0:
            return Result.err(
                pipe_error(
                    "motion_source",
                    "motion.files_empty",
                    "No .npy files matched motion.anytop_motion_glob",
                )
            )
        loaded_motion = load_anytop_motion(
            cond_path=config.motion.anytop_cond_path,
            motion_files=motion_files,
            object_type=config.motion.anytop_object_type,
            fps=config.motion.anytop_fps,
        )
        if loaded_motion.is_err:
            return Result.err(
                pipe_error("motion_source", loaded_motion.error.code, loaded_motion.error.message)
            )
        motion = loaded_motion.value
        notes.append(
            f"AnyTop motion loaded: {len(motion_files)} files, "
            f"{motion.positions_xyz.shape[0]} frames."
        )

        strength = estimate_per_joint_required_area(
            transitions=transitions,
            sat_locations=sat_locations,
            motion=motion,
            material=config.material,
            global_amin_mm2=config.am_profile.amin_mm2,
        )
        if strength.is_err:
            return Result.err(
                pipe_error(
                    "strength_targets",
                    strength.error.code,
                    strength.error.message,
                )
            )

        continuous = optimize_candidates_continuous(
            locations=sat_locations,
            ranges_by_transition=ranges_by_transition,
            required_area_mm2=strength.value.required_area_mm2,
            am=config.am_profile,
        )
        if continuous.is_err:
            return Result.err(
                pipe_error("joint_optimize", continuous.error.code, continuous.error.message)
            )
        optimized = continuous.value.candidates
        optimized_after_sat = optimized
        rejected_optimize = tuple(
            RejectedJointCandidate(
                transition_id=item.transition_id,
                reason_code=item.reason_code,
                message=item.message,
                min_critical_area=item.min_critical_area,
            )
            for item in continuous.value.rejected
        )
        if len(optimized) == 0:
            return Result.err(
                pipe_error(
                    "joint_optimize",
                    "joint.none",
                    "No feasible joints after continuous optimization",
                )
            )

        selected = select_joints_milp(
            candidates=optimized,
            evidence=strength.value.evidence_by_transition,
            am=config.am_profile,
            collision_margin_mm=config.optimizer.collision_margin_mm,
            policy=config.optimizer,
        )
        if selected.is_err:
            return Result.err(
                pipe_error("global_opt", selected.error.code, selected.error.message)
            )
        selected_ids = set(selected.value.selected_transition_ids)
        optimized = tuple(j for j in optimized if j.transition_id in selected_ids)
        rejected_global_opt = tuple(
            RejectedJointCandidate(
                transition_id=tid,
                reason_code="global.milp_dropped",
                message="Dropped by global MILP selection objective/constraints.",
                min_critical_area=None,
            )
            for tid in selected.value.dropped_transition_ids
        )
        if len(optimized) == 0:
            return Result.err(
                pipe_error("global_opt", "global.none_selected", "Global MILP selected zero joints")
            )
        refined = refine_selected_continuous(
            selected=optimized,
            required_area_mm2=strength.value.required_area_mm2,
            am=config.am_profile,
            max_iter=config.optimizer.refine_max_iter,
        )
        if refined.is_err:
            return Result.err(
                pipe_error("global_refine", refined.error.code, refined.error.message)
            )
        optimized = refined.value
        if config.optimizer.refine_max_iter > 0:
            notes.append(
                "Global refine stage is conservative pass-through "
                "(selected centers preserved)."
            )
        notes.append(
            "Global optimization selected "
            f"{len(optimized)} / {len(continuous.value.candidates)} candidates."
        )
        global_opt_diagnostics = {
            "mode": config.optimizer.mode,
            "objective_priority": config.optimizer.objective_priority,
            "solver": config.optimizer.solver,
            "selected_transition_ids": selected.value.selected_transition_ids,
            "dropped_transition_ids": selected.value.dropped_transition_ids,
            "objective_value": selected.value.objective_value,
            "status": selected.value.status,
            "required_area_mm2": strength.value.required_area_mm2,
            "evidence": [item.__dict__ for item in strength.value.evidence_by_transition.values()],
            "refine_max_iter": config.optimizer.refine_max_iter,
            "refine_applied": False,
        }
    else:
        optimize_summary = optimize_joints(
            sat_locations=sat_locations,
            ranges_by_transition=ranges_by_transition,
            am=config.am_profile,
        )
        optimized = optimize_summary.optimized
        optimized_after_sat = optimized
        rejected_optimize = optimize_summary.rejected
        notes.extend(optimize_summary.notes)
        if len(optimized) == 0:
            return Result.err(
                pipe_error(
                    "joint_optimize",
                    "joint.none",
                    "No feasible joints after optimization",
                )
            )

    alternate_specs_by_transition = build_alternate_specs(
        model_kinds=model_kinds,
        defaults=config.defaults,
        overrides=config.overrides,
    )
    resolved = resolve_collisions_for_joints(
        optimized=optimized,
        ranges_by_transition=ranges_by_transition,
        core=core,
        collision=config.collision,
        am=config.am_profile,
        alternate_specs_by_transition=alternate_specs_by_transition,
    )
    if resolved.is_err:
        return Result.err(resolved.error)
    resolved_output = resolved.value
    final_joints = resolved_output.joints
    final_counts = count_core_final_joints(core, {j.transition_id for j in final_joints})
    if (
        config.adaptive_scale.enabled
        and config.adaptive_scale.hard_fail_if_unsatisfied
        and (
            final_counts.left < config.adaptive_scale.require_arm_per_side
            or final_counts.right < config.adaptive_scale.require_arm_per_side
            or (config.adaptive_scale.require_neck_joint and final_counts.neck == 0)
        )
    ):
        return Result.err(
            pipe_error(
                "core_gate",
                "joint.target_not_met",
                (
                    "Core joint target not met after collision resolution "
                    f"(left={final_counts.left}, "
                    f"right={final_counts.right}, neck={final_counts.neck})"
                ),
            )
        )

    part_meshes = split_mesh_by_links(
        mesh=fab_mesh,
        seg=segmentation.value,
        link_names=loaded.value.skin.link_names,
    )
    part_meshes = {k: ensure_watertight_volume(v) for k, v in part_meshes.items()}

    return finalize_pipeline_outputs(
        config=config,
        scaled_mesh=scaled_mesh,
        fab_mesh=fab_mesh,
        pre_csg_parts=part_meshes,
        sat_locations=sat_locations,
        optimized_after_sat=optimized_after_sat,
        optimized_pre_collision=optimized,
        final_joints=final_joints,
        transitions=transitions,
        ranges_by_transition=ranges_by_transition,
        model_kinds=model_kinds,
        core=core,
        adaptive_factor=adaptive_factor,
        base_status=solve.value.base_status,
        chosen_status=solve.value.chosen_status,
        final_counts=final_counts,
        loaded=loaded.value,
        rejected_transition_count=transitions_out.value.rejected_count,
        rejected_optimize=rejected_optimize,
        rejected_global_opt=rejected_global_opt,
        notes=tuple(notes),
        collision_report=resolved_output.report,
        global_opt_diagnostics=global_opt_diagnostics,
    )
