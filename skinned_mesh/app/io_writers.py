from __future__ import annotations

import json
import shutil
from dataclasses import asdict, is_dataclass
from pathlib import Path

from skinned_mesh.app.io_stl import write_assembly_manifest, write_binary_stl
from skinned_mesh.core.domain import (
    FabricationMesh,
    JointHull,
    LinkTree,
    OptimizedJoint,
    OrientedJointLocation,
    PipelineArtifacts,
    PipelineReport,
    SkinWeights,
    Transition,
)


def _to_jsonable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def write_mesh_obj(
    path: str,
    mesh_vertices: tuple[tuple[float, float, float], ...],
    mesh_faces: tuple[tuple[int, int, int], ...],
) -> None:
    lines: list[str] = []
    for x, y, z in mesh_vertices:
        lines.append(f"v {x:.8f} {y:.8f} {z:.8f}")
    for i, j, k in mesh_faces:
        lines.append(f"f {i + 1} {j + 1} {k + 1}")
    Path(path).write_text("\n".join(lines) + "\n")


def write_json(path: str, payload: object) -> None:
    Path(path).write_text(json.dumps(_to_jsonable(payload), indent=2, sort_keys=True))


def write_outputs(
    output_dir: str,
    mesh_vertices: tuple[tuple[float, float, float], ...],
    mesh_faces: tuple[tuple[int, int, int], ...],
    transitions: tuple[Transition, ...],
    joints: tuple[OptimizedJoint, ...],
    hulls: tuple[JointHull, ...],
    report: PipelineReport,
    output_format: str = "obj",
    part_meshes: dict[str, FabricationMesh] | None = None,
) -> PipelineArtifacts:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    transitions_path = str(out / "transitions.json")
    joints_path = str(out / "joints.json")
    hulls_path = str(out / "joint_hulls.json")
    report_path = str(out / "report.json")

    write_json(transitions_path, transitions)
    write_json(joints_path, joints)
    write_json(hulls_path, hulls)
    write_json(report_path, report)

    mesh_obj = FabricationMesh(vertices=mesh_vertices, faces=mesh_faces)

    mesh_path_obj = str(out / "fabricated_mesh.obj")
    mesh_path_stl = str(out / "fabricated_mesh.stl")
    primary_output = mesh_path_obj

    if output_format in ("obj", "both", "assembly"):
        write_mesh_obj(mesh_path_obj, mesh_vertices, mesh_faces)
        primary_output = mesh_path_obj

    if output_format in ("stl", "both", "assembly"):
        write_binary_stl(mesh_path_stl, mesh_obj)
        if output_format == "stl":
            primary_output = mesh_path_stl

    manifest_path: str | None = None
    part_paths: dict[str, str] = {}
    if part_meshes is not None and len(part_meshes) > 0:
        parts_dir = out / "parts"
        if parts_dir.exists():
            for child in parts_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        parts_dir.mkdir(parents=True, exist_ok=True)
        for link_name, mesh in sorted(part_meshes.items()):
            safe = link_name.replace("/", "_").replace(" ", "_")
            if output_format in ("stl", "both", "assembly"):
                p = parts_dir / f"{safe}.stl"
                write_binary_stl(str(p), mesh)
                part_paths[link_name] = str(p)
            else:
                p = parts_dir / f"{safe}.obj"
                write_mesh_obj(str(p), mesh.vertices, mesh.faces)
                part_paths[link_name] = str(p)

    if output_format == "assembly" or len(part_paths) > 0:
        manifest_path = str(out / "assembly_manifest.json")
        write_assembly_manifest(manifest_path, part_paths, output_format)

    return PipelineArtifacts(
        output_mesh_path=primary_output,
        report_path=report_path,
        transitions_path=transitions_path,
        joints_path=joints_path,
        output_format=output_format,
        assembly_manifest_path=manifest_path,
        part_mesh_paths=tuple(part_paths[k] for k in sorted(part_paths.keys())),
    )


def write_stage_artifacts(
    output_dir: str,
    scaled_mesh: FabricationMesh,
    fabrication_mesh: FabricationMesh,
    pre_csg_parts: dict[str, FabricationMesh],
    sat_locations: tuple[OrientedJointLocation, ...],
    optimized_pre_collision: tuple[OptimizedJoint, ...],
    skin: SkinWeights,
    links: LinkTree,
    height_axis: str,
    core_diagnostics: object | None = None,
    stage_diagnostics: object | None = None,
    global_opt_diagnostics: object | None = None,
) -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    stage_scaled_path = out / "stage_00_scaled_mesh.obj"
    stage_fab_path = out / "stage_01_fabrication_mesh.obj"
    stage_parts_dir = out / "stage_02_parts_pre_csg"
    stage_sat_path = out / "stage_04_sat_locations.json"
    stage_pre_joints_path = out / "stage_05_joints_pre_collision.json"
    skin_used_path = out / "skin_used.json"
    core_diag_path = out / "core_transition_diagnostics.json"
    stage_diag_path = out / "stage_diagnostics.json"
    global_opt_path = out / "global_opt_diagnostics.json"
    manifest_path = out / "stage_manifest.json"

    write_mesh_obj(str(stage_scaled_path), scaled_mesh.vertices, scaled_mesh.faces)
    write_mesh_obj(str(stage_fab_path), fabrication_mesh.vertices, fabrication_mesh.faces)

    if stage_parts_dir.exists():
        for child in stage_parts_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    stage_parts_dir.mkdir(parents=True, exist_ok=True)
    for link_name, mesh in sorted(pre_csg_parts.items()):
        safe = link_name.replace("/", "_").replace(" ", "_")
        p = stage_parts_dir / f"{safe}.obj"
        write_mesh_obj(str(p), mesh.vertices, mesh.faces)

    write_json(str(stage_sat_path), sat_locations)
    write_json(str(stage_pre_joints_path), optimized_pre_collision)
    write_json(
        str(skin_used_path),
        {
            "links": skin.link_names,
            "weights": skin.weights,
            "parents": links.parent_map(),
        },
    )
    if core_diagnostics is not None:
        write_json(str(core_diag_path), core_diagnostics)
    if stage_diagnostics is not None:
        write_json(str(stage_diag_path), stage_diagnostics)
    if global_opt_diagnostics is not None:
        write_json(str(global_opt_path), global_opt_diagnostics)

    stages = [
        {
            "id": "stage_00_scaled_mesh",
            "label": "Scaled Input Mesh",
            "path": str(stage_scaled_path),
        },
        {
            "id": "stage_01_fabrication_mesh",
            "label": "Fabrication Mesh",
            "path": str(stage_fab_path),
        },
        {
            "id": "stage_02_parts_pre_csg",
            "label": "Pre-CSG Segmented Parts",
            "path": str(stage_parts_dir),
        },
        {
            "id": "stage_03_transitions",
            "label": "Oriented Transitions",
            "path": str(out / "transitions.json"),
        },
        {
            "id": "stage_04_sat_locations",
            "label": "SAT Joint Centers",
            "path": str(stage_sat_path),
        },
        {
            "id": "stage_05_joints_pre_collision",
            "label": "Optimized Joints (Pre-Collision)",
            "path": str(stage_pre_joints_path),
        },
        {
            "id": "stage_06_final_joints",
            "label": "Final Joints (Post-Collision)",
            "path": str(out / "joints.json"),
        },
        {
            "id": "skin_used",
            "label": "Skin Used By Pipeline",
            "path": str(skin_used_path),
        },
    ]
    if core_diagnostics is not None:
        stages.append(
            {
                "id": "stage_07_core_diagnostics",
                "label": "Core Transition Diagnostics",
                "path": str(core_diag_path),
            }
        )
    if stage_diagnostics is not None:
        stages.append(
            {
                "id": "stage_08_stage_diagnostics",
                "label": "Stage Diagnostics",
                "path": str(stage_diag_path),
            }
        )
    if global_opt_diagnostics is not None:
        stages.append(
            {
                "id": "stage_09_global_opt_diagnostics",
                "label": "Global Optimization Diagnostics",
                "path": str(global_opt_path),
            }
        )
    write_json(
        str(manifest_path),
        {
            "stages": stages,
            "height_axis": height_axis,
            "counts": {
                "pre_csg_parts": len(pre_csg_parts),
                "sat_locations": len(sat_locations),
                "optimized_pre_collision": len(optimized_pre_collision),
                "skin_links": len(skin.link_names),
                "skin_vertices": len(skin.weights),
                "has_stage_diagnostics": stage_diagnostics is not None,
                "has_global_opt_diagnostics": global_opt_diagnostics is not None,
            },
        },
    )

    return str(manifest_path)
