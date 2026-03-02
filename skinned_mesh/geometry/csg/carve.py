from __future__ import annotations

from skinned_mesh.core.domain import FabricationMesh, JointGeometryBundle
from skinned_mesh.core.errors import CsgError
from skinned_mesh.core.result import Result
from skinned_mesh.geometry.csg.adapter import BooleanBackend


def carve_parts_with_joints(
    part_meshes: dict[str, FabricationMesh],
    joints: tuple[JointGeometryBundle, ...],
    backend: BooleanBackend,
) -> Result[dict[str, FabricationMesh], CsgError]:
    updated = dict(part_meshes)

    for joint in joints:
        root_mesh = updated.get(joint.root_side_link)
        leaf_mesh = updated.get(joint.leaf_side_link)
        if root_mesh is None:
            return Result.err(
                CsgError(
                    code="csg.missing_root_part",
                    message=f"Missing root part mesh for link {joint.root_side_link}",
                )
            )
        if leaf_mesh is None:
            return Result.err(
                CsgError(
                    code="csg.missing_leaf_part",
                    message=f"Missing leaf part mesh for link {joint.leaf_side_link}",
                )
            )
        try:
            carved_root = backend.difference(root_mesh, (joint.socket_subtract_mesh,))
        except Exception as exc:
            return Result.err(
                CsgError(
                    code="csg.backend",
                    message=(
                        "difference failed at "
                        f"{joint.transition_id} ({joint.root_side_link}->{joint.leaf_side_link}) "
                        f"root_faces={len(root_mesh.faces)} "
                        f"sub_faces={len(joint.socket_subtract_mesh.faces)}: {exc}"
                    ),
                )
            )
        try:
            joined_leaf = backend.union((leaf_mesh, joint.pin_mesh))
        except Exception as exc:
            return Result.err(
                CsgError(
                    code="csg.backend",
                    message=(
                        "union failed at "
                        f"{joint.transition_id} ({joint.root_side_link}->{joint.leaf_side_link}) "
                        f"leaf_faces={len(leaf_mesh.faces)} "
                        f"pin_faces={len(joint.pin_mesh.faces)}: {exc}"
                    ),
                )
            )

        updated[joint.root_side_link] = carved_root
        updated[joint.leaf_side_link] = joined_leaf

    return Result.ok(updated)
