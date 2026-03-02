from __future__ import annotations

from collections import Counter

from skinned_mesh.core.domain import FabricationMesh, RigidSegmentation


def _majority_label(labels: tuple[int, int, int]) -> int:
    counts = Counter(labels)
    best_label = labels[0]
    best_count = -1
    for label, count in counts.items():
        if count > best_count:
            best_label = label
            best_count = count
    return best_label


def split_mesh_by_links(
    mesh: FabricationMesh,
    seg: RigidSegmentation,
    link_names: tuple[str, ...],
) -> dict[str, FabricationMesh]:
    faces_by_link_idx: dict[int, list[tuple[int, int, int]]] = {
        idx: [] for idx in range(len(link_names))
    }
    for i, j, k in mesh.faces:
        label = _majority_label(
            (
                seg.dominant_link_index[i],
                seg.dominant_link_index[j],
                seg.dominant_link_index[k],
            )
        )
        faces_by_link_idx[label].append((i, j, k))

    out: dict[str, FabricationMesh] = {}
    for idx, link_name in enumerate(link_names):
        faces = faces_by_link_idx.get(idx, [])
        if len(faces) == 0:
            out[link_name] = FabricationMesh(vertices=tuple(), faces=tuple())
            continue

        used: set[int] = set()
        for i, j, k in faces:
            used.update((i, j, k))
        order = sorted(used)
        remap = {old: new for new, old in enumerate(order)}
        verts = tuple(mesh.vertices[old] for old in order)
        local_faces = tuple((remap[i], remap[j], remap[k]) for i, j, k in faces)
        out[link_name] = FabricationMesh(vertices=verts, faces=local_faces)

    return out
