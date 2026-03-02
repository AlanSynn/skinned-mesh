from __future__ import annotations

from collections import defaultdict
from typing import Any, cast

import numpy as np

from skinned_mesh.core.domain import FabricationMesh
from skinned_mesh.geometry.mesh_ops import from_trimesh, to_trimesh


def _boundary_directed_edges(mesh: FabricationMesh) -> list[tuple[int, int]]:
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    directed: list[tuple[int, int]] = []
    for i, j, k in mesh.faces:
        tri = ((i, j), (j, k), (k, i))
        directed.extend(tri)
        for a, b in tri:
            key = (a, b) if a < b else (b, a)
            edge_counts[key] += 1

    out: list[tuple[int, int]] = []
    for a, b in directed:
        key = (a, b) if a < b else (b, a)
        if edge_counts[key] == 1:
            out.append((a, b))
    return out


def _extract_loops(edges: list[tuple[int, int]]) -> list[list[int]]:
    outgoing: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        outgoing[a].append(b)

    visited: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for a, b in edges:
        if (a, b) in visited:
            continue
        cur = a
        nxt = b
        loop = [cur]
        while True:
            visited.add((cur, nxt))
            loop.append(nxt)
            cand = [v for v in outgoing.get(nxt, []) if (nxt, v) not in visited]
            if len(cand) == 0:
                break
            cur, nxt = nxt, cand[0]
            if nxt == loop[0]:
                loop.append(nxt)
                break

        if len(loop) >= 4 and loop[0] == loop[-1]:
            loops.append(loop[:-1])
    return loops


def _polygon_normal(points: np.ndarray) -> np.ndarray:
    n = np.zeros(3, dtype=np.float64)
    for i in range(points.shape[0]):
        j = (i + 1) % points.shape[0]
        n += np.cross(points[i], points[j])
    norm = float(np.linalg.norm(n))
    if norm <= 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return n / norm


def _project_2d(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    axis = int(np.argmax(np.abs(normal)))
    if axis == 0:
        return points[:, [1, 2]]
    if axis == 1:
        return points[:, [0, 2]]
    return points[:, [0, 1]]


def _is_convex(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) > 1e-12


def _point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    v0 = c - a
    v1 = b - a
    v2 = p - a
    dot00 = float(np.dot(v0, v0))
    dot01 = float(np.dot(v0, v1))
    dot02 = float(np.dot(v0, v2))
    dot11 = float(np.dot(v1, v1))
    dot12 = float(np.dot(v1, v2))
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) <= 1e-12:
        return False
    inv = 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return (u >= 0.0) and (v >= 0.0) and (u + v <= 1.0)


def _ear_clip(indices: list[int], poly_2d: np.ndarray) -> list[tuple[int, int, int]]:
    remaining = list(indices)
    faces: list[tuple[int, int, int]] = []

    guard = 0
    while len(remaining) > 2 and guard < 10000:
        guard += 1
        found = False
        for pos in range(len(remaining)):
            i_prev = remaining[(pos - 1) % len(remaining)]
            i_cur = remaining[pos]
            i_next = remaining[(pos + 1) % len(remaining)]

            a = poly_2d[i_prev]
            b = poly_2d[i_cur]
            c = poly_2d[i_next]
            if not _is_convex(a, b, c):
                continue

            contains = False
            for idx in remaining:
                if idx in (i_prev, i_cur, i_next):
                    continue
                if _point_in_tri(poly_2d[idx], a, b, c):
                    contains = True
                    break
            if contains:
                continue

            faces.append((i_prev, i_cur, i_next))
            del remaining[pos]
            found = True
            break

        if not found:
            break

    return faces


def _repair_watertight(mesh: FabricationMesh) -> FabricationMesh:
    try:
        import trimesh

        tr = cast(Any, to_trimesh(mesh))
    except (RuntimeError, ImportError):
        return mesh

    # Fan stitching creates explicit caps for arbitrary boundary loops.
    try:
        fan, inserted = trimesh.repair.stitch(  # type: ignore[no-untyped-call]
            tr,
            insert_vertices=True,
        )
    except ValueError:
        # No stitchable loop available for centroid insertion.
        try:
            fan = trimesh.repair.stitch(  # type: ignore[no-untyped-call]
                tr,
                insert_vertices=False,
            )
        except ValueError:
            fan = np.empty((0, 3), dtype=np.int64)
        inserted = np.empty((0, 3), dtype=np.float64)
    if len(inserted) > 0:
        tr.vertices = np.vstack([tr.vertices, inserted])
    if len(fan) > 0:
        tr.faces = np.vstack([tr.faces, fan])

    tr.update_faces(tr.nondegenerate_faces())
    tr.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(tr, multibody=True)  # type: ignore[no-untyped-call]
    trimesh.repair.fix_inversion(tr, multibody=True)

    # Fill remaining simple holes (triangle/quad) if any.
    try:
        tr.fill_holes()
    except Exception:
        pass

    return from_trimesh(tr)


def _is_closed_volume(mesh: FabricationMesh) -> bool:
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return False
    try:
        tr = cast(Any, to_trimesh(mesh))
    except RuntimeError:
        return False
    try:
        return bool(tr.is_watertight) and bool(tr.is_volume)
    except Exception:
        return False


def _convex_hull_volume(mesh: FabricationMesh) -> FabricationMesh | None:
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return None
    try:
        import trimesh

        tr = cast(Any, to_trimesh(mesh))
    except (RuntimeError, ImportError):
        return None

    try:
        hull = tr.convex_hull
    except Exception:
        return None
    if len(hull.faces) == 0 or len(hull.vertices) == 0:
        return None
    try:
        trimesh.repair.fix_normals(hull, multibody=True)  # type: ignore[no-untyped-call]
        trimesh.repair.fix_inversion(hull, multibody=True)
    except Exception:
        pass
    return from_trimesh(hull)


def _split_components(mesh: FabricationMesh) -> tuple[FabricationMesh, ...]:
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return tuple()
    try:
        tr = cast(Any, to_trimesh(mesh))
        comps = tr.split(only_watertight=False)
    except Exception:
        return (mesh,)
    out: list[FabricationMesh] = []
    for comp in comps:
        try:
            fm = from_trimesh(comp)
        except Exception:
            continue
        if len(fm.faces) == 0 or len(fm.vertices) == 0:
            continue
        out.append(fm)
    if len(out) == 0:
        return (mesh,)
    return tuple(out)


def _merge_components(meshes: tuple[FabricationMesh, ...]) -> FabricationMesh:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    offset = 0
    for mesh in meshes:
        vertices.extend(mesh.vertices)
        faces.extend((i + offset, j + offset, k + offset) for i, j, k in mesh.faces)
        offset += len(mesh.vertices)
    return FabricationMesh(vertices=tuple(vertices), faces=tuple(faces))


def ensure_watertight_volume(mesh: FabricationMesh) -> FabricationMesh:
    if len(mesh.faces) == 0:
        return mesh
    components = _split_components(mesh)
    if len(components) <= 1:
        repaired = _repair_watertight(mesh)
        if _is_closed_volume(repaired):
            return repaired
        hull = _convex_hull_volume(repaired)
        if hull is not None and _is_closed_volume(hull):
            return hull
        return repaired

    repaired_parts: list[FabricationMesh] = []
    for comp in components:
        repaired = _repair_watertight(comp)
        if _is_closed_volume(repaired):
            repaired_parts.append(repaired)
            continue
        hull = _convex_hull_volume(repaired)
        if hull is not None and _is_closed_volume(hull):
            repaired_parts.append(hull)
            continue
        repaired_parts.append(repaired)
    return _merge_components(tuple(repaired_parts))


def close_mesh_boundaries(mesh: FabricationMesh) -> FabricationMesh:
    if len(mesh.faces) == 0:
        return mesh

    boundary = _boundary_directed_edges(mesh)
    if len(boundary) == 0:
        return mesh

    loops = _extract_loops(boundary)
    if len(loops) == 0:
        return mesh

    vertices = list(mesh.vertices)
    faces = list(mesh.faces)

    for loop in loops:
        pts3 = np.asarray([vertices[i] for i in loop], dtype=np.float64)
        normal = _polygon_normal(pts3)
        pts2 = _project_2d(pts3, normal)

        signed = 0.0
        for i in range(len(loop)):
            j = (i + 1) % len(loop)
            signed += float(pts2[i, 0] * pts2[j, 1] - pts2[j, 0] * pts2[i, 1])
        if signed < 0.0:
            loop = list(reversed(loop))
            pts2 = np.flipud(pts2)

        local_idx = list(range(len(loop)))
        triangulated = _ear_clip(local_idx, pts2)
        for a, b, c in triangulated:
            faces.append((loop[a], loop[b], loop[c]))

    closed = FabricationMesh(vertices=tuple(vertices), faces=tuple(faces))
    return ensure_watertight_volume(closed)
