from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from skinned_mesh.core.domain import FabricationMesh
from skinned_mesh.geometry.mesh_ops import compact_mesh, from_trimesh, merge_meshes, to_trimesh

CsgBackendKind = Literal["manifold", "none"]


class BooleanBackend(Protocol):
    def union(self, meshes: tuple[FabricationMesh, ...]) -> FabricationMesh: ...

    def difference(
        self,
        base: FabricationMesh,
        subtractors: tuple[FabricationMesh, ...],
    ) -> FabricationMesh: ...


@dataclass(frozen=True)
class NoopBooleanBackend:
    def union(self, meshes: tuple[FabricationMesh, ...]) -> FabricationMesh:
        return compact_mesh(merge_meshes(meshes))

    def difference(
        self,
        base: FabricationMesh,
        subtractors: tuple[FabricationMesh, ...],
    ) -> FabricationMesh:
        if len(subtractors) == 0:
            return base
        # Explicit fallback: keep base unchanged when no CSG backend is requested.
        return base


@dataclass(frozen=True)
class TrimeshManifoldBackend:
    def _require_modules(self) -> tuple[Any, Any]:
        try:
            import manifold3d  # type: ignore[import-not-found]
            import trimesh
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "trimesh + manifold3d are required for manifold CSG backend."
            ) from exc
        return (trimesh, manifold3d)

    def _ensure_trimesh(self, mesh_obj: Any) -> Any:
        trimesh, _ = self._require_modules()
        if isinstance(mesh_obj, trimesh.Scene):
            parts = tuple(
                geom
                for geom in mesh_obj.geometry.values()
                if len(geom.faces) > 0 and len(geom.vertices) > 0
            )
            if len(parts) == 0:
                return trimesh.Trimesh(vertices=[], faces=[])
            return trimesh.util.concatenate(parts)
        return mesh_obj

    def union(self, meshes: tuple[FabricationMesh, ...]) -> FabricationMesh:
        if len(meshes) == 0:
            return FabricationMesh(vertices=tuple(), faces=tuple())
        if len(meshes) == 1:
            return compact_mesh(meshes[0])

        trimesh, _ = self._require_modules()
        tr_meshes = [to_trimesh(mesh) for mesh in meshes if len(mesh.faces) > 0]
        if len(tr_meshes) == 0:
            return FabricationMesh(vertices=tuple(), faces=tuple())

        try:
            combined = trimesh.boolean.union(
                tr_meshes,
                engine="manifold",
                check_volume=False,
            )
        except Exception as exc:
            raise RuntimeError(f"manifold union failed: {exc}") from exc
        if combined is None:
            raise RuntimeError("manifold union returned no mesh")
        out = compact_mesh(from_trimesh(self._ensure_trimesh(combined)))
        if len(out.faces) == 0 and any(len(m.faces) > 0 for m in meshes):
            raise RuntimeError("manifold union produced empty mesh from non-empty inputs")
        return out

    def difference(
        self,
        base: FabricationMesh,
        subtractors: tuple[FabricationMesh, ...],
    ) -> FabricationMesh:
        if len(base.faces) == 0 or len(subtractors) == 0:
            return compact_mesh(base)

        trimesh, _ = self._require_modules()
        tr_base = to_trimesh(base)
        tr_sub = [to_trimesh(m) for m in subtractors if len(m.faces) > 0]
        if len(tr_sub) == 0:
            return compact_mesh(base)

        try:
            diff = trimesh.boolean.difference(
                [tr_base, *tr_sub],
                engine="manifold",
                check_volume=False,
            )
        except Exception as exc:
            raise RuntimeError(f"manifold difference failed: {exc}") from exc
        if diff is None:
            raise RuntimeError("manifold difference returned no mesh")
        out = compact_mesh(from_trimesh(self._ensure_trimesh(diff)))
        if len(out.faces) == 0 and len(base.faces) > 0:
            raise RuntimeError("manifold difference produced empty mesh from non-empty base")
        return out


def build_boolean_backend(kind: CsgBackendKind) -> BooleanBackend:
    if kind == "none":
        return NoopBooleanBackend()
    return TrimeshManifoldBackend()
