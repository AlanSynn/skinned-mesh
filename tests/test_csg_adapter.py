from __future__ import annotations

from typing import ClassVar

import skinned_mesh.geometry.csg.adapter as csg_adapter
from skinned_mesh.core.domain import FabricationMesh


class _FakeScene:
    geometry: ClassVar[dict[str, object]] = {}


class _FakeUtil:
    @staticmethod
    def concatenate(parts: tuple[object, ...]) -> object:
        return parts[0] if len(parts) > 0 else FabricationMesh(vertices=tuple(), faces=tuple())


class _FakeBoolean:
    @staticmethod
    def union(meshes: list[object], engine: str, check_volume: bool) -> FabricationMesh:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    @staticmethod
    def difference(meshes: list[object], engine: str, check_volume: bool) -> FabricationMesh:
        return FabricationMesh(vertices=tuple(), faces=tuple())


class _FakeTrimeshModule:
    Scene = _FakeScene
    Trimesh = object
    util = _FakeUtil()
    boolean = _FakeBoolean()


def _mesh(offset_x: float) -> FabricationMesh:
    return FabricationMesh(
        vertices=(
            (offset_x + 0.0, 0.0, 0.0),
            (offset_x + 1.0, 0.0, 0.0),
            (offset_x + 0.0, 1.0, 0.0),
        ),
        faces=((0, 1, 2),),
    )


def test_union_raises_when_manifold_returns_empty(monkeypatch) -> None:
    backend = csg_adapter.TrimeshManifoldBackend()

    monkeypatch.setattr(csg_adapter, "to_trimesh", lambda mesh: mesh)
    monkeypatch.setattr(
        csg_adapter.TrimeshManifoldBackend,
        "_require_modules",
        lambda self: (_FakeTrimeshModule(), object()),
    )

    try:
        _ = backend.union((_mesh(0.0), _mesh(2.0)))
    except RuntimeError as exc:
        assert "empty mesh" in str(exc)
    else:
        raise AssertionError("expected RuntimeError when manifold union returns empty output")


def test_difference_raises_when_manifold_returns_empty(monkeypatch) -> None:
    backend = csg_adapter.TrimeshManifoldBackend()

    monkeypatch.setattr(csg_adapter, "to_trimesh", lambda mesh: mesh)
    monkeypatch.setattr(
        csg_adapter.TrimeshManifoldBackend,
        "_require_modules",
        lambda self: (_FakeTrimeshModule(), object()),
    )

    base = _mesh(0.0)
    try:
        _ = backend.difference(base, (_mesh(2.0),))
    except RuntimeError as exc:
        assert "empty mesh" in str(exc)
    else:
        raise AssertionError("expected RuntimeError when manifold difference returns empty output")
