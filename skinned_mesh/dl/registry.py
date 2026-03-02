from __future__ import annotations

from skinned_mesh.dl.backends.base import BackendAdapter
from skinned_mesh.dl.backends.magicarticulate import MagicArticulateAdapter
from skinned_mesh.dl.backends.riganything import RigAnythingAdapter
from skinned_mesh.dl.backends.unirig import UniRigAdapter
from skinned_mesh.dl.spec import BackendKind, DLComparisonConfig


def build_backend_adapter(kind: BackendKind, cfg: DLComparisonConfig) -> BackendAdapter:
    if kind == "riganything":
        return RigAnythingAdapter(cfg.riganything)
    if kind == "unirig":
        return UniRigAdapter(cfg.unirig)
    return MagicArticulateAdapter(cfg.magicarticulate)
