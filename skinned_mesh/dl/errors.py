from __future__ import annotations

from dataclasses import dataclass

from skinned_mesh.core.result import ErrorInfo


@dataclass(frozen=True)
class DLError(ErrorInfo):
    backend: str
    stage: str
