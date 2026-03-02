from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from skinned_mesh.core.result import Result
from skinned_mesh.dl.errors import DLError
from skinned_mesh.dl.spec import PredictedSkinArtifact


@dataclass(frozen=True)
class BackendRunInput:
    mesh_path: str
    output_dir: str
    seed: int


class BackendAdapter(Protocol):
    def name(self) -> str: ...

    def run(self, run_input: BackendRunInput) -> Result[PredictedSkinArtifact, DLError]: ...


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)
