from __future__ import annotations

from dataclasses import dataclass

from skinned_mesh.core.result import ErrorInfo


@dataclass(frozen=True)
class PipelineError(ErrorInfo):
    stage: str


@dataclass(frozen=True)
class MeshError(ErrorInfo):
    pass


@dataclass(frozen=True)
class SegmentationError(ErrorInfo):
    pass


@dataclass(frozen=True)
class TransitionError(ErrorInfo):
    pass


@dataclass(frozen=True)
class SatError(ErrorInfo):
    pass


@dataclass(frozen=True)
class AdaptiveScaleError(ErrorInfo):
    pass


@dataclass(frozen=True)
class JointOptimizeError(ErrorInfo):
    pass


@dataclass(frozen=True)
class CollisionResolveError(ErrorInfo):
    pass


@dataclass(frozen=True)
class CsgError(ErrorInfo):
    pass


@dataclass(frozen=True)
class ConfigError(ErrorInfo):
    pass


@dataclass(frozen=True)
class IoError(ErrorInfo):
    pass


@dataclass(frozen=True)
class MotionError(ErrorInfo):
    pass


@dataclass(frozen=True)
class StrengthTargetError(ErrorInfo):
    pass


@dataclass(frozen=True)
class GlobalOptimizeError(ErrorInfo):
    pass
