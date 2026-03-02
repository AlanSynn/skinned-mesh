from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")
E = TypeVar("E", bound="ErrorInfo")


@dataclass(frozen=True)
class ErrorInfo:
    code: str
    message: str


@dataclass(frozen=True)
class Result(Generic[T, E]):
    _value: T | None
    _error: E | None

    @staticmethod
    def ok(value: T) -> Result[T, E]:
        return Result(_value=value, _error=None)

    @staticmethod
    def err(error: E) -> Result[T, E]:
        return Result(_value=None, _error=error)

    @property
    def is_ok(self) -> bool:
        return self._error is None

    @property
    def is_err(self) -> bool:
        return self._error is not None

    @property
    def value(self) -> T:
        if self._value is None:
            raise RuntimeError("Result has no value")
        return self._value

    @property
    def error(self) -> E:
        if self._error is None:
            raise RuntimeError("Result has no error")
        return self._error
