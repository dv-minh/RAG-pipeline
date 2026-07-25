from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class StepTrace:
    step: str
    implementation: str
    version: str
    cache_hit: bool
    input: Any
    output: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PipelineResult(Generic[T]):
    pipeline: str
    output: T
    traces: list[StepTrace]


@dataclass(slots=True)
class StepResult(Generic[T]):
    output: T
    trace: StepTrace
