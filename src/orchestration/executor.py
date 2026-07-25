from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

from src.models import StepTrace

from .cache import BaseCache
from .fingerprint import build_fingerprint, canonicalize


class StepExecutor:
    def __init__(self, cache: BaseCache) -> None:
        self.cache = cache

    def execute(
        self,
        *,
        step: str,
        component: Any,
        input_value: Any,
        action: Callable[[Any], Any],
        use_cache: bool = True,
        validate_cached: Callable[[Any], bool] | None = None,
        configuration: Any = None,
    ) -> tuple[Any, StepTrace]:
        """Execute one component and create a StepTrace."""
        key = build_fingerprint(
            step=step,
            implementation=component.name,
            version=component.version,
            input_value=input_value,
            configuration=configuration,
        )
        started_at = perf_counter()
        output = self.cache.get(key) if use_cache else None
        cache_hit = output is not None and (validate_cached is None or validate_cached(output))
        if not cache_hit:
            output = action(input_value)
            if use_cache:
                self.cache.set(key, output)

        metadata = {
            "fingerprint": key,
            "duration_ms": round((perf_counter() - started_at) * 1000, 2),
        }
        if configuration:
            metadata["configuration"] = canonicalize(configuration)

        trace = StepTrace(
            step=step,
            implementation=component.name,
            version=component.version,
            cache_hit=cache_hit,
            input=input_value,
            output=output,
            metadata=metadata,
        )
        return output, trace
