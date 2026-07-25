from __future__ import annotations

import hashlib
import json
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


def get_fingerprint_config(component: Any) -> dict[str, object]:
    config_builder = getattr(component, "fingerprint_config", None)
    if not callable(config_builder):
        return {}
    configuration = config_builder()
    if not isinstance(configuration, dict):
        raise TypeError("fingerprint_config() must return a dictionary")
    return configuration


def canonicalize(value: Any) -> Any:
    """Convert supported project values to deterministic JSON-compatible primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return canonicalize(value.value)
    if isinstance(value, Document):
        return canonicalize(value.model_dump(mode="python"))
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: canonicalize(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {
            str(key): canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [canonicalize(item) for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True))
    raise TypeError(f"Unsupported fingerprint value: {type(value).__name__}")


def build_fingerprint(
    *,
    step: str,
    implementation: str,
    version: str,
    input_value: Any,
    configuration: Any = None,
) -> str:
    """Build a deterministic fingerprint for one pipeline step."""
    payload = canonicalize(
        {
            "step": step,
            "implementation": implementation,
            "version": version,
            "input": input_value,
            "configuration": configuration,
        }
    )
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
