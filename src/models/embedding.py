from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .chunking import ChunkSet


@dataclass(slots=True)
class EmbeddingRequest:
    chunk_set: ChunkSet


@dataclass(slots=True)
class EmbeddingRecord:
    chunk_id: str
    vector: list[float]


@dataclass(slots=True)
class EmbeddingSet:
    records: list[EmbeddingRecord]
    model: str
    dimensions: int
    metadata: dict[str, Any] = field(default_factory=dict)
