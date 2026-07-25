from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from .document import StructuredDocument


@dataclass(slots=True)
class ChunkingRequest:
    document: StructuredDocument


@dataclass(slots=True)
class ChunkSet:
    chunks: list[Document]
    strategy: str
    metadata: dict[str, Any] = field(default_factory=dict)
