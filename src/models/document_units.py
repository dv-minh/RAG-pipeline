from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Required, TypedDict, cast

from langchain_core.documents import Document

UnitType = Literal["block", "chunk"]


class DocumentUnitMetadata(TypedDict, total=False):
    document_id: Required[str]
    unit_type: Required[UnitType]
    block_type: str
    page_number: int | None
    page_numbers: list[int]
    heading_path: list[str]
    chunk_index: int
    source_block_ids: list[str]
    strategy: str


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _string_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings.")
    return list(value)


def create_block_document(
    *,
    block_id: str,
    document_id: str,
    content: str,
    block_type: str = "text",
    page_number: int | None = None,
    heading_path: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> Document:
    canonical_metadata = dict(metadata or {})
    canonical_metadata.update(
        {
            "document_id": _required_text(document_id, "document_id"),
            "unit_type": "block",
            "block_type": _required_text(block_type, "block_type"),
            "page_number": page_number,
            "heading_path": list(heading_path),
        }
    )
    return Document(
        id=_required_text(block_id, "block_id"),
        page_content=content,
        metadata=canonical_metadata,
    )


def create_chunk_document(
    *,
    chunk_id: str,
    document_id: str,
    content: str,
    index: int,
    source_block_ids: Sequence[str],
    strategy: str,
    metadata: Mapping[str, Any] | None = None,
) -> Document:
    if index < 0:
        raise ValueError("index must be non-negative.")
    canonical_source_ids = list(source_block_ids)
    if not canonical_source_ids or not all(
        isinstance(source_id, str) and source_id for source_id in canonical_source_ids
    ):
        raise ValueError("source_block_ids must contain non-empty strings.")
    canonical_metadata = dict(metadata or {})
    canonical_metadata.update(
        {
            "document_id": _required_text(document_id, "document_id"),
            "unit_type": "chunk",
            "chunk_index": index,
            "source_block_ids": canonical_source_ids,
            "strategy": _required_text(strategy, "strategy"),
        }
    )
    return Document(
        id=_required_text(chunk_id, "chunk_id"),
        page_content=content,
        metadata=canonical_metadata,
    )


def get_unit_id(document: Document) -> str:
    return _required_text(document.id, "Document.id")


def get_document_id(document: Document) -> str:
    return _required_text(document.metadata.get("document_id"), "metadata.document_id")


def get_unit_type(document: Document) -> UnitType:
    value = document.metadata.get("unit_type")
    if value not in ("block", "chunk"):
        raise ValueError("metadata.unit_type must be 'block' or 'chunk'.")
    return cast(UnitType, value)


def get_block_type(document: Document) -> str:
    return _required_text(document.metadata.get("block_type"), "metadata.block_type")


def get_page_number(document: Document) -> int | None:
    value = document.metadata.get("page_number")
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("metadata.page_number must be an integer or None.")
    return value


def get_page_numbers(document: Document) -> list[int]:
    value = document.metadata.get("page_numbers", [])
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError("metadata.page_numbers must be a list of integers.")
    return list(value)


def get_heading_path(document: Document) -> list[str]:
    return _string_list(document.metadata.get("heading_path", []), "metadata.heading_path")


def get_chunk_index(document: Document) -> int:
    value = document.metadata.get("chunk_index")
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("metadata.chunk_index must be a non-negative integer.")
    return value


def get_source_block_ids(document: Document) -> list[str]:
    values = _string_list(
        document.metadata.get("source_block_ids"),
        "metadata.source_block_ids",
    )
    if not values or not all(values):
        raise ValueError("metadata.source_block_ids must contain non-empty strings.")
    return values


def get_strategy(document: Document) -> str:
    return _required_text(document.metadata.get("strategy"), "metadata.strategy")
