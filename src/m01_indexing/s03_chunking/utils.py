from __future__ import annotations

import hashlib
from collections.abc import Callable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.models import (
    create_chunk_document,
    get_document_id,
    get_heading_path,
    get_page_number,
    get_unit_id,
)


def validate_splitter_settings(
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int | None = None,
) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
    if min_chunk_size is not None and (min_chunk_size <= 0 or min_chunk_size > chunk_size):
        raise ValueError("min_chunk_size must be greater than zero and no larger than chunk_size")


def build_splitter(
    chunk_size: int,
    chunk_overlap: int,
    *,
    add_start_index: bool = False,
    length_function: Callable[[str], int] = len,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        keep_separator=True,
        length_function=length_function,
        add_start_index=add_start_index,
    )


def chunk_id(
    *,
    document_id: str,
    strategy: str,
    index: int,
    source_block_ids: list[str],
    content: str,
) -> str:
    payload = "\x1f".join([document_id, strategy, str(index), *source_block_ids, content])
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{document_id}:{strategy}:{index}:{digest}"


def make_chunk(
    *,
    block: Document,
    content: str,
    index: int,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    heading_path: list[str] | None = None,
    section_type: str,
) -> Document:
    block_id = get_unit_id(block)
    document_id = get_document_id(block)
    page_number = get_page_number(block)
    source_block_ids = [block_id]
    pages = [page_number] if page_number is not None else []
    effective_heading_path = (
        list(heading_path) if heading_path is not None else get_heading_path(block)
    )
    return create_chunk_document(
        chunk_id=chunk_id(
            document_id=document_id,
            strategy=strategy,
            index=index,
            source_block_ids=source_block_ids,
            content=content,
        ),
        document_id=document_id,
        content=content,
        index=index,
        source_block_ids=source_block_ids,
        strategy=strategy,
        metadata={
            "page_numbers": pages,
            "heading_path": effective_heading_path,
            "character_count": len(content),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "section_type": section_type,
        },
    )


def make_chunk_from_provenance(
    *,
    document_id: str,
    source_block_ids: list[str],
    page_numbers: list[int],
    content: str,
    index: int,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
    heading_path: list[str],
    section_heading_paths: list[list[str]],
    section_type: str,
) -> Document:
    metadata = {
        "page_numbers": page_numbers,
        "heading_path": list(heading_path),
        "section_heading_paths": [list(path) for path in section_heading_paths],
        "character_count": len(content),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "min_chunk_size": min_chunk_size,
        "section_type": section_type,
    }
    if page_numbers:
        metadata["page_start"] = min(page_numbers)
        metadata["page_end"] = max(page_numbers)
    return create_chunk_document(
        chunk_id=chunk_id(
            document_id=document_id,
            strategy=strategy,
            index=index,
            source_block_ids=source_block_ids,
            content=content,
        ),
        document_id=document_id,
        content=content,
        index=index,
        source_block_ids=source_block_ids,
        strategy=strategy,
        metadata=metadata,
    )
