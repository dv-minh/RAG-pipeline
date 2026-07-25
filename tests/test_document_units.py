from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.models import (
    create_block_document,
    create_chunk_document,
    get_chunk_index,
    get_document_id,
    get_source_block_ids,
    get_unit_id,
    get_unit_type,
)


def test_block_factory_preserves_custom_metadata_and_overwrites_reserved_keys() -> None:
    block = create_block_document(
        block_id="block-1",
        document_id="document-1",
        content="Extracted text",
        block_type="markdown",
        page_number=3,
        heading_path=["Heading"],
        metadata={
            "document_id": "wrong-document",
            "unit_type": "chunk",
            "block_type": "wrong-type",
            "page_number": 99,
            "heading_path": ["Wrong"],
            "bbox": [1.0, 2.0, 3.0, 4.0],
        },
    )

    assert get_unit_id(block) == "block-1"
    assert get_document_id(block) == "document-1"
    assert get_unit_type(block) == "block"
    assert block.metadata["block_type"] == "markdown"
    assert block.metadata["page_number"] == 3
    assert block.metadata["heading_path"] == ["Heading"]
    assert block.metadata["bbox"] == [1.0, 2.0, 3.0, 4.0]


def test_chunk_factory_overwrites_reserved_keys_and_copies_provenance() -> None:
    source_ids = ["block-1", "block-2"]
    chunk = create_chunk_document(
        chunk_id="chunk-1",
        document_id="document-1",
        content="Chunk text",
        index=2,
        source_block_ids=source_ids,
        strategy="format_aware",
        metadata={
            "document_id": "wrong-document",
            "unit_type": "block",
            "chunk_index": 99,
            "source_block_ids": ["wrong-block"],
            "strategy": "wrong-strategy",
            "page_numbers": [1, 2],
        },
    )
    source_ids.append("later-mutation")

    assert get_unit_id(chunk) == "chunk-1"
    assert get_document_id(chunk) == "document-1"
    assert get_unit_type(chunk) == "chunk"
    assert get_chunk_index(chunk) == 2
    assert get_source_block_ids(chunk) == ["block-1", "block-2"]
    assert chunk.metadata["strategy"] == "format_aware"
    assert chunk.metadata["page_numbers"] == [1, 2]


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: create_block_document(
                block_id="",
                document_id="document-1",
                content="Text",
            ),
            "block_id",
        ),
        (
            lambda: create_chunk_document(
                chunk_id="chunk-1",
                document_id="document-1",
                content="Text",
                index=-1,
                source_block_ids=["block-1"],
                strategy="recursive",
            ),
            "index",
        ),
        (
            lambda: create_chunk_document(
                chunk_id="chunk-1",
                document_id="document-1",
                content="Text",
                index=0,
                source_block_ids=[],
                strategy="recursive",
            ),
            "source_block_ids",
        ),
    ],
)
def test_factories_reject_missing_required_identity_and_provenance(factory, match) -> None:
    with pytest.raises(ValueError, match=match):
        factory()


def test_accessors_reject_missing_or_malformed_canonical_metadata() -> None:
    malformed = Document(
        id="chunk-1",
        page_content="Text",
        metadata={
            "document_id": "document-1",
            "unit_type": "chunk",
            "chunk_index": "zero",
            "source_block_ids": "block-1",
        },
    )

    with pytest.raises(ValueError, match="chunk_index"):
        get_chunk_index(malformed)
    with pytest.raises(ValueError, match="source_block_ids"):
        get_source_block_ids(malformed)
    with pytest.raises(ValueError, match="Document.id"):
        get_unit_id(Document(page_content="Text"))
