from __future__ import annotations

import pytest

from src.m01_indexing.s03_chunking import FormatAwareChunker, RecursiveChunker
from src.models import (
    ChunkingRequest,
    StructuredDocument,
    create_block_document,
    get_chunk_index,
    get_source_block_ids,
    get_unit_id,
)


@pytest.mark.parametrize("chunker_type", [RecursiveChunker, FormatAwareChunker])
def test_chunkers_preserve_provenance_and_are_deterministic(
    structured_document,
    chunker_type,
) -> None:
    settings = {"chunk_size": 120, "chunk_overlap": 20}
    if chunker_type is FormatAwareChunker:
        settings["min_chunk_size"] = 50
    chunker = chunker_type(**settings)
    first = chunker.chunk(ChunkingRequest(structured_document))
    second = chunker.chunk(ChunkingRequest(structured_document))

    assert first.chunks
    assert [get_unit_id(chunk) for chunk in first.chunks] == [
        get_unit_id(chunk) for chunk in second.chunks
    ]
    assert [get_chunk_index(chunk) for chunk in first.chunks] == list(range(len(first.chunks)))
    assert all(len(chunk.page_content) <= 120 for chunk in first.chunks)
    assert all(get_source_block_ids(chunk) for chunk in first.chunks)
    assert all(chunk.metadata["page_numbers"] for chunk in first.chunks)


def test_format_aware_chunker_tracks_heading_hierarchy(structured_document) -> None:
    structured_document.blocks[0].metadata["heading_path"] = ["Loader heading must be ignored"]
    result = FormatAwareChunker(chunk_size=800, chunk_overlap=100).chunk(
        ChunkingRequest(structured_document)
    )

    heading_paths = [chunk.metadata["heading_path"] for chunk in result.chunks]
    assert ["Introduction"] in heading_paths
    assert ["Introduction", "Details"] in heading_paths
    assert result.chunks[-1].page_content.startswith("## Details")


def test_format_aware_chunker_carries_heading_context_across_pages() -> None:
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="page-1",
                document_id="doc",
                content="# Parent\n\nFirst page.",
                block_type="markdown",
                page_number=1,
            ),
            create_block_document(
                block_id="page-2",
                document_id="doc",
                content="Continued.\n\n```markdown\n# Not a heading\n```",
                block_type="markdown",
                page_number=2,
            ),
            create_block_document(
                block_id="page-3",
                document_id="doc",
                content="## Child\n\nThird page.",
                block_type="markdown",
                page_number=3,
            ),
        ],
    )

    result = FormatAwareChunker().chunk(ChunkingRequest(document))

    assert [chunk.metadata["heading_path"] for chunk in result.chunks] == [["Parent"]]
    assert result.chunks[0].metadata["section_heading_paths"] == [
        ["Parent"],
        ["Parent", "Child"],
    ]
    assert result.chunks[0].metadata["page_numbers"] == [1, 2, 3]
    assert get_source_block_ids(result.chunks[0]) == ["page-1", "page-2", "page-3"]
    assert result.chunks[0].metadata["page_start"] == 1
    assert result.chunks[0].metadata["page_end"] == 3
    assert "# Not a heading" in result.chunks[0].page_content


def test_format_aware_chunker_consumes_page_markers_without_splitting() -> None:
    separator = "-" * 48
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="doc:marker",
                document_id="doc",
                content=(
                    f"{{0}}{separator}\n# Parent\n\nFirst page.\n"
                    f"{{1}}{separator}\nContinued on the second page."
                ),
                block_type="markdown",
                metadata={
                    "page_separator": separator,
                    "page_markers_preserved": True,
                },
            )
        ],
    )

    result = FormatAwareChunker().chunk(ChunkingRequest(document))

    assert len(result.chunks) == 1
    assert separator not in result.chunks[0].page_content
    assert result.chunks[0].metadata["heading_path"] == ["Parent"]
    assert result.chunks[0].metadata["page_numbers"] == [1, 2]
    assert result.chunks[0].metadata["page_start"] == 1
    assert result.chunks[0].metadata["page_end"] == 2


def test_format_aware_chunker_tracks_pages_for_oversized_marker_section() -> None:
    separator = "-" * 48
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="doc:marker",
                document_id="doc",
                content=(
                    f"{{0}}{separator}\n# Long section\n\n"
                    + ("First page sentence. " * 8)
                    + f"\n{{1}}{separator}\n"
                    + ("Second page sentence. " * 8)
                ),
                block_type="markdown",
                metadata={"page_separator": separator},
            )
        ],
    )

    first = FormatAwareChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=50,
    ).chunk(ChunkingRequest(document))
    second = FormatAwareChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=50,
    ).chunk(ChunkingRequest(document))

    assert len(first.chunks) > 1
    assert all(len(chunk.page_content) <= 100 for chunk in first.chunks)
    assert all(separator not in chunk.page_content for chunk in first.chunks)
    assert all(
        not FormatAwareChunker._is_heading_only_content(chunk.page_content)
        for chunk in first.chunks
    )
    assert [get_unit_id(chunk) for chunk in first.chunks] == [
        get_unit_id(chunk) for chunk in second.chunks
    ]
    assert {page for chunk in first.chunks for page in chunk.metadata["page_numbers"]} == {1, 2}
    assert all(
        chunk.metadata["page_start"] == min(chunk.metadata["page_numbers"])
        and chunk.metadata["page_end"] == max(chunk.metadata["page_numbers"])
        for chunk in first.chunks
    )


def test_format_aware_chunker_omits_page_range_without_page_provenance() -> None:
    document = StructuredDocument(
        document_id="doc",
        loader="test",
        blocks=[
            create_block_document(
                block_id="block",
                document_id="doc",
                content="# Heading\n\nContent without a page.",
                block_type="markdown",
            )
        ],
    )

    result = FormatAwareChunker().chunk(ChunkingRequest(document))

    assert result.chunks[0].metadata["page_numbers"] == []
    assert "page_start" not in result.chunks[0].metadata
    assert "page_end" not in result.chunks[0].metadata


def test_format_aware_chunker_attaches_heading_only_ancestor_chain() -> None:
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="block",
                document_id="doc",
                content=(
                    "# Chapter 3\n"
                    "## Architecture\n"
                    "### Backbone\n\n"
                    "The backbone uses residual connections."
                ),
                block_type="markdown",
                page_number=1,
            )
        ],
    )

    result = FormatAwareChunker().chunk(ChunkingRequest(document))

    assert len(result.chunks) == 1
    assert result.chunks[0].page_content.startswith(
        "# Chapter 3\n## Architecture\n### Backbone\n\n"
    )
    assert result.chunks[0].metadata["heading_path"] == ["Chapter 3"]
    assert result.chunks[0].metadata["section_heading_paths"] == [
        ["Chapter 3"],
        ["Chapter 3", "Architecture"],
        ["Chapter 3", "Architecture", "Backbone"],
    ]


def test_format_aware_chunker_drops_unrelated_and_trailing_heading_only_sections() -> None:
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="block",
                document_id="doc",
                content="# Empty\n# Real\n\nBody.\n# Trailing",
                block_type="markdown",
                page_number=1,
            )
        ],
    )

    result = FormatAwareChunker().chunk(ChunkingRequest(document))

    assert len(result.chunks) == 1
    assert result.chunks[0].page_content == "# Real\n\nBody."
    assert not FormatAwareChunker._is_heading_only_content(result.chunks[0].page_content)


def test_format_aware_chunker_merges_small_siblings_forward() -> None:
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="block",
                document_id="doc",
                content="# Chapter\n## One\n\nTiny one.\n## Two\n\nTiny two.",
                block_type="markdown",
                page_number=1,
            )
        ],
    )

    result = FormatAwareChunker(
        chunk_size=120,
        chunk_overlap=20,
        min_chunk_size=80,
    ).chunk(ChunkingRequest(document))

    assert len(result.chunks) == 1
    assert result.chunks[0].metadata["heading_path"] == ["Chapter"]
    assert result.chunks[0].metadata["section_heading_paths"] == [
        ["Chapter"],
        ["Chapter", "One"],
        ["Chapter", "Two"],
    ]
    assert result.metadata["min_chunk_size"] == 80
    assert result.chunks[0].metadata["min_chunk_size"] == 80
    assert len(result.chunks[0].page_content) <= 120


def test_format_aware_chunker_merges_small_last_sibling_backward() -> None:
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="block",
                document_id="doc",
                content=(
                    "# Chapter\n"
                    "## Established\n\n"
                    "This section has enough content to exceed the minimum size.\n"
                    "## Tail\n\n"
                    "Tiny."
                ),
                block_type="markdown",
                page_number=1,
            )
        ],
    )

    result = FormatAwareChunker(
        chunk_size=140,
        chunk_overlap=20,
        min_chunk_size=60,
    ).chunk(ChunkingRequest(document))

    assert len(result.chunks) == 1
    assert "## Tail\n\nTiny." in result.chunks[0].page_content
    assert len(result.chunks[0].page_content) <= 140


def test_format_aware_chunker_does_not_merge_top_level_sections() -> None:
    document = StructuredDocument(
        document_id="doc",
        loader="marker_pdf",
        blocks=[
            create_block_document(
                block_id="block",
                document_id="doc",
                content="# One\n\nTiny one.\n# Two\n\nTiny two.",
                block_type="markdown",
                page_number=1,
            )
        ],
    )

    result = FormatAwareChunker(
        chunk_size=120,
        chunk_overlap=20,
        min_chunk_size=80,
    ).chunk(ChunkingRequest(document))

    assert [chunk.metadata["heading_path"] for chunk in result.chunks] == [
        ["One"],
        ["Two"],
    ]
    assert all(len(chunk.page_content) < 80 for chunk in result.chunks)


def test_format_aware_chunker_validates_minimum_size() -> None:
    with pytest.raises(ValueError, match="min_chunk_size"):
        FormatAwareChunker(chunk_size=100, chunk_overlap=20, min_chunk_size=101)
    with pytest.raises(ValueError, match="min_chunk_size"):
        FormatAwareChunker(chunk_size=100, chunk_overlap=20, min_chunk_size=0)


@pytest.mark.parametrize("chunker_type", [RecursiveChunker, FormatAwareChunker])
def test_chunker_validates_overlap(chunker_type) -> None:
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunker_type(chunk_size=100, chunk_overlap=100)
