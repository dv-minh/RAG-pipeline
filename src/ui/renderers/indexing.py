from __future__ import annotations

import streamlit as st
from langchain_core.documents import Document

from src.models import (
    ChunkSet,
    EmbeddingRecord,
    EmbeddingSet,
    IndexingResult,
    get_chunk_index,
    get_heading_path,
    get_page_numbers,
    get_source_block_ids,
    get_unit_id,
)
from src.ui.renderers.cards import (
    ContentView,
    render_item_panels,
    render_property_grid,
    render_section_label,
    render_stat_strip,
    render_text_content,
)


def _render_chunk_panel(chunk: Document, index: int, content_view: ContentView) -> None:
    pages = get_page_numbers(chunk)
    headings = get_heading_path(chunk)
    source_block_ids = get_source_block_ids(chunk)
    render_stat_strip(
        [
            ("Pages", ", ".join(map(str, pages)) or "—"),
            ("Heading", " › ".join(headings) or "—"),
            ("Characters", f"{len(chunk.page_content):,}"),
            ("Source blocks", len(source_block_ids)),
        ]
    )
    st.caption(f"Chunk ID: {get_unit_id(chunk)}")
    st.caption("Source block IDs: " + ", ".join(source_block_ids))
    render_text_content(chunk.page_content, content_view)


def render_chunk_set(chunk_set: ChunkSet, *, key_prefix: str = "chunking") -> None:
    if not chunk_set.chunks:
        st.info("No chunks were produced.")
        return

    render_item_panels(
        chunk_set.chunks,
        item_name="chunks",
        singular_name="a chunk",
        key_prefix=f"{key_prefix}_chunks",
        panel_renderer=_render_chunk_panel,
        label_formatter=lambda chunk, index: (
            f"Chunk {get_chunk_index(chunk)} · "
            f"pages {', '.join(map(str, get_page_numbers(chunk))) or '—'} · "
            f"{len(chunk.page_content):,} characters"
        ),
        markdown_enabled=True,
    )


def _render_vector_panel(
    record: EmbeddingRecord,
    index: int,
    content_view: ContentView,
) -> None:
    render_stat_strip(
        [
            ("Vector", index + 1),
            ("Chunk ID", record.chunk_id),
            ("Dimensions", f"{len(record.vector):,}"),
        ]
    )
    st.caption("First 8 values")
    st.code(", ".join(f"{value:.8f}" for value in record.vector[:8]), language=None)


def render_embedding_set(
    embedding_set: EmbeddingSet,
    *,
    key_prefix: str = "embedding",
) -> None:
    if not embedding_set.records:
        st.info("No embedding vectors were produced.")
        return

    render_item_panels(
        embedding_set.records,
        item_name="vectors",
        singular_name="a vector",
        key_prefix=f"{key_prefix}_vectors",
        panel_renderer=_render_vector_panel,
        label_formatter=lambda record, index: f"Vector {index + 1} · {record.chunk_id}",
    )


def _render_chunk_id_panel(chunk_id: str, index: int, content_view: ContentView) -> None:
    st.code(chunk_id, language=None)


def render_indexing_result(result: IndexingResult, *, key_prefix: str = "indexing") -> None:
    chunk_ids = result.metadata.get("chunk_ids", [])
    if chunk_ids:
        render_section_label("Indexed chunk IDs")
        render_item_panels(
            chunk_ids,
            item_name="chunk IDs",
            singular_name="a chunk ID",
            key_prefix=f"{key_prefix}_chunk_ids",
            panel_renderer=_render_chunk_id_panel,
            label_formatter=lambda chunk_id, index: f"Chunk {index + 1} · {chunk_id}",
        )
    else:
        st.info("No chunk IDs were recorded for this indexing result.")

    details = st.expander(
        "Index details",
        expanded=False,
        key=f"{key_prefix}_index_details",
        type="compact",
        width="stretch",
        on_change="rerun",
    )
    with details:
        if details.open:
            render_property_grid(
                [
                    (
                        "Document ID",
                        "Document written to the vector index.",
                        result.document_id,
                    ),
                    (
                        "Collection",
                        "Chroma collection containing the document chunks.",
                        result.collection_name,
                    ),
                    (
                        "Embedding model",
                        "Model used to create the stored vectors.",
                        result.metadata.get("embedding_model", "Unknown"),
                    ),
                    (
                        "Dimensions",
                        "Number of values in each stored vector.",
                        result.metadata.get("dimensions", "Unknown"),
                    ),
                ]
            )
