from __future__ import annotations

from typing import Any

import streamlit as st
from langchain_core.documents import Document

from src.models import (
    StructuredDocument,
    get_block_type,
    get_heading_path,
    get_page_number,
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


def _format_bytes(value: Any) -> str:
    if not isinstance(value, int):
        return "Unknown"
    if value < 1024:
        return f"{value} B"
    if value < 1024**2:
        return f"{value / 1024:.1f} KB"
    return f"{value / 1024**2:.1f} MB"


def build_document_summary(document: StructuredDocument) -> dict[str, int | str]:
    pages_with_text = {
        page_number
        for block in document.blocks
        if (page_number := get_page_number(block)) is not None
    }
    page_count = document.metadata.get("page_count")
    if not isinstance(page_count, int):
        page_count = len(pages_with_text)
    return {
        "pdf_pages": page_count,
        "pages_with_text": len(pages_with_text),
        "blocks": len(document.blocks),
        "characters": sum(len(block.page_content) for block in document.blocks),
        "loader": document.loader,
    }


def _render_block_panel(block: Document, index: int, content_view: ContentView) -> None:
    page_number = get_page_number(block)
    render_stat_strip(
        [
            ("Page", page_number or "—"),
            ("Type", get_block_type(block)),
            ("Characters", f"{len(block.page_content):,}"),
            ("Heading", " › ".join(get_heading_path(block)) or "—"),
            ("Bounding box", block.metadata.get("bbox") or "—"),
        ]
    )
    st.caption(f"Block ID: {get_unit_id(block)}")
    render_text_content(block.page_content, content_view)


def shorten_identifier(value: str, *, edge_length: int = 8) -> str:
    if len(value) <= edge_length * 2 + 1:
        return value
    return f"{value[:edge_length]}…{value[-edge_length:]}"


def render_structured_document(
    document: StructuredDocument,
    *,
    key_prefix: str = "document",
) -> None:
    for warning in document.metadata.get("warnings", []):
        st.warning(warning)

    render_section_label("Extracted blocks")
    if not document.blocks:
        st.info("This document contains no extractable text blocks.")
    else:
        render_item_panels(
            document.blocks,
            item_name="blocks",
            singular_name="a block",
            key_prefix=f"{key_prefix}_blocks",
            panel_renderer=_render_block_panel,
            label_formatter=lambda block, index: (
                f"Block {index + 1} · page {get_page_number(block) or '—'} · "
                f"{get_block_type(block)} · {len(block.page_content):,} characters"
            ),
            markdown_enabled=True,
            expand_first=True,
        )

    block_formats = (
        ", ".join(sorted({get_block_type(block) for block in document.blocks}))
        if document.blocks
        else "No extracted blocks"
    )
    details = st.expander(
        "Document details",
        expanded=False,
        key=f"{key_prefix}_document_details",
        type="compact",
        width="stretch",
        on_change="rerun",
    )
    with details:
        if details.open:
            render_property_grid(
                [
                    (
                        "File name",
                        "Original uploaded PDF name.",
                        document.metadata.get("file_name")
                        or document.metadata.get("original_file_name")
                        or "Unknown",
                    ),
                    (
                        "Document ID",
                        "Stable SHA-256 identity used throughout the pipeline.",
                        shorten_identifier(document.document_id),
                    ),
                    (
                        "MIME type",
                        "Detected media type of the source.",
                        document.metadata.get("mime_type", "Unknown"),
                    ),
                    (
                        "File size",
                        "Size of the uploaded source file.",
                        _format_bytes(document.metadata.get("size_bytes")),
                    ),
                    (
                        "Block format",
                        "Canonical content format produced by the loader.",
                        block_formats,
                    ),
                ]
            )
            st.caption("Full document ID")
            st.code(document.document_id, language=None, wrap_lines=True)
