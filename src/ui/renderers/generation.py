from __future__ import annotations

import streamlit as st
from langchain_core.documents import Document

from src.models import Citation, GenerationResult, SelectedContext, get_unit_id
from src.ui.renderers.cards import (
    ContentView,
    render_item_panels,
    render_section_label,
    render_stat_strip,
    render_text_content,
)


def render_prompt(prompt: str) -> None:
    render_section_label("Generated prompt")
    with st.container(border=True):
        st.code(prompt, language=None, wrap_lines=True)


def render_answer(answer: str, *, model: str | None = None) -> None:
    render_section_label("Generated answer")
    with st.container(border=True):
        st.markdown(answer)


def _render_citation_panel(
    item: tuple[Citation, Document | None],
    index: int,
    content_view: ContentView,
) -> None:
    citation, chunk = item
    render_stat_strip(
        [
            ("Citation", index + 1),
            ("Page", citation.page_number or "—"),
            ("Document ID", citation.document_id),
            ("Chunk ID", citation.chunk_id),
        ]
    )
    if chunk is not None:
        render_text_content(chunk.page_content, content_view)
    else:
        st.info("The cited source chunk is not available in the selected context.")


def render_citations(
    citations: list[Citation],
    *,
    answer: str | None = None,
    context: SelectedContext | None = None,
    key_prefix: str = "citation",
) -> None:
    if answer is not None:
        render_section_label("Final answer")
        with st.container(border=True):
            st.markdown(answer)

    render_section_label("Citations")
    if not citations:
        st.info("No citations were produced.")
        return

    chunks_by_id = {get_unit_id(chunk): chunk for chunk in context.chunks} if context else {}
    items = [(citation, chunks_by_id.get(citation.chunk_id)) for citation in citations]
    render_item_panels(
        items,
        item_name="citations",
        singular_name="a citation",
        key_prefix=f"{key_prefix}_citations",
        panel_renderer=_render_citation_panel,
        label_formatter=lambda item, index: (
            f"Citation {index + 1} · page {item[0].page_number or '—'} · {item[0].chunk_id}"
        ),
        markdown_enabled=True,
    )


def render_generation_result(
    result: GenerationResult,
    *,
    context: SelectedContext | None = None,
) -> None:
    render_citations(result.citations, answer=result.answer, context=context)
