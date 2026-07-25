from __future__ import annotations

import streamlit as st
from langchain_core.documents import Document

from src.models import (
    CandidateSet,
    RetrievalCandidate,
    SearchQuerySet,
    SelectedContext,
    get_chunk_index,
    get_heading_path,
    get_page_numbers,
    get_source_block_ids,
    get_unit_id,
)
from src.ui.renderers.cards import (
    ContentView,
    render_item_panels,
    render_section_label,
    render_stat_strip,
    render_text_content,
)


def _preview(content: str, limit: int = 180) -> str:
    compact = " ".join(content.split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def _render_query_panel(query: str, index: int, content_view: ContentView) -> None:
    render_text_content(query, content_view)


def render_search_query_set(
    query_set: SearchQuerySet,
    *,
    key_prefix: str = "query_processing",
) -> None:
    render_section_label("Search queries")
    render_item_panels(
        query_set.queries,
        item_name="queries",
        singular_name="a query",
        key_prefix=f"{key_prefix}_queries",
        panel_renderer=_render_query_panel,
        label_formatter=lambda query, index: f"Query {index + 1} · {_preview(query, 80)}",
        markdown_enabled=True,
    )
    details = st.expander(
        "Query details",
        expanded=False,
        key=f"{key_prefix}_query_details",
        type="compact",
        width="stretch",
        on_change="rerun",
    )
    with details:
        if details.open:
            st.write(query_set.original_query)


def _render_candidate_panel(
    candidate: RetrievalCandidate,
    index: int,
    content_view: ContentView,
) -> None:
    chunk = candidate.chunk
    pages = get_page_numbers(chunk)
    headings = get_heading_path(chunk)
    render_stat_strip(
        [
            ("Rank", index + 1),
            ("Score", f"{candidate.score:.6f}"),
            ("Source", candidate.source),
            ("Chunk", get_chunk_index(chunk)),
            ("Pages", ", ".join(map(str, pages)) or "—"),
            ("Characters", f"{len(chunk.page_content):,}"),
        ]
    )
    st.caption(f"Chunk ID: {get_unit_id(chunk)}")
    if headings:
        st.caption("Heading: " + " › ".join(headings))
    branch_details = []
    for branch in ("dense", "sparse"):
        rank = candidate.metadata.get(f"{branch}_rank")
        score = candidate.metadata.get(f"{branch}_score")
        if rank is not None and score is not None:
            branch_details.append(f"{branch.title()}: rank {rank}, score {score:.6f}")
    if branch_details:
        st.caption(" · ".join(branch_details))
    render_text_content(chunk.page_content, content_view)


def render_candidate_set(
    candidate_set: CandidateSet,
    *,
    key_prefix: str = "retrieval",
) -> None:
    if not candidate_set.candidates:
        st.info("No retrieval candidates were returned.")
    else:
        render_item_panels(
            candidate_set.candidates,
            item_name="candidates",
            singular_name="a candidate",
            key_prefix=f"{key_prefix}_candidates",
            panel_renderer=_render_candidate_panel,
            label_formatter=lambda candidate, index: (
                f"Rank {index + 1} · score {candidate.score:.4f} · "
                f"chunk {get_chunk_index(candidate.chunk)} · "
                f"pages "
                f"{', '.join(map(str, get_page_numbers(candidate.chunk))) or '—'}"
            ),
            markdown_enabled=True,
        )
    details = st.expander(
        "Query details",
        expanded=False,
        key=f"{key_prefix}_query_details",
        type="compact",
        width="stretch",
        on_change="rerun",
    )
    with details:
        if details.open:
            st.write(candidate_set.query)


def _render_context_panel(
    item: tuple[Document, float | None],
    index: int,
    content_view: ContentView,
) -> None:
    chunk, score = item
    pages = get_page_numbers(chunk)
    headings = get_heading_path(chunk)
    source_block_ids = get_source_block_ids(chunk)
    score_label = f"{score:.4f}" if score is not None else "—"
    render_stat_strip(
        [
            ("Position", index + 1),
            ("Score", score_label),
            ("Chunk", get_chunk_index(chunk)),
            ("Pages", ", ".join(map(str, pages)) or "—"),
            ("Characters", f"{len(chunk.page_content):,}"),
        ]
    )
    st.caption(f"Chunk ID: {get_unit_id(chunk)}")
    if headings:
        st.caption("Heading: " + " › ".join(headings))
    st.caption("Source block IDs: " + ", ".join(source_block_ids))
    render_text_content(chunk.page_content, content_view)


def render_selected_context(
    context: SelectedContext,
    *,
    key_prefix: str = "context",
) -> None:
    if not context.chunks:
        st.info("No chunks were selected for the generation context.")
    else:
        scores = context.metadata.get("scores", [])
        items = [
            (chunk, scores[index] if index < len(scores) else None)
            for index, chunk in enumerate(context.chunks)
        ]
        render_item_panels(
            items,
            item_name="context chunks",
            singular_name="a context chunk",
            key_prefix=f"{key_prefix}_chunks",
            panel_renderer=_render_context_panel,
            label_formatter=lambda item, index: (
                f"Position {index + 1} · chunk {get_chunk_index(item[0])} · "
                f"{len(item[0].page_content):,} characters"
            ),
            markdown_enabled=True,
        )
    details = st.expander(
        "Query details",
        expanded=False,
        key=f"{key_prefix}_query_details",
        type="compact",
        width="stretch",
        on_change="rerun",
    )
    with details:
        if details.open:
            st.write(context.query)
