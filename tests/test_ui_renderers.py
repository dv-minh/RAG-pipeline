from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.models import (
    CandidateSet,
    ChunkSet,
    Citation,
    EmbeddingRecord,
    EmbeddingSet,
    IndexingResult,
    RetrievalCandidate,
    SearchQuerySet,
    SelectedContext,
    StepTrace,
    StructuredDocument,
    create_block_document,
    create_chunk_document,
)
from src.ui.renderers.cards import DEFAULT_PANEL_LIMIT, visible_items
from src.ui.renderers.document import build_document_summary
from src.ui.steps import STEP_BY_KEY


def test_document_summary_keeps_loader_page_count_for_empty_document() -> None:
    document = StructuredDocument(
        document_id="doc-1",
        blocks=[],
        loader="pymupdf",
        metadata={"page_count": 7},
    )

    assert build_document_summary(document) == {
        "pdf_pages": 7,
        "pages_with_text": 0,
        "blocks": 0,
        "characters": 0,
        "loader": "pymupdf",
    }


def test_document_summary_distinguishes_pdf_pages_from_pages_with_text() -> None:
    document = StructuredDocument(
        document_id="doc-1",
        blocks=[
            create_block_document(
                block_id="b1",
                document_id="doc-1",
                content="First",
                page_number=1,
            ),
            create_block_document(
                block_id="b2",
                document_id="doc-1",
                content="Second",
                page_number=3,
            ),
        ],
        loader="marker_pdf",
        metadata={"page_count": 5},
    )

    summary = build_document_summary(document)

    assert summary["pdf_pages"] == 5
    assert summary["pages_with_text"] == 2
    assert summary["characters"] == 11


def test_visible_items_limits_default_panel_list_to_twenty() -> None:
    items = list(range(DEFAULT_PANEL_LIMIT + 5))

    assert list(visible_items(items)) == list(range(DEFAULT_PANEL_LIMIT))


def test_user_facing_renderers_do_not_use_large_tabular_or_metric_layouts() -> None:
    renderer_dir = Path("src/ui/renderers")
    renderer_sources = [path.read_text(encoding="utf-8") for path in renderer_dir.glob("*.py")]

    assert all("st.dataframe" not in source for source in renderer_sources)
    assert all("st.table" not in source for source in renderer_sources)
    assert all(".metric(" not in source for source in renderer_sources)


def test_compact_stats_and_property_grid_keep_values_and_tooltips() -> None:
    app = AppTest.from_string(
        """
from src.ui.renderers.cards import render_property_grid, render_stat_strip

render_stat_strip([("Execution", "Cache hit"), ("Duration", "0.77 ms")])
render_property_grid([
    ("Document ID", "Stable identity used throughout the pipeline.", "abc123"),
    ("File size", "Size of the uploaded source file.", "2.9 MB"),
])
"""
    ).run()

    assert not app.exception
    assert not app.table
    assert not app.metric
    assert [caption.value for caption in app.caption] == [
        "Execution",
        "Duration",
        "Document ID",
        "File size",
    ]
    assert [caption.help for caption in app.caption] == [
        "",
        "",
        "Stable identity used throughout the pipeline.",
        "Size of the uploaded source file.",
    ]
    assert [markdown.value for markdown in app.markdown] == [
        "**Cache hit**",
        "**0.77 ms**",
        "**abc123**",
        "**2.9 MB**",
    ]


def test_compact_summary_renders_execution_then_output_metrics() -> None:
    app = AppTest.from_string(
        """
from src.ui.renderers.cards import render_compact_summary

render_compact_summary(
    [
        ("Execution", "Executed"),
        ("Implementation", "marker_pdf"),
        ("Version", "3"),
        ("Duration", "1.25 ms"),
    ],
    [
        ("PDF pages", 5),
        ("Blocks", 1),
        ("Characters", "7,412"),
    ],
    key_prefix="loading",
)
"""
    ).run()

    assert not app.exception
    assert [caption.value for caption in app.caption] == [
        "Execution",
        "Implementation",
        "Version",
        "Duration",
        "PDF pages",
        "Blocks",
        "Characters",
    ]


def test_all_steps_define_at_most_five_specific_summary_metrics() -> None:
    document_before = StructuredDocument(
        document_id="doc-1",
        loader="marker_pdf",
        blocks=[
            create_block_document(block_id="b1", document_id="doc-1", content="Before"),
            create_block_document(block_id="b2", document_id="doc-1", content=""),
        ],
        metadata={"page_count": 2},
    )
    document_after = StructuredDocument(
        document_id="doc-1",
        loader="marker_pdf",
        blocks=[create_block_document(block_id="b1", document_id="doc-1", content="Before")],
        metadata={"page_count": 2},
    )
    chunk = create_chunk_document(
        chunk_id="chunk-1",
        document_id="doc-1",
        content="Grounded content",
        index=0,
        source_block_ids=["b1"],
        strategy="recursive",
    )
    chunk_set = ChunkSet(
        chunks=[chunk],
        strategy="recursive",
        metadata={"chunk_size": 800, "chunk_overlap": 100},
    )
    embedding_set = EmbeddingSet(
        records=[EmbeddingRecord("chunk-1", [0.1, 0.2])],
        model="embedding-model",
        dimensions=2,
        metadata={"batch_size": 100},
    )
    candidate_set = CandidateSet(
        candidates=[RetrievalCandidate(chunk, 0.9, "dense")],
        query="What is grounded?",
    )
    context = SelectedContext(
        query="What is grounded?",
        chunks=[chunk],
        metadata={
            "character_count": len(chunk.page_content),
            "max_chunks": 5,
            "max_characters": 12_000,
        },
    )
    cases = {
        "loading": (
            document_after,
            None,
            ["PDF pages", "Blocks", "Characters"],
        ),
        "normalization": (
            document_after,
            document_before,
            ["Blocks", "Characters", "Empty blocks removed"],
        ),
        "chunking": (
            chunk_set,
            None,
            ["Chunks", "Strategy", "Average chars", "Min–max chars", "Size / overlap"],
        ),
        "embedding": (
            embedding_set,
            None,
            ["Vectors", "Dimensions", "Model", "Batch size"],
        ),
        "indexing": (
            IndexingResult(
                collection_name="documents",
                document_id="doc-1",
                chunk_count=1,
                metadata={"dimensions": 2},
            ),
            None,
            ["Indexed chunks", "Collection", "Dimensions"],
        ),
        "query_processing": (
            SearchQuerySet("Question?", ["Question?"]),
            None,
            ["Processed queries", "Strategy", "Changed", "Original characters"],
        ),
        "retrieval": (
            candidate_set,
            None,
            ["Candidates", "Retriever", "Top score", "Query characters"],
        ),
        "reranking": (
            candidate_set,
            None,
            ["Candidates", "Retriever", "Top score", "Query characters"],
        ),
        "context": (
            context,
            None,
            ["Selected chunks", "Characters", "Chunk limit", "Character limit"],
        ),
        "prompt": (
            "Question\nContext",
            None,
            ["Characters", "Lines"],
        ),
        "generation": (
            "Grounded answer",
            None,
            ["Characters", "Model"],
        ),
        "citation": (
            [Citation("chunk-1", "doc-1", page_number=1)],
            None,
            ["Citations", "Referenced pages", "Referenced documents"],
        ),
    }

    assert set(cases) == set(STEP_BY_KEY)
    for key, (output, trace_input, expected_labels) in cases.items():
        trace = StepTrace(
            step=key,
            implementation="test",
            version="1",
            cache_hit=False,
            input=trace_input,
            output=output,
        )
        summary = STEP_BY_KEY[key].summary_builder(output, trace)

        assert [label for label, _ in summary] == expected_labels
        assert len(summary) <= 5


def test_item_panels_limit_items_and_share_markdown_view_with_inspector() -> None:
    app = AppTest.from_string(
        """
from src.ui.renderers.cards import render_item_panels, render_text_content

def render_item(item, index, content_view):
    render_text_content(item, content_view)

render_item_panels(
    [f"# Item {index}" for index in range(25)],
    item_name="items",
    singular_name="an item",
    key_prefix="test_items",
    panel_renderer=render_item,
    label_formatter=lambda item, index: f"Item {index + 1}",
    markdown_enabled=True,
)
"""
    ).run()

    assert not app.exception
    assert len(app.expander) == DEFAULT_PANEL_LIMIT
    assert app.segmented_control[0].value == "Plain text"
    assert app.selectbox[0].value is None
    assert "first 20 of 25" in app.caption[0].value

    app.selectbox[0].select_index(20)
    app = app.run()

    assert app.expander[-1].label == "Inspection · Item 21"
    assert app.code[-1].value == "# Item 20"

    app.segmented_control[0].set_value("Rendered Markdown")
    app = app.run()

    assert not app.code
    assert app.markdown[-1].value == "# Item 20"


def test_non_text_item_panels_do_not_render_markdown_control() -> None:
    app = AppTest.from_string(
        """
import streamlit as st
from src.ui.renderers.cards import render_item_panels

def render_item(item, index, content_view):
    st.write(item)

render_item_panels(
    ["vector-id"],
    item_name="vectors",
    singular_name="a vector",
    key_prefix="test_vectors",
    panel_renderer=render_item,
    label_formatter=lambda item, index: f"Vector {index + 1}",
)
"""
    ).run()

    assert not app.exception
    assert len(app.expander) == 1
    assert not app.segmented_control


def test_document_renderer_prioritizes_blocks_and_keeps_details_closed() -> None:
    document_id = "00959c76157c7845678291b746b1a74f5c6cfee11ec9350b827db545d70a3658"
    app = AppTest.from_string(
        f"""
from src.models import StructuredDocument, create_block_document
from src.ui.renderers.document import render_structured_document

document = StructuredDocument(
    document_id="{document_id}",
    loader="marker_pdf",
    blocks=[
        create_block_document(
            block_id="{document_id}:marker",
            document_id="{document_id}",
            content="# Heading\\n\\nBody",
            block_type="markdown",
        )
    ],
    metadata={{
        "page_count": 2,
        "file_name": "a_very_long_document_file_name_that_should_remain_readable.pdf",
        "mime_type": "application/pdf",
        "size_bytes": 1024,
    }},
)
render_structured_document(document, key_prefix="loading")
"""
    ).run()

    assert not app.exception
    assert not app.metric
    assert not app.table
    assert [expander.label for expander in app.expander] == [
        "Block 1 · page — · markdown · 15 characters",
        "Document details",
    ]
    assert app.segmented_control[0].value == "Plain text"
    assert app.code[0].value == "# Heading\n\nBody"
    assert "File name" not in [caption.value for caption in app.caption]

    app.session_state["loading_document_details"] = True
    app = app.run()

    caption_values = [caption.value for caption in app.caption]
    property_offset = caption_values.index("File name")
    assert caption_values[property_offset : property_offset + 5] == [
        "File name",
        "Document ID",
        "MIME type",
        "File size",
        "Block format",
    ]
    assert app.caption[property_offset].help == "Original uploaded PDF name."
    assert (
        app.caption[property_offset + 1].help
        == "Stable SHA-256 identity used throughout the pipeline."
    )
    assert (
        "**a\\_very\\_long\\_document\\_file\\_name\\_that\\_should\\_remain\\_readable.pdf**"
        in [markdown.value for markdown in app.markdown]
    )
    assert "**00959c76…d70a3658**" in [markdown.value for markdown in app.markdown]
    assert app.code[-1].value == document_id


def test_open_step_detail_supports_compact_summary_and_nested_panels() -> None:
    app = AppTest.from_string(
        """
import streamlit as st
from src.models import StepTrace, StructuredDocument, create_block_document
from src.ui.components.step_detail import render_step_detail
from src.ui.state import detail_expander_key
from src.ui.steps import STEP_BY_KEY

document = StructuredDocument(
    document_id="doc-1",
    loader="marker_pdf",
    blocks=[
        create_block_document(
            block_id="doc-1:marker",
            document_id="doc-1",
            content="# Heading\\n\\nBody",
            block_type="markdown",
        )
    ],
    metadata={"page_count": 1},
)
trace = StepTrace(
    step="loading",
    implementation="marker_pdf",
    version="3",
    cache_hit=True,
    input=None,
    output=document,
    metadata={"duration_ms": 1.25},
)
st.session_state[detail_expander_key("loading")] = True
render_step_detail(STEP_BY_KEY["loading"], output=document, trace=trace, ready=True)
"""
    ).run()

    assert not app.exception
    assert not app.metric
    assert not app.table
    assert len(app.expander) == 3
    assert app.expander[0].label == "1. Load · Cache hit"
    assert app.expander[1].label == "Block 1 · page — · markdown · 15 characters"
    assert app.expander[2].label == "Document details"
    assert [caption.value for caption in app.caption][1:8] == [
        "Execution",
        "Implementation",
        "Version",
        "Duration",
        "PDF pages",
        "Blocks",
        "Characters",
    ]
