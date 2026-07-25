from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from src.bootstrap import (
    DEFAULT_CONTEXT_MAX_CHARACTERS,
    DEFAULT_CONTEXT_MAX_CHUNKS,
    DEFAULT_FORMAT_AWARE_CHUNK_OVERLAP,
    DEFAULT_FORMAT_AWARE_CHUNK_SIZE,
    DEFAULT_FORMAT_AWARE_MIN_CHUNK_SIZE,
    DEFAULT_RECURSIVE_CHUNK_OVERLAP,
    DEFAULT_RECURSIVE_CHUNK_SIZE,
    AppContainer,
    build_app,
)
from src.models import DocumentSource, GenerationRequest, GenerationResult, StepResult
from src.settings import Settings
from src.ui.components import render_sidebar_step, render_step_detail
from src.ui.renderers.cards import render_compact_summary_styles
from src.ui.state import (
    OUTPUT_KEYS,
    clear_pipeline_state,
    focus_detail,
    focus_sidebar,
    initialize_expander_state,
    invalidate_from,
    store_step_error,
    store_step_result,
)
from src.ui.steps import (
    PIPELINE_GROUPS,
    STEP_BY_KEY,
    STEP_DEFINITIONS,
    PipelineGroupDefinition,
)

LOADER_OPTIONS = {
    "PyMuPDF": "pymupdf",
    "Marker PDF": "marker_pdf",
}
CHUNKER_OPTIONS = {
    "Recursive": "recursive",
    "Format-aware": "format_aware",
}
RETRIEVER_OPTIONS = {
    "Dense": "dense",
    "Sparse": "sparse",
    "Hybrid": "hybrid",
}


@st.cache_resource(show_spinner="Initializing pipeline components...")
def _get_container(
    loader_name: str,
    chunker_name: str,
    retriever_name: str,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int | None,
    embedding_model: str,
    context_max_chunks: int,
    context_max_characters: int,
    generation_model: str,
) -> AppContainer:
    return build_app(
        loader_name=loader_name,
        chunker_name=chunker_name,
        retriever_name=retriever_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
        embedding_model=embedding_model,
        context_max_chunks=context_max_chunks,
        context_max_characters=context_max_characters,
        generation_model=generation_model,
    )


def _document_source(uploaded_file: Any, container: AppContainer) -> DocumentSource:
    content = uploaded_file.getvalue()
    document_id = hashlib.sha256(content).hexdigest()
    path = container.settings.upload_dir / f"{document_id}.pdf"
    if not path.exists():
        path.write_bytes(content)
    return DocumentSource(
        document_id=document_id,
        uri=path,
        file_name=uploaded_file.name,
        mime_type=uploaded_file.type or "application/pdf",
        metadata={"original_file_name": uploaded_file.name, "size_bytes": len(content)},
    )


def _source_configuration_changed() -> None:
    clear_pipeline_state()


def _chunker_configuration_changed() -> None:
    invalidate_from("chunking")
    focus_sidebar("chunking")
    focus_detail("chunking")


def _chunk_configuration_keys(chunker_label: str) -> tuple[str, str, str | None]:
    if CHUNKER_OPTIONS[chunker_label] == "format_aware":
        return (
            "format_aware_chunk_size",
            "format_aware_chunk_overlap",
            "format_aware_min_chunk_size",
        )
    return "recursive_chunk_size", "recursive_chunk_overlap", None


def _chunk_widget_key(configuration_key: str) -> str:
    return f"_{configuration_key}_input"


def _chunk_size_configuration_changed(chunker_label: str) -> None:
    size_key, overlap_key, minimum_key = _chunk_configuration_keys(chunker_label)
    active_keys = [size_key, overlap_key]
    if minimum_key is not None:
        active_keys.append(minimum_key)
    for configuration_key in active_keys:
        widget_key = _chunk_widget_key(configuration_key)
        if widget_key in st.session_state:
            st.session_state[configuration_key] = int(st.session_state[widget_key])

    chunk_size = int(st.session_state[size_key])
    st.session_state[overlap_key] = min(
        int(st.session_state[overlap_key]),
        chunk_size - 1,
    )
    if minimum_key is not None:
        st.session_state[minimum_key] = min(
            int(st.session_state[minimum_key]),
            chunk_size,
        )
    for configuration_key in active_keys:
        widget_key = _chunk_widget_key(configuration_key)
        if widget_key in st.session_state:
            st.session_state[widget_key] = st.session_state[configuration_key]
    _chunker_configuration_changed()


def _embedding_configuration_changed() -> None:
    invalidate_from("embedding")
    focus_sidebar("embedding")
    focus_detail("embedding")


def _query_configuration_changed() -> None:
    invalidate_from("query_processing")
    focus_sidebar("query_processing")
    focus_detail("query_processing")


def _top_k_configuration_changed() -> None:
    invalidate_from("retrieval")
    focus_sidebar("retrieval")
    focus_detail("retrieval")


def _retriever_configuration_changed() -> None:
    invalidate_from("retrieval")
    focus_sidebar("retrieval")
    focus_detail("retrieval")


def _context_configuration_changed() -> None:
    invalidate_from("context")
    focus_sidebar("context")
    focus_detail("context")


def _generation_configuration_changed() -> None:
    invalidate_from("generation")
    focus_sidebar("generation")
    focus_detail("generation")


def _availability(
    step: str,
    *,
    source: DocumentSource | None,
    query: str,
    has_openai_key: bool,
    retriever_name: str,
    embedding_model: str,
    generation_model: str,
) -> tuple[bool, str | None]:
    loaded_document = st.session_state.get("loaded_document")
    normalized_document = st.session_state.get("normalized_document")
    chunk_set = st.session_state.get("chunk_set")
    embedding_set = st.session_state.get("embedding_set")
    query_set = st.session_state.get("query_set")
    candidate_set = st.session_state.get("candidate_set")
    reranked_set = st.session_state.get("reranked_set")
    selected_context = st.session_state.get("selected_context")
    prompt = st.session_state.get("prompt")
    answer = st.session_state.get("answer")

    if step == "loading":
        return (source is not None, None if source is not None else "Upload a PDF first.")
    if step == "normalization":
        return (
            loaded_document is not None,
            None if loaded_document is not None else "Run Load first.",
        )
    if step == "chunking":
        ready = bool(normalized_document and normalized_document.blocks)
        return (
            ready,
            None if ready else "Run Normalize and ensure the document contains text.",
        )
    if step == "embedding":
        if not embedding_model.strip():
            return False, "Enter an embedding model."
        if not has_openai_key:
            return False, "Set OPENAI_API_KEY to enable embeddings."
        ready = bool(chunk_set and chunk_set.chunks)
        return ready, None if ready else "Run Chunk first."
    if step == "indexing":
        ready = chunk_set is not None and embedding_set is not None
        return ready, None if ready else "Run Embed first."
    if step == "query_processing":
        index_ready = st.session_state.get("indexing_result") is not None
        if not index_ready:
            return False, "Run Index first."
        if not query.strip():
            return False, "Enter a query."
        return True, None
    if step == "retrieval":
        if retriever_name in {"dense", "hybrid"} and not has_openai_key:
            return False, "Set OPENAI_API_KEY to embed the query."
        return query_set is not None, None if query_set is not None else "Run Process Query first."
    if step == "reranking":
        return (
            candidate_set is not None,
            None if candidate_set is not None else "Run Retrieve first.",
        )
    if step == "context":
        return (
            reranked_set is not None,
            None if reranked_set is not None else "Run Rerank first.",
        )
    if step == "prompt":
        return (
            selected_context is not None,
            None if selected_context is not None else "Run Build Context first.",
        )
    if step == "generation":
        if not generation_model.strip():
            return False, "Enter a generation model."
        if not has_openai_key:
            return False, "Set OPENAI_API_KEY to generate an answer."
        return prompt is not None, None if prompt is not None else "Run Build Prompt first."
    if step == "citation":
        ready = answer is not None and selected_context is not None
        return ready, None if ready else "Run Generate first."
    raise ValueError(f"Unknown pipeline step: {step}")


def _required_pipeline_groups(
    target_group: PipelineGroupDefinition,
) -> tuple[PipelineGroupDefinition, ...]:
    target_index = PIPELINE_GROUPS.index(target_group)
    start_index = target_index
    if target_index >= 1 and st.session_state.get("indexing_result") is None:
        start_index = 0
    elif target_index == 2 and st.session_state.get("selected_context") is None:
        start_index = 1
    return PIPELINE_GROUPS[start_index : target_index + 1]


def _group_availability(
    target_group: PipelineGroupDefinition,
    *,
    source: DocumentSource | None,
    query: str,
    has_openai_key: bool,
    retriever_name: str,
    embedding_model: str,
    generation_model: str,
) -> tuple[bool, str | None]:
    required_groups = _required_pipeline_groups(target_group)
    required_keys = {group.key for group in required_groups}

    if "retrieval" in required_keys and not query.strip():
        return False, "Enter a query before running Retrieval."
    if target_group.key == "generation" and not query.strip():
        return False, "Enter a query before running Generation."
    if "generation" in required_keys and not generation_model.strip():
        return False, "Enter a generation model."
    if "indexing" in required_keys:
        if source is None:
            return False, "Upload a PDF before running the required Indexing pipeline."
        if not embedding_model.strip():
            return False, "Enter an embedding model."
        if not has_openai_key:
            return False, "Set OPENAI_API_KEY before running the required Indexing pipeline."
    if (
        "retrieval" in required_keys
        and retriever_name in {"dense", "hybrid"}
        and not has_openai_key
    ):
        return False, "Set OPENAI_API_KEY for Dense or Hybrid retrieval."
    if "generation" in required_keys and not has_openai_key:
        return False, "Set OPENAI_API_KEY before running Generation."
    return True, None


def _execute_step(
    *,
    step: str,
    container: AppContainer,
    source: DocumentSource | None,
    query: str,
    top_k: int,
) -> StepResult[Any]:
    if step == "loading" and source is not None:
        return container.indexing_pipeline.load(source)
    if step == "normalization":
        return container.indexing_pipeline.normalize(st.session_state["loaded_document"])
    if step == "chunking":
        return container.indexing_pipeline.chunk(st.session_state["normalized_document"])
    if step == "embedding":
        return container.indexing_pipeline.embed(st.session_state["chunk_set"])
    if step == "indexing":
        return container.indexing_pipeline.write_index(
            st.session_state["chunk_set"],
            st.session_state["embedding_set"],
        )
    if step == "query_processing":
        return container.retrieval_pipeline.process_query(query)
    if step == "retrieval":
        return container.retrieval_pipeline.retrieve(st.session_state["query_set"], top_k)
    if step == "reranking":
        return container.retrieval_pipeline.rerank(
            query,
            st.session_state["candidate_set"],
        )
    if step == "context":
        return container.retrieval_pipeline.build_context(st.session_state["reranked_set"])
    if step == "prompt":
        request = GenerationRequest(
            query=query,
            context=st.session_state["selected_context"],
        )
        return container.generation_pipeline.build_prompt(request)
    if step == "generation":
        return container.generation_pipeline.generate(st.session_state["prompt"])
    if step == "citation":
        return container.generation_pipeline.build_citations(st.session_state["selected_context"])
    raise RuntimeError(f"Step {step} is not ready to run.")


def _store_generation_result(step: str, output: Any) -> None:
    if step == "citation":
        st.session_state["generation_result"] = GenerationResult(
            answer=st.session_state["answer"],
            citations=output,
        )


def _execute_pipeline_group(
    *,
    group: PipelineGroupDefinition,
    container: AppContainer,
    source: DocumentSource | None,
    query: str,
    top_k: int,
) -> str | None:
    required_groups = _required_pipeline_groups(group)
    invalidate_from(required_groups[0].step_keys[0])
    for required_group in required_groups:
        for step in required_group.step_keys:
            try:
                result = _execute_step(
                    step=step,
                    container=container,
                    source=source,
                    query=query,
                    top_k=top_k,
                )
            except Exception as exc:  # noqa: BLE001 - the UI is the application error boundary
                store_step_error(step, exc)
                focus_detail(step)
                return step

            store_step_result(step, result.output, result.trace)
            _store_generation_result(step, result.output)
    focus_detail(group.step_keys[-1])
    return None


def _initialize_ui_state(settings: Settings) -> None:
    st.session_state.setdefault("upload_nonce", 0)
    st.session_state.setdefault("loader_label", "PyMuPDF")
    st.session_state.setdefault("chunker_label", "Recursive")
    st.session_state.setdefault("retriever_label", "Dense")
    st.session_state.setdefault("query_text", "")
    st.session_state.setdefault("top_k", 5)
    st.session_state.setdefault("recursive_chunk_size", DEFAULT_RECURSIVE_CHUNK_SIZE)
    st.session_state.setdefault("recursive_chunk_overlap", DEFAULT_RECURSIVE_CHUNK_OVERLAP)
    st.session_state.setdefault("format_aware_chunk_size", DEFAULT_FORMAT_AWARE_CHUNK_SIZE)
    st.session_state.setdefault(
        "format_aware_chunk_overlap",
        DEFAULT_FORMAT_AWARE_CHUNK_OVERLAP,
    )
    st.session_state.setdefault(
        "format_aware_min_chunk_size",
        DEFAULT_FORMAT_AWARE_MIN_CHUNK_SIZE,
    )
    st.session_state.setdefault("embedding_model", settings.openai_embedding_model)
    st.session_state.setdefault("context_max_chunks", DEFAULT_CONTEXT_MAX_CHUNKS)
    st.session_state.setdefault(
        "context_max_characters",
        DEFAULT_CONTEXT_MAX_CHARACTERS,
    )
    st.session_state.setdefault("generation_model", settings.openai_generation_model)
    initialize_expander_state()


def run_app() -> None:
    st.set_page_config(page_title="Modular RAG Visualizer", layout="wide")
    default_settings = Settings.from_env()
    _initialize_ui_state(default_settings)
    render_compact_summary_styles(st.session_state["selected_step"])

    loader_name = LOADER_OPTIONS[st.session_state["loader_label"]]
    chunker_name = CHUNKER_OPTIONS[st.session_state["chunker_label"]]
    retriever_name = RETRIEVER_OPTIONS[st.session_state["retriever_label"]]
    chunk_size_key, chunk_overlap_key, minimum_chunk_size_key = _chunk_configuration_keys(
        st.session_state["chunker_label"]
    )
    chunk_size = int(st.session_state[chunk_size_key])
    chunk_overlap = int(st.session_state[chunk_overlap_key])
    min_chunk_size = (
        int(st.session_state[minimum_chunk_size_key])
        if minimum_chunk_size_key is not None
        else None
    )
    embedding_model = str(st.session_state["embedding_model"])
    generation_model = str(st.session_state["generation_model"])
    effective_embedding_model = embedding_model.strip() or default_settings.openai_embedding_model
    effective_generation_model = (
        generation_model.strip() or default_settings.openai_generation_model
    )
    container = _get_container(
        loader_name,
        chunker_name,
        retriever_name,
        chunk_size,
        chunk_overlap,
        min_chunk_size,
        effective_embedding_model,
        int(st.session_state["context_max_chunks"]),
        int(st.session_state["context_max_characters"]),
        effective_generation_model,
    )
    has_openai_key = bool(container.settings.openai_api_key)
    st.session_state["_generation_model"] = generation_model

    upload_key = f"pdf_upload_{st.session_state['upload_nonce']}"
    uploaded_file = st.session_state.get(upload_key)
    source = _document_source(uploaded_file, container) if uploaded_file is not None else None
    ui_values: dict[str, Any] = {
        "source": source,
        "query": st.session_state["query_text"],
        "top_k": int(st.session_state["top_k"]),
    }
    availability_by_step: dict[str, tuple[bool, str | None]] = {}
    run_step: str | None = None
    run_group: PipelineGroupDefinition | None = None

    with st.sidebar:
        st.header("Pipeline")
        st.caption("Configure, run, and inspect each step independently.")
        if st.button("Reset pipeline", use_container_width=True):
            clear_pipeline_state()
            st.session_state["upload_nonce"] += 1
            st.rerun()
        if st.button("Clear cache", use_container_width=True):
            try:
                removed = container.cache.clear()
            except OSError as exc:
                st.error(f"Could not clear cache: {exc}")
            else:
                clear_pipeline_state()
                st.success(f"Cleared {removed} cache entries.")

        current_group: str | None = None
        for definition in STEP_DEFINITIONS:
            if definition.group != current_group:
                current_group = definition.group
                group = next(group for group in PIPELINE_GROUPS if group.title == current_group)
                group_enabled, group_disabled_reason = _group_availability(
                    group,
                    source=ui_values["source"],
                    query=str(ui_values["query"]),
                    has_openai_key=has_openai_key,
                    retriever_name=retriever_name,
                    embedding_model=embedding_model,
                    generation_model=generation_model,
                )
                with st.container(key=f"pipeline_group_{group.key}"):
                    st.markdown(f"### {group.title}")
                    if st.button(
                        f"Run {group.title}",
                        key=f"run_group_{group.key}",
                        disabled=not group_enabled,
                        type="primary",
                        use_container_width=True,
                    ):
                        run_group = group
                    if not group_enabled and group_disabled_reason:
                        st.caption(group_disabled_reason)

            def render_settings(step: str = definition.key) -> None:
                if step in {
                    "loading",
                    "chunking",
                    "embedding",
                    "query_processing",
                    "retrieval",
                    "context",
                    "generation",
                }:
                    st.markdown("**Configuration**")

                if step == "loading":
                    loader_label = st.selectbox(
                        "Loader",
                        list(LOADER_OPTIONS),
                        key="loader_label",
                        on_change=_source_configuration_changed,
                    )
                    uploaded_file = st.file_uploader(
                        "PDF file",
                        type=["pdf"],
                        key=upload_key,
                        on_change=_source_configuration_changed,
                    )
                    if uploaded_file is not None:
                        ui_values["source"] = _document_source(uploaded_file, container)
                    st.caption(f"Implementation: {LOADER_OPTIONS[loader_label]}")
                elif step == "chunking":
                    chunker_label = st.selectbox(
                        "Chunker",
                        list(CHUNKER_OPTIONS),
                        key="chunker_label",
                        on_change=_chunker_configuration_changed,
                    )
                    size_key, overlap_key, minimum_key = _chunk_configuration_keys(chunker_label)
                    size_widget_key = _chunk_widget_key(size_key)
                    overlap_widget_key = _chunk_widget_key(overlap_key)
                    st.session_state.setdefault(
                        size_widget_key,
                        st.session_state[size_key],
                    )
                    st.session_state.setdefault(
                        overlap_widget_key,
                        st.session_state[overlap_key],
                    )
                    st.number_input(
                        "Chunk Size",
                        min_value=100,
                        max_value=20_000,
                        step=50,
                        key=size_widget_key,
                        on_change=_chunk_size_configuration_changed,
                        args=(chunker_label,),
                    )
                    st.number_input(
                        "Chunk Overlap",
                        min_value=0,
                        max_value=int(st.session_state[size_key]) - 1,
                        step=25,
                        key=overlap_widget_key,
                        on_change=_chunk_size_configuration_changed,
                        args=(chunker_label,),
                    )
                    if minimum_key is not None:
                        minimum_widget_key = _chunk_widget_key(minimum_key)
                        st.session_state.setdefault(
                            minimum_widget_key,
                            st.session_state[minimum_key],
                        )
                        st.number_input(
                            "Minimum Chunk Size",
                            min_value=1,
                            max_value=int(st.session_state[size_key]),
                            step=25,
                            key=minimum_widget_key,
                            on_change=_chunk_size_configuration_changed,
                            args=(chunker_label,),
                        )
                elif step == "embedding":
                    st.text_input(
                        "Embedding Model",
                        key="embedding_model",
                        on_change=_embedding_configuration_changed,
                    )
                    st.caption("API key configured" if has_openai_key else "API key missing")
                elif step == "indexing":
                    st.caption(f"Collection: {container.indexing_pipeline.index.collection_name}")
                elif step == "query_processing":
                    ui_values["query"] = st.text_input(
                        "Query",
                        key="query_text",
                        on_change=_query_configuration_changed,
                    )
                elif step == "retrieval":
                    retriever_label = st.selectbox(
                        "Retriever",
                        list(RETRIEVER_OPTIONS),
                        key="retriever_label",
                        on_change=_retriever_configuration_changed,
                    )
                    ui_values["top_k"] = int(
                        st.number_input(
                            "Top K",
                            min_value=1,
                            max_value=50,
                            key="top_k",
                            on_change=_top_k_configuration_changed,
                        )
                    )
                    selected_retriever = RETRIEVER_OPTIONS[retriever_label]
                    if selected_retriever == "sparse":
                        st.caption("Local BM25 over canonical Chroma chunks")
                    elif selected_retriever == "hybrid":
                        st.caption("Dense + sparse weighted RRF · 50/50")
                    else:
                        st.caption("OpenAI query embedding + Chroma cosine search")
                elif step == "context":
                    st.number_input(
                        "Max Context Chunks",
                        min_value=1,
                        max_value=50,
                        step=1,
                        key="context_max_chunks",
                        on_change=_context_configuration_changed,
                    )
                    st.number_input(
                        "Max Context Characters",
                        min_value=1_000,
                        max_value=200_000,
                        step=1_000,
                        key="context_max_characters",
                        on_change=_context_configuration_changed,
                    )
                elif step == "generation":
                    st.text_input(
                        "Generation Model",
                        key="generation_model",
                        on_change=_generation_configuration_changed,
                    )
                    st.caption("API key configured" if has_openai_key else "API key missing")

            def availability(step: str = definition.key) -> tuple[bool, str | None]:
                return _availability(
                    step,
                    source=ui_values["source"],
                    query=str(ui_values["query"]),
                    has_openai_key=has_openai_key,
                    retriever_name=retriever_name,
                    embedding_model=embedding_model,
                    generation_model=generation_model,
                )

            trace = st.session_state.get("step_traces", {}).get(definition.key)
            result = render_sidebar_step(
                step=definition.key,
                number=definition.number,
                title=definition.title,
                has_output=definition.output_key in st.session_state,
                has_error=definition.key in st.session_state.get("step_errors", {}),
                cache_hit=bool(trace and trace.cache_hit),
                availability=availability,
                settings_renderer=render_settings,
            )
            availability_by_step[definition.key] = (
                result.enabled,
                result.disabled_reason,
            )
            if result.run_clicked:
                run_step = definition.key
            if result.view_clicked:
                focus_detail(definition.key)

    if run_group is not None:
        group_sequence = _required_pipeline_groups(run_group)
        sequence_label = " → ".join(group.title for group in group_sequence)
        with st.spinner(f"Running {sequence_label}..."):
            _execute_pipeline_group(
                group=run_group,
                container=container,
                source=ui_values["source"],
                query=str(ui_values["query"]),
                top_k=int(ui_values["top_k"]),
            )
        st.rerun()

    if run_step is not None:
        focus_detail(run_step)
        invalidate_from(run_step)
        try:
            with st.spinner(f"Running {STEP_BY_KEY[run_step].title}..."):
                result = _execute_step(
                    step=run_step,
                    container=container,
                    source=ui_values["source"],
                    query=str(ui_values["query"]),
                    top_k=int(ui_values["top_k"]),
                )
            store_step_result(run_step, result.output, result.trace)
            _store_generation_result(run_step, result.output)
        except Exception as exc:  # noqa: BLE001 - the UI is the application error boundary
            store_step_error(run_step, exc)
        st.rerun()

    st.title("Modular RAG Visualizer")
    st.caption("Expand pipeline steps to compare canonical outputs and execution details.")

    for definition in STEP_DEFINITIONS:
        ready, waiting_reason = availability_by_step[definition.key]
        render_step_detail(
            definition,
            output=st.session_state.get(OUTPUT_KEYS[definition.key]),
            trace=st.session_state.get("step_traces", {}).get(definition.key),
            error=st.session_state.get("step_errors", {}).get(definition.key),
            ready=ready,
            waiting_reason=waiting_reason,
        )
