from __future__ import annotations

from types import SimpleNamespace

from src.models import Citation
from src.ui import app
from src.ui.steps import PIPELINE_GROUP_BY_KEY, PIPELINE_GROUPS


def test_pipeline_groups_preserve_the_complete_step_order() -> None:
    assert [(group.key, group.step_keys) for group in PIPELINE_GROUPS] == [
        (
            "indexing",
            ("loading", "normalization", "chunking", "embedding", "indexing"),
        ),
        (
            "retrieval",
            ("query_processing", "retrieval", "reranking", "context"),
        ),
        (
            "generation",
            ("prompt", "generation", "citation"),
        ),
    ]


def test_required_pipeline_groups_prepend_missing_upstream_groups(monkeypatch) -> None:
    session: dict[str, object] = {}
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))
    indexing = PIPELINE_GROUP_BY_KEY["indexing"]
    retrieval = PIPELINE_GROUP_BY_KEY["retrieval"]
    generation = PIPELINE_GROUP_BY_KEY["generation"]

    assert app._required_pipeline_groups(indexing) == (indexing,)
    assert app._required_pipeline_groups(retrieval) == (indexing, retrieval)
    assert app._required_pipeline_groups(generation) == (indexing, retrieval, generation)

    session["indexing_result"] = object()
    assert app._required_pipeline_groups(retrieval) == (retrieval,)
    assert app._required_pipeline_groups(generation) == (retrieval, generation)

    session["selected_context"] = object()
    assert app._required_pipeline_groups(generation) == (generation,)


def test_group_availability_checks_transitive_prerequisites(monkeypatch) -> None:
    session: dict[str, object] = {}
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))
    indexing = PIPELINE_GROUP_BY_KEY["indexing"]
    retrieval = PIPELINE_GROUP_BY_KEY["retrieval"]
    generation = PIPELINE_GROUP_BY_KEY["generation"]

    assert app._group_availability(
        indexing,
        source=None,
        query="",
        has_openai_key=False,
        retriever_name="dense",
        embedding_model="embedding-model",
        generation_model="generation-model",
    ) == (False, "Upload a PDF before running the required Indexing pipeline.")
    assert app._group_availability(
        indexing,
        source=object(),
        query="",
        has_openai_key=False,
        retriever_name="dense",
        embedding_model="embedding-model",
        generation_model="generation-model",
    ) == (False, "Set OPENAI_API_KEY before running the required Indexing pipeline.")
    assert app._group_availability(
        indexing,
        source=object(),
        query="",
        has_openai_key=True,
        retriever_name="dense",
        embedding_model="embedding-model",
        generation_model="generation-model",
    ) == (True, None)
    assert app._group_availability(
        indexing,
        source=object(),
        query="",
        has_openai_key=True,
        retriever_name="dense",
        embedding_model=" ",
        generation_model="generation-model",
    ) == (False, "Enter an embedding model.")

    assert app._group_availability(
        retrieval,
        source=object(),
        query="grounded question",
        has_openai_key=False,
        retriever_name="sparse",
        embedding_model="embedding-model",
        generation_model="generation-model",
    ) == (False, "Set OPENAI_API_KEY before running the required Indexing pipeline.")

    session["indexing_result"] = object()
    assert app._group_availability(
        retrieval,
        source=None,
        query="grounded question",
        has_openai_key=False,
        retriever_name="sparse",
        embedding_model="embedding-model",
        generation_model="generation-model",
    ) == (True, None)
    assert app._group_availability(
        retrieval,
        source=None,
        query="grounded question",
        has_openai_key=False,
        retriever_name="dense",
        embedding_model="embedding-model",
        generation_model="generation-model",
    ) == (False, "Set OPENAI_API_KEY for Dense or Hybrid retrieval.")

    session["selected_context"] = object()
    assert app._group_availability(
        generation,
        source=None,
        query="grounded question",
        has_openai_key=True,
        retriever_name="dense",
        embedding_model="embedding-model",
        generation_model="generation-model",
    ) == (True, None)
    assert app._group_availability(
        generation,
        source=None,
        query="grounded question",
        has_openai_key=True,
        retriever_name="dense",
        embedding_model="embedding-model",
        generation_model=" ",
    ) == (False, "Enter a generation model.")


def test_pipeline_group_runs_every_step_and_focuses_the_last(monkeypatch) -> None:
    group = PIPELINE_GROUP_BY_KEY["retrieval"]
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        app,
        "st",
        SimpleNamespace(session_state={"indexing_result": object()}),
    )

    def execute_step(**kwargs: object) -> SimpleNamespace:
        step = str(kwargs["step"])
        calls.append(("execute", step))
        return SimpleNamespace(output=f"{step} output", trace=f"{step} trace")

    monkeypatch.setattr(app, "_execute_step", execute_step)
    monkeypatch.setattr(app, "invalidate_from", lambda step: calls.append(("invalidate", step)))
    monkeypatch.setattr(
        app,
        "store_step_result",
        lambda step, output, trace: calls.append(("store", step, output, trace)),
    )
    monkeypatch.setattr(
        app,
        "_store_generation_result",
        lambda step, output: calls.append(("assemble", step, output)),
    )
    monkeypatch.setattr(app, "focus_detail", lambda step: calls.append(("focus", step)))

    failed_step = app._execute_pipeline_group(
        group=group,
        container=SimpleNamespace(),
        source=None,
        query="grounded question",
        top_k=5,
    )

    assert failed_step is None
    assert calls[0] == ("invalidate", "query_processing")
    assert [call[1] for call in calls if call[0] == "execute"] == list(group.step_keys)
    assert [call[1] for call in calls if call[0] == "store"] == list(group.step_keys)
    assert calls[-1] == ("focus", "context")


def test_pipeline_group_stops_on_failure_and_preserves_prior_results(monkeypatch) -> None:
    group = PIPELINE_GROUP_BY_KEY["retrieval"]
    stored_steps: list[str] = []
    focused_steps: list[str] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app,
        "st",
        SimpleNamespace(session_state={"indexing_result": object()}),
    )

    def execute_step(**kwargs: object) -> SimpleNamespace:
        step = str(kwargs["step"])
        if step == "reranking":
            raise RuntimeError("reranker failed")
        return SimpleNamespace(output=f"{step} output", trace=f"{step} trace")

    monkeypatch.setattr(app, "_execute_step", execute_step)
    monkeypatch.setattr(app, "invalidate_from", lambda step: None)
    monkeypatch.setattr(
        app,
        "store_step_result",
        lambda step, output, trace: stored_steps.append(step),
    )
    monkeypatch.setattr(app, "_store_generation_result", lambda step, output: None)
    monkeypatch.setattr(
        app,
        "store_step_error",
        lambda step, error: errors.append((step, str(error))),
    )
    monkeypatch.setattr(app, "focus_detail", focused_steps.append)

    failed_step = app._execute_pipeline_group(
        group=group,
        container=SimpleNamespace(),
        source=None,
        query="grounded question",
        top_k=5,
    )

    assert failed_step == "reranking"
    assert stored_steps == ["query_processing", "retrieval"]
    assert errors == [("reranking", "reranker failed")]
    assert focused_steps == ["reranking"]


def test_generation_group_runs_all_missing_upstream_steps(monkeypatch) -> None:
    group = PIPELINE_GROUP_BY_KEY["generation"]
    executed_steps: list[str] = []
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state={}))
    monkeypatch.setattr(
        app,
        "_execute_step",
        lambda **kwargs: (
            executed_steps.append(str(kwargs["step"]))
            or SimpleNamespace(output=kwargs["step"], trace=kwargs["step"])
        ),
    )
    monkeypatch.setattr(app, "invalidate_from", lambda step: None)
    monkeypatch.setattr(app, "store_step_result", lambda step, output, trace: None)
    monkeypatch.setattr(app, "_store_generation_result", lambda step, output: None)
    monkeypatch.setattr(app, "focus_detail", lambda step: None)

    failed_step = app._execute_pipeline_group(
        group=group,
        container=SimpleNamespace(),
        source=object(),
        query="grounded question",
        top_k=5,
    )

    assert failed_step is None
    assert executed_steps == [
        step for required_group in PIPELINE_GROUPS for step in required_group.step_keys
    ]


def test_runtime_configuration_callbacks_invalidate_the_affected_suffix(monkeypatch) -> None:
    invalidated: list[str] = []
    sidebar_focus: list[str] = []
    detail_focus: list[str] = []
    monkeypatch.setattr(app, "invalidate_from", invalidated.append)
    monkeypatch.setattr(app, "focus_sidebar", sidebar_focus.append)
    monkeypatch.setattr(app, "focus_detail", detail_focus.append)

    app._chunker_configuration_changed()
    app._embedding_configuration_changed()
    app._context_configuration_changed()
    app._generation_configuration_changed()

    assert invalidated == ["chunking", "embedding", "context", "generation"]
    assert sidebar_focus == ["chunking", "embedding", "context", "generation"]
    assert detail_focus == ["chunking", "embedding", "context", "generation"]


def test_citation_step_assembles_the_generation_result(monkeypatch) -> None:
    session = {"answer": "Grounded answer"}
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))
    citations = [Citation(chunk_id="chunk-1", document_id="doc-1", page_number=1)]

    app._store_generation_result("citation", citations)

    result = session["generation_result"]
    assert result.answer == "Grounded answer"
    assert result.citations == citations
