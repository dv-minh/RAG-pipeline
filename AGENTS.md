# Repository Guidelines

## Progressive Documentation Path

Read minimally; expand only when a shared boundary changes:

1. Start with `README.md` and `docs/README.md`.
2. Read `docs/architecture/overview.md` before changing dependencies, boundaries,
   configuration, bootstrap wiring, or UI-to-pipeline flow.
3. Use the route below; skip unrelated pipeline documents.

| Area | Required reading | Guardrail |
| --- | --- | --- |
| `src/models/` | `docs/architecture/data-models.md`, then `docs/architecture/contracts.md` | Stay provider-neutral; review every producer and consumer after field changes. |
| `src/m01_indexing/` | `docs/pipelines/m01-indexing.md`, `docs/architecture/contracts.md`, `docs/architecture/data-models.md` | Preserve identity across loading, normalization, chunking, embedding, and indexing. |
| `src/m02_retrieval/` | `docs/pipelines/m02-retrieval.md`, `docs/architecture/contracts.md`, `docs/architecture/data-models.md` | Process, retrieve, rerank, and select context; never generate. |
| `src/m03_generation/` | `docs/pipelines/m03-generation.md`, `docs/architecture/contracts.md`, `docs/architecture/data-models.md` | Build prompts, generate text, then cite from provenance. |
| `src/orchestration/` | `docs/pipelines/orchestration-cache.md`, `docs/architecture/data-models.md` | Fingerprint deterministically; verify Chroma state on cache hits. |
| New component | `docs/development/adding-component.md`, then its contract, models, and pipeline guide | Implement, version, export, test, wire, and document it. |
| `src/ui/` | `docs/architecture/overview.md` and the displayed pipeline guide | Render canonical values/traces; no RAG work. |
| `settings.py`/`bootstrap.py` | `docs/architecture/overview.md`, `.env.example`, affected pipeline guides | Centralize settings and concrete wiring. |

For cross-module changes, follow rows in execution order. Contract changes require all
related pipeline documents.

## Structure & Architecture Rules

This Python 3.11 modular monolith runs `m01_indexing`, `m02_retrieval`, then
`m03_generation`; `s01_`, `s02_`, etc. mark internal order. Shared code is in `models/`
and `orchestration/`; Streamlit code is in `ui/`.

Dependencies flow from models to contracts/implementations, pipelines, bootstrap, and
finally UI. Pipelines call contracts, not providers. Components return canonical models,
avoid downstream calls, and never expose vendor responses. Increase `version` when
output changes. Do not add speculative providers or abstractions.

## LangChain-First RAG Rule

Before implementing RAG behavior manually, inspect maintained LangChain or LangGraph
abstractions that address the requirement. Use an official component when it satisfies
the required behavior, provenance, and independently executable step boundaries.

Custom code is allowed for unsupported behavior and for application-specific identity,
observability, cache, or provider-boundary semantics. Document the reason in the affected
pipeline guide. Do not add wrappers that merely rename a LangChain API. Declare every
directly imported LangChain package as a direct project dependency.

## Commands, Style, and Tests

- `uv sync` - install; `Copy-Item .env.example .env` - configure locally.
- `uv run streamlit run streamlit_app.py` - run the visualizer.
- `uv run pytest` - test.
- `uv run ruff check .` and `uv run ruff format --check .` - validate style.

Use four spaces, type annotations, Ruff defaults, and a 100-character line limit. Name
tests `test_<behavior>()` in `test_<area>.py`. Replace scaffold skips as code becomes
functional; cover errors, provenance, contracts, and cache invalidation.

## Plan Files

Name files in `plan/` as `<sequence>_<feature_name>.md`. Start the sequence at `1`,
increment it by one, and write the short feature name in `snake_case`. All plan files must be written in English.

## Contributions & Security

Use imperative Conventional Commits, e.g. `feat(indexing): implement recursive chunker`.
PRs must describe the change, list checks, link issues, update affected docs, and include
UI screenshots. Never commit `.env`, keys, or generated `data/` files.
