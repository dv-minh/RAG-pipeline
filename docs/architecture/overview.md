# Architecture Overview

## Goal

Build a local Streamlit application that visualizes the input and output of each
Retrieval-Augmented Generation step.

The architecture should make it possible to replace a loader, chunker, embedder,
index, retriever or generator without changing the surrounding pipeline flow.

## Modules

```text
m01_indexing   DocumentSource -> searchable index
m02_retrieval  query -> SelectedContext
m03_generation GenerationRequest -> answer + citations
```

Shared areas:

```text
models/         Canonical data exchanged between modules
orchestration/  Step execution, fingerprint, cache and trace
ui/             Streamlit layout, reusable components and model renderers
bootstrap.py    Concrete dependency wiring
settings.py     Environment values and local path defaults
```

## Dependency direction

```text
models
   ↑
component contracts and implementations
   ↑
module pipelines
   ↑
bootstrap
   ↑
ui
```

Rules:

- `models` may depend on `langchain-core`, but must not import Streamlit, OpenAI,
  ChromaDB, Marker or PyMuPDF.
- Implementations may import their canonical models and required vendor libraries.
- Pipelines receive dependencies and call contract methods only.
- `bootstrap.py` is the composition root and may know concrete implementations.
- UI does not parse PDFs, chunk text, embed queries or search Chroma directly.
- Modules exchange canonical models instead of provider-specific responses.

The project is LangChain-first, not LangChain-only. Maintained LangChain or LangGraph
components are preferred when they preserve required provenance and step boundaries.
Application envelopes, deterministic identity, traces and cache contracts remain
project-owned. Custom provider code must have a documented boundary reason.

## Stepwise UI flow

The Streamlit UI calls typed pipeline step methods rather than component implementations.
Each completed step stores its canonical output and trace in session state. Rerunning a
step invalidates every downstream output; configuration changes invalidate only the
affected suffix of the workflow.

The sidebar owns all step configuration and execution controls. Its twelve collapsible
step sections are grouped under Indexing, Retrieval and Generation. After a run, the
current sidebar step and main detail remain focused so the result can be inspected. The
next step may become ready, but the user chooses when to open it.

Each group also exposes a full-width Run control. A group run invalidates from that
run's earliest required step and executes every required group in order, storing each
successful output and trace immediately. Retrieval prepends Indexing when the index is
missing. Generation prepends missing Indexing and Retrieval groups when required.
Execution stops at the first error and focuses that step; successful execution focuses
the selected group's final step. Indexing retains the same persistent cache behavior as
individual indexing steps.

Configuration widgets remain editable even when their step is waiting for an upstream
output. Runtime configuration includes chunk sizes, embedding and generation models,
retrieval limits and context limits. Configuration changes rebuild the cached composition
root and invalidate the affected pipeline suffix; per-step Run controls still require
their direct dependency.

Group banners and step headers use theme-aware contrast to separate navigation from step
content. The selected step is shared between the sidebar and main workspace and receives
a primary-color accent in both locations. Opening a step makes it the selected step
without removing the existing ability to keep several main detail sections open.

The Retrieve step offers Dense, Sparse and Hybrid strategies. Dense remains the default.
Sparse BM25 runs locally over canonical chunks stored in Chroma and does not require an
OpenAI key at retrieval time. Hybrid combines dense and sparse ranks with equal-weight RRF.

The main workspace keeps all twelve ordered step-detail sections available. Users may
expand several outputs for comparison, while Run and View details focus one step by
collapsing the others. Each open detail combines execution metadata and step-specific
metrics in a compact summary of no more than two rows. Primary canonical output follows
immediately after the summary. Document, index and query reference properties appear in
closed detail expanders; property descriptions remain available through label tooltips.
Long document IDs are shortened in property grids while the full copyable value remains
available in the document details.
Collection outputs use full-width collapsible panels for the first twenty items plus a
full-collection inspector. Textual collections share a plain-text or rendered-Markdown
view control. The first extracted document block opens by default so Load and Normalize
prioritize source content. Raw trace input, output and metadata remain available behind
an Advanced toggle.

## Source structure

```text
src/
├── models/
├── orchestration/
├── m01_indexing/
├── m02_retrieval/
├── m03_generation/
├── ui/
├── settings.py
└── bootstrap.py
```

`m01_`, `m02_`, `m03_` show top-level pipeline order. `s01_`, `s02_` and later
prefixes show step order inside each module.

## Configuration

OpenAI is the initial AI provider. The scaffold defaults to `text-embedding-3-small`
for embeddings and `gpt-5.6-luna` for cost-sensitive generation. Environment values
may override both. Do not create OpenRouter or local-provider placeholder files before
those implementations are needed.

Local paths have built-in defaults and environment variables only override them:

```text
data/uploads
data/cache
data/chroma
```

Non-secret implementation defaults stay beside the implementation that owns them.
