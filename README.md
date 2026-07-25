# Modular RAG Visualizer

Local Streamlit project for visualizing a modular RAG pipeline step by step.

## Current state

The application implements a stepwise local RAG workflow:

- PyMuPDF and Marker PDF loading.
- Conservative normalization and recursive or format-aware chunking.
- OpenAI embeddings and generation with local ChromaDB indexing.
- Dense, sparse BM25 or hybrid retrieval, context selection and provenance-based citations.
- Independent Streamlit controls and output inspection for all twelve pipeline steps.

Local loading, normalization and chunking work without an OpenAI key. Provider-backed
steps become available when `OPENAI_API_KEY` is configured.

## Setup

```bash
uv sync
cp .env.example .env
uv run streamlit run streamlit_app.py
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
uv run streamlit run streamlit_app.py
```

Only `OPENAI_API_KEY` is expected to be required for OpenAI calls. Local directories
default to:

```text
data/uploads
data/cache
data/chroma
```

## Documentation

Start at [`docs/README.md`](docs/README.md).
