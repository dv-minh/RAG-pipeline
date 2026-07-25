# Redesign the Stepwise RAG UI

## Summary

Separate pipeline controls from result inspection:

- Place controls for all twelve pipeline steps in the sidebar.
- Display details for one selected step in the main workspace.
- Replace raw JSON with friendly metrics, tables, labels, and content viewers.
- Keep technical JSON inside a collapsed Advanced section.

## Sidebar

- Group step cards under Indexing, Retrieval, and Generation.
- Show status, prerequisites, Run, and View details for each step.
- Put the PDF uploader and loader in Load, the chunker in Chunk, the query in Process
  Query, and Top K in Retrieve.
- Select a step automatically after running it.
- Reset the selected step to Load when resetting the pipeline.
- Invalidate from Process Query when the query changes and from Retrieve when Top K
  changes.

## Detail Workspace

- Store the active step in `selected_step`.
- Show its description, execution status, implementation, version, duration, and cache
  status.
- Use friendly empty, prerequisite, warning, and error states.
- Put raw trace input, output, and metadata inside collapsed Advanced content.
- Use model-specific renderers for documents, chunks, embeddings, indexing, retrieval,
  context, prompts, answers, and citations.

## Internal Structure

- Add an internal registry for the twelve steps and their detail renderers.
- Separate reusable sidebar-step and detail-workspace components.
- Keep canonical models, pipeline contracts, providers, and cache formats unchanged.
- Update architecture documentation for the new control/detail flow.

## Test Plan

- Verify all sidebar controls, prerequisites, selection, reset, and invalidation behavior.
- Verify empty documents retain file metadata and total PDF page counts.
- Verify model-specific friendly views and collapsed raw JSON.
- Smoke-test PyMuPDF and Marker PDF.
- Run `uv run pytest`, `uv run ruff check .`, and `uv run ruff format --check .`.

## Assumptions

- A module means one of the twelve pipeline steps.
- User-facing labels remain in English.
- Only existing settings are editable; other technical defaults are read-only.
- Standard Streamlit components are used without complex custom HTML or CSS.
