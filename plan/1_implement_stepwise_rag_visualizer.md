# Implement the Stepwise RAG Visualizer

## Summary

Replace the disabled `Run pipeline` action with twelve independently executable steps:

- Indexing: Load, Normalize, Chunk, Embed, and Index.
- Retrieval: Process Query, Retrieve, Rerank, and Build Context.
- Generation: Build Prompt, Generate, and Build Citations.

Each step exposes its canonical output and execution trace. Steps run in strict order,
and rerunning a step invalidates every downstream result.

## Loading and Chunking

### PyMuPDF Loader

- Extract ordered text blocks from every PDF page.
- Preserve page numbers, bounding boxes, block order, file metadata, and deterministic
  block IDs.
- Skip empty blocks without performing normalization or chunking.
- Report corrupt or encrypted PDFs clearly.
- Return an empty document with a warning for scanned PDFs without extractable text.

### Marker Loader

- Initialize and reuse `PdfConverter` through bootstrap.
- Run locally in fast text-layer mode with Markdown output, page separators, and no
  LLM or external OCR-server usage.
- Convert Markdown pages into ordered `DocumentBlock` values.
- Preserve Markdown content, page numbers, Marker metadata, and provenance without
  interpreting headings.
- Disable image extraction for the text-only MVP.

### Recursive Chunker

- Use `chunk_size=800` and `chunk_overlap=100`, validating
  `0 <= chunk_overlap < chunk_size`.
- Split by paragraph, newline, whitespace, and character boundaries.
- Preserve block identity, ordering, page information, and heading paths.
- Generate deterministic chunk IDs and include splitter details in metadata.

### Format-Aware Chunker

- Parse Markdown headings from levels one through six.
- Carry heading hierarchy across page-level Markdown blocks.
- Treat headings, pages, code fences, tables, and blocks as natural boundaries.
- Preserve sections within the configured size.
- Recursively split only oversized sections.
- Fall back to block and page boundaries for unstructured content.

## Pipeline and Orchestration APIs

- Add a generic `StepResult[T]` containing an output and `StepTrace`.
- Add typed methods for every indexing, retrieval, and generation step.
- Retain aggregate `run()` methods and implement them through the same step methods.
- Complete the normalizer, OpenAI integrations, Chroma index, retriever, context
  builder, prompt builder, and citation builder.
- Make `SearchHit` carry a canonical `Chunk`.
- Implement deterministic fingerprinting, local caching, cache validation, and
  bootstrap wiring.
- Keep provider calls behind pipelines; the UI never invokes providers directly.

## UI and State Management

- Render the three modules as ordered groups of step cards.
- Include input summaries, Run buttons, progress, local errors, status, outputs, and
  trace details.
- Enable a step only when its required input is valid.
- Invalidate downstream results when an upload, configuration, query, or upstream
  output changes.
- Provide detailed block and chunk inspection plus renderers for all later outputs.
- Keep local steps available without an OpenAI API key.
- Add a pipeline reset action and correct existing encoding artifacts.

## Testing and Acceptance

- Test loaders, chunkers, step APIs, caching, state invalidation, and output rendering.
- Smoke-test the sample PDF with both loader and chunker choices.
- Use fake provider clients in automated tests.
- Update affected architecture and pipeline documentation.
- Require the following commands to pass:

```text
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Assumptions

- The UI operates on one active PDF at a time.
- Marker runs locally without LLM or external OCR-server assistance.
- PyMuPDF does not perform OCR.
- Chunk size and overlap remain fixed at `800` and `100`.
- Intermediate outputs are read-only visualization and debugging artifacts.
