# Fix Marker Loader Processing

## Summary

Keep `MarkerPDFLoader` responsible only for converting Marker output into page-level
Markdown blocks. Move all Markdown heading interpretation and hierarchy tracking to
`FormatAwareChunker`.

Marker PDF 2.0.0 uses `extract_images=False`; `disable_image_extraction` is not a
recognized configuration field.

## Implementation Changes

- Update `MarkerPDFLoader`:
  - Remove heading parsing and `heading_path`/`headings` population.
  - Match page separators only when they occupy a complete line, supporting LF and
    CRLF.
  - Prefer `converter.page_count`; fall back to marker count or one non-paginated
    Markdown block.
  - Disable image extraction with `extract_images=False` and stop exposing
    `image_count`.
  - Retain fast text-layer mode, `disable_ocr=True`, pagination and `use_llm=False`.
  - Increase the component version to `2` for cache invalidation.

- Update `FormatAwareChunker`:
  - Parse all Markdown headings itself.
  - Carry active heading hierarchy across page blocks.
  - Let pages without a new heading inherit the previous heading context.
  - Ignore heading-like text inside fenced code.
  - Preserve page boundaries, source block IDs and deterministic chunk IDs.
  - Continue accepting `DocumentBlock.heading_path` from other loaders.
  - Increase the component version to `2`.

- Update indexing documentation to assign heading ownership to chunking and document
  the text-only Marker configuration.

## Test Plan

- Verify page separators match only complete lines for LF and CRLF.
- Verify separator-like inline content is not split.
- Verify Marker blocks contain Markdown and page provenance but no loader-derived
  headings.
- Verify `converter.page_count` has priority and marker-count fallback works.
- Verify converter configuration uses `extract_images=False` and `disable_ocr=True`.
- Verify heading hierarchy is parsed and carried across page blocks by the
  format-aware chunker.
- Verify fenced code, deterministic IDs, size limits and provenance remain correct.
- Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` and a
  Marker plus format-aware chunker smoke test with the sample PDF.

## Assumptions

- Marker page IDs are zero-based and canonical page numbers are one-based.
- `DocumentBlock.heading_path` remains available for other loaders.
- The MVP remains text-only and does not perform OCR or retain extracted images.
