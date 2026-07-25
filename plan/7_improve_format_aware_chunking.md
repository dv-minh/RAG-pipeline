# Improve Format-Aware Chunking

## Summary

- Normalize parsed Markdown sections before producing final chunks.
- Remove heading-only chunks and merge undersized hierarchy-compatible sections.
- Preserve canonical display content and provenance while adding heading context to
  embedding input.

## Chunking and Embedding Behavior

- Add a 150-character default minimum target to `FormatAwareChunker` and validate it
  against the configured chunk size.
- Use the same character-length function for minimum checks, target checks and recursive
  splitting.
- Attach heading-only ancestor chains to the following content section and discard
  unrelated or trailing heading-only sections.
- Merge undersized adjacent sections forward first, then backward, when they are siblings
  under a non-root parent or have a parent-child relationship and fit the chunk target.
- Keep distinct top-level sections separate and allow an undersized section to remain when
  no valid merge is possible.
- Record the common ancestor in `heading_path` and all participating paths in
  `section_heading_paths`.
- Prefix OpenAI embedding inputs with ordered heading paths without changing
  `Chunk.content` or the document stored in Chroma.
- Increase the format-aware chunker and OpenAI embedder versions to invalidate stale cache
  entries.

## Documentation and Compatibility

- Keep canonical dataclasses and component contracts unchanged.
- Add minimum-size metadata to format-aware chunk and chunk-set outputs.
- Display the format-aware minimum target in the Streamlit configuration and output
  captions.
- Defer atomic splitting protection for tables, code fences, equations and lists.

## Test Plan

- Cover heading-only attachment and removal, forward and backward merging, hierarchy
  boundaries, size limits, provenance and deterministic IDs.
- Verify common and complete heading metadata on merged chunks.
- Verify heading-aware embedding input and unchanged canonical chunk content.
- Run the complete pytest suite and Ruff checks.

## Assumptions

- Individual Markdown headings are shorter than the configured chunk size.
- Chunking remains character-based.
- The minimum target remains a fixed implementation default rather than a new sidebar
  control.
