# Preserve Marker Markdown and Continuous Chunk Provenance

## Summary

- Keep Marker output as one document-level Markdown block.
- Treat page markers as provenance rather than chunk boundaries.
- Parse headings across the complete document before applying size-based splitting.
- Preserve existing pipeline contracts and page metadata compatibility.

## Loader and Chunking Behavior

- Store the complete non-empty Marker Markdown in one stable block with page markers intact.
- Keep heading ownership in the format-aware chunker.
- Build one ordered logical stream from all source blocks and track source/page spans.
- Remove Marker page lines while chunking without ending the current section or chunk.
- Split by Markdown heading first and by character size only for oversized sections.
- Allow chunks to cross pages and source blocks.
- Preserve ordered `source_block_ids` and `page_numbers`, and add inclusive
  `page_start` and `page_end` metadata when page provenance exists.
- Keep recursive chunking and all canonical models unchanged.

## Documentation and Compatibility

- Increase the Marker loader and format-aware chunker versions to invalidate stale cache
  entries.
- Document the single-block Marker output and continuous format-aware chunking flow.
- Retain `page_numbers` for existing UI, retrieval, prompt, and citation consumers.

## Test Plan

- Test complete Markdown preservation, page-marker matching, page-count fallback, and empty
  Marker output.
- Test heading hierarchy, fenced code, cross-page sections, cross-block chunks, and removal
  of page markers from chunk content.
- Test deterministic IDs, size limits, overlap, source IDs, page lists, and page ranges.
- Run pytest and Ruff validation.

## Assumptions

- Chunk size and overlap remain character-based.
- Marker page numbers are converted from zero-based markers to one-based metadata.
- `page_start` and `page_end` are inclusive and omitted when page provenance is unavailable.
