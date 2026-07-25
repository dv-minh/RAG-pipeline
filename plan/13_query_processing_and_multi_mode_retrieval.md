# Complete Query Processing and Multi-Mode Retrieval

## Summary

- Normalize search queries deterministically without an LLM call.
- Add selectable dense, sparse BM25 and hybrid retrieval.
- Keep Chroma as the only persistent source of canonical chunks.

## Implementation

- Preserve original queries while trimming and collapsing whitespace for search.
- Expose canonical Chroma chunks through the index contract.
- Rank sparse matches locally with Unicode-aware BM25 tokenization.
- Fuse dense and sparse ranks with equal-weight RRF and preserve branch metadata.
- Add the retrieval strategy selector and mode-specific API-key availability.
- Invalidate only Retrieval and downstream outputs when the strategy changes.

## Testing

- Cover normalization, invalid queries and processing metadata.
- Cover dense deduplication, BM25 matching and hybrid rank fusion.
- Cover Chroma corpus listing, bootstrap selection and Streamlit state invalidation.
- Run pytest and Ruff validation.
