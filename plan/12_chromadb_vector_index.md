# Complete the ChromaDB Vector Index

## Summary

Harden the existing ChromaDB adapter so indexing, replacement, persistence, search and
cache validation satisfy the canonical index contract.

## Implementation

- Validate one document per chunk set and exactly one embedding per unique chunk ID.
- Validate declared dimensions and reject empty or non-finite vectors.
- Persist canonical chunk JSON with document, model and dimension metadata.
- Upsert current records and remove obsolete records for the same document.
- Support empty re-indexing as document-vector removal.
- Validate search inputs and map cosine distances back to canonical search hits.
- Invalidate cached index results when collection, IDs, document, model or dimensions differ.

## Testing

- Verify canonical round trips and persistence across Chroma client instances.
- Verify replacement and empty document removal.
- Verify malformed indexing and search inputs fail clearly.
- Verify cache validation detects model, dimension and collection mismatches.
- Run pytest and Ruff validation.
