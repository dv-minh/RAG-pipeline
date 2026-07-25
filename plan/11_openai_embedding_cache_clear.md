# Complete OpenAI Embedding and Cache Clearing

## Summary

- Use LangChain `OpenAIEmbeddings` behind the provider-neutral embedding contract.
- Default to `text-embedding-3-small` and preserve the environment override.
- Add a sidebar action that clears persistent step cache and current pipeline results.

## Implementation

- Map heading-enriched chunk text through `embed_documents()` and retrieval queries
  through `embed_query()`.
- Validate vector counts and dimensions before returning canonical embedding records.
- Add `BaseCache.clear()` and remove only owned `.pkl` and `.tmp` artifacts.
- Expose the cache service through bootstrap and keep uploads and Chroma untouched.
- Reset pipeline outputs, traces and errors after a successful cache clear.

## Testing

- Cover embedding mapping, empty inputs, invalid provider output and query embeddings.
- Cover model defaults and environment overrides.
- Cover idempotent cache clearing and Streamlit clear-cache behavior.
- Run pytest and Ruff validation.
