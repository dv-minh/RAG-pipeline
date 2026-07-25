# LangChain Document Foundation

## Objective

Adopt a LangChain-first foundation for canonical text units without collapsing the
twelve independently executable pipeline steps or changing provider behavior.

## Scope

- Add `langchain-core` as a direct dependency.
- Replace custom block and chunk dataclasses with
  `langchain_core.documents.Document`.
- Keep `StructuredDocument`, `ChunkSet`, embeddings, candidates, context, traces and
  cache values as application-specific envelopes.
- Add block/chunk factories that own reserved metadata and typed accessors that validate
  identity and provenance.
- Serialize `Document` deterministically for cache fingerprints.
- Use `RecursiveCharacterTextSplitter.split_documents()` for recursive chunking.
- Migrate loading, normalization, chunking, embedding, indexing, retrieval, generation,
  citations and Streamlit rendering to `id`, `page_content` and typed metadata accessors.
- Keep direct Chroma persistence so Embed and Index remain separate steps.
- Keep direct Marker and PyMuPDF loading to preserve existing Markdown, page-marker,
  block-order and bounding-box behavior.
- Update architecture and pipeline documentation and add a LangChain-first repository
  rule.

## Canonical Metadata

Every unit has deterministic `Document.id`, canonical `Document.page_content`,
`metadata.document_id` and `metadata.unit_type`.

Blocks additionally define `block_type`, `page_number` and `heading_path`, while keeping
loader metadata such as bounding boxes. Chunks define `chunk_index`,
`source_block_ids`, `strategy`, page and heading provenance and chunk settings.
Factories overwrite these reserved fields so caller metadata cannot corrupt the
canonical contract.

## Compatibility and Cache

This is an internal breaking migration with no compatibility aliases. Component versions
whose canonical output changes are incremented. Existing cache files are left untouched
but become unreachable through the new fingerprints. Indexing deletes and replaces
records for the same source document.

## Verification

- Test factory precedence and validation failures.
- Test deterministic IDs and loader-to-chunk provenance.
- Test metadata-order-independent `Document` fingerprints and version invalidation.
- Test Chroma write/search reconstruction of full document metadata.
- Run `uv run pytest`, `uv run ruff check .`, and
  `uv run ruff format --check .`.
- Smoke-test the Streamlit detail view at desktop and narrow viewport widths.
