# m01 Indexing

## Workflow

```text
DocumentSource
-> s01_loading
-> s02_normalization
-> s03_chunking
-> s04_embedding
-> s05_indexing
-> IndexingResult
```

## s01 Loading

Input: `DocumentSource`
Output: `StructuredDocument`

### `PyMuPDFLoader`

- Read the PDF page by page.
- Extract text blocks.
- Preserve page number and bounding-box metadata when available.
- Map output to LangChain `Document` blocks.

### `MarkerPDFLoader`

- Convert PDF content to Markdown with Marker.
- Preserve the complete non-empty result as one document-level Markdown block.
- Keep Marker page separators in the block and describe the separator in block metadata.
- Leave `page_number` and `heading_path` unset because page and heading interpretation belongs
  to chunking.
- Disable OCR and image extraction for the text-only MVP.

Loading does not chunk, embed or write ChromaDB.

PyMuPDF produces ordered text blocks with page and bounding-box provenance. Marker runs
locally in fast text-layer mode without LLM or external OCR-server assistance and
produces one Markdown block with zero-based page markers preserved. Documents without an
extractable text layer remain inspectable as empty documents with a warning.

The loaders intentionally call PyMuPDF and Marker directly. The maintained LangChain
loaders do not provide the exact Marker Markdown/page-marker behavior and PyMuPDF
block-level bounding-box contract required here. They still return the shared LangChain
`Document` primitive rather than a project-specific text model.

## s02 Normalization

Input/output: `StructuredDocument -> StructuredDocument`

Initial behavior should remain conservative:

- Normalize line endings.
- Remove truly empty blocks.
- Reduce unnecessary whitespace.
- Preserve Markdown structure, IDs and provenance.

Do not add aggressive cleaning rules until real documents require them.

## s03 Chunking

Input: `ChunkingRequest`
Output: `ChunkSet`

### `FormatAwareChunker`

Primary strategy for Markdown output:

- Build one ordered logical stream from all source blocks.
- Consume Marker page separators as provenance without emitting them as chunk content.
- Detect Markdown headings and natural sections across the complete document.
- Own heading parsing and keep heading paths in chunk metadata.
- Treat parsed heading sections as intermediate structure rather than final chunks.
- Attach heading-only ancestor sections to the following content section.
- Merge adjacent sections smaller than 150 characters when their heading hierarchy is
  compatible and the result does not exceed 800 characters.
- Never merge distinct top-level sections.
- Preserve section boundaries when reasonably sized after normalization and merging.
- Apply secondary splitting only to oversized sections.
- Allow sections and chunks to cross page and source-block boundaries.
- Preserve every intersecting `source_block_id`.

### `RecursiveChunker`

Comparison and fallback strategy:

- Use `RecursiveCharacterTextSplitter.split_documents()` with configurable size and
  overlap.
- Work with content that has weak or missing structure.
- Preserve provenance for every chunk.

Recursive defaults to 1,200 characters with 150 characters of overlap. Format-aware
defaults to 800 characters with 100 characters of overlap and a 150-character minimum
target. All size decisions use the same character-length function as the recursive
splitter. Chunk IDs are deterministic. The sidebar exposes these values as runtime
configuration and retains separate values when the user switches strategies.
Format-aware chunks retain ordered `page_numbers` for compatibility and add inclusive
`page_start` and `page_end` metadata when page provenance is available. Their
`heading_path` is the common ancestor of merged content, while `section_heading_paths`
retains every complete heading path in document order.

## s04 Embedding

Input: `EmbeddingRequest`
Output: `EmbeddingSet`

### `OpenAIEmbedder`

- Use LangChain `OpenAIEmbeddings` as the maintained provider integration.
- Default to `text-embedding-3-small` while allowing `OPENAI_EMBEDDING_MODEL` to override it.
- Batch embedding inputs derived from chunk content.
- Prefix the text sent for embedding with normalized heading paths when available.
- Keep canonical chunk content unchanged for display, indexing, retrieval and citations.
- Call `embed_documents()` for chunks and `embed_query()` for retrieval queries.
- Map each vector back to its `chunk_id`.
- Validate one vector per chunk and consistent vector dimensions.
- Record model name, vector dimensions and configured batch size.
- Use the same model for query embeddings.
- Return canonical values, not raw SDK responses.

The sidebar exposes the embedding model as runtime configuration, initialized from
`OPENAI_EMBEDDING_MODEL`. Changing it invalidates Embed and every downstream step.

Chunker and embedder runtime configuration is included in the step fingerprint. Changing
chunk size, overlap, minimum size, embedding model or batch size cannot restore an output
created with different component configuration.

## s05 Indexing

Inputs: `ChunkSet`, `EmbeddingSet`
Output: `IndexingResult`

### `ChromaIndex`

- Create or open a local collection.
- Scope the runtime collection deterministically to the configured embedding model so
  vectors from different embedding spaces cannot mix.
- Require one document per `ChunkSet` and a one-to-one chunk/vector mapping.
- Reject duplicate IDs, inconsistent dimensions and non-finite vector values.
- Store IDs, canonical content, vectors, document identity, embedding model and dimensions.
- Upsert the current chunks before deleting obsolete records for the same document.
- Treat an empty `ChunkSet` with document identity as removal of that document's vectors.
- Search by vector and `top_k`.
- List all canonical chunks in deterministic document/chunk order for lexical retrieval.
- Map results to `SearchHit`.
- Store the complete `Document.model_dump(mode="python")` payload as JSON and reconstruct
  search results with `Document.model_validate()`.

Do not add a repository layer around ChromaDB unless a second persistence design
creates a real need.

Chroma writes remain direct in this phase because the standard LangChain Chroma document
API performs embedding internally. Using it would collapse the independently executable
Embed and Index steps and change the pipeline contract.

## Cache behavior

Indexing steps run through `StepExecutor`.

Example after changing only the chunker:

```text
loading       HIT
normalization HIT
chunking      MISS
embedding     MISS
indexing      MISS
```

A cached indexing result is valid only while the referenced Chroma collection still exists.
The implementation also verifies the configured collection, the complete and exact chunk-ID
set stored for the document, document identity, embedding model and dimensions. Empty
indexing results remain valid only while the collection has no records for that document.
