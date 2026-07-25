# Canonical Data Models

`src/models/` is the shared language between modules. Models contain data and simple
validation only. They do not load files, split text, call AI providers or search an index.

## Document models

### `DocumentSource`

Input to a loader. Important fields: document identity, URI, file name, MIME type and
optional metadata.

### LangChain `Document`

`langchain_core.documents.Document` is the canonical text unit for extracted blocks and
chunks. Its fields have these invariants:

- `id` is the deterministic block or chunk ID.
- `page_content` is canonical extracted or chunked text.
- `metadata.document_id` is the source identity.
- `metadata.unit_type` is either `block` or `chunk`.

Block metadata includes `block_type`, optional `page_number`, `heading_path`, bounding
box data and loader-specific provenance. Chunk metadata includes `chunk_index`,
`source_block_ids`, `strategy`, page and heading provenance, and chunk settings.
Application factories overwrite reserved canonical keys, while typed accessors fail
clearly when required identity or provenance is missing or malformed.

### `StructuredDocument`

An application-specific envelope containing ordered block `Document` values plus loader
provenance.

## Chunking models

### `ChunkingRequest`

Wraps one `StructuredDocument`.

### `ChunkSet`

An application-specific envelope containing chunk `Document` values and the strategy
name. Format-aware chunks keep ordered `page_numbers` and may add inclusive `page_start`
and `page_end` metadata.

## Embedding models

### `EmbeddingRequest`

Wraps one `ChunkSet`.

### `EmbeddingRecord`

Maps one `chunk_id` to one vector.

### `EmbeddingSet`

Embedding records plus model name, dimensions and optional metadata.

## Indexing models

### `IndexingResult`

Compact result after writing the document to ChromaDB.

### `SearchHit`

Canonical search result containing the complete canonical chunk `Document`, score and
optional index metadata. Carrying the document prevents retrieval from reconstructing canonical data
from provider-specific metadata.

## Retrieval models

### `RetrievalRequest`

Original query and `top_k`.

### `SearchQuerySet`

Original query plus one or more processed search queries and processing metadata.

### `RetrievalCandidate`

Canonical chunk, retrieval score and source.

### `CandidateSet`

Candidate list for a query plus retrieval strategy and fusion metadata.

### `SelectedContext`

Final chunks selected for generation.

## Generation models

### `GenerationRequest`

Query and selected context.

### `Citation`

Source identity derived from chunk provenance.

### `GenerationResult`

Final answer and citations.

## Pipeline models

### `StepTrace`

Step name, implementation, version, cache state, input, output and metadata.

### `PipelineResult`

Final module output plus all step traces.

### `StepResult`

The typed output and `StepTrace` from one independently executable pipeline step.

## Ownership rules

- Do not define another text-plus-metadata block or chunk model.
- Do not redefine `SelectedContext` inside generation.
- Do not expose raw OpenAI or ChromaDB response objects as canonical outputs.
- Create block and chunk documents through the shared factories and read required
  metadata through typed accessors.
- Add fields only when a real pipeline requirement needs them.
