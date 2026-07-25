# Module Contracts

Every concrete implementation must:

- Directly implement the relevant `BaseXxx` contract.
- Declare `name` and `version`.
- Receive canonical input.
- Return canonical output.
- Avoid calling downstream steps.

## Indexing contracts

### `BaseLoader`

```text
DocumentSource -> StructuredDocument
```

Reads one source and maps provider-specific output to canonical document blocks.
It does not chunk, embed or index.

### `BaseNormalizer`

```text
StructuredDocument -> StructuredDocument
```

Applies conservative text and metadata normalization without changing document identity.

### `BaseChunker`

```text
ChunkingRequest -> ChunkSet
```

Produces retrieval units and preserves document identity and source block IDs. A chunk
may reference multiple blocks or pages when a semantic section crosses extraction
boundaries. Blocks and chunks are LangChain `Document` values inside application-specific
envelopes.

### `BaseEmbedder`

```text
embed(EmbeddingRequest) -> EmbeddingSet
embed_query(str) -> list[float]
```

Uses the same embedding behavior for documents and queries.

### `BaseIndex`

```text
write(ChunkSet, EmbeddingSet) -> IndexingResult
search(vector, top_k) -> list[SearchHit]
list_chunks() -> list[Document]
```

Persists and searches vectors. It does not process queries or build final context.
`list_chunks()` exposes canonical stored chunks for retrieval strategies that require a
complete lexical corpus without exposing Chroma responses.
`is_valid(IndexingResult)` verifies that a cached write still references live index data.

## Retrieval contracts

### `BaseQueryProcessor`

```text
query string -> SearchQuerySet
```

The default processor normalizes whitespace deterministically and does not call an LLM.

### `BaseRetriever`

```text
SearchQuerySet + top_k -> CandidateSet
```

Dense, sparse and hybrid implementations share this contract. Each implementation owns
retrieval only and returns canonical candidates with strategy metadata.

### `BaseReranker`

```text
query + CandidateSet -> CandidateSet
```

### `BaseContextBuilder`

```text
CandidateSet -> SelectedContext
```

## Generation contracts

### `BasePromptBuilder`

```text
GenerationRequest -> prompt string
```

### `BaseGenerator`

```text
prompt string -> answer string
```

The generator does not search the index and does not invent citation identity.

### `BaseCitationBuilder`

```text
SelectedContext -> list[Citation]
```

## Contract changes

Replacing an implementation must not change pipeline-facing input or output. When a
base contract changes, review all producers and consumers of that contract.

## Step execution API

Pipelines expose one typed method per component and return `StepResult[T]`. Their
aggregate `run()` methods call the same step methods and collect traces, so the Streamlit
UI and programmatic execution share identical behavior.

Configurable chunkers, embedders, context builders and generators expose
`fingerprint_config() -> dict[str, object]`. The default implementation returns an empty
mapping. Pipelines pass this configuration to `StepExecutor.execute()` so fingerprints
and trace metadata identify both the implementation version and its runtime settings.
