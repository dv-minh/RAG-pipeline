# m02 Retrieval

## Workflow

```text
RetrievalRequest
-> s01_query_processing
-> s02_retrieval
-> s03_reranking
-> s04_context
-> SelectedContext
```

This module selects context. It does not generate the final answer.

## s01 Query Processing

Input: query string
Output: `SearchQuerySet`

### `NormalizedQueryProcessor`

Default behavior:

- Preserve the exact original query.
- Trim leading and trailing whitespace.
- Collapse consecutive whitespace into one space.
- Produce one canonical search query with strategy metadata.
- Reject queries that are empty after normalization.
- Do not call OpenAI.

Query rewriting and multi-query expansion remain out of scope.

## s02 Retrieval

Inputs: `SearchQuerySet`, `top_k`
Output: `CandidateSet`

### `DenseRetriever`

```text
search query
-> OpenAIEmbedder.embed_query()
-> ChromaIndex.search()
-> SearchHit[]
-> RetrievalCandidate[]
```

The retriever maps index hits to canonical candidates. It does not know which loader
originally produced the document.

Each `SearchHit` carries its canonical LangChain `Document` chunk, including page,
heading and source-block provenance required by the UI and citation pipeline. Retrieval
reads required identity through the shared typed metadata accessors.

Dense retrieval deduplicates multi-query hits by chunk ID, keeps the best dense score and
returns deterministic score/ID ordering. It requires OpenAI query embeddings.

### `SparseRetriever`

```text
search query
-> Unicode tokenization + casefold
-> ChromaIndex.list_chunks()
-> BM25 ranking
-> RetrievalCandidate[]
```

Sparse retrieval rebuilds its local BM25 corpus from canonical Chroma chunks on every
Retrieve execution. This avoids a second persistent index and prevents lexical state from
drifting from Chroma. Documents without query-token overlap are excluded. Raw BM25 scores,
the matching search query and canonical provenance remain available in candidate metadata.

The maintained LangChain BM25 integration was inspected, but its current
`langchain-community` package emits a sunset warning in the project runtime. This project
therefore uses `rank-bm25` directly to preserve scores and avoid a deprecated dependency.

### `HybridRetriever`

Hybrid retrieval executes dense and sparse retrieval with the requested `top_k`, deduplicates
by canonical chunk ID and applies equal-weight Reciprocal Rank Fusion:

```text
score = 0.5 / (60 + dense_rank) + 0.5 / (60 + sparse_rank)
```

Missing branches contribute zero. Candidates retain branch ranks, branch scores, weights
and fusion configuration in metadata. Hybrid requires an OpenAI key because its dense
branch embeds the query.

## UI selection

The Retrieve sidebar step exposes Dense, Sparse and Hybrid plus the existing Top K value.
Changing strategy invalidates Retrieval and every downstream output while preserving the
processed query. Dense is the default.

The Build Context step exposes maximum chunks and maximum characters. These controls
remain editable before Retrieval is ready and changing either invalidates Build Context
and Generation.

## s03 Reranking

Inputs: query, `CandidateSet`
Output: `CandidateSet`

### `NoOpReranker`

The initial implementation returns candidates unchanged. `NoOp` is an intentional
pass-through step, not an AI stub.

The step remains visible so a real reranker can be inserted later without changing
pipeline order.

## s04 Context

Input: `CandidateSet`
Output: `SelectedContext`

### `DefaultContextBuilder`

- Select the final candidate chunks.
- Enforce chunk-count or context-size limits.
- Skip leading candidates that individually exceed the character limit; once selection
  begins, stop before the first candidate that would exceed it.
- Preserve scores and provenance.
- Return canonical selected context.
- Do not build the generation prompt.

`Run Retrieval` prepends the complete Indexing group when no current indexing result is
available. Sparse retrieval does not require an OpenAI key when the index already exists,
but an automatically prepended Indexing run still requires the key for embedding.
