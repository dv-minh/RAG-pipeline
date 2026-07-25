# Adding a Component

Add a new implementation only when there is a real strategy or provider to implement.

## Process

1. Choose the capability folder.
2. Implement the relevant `BaseXxx`.
3. Declare `name` and `version`.
4. Receive and return canonical models.
5. Avoid downstream calls.
6. Export public objects through `__init__.py`.
7. Register the implementation in `bootstrap.py` if the UI can select it.
8. Add focused tests.
9. Update the related pipeline document.

## Example: new chunker

File:

```text
src/m01_indexing/s03_chunking/semantic.py
```

Requirements:

- Implement `BaseChunker`.
- Return `ChunkSet`.
- Preserve `document_id` and `source_block_ids`.
- Do not create embeddings or write an index.
- Add it to the UI-selectable chunker registry only after it works.

## Versioning

Increment `version` when behavior changes in a way that may produce different output.
Component version participates in cache fingerprinting.

## Avoid premature structure

Do not add provider factories, plugin systems, repository layers or placeholder provider
files before a concrete second implementation requires them.
