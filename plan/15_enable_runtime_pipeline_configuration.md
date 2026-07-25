# Enable Runtime Pipeline Configuration

## Summary

- Keep every configuration widget available while its step is waiting.
- Expose the main chunking, embedding, context and generation settings in the sidebar.
- Let Retrieval and Generation group runs execute missing upstream groups automatically.
- Include component configuration in fingerprints so indexing cache entries remain correct.

## Runtime Configuration

- Keep separate Recursive and Format-aware chunk settings in session state.
- Expose embedding and generation model text inputs plus context chunk and character limits.
- Rebuild the cached application container whenever component configuration changes.
- Invalidate only the affected pipeline suffix after a configuration change.

## Group Execution

- Run Indexing by itself.
- Prepend Indexing to Retrieval when the index is missing.
- Prepend missing Indexing and Retrieval groups to Generation when required.
- Disable a group only for missing user input, credentials or invalid model configuration,
  not for missing upstream outputs.

## Cache Safety

- Add canonical component configuration to step fingerprints and trace metadata.
- Report chunker, embedder, context-builder and generator configuration through their
  existing contracts.
- Preserve component versions and cache formats.

## Test Plan

- Cover widget availability, defaults, ranges, per-strategy values and invalidation.
- Cover bootstrap wiring and configuration-sensitive fingerprints.
- Cover every upstream group sequence and stop-on-error behavior.
- Run pytest and Ruff validation, then smoke-test the Streamlit sidebar.
