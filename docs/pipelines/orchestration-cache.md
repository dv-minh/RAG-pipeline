# Orchestration and Cache

## StepExecutor

`StepExecutor` runs one component step:

```text
input
-> fingerprint
-> cache lookup
-> execute or restore
-> StepTrace
```

It should not know loader, chunker, embedding or retrieval algorithms.
It returns the output and a `StepTrace`, accepts an optional cached-output validator and
records the deterministic fingerprint and execution duration.

## Fingerprint

Fingerprints use:

```text
step name
implementation name
implementation version
canonical component configuration
canonical serialized input
```

Serialization must be deterministic:

- Convert supported dataclasses to primitive values.
- Serialize LangChain `Document` values through `model_dump(mode="python")`.
- Sort mapping keys.
- Exclude transient runtime objects.
- Never fingerprint open file handles or vendor SDK responses.

Changing the implementation, version, configuration or input invalidates that step.
Downstream input changes naturally invalidate later steps. The same canonical component
configuration is recorded in trace metadata for inspection.

## LocalCache

Initial behavior:

- Persist trusted project-owned values under `data/cache`.
- Use persistent cache for indexing only.
- Do not add TTL, cleanup services or an artifact registry initially.
- Do not cache retrieval or generation initially.
- Use pickle only for data produced inside this trusted local project.
- Allow the Streamlit sidebar to clear owned `.pkl` and `.tmp` cache artifacts.

Retrieval and generation explicitly disable persistent cache. Their traces still record
the same execution metadata as indexing steps.

Clearing cache also removes pipeline outputs, traces and errors from the current
Streamlit session so subsequent indexing steps execute again. It preserves the active
upload and configuration, and it never clears the upload directory, Chroma data or
Streamlit resource cache.

## Chroma state

A cache hit for the indexing step must still reference an existing Chroma collection.
If the collection is missing, rerun indexing instead of trusting cached metadata alone.
