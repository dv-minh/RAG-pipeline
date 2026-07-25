# Compact Step Details Across the Pipeline

## Summary

- Apply a compact two-row summary layout to all twelve pipeline step details.
- Prioritize each step's canonical output over reference metadata.
- Keep document and index properties in closed detail expanders.

## Layout and Metrics

- Render execution, implementation, version and duration in the first summary row.
- Render up to five step-specific metrics in the second row.
- Use scoped CSS to tighten only compact-summary spacing and slightly enlarge its labels
  and values.
- Remove duplicate top-level summaries from output renderers while preserving compact item
  metadata inside block, chunk, vector, candidate, context and citation panels.

## Document and Collection Behavior

- Place extracted blocks immediately after the Load and Normalize summaries.
- Open the first extracted block by default and keep all remaining blocks collapsed.
- Place document properties in a closed `Document details` expander.
- Shorten long document IDs in the property grid and expose the full value through a
  copyable Streamlit code block.
- Keep indexing and query reference metadata in closed detail expanders after primary
  output collections.

## Compatibility and Validation

- Keep canonical models, pipeline contracts, provider calls and cache behavior unchanged.
- Preserve plain-text and rendered-Markdown views, collection inspectors and advanced
  traces.
- Cover all step-specific metric labels, document ordering, default expansion state and
  full-ID access with Streamlit tests.
- Run pytest and Ruff checks, then smoke-test desktop and narrow Streamlit layouts.
