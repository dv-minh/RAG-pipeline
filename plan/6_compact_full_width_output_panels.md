# Compact Detail Tables and Full-Width Output Panels

## Summary

- Reduce detail-workspace height with compact execution, document summary, and property
  tables.
- Replace two-column collection cards with full-width collapsible panels.
- Add one collection-level plain-text or rendered-Markdown view control for textual output.

## Detail and Collection Layout

- Combine each step breadcrumb and description into one compact caption.
- Render execution metadata as a single-row table.
- Render Load and Normalize summaries as compact tables and property descriptions as
  `Property`, `Description`, and `Value` rows.
- Use the same property-table presentation for comparable output properties.
- Render the first twenty collection items as compact, collapsed, full-width expanders.
- Keep the complete-collection inspector and show its selected item in an open inspection
  panel.
- Apply the panel layout to blocks, chunks, vectors, indexed chunk IDs, queries, candidates,
  context chunks, and citations.

## Content Views and Compatibility

- Add one stable `Plain text / Rendered Markdown` control per textual collection.
- Use wrapped code for plain text and safe `st.markdown` rendering for Markdown.
- Omit the view control for vectors and chunk IDs.
- Keep prompt, answer, Advanced trace, pipeline APIs, canonical models, providers, and cache
  formats unchanged.
- Update architecture documentation to describe compact tables and full-width panels.

## Test Plan

- Test compact execution, document summary, normalization, and property tables.
- Test collapsed full-width panels, the twenty-item limit, and inspection beyond item twenty.
- Test collection-level text/Markdown switching and its absence for non-text collections.
- Test nested panels in open detail sections and preserve existing step focus behavior.
- Smoke-test PyMuPDF and Marker PDF, then run pytest and Ruff validation.

## Assumptions

- Collection panels start collapsed.
- Markdown mode applies only to collections containing user-readable text.
- View preferences persist for the current Streamlit session and survive pipeline reset.
- No custom HTML, CSS, or JavaScript is required.
