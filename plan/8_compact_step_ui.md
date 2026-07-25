# Keep the Current Step Focused and Compact Step Details

## Summary

- Keep the current sidebar step and main detail focused after a run.
- Replace wide summary tables and large metric blocks with compact key-value layouts.
- Preserve all pipeline behavior, outputs and collection inspection controls.

## State and Interaction

- Remove queued next-step sidebar focus and its pending session-state key.
- Keep `focus_detail()` on the step being run so its result remains visible.
- Preserve the user's sidebar expander state after success or error.
- Continue focusing the affected step when loader, chunker, query or Top K settings change.
- Let the next step become ready without opening it automatically.

## Compact Detail Layout

- Render summary values in responsive horizontal stat strips with muted labels and
  emphasized body-sized values.
- Replace every direct metric group and summary table across the twelve steps with the
  shared stat-strip helper.
- Render document and indexing properties in two-column grids with descriptions exposed
  through label help tooltips.
- Preserve long values and wrap file names and document IDs within their grid cells.
- Use compact bold section labels instead of large level-four headings.
- Keep item expanders, content view controls, inspectors and advanced traces unchanged.

## Documentation and Compatibility

- Keep canonical models, pipeline contracts, cache behavior and provider calls unchanged.
- Document the retained post-run focus and compact key-value presentation in the
  architecture overview.
- Do not add global CSS or JavaScript.

## Test Plan

- Test that expander initialization preserves an existing current sidebar step.
- Test stat labels, emphasized values, property help text and long property values.
- Assert that UI renderers no longer emit summary tables or metrics.
- Preserve regression coverage for nested collection panels and all step controls.
- Run pytest and Ruff validation, then smoke-test the desktop and narrow sidebar layouts.

## Assumptions

- Property descriptions are available only through help tooltips by default.
- The compact layout applies consistently to all twelve step details.
- Pipeline reset still restores Load as the initial focused step.
