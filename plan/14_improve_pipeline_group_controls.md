# Improve Pipeline Group Controls

## Summary

- Add Run Indexing, Run Retrieval and Run Generation controls to the sidebar.
- Keep the existing per-step Run and View details controls.
- Emphasize pipeline groups, step headers, selected steps and compact summary values.
- Keep canonical models, pipeline contracts, providers and cache formats unchanged.

## Group Execution

- Register the three ordered pipeline groups beside the existing step definitions.
- Run every step in the selected group from first to last.
- Invalidate from the first group step before execution.
- Store each successful output and trace immediately, stop on the first failure and focus
  the failed step.
- Focus the final step after a successful group run.
- Do not automatically execute missing upstream groups.

## Visual Behavior

- Render each pipeline group as a theme-aware sidebar banner with a primary full-width
  group Run button.
- Increase sidebar and detail step-header size and weight.
- Highlight the selected step in both the sidebar and detail workspace with a primary
  accent and stronger background.
- Increase compact-summary label and value sizes and allow rows to wrap on narrow layouts.

## Test Plan

- Cover group registration, prerequisites, execution order, invalidation, failure stopping
  and final focus.
- Verify group controls coexist with all per-step controls.
- Verify Sparse retrieval remains available without an OpenAI key while Dense and Hybrid
  require one.
- Smoke-test desktop and narrow layouts.
- Run pytest and Ruff validation.

## Assumptions

- User-facing labels remain in English.
- Group execution always starts at the first step in the group.
- Existing persistent indexing cache behavior remains responsible for cache hits.
