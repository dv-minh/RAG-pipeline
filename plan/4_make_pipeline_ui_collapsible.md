# Make the Pipeline UI Collapsible and Card-Based

## Summary

- Make every sidebar step independently collapsible.
- Keep all twelve ordered step-detail sections available as collapsible sections.
- Replace user-facing tables with two-column item cards.
- Show the first twenty collection items and retain a full-collection inspector.

## Sidebar and Detail Behavior

- Keep Load open initially and collapse the other sidebar and detail sections.
- Preserve sidebar widgets while their step expander is closed.
- After a successful run, focus its detail and open the next sidebar step.
- Let users manually open multiple detail sections.
- Make View details focus its target by closing the other detail sections.
- Replace the nested Advanced expander with a trace toggle and tabs.

## Output Cards

- Show summary metadata and previews in two-column bordered cards.
- Keep full item content hidden behind a per-card toggle.
- Limit the default card grid to twenty items.
- Use an unselected-by-default inspector to access every item.
- Keep metrics, warnings, provenance and empty states.

## Test Plan

- Test expander initialization, focus, reset, invalidation and next-step behavior.
- Test the twenty-card limit and inspection beyond the visible card grid.
- Verify no user-facing renderer uses dataframes.
- Smoke-test PyMuPDF and Marker PDF.
- Run pytest and Ruff validation.

## Assumptions

- A module is one of the twelve pipeline steps.
- Detail sections remain in fixed pipeline order.
- User-facing labels remain in English.
- No canonical model, pipeline contract, provider or cache format changes are required.
