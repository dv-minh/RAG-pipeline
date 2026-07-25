from __future__ import annotations

from typing import Any

import streamlit as st

from src.models import StepTrace
from src.orchestration import canonicalize
from src.ui.renderers.cards import render_compact_summary
from src.ui.state import detail_expander_key, select_step
from src.ui.steps import StepDefinition


def render_step_detail(
    definition: StepDefinition,
    *,
    output: Any = None,
    trace: StepTrace | None = None,
    error: str | None = None,
    ready: bool = False,
    waiting_reason: str | None = None,
) -> None:
    if error:
        status = "Error"
    elif output is not None and trace is not None:
        status = "Cache hit" if trace.cache_hit else "Completed"
    elif ready:
        status = "Ready"
    else:
        status = "Waiting"

    expander = st.expander(
        f"{definition.number}. {definition.title} · {status}",
        expanded=st.session_state[detail_expander_key(definition.key)],
        key=detail_expander_key(definition.key),
        type="compact",
        on_change=select_step,
        args=(definition.key,),
    )
    with expander:
        if not expander.open:
            return

        st.caption(f"{definition.group} / Step {definition.number} · {definition.description}")

        if error:
            st.error(error)
            st.info("Review the step settings in the sidebar, then run the step again.")
            return

        if output is None or trace is None:
            st.info(
                waiting_reason or f"Run {definition.title} from the sidebar to inspect its output."
            )
            return

        render_compact_summary(
            [
                ("Execution", "Cache hit" if trace.cache_hit else "Executed"),
                ("Implementation", trace.implementation),
                ("Version", trace.version),
                ("Duration", f"{trace.metadata.get('duration_ms', 0)} ms"),
            ],
            definition.summary_builder(output, trace),
            key_prefix=definition.key,
        )

        definition.detail_renderer(output, trace)

        if st.toggle(
            "Show advanced trace",
            key=f"show_advanced_trace_{definition.key}",
        ):
            st.caption("Canonical trace data for debugging and integration inspection.")
            input_tab, output_tab, metadata_tab = st.tabs(
                ["Raw input", "Raw output", "Trace metadata"]
            )
            with input_tab:
                st.json(canonicalize(trace.input), expanded=False)
            with output_tab:
                st.json(canonicalize(trace.output), expanded=False)
            with metadata_tab:
                st.json(
                    {
                        "step": trace.step,
                        "implementation": trace.implementation,
                        "version": trace.version,
                        "cache_hit": trace.cache_hit,
                        **trace.metadata,
                    },
                    expanded=False,
                )
