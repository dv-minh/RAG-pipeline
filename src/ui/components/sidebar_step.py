from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

from src.ui.state import select_step, sidebar_expander_key


@dataclass(frozen=True, slots=True)
class SidebarStepResult:
    run_clicked: bool
    view_clicked: bool
    enabled: bool
    disabled_reason: str | None


def render_sidebar_step(
    *,
    step: str,
    number: int,
    title: str,
    has_output: bool,
    has_error: bool,
    cache_hit: bool,
    availability: Callable[[], tuple[bool, str | None]],
    settings_renderer: Callable[[], None] | None = None,
) -> SidebarStepResult:
    enabled, disabled_reason = availability()
    if has_error:
        status = "Error"
    elif has_output:
        status = "Cache hit" if cache_hit else "Completed"
    elif enabled:
        status = "Ready"
    else:
        status = "Waiting"

    label = f"{number}. {title} · {status}"
    with st.expander(
        label,
        expanded=st.session_state[sidebar_expander_key(step)],
        key=sidebar_expander_key(step),
        on_change=select_step,
        args=(step,),
    ):
        if settings_renderer is not None:
            settings_renderer()
        st.caption(f"Status: {status}")
        if not enabled and disabled_reason:
            st.caption(disabled_reason)

        run_column, view_column = st.columns(2)
        run_clicked = run_column.button(
            "Run",
            key=f"run_{step}",
            disabled=not enabled,
            use_container_width=True,
        )
        view_clicked = view_column.button(
            "View details",
            key=f"view_{step}",
            disabled=not (has_output or has_error),
            use_container_width=True,
        )

    return SidebarStepResult(
        run_clicked=run_clicked,
        view_clicked=view_clicked,
        enabled=enabled,
        disabled_reason=disabled_reason,
    )
