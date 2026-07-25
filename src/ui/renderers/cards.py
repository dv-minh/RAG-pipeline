from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

import streamlit as st

Item = TypeVar("Item")
DEFAULT_PANEL_LIMIT = 20
PLAIN_TEXT_VIEW = "Plain text"
MARKDOWN_VIEW = "Rendered Markdown"
ContentView = str | None
PanelRenderer = Callable[[Item, int, ContentView], None]
Stat = tuple[str, object]


def visible_items(items: Sequence[Item], limit: int = DEFAULT_PANEL_LIMIT) -> Sequence[Item]:
    return items[:limit]


def _display_value(value: object) -> str:
    return "—" if value is None else str(value)


def _escape_markdown(value: object) -> str:
    return _display_value(value).translate(
        str.maketrans(
            {
                "\\": "\\\\",
                "`": "\\`",
                "*": "\\*",
                "_": "\\_",
                "[": "\\[",
                "]": "\\]",
            }
        )
    )


def _render_stat_columns(properties: Sequence[Stat]) -> None:
    columns = st.columns(len(properties), gap="small")
    for column, (label, value) in zip(columns, properties, strict=True):
        with column:
            st.caption(label)
            st.markdown(f"**{_escape_markdown(value)}**", width="stretch")


def render_stat_strip(properties: Sequence[Stat]) -> None:
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="top",
        gap="small",
    ):
        for label, value in properties:
            with st.container(width="stretch"):
                st.caption(label)
                st.markdown(f"**{_escape_markdown(value)}**", width="stretch")


def render_compact_summary(
    execution_properties: Sequence[Stat],
    output_properties: Sequence[Stat],
    *,
    key_prefix: str,
) -> None:
    with st.container(key=f"compact_summary_{key_prefix}"):
        _render_stat_columns(execution_properties)
        if output_properties:
            _render_stat_columns(output_properties)


def render_compact_summary_styles(selected_step: str | None = None) -> None:
    selected_selectors = ""
    if selected_step is not None:
        selected_selectors = f"""
        .st-key-sidebar_step_open_{selected_step}
            > [data-testid="stExpander"] > details > summary,
        .st-key-detail_step_open_{selected_step}
            > [data-testid="stExpander"] > details > summary {{
            background:
                color-mix(
                    in srgb,
                    var(--primary-color, #ff4b4b) 18%,
                    transparent
                );
            box-shadow: inset 4px 0 0 var(--primary-color, #ff4b4b);
        }}
        """

    st.html(
        """
        <style>
        [class*="st-key-pipeline_group_"] {
            background:
                color-mix(
                    in srgb,
                    currentColor 8%,
                    transparent
                );
            border-left: 4px solid var(--primary-color, #ff4b4b);
            border-radius: 0.6rem;
            margin: 1rem 0 0.55rem;
            padding: 0.55rem 0.65rem 0.65rem;
        }

        [class*="st-key-pipeline_group_"] [data-testid="stVerticalBlock"] {
            gap: 0.4rem;
        }

        [class*="st-key-pipeline_group_"] h3 {
            font-size: 1.15rem;
            font-weight: 700;
            line-height: 1.25;
            padding: 0;
        }

        [class*="st-key-sidebar_step_open_"]
            > [data-testid="stExpander"] > details > summary p {
            font-size: 1rem;
            font-weight: 650;
            line-height: 1.3;
        }

        [class*="st-key-detail_step_open_"]
            > [data-testid="stExpander"] > details > summary p {
            font-size: 1.05rem;
            font-weight: 650;
            line-height: 1.3;
        }

        [class*="st-key-sidebar_step_open_"]
            > [data-testid="stExpander"] > details[open] > summary,
        [class*="st-key-detail_step_open_"]
            > [data-testid="stExpander"] > details[open] > summary {
            background:
                color-mix(
                    in srgb,
                    currentColor 5%,
                    transparent
                );
        }

        """
        + selected_selectors
        + """

        [class*="st-key-compact_summary_"] {
            margin-bottom: 0.2rem;
        }

        [class*="st-key-compact_summary_"] [data-testid="stVerticalBlock"] {
            gap: 0.15rem;
        }

        [class*="st-key-compact_summary_"] [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.5rem !important;
        }

        [class*="st-key-compact_summary_"] [data-testid="stColumn"] {
            flex: 1 1 8rem !important;
            min-width: min(8rem, 100%) !important;
            width: auto !important;
        }

        [class*="st-key-compact_summary_"] [data-testid="stCaptionContainer"] {
            margin: 0;
        }

        [class*="st-key-compact_summary_"] [data-testid="stCaptionContainer"] p {
            font-size: 0.92rem;
            font-weight: 500;
            line-height: 1.15;
            margin: 0;
        }

        [class*="st-key-compact_summary_"] [data-testid="stMarkdownContainer"] p {
            font-size: 1.1rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0;
        }
        </style>
        """
    )


def render_property_grid(
    properties: Sequence[tuple[str, str, object]],
    *,
    columns: int = 2,
) -> None:
    for offset in range(0, len(properties), columns):
        row = st.columns(columns, gap="medium")
        for column, (label, description, value) in zip(
            row,
            properties[offset : offset + columns],
            strict=False,
        ):
            with column:
                st.caption(label, help=description)
                st.markdown(f"**{_escape_markdown(value)}**", width="stretch")


def render_section_label(label: str) -> None:
    st.markdown(f"**{label}**")


def render_text_content(content: str, view: ContentView) -> None:
    if view == MARKDOWN_VIEW:
        st.markdown(content)
    else:
        st.code(content, language=None, wrap_lines=True)


def render_item_panels(
    items: Sequence[Item],
    *,
    item_name: str,
    singular_name: str,
    key_prefix: str,
    panel_renderer: PanelRenderer[Item],
    label_formatter: Callable[[Item, int], str],
    limit: int = DEFAULT_PANEL_LIMIT,
    markdown_enabled: bool = False,
    expand_first: bool = False,
) -> None:
    shown_items = visible_items(items, limit)
    if len(items) > limit:
        st.caption(
            f"Showing the first {len(shown_items)} of {len(items)} {item_name}. "
            "Use the inspector to access the remaining items."
        )
    else:
        st.caption(f"Showing {len(shown_items)} {item_name}.")

    content_view: ContentView = None
    if markdown_enabled:
        content_view = st.segmented_control(
            "Content view",
            [PLAIN_TEXT_VIEW, MARKDOWN_VIEW],
            default=PLAIN_TEXT_VIEW,
            key=f"{key_prefix}_content_view",
            label_visibility="collapsed",
        )

    for index, item in enumerate(shown_items):
        panel = st.expander(
            label_formatter(item, index),
            expanded=expand_first and index == 0,
            key=f"{key_prefix}_panel_{index}",
            type="compact",
            width="stretch",
            on_change="rerun",
        )
        with panel:
            if panel.open:
                panel_renderer(item, index, content_view)

    selected_index = st.selectbox(
        f"Inspect {singular_name}",
        list(range(len(items))),
        index=None,
        format_func=lambda index: label_formatter(items[index], index),
        placeholder=f"Choose any of the {len(items)} {item_name}…",
        key=f"{key_prefix}_inspector",
    )
    if selected_index is not None:
        inspection_panel = st.expander(
            "Inspection · " + label_formatter(items[selected_index], selected_index),
            expanded=True,
            key=f"{key_prefix}_inspection_{selected_index}",
            type="compact",
            width="stretch",
            on_change="rerun",
        )
        with inspection_panel:
            if inspection_panel.open:
                panel_renderer(items[selected_index], selected_index, content_view)
