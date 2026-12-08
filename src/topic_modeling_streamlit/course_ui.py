from collections.abc import Callable
from html import escape
from inspect import signature
from typing import Literal

import streamlit as st


def apply_ui_styles() -> None:
    st.html(
        """
        <style>
        [data-testid="stSidebar"][aria-expanded="false"] {
            display: none;
        }
        [role="tab"][aria-selected="true"] {
            color: inherit;
        }
        [data-testid="stMain"] input::placeholder {
            color: currentColor;
            opacity: 1;
        }
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span {
            color: inherit;
        }
        [data-testid="stDataFrame"] button[aria-label="Show/hide columns"],
        [data-testid="stDataFrame"] button[aria-label="Download as CSV"],
        [data-testid="stDataFrame"] button[aria-label="Search"],
        [data-testid="stDataFrame"] button[aria-label="Fullscreen"] {
            min-width: 24px;
            min-height: 24px;
        }
        .corpus-passage {
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }
        .st-key-course_run button:enabled {
            color: #fff;
            background-color: #c52e39;
            border-color: #c52e39;
        }
        .st-key-course_run button:enabled:hover {
            background-color: #a51f2b;
            border-color: #a51f2b;
        }
        .st-key-course_run button:enabled:active {
            background-color: #8c1622;
            border-color: #8c1622;
        }
        .st-key-course_run button:focus-visible {
            outline: 2px solid #fff;
            outline-offset: 1px;
            box-shadow: 0 0 0 5px #a51f2b;
        }
        </style>
        """
    )


def passage_text(text: str, language: Literal["ja", "en"]) -> None:
    st.html(f'<p lang="{language}" class="corpus-passage">{escape(text)}</p>')


def course_run_button(on_click: Callable[[], None] | None = None) -> bool:
    apply_ui_styles()
    if "unsafe_allow_javascript" in signature(st.html).parameters:
        st.html(
            """
            <script>
            if (!window.courseSidebarLabels) {
                const labelSidebarButtons = () => {
                    document.querySelector('[data-testid="stExpandSidebarButton"]')
                        ?.setAttribute('aria-label', 'Open advanced settings');
                    document.querySelector('[data-testid="stSidebarHeader"] button')
                        ?.setAttribute('aria-label', 'Close advanced settings');
                };
                window.courseSidebarLabels = new MutationObserver(labelSidebarButtons);
                window.courseSidebarLabels.observe(document.body, {childList: true, subtree: true});
                labelSidebarButtons();
            }
            </script>
            """,
            unsafe_allow_javascript=True,
        )
    return st.button(
        "Run course analysis", key="course_run", type="primary", on_click=on_click
    )
