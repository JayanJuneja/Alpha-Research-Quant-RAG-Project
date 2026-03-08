"""Metric card component for financial metric display."""

import streamlit as st


def render_metric_card(
    label: str,
    value: str,
    subtitle: str = "",
    delta: str | None = None,
) -> None:
    """Render a styled metric card."""
    st.markdown(
        f"""
    <div style="
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-radius: 12px;
        padding: 1.25rem;
        border: 1px solid #334155;
    ">
        <div style="font-size: 0.75rem; color: #94a3b8; text-transform: uppercase;
                    letter-spacing: 0.05em;">
            {label}
        </div>
        <div style="font-size: 1.75rem; font-weight: 700; color: #f1f5f9; margin: 4px 0;">
            {value}
        </div>
        {
            "<div style='font-size: 0.8rem; color: #94a3b8;'>" + subtitle + "</div>"
            if subtitle
            else ""
        }
    </div>
    """,
        unsafe_allow_html=True,
    )
