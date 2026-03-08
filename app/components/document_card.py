"""Document card component for document list display."""

from typing import Any

import streamlit as st


def render_document_card(doc: dict[str, Any]) -> None:
    """Render a single document card with metadata."""
    sentiment = doc.get("sentiment_score", 0)
    sentiment_icon = "🟢" if sentiment > 0.05 else "🔴" if sentiment < -0.05 else "🟡"

    st.markdown(
        f"""
    <div style="
        background: #1e293b;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid #334155;
    ">
        <div style="font-weight: 600; color: #f1f5f9;">
            {doc.get("title", "Untitled")}
        </div>
        <div style="font-size: 0.8rem; color: #94a3b8; margin-top: 4px;">
            {doc.get("type", "").upper()} · {doc.get("word_count", 0):,} words ·
            {doc.get("chunk_count", 0)} chunks · {doc.get("metrics_found", 0)} metrics ·
            {sentiment_icon} {sentiment:+.2f}
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
