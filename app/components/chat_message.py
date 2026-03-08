"""Chat message component with citation rendering."""

import streamlit as st


def render_chat_message(message: dict) -> None:
    """Render a single chat message with optional citations."""
    avatar = "👤" if message["role"] == "user" else "📊"

    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

        citations = message.get("citations", [])
        if citations:
            with st.expander(f"📎 {len(citations)} sources"):
                for i, cite in enumerate(citations, 1):
                    source = cite.get("source", "Unknown")
                    section = cite.get("section", "")
                    st.markdown(f"**[{i}]** {source} → {section}")
                    if cite.get("excerpt"):
                        st.caption(f"_{cite['excerpt'][:120]}_")
