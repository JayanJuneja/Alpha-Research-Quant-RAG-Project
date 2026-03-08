"""Sidebar component with navigation and pipeline status."""

import streamlit as st


def render_sidebar(pipeline) -> str:
    """Render sidebar and return selected page."""
    with st.sidebar:
        st.markdown('<div class="main-header">📊 AlphaResearch</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Quantitative Finance RAG Intelligence</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        if pipeline.is_ready:
            st.markdown(
                f"🟢 **Ready** — {pipeline.document_count} docs, "
                f"{pipeline.chunk_count} chunks"
            )
        else:
            st.markdown("🟡 **No Documents Loaded**")

        st.divider()

        page = st.radio(
            "Navigation",
            ["💬 Research Chat", "📁 Documents", "📈 Analytics", "🔬 Evaluation"],
            label_visibility="collapsed",
        )

        st.divider()

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            pipeline.reset_memory()
            st.rerun()

        if st.button("♻️ Reset All", use_container_width=True):
            pipeline.clear()
            st.session_state.messages = []
            st.rerun()

        with st.expander("⚙️ Settings"):
            st.selectbox("LLM Provider", ["openai", "anthropic"], key="llm_provider")
            st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="temperature")
            st.slider("Top-K Results", 1, 20, 5, key="top_k")
            st.checkbox("Enable Reranker", value=True, key="use_reranker")

        return page
