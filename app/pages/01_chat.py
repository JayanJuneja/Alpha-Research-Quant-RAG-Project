"""Research Chat page — main Q&A interface with streaming and citations."""

import streamlit as st


def render(pipeline):
    """Render the research chat interface."""
    st.markdown("## 💬 Research Chat")
    st.caption(
        "Ask questions about your loaded financial documents. Answers are grounded with citations."
    )

    # Chat history display
    for msg in st.session_state.get("messages", []):
        avatar = "👤" if msg["role"] == "user" else "📊"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander(f"📎 Sources ({len(msg['citations'])} citations)"):
                    for i, cite in enumerate(msg["citations"], 1):
                        st.markdown(f"**[{i}]** {cite['source']} → {cite.get('section', '')}")
                        if cite.get("excerpt"):
                            st.caption(f"_{cite['excerpt'][:120]}_")

    # Chat input
    if prompt := st.chat_input("Ask about your financial documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="📊"):
            if not pipeline.is_ready:
                msg = (
                    "I don't have any documents loaded yet. Head to **📁 Documents** "
                    "to upload financial documents or fetch SEC filings."
                )
                st.markdown(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
            else:
                with st.spinner("Analyzing documents..."):
                    response = pipeline.query(
                        question=prompt,
                        top_k=st.session_state.get("top_k", 5),
                        use_reranker=st.session_state.get("use_reranker", True),
                    )

                st.markdown(response.answer)

                citations_data = []
                if response.has_citations:
                    with st.expander(f"📎 Sources ({response.source_count} citations)"):
                        for i, cite in enumerate(response.citations, 1):
                            st.markdown(f"**[{i}]** {cite.source_title} → {cite.section}")
                            if cite.excerpt:
                                st.caption(f"_{cite.excerpt[:120]}_")
                            citations_data.append(
                                {
                                    "source": cite.source_title,
                                    "section": cite.section,
                                    "page": cite.page,
                                    "excerpt": cite.excerpt[:150],
                                }
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "citations": citations_data,
                    }
                )
