"""
AlphaResearch — Streamlit Application Entry Point

A clean, professional UI for the quantitative finance RAG system.
"""

from pathlib import Path

import streamlit as st

# Page config — must be first Streamlit command
st.set_page_config(
    page_title="AlphaResearch",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional look
st.markdown(
    """
<style>
    /* Global font and color overrides */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');

    .stApp {
        font-family: 'DM Sans', sans-serif;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0a0f1c;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }

    /* Header styling */
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    /* Chat message styling */
    .chat-user {
        background: #1e293b;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        border-left: 3px solid #667eea;
    }
    .chat-assistant {
        background: #0f172a;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        border-left: 3px solid #10b981;
    }

    /* Citation styling */
    .citation-badge {
        display: inline-block;
        background: rgba(102, 126, 234, 0.15);
        color: #667eea;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace;
        margin: 2px;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-radius: 12px;
        padding: 1.25rem;
        border: 1px solid #334155;
        transition: border-color 0.2s;
    }
    .metric-card:hover {
        border-color: #667eea;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f1f5f9;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Document cards */
    .doc-card {
        background: #1e293b;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid #334155;
    }
    .doc-title {
        font-weight: 600;
        color: #f1f5f9;
    }
    .doc-meta {
        font-size: 0.8rem;
        color: #94a3b8;
    }

    /* Status badges */
    .status-ready {
        color: #10b981;
        font-weight: 500;
    }
    .status-empty {
        color: #f59e0b;
        font-weight: 500;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
    }
    ::-webkit-scrollbar-track {
        background: #0f172a;
    }
    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 3px;
    }

    /* Button overrides */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
        transition: opacity 0.2s;
    }
    .stButton > button:hover {
        opacity: 0.9;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        border: 2px dashed #334155;
        border-radius: 12px;
        padding: 1rem;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 500;
    }
</style>
""",
    unsafe_allow_html=True,
)


def init_session_state():
    """Initialize Streamlit session state."""
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
        st.session_state.messages = []
        st.session_state.documents = []
        st.session_state.initialized = False


def get_pipeline():
    """Get or create the pipeline instance."""
    if st.session_state.pipeline is None:
        from src.pipeline import AlphaResearchPipeline

        st.session_state.pipeline = AlphaResearchPipeline(
            enable_reranker=True,
        )
        st.session_state.initialized = True
    return st.session_state.pipeline


def render_sidebar():
    """Render the sidebar with navigation and status."""
    with st.sidebar:
        st.markdown('<div class="main-header">📊 AlphaResearch</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Quantitative Finance RAG Intelligence</div>',
            unsafe_allow_html=True,
        )

        st.divider()

        # Pipeline status
        pipeline = get_pipeline()
        if pipeline.is_ready:
            st.markdown(
                f'<span class="status-ready">● System Ready</span> '
                f"— {pipeline.document_count} docs, {pipeline.chunk_count} chunks",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-empty">● No Documents Loaded</span>',
                unsafe_allow_html=True,
            )

        st.divider()

        # Navigation
        page = st.radio(
            "Navigation",
            ["💬 Research Chat", "📁 Documents", "📈 Analytics", "🔬 Evaluation"],
            label_visibility="collapsed",
        )

        st.divider()

        # Quick actions
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            pipeline.reset_memory()
            st.rerun()

        if st.button("♻️ Reset Pipeline", use_container_width=True):
            pipeline.clear()
            st.session_state.documents = []
            st.session_state.messages = []
            st.rerun()

        # Settings
        with st.expander("⚙️ Settings"):
            st.selectbox("LLM Provider", ["openai", "anthropic"], key="llm_provider")
            st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="temperature")
            st.slider("Top-K Retrieval", 1, 20, 5, key="top_k")
            st.checkbox("Enable Reranker", value=True, key="use_reranker")

        return page


def render_chat_page():
    """Render the main research chat interface."""
    st.markdown("## 💬 Research Chat")
    st.caption(
        "Ask questions about your loaded financial documents. Answers are grounded with citations."
    )

    pipeline = get_pipeline()

    # Display chat history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar="📊"):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    with st.expander(f"📎 Sources ({len(msg['citations'])} citations)"):
                        for i, cite in enumerate(msg["citations"], 1):
                            st.markdown(f"**[{i}]** {cite['source']} → {cite.get('section', '')}")
                            if cite.get("excerpt"):
                                st.caption(f"_{cite['excerpt']}_")

    # Chat input
    if prompt := st.chat_input("Ask about your financial documents..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant", avatar="📊"):
            if not pipeline.is_ready:
                response_text = (
                    "I don't have any documents loaded yet. Please go to the "
                    "**📁 Documents** page to upload financial documents or "
                    "fetch SEC filings first."
                )
                st.markdown(response_text)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                    }
                )
            else:
                with st.spinner("Researching..."):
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
                                st.caption(f"_{cite.excerpt}_")
                            citations_data.append(
                                {
                                    "source": cite.source_title,
                                    "section": cite.section,
                                    "page": cite.page,
                                    "excerpt": cite.excerpt,
                                }
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "citations": citations_data,
                    }
                )


def render_documents_page():
    """Render the document management page."""
    st.markdown("## 📁 Document Manager")

    pipeline = get_pipeline()
    tab1, tab2 = st.tabs(["📤 Upload Documents", "🏛️ SEC EDGAR Search"])

    with tab1:
        st.caption("Upload PDF, DOCX, TXT, or Markdown files.")

        uploaded_files = st.file_uploader(
            "Drop files here",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files and st.button("🚀 Process Documents", use_container_width=True):
            for uploaded_file in uploaded_files:
                save_path = Path("data/uploads") / uploaded_file.name
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_bytes(uploaded_file.getbuffer())

                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        result = pipeline.ingest(save_path)
                        st.success(
                            f"✅ **{result.title}** — "
                            f"{result.chunk_count} chunks, "
                            f"{len(result.metrics)} metrics extracted"
                        )
                        st.session_state.documents.append(result.summary())
                    except Exception as e:
                        st.error(f"❌ Failed to process {uploaded_file.name}: {e}")

    with tab2:
        st.caption("Search and import SEC EDGAR filings directly.")

        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            ticker = st.text_input("Ticker Symbol", placeholder="AAPL").upper()
        with col2:
            filing_type = st.selectbox("Filing Type", ["10-K", "10-Q", "8-K"])
        with col3:
            count = st.number_input("Count", min_value=1, max_value=10, value=3)

        if ticker and st.button("🔍 Search Filings", use_container_width=True):
            from src.data_sources.sec_edgar import SECEdgarClient

            client = SECEdgarClient()

            with st.spinner(f"Searching {filing_type} filings for {ticker}..."):
                filings = client.search_filings(ticker, filing_type, count)

            if filings:
                for filing in filings:
                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        st.markdown(
                            f"**{filing.company_name}** — {filing.filing_type} "
                            f"({filing.filing_date})"
                        )
                    with col_b:
                        if st.button("Import", key=f"import_{filing.accession_number}"):
                            with st.spinner("Downloading and processing..."):
                                path = client.download_filing(filing)
                                if path:
                                    result = pipeline.ingest(path)
                                    st.success(f"✅ Imported {result.chunk_count} chunks")
                                else:
                                    st.error("Download failed")
            else:
                st.warning(f"No {filing_type} filings found for {ticker}")

    # Document list
    st.divider()
    st.markdown("### 📚 Loaded Documents")

    docs = pipeline.get_all_documents()
    if docs:
        for doc in docs:
            with st.container():
                st.markdown(
                    f"""
                <div class="doc-card">
                    <div class="doc-title">{doc["title"]}</div>
                    <div class="doc-meta">
                        {doc["type"].upper()} · {doc["word_count"]:,} words ·
                        {doc["chunk_count"]} chunks · {doc["metrics_found"]} metrics
                        {
                        f" · Sentiment: {doc['sentiment_score']:.2f}"
                        if doc.get("sentiment_score")
                        else ""
                    }
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
    else:
        st.info("No documents loaded. Upload files or import SEC filings above.")


def render_analytics_page():
    """Render the financial analytics dashboard."""
    st.markdown("## 📈 Financial Analytics")

    pipeline = get_pipeline()

    if not pipeline.is_ready:
        st.info("Load documents to see financial analytics.")
        return

    # Display metrics for each document
    for doc_id, result in pipeline.ingested_documents.items():
        st.markdown(f"### {result.title}")

        if result.metrics:
            cols = st.columns(min(len(result.metrics), 4))
            for i, metric in enumerate(result.metrics):
                with cols[i % len(cols)]:
                    value_display = (
                        f"${metric.value:,.0f}"
                        if metric.unit == "USD"
                        else f"{metric.value:.1f}%"
                        if metric.unit == "%"
                        else f"{metric.value}"
                    )
                    st.metric(
                        label=metric.metric_name,
                        value=value_display,
                        help=f"Period: {metric.period} | Confidence: {metric.confidence:.0%}",
                    )
        else:
            st.caption("No financial metrics extracted from this document.")

        # Sentiment
        sent = result.sentiment
        st.markdown(f"""
        **Sentiment Analysis** (Loughran-McDonald):
        Score: `{sent.score:.3f}` |
        Positive: `{sent.positive_count}` |
        Negative: `{sent.negative_count}` |
        Uncertainty: `{sent.uncertainty_count}` |
        Litigious: `{sent.litigious_count}`
        """)

        st.divider()


def render_evaluation_page():
    """Render the evaluation dashboard."""
    st.markdown("## 🔬 Evaluation Dashboard")
    st.caption("Quantitative evaluation of retrieval and generation quality using RAGAS metrics.")

    eval_path = Path("data/eval_datasets/results.json")
    if eval_path.exists():
        import json

        with open(eval_path) as f:
            report = json.load(f)

        metrics = report.get("aggregate_metrics", {})

        # Metric cards
        cols = st.columns(4)
        metric_names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        metric_icons = ["🎯", "📌", "🔍", "📊"]

        for col, name, icon in zip(cols, metric_names, metric_icons):
            with col:
                value = metrics.get(name, 0)
                st.metric(
                    label=f"{icon} {name.replace('_', ' ').title()}",
                    value=f"{value:.1%}",
                )

        # Per-sample results
        st.markdown("### Per-Sample Results")
        results = report.get("per_sample_results", [])
        if results:
            import pandas as pd

            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "No evaluation results found. Run `make eval` to generate evaluation metrics, "
            "or upload a results JSON file."
        )

        st.markdown("""
        **How evaluation works:**

        1. A curated set of finance Q&A pairs tests the pipeline end-to-end
        2. RAGAS metrics measure faithfulness, relevancy, and retrieval quality
        3. Custom metrics check citation accuracy for financial claims
        4. Results are saved to `data/eval_datasets/results.json`
        """)


def main():
    """Main application entry point."""
    init_session_state()
    page = render_sidebar()

    if page == "💬 Research Chat":
        render_chat_page()
    elif page == "📁 Documents":
        render_documents_page()
    elif page == "📈 Analytics":
        render_analytics_page()
    elif page == "🔬 Evaluation":
        render_evaluation_page()


if __name__ == "__main__":
    main()
