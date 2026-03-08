"""Documents page — upload, manage, and import SEC filings."""

from pathlib import Path

import streamlit as st


def render(pipeline):
    """Render the document management page."""
    st.markdown("## 📁 Document Manager")

    tab1, tab2 = st.tabs(["📤 Upload Documents", "🏛️ SEC EDGAR Search"])

    with tab1:
        st.caption("Upload PDF, DOCX, TXT, or Markdown files for analysis.")

        uploaded_files = st.file_uploader(
            "Drop financial documents here",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files and st.button("🚀 Process Documents", use_container_width=True):
            for uploaded_file in uploaded_files:
                save_dir = Path("data/uploads")
                save_dir.mkdir(parents=True, exist_ok=True)
                save_path = save_dir / uploaded_file.name
                save_path.write_bytes(uploaded_file.getbuffer())

                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        result = pipeline.ingest(save_path)
                        st.success(
                            f"✅ **{result.title}** — "
                            f"{result.chunk_count} chunks, "
                            f"{len(result.metrics)} metrics extracted"
                        )
                    except Exception as e:
                        st.error(f"❌ Failed: {e}")

    with tab2:
        st.caption("Search and import filings directly from SEC EDGAR.")

        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            ticker = st.text_input("Ticker Symbol", placeholder="AAPL").upper()
        with col2:
            filing_type = st.selectbox("Filing Type", ["10-K", "10-Q", "8-K"])
        with col3:
            count = st.number_input("Results", min_value=1, max_value=10, value=3)

        if ticker and st.button("🔍 Search SEC EDGAR", use_container_width=True):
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
                        if st.button("Import", key=f"imp_{filing.accession_number}"):
                            with st.spinner("Downloading and processing..."):
                                path = client.download_filing(filing)
                                if path:
                                    result = pipeline.ingest(path)
                                    st.success(f"✅ {result.chunk_count} chunks imported")
                                else:
                                    st.error("Download failed")
            else:
                st.warning(f"No {filing_type} filings found for {ticker}")

    # Loaded documents
    st.divider()
    st.markdown("### 📚 Loaded Documents")
    docs = pipeline.get_all_documents()

    if docs:
        for doc in docs:
            with st.container():
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.markdown(f"**{doc['title']}**")
                    st.caption(
                        f"{doc['type'].upper()} · {doc['word_count']:,} words · "
                        f"{doc['chunk_count']} chunks"
                    )
                with col2:
                    st.metric("Metrics", doc["metrics_found"])
                with col3:
                    score = doc.get("sentiment_score", 0)
                    color = "🟢" if score > 0.05 else "🔴" if score < -0.05 else "🟡"
                    st.metric("Sentiment", f"{color} {score:.2f}")
    else:
        st.info("No documents loaded yet. Upload files or search SEC EDGAR above.")
