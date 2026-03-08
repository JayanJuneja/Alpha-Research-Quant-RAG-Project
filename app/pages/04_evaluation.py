"""Evaluation page — RAGAS metrics dashboard and retrieval quality analysis."""

import json
from pathlib import Path

import streamlit as st


def render(pipeline):
    """Render the evaluation dashboard."""
    st.markdown("## 🔬 Evaluation Dashboard")
    st.caption("Quantitative evaluation of retrieval and generation quality.")

    eval_path = Path("data/eval_datasets/results.json")

    if eval_path.exists():
        with open(eval_path) as f:
            report = json.load(f)

        metrics = report.get("aggregate_metrics", {})

        # Header metrics
        cols = st.columns(6)
        metric_config = [
            ("🎯 Faithfulness", "faithfulness"),
            ("📌 Relevancy", "answer_relevancy"),
            ("🔍 Precision", "context_precision"),
            ("📊 Recall", "context_recall"),
            ("📎 Citation Acc.", "citation_accuracy"),
            ("⭐ Composite", "composite_score"),
        ]

        for col, (label, key) in zip(cols, metric_config):
            with col:
                value = metrics.get(key, 0)
                st.metric(label=label, value=f"{value:.1%}")

        # Per-sample results table
        st.markdown("### Per-Sample Results")
        results = report.get("per_sample_results", [])
        if results:
            import pandas as pd

            df = pd.DataFrame(results)
            st.dataframe(
                df.style.background_gradient(
                    cmap="RdYlGn", subset=[c for c in df.columns if c != "question"]
                ),
                use_container_width=True,
                hide_index=True,
            )

        # Methodology note
        with st.expander("📖 Evaluation Methodology"):
            st.markdown("""
            **Metrics explained:**

            - **Faithfulness** — Is the answer grounded in retrieved context? (no hallucination)
            - **Answer Relevancy** — Does the answer address the actual question asked?
            - **Context Precision** — Are the retrieved chunks relevant to the query?
            - **Context Recall** — Did we retrieve all the information needed?
            - **Citation Accuracy** — Do citations correctly reference source material?
            - **Composite Score** — Weighted average (Faithfulness: 30%, Relevancy: 25%,
              Precision: 25%, Recall: 20%)

            **How to run evaluation:**
            ```bash
            make eval
            ```
            """)
    else:
        st.info("No evaluation results found. Run `make eval` to generate metrics.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Quick evaluation:**
            ```bash
            # Ingest sample documents first
            make download-samples

            # Run evaluation
            make eval
            ```
            """)
        with col2:
            st.markdown("""
            **What gets tested:**
            - 12+ curated finance Q&A pairs
            - RAGAS framework metrics
            - Custom financial accuracy checks
            - Hybrid vs dense-only comparison
            """)
