"""Analytics page — financial metrics dashboard and sentiment visualization."""

import streamlit as st


def render(pipeline):
    """Render the financial analytics dashboard."""
    st.markdown("## 📈 Financial Analytics")

    if not pipeline.is_ready:
        st.info("Load documents to see financial analytics.")
        return

    for doc_id, result in pipeline.ingested_documents.items():
        st.markdown(f"### {result.title}")

        # Metrics
        if result.metrics:
            cols = st.columns(min(len(result.metrics), 4))
            for i, metric in enumerate(result.metrics):
                with cols[i % len(cols)]:
                    if metric.unit == "USD":
                        display = f"${metric.value:,.0f}"
                    elif metric.unit == "%":
                        display = f"{metric.value:.1f}%"
                    elif metric.unit == "USD/share":
                        display = f"${metric.value:.2f}"
                    else:
                        display = f"{metric.value}"

                    st.metric(
                        label=metric.metric_name,
                        value=display,
                        help=f"Period: {metric.period} | Confidence: {metric.confidence:.0%}",
                    )
        else:
            st.caption("No financial metrics extracted.")

        # Sentiment breakdown
        sent = result.sentiment
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Score", f"{sent.score:+.3f}")
        col2.metric("Positive", sent.positive_count)
        col3.metric("Negative", sent.negative_count)
        col4.metric("Uncertainty", sent.uncertainty_count)
        col5.metric("Litigious", sent.litigious_count)

        if sent.key_phrases:
            st.caption(f"Key terms: {', '.join(sent.key_phrases[:8])}")

        st.divider()
