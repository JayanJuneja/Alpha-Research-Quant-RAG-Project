# API Reference

## AlphaResearchPipeline

The main entry point for all operations.

```python
from src.pipeline import AlphaResearchPipeline

pipeline = AlphaResearchPipeline(enable_reranker=True, index_name="default")
```

### Methods

#### `ingest(file_path) → IngestionResult`
Ingest a document: parse, chunk, enrich, embed, and store.

```python
result = pipeline.ingest("data/sample_docs/AAPL_10K_2024.pdf")
print(result.chunk_count)     # 47
print(result.metrics)         # [FinancialMetric(...), ...]
print(result.sentiment.score) # 0.124
```

#### `query(question, top_k=None, use_reranker=True) → RAGResponse`
Answer a question using the RAG pipeline.

```python
response = pipeline.query("What was Apple's revenue in FY2024?")
print(response.answer)           # "Apple's total revenue..."
print(response.citations)        # [Citation(...), ...]
print(response.full_response())  # Answer + formatted citations
```

#### `get_document_metrics(document_id) → dict`
Get extracted financial metrics for a specific document.

#### `get_all_documents() → list[dict]`
Get summaries of all ingested documents.

#### `clear()`
Reset the entire pipeline (vector store, documents, memory).

#### `reset_memory()`
Clear conversational memory only.

### Properties

- `document_count: int` — Number of ingested documents
- `chunk_count: int` — Total vectors in the store
- `is_ready: bool` — Whether the pipeline has documents loaded

## IngestionResult

Returned by `pipeline.ingest()`.

- `document: ParsedDocument` — Full parsed document
- `chunks: list[Chunk]` — Generated chunks
- `metrics: list[FinancialMetric]` — Extracted financial metrics
- `sentiment: SentimentResult` — L-M sentiment analysis
- `summary() → dict` — Summary for UI display

## RAGResponse

Returned by `pipeline.query()`.

- `answer: str` — Generated answer text
- `citations: list[Citation]` — Source citations
- `query: str` — Original query
- `retrieval_results: list[RetrievalResult]` — Retrieved chunks
- `has_citations: bool` — Whether citations exist
- `source_count: int` — Unique source documents
- `full_response() → str` — Answer with citations appended

## HybridRetriever

For direct retrieval access (useful for evaluation/comparison).

```python
# Dense only
results = pipeline.retriever.dense_only("revenue growth", top_k=5)

# Sparse only
results = pipeline.retriever.sparse_only("AAPL P/E ratio", top_k=5)

# Full hybrid
results = pipeline.retriever.retrieve("Compare margins", use_reranker=True)
```

## SECEdgarClient

Direct SEC EDGAR access.

```python
from src.data_sources.sec_edgar import SECEdgarClient

client = SECEdgarClient()
filings = client.search_filings("AAPL", "10-K", count=3)
path = client.download_filing(filings[0])
```
