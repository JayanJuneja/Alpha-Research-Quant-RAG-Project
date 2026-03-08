# Architecture

## System Overview

AlphaResearch is a four-layer architecture designed for production financial document intelligence.

## Layer 1: Document Processing

The ingestion pipeline transforms raw documents into enriched, searchable chunks.

**Parsers** handle format-specific extraction:
- `PDFParser`: PyMuPDF-based extraction with table detection and page-level sections
- `DOCXParser`: python-docx with heading hierarchy and embedded table extraction
- `SECFilingParser`: HTML-aware parser for EDGAR filings with ITEM section recognition
- `TXTParser` / `MarkdownParser`: Structure-preserving text extraction

**Financial Chunker** is the key differentiator:
- Tables are never split (a split financial table is useless)
- Section headers stay attached to their content
- Footnotes are kept intact
- Body text uses paragraph-aware splitting with overlap

**Enrichment** adds domain intelligence:
- `MetricExtractor`: Regex patterns for revenue, income, EPS, margins
- `SentimentAnalyzer`: Loughran-McDonald dictionary (not generic VADER)

## Layer 2: Retrieval Engine

Four-stage hybrid retrieval:

1. **FAISS Dense Search** — Semantic similarity via sentence-transformer embeddings
2. **BM25 Sparse Search** — Keyword matching for exact terms (tickers, ratios)
3. **Reciprocal Rank Fusion** — Combines dense + sparse using rank positions (scale-invariant)
4. **Cross-Encoder Reranking** — ms-marco-MiniLM jointly scores query-document pairs

## Layer 3: Generation

- Abstracted LLM interface (OpenAI / Anthropic swappable)
- Query-type-aware prompt routing (general / comparison / metric)
- Citation engine maps claims to source chunks
- Sliding-window conversational memory

## Layer 4: Evaluation

- RAGAS framework: faithfulness, relevancy, precision, recall
- Custom financial metrics: numerical accuracy, citation completeness
- Golden dataset of 12+ curated finance Q&A pairs

## Data Flow

```
Document → Parser → Sections → Chunker → Chunks → Embedder → FAISS
                                    ↓
                              Enrichment → Metrics + Sentiment → SQLite

Query → Condense → [FAISS + BM25] → RRF → Reranker → Top-K → LLM → Cited Answer
```
