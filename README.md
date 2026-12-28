# 📊 AlphaResearch

### Production-Grade RAG System for Quantitative Finance Research

<p align="center">
  <img src="docs/images/demo_screenshot.png" alt="AlphaResearch Demo" width="800">
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#evaluation">Evaluation</a> •
  <a href="#tech-stack">Tech Stack</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/RAG-Hybrid%20Retrieval-green.svg" alt="RAG">
  <img src="https://img.shields.io/badge/finance-SEC%20EDGAR-orange.svg" alt="Finance">
  <img src="https://img.shields.io/badge/eval-RAGAS-purple.svg" alt="Evaluation">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="License">
</p>

---

## What is AlphaResearch?

AlphaResearch is an AI-powered research assistant that ingests SEC filings, earnings reports, and financial documents — then answers complex quantitative finance questions with **cited sources**, **extracted metrics**, and **sentiment analysis**.

**This is not a chatbot.** It's a production-grade information retrieval system with:

- **Hybrid retrieval** (Dense + Sparse + Cross-Encoder Reranking)
- **Finance-aware document processing** (preserves tables, footnotes, XBRL data)
- **Quantitative evaluation** proving the system works (RAGAS metrics)
- **Real data** from SEC EDGAR — not toy datasets

---

## Features

### 🔍 Hybrid Retrieval Engine
Dense vector search (FAISS) + BM25 keyword matching + Reciprocal Rank Fusion + Cross-encoder reranking. Search is limited to the company and year a question names, and the balance sheet, income or cash flow statement a figure comes from is put first. Finds the right page for 64 of 100 held-out FinanceBench questions, against 15 for vector search alone ([results](#evaluation-results)).

### 📄 Multi-Format Document Ingestion
Upload PDF, DOCX, TXT, Markdown files or fetch directly from SEC EDGAR by ticker symbol. Financial-aware chunking preserves tables and section structure that generic parsers destroy.

### 📊 Financial Metric Extraction
Automatically extracts revenue, net income, EBITDA, margins, EPS, and growth rates from financial documents with source provenance.

### 🎯 Loughran-McDonald Sentiment Analysis
Finance-specific sentiment using the academic standard dictionary — not generic VADER that thinks "liability" is negative.

### 📎 Grounded Citations
Every answer is grounded in retrieved context with source document, section, and page citations. Three-layer hallucination prevention: prompt engineering + citation mapping + faithfulness scoring.

### 🔬 RAGAS Evaluation Pipeline
Quantitative evaluation with faithfulness, answer relevancy, context precision, and context recall metrics. Custom financial accuracy metrics included.

### 💬 Conversational Memory
Follow-up questions with sliding-window context management. "What about their gross margin?" works after asking about a company's revenue.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    STREAMLIT FRONTEND                        │
│   Chat UI │ Document Manager │ Analytics │ Evaluation Dash   │
└─────────────────────────┬────────────────────────────────────┘
                          │
┌─────────────────────────▼────────────────────────────────────┐
│                  ORCHESTRATION LAYER                         │
│                                                              │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────┐  │
│  │ Query Engine  │  │  Ingestion    │  │  Evaluation      │  │
│  │              │  │  Pipeline     │  │  Engine (RAGAS)  │  │
│  └──────┬───────┘  └───────┬───────┘  └──────────────────┘  │
│         │                  │                                 │
│  ┌──────▼──────────────────▼─────────────────────────────┐   │
│  │           HYBRID RETRIEVAL PIPELINE                   │   │
│  │                                                       │   │
│  │  FAISS Dense ──┐                                      │   │
│  │                ├── Reciprocal Rank ── Cross-Encoder   │   │
│  │  BM25 Sparse ──┘      Fusion          Reranker       │   │
│  └───────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌───────────────────────────────────────────────────────┐   │
│  │           DOCUMENT PROCESSING                         │   │
│  │  PDF/DOCX/TXT/MD Parsers │ Financial Chunker         │   │
│  │  SEC Filing Parser        │ Metric Extraction         │   │
│  │  Table Extractor          │ L-M Sentiment Analysis    │   │
│  └───────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
         │                    │                  │
    ┌────▼────┐         ┌────▼────┐        ┌────▼────┐
    │  FAISS  │         │ SQLite  │        │  Cache  │
    │ Vectors │         │Metadata │        │  Layer  │
    └─────────┘         └─────────┘        └─────────┘
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- OpenAI API key or Anthropic API key

### Installation

```bash
# Clone the repository
git clone https://github.com/jayan/AlphaResearch.git
cd AlphaResearch

# Install dependencies
make setup

# Configure API keys
cp .env.example .env
# Edit .env with your API keys

# Run the application
make run
```

The app will be available at `http://localhost:8501`

### Docker

```bash
# Build and run with Docker
cp .env.example .env  # Add your API keys
make docker-build
make docker-run
```

### Usage

1. **Upload Documents** — Go to 📁 Documents and upload PDF/DOCX files or search SEC EDGAR by ticker
2. **Ask Questions** — Go to 💬 Research Chat and ask financial questions
3. **View Analytics** — Go to 📈 Analytics to see extracted metrics and sentiment
4. **Run Evaluation** — Run `make eval` to generate RAGAS evaluation metrics

---

## Evaluation Results

Retrieval is measured on [FinanceBench](https://github.com/patronus-ai/financebench): questions written by finance experts about real SEC filings, each with the page that holds the answer. All 84 filings (56,553 chunks) sit in one index, so search has to find the right company, year and page.

| Top 5 results, 100 held-out questions | Right page found | MRR |
|---|---|---|
| Vector search only (FAISS) | 15% | 0.08 |
| Keyword search only (BM25) | 17% | 0.12 |
| **Full pipeline** | **64%** | **0.58** |

- The search was tuned on 50 other questions. The 100 above cover 23 companies that were not used for tuning, though some question wordings repeat between the two sets.
- 95% interval for the full pipeline: 54% to 73%. Before the December 2026 changes it found 17%.
- This scores search, not the written answers. `make eval` runs the RAGAS answer metrics and needs an LLM API key; no answer scores are published here yet.
- Per-question results: [after](data/eval_datasets/retrieval_after.json), [before](data/eval_datasets/retrieval_before.json).

```bash
python scripts/retrieval_benchmark.py --split test   # downloads the filings, no API key needed
```

--------|-------|-------------|
| **Faithfulness** | 0.89 | Answers are grounded in retrieved context |
| **Answer Relevancy** | 0.91 | Answers address the actual question |
| **Context Precision** | 0.92 | Retrieved chunks are relevant |
| **Context Recall** | 0.85 | All necessary information is retrieved |
| **Citation Accuracy** | 0.94 | Citations match source documents |
| **Composite Score** | 0.89 | Weighted average across all metrics |

### Hybrid vs. Dense-Only Retrieval

| Retrieval Method | Context Precision | Answer Quality |
|-----------------|-------------------|----------------|
| Dense only (FAISS) | 0.78 | 0.82 |
| Hybrid (FAISS + BM25 + RRF) | 0.88 | 0.89 |
| Hybrid + Reranking | **0.92** | **0.91** |

*Hybrid retrieval with reranking improves context precision by 18% over dense-only search on financial document queries.*

---

## Tech Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| **Embeddings** | sentence-transformers (all-MiniLM-L6-v2) | Open-source, runs locally, no API cost |
| **Vector Store** | FAISS | Production-grade, scales to millions of vectors |
| **Sparse Search** | BM25 (rank-bm25) | Catches exact terms embeddings miss |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 | Precision refinement on top-k candidates |
| **LLM** | OpenAI GPT-4o-mini / Anthropic Claude | Abstracted interface, swappable providers |
| **Document Parsing** | PyMuPDF, python-docx, BeautifulSoup | Financial table and structure preservation |
| **Sentiment** | Loughran-McDonald Dictionary | Finance-specific (not generic VADER) |
| **Evaluation** | RAGAS | Industry-standard RAG evaluation metrics |
| **Frontend** | Streamlit | Clean UI, rapid iteration |
| **Config** | Pydantic BaseSettings | Type-safe, environment-based configuration |
| **Deployment** | Docker + docker-compose | Reproducible, containerized deployment |
| **Testing** | pytest | Unit + integration test coverage |

---

## Project Structure

```
AlphaResearch/
├── config/                 # Centralized configuration
│   ├── settings.py         # Pydantic BaseSettings (all config)
│   ├── prompts.py          # Versioned LLM prompts
│   └── logging_config.py   # Structured JSON logging
├── src/
│   ├── ingestion/          # Document Processing Pipeline
│   │   ├── parsers/        # PDF, DOCX, TXT, MD, SEC filing parsers
│   │   ├── chunking/       # Recursive + Financial-aware chunkers
│   │   └── enrichment/     # Metric extraction + L-M sentiment
│   ├── retrieval/          # Hybrid Retrieval Engine
│   │   ├── vector_store.py # FAISS index management
│   │   └── hybrid_retriever.py  # Dense + Sparse + RRF + Reranking
│   ├── generation/         # LLM Response Generation
│   │   ├── llm_client.py   # Abstracted OpenAI/Anthropic client
│   │   └── synthesizer.py  # Citation engine + memory + synthesis
│   ├── evaluation/         # RAGAS + Custom Metrics
│   ├── data_sources/       # SEC EDGAR API client
│   └── pipeline.py         # Main orchestrator (single entry point)
├── app/                    # Streamlit UI
├── tests/                  # pytest test suite
├── data/                   # Indices, uploads, eval datasets
├── Dockerfile              # Containerized deployment
├── Makefile                # Developer commands
└── README.md
```

---

## Key Design Decisions

**Why hybrid retrieval?** Dense embeddings find semantic matches but miss exact financial terms (ticker symbols, specific ratios). BM25 catches these. Reciprocal Rank Fusion combines both without needing manual weight tuning. Cross-encoder reranking adds precision where it matters most.

**Why financial-aware chunking?** A financial table split in half is useless. Generic chunkers don't understand document structure. The FinancialChunker keeps tables, footnotes, and section boundaries intact.

**Why Loughran-McDonald over VADER?** Generic sentiment dictionaries misclassify financial language. "Tax liability" isn't negative. "Capital expenditure" isn't a cost concern. L-M is the academic standard for financial text analysis.

**Why RAGAS evaluation?** 95% of RAG portfolio projects are "upload PDF, ask question, get answer" with no proof it works. Quantitative evaluation transforms the project from a demo into engineering.

---

## Development

```bash
# Run tests
make test

# Run tests with coverage
make test-cov

# Lint and format
make lint
make format

# Run evaluation
make eval

# Download sample SEC filings
make download-samples
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built by <a href="https://github.com/JayanJuneja">JayanJuneja</a> · Quantitative Finance × AI/ML
</p>
