# Setup Guide

## Prerequisites

- Python 3.11 or higher
- 4GB+ RAM (for embedding models)
- OpenAI API key OR Anthropic API key

## Installation

### Option 1: Local Setup

```bash
# Clone
git clone https://github.com/jayan/AlphaResearch.git
cd AlphaResearch

# Install dependencies
make setup
# OR: pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY or ANTHROPIC_API_KEY

# Run
make run
# OR: streamlit run app/main.py
```

### Option 2: Docker

```bash
cp .env.example .env
# Edit .env with API keys

docker compose build
docker compose up -d

# Access at http://localhost:8501
```

## Configuration

All settings are in `.env`. Key options:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNKING_STRATEGY` | `financial` | `recursive`, `semantic`, or `financial` |
| `RETRIEVAL_TOP_K` | `20` | Initial retrieval candidates |
| `RERANK_TOP_K` | `5` | Final results after reranking |

## First Run

1. Start the app: `make run`
2. Go to **📁 Documents** in the sidebar
3. Upload a PDF or search SEC EDGAR by ticker (try "AAPL")
4. Go to **💬 Research Chat** and ask a question
5. Check **📈 Analytics** for extracted metrics

## Running Tests

```bash
make test          # Run all tests
make test-cov      # With coverage report
make eval          # Run RAGAS evaluation
make lint          # Code quality check
```

## Troubleshooting

**"No module named 'fitz'"** — Install PyMuPDF: `pip install PyMuPDF`

**Slow first query** — The embedding model downloads on first use (~90MB). Subsequent runs are cached.

**CUDA/GPU** — The system runs on CPU by default. For GPU acceleration, install `faiss-gpu` and set `EMBEDDING_DEVICE=cuda` in `.env`.
