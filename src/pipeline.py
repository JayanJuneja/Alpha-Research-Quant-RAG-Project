"""
AlphaResearch — Main RAG Pipeline

This is the single entry point that orchestrates the entire system:
Ingest → Retrieve → Generate → Cite

Usage:
    pipeline = AlphaResearchPipeline()
    pipeline.ingest("path/to/filing.pdf")
    response = pipeline.query("What was Apple's revenue in FY2024?")
    print(response.full_response())
"""

from pathlib import Path
from typing import Any

from config.logging_config import get_logger, new_correlation_id
from config.settings import settings
from src.generation.synthesizer import RAGResponse, ResponseSynthesizer
from src.ingestion.pipeline import IngestionPipeline, IngestionResult
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalResult
from src.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


class AlphaResearchPipeline:
    """
    Production RAG pipeline for quantitative finance research.

    Provides a clean API for:
    - Document ingestion (PDF, DOCX, TXT, MD, SEC filings)
    - Question answering with citations
    - Financial metric extraction
    - Evaluation

    All complexity is encapsulated — the caller just calls ingest() and query().
    """

    def __init__(
        self,
        enable_reranker: bool = True,
        index_name: str = "default",
    ):
        # Core components
        self.vector_store = VectorStore()
        self.ingestion = IngestionPipeline()
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            enable_reranker=enable_reranker,
        )
        self.synthesizer = ResponseSynthesizer()

        # State
        self.index_name = index_name
        self.ingested_documents: dict[str, IngestionResult] = {}

        # Try to load existing index
        if self.vector_store.load(index_name):
            self.retriever.build_index()
            logger.info(f"Loaded existing index '{index_name}' ({self.vector_store.size} vectors)")

    def ingest(self, file_path: str | Path) -> IngestionResult:
        """
        Ingest a single document into the pipeline.

        Parses, chunks, enriches, embeds, and stores the document.

        Args:
            file_path: Path to the document file.

        Returns:
            IngestionResult with chunks, metrics, and sentiment.
        """
        cid = new_correlation_id()
        logger.info(f"Ingesting document: {file_path}", extra={"correlation_id": cid})

        # Run ingestion pipeline
        result = self.ingestion.ingest(file_path)

        # Add chunks to vector store
        self.vector_store.add_chunks(result.chunks)

        # Rebuild BM25 index
        self.retriever.build_index()

        # Store ingestion result
        self.ingested_documents[result.document_id] = result

        # Persist index
        self.vector_store.save(self.index_name)

        logger.info(
            f"Ingested: {result.title} → {result.chunk_count} chunks, "
            f"{len(result.metrics)} metrics",
            extra={"correlation_id": cid},
        )

        return result

    def ingest_batch(self, file_paths: list[str | Path]) -> list[IngestionResult]:
        """Ingest multiple documents."""
        results = []
        for path in file_paths:
            try:
                result = self.ingest(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {path}: {e}")
        return results

    def query(
        self,
        question: str,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> RAGResponse:
        """
        Answer a question using the RAG pipeline.

        Args:
            question: User's question.
            top_k: Number of chunks to retrieve.
            use_reranker: Whether to use cross-encoder reranking.

        Returns:
            RAGResponse with answer, citations, and metadata.
        """
        cid = new_correlation_id()
        logger.info(f"Query: {question}", extra={"correlation_id": cid})

        # 1. Retrieve relevant chunks
        retrieval_results = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            use_reranker=use_reranker,
        )

        logger.info(
            f"Retrieved {len(retrieval_results)} chunks",
            extra={"correlation_id": cid},
        )

        # 2. Generate grounded response
        response = self.synthesizer.generate(
            query=question,
            retrieval_results=retrieval_results,
        )

        logger.info(
            f"Generated response: {len(response.answer)} chars, "
            f"{response.source_count} sources",
            extra={"correlation_id": cid},
        )

        return response

    def query_stream(self, question: str, top_k: int | None = None):
        """Stream a response token by token (for UI)."""
        retrieval_results = self.retriever.retrieve(query=question, top_k=top_k)
        return self.synthesizer.generate(
            query=question,
            retrieval_results=retrieval_results,
            stream=True,
        ), retrieval_results

    def get_document_metrics(self, document_id: str) -> dict[str, Any]:
        """Get extracted financial metrics for a document."""
        result = self.ingested_documents.get(document_id)
        if not result:
            return {}
        return {
            "metrics": [
                {
                    "name": m.metric_name,
                    "value": m.value,
                    "unit": m.unit,
                    "period": m.period,
                    "confidence": m.confidence,
                }
                for m in result.metrics
            ],
            "sentiment": {
                "score": result.sentiment.score,
                "positive": result.sentiment.positive_count,
                "negative": result.sentiment.negative_count,
                "uncertainty": result.sentiment.uncertainty_count,
            },
        }

    def get_all_documents(self) -> list[dict[str, Any]]:
        """Get summary of all ingested documents."""
        return [result.summary() for result in self.ingested_documents.values()]

    def clear(self) -> None:
        """Clear all data and reset the pipeline."""
        self.vector_store.clear()
        self.ingested_documents.clear()
        self.synthesizer.reset_memory()
        logger.info("Pipeline cleared")

    def reset_memory(self) -> None:
        """Reset conversation memory only."""
        self.synthesizer.reset_memory()

    @property
    def document_count(self) -> int:
        return len(self.ingested_documents)

    @property
    def chunk_count(self) -> int:
        return self.vector_store.size

    @property
    def is_ready(self) -> bool:
        return self.vector_store.size > 0
