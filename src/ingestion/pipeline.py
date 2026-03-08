"""
End-to-end document ingestion pipeline.

Orchestrates: Parse → Chunk → Enrich → Embed → Store
This is the entry point for all document processing.
"""

from pathlib import Path
from typing import Any

from config.logging_config import get_logger, new_correlation_id
from src.ingestion.chunking.chunkers import Chunk, FinancialChunker, get_chunker
from src.ingestion.enrichment.financial_enrichment import (
    FinancialMetric,
    MetricExtractor,
    SentimentAnalyzer,
    SentimentResult,
)
from src.ingestion.parsers.base_parser import BaseParser, DocumentType, ParsedDocument
from src.ingestion.parsers.docx_parser import DOCXParser
from src.ingestion.parsers.pdf_parser import PDFParser
from src.ingestion.parsers.sec_filing_parser import SECFilingParser
from src.ingestion.parsers.text_parsers import MarkdownParser, TXTParser

logger = get_logger(__name__)


class IngestionPipeline:
    """
    Production ingestion pipeline: Parse → Chunk → Enrich → Return.

    Handles any supported document format and produces enriched chunks
    ready for embedding and vector storage.
    """

    def __init__(self, chunking_strategy: str | None = None):
        self.parsers: dict[str, BaseParser] = {
            ".pdf": PDFParser(),
            ".docx": DOCXParser(),
            ".txt": TXTParser(),
            ".md": MarkdownParser(),
            ".markdown": MarkdownParser(),
            ".htm": SECFilingParser(),
            ".html": SECFilingParser(),
        }
        self.chunker = get_chunker(chunking_strategy)
        self.metric_extractor = MetricExtractor()
        self.sentiment_analyzer = SentimentAnalyzer()

    def ingest(self, file_path: str | Path) -> "IngestionResult":
        """
        Full ingestion pipeline for a single document.

        Args:
            file_path: Path to the document file.

        Returns:
            IngestionResult with chunks, metrics, and sentiment.
        """
        cid = new_correlation_id()
        path = Path(file_path)
        logger.info(f"Starting ingestion: {path.name}", extra={"correlation_id": cid})

        # 1. Parse
        parser = self._get_parser(path)
        document = parser.parse(path)
        logger.info(
            f"Parsed: {document.metadata.title} "
            f"({document.word_count} words, {document.section_count} sections)"
        )

        # 2. Chunk
        chunks = self.chunker.chunk(document)
        logger.info(f"Chunked: {len(chunks)} chunks")

        # 3. Enrich
        metrics = self.metric_extractor.extract(document.full_text)
        sentiment = self.sentiment_analyzer.analyze(document.full_text)
        logger.info(
            f"Enriched: {len(metrics)} metrics, "
            f"sentiment={sentiment.score:.3f}"
        )

        result = IngestionResult(
            document=document,
            chunks=chunks,
            metrics=metrics,
            sentiment=sentiment,
        )

        logger.info(
            f"Ingestion complete: {path.name} → "
            f"{len(chunks)} chunks, {len(metrics)} metrics",
            extra={"correlation_id": cid},
        )

        return result

    def ingest_batch(self, file_paths: list[str | Path]) -> list["IngestionResult"]:
        """Ingest multiple documents."""
        results = []
        for path in file_paths:
            try:
                result = self.ingest(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {path}: {e}")
        return results

    def _get_parser(self, path: Path) -> BaseParser:
        """Get the appropriate parser for a file."""
        ext = path.suffix.lower()
        parser = self.parsers.get(ext)
        if parser is None:
            supported = ", ".join(self.parsers.keys())
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported: {supported}"
            )
        return parser

    @property
    def supported_extensions(self) -> list[str]:
        """List all supported file extensions."""
        return list(self.parsers.keys())


class IngestionResult:
    """Result of the ingestion pipeline for a single document."""

    def __init__(
        self,
        document: ParsedDocument,
        chunks: list[Chunk],
        metrics: list[FinancialMetric],
        sentiment: SentimentResult,
    ):
        self.document = document
        self.chunks = chunks
        self.metrics = metrics
        self.sentiment = sentiment

    @property
    def document_id(self) -> str:
        return self.document.document_id

    @property
    def title(self) -> str:
        return self.document.metadata.title

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def chunk_texts(self) -> list[str]:
        """Get all chunk texts for embedding."""
        return [c.to_retrieval_text() for c in self.chunks]

    def summary(self) -> dict[str, Any]:
        """Summary dict for UI display."""
        return {
            "document_id": self.document_id,
            "title": self.title,
            "type": self.document.metadata.document_type.value,
            "word_count": self.document.word_count,
            "chunk_count": self.chunk_count,
            "metrics_found": len(self.metrics),
            "sentiment_score": self.sentiment.score,
            "company": self.document.metadata.company_name,
            "filing_type": self.document.metadata.filing_type,
        }
