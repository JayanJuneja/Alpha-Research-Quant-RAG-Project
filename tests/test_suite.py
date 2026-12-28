"""
Test suite for AlphaResearch.

Tests cover: parsing, chunking, enrichment, retrieval, and integration.
Run with: make test
"""

from pathlib import Path

import pytest

# ============================================================
# Parser Tests
# ============================================================


class TestTXTParser:
    """Tests for plain text parser."""

    def test_parse_text_file(self, sample_text_path):
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        doc = parser.parse(sample_text_path)

        assert doc.document_id
        assert doc.metadata.document_type.value == "txt"
        assert doc.word_count > 50
        assert len(doc.sections) > 0
        assert "revenue" in doc.full_text.lower()

    def test_parser_supported_extensions(self):
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        assert ".txt" in parser.supported_extensions

    def test_parser_rejects_wrong_extension(self, tmp_path):
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_text("fake")
        with pytest.raises(ValueError, match="Unsupported"):
            parser.parse(pdf_path)

    def test_parser_rejects_missing_file(self):
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        with pytest.raises(FileNotFoundError):
            parser.parse(Path("/nonexistent/file.txt"))


class TestMarkdownParser:
    """Tests for Markdown parser."""

    def test_parse_markdown(self, sample_markdown_path):
        from src.ingestion.parsers.text_parsers import MarkdownParser

        parser = MarkdownParser()
        doc = parser.parse(sample_markdown_path)

        assert doc.document_id
        assert doc.metadata.document_type.value == "markdown"
        assert doc.word_count > 20
        assert len(doc.sections) >= 2  # At least a couple of heading sections

    def test_extracts_title(self, sample_markdown_path):
        from src.ingestion.parsers.text_parsers import MarkdownParser

        parser = MarkdownParser()
        doc = parser.parse(sample_markdown_path)
        assert "NVIDIA" in doc.metadata.title


class TestPDFParser:
    """Tests for PDF parser."""

    def test_parse_pdf(self, sample_pdf_path):
        from src.ingestion.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        doc = parser.parse(sample_pdf_path)

        assert doc.document_id
        assert doc.metadata.document_type.value == "pdf"
        assert doc.metadata.page_count >= 1
        assert doc.word_count > 0

    def test_pdf_metadata(self, sample_pdf_path):
        from src.ingestion.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        doc = parser.parse(sample_pdf_path)
        assert doc.metadata.file_size_bytes > 0


# ============================================================
# Chunking Tests
# ============================================================


class TestRecursiveChunker:
    """Tests for recursive text chunking."""

    def test_chunks_text(self, sample_text_path):
        from src.ingestion.chunking.chunkers import RecursiveChunker
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        doc = parser.parse(sample_text_path)

        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk(doc)

        assert len(chunks) > 0
        assert all(c.document_id == doc.document_id for c in chunks)
        assert all(c.content.strip() for c in chunks)

    def test_chunk_size_respected(self, sample_text_path):
        from src.ingestion.chunking.chunkers import RecursiveChunker
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        doc = parser.parse(sample_text_path)

        chunk_size = 300
        chunker = RecursiveChunker(chunk_size=chunk_size)
        chunks = chunker.chunk(doc)

        # Most chunks should be under the limit (some may slightly exceed)
        within_limit = sum(1 for c in chunks if len(c.content) <= chunk_size * 1.2)
        assert within_limit / len(chunks) > 0.8


class TestFinancialChunker:
    """Tests for finance-aware chunking."""

    def test_preserves_structure(self, sample_text_path):
        from src.ingestion.chunking.chunkers import FinancialChunker
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        doc = parser.parse(sample_text_path)

        chunker = FinancialChunker(chunk_size=500)
        chunks = chunker.chunk(doc)

        assert len(chunks) > 0
        assert all(c.document_id == doc.document_id for c in chunks)

    def test_chunk_metadata(self, sample_text_path):
        from src.ingestion.chunking.chunkers import FinancialChunker
        from src.ingestion.parsers.text_parsers import TXTParser

        parser = TXTParser()
        doc = parser.parse(sample_text_path)

        chunker = FinancialChunker()
        chunks = chunker.chunk(doc)

        for chunk in chunks:
            assert chunk.chunk_id
            assert chunk.word_count > 0
            assert chunk.char_count > 0
            assert chunk.total_chunks == len(chunks)


# ============================================================
# Enrichment Tests
# ============================================================


class TestMetricExtractor:
    """Tests for financial metric extraction."""

    def test_extracts_revenue(self):
        from src.ingestion.enrichment.financial_enrichment import MetricExtractor

        extractor = MetricExtractor()
        text = "Total revenue for FY2024 was $394,300 million."
        metrics = extractor.extract(text)

        revenue_metrics = [m for m in metrics if m.metric_name == "Revenue"]
        assert len(revenue_metrics) >= 1
        assert revenue_metrics[0].value == 394300.0

    def test_extracts_margins(self):
        from src.ingestion.enrichment.financial_enrichment import MetricExtractor

        extractor = MetricExtractor()
        text = "Gross margin improved to 46.6% in the current period."
        metrics = extractor.extract(text)

        margin_metrics = [m for m in metrics if "Margin" in m.metric_name]
        assert len(margin_metrics) >= 1
        assert margin_metrics[0].value == 46.6

    def test_extracts_eps(self):
        from src.ingestion.enrichment.financial_enrichment import MetricExtractor

        extractor = MetricExtractor()
        text = "Diluted earnings per share was $6.13 for the fiscal year."
        metrics = extractor.extract(text)

        eps_metrics = [m for m in metrics if m.metric_name == "EPS"]
        assert len(eps_metrics) >= 1
        assert eps_metrics[0].value == 6.13

    def test_detects_fiscal_period(self):
        from src.ingestion.enrichment.financial_enrichment import MetricExtractor

        extractor = MetricExtractor()
        text = "For fiscal year 2024, total revenue was $100,000."
        metrics = extractor.extract(text)

        if metrics:
            assert "2024" in metrics[0].period


class TestSentimentAnalyzer:
    """Tests for Loughran-McDonald financial sentiment."""

    def test_positive_sentiment(self):
        from src.ingestion.enrichment.financial_enrichment import SentimentAnalyzer

        analyzer = SentimentAnalyzer()
        text = "Revenue growth was strong with excellent profit improvement and record earnings."
        result = analyzer.analyze(text)

        assert result.score > 0
        assert result.positive_count > 0

    def test_negative_sentiment(self):
        from src.ingestion.enrichment.financial_enrichment import SentimentAnalyzer

        analyzer = SentimentAnalyzer()
        text = "The company faced declining revenue, impairment losses, and restructuring costs."
        result = analyzer.analyze(text)

        assert result.score < 0
        assert result.negative_count > 0

    def test_uncertainty_detection(self):
        from src.ingestion.enrichment.financial_enrichment import SentimentAnalyzer

        analyzer = SentimentAnalyzer()
        text = "We anticipate possible changes and believe uncertain conditions may continue."
        result = analyzer.analyze(text)

        assert result.uncertainty_count > 0


# ============================================================
# Retrieval Tests
# ============================================================


class TestBM25Retriever:
    """Tests for sparse keyword retrieval."""

    def test_keyword_search(self, sample_chunks):
        from src.retrieval.hybrid_retriever import BM25Retriever

        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)

        results = retriever.search("Apple revenue FY2024", top_k=2)

        assert len(results) > 0
        # Apple chunks should rank higher for Apple queries
        top_chunk = results[0][0]
        assert "apple" in top_chunk.content.lower() or "AAPL" in top_chunk.document_title

    def test_exact_term_matching(self, sample_chunks):
        from src.retrieval.hybrid_retriever import BM25Retriever

        retriever = BM25Retriever()
        retriever.build_index(sample_chunks)

        # BM25 should catch exact terms like ticker symbols
        results = retriever.search("MSFT Azure cloud", top_k=2)
        assert len(results) > 0

    def test_empty_index(self):
        from src.retrieval.hybrid_retriever import BM25Retriever

        retriever = BM25Retriever()
        results = retriever.search("test query", top_k=5)
        assert results == []


# ============================================================
# Integration Tests
# ============================================================


class TestIngestionPipeline:
    """Tests for the end-to-end ingestion pipeline."""

    def test_ingest_text_file(self, sample_text_path):
        from src.ingestion.pipeline import IngestionPipeline

        pipeline = IngestionPipeline()
        result = pipeline.ingest(sample_text_path)

        assert result.document_id
        assert result.chunk_count > 0
        assert result.title
        assert isinstance(result.metrics, list)
        assert result.sentiment.total_words > 0

    def test_ingest_markdown(self, sample_markdown_path):
        from src.ingestion.pipeline import IngestionPipeline

        pipeline = IngestionPipeline()
        result = pipeline.ingest(sample_markdown_path)

        assert result.chunk_count > 0
        assert "NVIDIA" in result.title

    def test_unsupported_format(self, tmp_path):
        from src.ingestion.pipeline import IngestionPipeline

        pipeline = IngestionPipeline()
        fake_file = tmp_path / "test.xyz"
        fake_file.write_text("content")

        with pytest.raises(ValueError, match="Unsupported"):
            pipeline.ingest(fake_file)

    def test_summary(self, sample_text_path):
        from src.ingestion.pipeline import IngestionPipeline

        pipeline = IngestionPipeline()
        result = pipeline.ingest(sample_text_path)
        summary = result.summary()

        assert "document_id" in summary
        assert "chunk_count" in summary
        assert summary["chunk_count"] > 0


class TestChunkDataModel:
    """Tests for the Chunk data model."""

    def test_to_retrieval_text(self, sample_chunks):
        chunk = sample_chunks[0]
        text = chunk.to_retrieval_text()

        assert chunk.company_name in text
        assert chunk.content in text

    def test_to_citation(self, sample_chunks):
        chunk = sample_chunks[0]
        citation = chunk.to_citation()

        assert chunk.document_title in citation


# =============================================================================
# Filing Metadata, Statements and Query Scope Tests
# =============================================================================


COVER = """UNITED STATES
SECURITIES AND EXCHANGE COMMISSION
FORM 10-K
For the fiscal year ended December 31, 2022
Commission file number 1-1234
ACME ROCKETS, INC.
(Exact name of registrant as specified in its charter)
"""

BALANCE_SHEET_PAGE = "Acme Rockets, Inc.\nConsolidated Balance Sheets\n(in millions)\n" + "\n".join(
    f"Row {i}\n{i},100\n{i},200" for i in range(1, 20)
)


class TestFilingMetadata:
    """Tests for reading the cover page."""

    def test_reads_cover_page(self):
        from src.ingestion.enrichment.filing_metadata import extract_filing_metadata

        meta = extract_filing_metadata(COVER)
        assert meta.company_name == "ACME ROCKETS, INC."
        assert meta.filing_type == "10-K"
        assert meta.fiscal_period == "FY2022"

    def test_year_ending_in_early_january(self):
        from src.ingestion.enrichment.filing_metadata import extract_filing_metadata

        meta = extract_filing_metadata(COVER.replace("December 31, 2022", "January 1, 2023"))
        assert meta.fiscal_period == "FY2022"

    def test_reads_earnings_release(self):
        from src.ingestion.enrichment.filing_metadata import extract_filing_metadata

        meta = extract_filing_metadata("Acme Reports Second-Quarter 2023 Results\nSales rose.")
        assert (meta.company_name, meta.fiscal_period) == ("Acme", "Second quarter 2023")

    def test_unknown_document_stays_empty(self):
        from src.ingestion.enrichment.filing_metadata import extract_filing_metadata

        assert extract_filing_metadata("Meeting notes from Tuesday").company_name == ""


class TestFinancialStatements:
    """Tests for spotting statements in filings and in questions."""

    def test_detects_balance_sheet(self):
        from src.ingestion.enrichment.financial_statements import detect_statement

        assert detect_statement(BALANCE_SHEET_PAGE + "\nTotal assets\n5,000") == "Balance Sheet"

    def test_ignores_index_and_prose(self):
        from src.ingestion.enrichment.financial_statements import detect_statement

        rows = "\nTotal assets\n" + "\n".join(str(i) for i in range(40))
        assert detect_statement("Index to the Statements\nBalance Sheets" + rows) == ""
        assert detect_statement("Changes in our balance sheet are below" + rows) == ""

    def test_maps_ratios_to_statements(self):
        from src.ingestion.enrichment.financial_statements import statements_for_query

        assert statements_for_query("What is Acme's quick ratio?") == ["Balance Sheet"]
        assert statements_for_query("FY2022 capex for Acme?") == ["Cash Flow Statement"]
        assert statements_for_query("Who sits on the board?") == []


class TestQueryScope:
    """Tests for limiting search to the filings a question names."""

    def test_company_and_year(self, sample_chunks):
        from dataclasses import replace

        from src.retrieval.query_filter import scope_chunks

        older = replace(sample_chunks[0], chunk_id="old", fiscal_period="FY2022")
        chunks = [*sample_chunks, older]
        assert scope_chunks("What was Apple's FY2024 revenue?", chunks) == [0, 1]
        assert scope_chunks("What was Apple's revenue?", chunks) == [0, 1, 4]
        assert scope_chunks("What was Apple's revenue in FY2019?", chunks) == [0, 1, 4]

    def test_no_company_searches_everything(self, sample_chunks):
        from src.retrieval.query_filter import scope_chunks

        assert scope_chunks("Which company grew fastest?", sample_chunks) is None

    def test_unknown_company_chunks_stay_in(self, sample_chunks):
        from dataclasses import replace

        from src.retrieval.query_filter import scope_chunks

        chunks = [*sample_chunks, replace(sample_chunks[0], chunk_id="x", company_name="")]
        assert 4 in scope_chunks("What was Microsoft's revenue?", chunks)

    def test_initials_and_joined_names(self):
        from src.retrieval.query_filter import _mentions

        assert _mentions("AMD's margin", "ADVANCED MICRO DEVICES, INC.")
        assert _mentions("CocaCola dividends", "COCA COLA CO")
        assert not _mentions("the best margin", "BEST BUY CO., INC.")
