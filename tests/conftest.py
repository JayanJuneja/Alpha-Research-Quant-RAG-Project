"""
Shared test fixtures for AlphaResearch test suite.
"""

import pytest
from pathlib import Path
import tempfile


@pytest.fixture
def sample_pdf_path(tmp_path):
    """Create a minimal test PDF."""
    try:
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            "Apple Inc.\nAnnual Report FY2024\n\n"
            "ITEM 7: Management Discussion and Analysis\n\n"
            "Total revenue for fiscal year 2024 was $394.3 billion, "
            "representing a 2% increase from the prior year. "
            "Net income was $97.0 billion with diluted EPS of $6.13.\n\n"
            "Gross margin improved to 46.6% driven by favorable product mix "
            "and supply chain efficiencies.\n\n"
            "The company returned $90 billion to shareholders through "
            "dividends and share repurchases during the fiscal year.",
            fontsize=11,
        )
        pdf_path = tmp_path / "AAPL_10K_2024.pdf"
        doc.save(str(pdf_path))
        doc.close()
        return pdf_path
    except ImportError:
        pytest.skip("PyMuPDF not installed")


@pytest.fixture
def sample_text_path(tmp_path):
    """Create a sample text file with financial content."""
    content = """Microsoft Corporation - Q3 2024 Earnings

Revenue reached $61.9 billion, up 17% year-over-year.
Operating income was $27.6 billion, an increase of 23%.
Net income was $21.9 billion with diluted EPS of $2.94.

Cloud revenue grew 23% to $35.1 billion, driven by Azure.
Azure revenue grew 31% in constant currency terms.

Gross margin was 69.4%, up from 68.0% in the prior year.
Operating margin was 44.6%, compared to 41.5% last year.

The company returned $8.4 billion to shareholders in the form
of share repurchases and dividends in the third quarter.
"""
    text_path = tmp_path / "MSFT_Q3_2024.txt"
    text_path.write_text(content)
    return text_path


@pytest.fixture
def sample_markdown_path(tmp_path):
    """Create a sample markdown file."""
    content = """# NVIDIA Corporation - FY2025 Analysis

## Revenue Breakdown

Total revenue was $130.5 billion for fiscal year 2025.
Data Center segment generated $115.2 billion in revenue.

## Growth Metrics

Year-over-year revenue growth was 114%.
Data Center revenue grew 142% year-over-year.
Gross margin expanded to 75.0%.

## Risk Factors

Supply chain concentration remains a key risk.
Export restrictions to China could impact future growth.
"""
    md_path = tmp_path / "NVDA_analysis.md"
    md_path.write_text(content)
    return md_path


@pytest.fixture
def sample_chunks():
    """Create sample chunks for retrieval testing."""
    from src.ingestion.chunking.chunkers import Chunk

    return [
        Chunk(
            chunk_id="doc1_c0001",
            content="Apple reported total revenue of $394.3 billion in FY2024, "
                    "a 2% increase from the prior year. Services revenue grew 14%.",
            document_id="doc1",
            document_title="AAPL 10-K 2024",
            source_path="/data/AAPL_10K_2024.pdf",
            chunk_index=0,
            total_chunks=10,
            section_title="Revenue Discussion",
            company_name="Apple Inc.",
            ticker_symbol="AAPL",
            filing_type="10-K",
            fiscal_period="FY2024",
            word_count=25,
            char_count=150,
        ),
        Chunk(
            chunk_id="doc1_c0002",
            content="Net income for FY2024 was $97.0 billion with diluted EPS of $6.13. "
                    "Gross margin improved to 46.6% driven by favorable product mix.",
            document_id="doc1",
            document_title="AAPL 10-K 2024",
            source_path="/data/AAPL_10K_2024.pdf",
            chunk_index=1,
            total_chunks=10,
            section_title="Profitability",
            company_name="Apple Inc.",
            ticker_symbol="AAPL",
            filing_type="10-K",
            fiscal_period="FY2024",
            word_count=22,
            char_count=140,
        ),
        Chunk(
            chunk_id="doc2_c0001",
            content="Microsoft revenue reached $61.9 billion in Q3 2024, up 17% "
                    "year-over-year. Azure revenue grew 31% in constant currency.",
            document_id="doc2",
            document_title="MSFT Q3 2024 Earnings",
            source_path="/data/MSFT_Q3_2024.txt",
            chunk_index=0,
            total_chunks=5,
            section_title="Revenue Overview",
            company_name="Microsoft Corporation",
            ticker_symbol="MSFT",
            filing_type="10-Q",
            fiscal_period="Q3 2024",
            word_count=24,
            char_count=148,
        ),
        Chunk(
            chunk_id="doc2_c0002",
            content="Microsoft operating margin was 44.6%, up from 41.5% in the "
                    "prior year. Cloud revenue grew 23% to $35.1 billion.",
            document_id="doc2",
            document_title="MSFT Q3 2024 Earnings",
            source_path="/data/MSFT_Q3_2024.txt",
            chunk_index=1,
            total_chunks=5,
            section_title="Margins",
            company_name="Microsoft Corporation",
            ticker_symbol="MSFT",
            filing_type="10-Q",
            fiscal_period="Q3 2024",
            word_count=22,
            char_count=130,
        ),
    ]
