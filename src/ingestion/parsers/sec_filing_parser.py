"""
SEC EDGAR filing parser for 10-K, 10-Q, and 8-K filings.

Handles the messy HTML structure of SEC filings, extracting structured sections
like Management Discussion & Analysis, Financial Statements, Risk Factors, etc.
This is what makes AlphaResearch a finance tool, not a generic chatbot.
"""

import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString

from config.logging_config import get_logger
from src.ingestion.parsers.base_parser import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    DocumentType,
    ParsedDocument,
)

logger = get_logger(__name__)

# SEC filing section patterns (10-K structure)
SEC_SECTIONS_10K = {
    "ITEM 1": "Business",
    "ITEM 1A": "Risk Factors",
    "ITEM 1B": "Unresolved Staff Comments",
    "ITEM 2": "Properties",
    "ITEM 3": "Legal Proceedings",
    "ITEM 4": "Mine Safety Disclosures",
    "ITEM 5": "Market for Common Equity",
    "ITEM 6": "Selected Financial Data",
    "ITEM 7": "Management Discussion and Analysis",
    "ITEM 7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "ITEM 8": "Financial Statements and Supplementary Data",
    "ITEM 9": "Changes in and Disagreements with Accountants",
    "ITEM 9A": "Controls and Procedures",
    "ITEM 10": "Directors and Executive Officers",
    "ITEM 11": "Executive Compensation",
    "ITEM 12": "Security Ownership",
    "ITEM 13": "Certain Relationships and Related Transactions",
    "ITEM 14": "Principal Accountant Fees and Services",
    "ITEM 15": "Exhibits and Financial Statement Schedules",
}

ITEM_PATTERN = re.compile(
    r"(?:ITEM|Item)\s+(\d+[A-Za-z]?)[\.\:\s]+(.+?)(?:\n|$)", re.IGNORECASE
)
TABLE_TAG_PATTERN = re.compile(r"<table", re.IGNORECASE)


class SECFilingParser(BaseParser):
    """
    Parser specialized for SEC EDGAR filings (HTML format).

    Handles:
    - 10-K (Annual Reports): Full section extraction with ITEM structure
    - 10-Q (Quarterly Reports): Condensed financial data
    - 8-K (Current Reports): Event-based filings
    - Financial table extraction from HTML tables
    - Metadata extraction (CIK, filing date, company name)
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".htm", ".html", ".txt"]

    @property
    def document_type(self) -> DocumentType:
        return DocumentType.SEC_FILING

    def parse(self, file_path: Path, filing_type: str = "10-K") -> ParsedDocument:
        """Parse an SEC filing into structured sections."""
        path = self._validate_file(file_path)
        doc_id = self._generate_doc_id(path)
        logger.info(f"Parsing SEC filing: {path.name} ({filing_type})")

        content = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(content, "lxml")

        # Remove script and style elements
        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()

        metadata = self._extract_metadata(soup, path, filing_type)
        sections = self._extract_sections(soup, filing_type)
        raw_text = "\n\n".join(s.content for s in sections if s.content.strip())
        metadata.word_count = len(raw_text.split())

        logger.info(
            f"Parsed SEC filing {path.name}: {len(sections)} sections, "
            f"{metadata.word_count} words",
            extra={"doc_id": doc_id, "filing_type": filing_type},
        )

        return ParsedDocument(
            document_id=doc_id,
            metadata=metadata,
            sections=sections,
            raw_text=raw_text,
        )

    def _extract_metadata(
        self, soup: BeautifulSoup, path: Path, filing_type: str
    ) -> DocumentMetadata:
        """Extract filing metadata from the document."""
        title = ""
        title_tag = soup.find("title")
        if title_tag:
            title = title_tag.get_text(strip=True)

        # Try to extract company name and CIK from common patterns
        company_name = self._find_company_name(soup)
        cik = self._find_cik(soup)

        return DocumentMetadata(
            source_path=str(path),
            document_type=DocumentType.SEC_FILING,
            title=title or path.stem,
            filing_type=filing_type,
            company_name=company_name,
            cik_number=cik,
            file_size_bytes=path.stat().st_size,
        )

    def _find_company_name(self, soup: BeautifulSoup) -> str:
        """Attempt to extract company name from filing."""
        # Look in common locations
        for pattern in [
            r"(?:COMPANY CONFORMED NAME|Company Name)[:\s]+([^\n]+)",
            r"(?:REGISTRANT|Registrant)[:\s]+([^\n]+)",
        ]:
            text = soup.get_text()
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return ""

    def _find_cik(self, soup: BeautifulSoup) -> str:
        """Extract CIK number from filing."""
        text = soup.get_text()
        match = re.search(r"(?:CIK|Central Index Key)[:\s#]+(\d{7,10})", text, re.IGNORECASE)
        return match.group(1) if match else ""

    def _extract_sections(
        self, soup: BeautifulSoup, filing_type: str
    ) -> list[DocumentSection]:
        """Extract structured sections from the filing."""
        sections: list[DocumentSection] = []
        text = soup.get_text(separator="\n")

        # Find all ITEM markers
        items = list(ITEM_PATTERN.finditer(text))

        if items:
            # Pre-item content
            pre_text = text[: items[0].start()].strip()
            if pre_text and len(pre_text) > 100:
                sections.append(
                    DocumentSection(
                        content=self._clean_text(pre_text[:5000]),
                        section_type="header",
                        section_title="Filing Header",
                    )
                )

            # Extract each ITEM section
            for i, match in enumerate(items):
                end = items[i + 1].start() if i + 1 < len(items) else len(text)
                item_key = f"ITEM {match.group(1).upper()}"
                item_title = match.group(2).strip()

                section_text = text[match.start():end].strip()
                section_text = self._clean_text(section_text)

                if len(section_text) < 50:
                    continue

                # Determine section type
                section_type = "body"
                if "financial statement" in item_title.lower():
                    section_type = "table"
                elif "risk" in item_title.lower():
                    section_type = "body"

                canonical_title = SEC_SECTIONS_10K.get(item_key, item_title)

                sections.append(
                    DocumentSection(
                        content=section_text,
                        section_type=section_type,
                        section_title=f"{item_key}: {canonical_title}",
                        metadata={"item_key": item_key, "filing_type": filing_type},
                    )
                )
        else:
            # No ITEM structure found — split by headings
            sections = self._fallback_extraction(soup)

        # Extract financial tables separately
        table_sections = self._extract_tables(soup)
        sections.extend(table_sections)

        return sections

    def _extract_tables(self, soup: BeautifulSoup) -> list[DocumentSection]:
        """Extract HTML tables as structured text."""
        tables: list[DocumentSection] = []

        for table in soup.find_all("table"):
            rows: list[str] = []
            for tr in table.find_all("tr"):
                cells = []
                for td in tr.find_all(["td", "th"]):
                    cell_text = td.get_text(strip=True)
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    rows.append(" | ".join(cells))

            if len(rows) >= 2:  # Meaningful table
                table_text = "\n".join(rows)
                # Check if it looks like a financial table
                if re.search(r"\$|%|\d{1,3}(?:,\d{3})+", table_text):
                    tables.append(
                        DocumentSection(
                            content=table_text,
                            section_type="table",
                            section_title="Financial Table",
                            metadata={"is_financial_table": True},
                        )
                    )

        return tables

    def _fallback_extraction(self, soup: BeautifulSoup) -> list[DocumentSection]:
        """Fallback: extract by HTML heading tags when ITEM pattern not found."""
        sections: list[DocumentSection] = []
        headings = soup.find_all(["h1", "h2", "h3", "h4"])

        if not headings:
            text = self._clean_text(soup.get_text(separator="\n"))
            return [DocumentSection(content=text, section_type="body")]

        for i, heading in enumerate(headings):
            title = heading.get_text(strip=True)
            # Collect text until next heading
            content_parts = []
            for sibling in heading.find_next_siblings():
                if sibling.name in ["h1", "h2", "h3", "h4"]:
                    break
                text = sibling.get_text(strip=True)
                if text:
                    content_parts.append(text)

            content = "\n\n".join(content_parts)
            if content:
                sections.append(
                    DocumentSection(
                        content=self._clean_text(content),
                        section_type="body",
                        section_title=title,
                    )
                )

        return sections

    def _clean_text(self, text: str) -> str:
        """Clean extracted text from SEC filing artifacts."""
        # Remove excessive whitespace
        text = re.sub(r"[ \t]+", " ", text)
        # Remove excessive newlines
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove common SEC filing artifacts
        text = re.sub(r"_{3,}", "", text)
        text = re.sub(r"-{3,}", "", text)
        # Remove page numbers in isolation
        text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
        return text.strip()
