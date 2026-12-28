"""
PDF parser using PyMuPDF (fitz) for high-fidelity text and table extraction.

Optimized for financial documents: handles multi-column layouts, financial tables,
footnotes, and headers/footers that are common in SEC filings and research reports.
"""

import re
from pathlib import Path

import fitz  # PyMuPDF

from config.logging_config import get_logger
from src.ingestion.enrichment.filing_metadata import extract_filing_metadata
from src.ingestion.enrichment.financial_statements import detect_statement
from src.ingestion.parsers.base_parser import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    DocumentType,
    ParsedDocument,
)

logger = get_logger(__name__)

# Patterns for financial document structure
TABLE_INDICATORS = re.compile(
    r"(\$[\d,.]+|\d+\.\d{1,2}%|\b(?:Total|Net|Gross|Revenue|Income|Loss|EBITDA)\b)",
    re.IGNORECASE,
)
FOOTNOTE_PATTERN = re.compile(r"^\s*\(?(\d{1,2}|[a-z])\)?\s+", re.MULTILINE)
HEADER_PATTERN = re.compile(
    r"^(?:ITEM\s+\d|PART\s+[IVX]+|Notes?\s+to|Management.s\s+Discussion)",
    re.IGNORECASE | re.MULTILINE,
)
PAGE_HEADER_FOOTER = re.compile(r"^(?:Page\s+\d+|Table of Contents|\d+\s*$)", re.MULTILINE)


def _squeeze(match: re.Match) -> str:
    """Collapse a run of blanks to one space, and blank lines to one line break."""
    return "\n" if "\n" in match.group(0) else " "


class PDFParser(BaseParser):
    """
    Production-grade PDF parser for financial documents.

    Features:
    - Page-level text extraction with layout preservation
    - Table detection and structured extraction
    - Footnote identification
    - Section header recognition (SEC filing structure)
    - Header/footer stripping
    - Metadata extraction (author, title, dates)
    """

    @property
    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    @property
    def document_type(self) -> DocumentType:
        return DocumentType.PDF

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a PDF file into a structured ParsedDocument."""
        path = self._validate_file(file_path)
        doc_id = self._generate_doc_id(path)

        logger.info(f"Parsing PDF: {path.name}", extra={"doc_id": doc_id})

        doc = fitz.open(str(path))

        try:
            metadata = self._extract_metadata(doc, path)
            sections = self._extract_sections(doc)
            raw_text = "\n\n".join(s.content for s in sections if s.content.strip())

            metadata.page_count = len(doc)
            metadata.word_count = len(raw_text.split())

            logger.info(
                f"Parsed {path.name}: {metadata.page_count} pages, "
                f"{metadata.word_count} words, {len(sections)} sections",
                extra={"doc_id": doc_id},
            )

            return ParsedDocument(
                document_id=doc_id,
                metadata=metadata,
                sections=sections,
                raw_text=raw_text,
            )
        finally:
            doc.close()

    def _extract_metadata(self, doc: fitz.Document, path: Path) -> DocumentMetadata:
        """Extract PDF metadata."""
        pdf_meta = doc.metadata or {}
        cover = "\n".join(doc[i].get_text() for i in range(min(2, len(doc))))
        filing = extract_filing_metadata(cover)

        return DocumentMetadata(
            source_path=str(path),
            document_type=DocumentType.PDF,
            title=pdf_meta.get("title") or path.stem,
            author=pdf_meta.get("author", ""),
            page_count=len(doc),
            file_size_bytes=path.stat().st_size,
            company_name=filing.company_name,
            filing_type=filing.filing_type,
            fiscal_period=filing.fiscal_period,
        )

    def _extract_sections(self, doc: fitz.Document) -> list[DocumentSection]:
        """Extract text sections with type classification."""
        sections: list[DocumentSection] = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            page_text = page.get_text()
            statement = detect_statement(page_text)
            if statement:
                # Keep a balance sheet, income or cash flow statement in one piece
                sections.append(
                    DocumentSection(
                        content=re.sub(r"[^\S\n]+|\n(?:[^\S\n]*\n)+", _squeeze, page_text).strip(),
                        section_type="statement",
                        page_number=page_num + 1,
                        section_title=statement,
                        metadata={"statement": statement},
                    )
                )
                continue
            sections.extend(self._process_page(page, page_num + 1))

        return self._merge_adjacent_sections(sections)

    def _process_page(self, page: fitz.Page, page_number: int) -> list[DocumentSection]:
        """Process a single page into classified sections."""
        sections: list[DocumentSection] = []

        # Extract text blocks with position information
        blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]

        current_text = []
        current_type = "body"

        for block in blocks:
            if block["type"] != 0:  # Skip image blocks
                continue

            block_text = ""
            for line in block.get("lines", []):
                line_text = " ".join(
                    span["text"] for span in line.get("spans", []) if span["text"].strip()
                )
                if line_text.strip():
                    block_text += line_text + "\n"

            block_text = block_text.strip()
            if not block_text:
                continue

            # Skip headers/footers
            if PAGE_HEADER_FOOTER.match(block_text):
                continue

            # Classify block type
            block_type = self._classify_block(block_text, block)

            if block_type != current_type and current_text:
                # Flush current section
                content = "\n".join(current_text).strip()
                if content:
                    sections.append(
                        DocumentSection(
                            content=content,
                            section_type=current_type,
                            page_number=page_number,
                        )
                    )
                current_text = []

            current_type = block_type
            current_text.append(block_text)

        # Flush remaining text
        if current_text:
            content = "\n".join(current_text).strip()
            if content:
                sections.append(
                    DocumentSection(
                        content=content,
                        section_type=current_type,
                        page_number=page_number,
                    )
                )

        return sections

    def _classify_block(self, text: str, block: dict) -> str:
        """Classify a text block as header, table, footnote, or body."""
        # Check for section headers
        if HEADER_PATTERN.match(text) and len(text) < 200:
            return "header"

        # Check for tables (high density of numbers and financial terms)
        lines = text.strip().split("\n")
        if len(lines) >= 2:
            table_line_count = sum(1 for line in lines if TABLE_INDICATORS.search(line))
            if table_line_count / len(lines) > 0.5:
                return "table"

        # Check for footnotes
        if FOOTNOTE_PATTERN.match(text):
            return "footnote"

        # Check font size for headers (if available in block data)
        spans = []
        for line in block.get("lines", []):
            spans.extend(line.get("spans", []))

        if spans:
            avg_size = sum(s.get("size", 12) for s in spans) / len(spans)
            if avg_size > 14 and len(text) < 200:
                return "header"

        return "body"

    def _merge_adjacent_sections(self, sections: list[DocumentSection]) -> list[DocumentSection]:
        """Merge adjacent sections of the same type on the same page."""
        if not sections:
            return sections

        merged: list[DocumentSection] = [sections[0]]

        for section in sections[1:]:
            prev = merged[-1]
            if (
                section.section_type == prev.section_type
                and section.page_number == prev.page_number
                and section.section_type == "body"
            ):
                prev.content = prev.content + "\n\n" + section.content
            else:
                merged.append(section)

        return merged
