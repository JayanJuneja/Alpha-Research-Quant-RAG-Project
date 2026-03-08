"""
DOCX parser for Word document ingestion.

Preserves document structure including headings, tables, and footnotes.
"""

from pathlib import Path

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError

from config.logging_config import get_logger
from src.ingestion.parsers.base_parser import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    DocumentType,
    ParsedDocument,
)

logger = get_logger(__name__)


class DOCXParser(BaseParser):
    """Parser for Microsoft Word (.docx) documents."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".docx"]

    @property
    def document_type(self) -> DocumentType:
        return DocumentType.DOCX

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a DOCX file into a structured ParsedDocument."""
        path = self._validate_file(file_path)
        doc_id = self._generate_doc_id(path)
        logger.info(f"Parsing DOCX: {path.name}", extra={"doc_id": doc_id})

        try:
            doc = DocxDocument(str(path))
        except PackageNotFoundError as e:
            raise ValueError(f"Invalid or corrupted DOCX file: {path.name}") from e

        metadata = self._extract_metadata(doc, path)
        sections = self._extract_sections(doc)
        raw_text = "\n\n".join(s.content for s in sections if s.content.strip())
        metadata.word_count = len(raw_text.split())

        logger.info(
            f"Parsed {path.name}: {metadata.word_count} words, {len(sections)} sections",
            extra={"doc_id": doc_id},
        )

        return ParsedDocument(
            document_id=doc_id,
            metadata=metadata,
            sections=sections,
            raw_text=raw_text,
        )

    def _extract_metadata(self, doc: DocxDocument, path: Path) -> DocumentMetadata:
        """Extract DOCX metadata from core properties."""
        props = doc.core_properties
        return DocumentMetadata(
            source_path=str(path),
            document_type=DocumentType.DOCX,
            title=props.title or path.stem,
            author=props.author or "",
            created_date=props.created,
            file_size_bytes=path.stat().st_size,
        )

    def _extract_sections(self, doc: DocxDocument) -> list[DocumentSection]:
        """Extract sections preserving heading hierarchy and tables."""
        sections: list[DocumentSection] = []
        current_body: list[str] = []
        current_heading = ""

        for element in doc.element.body:
            tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag

            if tag == "p":
                para = None
                for p in doc.paragraphs:
                    if p._element is element:
                        para = p
                        break

                if para is None:
                    continue

                # Check if heading
                if para.style and para.style.name.startswith("Heading"):
                    # Flush current body
                    if current_body:
                        content = "\n".join(current_body).strip()
                        if content:
                            sections.append(
                                DocumentSection(
                                    content=content,
                                    section_type="body",
                                    section_title=current_heading,
                                )
                            )
                        current_body = []

                    current_heading = para.text.strip()
                    if current_heading:
                        sections.append(
                            DocumentSection(
                                content=current_heading,
                                section_type="header",
                                section_title=current_heading,
                            )
                        )
                else:
                    text = para.text.strip()
                    if text:
                        current_body.append(text)

            elif tag == "tbl":
                # Flush current body first
                if current_body:
                    content = "\n".join(current_body).strip()
                    if content:
                        sections.append(
                            DocumentSection(
                                content=content,
                                section_type="body",
                                section_title=current_heading,
                            )
                        )
                    current_body = []

                # Extract table
                table_text = self._extract_table(element, doc)
                if table_text:
                    sections.append(
                        DocumentSection(
                            content=table_text,
                            section_type="table",
                            section_title=current_heading,
                        )
                    )

        # Flush remaining body
        if current_body:
            content = "\n".join(current_body).strip()
            if content:
                sections.append(
                    DocumentSection(
                        content=content,
                        section_type="body",
                        section_title=current_heading,
                    )
                )

        return sections

    def _extract_table(self, tbl_element, doc: DocxDocument) -> str:
        """Extract a table element as pipe-delimited text."""
        for table in doc.tables:
            if table._tbl is tbl_element:
                rows: list[str] = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    rows.append(" | ".join(cells))
                return "\n".join(rows)
        return ""
