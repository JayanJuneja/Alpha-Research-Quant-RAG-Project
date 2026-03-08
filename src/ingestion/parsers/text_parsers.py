"""
Parsers for plain text (.txt) and Markdown (.md) files.
"""

import re
from pathlib import Path

from config.logging_config import get_logger
from src.ingestion.parsers.base_parser import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    DocumentType,
    ParsedDocument,
)

logger = get_logger(__name__)


class TXTParser(BaseParser):
    """Parser for plain text files."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".txt"]

    @property
    def document_type(self) -> DocumentType:
        return DocumentType.TXT

    def parse(self, file_path: Path) -> ParsedDocument:
        path = self._validate_file(file_path)
        doc_id = self._generate_doc_id(path)
        logger.info(f"Parsing TXT: {path.name}")

        content = path.read_text(encoding="utf-8", errors="replace")

        # Split on double newlines to create logical sections
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]

        sections = [DocumentSection(content=para, section_type="body") for para in paragraphs]

        metadata = DocumentMetadata(
            source_path=str(path),
            document_type=DocumentType.TXT,
            title=path.stem,
            word_count=len(content.split()),
            file_size_bytes=path.stat().st_size,
        )

        return ParsedDocument(
            document_id=doc_id,
            metadata=metadata,
            sections=sections,
            raw_text=content,
        )


class MarkdownParser(BaseParser):
    """Parser for Markdown files with heading-based section extraction."""

    HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    @property
    def supported_extensions(self) -> list[str]:
        return [".md", ".markdown"]

    @property
    def document_type(self) -> DocumentType:
        return DocumentType.MARKDOWN

    def parse(self, file_path: Path) -> ParsedDocument:
        path = self._validate_file(file_path)
        doc_id = self._generate_doc_id(path)
        logger.info(f"Parsing Markdown: {path.name}")

        content = path.read_text(encoding="utf-8", errors="replace")
        sections = self._extract_sections(content)

        metadata = DocumentMetadata(
            source_path=str(path),
            document_type=DocumentType.MARKDOWN,
            title=self._extract_title(content) or path.stem,
            word_count=len(content.split()),
            file_size_bytes=path.stat().st_size,
        )

        return ParsedDocument(
            document_id=doc_id,
            metadata=metadata,
            sections=sections,
            raw_text=content,
        )

    def _extract_title(self, content: str) -> str:
        """Extract first H1 heading as title."""
        match = re.match(r"^#\s+(.+)$", content, re.MULTILINE)
        return match.group(1).strip() if match else ""

    def _extract_sections(self, content: str) -> list[DocumentSection]:
        """Split markdown by headings into sections."""
        sections: list[DocumentSection] = []
        heading_positions = [
            (m.start(), m.group(1), m.group(2)) for m in self.HEADING_PATTERN.finditer(content)
        ]

        if not heading_positions:
            return [DocumentSection(content=content.strip(), section_type="body")]

        # Text before first heading
        if heading_positions[0][0] > 0:
            pre_text = content[: heading_positions[0][0]].strip()
            if pre_text:
                sections.append(DocumentSection(content=pre_text, section_type="body"))

        # Process each heading and its body
        for i, (pos, hashes, title) in enumerate(heading_positions):
            end_pos = (
                heading_positions[i + 1][0] if i + 1 < len(heading_positions) else len(content)
            )

            # Get body text after heading line
            if "\n" in content[pos:]:
                heading_line_end = content.index("\n", pos) + 1
            else:
                heading_line_end = len(content)
            body = content[heading_line_end:end_pos].strip()

            sections.append(
                DocumentSection(
                    content=f"{title}\n\n{body}" if body else title,
                    section_type="header" if len(hashes) <= 2 else "body",
                    section_title=title.strip(),
                )
            )

        return sections
