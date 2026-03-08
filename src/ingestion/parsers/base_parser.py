"""
Abstract base class for all document parsers.

Every parser produces a standardized ParsedDocument with metadata,
enabling uniform downstream processing regardless of source format.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


class DocumentType(str, Enum):
    """Supported document types."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MARKDOWN = "markdown"
    SEC_FILING = "sec_filing"


@dataclass
class DocumentMetadata:
    """Standardized metadata for any parsed document."""

    source_path: str
    document_type: DocumentType
    title: str = ""
    author: str = ""
    created_date: datetime | None = None
    page_count: int = 0
    word_count: int = 0
    file_size_bytes: int = 0

    # Finance-specific metadata
    company_name: str = ""
    ticker_symbol: str = ""
    filing_type: str = ""          # 10-K, 10-Q, 8-K
    fiscal_period: str = ""        # FY2024, Q3 2024
    cik_number: str = ""

    # Processing metadata
    parsed_at: datetime = field(default_factory=datetime.utcnow)
    parser_version: str = "1.0.0"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentSection:
    """A section of a parsed document with positional metadata."""

    content: str
    section_type: str = "body"     # header, body, table, footnote, toc
    page_number: int | None = None
    section_title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def word_count(self) -> int:
        return len(self.content.split())

    @property
    def is_table(self) -> bool:
        return self.section_type == "table"


@dataclass
class ParsedDocument:
    """Standardized output from any document parser."""

    document_id: str
    metadata: DocumentMetadata
    sections: list[DocumentSection]
    raw_text: str = ""

    @property
    def full_text(self) -> str:
        """Concatenate all sections into a single text."""
        if self.raw_text:
            return self.raw_text
        return "\n\n".join(s.content for s in self.sections if s.content.strip())

    @property
    def word_count(self) -> int:
        return len(self.full_text.split())

    @property
    def section_count(self) -> int:
        return len(self.sections)

    @property
    def tables(self) -> list[DocumentSection]:
        """Get all table sections."""
        return [s for s in self.sections if s.is_table]


class BaseParser(ABC):
    """Abstract base class for document parsers."""

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """File extensions this parser handles (e.g., ['.pdf'])."""
        ...

    @property
    @abstractmethod
    def document_type(self) -> DocumentType:
        """The DocumentType this parser produces."""
        ...

    def can_parse(self, file_path: Path) -> bool:
        """Check if this parser can handle the given file."""
        return file_path.suffix.lower() in self.supported_extensions

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedDocument:
        """
        Parse a document file into a standardized ParsedDocument.

        Args:
            file_path: Path to the document file.

        Returns:
            ParsedDocument with extracted text, sections, and metadata.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file format is unsupported or corrupted.
        """
        ...

    def _validate_file(self, file_path: Path) -> Path:
        """Validate file exists and is parseable."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if not self.can_parse(path):
            raise ValueError(
                f"Unsupported file extension '{path.suffix}' for {self.__class__.__name__}. "
                f"Supported: {self.supported_extensions}"
            )
        return path

    def _generate_doc_id(self, file_path: Path) -> str:
        """Generate a unique document ID from file path and modification time."""
        import hashlib

        stat = file_path.stat()
        raw = f"{file_path.resolve()}:{stat.st_size}:{stat.st_mtime}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
