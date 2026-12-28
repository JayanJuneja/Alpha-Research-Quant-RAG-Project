"""
Chunking strategies for the AlphaResearch pipeline.

Three strategies available:
1. RecursiveChunker — Standard recursive text splitting (baseline)
2. SemanticChunker — Embedding-based boundary detection
3. FinancialChunker — Domain-aware: preserves tables, footnotes, sections

The FinancialChunker is the default and primary differentiator — it understands
that splitting a financial table in half destroys information.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any

from config.logging_config import get_logger
from config.settings import settings
from src.ingestion.parsers.base_parser import DocumentSection, ParsedDocument

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A text chunk with full provenance metadata."""

    chunk_id: str
    content: str
    document_id: str
    document_title: str
    source_path: str

    # Position
    chunk_index: int
    total_chunks: int
    page_number: int | None = None
    section_title: str = ""
    section_type: str = "body"

    # Finance metadata
    company_name: str = ""
    ticker_symbol: str = ""
    filing_type: str = ""
    fiscal_period: str = ""

    # Chunk metadata
    word_count: int = 0
    char_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_retrieval_text(self) -> str:
        """Format chunk for embedding with metadata prefix."""
        prefix_parts = []
        if self.company_name:
            prefix_parts.append(f"Company: {self.company_name}")
        if self.filing_type:
            prefix_parts.append(f"Filing: {self.filing_type}")
        if self.fiscal_period:
            prefix_parts.append(f"Period: {self.fiscal_period}")
        if self.section_title:
            prefix_parts.append(f"Section: {self.section_title}")

        prefix = " | ".join(prefix_parts)
        return f"{prefix}\n\n{self.content}" if prefix else self.content

    def to_citation(self) -> str:
        """Format chunk source for citation display."""
        parts = [self.document_title]
        if self.section_title:
            parts.append(f"§ {self.section_title}")
        if self.page_number:
            parts.append(f"p. {self.page_number}")
        return " → ".join(parts)


class BaseChunker(ABC):
    """Abstract base class for chunking strategies."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        min_chunk_size: int | None = None,
    ):
        self.chunk_size = chunk_size or settings.chunking.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunking.chunk_overlap
        self.min_chunk_size = min_chunk_size or settings.chunking.min_chunk_size

    @abstractmethod
    def chunk(self, document: ParsedDocument) -> list[Chunk]:
        """Split a document into chunks."""
        ...

    def _create_chunk(
        self,
        content: str,
        document: ParsedDocument,
        index: int,
        total: int,
        section: DocumentSection | None = None,
    ) -> Chunk:
        """Create a Chunk with full metadata."""
        meta = document.metadata
        return Chunk(
            chunk_id=f"{document.document_id}_c{index:04d}",
            content=content,
            document_id=document.document_id,
            document_title=meta.title,
            source_path=meta.source_path,
            chunk_index=index,
            total_chunks=total,
            page_number=section.page_number if section else None,
            section_title=section.section_title if section else "",
            section_type=section.section_type if section else "body",
            company_name=meta.company_name,
            ticker_symbol=meta.ticker_symbol,
            filing_type=meta.filing_type,
            fiscal_period=meta.fiscal_period,
            word_count=len(content.split()),
            char_count=len(content),
        )


class RecursiveChunker(BaseChunker):
    """
    Standard recursive text splitting.

    Splits on paragraph → sentence → word boundaries, maintaining overlap
    for context continuity. Good baseline but doesn't understand document structure.
    """

    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, document: ParsedDocument) -> list[Chunk]:
        text = document.full_text
        raw_chunks = self._recursive_split(text, self.SEPARATORS)

        chunks = []
        for i, raw in enumerate(raw_chunks):
            if len(raw.strip()) >= self.min_chunk_size:
                chunks.append(self._create_chunk(raw.strip(), document, i, len(raw_chunks)))

        # Update total_chunks
        for c in chunks:
            c.total_chunks = len(chunks)

        logger.info(
            f"RecursiveChunker: {document.metadata.title} → {len(chunks)} chunks "
            f"(avg {sum(c.word_count for c in chunks) // max(len(chunks), 1)} words/chunk)"
        )
        return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using a hierarchy of separators."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        sep = separators[0] if separators else ""
        remaining_seps = separators[1:] if len(separators) > 1 else [""]

        if not sep:
            # Hard split at chunk_size
            chunks = []
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunks.append(text[i : i + self.chunk_size])
            return chunks

        parts = text.split(sep)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = f"{current}{sep}{part}" if current else part

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > self.chunk_size:
                    # Part itself is too large — recurse with finer separator
                    sub_chunks = self._recursive_split(part, remaining_seps)
                    chunks.extend(sub_chunks)
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        return chunks


class FinancialChunker(BaseChunker):
    """
    Finance-aware chunker that respects document structure.

    Key behaviors:
    - Balance sheets, income and cash flow statements are one chunk each
    - Tables are NEVER split — a financial table split in half is useless
    - Section headers stay with their content
    - Footnotes are kept intact
    - Regular body text uses recursive splitting with overlap
    - Each chunk carries full provenance (company, filing type, section)

    This is the primary chunking strategy and the reason generic RAG tutorials
    can't handle financial documents properly.
    """

    def chunk(self, document: ParsedDocument) -> list[Chunk]:
        """Chunk document with financial structure awareness."""
        all_chunks: list[Chunk] = []
        chunk_index = 0
        header = ""

        for section in document.sections:
            # A header is not a chunk of its own: it becomes the title of what follows
            if section.section_type == "header":
                header = " ".join(section.content.split())[:120]
                continue
            if header and not section.section_title:
                section = replace(section, section_title=header)
            section_chunks = self._chunk_section(section, document, chunk_index)
            all_chunks.extend(section_chunks)
            chunk_index += len(section_chunks)

        # Update total_chunks
        for c in all_chunks:
            c.total_chunks = len(all_chunks)

        logger.info(
            f"FinancialChunker: {document.metadata.title} → {len(all_chunks)} chunks "
            f"({sum(1 for c in all_chunks if c.section_type == 'table')} table chunks)"
        )
        return all_chunks

    def _chunk_section(
        self,
        section: DocumentSection,
        document: ParsedDocument,
        start_index: int,
    ) -> list[Chunk]:
        """Chunk a single section based on its type."""
        if section.section_type == "table":
            return self._chunk_table(section, document, start_index)
        elif section.section_type == "statement":
            chunk = self._create_chunk(section.content, document, start_index, 0, section)
            chunk.metadata["statement"] = section.metadata["statement"]
            return [chunk]
        elif section.section_type == "footnote":
            return self._chunk_footnote(section, document, start_index)
        else:
            return self._chunk_body(section, document, start_index)

    def _chunk_table(
        self,
        section: DocumentSection,
        document: ParsedDocument,
        start_index: int,
    ) -> list[Chunk]:
        """
        Tables are kept whole — never split.

        If a table exceeds chunk_size, we still keep it intact because
        a split financial table is worse than an oversized chunk.
        """
        content = section.content.strip()
        if not content:
            return []

        chunk = self._create_chunk(content, document, start_index, 0, section)
        chunk.metadata["is_table"] = True

        if len(content) > self.chunk_size * 2:
            logger.warning(
                f"Large table chunk ({len(content)} chars) kept intact: "
                f"{section.section_title or 'untitled'}"
            )

        return [chunk]

    def _chunk_footnote(
        self,
        section: DocumentSection,
        document: ParsedDocument,
        start_index: int,
    ) -> list[Chunk]:
        """Footnotes are kept intact when possible."""
        content = section.content.strip()
        if not content or len(content) < self.min_chunk_size:
            return []

        if len(content) <= self.chunk_size:
            chunk = self._create_chunk(content, document, start_index, 0, section)
            chunk.metadata["is_footnote"] = True
            return [chunk]

        # Long footnote section — split but mark as footnote
        return self._chunk_body(section, document, start_index, is_footnote=True)

    def _chunk_body(
        self,
        section: DocumentSection,
        document: ParsedDocument,
        start_index: int,
        is_footnote: bool = False,
    ) -> list[Chunk]:
        """Split body text with paragraph-aware boundaries and overlap."""
        content = section.content.strip()
        if not content or len(content) < self.min_chunk_size:
            return []

        if len(content) <= self.chunk_size:
            chunk = self._create_chunk(content, document, start_index, 0, section)
            if is_footnote:
                chunk.metadata["is_footnote"] = True
            return [chunk]

        # Split on paragraph boundaries first
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        chunks: list[Chunk] = []
        current_text = ""
        idx = start_index

        for para in paragraphs:
            candidate = f"{current_text}\n\n{para}" if current_text else para

            if len(candidate) <= self.chunk_size:
                current_text = candidate
            else:
                if current_text:
                    chunk = self._create_chunk(current_text, document, idx, 0, section)
                    if is_footnote:
                        chunk.metadata["is_footnote"] = True
                    chunks.append(chunk)
                    idx += 1

                    # Add overlap from end of previous chunk
                    overlap = self._get_overlap_text(current_text)
                    current_text = f"{overlap}\n\n{para}" if overlap else para
                else:
                    current_text = para

                # If single paragraph exceeds chunk_size, sentence-split it
                if len(current_text) > self.chunk_size:
                    sentence_chunks = self._split_by_sentences(current_text, document, section, idx)
                    chunks.extend(sentence_chunks)
                    idx += len(sentence_chunks)
                    current_text = ""

        if current_text and len(current_text.strip()) >= self.min_chunk_size:
            chunk = self._create_chunk(current_text, document, idx, 0, section)
            if is_footnote:
                chunk.metadata["is_footnote"] = True
            chunks.append(chunk)

        return chunks

    def _split_by_sentences(
        self,
        text: str,
        document: ParsedDocument,
        section: DocumentSection,
        start_index: int,
    ) -> list[Chunk]:
        """Split text by sentence boundaries when paragraphs are too large."""
        import re

        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks: list[Chunk] = []
        current = ""
        idx = start_index

        for sentence in sentences:
            candidate = f"{current} {sentence}" if current else sentence
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(self._create_chunk(current.strip(), document, idx, 0, section))
                    idx += 1
                current = sentence

        if current.strip() and len(current.strip()) >= self.min_chunk_size:
            chunks.append(self._create_chunk(current.strip(), document, idx, 0, section))

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """Get the last N characters of text for chunk overlap."""
        if self.chunk_overlap <= 0:
            return ""
        return text[-self.chunk_overlap :].strip()


def get_chunker(strategy: str | None = None) -> BaseChunker:
    """Factory function to get the configured chunker."""
    strategy = strategy or settings.chunking.strategy
    chunkers = {
        "recursive": RecursiveChunker,
        "financial": FinancialChunker,
    }
    chunker_cls = chunkers.get(strategy, FinancialChunker)
    return chunker_cls()
