"""
Financial table detection and structured extraction.

Handles the notoriously messy tables in SEC filings and PDFs.
Converts unstructured table text into structured key-value data.
"""

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TableRow:
    """A single row in an extracted table."""

    label: str
    values: list[str]
    is_header: bool = False
    is_total: bool = False
    indent_level: int = 0


@dataclass
class ExtractedTable:
    """A structured financial table."""

    headers: list[str]
    rows: list[TableRow]
    title: str = ""
    source_page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def column_count(self) -> int:
        return len(self.headers)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_text(self) -> str:
        """Convert table back to readable text format."""
        lines = []
        if self.title:
            lines.append(self.title)
            lines.append("-" * 60)

        if self.headers:
            lines.append(" | ".join(self.headers))
            lines.append("-" * 60)

        for row in self.rows:
            prefix = "  " * row.indent_level
            values_str = " | ".join(row.values) if row.values else ""
            line = f"{prefix}{row.label}"
            if values_str:
                line += f" | {values_str}"
            if row.is_total:
                line = f"**{line}**"
            lines.append(line)

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "title": self.title,
            "headers": self.headers,
            "rows": [
                {
                    "label": r.label,
                    "values": r.values,
                    "is_header": r.is_header,
                    "is_total": r.is_total,
                }
                for r in self.rows
            ],
        }


class TableExtractor:
    """
    Detect and extract tables from document text.

    Handles common financial table formats:
    - Pipe-delimited tables (from PDF extraction)
    - Tab-delimited tables
    - Space-aligned columnar data
    - HTML tables (pre-converted to text)
    """

    # Patterns indicating financial table content
    FINANCIAL_INDICATORS = re.compile(
        r"(?:\$[\d,.]+|[\d,.]+%|\([\d,.]+\)|(?:Total|Net|Gross)\s)",
        re.IGNORECASE,
    )

    TOTAL_ROW_PATTERN = re.compile(
        r"(?i)^[\s]*(?:total|net|subtotal|gross)\s",
    )

    HEADER_PATTERN = re.compile(
        r"(?i)(?:year|quarter|month|period|ended|fiscal|20\d{2}|Q[1-4])",
    )

    def detect_tables(self, text: str) -> list[str]:
        """Detect table-like regions in text."""
        tables = []
        lines = text.split("\n")
        current_table: list[str] = []
        in_table = False

        for line in lines:
            is_table_line = self._is_table_line(line)

            if is_table_line:
                if not in_table:
                    in_table = True
                current_table.append(line)
            else:
                if in_table and len(current_table) >= 3:
                    tables.append("\n".join(current_table))
                current_table = []
                in_table = False

        if in_table and len(current_table) >= 3:
            tables.append("\n".join(current_table))

        return tables

    def extract_table(self, table_text: str) -> ExtractedTable:
        """Parse a table text block into a structured ExtractedTable."""
        lines = [ln for ln in table_text.strip().split("\n") if ln.strip()]
        if not lines:
            return ExtractedTable(headers=[], rows=[])

        # Detect delimiter
        delimiter = self._detect_delimiter(table_text)

        # Parse header
        headers = []
        data_start = 0

        for i, line in enumerate(lines):
            if self.HEADER_PATTERN.search(line):
                headers = [c.strip() for c in line.split(delimiter) if c.strip()]
                data_start = i + 1
                break

        if not headers and lines:
            # First line as header
            headers = [c.strip() for c in lines[0].split(delimiter) if c.strip()]
            data_start = 1

        # Parse rows
        rows = []
        for line in lines[data_start:]:
            parts = [c.strip() for c in line.split(delimiter)]
            if not any(parts):
                continue

            label = parts[0] if parts else ""
            values = parts[1:] if len(parts) > 1 else []

            # Detect indent level
            indent = len(line) - len(line.lstrip())
            indent_level = indent // 2

            is_total = bool(self.TOTAL_ROW_PATTERN.match(line))

            rows.append(
                TableRow(
                    label=label,
                    values=values,
                    is_total=is_total,
                    indent_level=indent_level,
                )
            )

        return ExtractedTable(headers=headers, rows=rows)

    def _is_table_line(self, line: str) -> bool:
        """Heuristic to detect if a line is part of a table."""
        if not line.strip():
            return False

        # Contains pipe delimiter
        if "|" in line and line.count("|") >= 2:
            return True

        # Contains financial indicators with columnar spacing
        if self.FINANCIAL_INDICATORS.search(line):
            # Check for multiple values separated by spaces
            numbers = re.findall(r"[\$]?[\d,]+(?:\.\d+)?%?", line)
            if len(numbers) >= 2:
                return True

        return False

    def _detect_delimiter(self, text: str) -> str:
        """Detect the most likely column delimiter."""
        pipe_count = text.count("|")
        tab_count = text.count("\t")
        lines = text.split("\n")

        if pipe_count > len(lines):
            return "|"
        if tab_count > len(lines):
            return "\t"

        return "|"  # Default
