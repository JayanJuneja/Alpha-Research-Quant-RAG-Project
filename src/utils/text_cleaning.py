"""
Text cleaning utilities for financial document processing.

Handles the messy reality of financial documents: Unicode artifacts,
inconsistent whitespace, SEC filing cruft, and encoding issues.
"""

import re
import unicodedata


def clean_financial_text(text: str) -> str:
    """Full cleaning pipeline for financial document text."""
    text = normalize_unicode(text)
    text = remove_control_characters(text)
    text = normalize_whitespace(text)
    text = clean_sec_artifacts(text)
    text = normalize_numbers(text)
    return text.strip()


def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters to their canonical form."""
    text = unicodedata.normalize("NFKD", text)
    # Replace common smart quotes and dashes
    replacements = {
        "\u2018": "'", "\u2019": "'",      # Smart single quotes
        "\u201c": '"', "\u201d": '"',       # Smart double quotes
        "\u2013": "-", "\u2014": "-",       # En/em dashes
        "\u2026": "...",                     # Ellipsis
        "\u00a0": " ",                       # Non-breaking space
        "\u200b": "",                        # Zero-width space
        "\ufeff": "",                        # BOM
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def remove_control_characters(text: str) -> str:
    """Remove control characters except newlines and tabs."""
    return "".join(
        ch for ch in text
        if ch in ("\n", "\t", "\r") or not unicodedata.category(ch).startswith("C")
    )


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    # Replace tabs with spaces
    text = text.replace("\t", "    ")
    # Collapse multiple spaces to single
    text = re.sub(r"[^\S\n]+", " ", text)
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def clean_sec_artifacts(text: str) -> str:
    """Remove common SEC filing artifacts."""
    # Remove repeated separator lines
    text = re.sub(r"[-_=]{3,}", "", text)
    # Remove page numbers in isolation
    text = re.sub(r"^\s*\d{1,3}\s*$", "", text, flags=re.MULTILINE)
    # Remove "Table of Contents" repeated references
    text = re.sub(r"(?i)^table of contents\s*$", "", text, flags=re.MULTILINE)
    # Remove SEC header/footer patterns
    text = re.sub(
        r"(?i)^\s*(?:form\s+\d+-\w+|page\s+\d+\s+of\s+\d+)\s*$",
        "", text, flags=re.MULTILINE,
    )
    return text


def normalize_numbers(text: str) -> str:
    """Standardize number formats in financial text."""
    # Ensure consistent spacing around currency
    text = re.sub(r"\$\s+(\d)", r"$\1", text)
    # Normalize parenthetical negatives: ($100) -> -$100
    text = re.sub(r"\(\$?([\d,]+(?:\.\d+)?)\)", r"-$\1", text)
    return text


def extract_sentences(text: str) -> list[str]:
    """Split text into sentences, handling financial abbreviations."""
    # Protect common abbreviations from sentence splitting
    protected = {
        "Inc.": "Inc__DOT__",
        "Corp.": "Corp__DOT__",
        "Ltd.": "Ltd__DOT__",
        "No.": "No__DOT__",
        "vs.": "vs__DOT__",
        "etc.": "etc__DOT__",
        "approx.": "approx__DOT__",
        "e.g.": "e__DOT__g__DOT__",
        "i.e.": "i__DOT__e__DOT__",
    }

    for abbr, placeholder in protected.items():
        text = text.replace(abbr, placeholder)

    sentences = re.split(r"(?<=[.!?])\s+", text)

    # Restore abbreviations
    restored = []
    for s in sentences:
        for abbr, placeholder in protected.items():
            s = s.replace(placeholder, abbr)
        s = s.strip()
        if s:
            restored.append(s)

    return restored


def truncate_text(text: str, max_chars: int = 1000, suffix: str = "...") -> str:
    """Truncate text to max_chars at a sentence boundary."""
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]
    # Find last sentence boundary
    last_period = truncated.rfind(".")
    if last_period > max_chars * 0.5:
        return truncated[: last_period + 1]

    return truncated.rstrip() + suffix
