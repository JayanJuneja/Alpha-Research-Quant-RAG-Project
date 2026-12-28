"""
Query scoping: which filings is this question about?

"What was 3M's FY2018 capex?" should only search 3M's filings, and the FY2018
one first. Every 10-K shares the same vocabulary, so without this step search
returns the right kind of page from the wrong company.
"""

import re
from collections.abc import Iterable

from src.ingestion.chunking.chunkers import Chunk

_LEGAL_SUFFIXES = {
    "co", "company", "corp", "corporation", "holdings", "inc", "incorporated",
    "limited", "ltd", "plc", "the", "com", "and",
}  # fmt: skip
# First words that are too ordinary to identify a company by themselves
_COMMON_WORDS = {
    "american", "applied", "bank", "best", "block", "first", "foot", "general",
    "global", "international", "national", "new", "square", "target", "united",
}  # fmt: skip
_FULL_YEAR = re.compile(r"\b(?:FY\s*|[1-4]Q\s*|Q[1-4]\s*)?(20\d{2})\b", re.IGNORECASE)
_SHORT_YEAR = re.compile(r"\b(?:FY|[1-4]Q|Q[1-4])\s*'?(\d{2})\b", re.IGNORECASE)
_ANY_YEAR = re.compile(r"(20\d{2})")


def scope_chunks(query: str, chunks: list[Chunk]) -> list[int] | None:
    """
    Indices of the chunks the query is about, or None to search everything.

    Chunks whose company is unknown always stay in, so a filing with an
    unreadable cover page can still be found.
    """
    companies = {c.company_name for c in chunks if c.company_name}
    matched = {name for name in companies if _mentions(query, name)}
    if not matched:
        return None

    in_scope = [i for i, c in enumerate(chunks) if not c.company_name or c.company_name in matched]

    year = _latest_year(query)
    if year:
        periods = {(c.filing_type, c.fiscal_period) for c in chunks}
        fits = {key: _covers(*key, year) for key in periods}
        same_year = [
            i
            for i in in_scope
            if chunks[i].company_name and fits[(chunks[i].filing_type, chunks[i].fiscal_period)]
        ]
        if same_year:
            return same_year
    return in_scope


def _mentions(query: str, company: str) -> bool:
    """Does the query name this company, in full, shortened or as initials?"""
    words = [w for w in re.findall(r"[a-z0-9]+", company.lower()) if w not in _LEGAL_SUFFIXES]
    if not words:
        return False

    # Compare without spaces, so "Coca-Cola" and "CocaCola" both match "COCA COLA CO"
    query_words = re.findall(r"[a-z0-9]+", re.sub(r"['\u2019]s\b", "", query.lower()))
    if _contains_joined(query_words, "".join(words)):
        return True

    initials = "".join(w[0] for w in words)
    if len(initials) >= 3 and re.search(rf"\b{re.escape(initials.upper())}\b", query):
        return True

    first = words[0]
    return len(first) >= 3 and first not in _COMMON_WORDS and first in query_words


def _contains_joined(words: list[str], target: str) -> bool:
    """True if some run of consecutive words, joined together, spells the target."""
    for start in range(len(words)):
        joined = ""
        for word in words[start:]:
            joined += word
            if joined == target:
                return True
            if len(joined) >= len(target):
                break
    return False


def _latest_year(query: str) -> int | None:
    """The newest year in the query: a filing also reports the years before it."""
    years: Iterable[str] = _FULL_YEAR.findall(query)
    short = ("20" + y for y in _SHORT_YEAR.findall(query))
    return max((int(y) for y in [*years, *short]), default=None)


def _covers(filing_type: str, period: str, year: int) -> bool:
    """
    Could a filing for this period be about the given year?

    An annual report names its fiscal year. Quarterly filings only give a
    calendar date, and a fiscal year can start in the calendar year before.
    """
    years = {int(y) for y in _ANY_YEAR.findall(period)}
    if filing_type == "10-K":
        return year in years
    return year in years or year - 1 in years
