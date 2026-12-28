"""
Primary financial statements: finding them in filings, and in questions.

A balance sheet is mostly numbers, so neither embeddings nor keywords rank it
well for "what is the quick ratio?", even though it is the page that answers
the question. Statement pages are labelled during ingestion, and questions are
mapped to the statement an analyst would open first.
"""

import re

BALANCE_SHEET = "Balance Sheet"
INCOME_STATEMENT = "Income Statement"
CASH_FLOW = "Cash Flow Statement"

_PREFIX = r"^(?:.{0,60}\b)?(?:consolidated\s+|condensed\s+|combined\s+)*"
_HEADINGS = {
    CASH_FLOW: re.compile(
        _PREFIX + r"(?:statements?\s+of\s+cash\s+flows?|cash\s+flows?\s+statements?)\b",
        re.IGNORECASE,
    ),
    BALANCE_SHEET: re.compile(
        _PREFIX + r"(?:balance\s+sheets?|statements?\s+of\s+financial\s+(?:position|condition))\b",
        re.IGNORECASE,
    ),
    INCOME_STATEMENT: re.compile(
        _PREFIX + r"(?:statements?\s+of\s+(?:net\s+)?(?:consolidated\s+)?"
        r"(?:income|operations|earnings)|income\s+statements?)\b(?!.*comprehensive)",
        re.IGNORECASE,
    ),
}
# A page of the statement itself has these rows; an index or a note mentioning it does not
_REQUIRED_ROWS = {
    CASH_FLOW: re.compile(
        r"(?:operating|investing|financing)\s+activities|net\s+cash\s+(?:from|used|provided)",
        re.IGNORECASE,
    ),
    BALANCE_SHEET: re.compile(r"total\s+(?:current\s+)?(?:assets|liabilities)", re.IGNORECASE),
    INCOME_STATEMENT: re.compile(
        r"\bper\s+(?:\w+\s+){0,2}share|\bnet\s+(?:income|earnings|loss)", re.I
    ),
}
# "Changes in our balance sheet are discussed below" is prose, not a heading
_PROSE = re.compile(r"\b(?:our|in|see|are|is|to|of these)\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d[\d,.]*")
_HEADING_LINES = 8
_MIN_NUMBERS = 30

# The statement(s) each figure or ratio is computed from
_QUERY_TERMS = {
    BALANCE_SHEET: (
        r"balance sheets?|financial position|quick ratio|current ratio|working capital|liquidity"
        r"|inventor(?:y|ies)|receivables?|payables?|net ar|pp&?n?e|property,? plant|total assets"
        r"|current assets|fixed assets?|liabilities|debt|leverage|goodwill|book value"
        r"|shareholders'? equity|stockholders'? equity|return on (?:assets|equity)|roa|roe"
        r"|asset turnover|capital[ -]intensive|dpo|dso|dio|cash conversion"
    ),
    INCOME_STATEMENT: (
        r"income statements?|statements? of (?:income|operations|earnings)|p&l|cogs|cost of goods"
        r"|cost of (?:sales|revenue)|gross (?:margin|profit)|operating (?:margin|income|profit)"
        r"|net (?:income|earnings|profit|loss|sales)|profit margin|total revenues?|revenue"
        r"|eps|earnings per share|effective tax|interest (?:expense|coverage)|ebitda?|sg&a"
        r"|payout ratio|retention ratio|return on (?:assets|equity)|roa|roe"
        r"|(?:asset|inventory) turnover|dpo|dso|dio|cash conversion"
    ),
    CASH_FLOW: (
        r"cash flows?|capex|capital expenditures?|depreciation|amortization|d&a|ebitda"
        r"|dividends? paid|cash dividends?|pay out|payout ratio|retention ratio|buybacks?"
        r"|share repurchases?|(?:operating|investing|financing) activities|capital[ -]intensive"
    ),
}
_QUERY_PATTERNS = {
    name: re.compile(rf"\b(?:{terms})\b", re.IGNORECASE) for name, terms in _QUERY_TERMS.items()
}


def detect_statement(page_text: str) -> str:
    """Name of the primary statement printed on this page, or "" if there is none."""
    lines = [" ".join(line.split()) for line in page_text.split("\n")]
    top = [line for line in lines if line][:_HEADING_LINES]
    if any(line.lower().startswith(("notes to", "index to")) for line in top):
        return ""
    if len(_NUMBER.findall(page_text)) < _MIN_NUMBERS:
        return ""
    for name, heading in _HEADINGS.items():
        if any(heading.search(x) and len(x) <= 120 and not _PROSE.search(x) for x in top):
            if _REQUIRED_ROWS[name].search(page_text):
                return name
    return ""


def number_density(text: str) -> float:
    """Share of the words that are figures. Statements score high, discussion of them low."""
    words = text.split()
    return sum(1 for w in words if _NUMBER.search(w)) / max(len(words), 1)


def statements_for_query(query: str) -> list[str]:
    """The statements needed to answer the question, if it asks for a figure or a ratio."""
    return [name for name, pattern in _QUERY_PATTERNS.items() if pattern.search(query)]
