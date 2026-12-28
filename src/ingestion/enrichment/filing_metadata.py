"""
Filing metadata from the cover page: company, form type and fiscal period.

SEC cover pages follow a fixed layout, so the registrant's name, the form type
and the period end date can be read from the text. Without them every chunk of
every company's 10-K looks alike to the search index.
"""

import re
from dataclasses import dataclass

_REGISTRANT = re.compile(r"\(?\s*exact\s+name\s+of\s+(?:the\s+)?registrant", re.IGNORECASE)
_FORM = re.compile(r"\bform\s*(10|8)\s*-?\s*(k|q)\b", re.IGNORECASE)
_PERIOD_END = re.compile(
    r"\b(year|quarter|quarterly\s+period|period)\s+ended\b.{0,40}?"
    r"(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+(\d{1,2})\s*,?\s*(\d{4})",
    re.IGNORECASE | re.DOTALL,
)
_REPORT_DATE = re.compile(
    r"date\s+of\s+report.{0,60}?([a-z]+)\s+(\d{1,2})\s*,\s*(\d{4})", re.IGNORECASE | re.DOTALL
)
_PRESS_RELEASE = re.compile(
    r"^(.{2,60}?)\s+(?:reports|announces)\b.{0,80}?"
    r"(?:(first|second|third|fourth)[\s-]+quarter|results|fiscal)",
    re.IGNORECASE | re.MULTILINE,
)
_YEAR = re.compile(r"\b(20\d{2})\b")

# Lines that can sit between the registrant's name and "(Exact name of registrant"
_NOT_A_NAME = re.compile(
    r"^[\W_]*$|commission\s+file|\bended\b|for\s+the\s+transition|date\s+of\s+report|^\W*\d[\d\W]*$|number\s+\d",
    re.IGNORECASE,
)

# A line that is a company name on its own, for covers without the "(Exact name" marker
_LEGAL_NAME = re.compile(
    r"^(?!.*\b(?:commission|exchange|act)\b).{2,60}\b(?:inc|corp|corporation|company|co|plc|ltd)\b\.?$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class FilingMetadata:
    """What could be read from the cover page. Unknown fields stay empty."""

    company_name: str = ""
    filing_type: str = ""
    fiscal_period: str = ""


def extract_filing_metadata(cover_text: str) -> FilingMetadata:
    """Read company, form type and period from the first page(s) of a filing."""
    text = re.sub(r"[^\S\n]+", " ", cover_text)
    meta = FilingMetadata()

    is_filing = re.search(r"securities\s+and\s+exchange\s+commission", text[:1500], re.IGNORECASE)
    if not is_filing:
        return _from_press_release(text)

    form = _FORM.search(text)
    if form:
        meta.filing_type = f"{form.group(1)}-{form.group(2).upper()}"

    registrant = _REGISTRANT.search(text)
    if registrant:
        meta.company_name = _name_before(text[: registrant.start()])

    period = _PERIOD_END.search(text)
    if period:
        kind, month, day, year = period.groups()
        if "quarter" in kind.lower() or meta.filing_type == "10-Q":
            meta.fiscal_period = f"Quarter ended {month.title()} {day}, {year}"
        else:
            meta.fiscal_period = f"FY{_fiscal_year(month, int(day), int(year))}"
    elif meta.filing_type == "8-K":
        report = _REPORT_DATE.search(text)
        if report:
            meta.fiscal_period = f"{report.group(1).title()} {report.group(2)}, {report.group(3)}"

    if not meta.company_name:
        legal_name = _LEGAL_NAME.search(text[:3000])
        meta.company_name = legal_name.group(0).strip() if legal_name else ""

    return meta


def _from_press_release(text: str) -> FilingMetadata:
    """Earnings releases have no cover page, only a headline: "Acme Reports Second Quarter..."."""
    release = _PRESS_RELEASE.search(text[:1500])
    if not release:
        return FilingMetadata()
    quarter = f"{release.group(2).title()} quarter " if release.group(2) else ""
    year = _YEAR.search(text[release.start() :])
    return FilingMetadata(
        company_name=release.group(1).strip(),
        filing_type="Earnings release",
        fiscal_period=f"{quarter}{year.group(1)}" if year else "",
    )


def _name_before(text: str) -> str:
    """The last line before the marker that looks like a company name."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in reversed(lines[-6:]):
        if not _NOT_A_NAME.search(line) and 4 <= len(line) <= 80:
            return line
    return ""


def _fiscal_year(month: str, day: int, year: int) -> int:
    """A 52/53-week year that ends in the first days of January belongs to the year before."""
    return year - 1 if month.lower().startswith("jan") and day <= 7 else year
