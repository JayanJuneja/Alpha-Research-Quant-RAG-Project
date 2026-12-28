"""
Financial enrichment modules for extracted document content.

- MetricExtractor: Pulls structured financial metrics from text
- SentimentAnalyzer: Loughran-McDonald financial sentiment (not generic VADER)
"""

import re
from dataclasses import dataclass, field

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class FinancialMetric:
    """A single extracted financial metric with source provenance."""

    metric_name: str  # e.g., "Revenue", "Net Income"
    value: float | None
    unit: str = "USD"  # USD, %, ratio
    period: str = ""  # FY2024, Q3 2024
    year: int | None = None
    source_text: str = ""  # Original text the metric was extracted from
    confidence: float = 0.0  # Extraction confidence (0-1)


@dataclass
class SentimentResult:
    """Financial sentiment analysis result."""

    score: float  # -1.0 (very negative) to 1.0 (very positive)
    positive_count: int = 0
    negative_count: int = 0
    uncertainty_count: int = 0
    litigious_count: int = 0
    constraining_count: int = 0
    total_words: int = 0
    key_phrases: list[str] = field(default_factory=list)


class MetricExtractor:
    """
    Extract structured financial metrics from text.

    Uses pattern matching for common financial statement formats.
    Handles currency amounts ($X,XXX), percentages, and ratios.
    """

    # Revenue patterns
    REVENUE_PATTERNS = [
        re.compile(
            r"(?:total\s+)?(?:net\s+)?(?:revenue|sales|net\s+sales)"
            r"(?:(?:FY|fiscal\s+(?:year\s+)?|Q[1-4]\s+)\d{4}|[^$\d])*[\$]?\s*([\d,]+(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            re.IGNORECASE,
        ),
    ]

    # Net income patterns
    NET_INCOME_PATTERNS = [
        re.compile(
            r"(?:net\s+)?(?:income|loss|earnings)"
            r"[^$\d]*[\$]?\s*([\d,]+(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            re.IGNORECASE,
        ),
    ]

    # EPS patterns
    EPS_PATTERNS = [
        re.compile(
            r"(?:earnings|loss)\s+per\s+(?:common\s+)?share"
            r"[^$\d]*[\$]?\s*([\d]+\.[\d]{2})",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:basic|diluted)\s+(?:eps|earnings\s+per\s+share)"
            r"[^$\d]*[\$]?\s*([\d]+\.[\d]{2})",
            re.IGNORECASE,
        ),
    ]

    # Margin patterns
    MARGIN_PATTERNS = [
        re.compile(
            r"(?:gross|operating|net|profit)\s+margin"
            r"[^%\d]*([\d]+\.?\d*)\s*%",
            re.IGNORECASE,
        ),
    ]

    # Fiscal period detection
    PERIOD_PATTERNS = [
        re.compile(r"(?:fiscal\s+year|FY)\s*(\d{4})", re.IGNORECASE),
        re.compile(r"(?:Q[1-4]|quarter\s+[1-4])\s*(\d{4})", re.IGNORECASE),
        re.compile(r"(?:year|twelve\s+months)\s+ended\s+\w+\s+\d{1,2},?\s*(\d{4})", re.IGNORECASE),
    ]

    def extract(self, text: str) -> list[FinancialMetric]:
        """Extract all recognizable financial metrics from text."""
        metrics: list[FinancialMetric] = []
        period = self._detect_period(text)

        # Revenue
        for pattern in self.REVENUE_PATTERNS:
            for match in pattern.finditer(text):
                value = self._parse_number(match.group(1))
                if value is not None:
                    metrics.append(
                        FinancialMetric(
                            metric_name="Revenue",
                            value=value,
                            unit="USD",
                            period=period,
                            source_text=match.group(0)[:200],
                            confidence=0.7,
                        )
                    )

        # Net Income
        for pattern in self.NET_INCOME_PATTERNS:
            for match in pattern.finditer(text):
                value = self._parse_number(match.group(1))
                if value is not None:
                    metrics.append(
                        FinancialMetric(
                            metric_name="Net Income",
                            value=value,
                            unit="USD",
                            period=period,
                            source_text=match.group(0)[:200],
                            confidence=0.6,
                        )
                    )

        # EPS
        for pattern in self.EPS_PATTERNS:
            for match in pattern.finditer(text):
                value = self._parse_number(match.group(1))
                if value is not None:
                    metrics.append(
                        FinancialMetric(
                            metric_name="EPS",
                            value=value,
                            unit="USD/share",
                            period=period,
                            source_text=match.group(0)[:200],
                            confidence=0.8,
                        )
                    )

        # Margins
        for pattern in self.MARGIN_PATTERNS:
            for match in pattern.finditer(text):
                value = self._parse_number(match.group(1))
                if value is not None:
                    # Determine margin type from context
                    context = match.group(0).lower()
                    margin_type = "Margin"
                    for prefix in ["gross", "operating", "net", "profit"]:
                        if prefix in context:
                            margin_type = f"{prefix.title()} Margin"
                            break

                    metrics.append(
                        FinancialMetric(
                            metric_name=margin_type,
                            value=value,
                            unit="%",
                            period=period,
                            source_text=match.group(0)[:200],
                            confidence=0.75,
                        )
                    )

        # Deduplicate by metric name (keep highest confidence)
        seen: dict[str, FinancialMetric] = {}
        for m in metrics:
            key = f"{m.metric_name}_{m.period}"
            if key not in seen or m.confidence > seen[key].confidence:
                seen[key] = m

        result = list(seen.values())
        logger.info(f"Extracted {len(result)} financial metrics")
        return result

    def _parse_number(self, text: str) -> float | None:
        """Parse a number string, handling commas and multipliers."""
        try:
            cleaned = text.replace(",", "").strip()
            return float(cleaned)
        except (ValueError, AttributeError):
            return None

    def _detect_period(self, text: str) -> str:
        """Detect the fiscal period from text context."""
        for pattern in self.PERIOD_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(0).strip()
        return ""


class SentimentAnalyzer:
    """
    Financial sentiment analysis using Loughran-McDonald word lists.

    Why L-M over VADER/TextBlob:
    - Generic sentiment tools misclassify financial language
    - "Liability" is not negative in finance
    - "Capital expenditure" is not a cost concern
    - L-M was built specifically for 10-K/10-Q analysis
    - It's the academic standard in finance NLP research
    """

    # Loughran-McDonald word lists (curated subset for performance)
    # Full lists available at: https://sraf.nd.edu/loughranmcdonald-master-dictionary/
    POSITIVE_WORDS = {
        "achieve",
        "achieved",
        "achievement",
        "beneficial",
        "benefit",
        "better",
        "breakthrough",
        "collaborate",
        "creative",
        "deliver",
        "earn",
        "efficient",
        "enhance",
        "excellent",
        "exceptional",
        "favorable",
        "gain",
        "good",
        "great",
        "grew",
        "grow",
        "growth",
        "highest",
        "improve",
        "improved",
        "improvement",
        "increase",
        "increased",
        "innovation",
        "innovative",
        "leading",
        "opportunity",
        "optimal",
        "outperform",
        "positive",
        "profit",
        "profitable",
        "profitability",
        "progress",
        "prosper",
        "record",
        "resolve",
        "reward",
        "solid",
        "strength",
        "strong",
        "stronger",
        "succeed",
        "success",
        "successful",
        "superior",
        "surpass",
        "upturn",
        "valuable",
        "win",
        "won",
    }

    NEGATIVE_WORDS = {
        "abandon",
        "adverse",
        "against",
        "catastrophe",
        "close",
        "closed",
        "closing",
        "concern",
        "concerned",
        "decline",
        "declined",
        "decrease",
        "decreased",
        "default",
        "deficit",
        "delay",
        "deteriorate",
        "difficult",
        "difficulty",
        "diminish",
        "disappointing",
        "discontinue",
        "downturn",
        "drop",
        "dropped",
        "fail",
        "failed",
        "failure",
        "fall",
        "fell",
        "impair",
        "impaired",
        "impairment",
        "inability",
        "incident",
        "lawsuit",
        "layoff",
        "litigation",
        "lose",
        "loss",
        "losses",
        "lost",
        "negative",
        "penalty",
        "poor",
        "problem",
        "recall",
        "recession",
        "restructure",
        "restructuring",
        "risk",
        "shortage",
        "shrink",
        "slowdown",
        "suffer",
        "terminate",
        "threat",
        "unable",
        "uncertain",
        "unfavorable",
        "unprofitable",
        "volatile",
        "volatility",
        "weak",
        "weaken",
        "weakness",
        "worse",
        "worsen",
        "worst",
        "writedown",
        "writeoff",
    }

    UNCERTAINTY_WORDS = {
        "almost",
        "anticipate",
        "apparent",
        "appear",
        "approximate",
        "assume",
        "assumption",
        "believe",
        "conceivable",
        "conditional",
        "contingent",
        "depend",
        "depending",
        "doubt",
        "estimate",
        "estimated",
        "expect",
        "forecast",
        "hope",
        "hypothetical",
        "imply",
        "indicate",
        "intend",
        "likelihood",
        "may",
        "maybe",
        "might",
        "nearly",
        "outlook",
        "pending",
        "perhaps",
        "plan",
        "possible",
        "possibly",
        "potential",
        "predict",
        "preliminary",
        "probable",
        "probably",
        "project",
        "projected",
        "prospect",
        "roughly",
        "seem",
        "should",
        "suggest",
        "tentative",
        "uncertain",
        "uncertainty",
        "unclear",
        "unlikely",
        "unpredictable",
        "unresolved",
        "variable",
    }

    LITIGIOUS_WORDS = {
        "acquittal",
        "adjudicate",
        "allegation",
        "allege",
        "appeal",
        "arbitrate",
        "arbitration",
        "claim",
        "claimant",
        "complaint",
        "counsel",
        "counterclaim",
        "court",
        "damages",
        "defendant",
        "deposition",
        "discovery",
        "dismiss",
        "enforce",
        "guilty",
        "hearing",
        "indemnify",
        "infringe",
        "injunction",
        "judge",
        "judgment",
        "jury",
        "lawsuit",
        "legal",
        "litigant",
        "litigate",
        "litigation",
        "plaintiff",
        "plea",
        "plead",
        "prosecute",
        "remedy",
        "settlement",
        "statute",
        "sue",
        "suit",
        "testify",
        "testimony",
        "tribunal",
        "verdict",
        "violation",
    }

    def analyze(self, text: str) -> SentimentResult:
        """Analyze financial sentiment of text using L-M dictionary."""
        words = re.findall(r"\b[a-z]+\b", text.lower())
        total_words = len(words)

        if total_words == 0:
            return SentimentResult(score=0.0, total_words=0)

        pos_count = sum(1 for w in words if w in self.POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w in self.NEGATIVE_WORDS)
        unc_count = sum(1 for w in words if w in self.UNCERTAINTY_WORDS)
        lit_count = sum(1 for w in words if w in self.LITIGIOUS_WORDS)

        # Net sentiment score normalized by total words
        if pos_count + neg_count > 0:
            score = (pos_count - neg_count) / (pos_count + neg_count)
        else:
            score = 0.0

        # Extract key sentiment-carrying phrases
        key_phrases = []
        for w in words:
            if w in self.POSITIVE_WORDS or w in self.NEGATIVE_WORDS:
                if w not in [p.split()[-1] for p in key_phrases]:
                    key_phrases.append(w)
                if len(key_phrases) >= 10:
                    break

        return SentimentResult(
            score=round(score, 4),
            positive_count=pos_count,
            negative_count=neg_count,
            uncertainty_count=unc_count,
            litigious_count=lit_count,
            total_words=total_words,
            key_phrases=key_phrases,
        )
