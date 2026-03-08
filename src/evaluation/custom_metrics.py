"""
Custom evaluation metrics specific to financial RAG.

Beyond standard RAGAS metrics, these test domain-specific accuracy:
- Metric extraction correctness
- Numerical precision in financial claims
- Citation completeness for quantitative statements
"""

import re
from dataclasses import dataclass


@dataclass
class FinancialAccuracyResult:
    """Result of financial accuracy evaluation."""

    numerical_accuracy: float = 0.0    # Are numbers in the answer correct?
    unit_accuracy: float = 0.0         # Are units (%, $, ratio) correct?
    period_accuracy: float = 0.0       # Are fiscal periods correct?
    citation_completeness: float = 0.0 # Are all numerical claims cited?
    overall: float = 0.0


def evaluate_numerical_accuracy(
    generated_answer: str,
    ground_truth: str,
) -> float:
    """
    Check if numerical values in the generated answer match ground truth.

    Extracts all numbers from both texts and computes overlap.
    Allows for small rounding differences (within 1%).
    """
    gen_numbers = _extract_numbers(generated_answer)
    truth_numbers = _extract_numbers(ground_truth)

    if not truth_numbers:
        return 1.0  # No numbers to verify

    matched = 0
    for truth_num in truth_numbers:
        for gen_num in gen_numbers:
            if _numbers_match(gen_num, truth_num, tolerance=0.01):
                matched += 1
                break

    return matched / len(truth_numbers)


def evaluate_citation_completeness(
    answer: str,
    num_source_chunks: int,
) -> float:
    """
    Check if quantitative claims in the answer are cited.

    Every sentence with a number should have a citation reference.
    """
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    numerical_sentences = [
        s for s in sentences
        if re.search(r"\$[\d,.]+|[\d]+\.[\d]+%|[\d,]+\s+(?:billion|million)", s)
    ]

    if not numerical_sentences:
        return 1.0

    cited = sum(
        1 for s in numerical_sentences
        if re.search(r"\[(?:Source|Ref|\d)", s)
    )

    return cited / len(numerical_sentences)


def evaluate_financial_accuracy(
    generated_answer: str,
    ground_truth: str,
    num_source_chunks: int = 0,
) -> FinancialAccuracyResult:
    """Full financial accuracy evaluation."""
    num_acc = evaluate_numerical_accuracy(generated_answer, ground_truth)
    cite_comp = evaluate_citation_completeness(generated_answer, num_source_chunks)

    # Unit accuracy: check if $ and % are used correctly
    gen_has_dollar = "$" in generated_answer
    truth_has_dollar = "$" in ground_truth
    gen_has_pct = "%" in generated_answer
    truth_has_pct = "%" in ground_truth

    unit_checks = []
    if truth_has_dollar:
        unit_checks.append(1.0 if gen_has_dollar else 0.0)
    if truth_has_pct:
        unit_checks.append(1.0 if gen_has_pct else 0.0)
    unit_acc = sum(unit_checks) / len(unit_checks) if unit_checks else 1.0

    # Period accuracy: check if fiscal periods are mentioned correctly
    truth_periods = re.findall(r"(?:FY|Q[1-4]|fiscal year)\s*\d{4}", ground_truth, re.IGNORECASE)
    if truth_periods:
        gen_periods = re.findall(r"(?:FY|Q[1-4]|fiscal year)\s*\d{4}", generated_answer, re.IGNORECASE)
        period_acc = len(set(gen_periods) & set(truth_periods)) / len(set(truth_periods))
    else:
        period_acc = 1.0

    overall = (num_acc * 0.4 + unit_acc * 0.2 + period_acc * 0.2 + cite_comp * 0.2)

    return FinancialAccuracyResult(
        numerical_accuracy=num_acc,
        unit_accuracy=unit_acc,
        period_accuracy=period_acc,
        citation_completeness=cite_comp,
        overall=overall,
    )


def _extract_numbers(text: str) -> list[float]:
    """Extract all numerical values from text."""
    # Match currency, percentages, and plain numbers
    patterns = [
        r"\$([\d,]+(?:\.\d+)?)\s*(?:billion|B)",    # $X billion
        r"\$([\d,]+(?:\.\d+)?)\s*(?:million|M)",     # $X million
        r"\$([\d,]+(?:\.\d+)?)",                      # $X
        r"([\d,]+(?:\.\d+)?)\s*%",                    # X%
        r"([\d]+\.\d{2})\b",                          # X.XX (EPS-like)
    ]

    numbers = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            try:
                num = float(match.group(1).replace(",", ""))
                numbers.append(num)
            except (ValueError, IndexError):
                continue

    return numbers


def _numbers_match(a: float, b: float, tolerance: float = 0.01) -> bool:
    """Check if two numbers match within tolerance."""
    if b == 0:
        return a == 0
    return abs(a - b) / abs(b) <= tolerance
