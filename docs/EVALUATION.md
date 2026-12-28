# Evaluation Methodology

## Overview

AlphaResearch includes a quantitative evaluation framework that measures both retrieval quality and generation accuracy. This is the key differentiator — most RAG projects claim to work but provide no proof.

## Metrics

### RAGAS Framework Metrics

| Metric | Range | What It Measures |
|--------|-------|-----------------|
| **Faithfulness** | 0-1 | Is every claim in the answer supported by retrieved context? |
| **Answer Relevancy** | 0-1 | Does the answer address the actual question? |
| **Context Precision** | 0-1 | Are the retrieved chunks relevant to the query? |
| **Context Recall** | 0-1 | Is all necessary information present in retrieved context? |

### Custom Financial Metrics

| Metric | Range | What It Measures |
|--------|-------|-----------------|
| **Numerical Accuracy** | 0-1 | Are financial numbers correct (within 1% tolerance)? |
| **Unit Accuracy** | 0-1 | Are currency ($) and percentage (%) symbols correct? |
| **Period Accuracy** | 0-1 | Are fiscal periods (FY2024, Q3) mentioned correctly? |
| **Citation Completeness** | 0-1 | Are quantitative claims properly cited? |

### Composite Score

Weighted average: Faithfulness (30%) + Relevancy (25%) + Precision (25%) + Recall (20%)

## Golden Dataset

The evaluation dataset (`data/eval_datasets/finance_qa_golden.json`) contains 12+ curated Q&A pairs across categories:

- **Factual**: Specific numbers and facts from filings
- **Metric**: Financial ratios and derived metrics
- **Comparison**: Cross-document or cross-period analysis
- **Qualitative**: Risk factors, strategy questions
- **Temporal**: Fiscal period-specific queries

## Running Evaluation

```bash
# Full evaluation
make eval

# With specific dataset
python -m src.evaluation.eval_runner --dataset path/to/dataset.json

# Without reranker (for comparison)
python -m src.evaluation.eval_runner --no-reranker
```

## Retrieval Benchmark

`scripts/retrieval_benchmark.py` scores search on FinanceBench without calling an LLM. A result counts as right when it comes from a page the FinanceBench annotators marked as holding the answer.

| Top 5, 100 held-out questions | Version | Right page found | Precision@5 | MRR |
|---|---|---|---|---|
| Vector only | before | 16% | 0.036 | 0.079 |
| Keyword only | before | 6% | 0.012 | 0.052 |
| Full pipeline | before | 17% | 0.040 | 0.097 |
| Vector only | after | 15% | 0.036 | 0.078 |
| Keyword only | after | 17% | 0.044 | 0.119 |
| **Full pipeline** | after | **64%** | **0.178** | **0.581** |

"Before" is commit `99b70d1`. Most questions have a single right page, so Precision@5 cannot go much above 0.2.

What changed, found on the 50 tuning questions:

1. PDF filings had no company, form type or period attached, so search returned the right kind of page from the wrong company. These are now read from the cover page, and search is limited to the company and year the question names.
2. Balance sheets, income and cash flow statements were cut into small pieces and rarely ranked. They are now kept whole, and a question about a figure or ratio gets the statement it is computed from first.
3. Keyword search treated "revenue?" and "revenue" as different words.
4. Chunks grew from 512 to 1,000 characters.

Limits: 100 questions is a small sample, many of them ask for figures from the main statements, and some question wordings appear in both splits (for other companies). Documents indexed before this change need to be ingested again.

## Extending the Evaluation

1. Add new Q&A pairs to the golden dataset JSON
2. Use `scripts/build_eval_dataset.py` to auto-generate questions from new documents
3. Manually verify and fill in ground truth answers
4. Run `make eval` to regenerate metrics
