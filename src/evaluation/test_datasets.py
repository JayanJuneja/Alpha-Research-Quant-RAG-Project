"""
Evaluation test dataset management.

Provides loaders for golden Q&A pairs and utilities
for generating new evaluation samples from ingested documents.
"""

import json
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.settings import settings
from src.evaluation.evaluator import EvalSample

logger = get_logger(__name__)

# Curated financial Q&A categories
CATEGORIES = {
    "factual": "Questions about specific numbers and facts",
    "metric": "Questions about financial metrics and ratios",
    "comparison": "Cross-document or cross-period comparisons",
    "qualitative": "Questions about risk factors, strategy, outlook",
    "temporal": "Time-based questions involving fiscal periods",
}


def load_golden_dataset(path: str | Path | None = None) -> list[EvalSample]:
    """Load the curated golden evaluation dataset."""
    if path is None:
        path = settings.paths.eval_datasets / "finance_qa_golden.json"

    path = Path(path)
    if not path.exists():
        logger.warning(f"Golden dataset not found: {path}")
        return []

    with open(path) as f:
        data = json.load(f)

    samples = [
        EvalSample(
            question=item["question"],
            ground_truth=item["ground_truth"],
            metadata=item.get("metadata", {}),
        )
        for item in data
    ]

    logger.info(f"Loaded {len(samples)} golden eval samples")
    return samples


def save_dataset(samples: list[EvalSample], path: str | Path) -> None:
    """Save evaluation samples to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = [
        {
            "question": s.question,
            "ground_truth": s.ground_truth,
            "contexts": s.contexts,
            "metadata": s.metadata,
        }
        for s in samples
    ]

    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    logger.info(f"Saved {len(samples)} eval samples to {path}")


def get_category_distribution(samples: list[EvalSample]) -> dict[str, int]:
    """Get distribution of question categories in the dataset."""
    dist: dict[str, int] = {}
    for sample in samples:
        cat = sample.metadata.get("type", "unknown")
        dist[cat] = dist.get(cat, 0) + 1
    return dist
