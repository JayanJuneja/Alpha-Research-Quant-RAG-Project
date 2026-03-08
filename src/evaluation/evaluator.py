"""
RAG Evaluation Pipeline using RAGAS and custom financial metrics.

Having quantitative evaluation is the #1 differentiator for portfolio projects.
"My system achieves 89% faithfulness" > "It works pretty well"

Metrics:
- Faithfulness: Is the answer grounded in the retrieved context?
- Answer Relevancy: Does the answer address the question?
- Context Precision: Are the retrieved chunks relevant?
- Context Recall: Did we retrieve all necessary information?
- Citation Accuracy (custom): Do citations match claimed sources?
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger(__name__)


@dataclass
class EvalSample:
    """A single evaluation sample (ground truth)."""

    question: str
    ground_truth: str
    contexts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Result of evaluating a single sample."""

    question: str
    generated_answer: str
    ground_truth: str
    retrieved_contexts: list[str]

    # RAGAS metrics (0-1 scale)
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0

    # Custom metrics
    citation_accuracy: float = 0.0
    answer_completeness: float = 0.0

    @property
    def composite_score(self) -> float:
        """Weighted composite score across all metrics."""
        weights = {
            "faithfulness": 0.3,
            "answer_relevancy": 0.25,
            "context_precision": 0.25,
            "context_recall": 0.2,
        }
        return sum(
            getattr(self, metric) * weight
            for metric, weight in weights.items()
        )


@dataclass
class EvalReport:
    """Aggregated evaluation report across all samples."""

    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    num_samples: int = 0
    results: list[EvalResult] = field(default_factory=list)

    # Aggregate metrics
    avg_faithfulness: float = 0.0
    avg_answer_relevancy: float = 0.0
    avg_context_precision: float = 0.0
    avg_context_recall: float = 0.0
    avg_citation_accuracy: float = 0.0
    avg_composite: float = 0.0

    def compute_aggregates(self) -> None:
        """Compute average metrics across all results."""
        if not self.results:
            return

        n = len(self.results)
        self.num_samples = n
        self.avg_faithfulness = sum(r.faithfulness for r in self.results) / n
        self.avg_answer_relevancy = sum(r.answer_relevancy for r in self.results) / n
        self.avg_context_precision = sum(r.context_precision for r in self.results) / n
        self.avg_context_recall = sum(r.context_recall for r in self.results) / n
        self.avg_citation_accuracy = sum(r.citation_accuracy for r in self.results) / n
        self.avg_composite = sum(r.composite_score for r in self.results) / n

    def to_dict(self) -> dict[str, Any]:
        """Convert report to dictionary for JSON serialization."""
        return {
            "timestamp": self.timestamp,
            "num_samples": self.num_samples,
            "aggregate_metrics": {
                "faithfulness": round(self.avg_faithfulness, 4),
                "answer_relevancy": round(self.avg_answer_relevancy, 4),
                "context_precision": round(self.avg_context_precision, 4),
                "context_recall": round(self.avg_context_recall, 4),
                "citation_accuracy": round(self.avg_citation_accuracy, 4),
                "composite_score": round(self.avg_composite, 4),
            },
            "per_sample_results": [
                {
                    "question": r.question,
                    "faithfulness": round(r.faithfulness, 4),
                    "answer_relevancy": round(r.answer_relevancy, 4),
                    "context_precision": round(r.context_precision, 4),
                    "context_recall": round(r.context_recall, 4),
                    "composite": round(r.composite_score, 4),
                }
                for r in self.results
            ],
        }

    def save(self, path: Path) -> None:
        """Save report to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved evaluation report to {path}")


class RAGEvaluator:
    """
    RAG evaluation engine using RAGAS framework.

    Evaluates the entire pipeline: retrieval quality + generation quality.
    """

    def __init__(self):
        self._ragas_available = self._check_ragas()

    def _check_ragas(self) -> bool:
        """Check if RAGAS is available."""
        try:
            import ragas
            return True
        except ImportError:
            logger.warning("RAGAS not installed. Using fallback metrics.")
            return False

    def evaluate(
        self,
        samples: list[EvalSample],
        rag_pipeline,
    ) -> EvalReport:
        """
        Run evaluation on a set of samples.

        Args:
            samples: List of EvalSample with ground truth.
            rag_pipeline: The RAG pipeline to evaluate (must have .query() method).

        Returns:
            EvalReport with per-sample and aggregate metrics.
        """
        report = EvalReport()

        for i, sample in enumerate(samples):
            logger.info(f"Evaluating sample {i + 1}/{len(samples)}: {sample.question[:50]}...")

            try:
                # Run the RAG pipeline
                response = rag_pipeline.query(sample.question)

                # Compute metrics
                result = self._evaluate_single(
                    question=sample.question,
                    generated_answer=response.answer,
                    ground_truth=sample.ground_truth,
                    retrieved_contexts=[r.chunk.content for r in response.retrieval_results],
                )
                report.results.append(result)

            except Exception as e:
                logger.error(f"Evaluation failed for sample {i + 1}: {e}")
                report.results.append(
                    EvalResult(
                        question=sample.question,
                        generated_answer="[ERROR]",
                        ground_truth=sample.ground_truth,
                        retrieved_contexts=[],
                    )
                )

        report.compute_aggregates()
        logger.info(
            f"Evaluation complete: {report.num_samples} samples, "
            f"composite={report.avg_composite:.4f}"
        )

        return report

    def _evaluate_single(
        self,
        question: str,
        generated_answer: str,
        ground_truth: str,
        retrieved_contexts: list[str],
    ) -> EvalResult:
        """Evaluate a single question-answer pair."""
        if self._ragas_available:
            return self._evaluate_with_ragas(
                question, generated_answer, ground_truth, retrieved_contexts
            )
        return self._evaluate_fallback(
            question, generated_answer, ground_truth, retrieved_contexts
        )

    def _evaluate_with_ragas(
        self,
        question: str,
        generated_answer: str,
        ground_truth: str,
        retrieved_contexts: list[str],
    ) -> EvalResult:
        """Evaluate using RAGAS metrics."""
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        dataset = Dataset.from_dict({
            "question": [question],
            "answer": [generated_answer],
            "ground_truth": [ground_truth],
            "contexts": [retrieved_contexts],
        })

        try:
            result = evaluate(
                dataset,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            )

            return EvalResult(
                question=question,
                generated_answer=generated_answer,
                ground_truth=ground_truth,
                retrieved_contexts=retrieved_contexts,
                faithfulness=result["faithfulness"],
                answer_relevancy=result["answer_relevancy"],
                context_precision=result["context_precision"],
                context_recall=result["context_recall"],
                citation_accuracy=self._compute_citation_accuracy(
                    generated_answer, retrieved_contexts
                ),
            )
        except Exception as e:
            logger.warning(f"RAGAS evaluation failed: {e}. Using fallback.")
            return self._evaluate_fallback(
                question, generated_answer, ground_truth, retrieved_contexts
            )

    def _evaluate_fallback(
        self,
        question: str,
        generated_answer: str,
        ground_truth: str,
        retrieved_contexts: list[str],
    ) -> EvalResult:
        """Fallback evaluation using simple heuristic metrics."""
        # Simple overlap-based metrics as fallback
        answer_words = set(generated_answer.lower().split())
        truth_words = set(ground_truth.lower().split())
        context_words = set(" ".join(retrieved_contexts).lower().split())

        # Faithfulness: how much of the answer comes from context
        if answer_words:
            faithfulness = len(answer_words & context_words) / len(answer_words)
        else:
            faithfulness = 0.0

        # Answer relevancy: overlap between answer and ground truth
        if truth_words:
            relevancy = len(answer_words & truth_words) / len(truth_words)
        else:
            relevancy = 0.0

        # Context precision: overlap between context and ground truth
        if context_words:
            precision = len(context_words & truth_words) / len(context_words)
        else:
            precision = 0.0

        # Context recall: how much of the truth is in context
        if truth_words:
            recall = len(truth_words & context_words) / len(truth_words)
        else:
            recall = 0.0

        return EvalResult(
            question=question,
            generated_answer=generated_answer,
            ground_truth=ground_truth,
            retrieved_contexts=retrieved_contexts,
            faithfulness=min(faithfulness, 1.0),
            answer_relevancy=min(relevancy, 1.0),
            context_precision=min(precision, 1.0),
            context_recall=min(recall, 1.0),
            citation_accuracy=self._compute_citation_accuracy(
                generated_answer, retrieved_contexts
            ),
        )

    def _compute_citation_accuracy(
        self, answer: str, contexts: list[str]
    ) -> float:
        """Custom metric: Are cited claims actually in the context?"""
        import re

        citations = re.findall(r"\[Source[:\s]+([^\]]+)\]", answer)
        if not citations:
            return 1.0  # No citations to be wrong about

        context_text = " ".join(contexts).lower()
        accurate = sum(
            1 for cite in citations
            if any(word in context_text for word in cite.lower().split()[:3])
        )

        return accurate / len(citations) if citations else 0.0


def load_eval_dataset(path: str | Path | None = None) -> list[EvalSample]:
    """Load evaluation dataset from JSON file."""
    if path is None:
        path = settings.paths.eval_datasets / "finance_qa_golden.json"

    path = Path(path)
    if not path.exists():
        logger.warning(f"Eval dataset not found: {path}")
        return []

    with open(path) as f:
        data = json.load(f)

    samples = [
        EvalSample(
            question=item["question"],
            ground_truth=item["ground_truth"],
            contexts=item.get("contexts", []),
            metadata=item.get("metadata", {}),
        )
        for item in data
    ]

    logger.info(f"Loaded {len(samples)} evaluation samples from {path}")
    return samples
