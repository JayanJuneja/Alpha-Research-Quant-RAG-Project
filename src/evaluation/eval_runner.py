"""
Batch evaluation runner for the AlphaResearch pipeline.

Usage:
    python -m src.evaluation.eval_runner --output data/eval_datasets/results.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config.logging_config import get_logger
from src.evaluation.evaluator import EvalReport, EvalSample, RAGEvaluator, load_eval_dataset

logger = get_logger(__name__)


def run_evaluation(
    dataset_path: str | None = None,
    output_path: str | None = None,
    pipeline_kwargs: dict | None = None,
) -> EvalReport:
    """
    Run full evaluation pipeline.

    Args:
        dataset_path: Path to evaluation dataset JSON.
        output_path: Path to save results JSON.
        pipeline_kwargs: Keyword arguments for pipeline initialization.

    Returns:
        EvalReport with all metrics.
    """
    from src.pipeline import AlphaResearchPipeline

    logger.info("Starting evaluation run")
    start_time = time.time()

    # Load eval dataset
    samples = load_eval_dataset(dataset_path)
    if not samples:
        logger.error("No evaluation samples found")
        return EvalReport()

    logger.info(f"Loaded {len(samples)} evaluation samples")

    # Initialize pipeline
    kwargs = pipeline_kwargs or {}
    pipeline = AlphaResearchPipeline(**kwargs)

    if not pipeline.is_ready:
        logger.error("Pipeline has no documents loaded. Ingest documents first.")
        return EvalReport()

    # Run evaluation
    evaluator = RAGEvaluator()
    report = evaluator.evaluate(samples, pipeline)

    # Save results
    if output_path:
        output = Path(output_path)
        report.save(output)
        logger.info(f"Results saved to {output}")

    elapsed = time.time() - start_time
    logger.info(
        f"Evaluation complete in {elapsed:.1f}s: "
        f"faithfulness={report.avg_faithfulness:.3f}, "
        f"relevancy={report.avg_answer_relevancy:.3f}, "
        f"precision={report.avg_context_precision:.3f}, "
        f"composite={report.avg_composite:.3f}"
    )

    return report


def main():
    parser = argparse.ArgumentParser(description="Run AlphaResearch RAG evaluation")
    parser.add_argument(
        "--dataset",
        default="data/eval_datasets/finance_qa_golden.json",
        help="Path to evaluation dataset",
    )
    parser.add_argument(
        "--output",
        default="data/eval_datasets/results.json",
        help="Path to save results",
    )
    parser.add_argument(
        "--no-reranker",
        action="store_true",
        help="Disable cross-encoder reranking",
    )

    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        pipeline_kwargs={"enable_reranker": not args.no_reranker},
    )

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Samples:            {report.num_samples}")
    print(f"  Faithfulness:       {report.avg_faithfulness:.4f}")
    print(f"  Answer Relevancy:   {report.avg_answer_relevancy:.4f}")
    print(f"  Context Precision:  {report.avg_context_precision:.4f}")
    print(f"  Context Recall:     {report.avg_context_recall:.4f}")
    print(f"  Citation Accuracy:  {report.avg_citation_accuracy:.4f}")
    print(f"  Composite Score:    {report.avg_composite:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
