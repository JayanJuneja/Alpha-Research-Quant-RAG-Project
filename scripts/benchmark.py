"""
Performance benchmarking for AlphaResearch pipeline components.

Measures latency and throughput for:
- Document ingestion
- Embedding generation
- Retrieval (dense, sparse, hybrid)
- End-to-end query

Usage: python scripts/benchmark.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def benchmark_ingestion(file_paths: list[str]) -> dict:
    """Benchmark document ingestion pipeline."""
    from src.ingestion.pipeline import IngestionPipeline

    pipeline = IngestionPipeline()
    results = {"files": [], "total_time": 0, "total_chunks": 0}

    for fp in file_paths:
        start = time.perf_counter()
        result = pipeline.ingest(fp)
        elapsed = time.perf_counter() - start

        results["files"].append({
            "file": Path(fp).name,
            "time_s": round(elapsed, 3),
            "chunks": result.chunk_count,
            "words": result.document.word_count,
        })
        results["total_time"] += elapsed
        results["total_chunks"] += result.chunk_count

    return results


def benchmark_retrieval(pipeline, queries: list[str]) -> dict:
    """Benchmark retrieval methods."""
    results = {"dense": [], "sparse": [], "hybrid": []}

    for query in queries:
        # Dense only
        start = time.perf_counter()
        pipeline.retriever.dense_only(query, top_k=5)
        results["dense"].append(time.perf_counter() - start)

        # Sparse only
        start = time.perf_counter()
        pipeline.retriever.sparse_only(query, top_k=5)
        results["sparse"].append(time.perf_counter() - start)

        # Full hybrid
        start = time.perf_counter()
        pipeline.retriever.retrieve(query, use_reranker=False)
        results["hybrid"].append(time.perf_counter() - start)

    for method in results:
        times = results[method]
        results[method] = {
            "avg_ms": round(sum(times) / len(times) * 1000, 1),
            "p50_ms": round(sorted(times)[len(times) // 2] * 1000, 1),
            "p99_ms": round(sorted(times)[int(len(times) * 0.99)] * 1000, 1),
        }

    return results


def main():
    print("=" * 60)
    print("AlphaResearch Performance Benchmark")
    print("=" * 60)

    sample_queries = [
        "What was Apple's total revenue?",
        "Compare gross margins across companies",
        "What are the key risk factors?",
        "How did cloud revenue perform?",
        "What was the diluted EPS?",
    ]

    print(f"\n📊 Sample queries: {len(sample_queries)}")
    print("Run with actual documents for meaningful benchmarks.")
    print("\nUsage:")
    print("  from scripts.benchmark import benchmark_retrieval")
    print("  results = benchmark_retrieval(pipeline, queries)")


if __name__ == "__main__":
    main()
