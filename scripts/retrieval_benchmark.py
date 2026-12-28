"""
Retrieval benchmark on FinanceBench (https://github.com/patronus-ai/financebench).

150 questions written by finance experts about 84 real 10-K, 10-Q, 8-K and
earnings filings. Each question comes with the page(s) that hold the answer, so
search can be scored without calling an LLM: did it return the right page?

All 84 filings go into one index. Questions are split by company: 50 were used
to improve the search ("dev"), 100 were kept for the final score ("test").

Usage:
    python scripts/retrieval_benchmark.py --split test
"""

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SOURCE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
DATA = ROOT / "data" / "financebench"
TOP_K = 5
METRICS = ("hit_rate", "precision", "mrr", "page_recall")


def download() -> list[dict]:
    """Fetch the questions and the filings they are about (about 160 MB)."""
    (DATA / "pdfs").mkdir(parents=True, exist_ok=True)
    questions_file = DATA / "questions.jsonl"
    if not questions_file.exists():
        urllib.request.urlretrieve(f"{SOURCE}/data/financebench_open_source.jsonl", questions_file)
    lines = questions_file.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    for name in sorted({q["doc_name"] for q in questions}):
        pdf = DATA / "pdfs" / f"{name}.pdf"
        if not pdf.exists():
            print(f"Downloading {pdf.name}")
            urllib.request.urlretrieve(f"{SOURCE}/pdfs/{pdf.name}", pdf)
    return questions


def split_questions(questions: list[dict]) -> dict[str, list[dict]]:
    """Split by company, so no company in the final score was seen while tuning."""
    companies = sorted({q["company"] for q in questions})
    random.Random(2026).shuffle(companies)
    dev: set[str] = set()
    for company in companies:
        if sum(q["company"] in dev for q in questions) >= 50:
            break
        dev.add(company)
    return {
        "dev": [q for q in questions if q["company"] in dev],
        "test": [q for q in questions if q["company"] not in dev],
        "all": questions,
    }


def build_retriever(index_name: str):
    """Index every filing with the project's own parser, chunker and embeddings."""
    from src.ingestion.pipeline import IngestionPipeline
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.vector_store import VectorStore

    store = VectorStore()
    if not store.load(index_name):
        ingestion = IngestionPipeline()
        chunks = []
        for pdf in sorted((DATA / "pdfs").glob("*.pdf")):
            chunks.extend(ingestion.ingest(pdf).chunks)
        store.add_chunks(chunks)
        store.save(index_name)
    retriever = HybridRetriever(store)
    retriever.build_index()
    return retriever


def score(results, question: dict) -> dict[str, float]:
    """Compare the pages of the top results with the pages that hold the answer."""
    gold = {(e["doc_name"], e["evidence_page_num"] + 1) for e in question["evidence"]}
    pages = [(Path(r.chunk.source_path).stem, r.chunk.page_number) for r in results[:TOP_K]]
    right = [page in gold for page in pages]
    first = right.index(True) + 1 if any(right) else 0
    return {
        "hit_rate": float(any(right)),
        "precision": sum(right) / TOP_K,
        "mrr": 1 / first if first else 0.0,
        "page_recall": len(gold & set(pages)) / len(gold),
    }


def confidence_interval(values: list[float], rounds: int = 5000) -> list[float]:
    """95% bootstrap interval for a mean."""
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds))
    return [round(means[int(rounds * 0.025)], 3), round(means[int(rounds * 0.975)], 3)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--index", default="financebench", help="name of the saved index")
    parser.add_argument("--output", type=Path, help="write the results to this JSON file")
    args = parser.parse_args()

    questions = split_questions(download())[args.split]
    retriever = build_retriever(args.index)
    methods = {
        "vector_only": lambda q: retriever.dense_only(q, top_k=TOP_K),
        "keyword_only": lambda q: retriever.sparse_only(q, top_k=TOP_K),
        "full_pipeline": lambda q: retriever.retrieve(q, rerank_top_k=TOP_K),
    }

    per_question = [
        {
            "id": q["financebench_id"],
            "company": q["company"],
            "type": q["question_type"],
            **{name: score(search(q["question"]), q) for name, search in methods.items()},
        }
        for q in questions
    ]

    report = {
        "benchmark": "FinanceBench (open-source sample)",
        "split": args.split,
        "questions": len(questions),
        "companies": len({q["company"] for q in questions}),
        "filings_in_index": len({c.document_id for c in retriever.vector_store.get_all_chunks()}),
        "chunks_in_index": retriever.vector_store.size,
        "top_k": TOP_K,
        "summary": {
            name: {
                metric: {
                    "mean": round(sum(r[name][metric] for r in per_question) / len(questions), 3),
                    "ci95": confidence_interval([r[name][metric] for r in per_question]),
                }
                for metric in METRICS
            }
            for name in methods
        },
        "per_question": per_question,
    }

    print(f"\n{len(questions)} questions, {report['filings_in_index']} filings, top {TOP_K}")
    print(f"{'':16}" + "".join(f"{m:>13}" for m in METRICS))
    for name, row in report["summary"].items():
        print(f"{name:16}" + "".join(f"{row[m]['mean']:>13.3f}" for m in METRICS))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
