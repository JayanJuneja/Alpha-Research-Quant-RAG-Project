"""
Generate evaluation Q&A pairs from ingested documents.

Uses the LLM to generate diverse questions from document content,
then creates a golden dataset for RAGAS evaluation.

Usage: python scripts/build_eval_dataset.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.prompts import EVAL_QUESTION_GENERATION
from src.generation.llm_client import get_llm_client


def generate_qa_pairs(
    chunks: list[dict],
    num_questions_per_chunk: int = 2,
    output_path: str = "data/eval_datasets/finance_qa_generated.json",
) -> None:
    """Generate Q&A pairs from document chunks using LLM."""
    llm = get_llm_client()
    all_pairs = []

    print(f"Generating Q&A pairs from {len(chunks)} chunks...\n")

    for i, chunk in enumerate(chunks):
        content = chunk.get("content", "")
        if len(content) < 100:
            continue

        prompt = EVAL_QUESTION_GENERATION.format(
            num_questions=num_questions_per_chunk,
            context=content[:2000],
        )

        try:
            response = llm.generate(
                [{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1024,
            )

            # Parse questions from response
            questions = json.loads(response)
            if isinstance(questions, list):
                for q in questions:
                    all_pairs.append({
                        "question": q,
                        "ground_truth": "",  # To be filled manually
                        "contexts": [content[:500]],
                        "metadata": {
                            "source": chunk.get("document_title", ""),
                            "type": "generated",
                            "chunk_index": i,
                        },
                    })
                    print(f"  Q: {q}")

        except Exception as e:
            print(f"  Failed chunk {i}: {e}")
            continue

    # Save
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(all_pairs, f, indent=2)

    print(f"\n✅ Generated {len(all_pairs)} Q&A pairs → {output}")
    print("⚠️  Review and fill in ground_truth answers manually for best evaluation quality.")


if __name__ == "__main__":
    print("Usage: Import and call generate_qa_pairs() with your chunks.")
    print("Or load chunks from the pipeline:")
    print("  from src.pipeline import AlphaResearchPipeline")
    print("  pipeline = AlphaResearchPipeline()")
    print("  chunks = [{'content': c.content, 'document_title': c.document_title}")
    print("            for c in pipeline.vector_store.get_all_chunks()]")
