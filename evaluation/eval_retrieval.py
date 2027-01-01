"""
Level 1: Retrieval evaluation — no LLM calls, measures retriever quality.
Metrics: precision@k (how many retrieved docs are relevant),
         source_hit_rate (did the expected document appear in results).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import json
from retriever import get_retriever
from eval_dataset import EVAL_DATASET
from keywords import count_keyword_hits


def evaluate_retrieval(k: int = 4) -> dict:
    retriever = get_retriever()
    results = []

    for entry in EVAL_DATASET:
        question = entry["question"]
        expected_keywords = entry["expected_keywords"]
        expected_source = entry["expected_source"]

        chunks = retriever.invoke(question)[:k]
        combined_text = " ".join(c.page_content for c in chunks).lower()
        sources = [
            c.metadata.get("source", "").split("/")[-1].split("\\")[-1]
            for c in chunks
        ]

        # Keyword hit: how many expected keywords appear in retrieved text
        keyword_hits = count_keyword_hits(expected_keywords, combined_text)
        keyword_precision = keyword_hits / len(expected_keywords)

        # Source hit: did the expected document appear in retrieved chunks
        source_hit = (
            expected_source is None or
            any(expected_source in s for s in sources)
        )

        result = {
            "question": question,
            "keyword_precision": round(keyword_precision, 2),
            "source_hit": source_hit,
            "retrieved_sources": list(set(sources)),
        }
        results.append(result)
        print(f"Q: {question[:60]}...")
        print(f"   keyword_precision={keyword_precision:.2f} | source_hit={source_hit}")

    # Aggregate metrics
    avg_keyword_precision = sum(r["keyword_precision"] for r in results) / len(results)
    source_hit_rate = sum(1 for r in results if r["source_hit"]) / len(results)

    summary = {
        "k": k,
        "num_questions": len(EVAL_DATASET),
        "avg_keyword_precision": round(avg_keyword_precision, 2),
        "source_hit_rate": round(source_hit_rate, 2),
        "details": results,
    }

    # Save results to file
    output_path = os.path.join(os.path.dirname(__file__), "retrieval_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n--- Retrieval Evaluation Summary (k={k}) ---")
    print(f"Avg keyword precision : {avg_keyword_precision:.2f}")
    print(f"Source hit rate       : {source_hit_rate:.2f}")
    print(f"Results saved to      : {output_path}")

    return summary


if __name__ == "__main__":
    evaluate_retrieval(k=6)