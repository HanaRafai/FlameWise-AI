"""Evaluate V2 retrieval with source-level relevance labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from retrieval_v2 import V2SemanticRetriever


SCRIPT_DIR = Path(__file__).resolve().parent
EVALUATION_PATH = SCRIPT_DIR / "retrieval_evaluation.json"


def load_evaluation_set(path: str | Path = EVALUATION_PATH) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(
    retriever: V2SemanticRetriever,
    questions: list[dict[str, Any]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute source-level Recall@k and MRR.

    A result is relevant when its source is one of the inspected expected
    sources for that question. MRR uses the rank of the first such result.
    """
    rows = []
    reciprocal_ranks = []
    hits = 0

    for item in questions:
        expected = set(item["expected_sources"])
        results = retriever.search(item["question"], top_k=top_k)
        matching_rank = next(
            (
                rank
                for rank, result in enumerate(results, start=1)
                if result.source in expected
            ),
            None,
        )
        hit = matching_rank is not None
        hits += int(hit)
        reciprocal_ranks.append(1 / matching_rank if matching_rank else 0.0)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_sources": item["expected_sources"],
                "top_results": [result.to_dict() for result in results],
                "first_relevant_rank": matching_rank,
                "reciprocal_rank": round(reciprocal_ranks[-1], 4),
                "hit_at_k": hit,
            }
        )

    count = len(questions)
    return {
        "question_count": count,
        "k": top_k,
        "recall_at_k": hits / count if count else 0.0,
        "mrr": sum(reciprocal_ranks) / count if count else 0.0,
        "results": rows,
    }


def main() -> None:
    questions = load_evaluation_set()
    report = evaluate(V2SemanticRetriever(), questions, top_k=5)
    print(f"Evaluation questions: {report['question_count']}")
    print(f"Recall@{report['k']}: {report['recall_at_k']:.4f}")
    print(f"MRR: {report['mrr']:.4f}")
    print("\nPer-question results:")
    for row in report["results"]:
        print(
            f"- {row['id']}: hit={row['hit_at_k']}, "
            f"first_relevant_rank={row['first_relevant_rank']}"
        )


if __name__ == "__main__":
    main()
