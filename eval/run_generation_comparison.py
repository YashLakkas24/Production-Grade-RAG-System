import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.generation import generate_answer
from app.retrieval import (
    retrieve_chunks,
    expand_forward_neighbors,
    merge_chunks_by_offsets,
)
from eval.run_retrieval_eval import load_questions_for_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/runs/generation_comparison_dev_v1.17.json"),
    )
    args = parser.parse_args()

    questions, metadata = load_questions_for_split("dev")

    primary_questions = [
        q
        for q in questions
        if q.get("answerable") is True
        and q.get("evidence_mode", "all") in {"all", "complete_any_one_evidence_group"}
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "dev",
        "metadata": metadata,
        "seed_count": 3,
        "neighbor_strategy": "forward_only",
        "results": [],
    }

    for index, question in enumerate(primary_questions, start=1):
        qid = question["question_id"]
        query = question["question"]

        print(f"\n[{index}/{len(primary_questions)}] {qid}")

        # Baseline: original top-3 semantic retrieval.
        seed_chunks = retrieve_chunks(query, k=3)
        baseline_context = merge_chunks_by_offsets(seed_chunks)

        # Experiment: same seeds plus immediate forward neighbors.
        expanded_context = expand_forward_neighbors(seed_chunks)

        print("Generating baseline answer...")
        baseline_answer = generate_answer(query, baseline_context)

        print("Generating expanded answer...")
        expanded_answer = generate_answer(query, expanded_context)

        result = {
            "question_id": qid,
            "question": query,
            "expected_answer": question.get("expected_answer"),
            "baseline": {
                "answer": baseline_answer,
                "unique_context_characters": sum(
                    len(c["text"]) for c in baseline_context
                ),
                "sources": [
                    {
                        "source": c["source"],
                        "pages": c["page_numbers"],
                        "chunk_ids": c.get("chunk_ids", [c.get("id")]),
                    }
                    for c in baseline_context
                ],
            },
            "expanded": {
                "answer": expanded_answer,
                "unique_context_characters": sum(
                    len(c["text"]) for c in expanded_context
                ),
                "sources": [
                    {
                        "source": c["source"],
                        "pages": c["page_numbers"],
                        "chunk_ids": c.get("chunk_ids", [c.get("id")]),
                    }
                    for c in expanded_context
                ],
            },
        }

        report["results"].append(result)

        # Save after every question so completed results are preserved.
        output_path = args.output
        if not output_path.is_absolute():
            output_path = ROOT_DIR / output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)
            file.write("\n")

    print(f"\nComparison saved: {output_path}")


if __name__ == "__main__":
    main()
