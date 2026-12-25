"""Run retrieval evaluation on one fixed split of the golden dataset.

Examples (run from the repository root):
    python eval/run_retrieval_eval.py --split dev
    python eval/run_retrieval_eval.py --split held_out --final

This script evaluates baseline retrieval only. Experimental neighbor sweeps live
in eval/run_neighbor_sweep.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.vector_store import search_similar  # noqa: E402
from eval.common import (  # noqa: E402
    EMBEDDING_MODEL,
    VALID_SPLITS,
    assess_question_at_k,
    get_query_embedding,
    group_evidence,
    load_embedding_cache,
    load_questions_for_split,
)

DEFAULT_K_VALUES = (1, 3, 5, 10)


def parse_k_values(raw_value: str) -> tuple[int, ...]:
    try:
        values = tuple(sorted({int(part.strip()) for part in raw_value.split(",")}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "K values must be comma-separated positive integers, e.g. 1,3,5,10."
        ) from exc

    if not values or values[0] <= 0:
        raise argparse.ArgumentTypeError("All K values must be positive integers.")
    return values


def evaluate(
    questions: list[dict[str, Any]],
    split: str,
    metadata: dict[str, Any],
    k_values: tuple[int, ...],
) -> dict[str, Any]:
    retrieval_k = max(k_values)
    cache = load_embedding_cache()

    primary_questions = [
        q
        for q in questions
        if q.get("answerable") is True
        and q.get("evidence_mode", "all") in {"all", "complete_any_one_evidence_group"}
    ]
    ambiguous_questions = [
        q
        for q in questions
        if q.get("answerable") is True
        and q.get("evidence_mode") == "ambiguity_requires_clarification"
    ]
    unanswerable_questions = [q for q in questions if q.get("answerable") is False]

    if not primary_questions and not ambiguous_questions and not unanswerable_questions:
        raise ValueError(f"No evaluable questions found in split={split}.")

    question_reports = []
    primary_states = {}

    print(f"\nRunning {split} retrieval evaluation")
    print(f"Questions in split: {len(questions)} | Retrieval top-k: {retrieval_k}")

    for index, question in enumerate(questions, start=1):
        question_id = question["question_id"]
        mode = question.get("evidence_mode", "all")
        is_primary = question.get("answerable") is True and mode in {
            "all",
            "complete_any_one_evidence_group",
        }

        print(f"\n[{index}/{len(questions)}] {question_id}: {question['question']}")

        embedding = get_query_embedding(question["question"], cache)
        retrieved = search_similar(embedding, k=retrieval_k)

        states_for_question = {
            k: assess_question_at_k(question, retrieved[:k]) for k in k_values
        }

        first_complete_rank = None
        if is_primary:
            for rank in range(1, retrieval_k + 1):
                if assess_question_at_k(question, retrieved[:rank])["complete"]:
                    first_complete_rank = rank
                    break
            primary_states[question_id] = states_for_question

        result_rows = []
        for rank, chunk in enumerate(retrieved, start=1):
            matched = assess_question_at_k(question, retrieved[:rank])[
                "matched_evidence_ids"
            ]
            result_rows.append(
                {
                    "rank": rank,
                    "chunk_id": chunk.get("id"),
                    "document_id": chunk.get("document_id"),
                    "source": chunk.get("source"),
                    "page_numbers": chunk.get("page_numbers"),
                    "start_offset": chunk.get("start_offset"),
                    "end_offset": chunk.get("end_offset"),
                    "cosine_distance": chunk.get("cosine_distance"),
                    "matched_evidence_ids_at_this_rank": matched,
                }
            )

        question_reports.append(
            {
                "question_id": question_id,
                "split": split,
                "category": question.get("category"),
                "evidence_mode": mode,
                "answerable": question.get("answerable"),
                "retrieved_count": len(retrieved),
                "first_complete_evidence_rank": first_complete_rank,
                "metrics_at_k": {str(k): states_for_question[k] for k in k_values},
                "retrieved_chunks": result_rows,
            }
        )

        if question.get("answerable") is False:
            print(f"  Unanswerable diagnostic only: retrieved {len(retrieved)} chunks.")
        elif mode == "ambiguity_requires_clarification":
            best_k = max(k_values)
            state = states_for_question[best_k]
            print(
                "  Ambiguity diagnostic: complete interpretation groups "
                f"{len(state['complete_evidence_groups'] or [])}/"
                f"{len(group_evidence(question['evidence']))}; "
                f"required={state['required_evidence_groups']}."
            )
        elif first_complete_rank is None:
            print(f"  Complete evidence set not found in top-{retrieval_k}.")
        else:
            print(
                f"  Complete evidence set first reached at rank {first_complete_rank}."
            )

    metrics = {}
    denominator = len(primary_questions)

    for k in k_values:
        if denominator == 0:
            metrics[str(k)] = {
                "complete_hit_at_k": None,
                "mrr_complete": None,
                "mean_evidence_recall_at_k": None,
                "question_count": 0,
            }
            continue

        complete_hits = 0
        reciprocal_rank_sum = 0.0
        evidence_recall_sum = 0.0

        for question in primary_questions:
            question_id = question["question_id"]
            state = primary_states[question_id][k]
            if state["complete"]:
                complete_hits += 1
            evidence_recall_sum += state["evidence_recall"]

            first_rank = next(
                (
                    report["first_complete_evidence_rank"]
                    for report in question_reports
                    if report["question_id"] == question_id
                ),
                None,
            )
            if first_rank is not None and first_rank <= k:
                reciprocal_rank_sum += 1.0 / first_rank

        metrics[str(k)] = {
            "complete_hit_at_k": complete_hits / denominator,
            "complete_hits": complete_hits,
            "question_count": denominator,
            "mrr_complete": reciprocal_rank_sum / denominator,
            "mean_evidence_recall_at_k": evidence_recall_sum / denominator,
        }

    ambiguity_summary = []
    for question in ambiguous_questions:
        detail = next(
            item
            for item in question_reports
            if item["question_id"] == question["question_id"]
        )
        state = detail["metrics_at_k"][str(retrieval_k)]
        ambiguity_summary.append(
            {
                "question_id": question["question_id"],
                "minimum_groups_to_establish_ambiguity": state[
                    "required_evidence_groups"
                ],
                "complete_groups_retrieved_at_top_k": state["complete_evidence_groups"],
                "ambiguity_threshold_met": state["complete"],
                "note": (
                    "Retrieval diagnostic only; clarification response "
                    "generation is not evaluated."
                ),
            }
        )

    unanswerable_summary = [
        {
            "question_id": question["question_id"],
            "retrieved_candidate_count": next(
                item["retrieved_count"]
                for item in question_reports
                if item["question_id"] == question["question_id"]
            ),
            "note": (
                "Abstention correctness is not evaluated by "
                "this retrieval-only runner."
            ),
        }
        for question in unanswerable_questions
    ]

    return {
        "report_generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "retrieval_only",
        "split": split,
        "golden_dataset_sha256": metadata["golden_dataset_sha256"],
        "metadata": metadata,
        "retrieval_config": {
            "embedding_model": EMBEDDING_MODEL,
            "top_k": retrieval_k,
            "k_values": list(k_values),
        },
        "summary": {
            "total_questions_in_split": len(questions),
            "primary_retrieval_question_count": denominator,
            "ambiguity_question_count": len(ambiguous_questions),
            "unanswerable_question_count": len(unanswerable_questions),
        },
        "metrics": {
            "primary_retrieval": metrics,
            "ambiguity_diagnostics": ambiguity_summary,
            "unanswerable_diagnostics": unanswerable_summary,
        },
        "question_results": question_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline RAG retrieval on exactly one golden-dataset split."
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=sorted(VALID_SPLITS),
        help="Which fixed dataset split to evaluate.",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Required acknowledgement before running the held-out split.",
    )
    parser.add_argument(
        "--k-values",
        type=parse_k_values,
        default=DEFAULT_K_VALUES,
        help="Comma-separated cutoffs, default: 1,3,5,10.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the JSON evaluation report.",
    )
    args = parser.parse_args()

    if args.split == "held_out" and not args.final:
        parser.error("--split held_out requires the explicit --final flag.")
    if args.split == "dev" and args.final:
        parser.error("--final is only valid with --split held_out.")

    try:
        questions, metadata = load_questions_for_split(args.split)
        report = evaluate(questions, args.split, metadata, args.k_values)

        print("\n" + "=" * 65)
        print(f"RETRIEVAL EVALUATION SUMMARY: {args.split.upper()}")
        print("=" * 65)
        print(
            "Primary retrieval questions: "
            f"{report['summary']['primary_retrieval_question_count']}"
        )
        for k, values in report["metrics"]["primary_retrieval"].items():
            if values["question_count"] == 0:
                print(f"Complete Hit@{k}: N/A")
                continue
            print(
                f"Complete Hit@{k}: {values['complete_hit_at_k']:.2%} "
                f"({values['complete_hits']}/{values['question_count']})"
            )
            print(f"Complete MRR@{k}: {values['mrr_complete']:.4f}")
            print(
                f"Mean evidence recall@{k}: "
                f"{values['mean_evidence_recall_at_k']:.2%}"
            )

        print(
            "\nNote: unanswerable abstention and generated clarification quality "
            "are not measured by this retrieval-only runner."
        )

        if args.output is not None:
            output_path = args.output
            if not output_path.is_absolute():
                output_path = ROOT_DIR / output_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=2, ensure_ascii=False)
                file.write("\n")
            print(f"\nReport saved to: {output_path}")

        return 0

    except Exception as exc:
        print(f"\n[ERROR] Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
