"""Evaluate two-stage retrieval (dense search + cross-encoder reranking)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sentence_transformers import CrossEncoder  # noqa: E402

from app.vector_store import search_similar  # noqa: E402
from eval.common import (  # noqa: E402
    VALID_SPLITS,
    assess_question_at_k,
    get_query_embedding,
    load_embedding_cache,
    load_questions_for_split,
)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_CANDIDATE_K = 30
DEFAULT_K_VALUES = (1, 3, 5, 10)


def rerank(
    model: CrossEncoder,
    query: str,
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    """Score (query, chunk_text) pairs and return candidates sorted descending."""
    if not candidates:
        return [], 0.0

    pairs = [(query, chunk.get("text", "")) for chunk in candidates]

    start = time.perf_counter()
    scores = model.predict(pairs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    reranked = []
    for chunk, score in zip(candidates, scores):
        item = dict(chunk)
        item["rerank_score"] = float(score)
        reranked.append(item)

    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return reranked, elapsed_ms


def compute_metrics(
    primary_questions: list[dict[str, Any]],
    ranked_by_qid: dict[str, list[dict[str, Any]]],
    k_values: tuple[int, ...],
) -> dict[str, dict[str, Any]]:
    """Compute Complete Hit@K, MRR@K, and Mean Evidence Recall@K."""
    denominator = len(primary_questions)
    metrics: dict[str, dict[str, Any]] = {}

    for k in k_values:
        hits = 0
        mrr_sum = 0.0
        recall_sum = 0.0

        for question in primary_questions:
            qid = question["question_id"]
            chunks = ranked_by_qid[qid]

            state = assess_question_at_k(question, chunks[:k])
            if state["complete"]:
                hits += 1
            recall_sum += state["evidence_recall"]

            # First complete rank up to k
            for rank in range(1, min(k, len(chunks)) + 1):
                if assess_question_at_k(question, chunks[:rank])["complete"]:
                    mrr_sum += 1.0 / rank
                    break

        metrics[str(k)] = {
            "complete_hit_at_k": hits / denominator,
            "complete_hits": hits,
            "question_count": denominator,
            "mrr_complete": mrr_sum / denominator,
            "mean_evidence_recall_at_k": recall_sum / denominator,
        }

    return metrics


def first_complete_rank(
    question: dict[str, Any], chunks: list[dict[str, Any]], max_k: int
) -> int | None:
    for rank in range(1, min(max_k, len(chunks)) + 1):
        if assess_question_at_k(question, chunks[:rank])["complete"]:
            return rank
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate cross-encoder reranking against Stage-1 dense search."
    )
    parser.add_argument("--split", default="dev", choices=sorted(VALID_SPLITS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/runs/rerank_dev.json"),
    )
    args = parser.parse_args()

    questions, metadata = load_questions_for_split(args.split)
    primary_questions = [
        q
        for q in questions
        if q.get("answerable") is True
        and q.get("evidence_mode", "all") in {"all", "complete_any_one_evidence_group"}
    ]

    cache = load_embedding_cache()
    print(f"Loading reranker model: {args.model}")
    model = CrossEncoder(args.model)

    baseline_by_qid: dict[str, list[dict[str, Any]]] = {}
    reranked_by_qid: dict[str, list[dict[str, Any]]] = {}
    latencies_ms: list[float] = []
    per_question: list[dict[str, Any]] = []

    max_k = max(DEFAULT_K_VALUES)

    for index, question in enumerate(primary_questions, start=1):
        qid = question["question_id"]
        query = question["question"]
        print(f"[{index}/{len(primary_questions)}] {qid}")

        embedding = get_query_embedding(query, cache)
        candidates = search_similar(embedding, k=args.candidate_k)
        reranked, rerank_ms = rerank(model, query, candidates)

        baseline_by_qid[qid] = candidates
        reranked_by_qid[qid] = reranked
        latencies_ms.append(rerank_ms)

        base_rank = first_complete_rank(question, candidates, args.candidate_k)
        new_rank = first_complete_rank(question, reranked, len(reranked))

        per_question.append(
            {
                "question_id": qid,
                "baseline_first_complete_rank": base_rank,
                "reranked_first_complete_rank": new_rank,
                "rerank_latency_ms": round(rerank_ms, 2),
            }
        )

    baseline_metrics = compute_metrics(
        primary_questions, baseline_by_qid, DEFAULT_K_VALUES
    )
    reranked_metrics = compute_metrics(
        primary_questions, reranked_by_qid, DEFAULT_K_VALUES
    )

    latencies_sorted = sorted(latencies_ms)
    mid = len(latencies_sorted) // 2
    p50_ms = latencies_sorted[mid]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "golden_dataset_sha256": metadata["golden_dataset_sha256"],
        "rerank_model": args.model,
        "candidate_k": args.candidate_k,
        "p50_rerank_latency_ms": round(p50_ms, 2),
        "baseline_metrics": baseline_metrics,
        "reranked_metrics": reranked_metrics,
        "per_question": per_question,
    }

    output_path = args.output if args.output.is_absolute() else ROOT_DIR / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print("\n=== RERANK COMPARISON ===")
    print(
        f"Model: {args.model} | Candidate K: {args.candidate_k} | p50 rerank: {p50_ms:.1f} ms"
    )
    for k in DEFAULT_K_VALUES:
        b = baseline_metrics[str(k)]
        r = reranked_metrics[str(k)]
        print(
            f"@{k:<2} | Hit: {b['complete_hit_at_k']:.2%} -> {r['complete_hit_at_k']:.2%} "
            f"| MRR: {b['mrr_complete']:.4f} -> {r['mrr_complete']:.4f} "
            f"| Recall: {b['mean_evidence_recall_at_k']:.2%} -> {r['mean_evidence_recall_at_k']:.2%}"
        )
    print(f"\nSaved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
