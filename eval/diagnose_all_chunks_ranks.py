"""
Rank all active chunks for the seven retrieval misses.

Run from the repository root:
    python diagnose_all_chunk_ranks.py

Uses existing helpers from eval/run_retrieval_eval.py and app/vector_store.py.
Writes its JSON report to the OS temporary directory. No repository files or
database rows are modified.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Run from the repository root, or pass the repository root as argv[1].
REPO_ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
if not (REPO_ROOT / "eval" / "run_retrieval_eval.py").is_file():
    raise SystemExit(
        "Run this from the repository root, or pass the repository root path."
    )
sys.path.insert(0, str(REPO_ROOT))

from eval.run_retrieval_eval import (
    DATASET_PATH,
    get_query_embedding,
    load_embedding_cache,
    load_json,
    locate_evidence_span,
)
from app.vector_store import get_connection, search_similar

QUESTION_IDS = ["Q03", "Q07", "Q12", "Q19", "Q21", "Q24", "Q27"]


def get_all_active_chunks(question: str, embedding_cache: dict) -> list[dict]:
    """Use existing embedding and vector-search functions, with no top-k cutoff."""
    embedding = get_query_embedding(question, embedding_cache)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*)
                FROM chunks AS c
                JOIN documents AS d ON d.id = c.document_id
                WHERE d.status = 'active'
                """)
            total_chunks = cur.fetchone()[0]

    return search_similar(embedding, k=total_chunks)


def evidence_coverage(start: int, end: int, chunks: list[dict]) -> dict:
    overlapping = [
        chunk
        for chunk in chunks
        if chunk["start_offset"] < end and chunk["end_offset"] > start
    ]

    containing = [
        chunk
        for chunk in overlapping
        if chunk["start_offset"] <= start and chunk["end_offset"] >= end
    ]

    intervals = sorted(
        (max(start, c["start_offset"]), min(end, c["end_offset"])) for c in overlapping
    )

    covered_until = start
    for left, right in intervals:
        if left > covered_until:
            break
        covered_until = max(covered_until, right)

    if containing:
        status = "contained_in_one_chunk"
    elif covered_until >= end:
        status = "split_across_multiple_chunks"
    else:
        status = "not_fully_covered_by_overlapping_chunks"

    return {
        "status": status,
        "overlapping_chunk_count": len(overlapping),
        "overlapping_ranks": [c["rank"] for c in overlapping],
        "containing_chunk_ranks": [c["rank"] for c in containing],
        "fully_covered_by_overlapping_chunks": covered_until >= end,
    }


def short_chunk(chunk: dict | None) -> dict | None:
    if chunk is None:
        return None
    return {
        "rank": chunk["rank"],
        "chunk_id": chunk["id"],
        "document_id": chunk["document_id"],
        "source": chunk["source"],
        "page_numbers": chunk["page_numbers"],
        "start_offset": chunk["start_offset"],
        "end_offset": chunk["end_offset"],
        "cosine_distance": chunk["cosine_distance"],
        "text": chunk["text"][:1200],
    }


def main() -> None:
    dataset = load_json(DATASET_PATH)
    questions = {item["question_id"]: item for item in dataset["questions"]}
    cache = load_embedding_cache()
    pdf_cache: dict = {}

    report = {
        "question_ids": QUESTION_IDS,
        "ranking_metric": "pgvector cosine distance (<=>), ascending",
        "questions": [],
    }

    for question_id in QUESTION_IDS:
        question = questions[question_id]
        print(f"\n{question_id}: ranking all active chunks...")
        ranked = get_all_active_chunks(question["question"], cache)

        # search_similar returns chunks ordered by cosine distance.
        for rank, chunk in enumerate(ranked, start=1):
            chunk["rank"] = rank

        top1 = ranked[0] if ranked else None
        evidence_results = []

        for evidence in question.get("evidence", []):
            span, error = locate_evidence_span(evidence, pdf_cache)

            result = {
                "evidence_id": evidence["evidence_id"],
                "expected_document_id": evidence["document_id"],
                "expected_filename": evidence.get("filename"),
                "pdf_page": evidence.get("pdf_page"),
            }

            if span is None:
                result["span_error"] = error
                evidence_results.append(result)
                continue
            start, end = span
            matches = [
                chunk
                for chunk in ranked
                if chunk["document_id"] == evidence["document_id"]
                and chunk["start_offset"] < end
                and chunk["end_offset"] > start
            ]
            best = matches[0] if matches else None

            result.update(
                {
                    "evidence_span_offsets": [start, end],
                    "best_overlapping_chunk_rank": best["rank"] if best else None,
                    "best_overlapping_chunk_distance": (
                        best["cosine_distance"] if best else None
                    ),
                    "distance_delta_from_top1": (
                        round(best["cosine_distance"] - top1["cosine_distance"], 8)
                        if best and top1
                        else None
                    ),
                    "overlaps_top10": any(c["rank"] <= 10 for c in matches),
                    "coverage": evidence_coverage(start, end, matches),
                    "best_overlapping_chunk": short_chunk(best),
                }
            )
            evidence_results.append(result)

        question_result = {
            "question_id": question_id,
            "question": question["question"],
            "total_active_chunks_ranked": len(ranked),
            "top1_winning_chunk": short_chunk(top1),
            "evidence_passages": evidence_results,
        }
        report["questions"].append(question_result)

        print(f"  Ranked {len(ranked)} chunks.")
        for item in evidence_results:
            print(
                f"  {item['evidence_id']}: "
                f"rank={item.get('best_overlapping_chunk_rank')}, "
                f"distance_delta={item.get('distance_delta_from_top1')}, "
                f"coverage={item.get('coverage', {}).get('status', item.get('span_error'))}"
            )

    output = Path(tempfile.gettempdir()) / "rag_all_chunk_rank_diagnostic.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nReport written to: {output}")
    print("No repository files or database rows were modified.")


if __name__ == "__main__":
    main()
