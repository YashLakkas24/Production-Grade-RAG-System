import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.vector_store import get_connection, search_similar
from run_retrieval_eval import (
    assess_question_at_k,
    build_retrieved_segments,
    get_query_embedding,
    load_embedding_cache,
    load_questions_for_split,
)

SEED_COUNTS = (1, 2, 3, 5)
MAX_SEEDS = 10
RETRIEVAL_CANDIDATES = 100
STRIDE = 400


def unique_characters(chunks):
    """Count context characters after removing overlapping text."""
    segments = build_retrieved_segments(chunks)
    return sum(len(segment["text"]) for segment in segments)


def fetch_neighbor_candidates(top_chunks):
    """Fetch one-hop neighbors of the first ten semantic results."""
    targets = {}

    for rank, chunk in enumerate(top_chunks[:MAX_SEEDS], start=1):
        doc_id = chunk.get("document_id")
        start = chunk.get("start_offset")

        if doc_id is None or not isinstance(start, int):
            continue

        for direction, offset in (
            ("previous", start - STRIDE),
            ("next", start + STRIDE),
        ):
            if offset < 0:
                continue

            key = (doc_id, offset)
            targets.setdefault(key, []).append(
                {
                    "seed_rank": rank,
                    "direction": direction,
                }
            )

    if not targets:
        return {}

    conditions = " OR ".join(
        "(c.document_id = %s AND c.start_offset = %s)" for _ in targets
    )
    params = [value for key in targets for value in key]

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT c.id, c.document_id, c.source, c.text,
                       c.page_numbers, c.start_offset, c.end_offset
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.status = 'active'
                  AND ({conditions})
                """,
                params,
            )
            rows = cursor.fetchall()

    found = {}

    for row in rows:
        key = (row[1], row[5])

        found[key] = {
            "id": row[0],
            "document_id": row[1],
            "source": row[2],
            "text": row[3],
            "page_numbers": row[4],
            "start_offset": row[5],
            "end_offset": row[6],
            "neighbor_links": targets[key],
        }

    return found


def select_neighbors(base_chunks, candidates, seed_count, mode):
    """Select symmetric or forward-only neighbors for the chosen seeds."""
    base_keys = {(chunk["document_id"], chunk["start_offset"]) for chunk in base_chunks}

    selected = []

    for key, chunk in candidates.items():
        if key in base_keys:
            continue

        eligible = [
            link
            for link in chunk["neighbor_links"]
            if link["seed_rank"] <= seed_count
            and (mode == "symmetric" or link["direction"] == "next")
        ]

        if not eligible:
            continue

        selected_chunk = dict(chunk)
        selected_chunk["eligible_neighbor_links"] = eligible
        selected.append(selected_chunk)

    selected.sort(
        key=lambda chunk: (
            min(link["seed_rank"] for link in chunk["eligible_neighbor_links"]),
            chunk["document_id"],
            chunk["start_offset"],
        )
    )

    return selected


def matched_budget_control(ranked_chunks, target_characters):
    """Select the largest plain top-k prefix within the character budget."""
    best_k = 0
    best_chunks = []
    best_characters = 0

    for k in range(1, len(ranked_chunks) + 1):
        prefix = ranked_chunks[:k]
        characters = unique_characters(prefix)

        if characters <= target_characters:
            best_k = k
            best_chunks = prefix
            best_characters = characters

    available_characters = unique_characters(ranked_chunks)

    budget_unreachable = available_characters < target_characters

    return best_k, best_chunks, best_characters, budget_unreachable


def chunk_inspection_data(chunks):
    """Keep neighbor text available for manual evidence verification."""
    return [
        {
            "chunk_id": chunk["id"],
            "document_id": chunk["document_id"],
            "source": chunk["source"],
            "page_numbers": chunk["page_numbers"],
            "start_offset": chunk["start_offset"],
            "end_offset": chunk["end_offset"],
            "neighbor_links": chunk.get("eligible_neighbor_links", []),
            "text": chunk["text"],
        }
        for chunk in chunks
    ]


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/runs/neighbor_sweep_dev_v1.17.json"),
    )
    args = parser.parse_args()

    questions, metadata = load_questions_for_split("dev")

    primary_questions = [
        question
        for question in questions
        if question.get("answerable") is True
        and question.get("evidence_mode", "all")
        in {"all", "complete_any_one_evidence_group"}
    ]

    if metadata.get("chunk_size") != 500 or metadata.get("chunk_overlap") != 100:
        raise ValueError("Unexpected chunk configuration. Review STRIDE.")

    cache = load_embedding_cache()

    configurations = [
        {"seed_count": seeds, "mode": mode, "reference_only": False}
        for seeds in SEED_COUNTS
        for mode in ("symmetric", "forward_only")
    ]

    # Reference only: reproduce the earlier top-10 symmetric experiment.
    configurations.append(
        {
            "seed_count": 10,
            "mode": "symmetric",
            "reference_only": True,
        }
    )

    results = {f"top{c['seed_count']}_{c['mode']}": [] for c in configurations}

    print(f"Running sweep on {len(primary_questions)} primary dev questions.")

    for index, question in enumerate(primary_questions, start=1):
        question_id = question["question_id"]

        print(f"[{index}/{len(primary_questions)}] {question_id}")

        embedding = get_query_embedding(question["question"], cache)

        ranked_chunks = search_similar(
            embedding,
            k=RETRIEVAL_CANDIDATES,
        )

        if len(ranked_chunks) < MAX_SEEDS:
            raise RuntimeError(
                f"{question_id}: fewer than {MAX_SEEDS} chunks retrieved."
            )

        candidates = fetch_neighbor_candidates(ranked_chunks[:MAX_SEEDS])

        for config in configurations:
            seeds = config["seed_count"]
            mode = config["mode"]

            base_chunks = ranked_chunks[:seeds]

            neighbors = select_neighbors(
                base_chunks,
                candidates,
                seeds,
                mode,
            )

            expanded_chunks = base_chunks + neighbors

            base_state = assess_question_at_k(question, base_chunks)
            expanded_state = assess_question_at_k(question, expanded_chunks)

            base_chars = unique_characters(base_chunks)
            expanded_chars = unique_characters(expanded_chunks)

            control_k, control_chunks, control_chars, budget_unreachable = (
                matched_budget_control(ranked_chunks, expanded_chars)
            )

            control_state = assess_question_at_k(question, control_chunks)

            row = {
                "question_id": question_id,
                "seed_complete": base_state["complete"],
                "expanded_complete": expanded_state["complete"],
                "matched_budget_plain_complete": control_state["complete"],
                "seed_evidence_recall": base_state["evidence_recall"],
                "expanded_evidence_recall": expanded_state["evidence_recall"],
                "control_evidence_recall": control_state["evidence_recall"],
                "base_unique_characters": base_chars,
                "expanded_unique_characters": expanded_chars,
                "added_unique_characters": expanded_chars - base_chars,
                "matched_control_k": control_k,
                "matched_control_unique_characters": control_chars,
                "control_budget_difference": control_chars - expanded_chars,
                "added_chunk_count": len(neighbors),
                "control_budget_unreachable": budget_unreachable,
                "control_budget_shortfall": max(0, expanded_chars - control_chars),
            }

            # Preserve supporting evidence and neighbor text for manual inspection.
            if not base_state["complete"] and expanded_state["complete"]:
                newly_matched = set(expanded_state["matched_evidence_ids"]) - set(
                    base_state["matched_evidence_ids"]
                )

                row["manual_inspection"] = {
                    "newly_matched_evidence": [
                        {
                            "evidence_id": item["evidence_id"],
                            "evidence_text": item["evidence_text"],
                        }
                        for item in question["evidence"]
                        if item["evidence_id"] in newly_matched
                    ],
                    "added_neighbor_chunks": chunk_inspection_data(neighbors),
                }

            results[f"top{seeds}_{mode}"].append(row)

    sweep_summary = {}

    for config in configurations:
        seeds = config["seed_count"]
        mode = config["mode"]
        label = f"top{seeds}_{mode}"

        rows = results[label]
        count = len(rows)

        seed_hits = sum(row["seed_complete"] for row in rows)
        expanded_hits = sum(row["expanded_complete"] for row in rows)
        control_hits = sum(row["matched_budget_plain_complete"] for row in rows)

        sweep_summary[label] = {
            "seed_count": seeds,
            "neighbor_mode": mode,
            "reference_only": config["reference_only"],
            "question_count": count,
            "seed_complete_hits": seed_hits,
            "expanded_complete_hits": expanded_hits,
            "matched_budget_plain_complete_hits": control_hits,
            "recovered_vs_seed": [
                row["question_id"]
                for row in rows
                if not row["seed_complete"] and row["expanded_complete"]
            ],
            "regressions_vs_seed": [
                row["question_id"]
                for row in rows
                if row["seed_complete"] and not row["expanded_complete"]
            ],
            "expanded_wins_vs_control": [
                row["question_id"]
                for row in rows
                if row["expanded_complete"] and not row["matched_budget_plain_complete"]
            ],
            "control_wins_vs_expansion": [
                row["question_id"]
                for row in rows
                if row["matched_budget_plain_complete"] and not row["expanded_complete"]
            ],
            "mean_base_unique_characters": sum(
                row["base_unique_characters"] for row in rows
            )
            / count,
            "mean_expanded_unique_characters": sum(
                row["expanded_unique_characters"] for row in rows
            )
            / count,
            "mean_added_unique_characters": sum(
                row["added_unique_characters"] for row in rows
            )
            / count,
            "mean_matched_control_unique_characters": sum(
                row["matched_control_unique_characters"] for row in rows
            )
            / count,
            "mean_matched_control_k": sum(row["matched_control_k"] for row in rows)
            / count,
            "mean_control_budget_difference": sum(
                row["control_budget_difference"] for row in rows
            )
            / count,
            "details": rows,
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "dev",
        "metadata": metadata,
        "retrieval_candidates": RETRIEVAL_CANDIDATES,
        "context_merge_policy": (
            "Merge overlapping/touching chunks from the same document "
            "using offsets. Remove duplicated overlap before counting "
            "unique context characters."
        ),
        "control_method": (
            "Plain semantic top-k prefix selected per question to match "
            "the expanded context's unique character count as closely "
            "as possible."
        ),
        "configurations": sweep_summary,
    }

    output_path = args.output
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"\nSweep saved to: {output_path}")

    for label, summary in sweep_summary.items():
        print(
            f"{label}: "
            f"expanded={summary['expanded_complete_hits']}/"
            f"{summary['question_count']}, "
            f"matched-budget plain="
            f"{summary['matched_budget_plain_complete_hits']}/"
            f"{summary['question_count']}, "
            f"mean added unique chars="
            f"{summary['mean_added_unique_characters']:.0f}"
        )


if __name__ == "__main__":
    main()
