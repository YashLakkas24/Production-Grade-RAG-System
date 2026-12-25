"""Neighbor-expansion sweep on the dev split.

Compares plain top-k retrieval with top-k plus one-hop neighbors, and pairs
every configuration with a plain top-k control that has the same context budget.

Run from the repository root:
    python eval/run_neighbor_sweep.py

Dev split only. The held-out split is reserved for one final run of the chosen
configuration through run_retrieval_eval.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.retrieval import fetch_neighbors  # noqa: E402
from app.vector_store import search_similar  # noqa: E402
from eval.common import (  # noqa: E402
    assess_question_at_k,
    build_retrieved_segments,
    compute_stride,
    get_query_embedding,
    load_embedding_cache,
    load_questions_for_split,
)

SPLIT = "dev"
SEED_COUNTS = (1, 2, 3, 5)
NEIGHBOR_MODES = ("forward_only", "symmetric")
REFERENCE_SEEDS = 10  # reproduces the earlier top-10 symmetric experiment
CONTROL_CANDIDATES = 100
PRIMARY_EVIDENCE_MODES = {"all", "complete_any_one_evidence_group"}


@dataclass(frozen=True)
class SweepConfig:
    seed_count: int
    mode: str
    reference_only: bool = False

    @property
    def label(self) -> str:
        return f"top{self.seed_count}_{self.mode}"


def build_configs() -> list[SweepConfig]:
    configs = [SweepConfig(s, m) for s in SEED_COUNTS for m in NEIGHBOR_MODES]
    configs.append(SweepConfig(REFERENCE_SEEDS, "symmetric", reference_only=True))
    return configs


def unique_characters(chunks: list[dict]) -> int:
    """Context size after merging overlapping chunks."""
    return sum(len(s["text"]) for s in build_retrieved_segments(chunks))


def matched_budget_control(ranked: list[dict], target_characters: int):
    """Largest plain top-k prefix whose unique context fits the target budget."""
    best_k, best_chunks, best_chars = 0, [], 0

    for k in range(1, len(ranked) + 1):
        prefix = ranked[:k]
        chars = unique_characters(prefix)
        if chars > target_characters:
            break  # context only grows with k
        best_k, best_chunks, best_chars = k, prefix, chars

    unreachable = best_k == len(ranked) and best_chars < target_characters
    return best_k, best_chunks, best_chars, unreachable


def inspection_data(question, seed_state, expanded_state, neighbors) -> dict:
    """Keep neighbor text so recovered evidence can be verified by hand."""
    newly_matched = set(expanded_state["matched_evidence_ids"]) - set(
        seed_state["matched_evidence_ids"]
    )
    return {
        "newly_matched_evidence": [
            {"evidence_id": e["evidence_id"], "evidence_text": e["evidence_text"]}
            for e in question["evidence"]
            if e["evidence_id"] in newly_matched
        ],
        "added_neighbor_chunks": [
            {
                "chunk_id": c["id"],
                "document_id": c["document_id"],
                "source": c["source"],
                "page_numbers": c["page_numbers"],
                "start_offset": c["start_offset"],
                "end_offset": c["end_offset"],
                "neighbor_links": c.get("neighbor_links", []),
                "text": c["text"],
            }
            for c in neighbors
        ],
    }


def evaluate_config(question, ranked, config: SweepConfig, stride: int) -> dict:
    seeds = ranked[: config.seed_count]
    neighbors = fetch_neighbors(seeds, config.mode, stride)
    expanded = seeds + neighbors

    seed_state = assess_question_at_k(question, seeds)
    expanded_state = assess_question_at_k(question, expanded)
    seed_chars = unique_characters(seeds)
    expanded_chars = unique_characters(expanded)

    control_k, control_chunks, control_chars, unreachable = matched_budget_control(
        ranked, expanded_chars
    )
    control_state = assess_question_at_k(question, control_chunks)

    row = {
        "question_id": question["question_id"],
        "seed_complete": seed_state["complete"],
        "expanded_complete": expanded_state["complete"],
        "matched_budget_plain_complete": control_state["complete"],
        "seed_evidence_recall": seed_state["evidence_recall"],
        "expanded_evidence_recall": expanded_state["evidence_recall"],
        "control_evidence_recall": control_state["evidence_recall"],
        "base_unique_characters": seed_chars,
        "expanded_unique_characters": expanded_chars,
        "added_unique_characters": expanded_chars - seed_chars,
        "matched_control_k": control_k,
        "matched_control_unique_characters": control_chars,
        "control_budget_difference": control_chars - expanded_chars,
        "control_budget_shortfall": max(0, expanded_chars - control_chars),
        "control_budget_unreachable": unreachable,
        "added_chunk_count": len(neighbors),
    }

    if not seed_state["complete"] and expanded_state["complete"]:
        row["manual_inspection"] = inspection_data(
            question, seed_state, expanded_state, neighbors
        )

    return row


def summarize(config: SweepConfig, rows: list[dict]) -> dict:
    count = len(rows)

    def ids(predicate) -> list[str]:
        return [r["question_id"] for r in rows if predicate(r)]

    def mean(key: str) -> float:
        return sum(r[key] for r in rows) / count

    return {
        "seed_count": config.seed_count,
        "neighbor_mode": config.mode,
        "reference_only": config.reference_only,
        "question_count": count,
        "seed_complete_hits": sum(r["seed_complete"] for r in rows),
        "expanded_complete_hits": sum(r["expanded_complete"] for r in rows),
        "matched_budget_plain_complete_hits": sum(
            r["matched_budget_plain_complete"] for r in rows
        ),
        "recovered_vs_seed": ids(
            lambda r: not r["seed_complete"] and r["expanded_complete"]
        ),
        "regressions_vs_seed": ids(
            lambda r: r["seed_complete"] and not r["expanded_complete"]
        ),
        "expanded_wins_vs_control": ids(
            lambda r: r["expanded_complete"] and not r["matched_budget_plain_complete"]
        ),
        "control_wins_vs_expansion": ids(
            lambda r: r["matched_budget_plain_complete"] and not r["expanded_complete"]
        ),
        "mean_seed_evidence_recall": mean("seed_evidence_recall"),
        "mean_expanded_evidence_recall": mean("expanded_evidence_recall"),
        "mean_control_evidence_recall": mean("control_evidence_recall"),
        "mean_base_unique_characters": mean("base_unique_characters"),
        "mean_expanded_unique_characters": mean("expanded_unique_characters"),
        "mean_added_unique_characters": mean("added_unique_characters"),
        "mean_matched_control_unique_characters": mean(
            "matched_control_unique_characters"
        ),
        "mean_matched_control_k": mean("matched_control_k"),
        "mean_control_budget_difference": mean("control_budget_difference"),
        "details": rows,
    }


def git_state() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def resolve_output(path: Path | None, metadata: dict) -> Path:
    if path is None:
        digest = metadata["golden_dataset_sha256"][:8]
        path = Path("eval/runs") / f"neighbor_sweep_{SPLIT}_{digest}.json"
    return path if path.is_absolute() else ROOT_DIR / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Report path (default: eval/runs/neighbor_sweep_dev_<dataset-hash>.json).",
    )
    args = parser.parse_args()

    questions, metadata = load_questions_for_split(SPLIT)

    stride = compute_stride(metadata)

    primary = [
        q
        for q in questions
        if q.get("answerable") is True
        and q.get("evidence_mode", "all") in PRIMARY_EVIDENCE_MODES
    ]

    configs = build_configs()
    max_seeds = max(c.seed_count for c in configs)
    cache = load_embedding_cache()
    rows_by_label: dict[str, list[dict]] = {c.label: [] for c in configs}

    print(
        f"Sweeping {len(configs)} configurations on {len(primary)} {SPLIT} questions."
    )

    for index, question in enumerate(primary, start=1):
        print(f"[{index}/{len(primary)}] {question['question_id']}")
        embedding = get_query_embedding(question["question"], cache)
        ranked = search_similar(embedding, k=CONTROL_CANDIDATES)

        if len(ranked) < max_seeds:
            raise RuntimeError(
                f"{question['question_id']}: only {len(ranked)} chunks retrieved."
            )

        for config in configs:
            rows_by_label[config.label].append(
                evaluate_config(question, ranked, config, stride)
            )

    summaries = {c.label: summarize(c, rows_by_label[c.label]) for c in configs}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": SPLIT,
        "metadata": metadata,
        "git": git_state(),
        "chunk_stride": stride,
        "retrieval_candidates": CONTROL_CANDIDATES,
        "neighbor_selection": "app.retrieval.fetch_neighbors (shared with serving)",
        "control_method": (
            "Plain semantic top-k prefix whose unique context characters are as "
            "close as possible to, without exceeding, the expanded context."
        ),
        "configurations": summaries,
    }

    output_path = resolve_output(args.output, metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"\nSweep saved to: {output_path}")
    for label, s in summaries.items():
        print(
            f"{label}: expanded={s['expanded_complete_hits']}/{s['question_count']}, "
            f"matched-budget plain={s['matched_budget_plain_complete_hits']}/"
            f"{s['question_count']}, mean added chars="
            f"{s['mean_added_unique_characters']:.0f}"
        )


if __name__ == "__main__":
    main()
