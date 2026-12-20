"""Run retrieval evaluation on one fixed split of the golden dataset.

Examples (run from the repository root):
    python eval/run_retrieval_eval.py --split dev
    python eval/run_retrieval_eval.py --split held_out --final

This script evaluates retrieval only. It does not evaluate generated answers,
abstention decisions, or whether the assistant asks a clarification question.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import hashlib
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_STORAGE_DIR = ROOT_DIR / "storage" / "documents"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from app.pdf_processing import extract_pdf_text

from app.embeddings import generate_embeddings  # noqa: E402
from app.vector_store import get_connection, search_similar  # noqa: E402

DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.json"
MANIFEST_PATH = ROOT_DIR / "eval" / "corpus_v1" / "manifest.json"
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_K_VALUES = (1, 3, 5, 10)

# Keep the cache outside the repository so query embeddings and local cache
# updates do not become accidental Git changes.
CACHE_PATH = (
    Path.home() / ".cache" / "production-grade-rag-system" / "query_embeddings_v1.json"
)

VALID_SPLITS = {"dev", "held_out"}
EXPECTED_SPLIT_COUNTS = {"dev": 25, "held_out": 8}
VALID_EVIDENCE_MODES = {
    "all",
    "complete_any_one_evidence_group",
    "ambiguity_requires_clarification",
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_text(text: str) -> str:
    """Mirror the dataset validator's normalization for evidence matching."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")
    text = re.sub(r"(?<=[A-Za-z])\n(?=[a-z])", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*([,.;:!?])\s*", r"\1", text)
    return text.casefold().strip()


def validate_split_metadata(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    """Fail closed if the dataset's explicit split assignment is incomplete."""
    questions = dataset.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Golden dataset contains no questions.")

    split_config = dataset.get("split_config")
    if not isinstance(split_config, dict):
        raise ValueError("Dataset is missing top-level split_config metadata.")

    declared_held_out = split_config.get("held_out_question_ids")
    if not isinstance(declared_held_out, list) or not declared_held_out:
        raise ValueError("split_config.held_out_question_ids must be a non-empty list.")
    if len(declared_held_out) != len(set(declared_held_out)):
        raise ValueError("split_config contains duplicate held-out question IDs.")

    question_ids: set[str] = set()
    actual_held_out: set[str] = set()
    split_counts = {"dev": 0, "held_out": 0}

    for question in questions:
        question_id = question.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Every question must have a non-empty question_id.")
        if question_id in question_ids:
            raise ValueError(f"Duplicate question_id: {question_id}")
        question_ids.add(question_id)

        split = question.get("split")
        if split not in VALID_SPLITS:
            raise ValueError(
                f"{question_id}: split must be 'dev' or 'held_out'; got {split!r}."
            )
        split_counts[split] += 1
        if split == "held_out":
            actual_held_out.add(question_id)

        evidence = question.get("evidence")
        if not isinstance(evidence, list):
            raise ValueError(f"{question_id}: evidence must be a list.")

        answerable = question.get("answerable")
        if answerable is True and not evidence:
            raise ValueError(
                f"{question_id}: answerable question has no evidence passages."
            )
        if answerable is False and evidence:
            raise ValueError(
                f"{question_id}: unanswerable question must have an empty evidence list."
            )
        if answerable is not True and answerable is not False:
            raise ValueError(f"{question_id}: answerable must be a boolean.")

        if answerable is True:
            mode = question.get("evidence_mode", "all")
            if mode not in VALID_EVIDENCE_MODES:
                raise ValueError(f"{question_id}: unsupported evidence_mode {mode!r}.")
            if mode in {
                "complete_any_one_evidence_group",
                "ambiguity_requires_clarification",
            }:
                if not all(item.get("evidence_group_id") for item in evidence):
                    raise ValueError(
                        f"{question_id}: {mode} requires evidence_group_id on every passage."
                    )

    declared_set = set(declared_held_out)
    unknown_ids = declared_set - question_ids
    if unknown_ids:
        raise ValueError(
            "split_config references unknown question IDs: "
            + ", ".join(sorted(unknown_ids))
        )
    if actual_held_out != declared_set:
        missing = sorted(declared_set - actual_held_out)
        unexpected = sorted(actual_held_out - declared_set)
        raise ValueError(
            "Held-out split does not match split_config. "
            f"Missing from question split fields: {missing}; "
            f"unexpected held-out questions: {unexpected}."
        )

    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(
            "The v1 benchmark must contain exactly 25 dev and 8 held_out "
            f"questions; found {split_counts}. Update the split version and "
            "runner constants deliberately when changing the benchmark."
        )

    print(
        "Validated split assignments: "
        f"{split_counts['dev']} dev, {split_counts['held_out']} held_out."
    )
    return questions


def load_questions_for_split(split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split: {split}")

    dataset_bytes = DATASET_PATH.read_bytes()
    dataset = json.loads(dataset_bytes.decode("utf-8"))
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    manifest = load_json(MANIFEST_PATH)

    dataset_version = dataset.get("corpus_version")
    manifest_version = manifest.get("corpus_version")
    if dataset_version != manifest_version:
        raise ValueError(
            "Corpus version mismatch. "
            f"Dataset: {dataset_version}, manifest: {manifest_version}."
        )

    all_questions = validate_split_metadata(dataset)
    selected = [item for item in all_questions if item["split"] == split]
    if not selected:
        raise ValueError(f"No questions found for split={split!r}.")

    return selected, {
        "dataset_id": dataset.get("dataset_id"),
        "schema_version": dataset.get("schema_version"),
        "corpus_version": dataset_version,
        "golden_dataset_sha256": dataset_sha256,
        "split_config": dataset.get("split_config"),
        "total_questions": len(all_questions),
        "selected_questions": len(selected),
        "manifest_document_count": len(manifest.get("documents", [])),
        "chunk_size": manifest.get("chunk_size"),
        "chunk_overlap": manifest.get("chunk_overlap"),
    }


def load_embedding_cache() -> dict[str, Any]:
    if not CACHE_PATH.exists():
        return {"model": EMBEDDING_MODEL, "embeddings": {}}

    try:
        cache = load_json(CACHE_PATH)
    except (json.JSONDecodeError, OSError):
        print("[warning] Embedding cache could not be read; starting a fresh cache.")
        return {"model": EMBEDDING_MODEL, "embeddings": {}}

    if not isinstance(cache, dict):
        return {"model": EMBEDDING_MODEL, "embeddings": {}}

    if cache.get("model") != EMBEDDING_MODEL:
        print("[warning] Embedding model changed; starting a fresh cache.")
        return {"model": EMBEDDING_MODEL, "embeddings": {}}

    if not isinstance(cache.get("embeddings"), dict):
        return {"model": EMBEDDING_MODEL, "embeddings": {}}

    return cache


def save_embedding_cache(cache: dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = CACHE_PATH.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(cache, file)
    temporary_path.replace(CACHE_PATH)


def get_query_embedding(question: str, cache: dict[str, Any]) -> list[float]:
    cached = cache["embeddings"].get(question)
    if isinstance(cached, list) and cached:
        print("  Embedding cache: HIT")
        return cached

    print("  Embedding cache: MISS; calling embedding API")
    embedding = generate_embeddings([{"text": question}])[0]
    cache["embeddings"][question] = embedding
    save_embedding_cache(cache)
    return embedding


def locate_evidence_span(evidence_item, pdf_cache):
    """
    Locate an evidence passage in its original PDF text.
    Return its global character offsets in the extracted document.
    """
    document_id = evidence_item.get("document_id")
    page_number = evidence_item.get("pdf_page")
    filename = evidence_item.get("filename", "")
    evidence_text = evidence_item.get("evidence_text", "")

    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    if not pdf_path.is_file():
        return None, f"PDF not found: {pdf_path}"

    if document_id not in pdf_cache:
        try:
            full_text, page_boundaries, _ = extract_pdf_text(
                pdf_path.read_bytes(),
                filename,
            )

            pdf_cache[document_id] = {
                "full_text": full_text,
                "page_offsets": dict(page_boundaries),
            }

        except Exception as exc:
            return None, f"PDF extraction failed: {exc}"

    document = pdf_cache[document_id]
    full_text = document["full_text"]
    page_offsets = document["page_offsets"]

    if page_number not in page_offsets:
        return None, f"Page {page_number} has no extractable text."

    page_start = page_offsets[page_number]

    later_pages = [
        offset for page, offset in page_offsets.items() if page > page_number
    ]

    page_end = min(later_pages) - 1 if later_pages else len(full_text)
    page_text = full_text[page_start:page_end]

    # First try an exact match.
    match = re.search(
        re.escape(evidence_text.strip()),
        page_text,
    )

    # Fall back to whitespace-tolerant matching.
    if match is None:
        parts = re.split(r"(\s+)", evidence_text.strip())

        pattern = "".join(
            r"\s+" if part.isspace() else re.escape(part) for part in parts if part
        )

        match = re.search(pattern, page_text, flags=re.IGNORECASE)

    if match is None:
        return None, "Evidence text could not be located on its specified page."

    return (
        page_start + match.start(),
        page_start + match.end(),
    ), None


def get_required_chunk_starts(start, end, chunk_size, stride):
    """
    Calculate the minimum consecutive chunk windows needed
    to cover an evidence passage.
    """
    chunk_start = (start // stride) * stride
    required = []

    while True:
        required.append(chunk_start)

        if chunk_start + chunk_size >= end:
            break

        chunk_start += stride

    return required


def diagnose_adjacent_missing_evidence(
    question,
    retrieved_top10,
    state_at_10,
    chunk_size,
    chunk_overlap,
    pdf_cache,
):
    """
    Check whether missing evidence requires a chunk immediately
    adjacent to a chunk already retrieved in the top 10.
    """
    if (
        not isinstance(chunk_size, int)
        or not isinstance(chunk_overlap, int)
        or chunk_size <= 0
        or not 0 <= chunk_overlap < chunk_size
    ):
        return {
            "error": "Invalid chunk configuration.",
            "has_adjacent_missing_chunk": False,
            "evidence_diagnostics": [],
        }

    stride = chunk_size - chunk_overlap

    retrieved_by_document = defaultdict(dict)

    for rank, chunk in enumerate(retrieved_top10, start=1):
        document_id = chunk.get("document_id")
        start_offset = chunk.get("start_offset")

        if document_id is None or not isinstance(start_offset, int):
            continue

        retrieved_by_document[str(document_id)][start_offset] = {
            "rank": rank,
            "chunk_id": chunk.get("id"),
        }

    matched_ids = set(state_at_10["matched_evidence_ids"])

    missing_evidence = [
        item
        for item in question.get("evidence", [])
        if item.get("evidence_id") not in matched_ids
    ]

    diagnostics = []

    for evidence in missing_evidence:
        span, error = locate_evidence_span(evidence, pdf_cache)

        if span is None:
            diagnostics.append(
                {
                    "evidence_id": evidence.get("evidence_id"),
                    "classification": "evidence_span_not_located",
                    "error": error,
                }
            )
            continue

        start, end = span
        document_id = str(evidence["document_id"])

        required_starts = get_required_chunk_starts(
            start,
            end,
            chunk_size,
            stride,
        )

        retrieved_starts = retrieved_by_document.get(document_id, {})

        missing_starts = [
            offset for offset in required_starts if offset not in retrieved_starts
        ]

        adjacent_matches = []

        for missing_start in missing_starts:
            for neighbor_start in (
                missing_start - stride,
                missing_start + stride,
            ):
                neighbor = retrieved_starts.get(neighbor_start)

                if neighbor is not None:
                    adjacent_matches.append(
                        {
                            "missing_chunk_start": missing_start,
                            "retrieved_neighbor_start": neighbor_start,
                            "retrieved_neighbor_rank": neighbor["rank"],
                            "retrieved_neighbor_chunk_id": neighbor["chunk_id"],
                        }
                    )

        if adjacent_matches:
            classification = "adjacent_missing_chunk"
        elif missing_starts:
            classification = "missing_chunk_not_adjacent"
        else:
            classification = "required_windows_retrieved_but_unmatched"

        diagnostics.append(
            {
                "evidence_id": evidence.get("evidence_id"),
                "document_id": evidence.get("document_id"),
                "pdf_page": evidence.get("pdf_page"),
                "evidence_span_offsets": [start, end],
                "required_chunk_start_offsets": required_starts,
                "missing_chunk_start_offsets": missing_starts,
                "adjacent_retrieved_chunks": adjacent_matches,
                "classification": classification,
            }
        )

    return {
        "chunk_stride": stride,
        "matched_evidence_ids": sorted(matched_ids),
        "missing_evidence_count": len(missing_evidence),
        "has_adjacent_missing_chunk": any(
            item["classification"] == "adjacent_missing_chunk" for item in diagnostics
        ),
        "evidence_diagnostics": diagnostics,
    }


def fetch_adjacent_chunks(retrieved_chunks, stride):
    """Fetch one-hop previous and next chunks for the retrieved chunks."""
    existing = {(c["document_id"], c["start_offset"]) for c in retrieved_chunks}

    targets = {}

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        doc_id = chunk.get("document_id")
        start = chunk.get("start_offset")

        if doc_id is None or not isinstance(start, int):
            continue

        for direction, offset in (
            ("previous", start - stride),
            ("next", start + stride),
        ):
            key = (doc_id, offset)
            if offset >= 0 and key not in existing:
                targets.setdefault(
                    key,
                    {
                        "neighbor_of_rank": rank,
                        "direction": direction,
                    },
                )

    if not targets:
        return []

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

    found = {
        (row[1], row[5]): {
            "id": row[0],
            "document_id": row[1],
            "source": row[2],
            "text": row[3],
            "page_numbers": row[4],
            "start_offset": row[5],
            "end_offset": row[6],
            "cosine_distance": None,
        }
        for row in rows
    }

    neighbors = []

    for key, info in targets.items():
        chunk = found.get(key)
        if chunk:
            chunk["neighbor_of_rank"] = info["neighbor_of_rank"]
            chunk["neighbor_direction"] = info["direction"]
            neighbors.append(chunk)

    return neighbors


def group_evidence(evidence: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, item in enumerate(evidence):
        # Evidence-group IDs are explicit in the current dataset. The fallback
        # keeps a single ungrouped passage usable as its own group.
        group_id = (
            item.get("evidence_group_id") or item.get("evidence_id") or str(index)
        )
        groups[str(group_id)].append(item)
    return dict(groups)


def build_retrieved_segments(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join retrieved chunks only when their original character offsets touch.

    This allows a long evidence passage (>500 chars) to be recognised when its
    adjacent chunks are both present in the retrieved top-k. Non-adjacent
    chunks are never concatenated, so unrelated text cannot fill the gap.
    """
    by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for chunk in chunks:
        document_id = chunk.get("document_id")
        source = chunk.get("source", "")
        document_key = (
            str(document_id) if document_id is not None else f"source:{source}"
        )

        text = chunk.get("text")
        if not isinstance(text, str) or not text:
            continue

        start = chunk.get("start_offset")
        end = chunk.get("end_offset")
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            by_document[document_key].append(
                {
                    "document_id": document_id,
                    "source": source,
                    "text": text,
                    "start": None,
                    "end": None,
                    "page_numbers": list(chunk.get("page_numbers") or []),
                }
            )
            continue

        by_document[document_key].append(
            {
                "document_id": document_id,
                "source": source,
                "text": text,
                "start": start,
                "end": end,
                "page_numbers": list(chunk.get("page_numbers") or []),
            }
        )

    segments: list[dict[str, Any]] = []
    for document_chunks in by_document.values():
        offset_chunks = [item for item in document_chunks if item["start"] is not None]
        standalone_chunks = [item for item in document_chunks if item["start"] is None]

        offset_chunks.sort(key=lambda item: (item["start"], item["end"]))
        merged: list[dict[str, Any]] = []

        for chunk in offset_chunks:
            if not merged or chunk["start"] > merged[-1]["end"]:
                merged.append(dict(chunk))
                continue

            current = merged[-1]
            overlap = current["end"] - chunk["start"]
            if overlap < len(chunk["text"]):
                current["text"] += chunk["text"][max(0, overlap) :]
            current["end"] = max(current["end"], chunk["end"])
            current["page_numbers"] = sorted(
                set(current.get("page_numbers", []))
                | set(chunk.get("page_numbers", []))
            )

        segments.extend(merged)
        segments.extend(standalone_chunks)

    for segment in segments:
        segment["normalized_text"] = normalize_text(segment["text"])

    return segments


def evidence_is_retrieved(
    evidence_item: dict[str, Any], segments: list[dict[str, Any]]
) -> bool:
    expected = normalize_text(evidence_item.get("evidence_text", ""))
    if not expected:
        return False

    expected_document_id = evidence_item.get("document_id")
    expected_filename = normalize_text(evidence_item.get("filename", ""))
    expected_page = evidence_item.get("pdf_page")

    for segment in segments:
        segment_document_id = segment.get("document_id")
        same_document = (
            expected_document_id is not None
            and segment_document_id is not None
            and str(expected_document_id) == str(segment_document_id)
        )
        same_filename = (
            expected_filename
            and normalize_text(segment.get("source", "")) == expected_filename
        )

        if not (same_document or same_filename):
            continue

        segment_pages = segment.get("page_numbers") or []
        if (
            expected_page is not None
            and segment_pages
            and expected_page not in segment_pages
        ):
            continue

        if expected in segment["normalized_text"]:
            return True

    return False


def assess_question_at_k(
    question: dict[str, Any], chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    if question.get("answerable") is False:
        return {
            "complete": False,
            "evidence_recall": None,
            "matched_evidence_ids": [],
            "complete_evidence_groups": None,
            "required_evidence_groups": None,
        }

    evidence = question.get("evidence", [])
    mode = question.get("evidence_mode", "all")
    segments = build_retrieved_segments(chunks)
    matched_ids = {
        item.get("evidence_id")
        for item in evidence
        if evidence_is_retrieved(item, segments)
    }

    if mode == "all":
        matched_count = sum(
            1 for item in evidence if item.get("evidence_id") in matched_ids
        )
        recall = matched_count / len(evidence) if evidence else 0.0
        return {
            "complete": matched_count == len(evidence),
            "evidence_recall": recall,
            "matched_evidence_ids": sorted(item for item in matched_ids if item),
            "complete_evidence_groups": None,
            "required_evidence_groups": None,
        }

    groups = group_evidence(evidence)
    complete_groups = []
    group_recalls = []

    for group_id, group_items in groups.items():
        group_matched = sum(
            1 for item in group_items if item.get("evidence_id") in matched_ids
        )
        group_recalls.append(group_matched / len(group_items))
        if group_matched == len(group_items):
            complete_groups.append(group_id)

    best_group_recall = max(group_recalls, default=0.0)

    if mode == "complete_any_one_evidence_group":
        complete = bool(complete_groups)
        required_groups = 1
    elif mode == "ambiguity_requires_clarification":
        expectation = question.get("retrieval_expectation", {})
        required_groups = expectation.get("minimum_groups_to_establish_ambiguity", 2)
        if not isinstance(required_groups, int) or required_groups < 1:
            raise ValueError(
                f"{question.get('question_id')}: invalid minimum ambiguity group count."
            )
        complete = len(complete_groups) >= required_groups
    else:
        raise ValueError(
            f"{question.get('question_id')}: unsupported evidence mode {mode!r}."
        )

    return {
        "complete": complete,
        "evidence_recall": best_group_recall,
        "matched_evidence_ids": sorted(item for item in matched_ids if item),
        "complete_evidence_groups": sorted(complete_groups),
        "required_evidence_groups": required_groups,
    }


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
        question
        for question in questions
        if question.get("answerable") is True
        and question.get("evidence_mode", "all")
        in {"all", "complete_any_one_evidence_group"}
    ]
    ambiguous_questions = [
        question
        for question in questions
        if question.get("answerable") is True
        and question.get("evidence_mode") == "ambiguity_requires_clarification"
    ]
    unanswerable_questions = [
        question for question in questions if question.get("answerable") is False
    ]

    if not primary_questions and not ambiguous_questions and not unanswerable_questions:
        raise ValueError(f"No evaluable questions found in split={split}.")

    question_reports: list[dict[str, Any]] = []
    primary_states: dict[str, dict[int, dict[str, Any]]] = {}

    print(f"\nRunning {split} retrieval evaluation")
    print(f"Questions in split: {len(questions)} | Retrieval top-k: {retrieval_k}")

    pdf_cache = {}
    adjacency_diagnostics = []
    neighbor_expansion_rows = []

    for index, question in enumerate(questions, start=1):
        question_id = question["question_id"]
        print(f"\n[{index}/{len(questions)}] {question_id}: {question['question']}")

        embedding = get_query_embedding(question["question"], cache)
        retrieved = search_similar(embedding, k=retrieval_k)

        mode = question.get("evidence_mode", "all")
        adjacency_result = None

        if (
            retrieval_k >= 10
            and question.get("answerable") is True
            and mode != "ambiguity_requires_clarification"
        ):
            state_at_10 = assess_question_at_k(question, retrieved[:10])

            if not state_at_10["complete"]:
                adjacency_result = diagnose_adjacent_missing_evidence(
                    question=question,
                    retrieved_top10=retrieved[:10],
                    state_at_10=state_at_10,
                    chunk_size=metadata.get("chunk_size"),
                    chunk_overlap=metadata.get("chunk_overlap"),
                    pdf_cache=pdf_cache,
                )
                adjacency_diagnostics.append(
                    {
                        "question_id": question_id,
                        **adjacency_result,
                    }
                )
        neighbor_result = None

        if retrieval_k >= 10 and question.get("answerable") is True:
            if mode != "ambiguity_requires_clarification":
                base_chunks = retrieved[:10]
                base_state = assess_question_at_k(question, base_chunks)

                stride = metadata["chunk_size"] - metadata["chunk_overlap"]
                neighbors = fetch_adjacent_chunks(base_chunks, stride)

                expanded_chunks = base_chunks + neighbors
                expanded_state = assess_question_at_k(question, expanded_chunks)

                neighbor_result = {
                    "base_complete": base_state["complete"],
                    "expanded_complete": expanded_state["complete"],
                    "base_evidence_recall": base_state["evidence_recall"],
                    "expanded_evidence_recall": expanded_state["evidence_recall"],
                    "added_chunk_count": len(neighbors),
                    "added_context_characters": sum(len(c["text"]) for c in neighbors),
                }

                neighbor_expansion_rows.append(
                    {
                        "question_id": question_id,
                        **neighbor_result,
                    }
                )
                # The prefix at rank k is evaluated cumulatively. A complete multi-part
                # answer is successful only when its required passage set is present.
                states_for_question: dict[int, dict[str, Any]] = {}
                for k in k_values:
                    states_for_question[k] = assess_question_at_k(
                        question, retrieved[:k]
                    )

                first_complete_rank = None
                mode = question.get("evidence_mode", "all")
                if (
                    question.get("answerable") is True
                    and mode != "ambiguity_requires_clarification"
                ):
                    for rank in range(1, retrieval_k + 1):
                        state = assess_question_at_k(question, retrieved[:rank])
                        if state["complete"]:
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

                question_report: dict[str, Any] = {
                    "question_id": question_id,
                    "split": split,
                    "category": question.get("category"),
                    "evidence_mode": mode,
                    "answerable": question.get("answerable"),
                    "retrieved_count": len(retrieved),
                    "first_complete_evidence_rank": first_complete_rank,
                    "metrics_at_k": {str(k): states_for_question[k] for k in k_values},
                    "retrieved_chunks": result_rows,
                    "adjacent_chunk_diagnostic_at_10": adjacency_result,
                    "neighbor_expansion_at_10": neighbor_result,
                }

                question_reports.append(question_report)

                if question.get("answerable") is False:
                    print(
                        f"  Unanswerable diagnostic only: retrieved {len(retrieved)} chunks. "
                        "This runner does not score abstention."
                    )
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

            metrics: dict[str, Any] = {}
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
                ambiguity_summary.append(
                    {
                        "question_id": question["question_id"],
                        "minimum_groups_to_establish_ambiguity": detail["metrics_at_k"][
                            str(retrieval_k)
                        ]["required_evidence_groups"],
                        "complete_groups_retrieved_at_top_k": detail["metrics_at_k"][
                            str(retrieval_k)
                        ]["complete_evidence_groups"],
                        "ambiguity_threshold_met": detail["metrics_at_k"][
                            str(retrieval_k)
                        ]["complete"],
                        "note": "Retrieval diagnostic only; clarification response generation is not evaluated.",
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
                    "note": "Abstention correctness is not evaluated by this retrieval-only runner.",
                }
                for question in unanswerable_questions
            ]

            neighbor_summary = None

        if neighbor_expansion_rows:
            count = len(neighbor_expansion_rows)

            baseline_hits = sum(row["base_complete"] for row in neighbor_expansion_rows)
            expanded_hits = sum(
                row["expanded_complete"] for row in neighbor_expansion_rows
            )

            neighbor_summary = {
                "base_cutoff": 10,
                "question_count": count,
                "baseline_complete_hits": baseline_hits,
                "expanded_complete_hits": expanded_hits,
                "baseline_hit_rate": baseline_hits / count,
                "expanded_hit_rate": expanded_hits / count,
                "baseline_mean_evidence_recall": sum(
                    row["base_evidence_recall"] for row in neighbor_expansion_rows
                )
                / count,
                "expanded_mean_evidence_recall": sum(
                    row["expanded_evidence_recall"] for row in neighbor_expansion_rows
                )
                / count,
                "newly_complete_questions": [
                    row["question_id"]
                    for row in neighbor_expansion_rows
                    if not row["base_complete"] and row["expanded_complete"]
                ],
                "mean_added_chunks_per_question": sum(
                    row["added_chunk_count"] for row in neighbor_expansion_rows
                )
                / count,
                "details": neighbor_expansion_rows,
            }

            return {
                "report_generated_at": datetime.now(timezone.utc).isoformat(),
                "evaluation_type": "retrieval_only",
                "split": split,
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
                "adjacent_chunk_diagnostics": {
                    "cutoff": 10,
                    "failed_primary_question_count": len(adjacency_diagnostics),
                    "questions_with_adjacent_missing_chunks": [
                        item["question_id"]
                        for item in adjacency_diagnostics
                        if item.get("has_adjacent_missing_chunk")
                    ],
                    "details": adjacency_diagnostics,
                },
                "neighbor_expansion_experiment": neighbor_summary,
            }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval on exactly one golden-dataset split."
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
