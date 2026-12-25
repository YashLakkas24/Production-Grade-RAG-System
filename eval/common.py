"""Shared helpers for retrieval evaluation and experiment scripts."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.embeddings import generate_embeddings  # noqa: E402

DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.json"
MANIFEST_PATH = ROOT_DIR / "eval" / "corpus_v1" / "manifest.json"
EMBEDDING_MODEL = "text-embedding-3-small"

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


def compute_stride(metadata: dict[str, Any]) -> int:
    """Compute chunk stride from manifest metadata and fail on invalid config."""
    chunk_size = metadata.get("chunk_size")
    chunk_overlap = metadata.get("chunk_overlap")
    if (
        not isinstance(chunk_size, int)
        or not isinstance(chunk_overlap, int)
        or chunk_size <= 0
        or not 0 <= chunk_overlap < chunk_size
    ):
        raise ValueError(
            f"Invalid chunk config: size={chunk_size!r}, overlap={chunk_overlap!r}"
        )
    return chunk_size - chunk_overlap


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


def group_evidence(evidence: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, item in enumerate(evidence):
        group_id = (
            item.get("evidence_group_id") or item.get("evidence_id") or str(index)
        )
        groups[str(group_id)].append(item)
    return dict(groups)


def build_retrieved_segments(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join retrieved chunks only when their original character offsets touch."""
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
