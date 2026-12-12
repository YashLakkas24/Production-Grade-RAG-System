import json

from app.retrieval import retrieve_chunks
from pathlib import Path

from app.embeddings import generate_embeddings
from app.vector_store import search_similar

ROOT_DIR = Path(__file__).resolve().parent.parent

GOLDEN_DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.json"

MANIFEST_PATH = ROOT_DIR / "eval" / "corpus_v1" / "manifest.json"

CACHE_PATH = Path(__file__).resolve().parent / "query_embedding_cache.json"

EMBEDDING_MODEL = "text-embedding-3-small"

K_VALUES = (1, 3, 5, 10)
RETRIEVAL_K = max(K_VALUES)


def normalize(text: str) -> str:
    """Normalize case and whitespace before matching evidence."""
    return " ".join(text.casefold().split())


def load_golden_dataset() -> list[dict]:
    """Load questions from the golden dataset and verify corpus version."""

    if not GOLDEN_DATASET_PATH.exists():
        raise FileNotFoundError(f"Golden dataset not found: {GOLDEN_DATASET_PATH}")

    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    dataset_version = dataset.get("corpus_version")
    manifest_version = manifest.get("corpus_version")

    if dataset_version != manifest_version:
        raise ValueError(
            f"Corpus version mismatch. "
            f"Dataset: {dataset_version}, "
            f"Manifest: {manifest_version}"
        )

    questions = dataset.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError("Golden dataset contains no questions.")

    for item in questions:
        if item.get("answerable") is True and not item.get("evidence"):
            raise ValueError(
                f"{item.get('question_id')} is answerable but has no evidence."
            )

        if item.get("answerable") is False and item.get("evidence"):
            raise ValueError(
                f"{item.get('question_id')} is unanswerable but contains evidence."
            )

    return questions


def load_embedding_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as file:
                cache = json.load(file)

            if cache.get("model") == EMBEDDING_MODEL:
                return cache
        except json.JSONDecodeError:
            print("Embedding cache is invalid. Creating a new cache.")

    return {"model": EMBEDDING_MODEL, "embeddings": {}}


def get_query_embedding(question: str, cache: dict) -> list[float]:
    """Reuse a saved embedding, generating one only on a cache miss."""
    if question in cache["embeddings"]:
        print("Embedding cache: HIT")
        return cache["embeddings"][question]

    print("Embedding cache: MISS - calling embedding API")
    embedding = generate_embeddings([{"text": question}])[0]

    cache["embeddings"][question] = embedding

    with open(CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump(cache, file)

    return embedding


def get_matching_evidence(chunk: dict, item: dict) -> list[str]:
    """
    Check whether a retrieved chunk matches any evidence passage
    belonging to the question.

    The first 80 characters are used as an anchor because some
    golden evidence passages are longer than the 500-character
    retrieval chunk size.
    """

    chunk_source = normalize(chunk.get("source", ""))
    chunk_text = normalize(chunk.get("text", ""))

    matched_evidence_ids = []

    for evidence in item.get("evidence", []):
        expected_filename = normalize(evidence.get("filename", ""))

        if chunk_source != expected_filename:
            continue

        evidence_text = evidence.get("evidence_text", "")
        evidence_anchor = normalize(evidence_text[:80])

        if evidence_anchor and evidence_anchor in chunk_text:
            matched_evidence_ids.append(evidence["evidence_id"])

    return matched_evidence_ids


def is_relevant(chunk: dict, item: dict) -> bool:
    if normalize(chunk["source"]) != normalize(item["expected_source"]):
        return False

    chunk_text = normalize(chunk["text"])

    return any(
        normalize(evidence) in chunk_text for evidence in item["relevant_evidence"]
    )


def main():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        raise ValueError("The evaluation dataset is empty.")

    cache = load_embedding_cache()

    hit_counts = {k: 0 for k in K_VALUES}
    reciprocal_rank_sum = 0.0

    for item in questions:
        question = item["question"]

        print("\n" + "=" * 70)
        print(f"QUESTION:{question}")
        print("=" * 70)

        embedding = get_query_embedding(question, cache)
        results = search_similar(embedding, k=RETRIEVAL_K)

        first_relevant_rank = None
        relevant_chunk = None

        for rank, chunk in enumerate(results, start=1):
            if is_relevant(chunk, item):
                first_relevant_rank = rank
                relevant_chunk = chunk
                break

        if first_relevant_rank is None:
            print(f"Relevant evidence not found in top{RETRIEVAL_K}.")
        else:
            print(f"First relevant rank:{first_relevant_rank}")
            print(f"Chunk ID:{relevant_chunk['id']}")
            print(f"Distance: {relevant_chunk['cosine_distance']:.4f}")
            print("Full relevant chunk:")
            print(relevant_chunk["text"])

            print("Expected evidence:")
            print(item["relevant_evidence"])

            reciprocal_rank_sum += 1 / first_relevant_rank

        for k in K_VALUES:
            if first_relevant_rank is not None and first_relevant_rank <= k:
                hit_counts[k] += 1

    total_questions = len(questions)

    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 70)

    for k in K_VALUES:
        hit_rate = hit_counts[k] / total_questions
        print(f"Hit@{k}:{hit_rate:.2%}" f"({hit_counts[k]}/{total_questions})")

    mrr = reciprocal_rank_sum / total_questions
    print(f"MRR: {mrr:.4f}")


if __name__ == "__main__":
    main()
