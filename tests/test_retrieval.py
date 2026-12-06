import json

from app.retrieval import retrieve_chunks
from pathlib import Path

from app.embeddings import generate_embeddings
from app.vector_store import search_similar

BASE_DIR = Path(__file__).parent
QUESTIONS_PATH = BASE_DIR / "retrieval_questions.json"
CACHE_PATH = BASE_DIR / ".query_embedding_cache.json"

EMBEDDING_MODEL = "text-embedding-3-small"
K_VALUES = (1, 3, 5, 10)
RETRIEVAL_K = max(K_VALUES)


def normalize(text: str) -> str:
    """Normalize case and whitespace before matching evidence."""
    return " ".join(text.casefold().split())


def load_embedding_cache() -> dict:
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as file:
            cache = json.load(file)

        if cache.get("model") == EMBEDDING_MODEL:
            return cache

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
