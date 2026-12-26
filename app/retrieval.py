from collections import defaultdict

from app.embeddings import generate_embeddings
from app.vector_store import get_connection, search_similar

# Matches corpus_v1 manifest:
# chunk_size = 500, chunk_overlap = 100.
CHUNK_STRIDE = 400


def retrieve_chunks(question: str, k: int = 3):
    """Original semantic retrieval. Keep this as the baseline."""
    question_embedding = generate_embeddings([{"text": question}])[0]
    return search_similar(question_embedding, k=k)


# def fetch_adjacent_neighbors(seed_chunks: list[dict]) -> list[dict]:
#     """
#     Fetch the immediate previous and next chunks
#     for every semantic retrieval seed.
#     """
#     existing = {(chunk["document_id"], chunk["start_offset"]) for chunk in seed_chunks}

#     targets = {}

#     for rank, chunk in enumerate(seed_chunks, start=1):
#         document_id = chunk.get("document_id")
#         start = chunk.get("start_offset")

#         if document_id is None or not isinstance(start, int):
#             continue

#         for direction, offset in (
#             ("previous", start - CHUNK_STRIDE),
#             ("next", start + CHUNK_STRIDE),
#         ):
#             if offset < 0:
#                 continue

#             key = (document_id, offset)

#             # Avoid retrieving chunks already in semantic results.
#             if key in existing:
#                 continue

#             # Deduplicate neighbors shared by multiple seeds.
#             targets.setdefault(key, []).append(
#                 {
#                     "seed_rank": rank,
#                     "direction": direction,
#                 }
#             )

#     if not targets:
#         return []

#     conditions = " OR ".join(
#         "(c.document_id = %s AND c.start_offset = %s)" for _ in targets
#     )

#     params = [value for key in targets for value in key]

#     with get_connection() as conn:
#         with conn.cursor() as cursor:
#             cursor.execute(
#                 f"""
#                 SELECT
#                     c.id,
#                     c.document_id,
#                     c.source,
#                     c.text,
#                     c.page_numbers,
#                     c.start_offset,
#                     c.end_offset
#                 FROM chunks c
#                 JOIN documents d ON d.id = c.document_id
#                 WHERE d.status = 'active'
#                   AND ({conditions})
#                 """,
#                 params,
#             )

#             rows = cursor.fetchall()

#     found = {
#         (row[1], row[5]): {
#             "id": row[0],
#             "document_id": row[1],
#             "source": row[2],
#             "text": row[3],
#             "page_numbers": row[4],
#             "start_offset": row[5],
#             "end_offset": row[6],
#             "cosine_distance": None,
#             "is_neighbor": True,
#             "neighbor_links": targets[(row[1], row[5])],
#         }
#         for row in rows
#     }

#     return [found[key] for key in targets if key in found]


def _fetch_neighbors(
    seed_chunks: list[dict],
    directions: tuple[tuple[str, int], ...],
) -> list[dict]:
    existing = {(chunk["document_id"], chunk["start_offset"]) for chunk in seed_chunks}

    targets = {}

    for rank, chunk in enumerate(seed_chunks, start=1):
        document_id = chunk.get("document_id")
        start = chunk.get("start_offset")

        if document_id is None or not isinstance(start, int):
            continue

        for direction, delta in directions:
            offset = start + delta

            if offset < 0:
                continue

            key = (document_id, offset)

            if key in existing:
                continue

            targets.setdefault(key, []).append(
                {
                    "seed_rank": rank,
                    "direction": direction,
                }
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
                SELECT
                    c.id,
                    c.document_id,
                    c.source,
                    c.text,
                    c.page_numbers,
                    c.start_offset,
                    c.end_offset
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
            "is_neighbor": True,
            "neighbor_links": targets[(row[1], row[5])],
        }
        for row in rows
    }

    return [found[key] for key in targets if key in found]


NEIGHBOR_MODES = {
    "forward_only": (("next", 1),),
    "symmetric": (("previous", -1), ("next", 1)),
}


def fetch_neighbors(seed_chunks, mode, stride=CHUNK_STRIDE):
    directions = tuple((name, sign * stride) for name, sign in NEIGHBOR_MODES[mode])
    return _fetch_neighbors(seed_chunks, directions)


def fetch_forward_neighbors(seed_chunks: list[dict]) -> list[dict]:
    """Fetch only the immediate next chunk for each semantic seed."""
    return _fetch_neighbors(
        seed_chunks,
        (("next", CHUNK_STRIDE),),
    )


def fetch_adjacent_neighbors(seed_chunks: list[dict]) -> list[dict]:
    """Fetch only the immediate previous and next chunk for each semantic seed."""
    return _fetch_neighbors(
        seed_chunks,
        (
            ("previous", -CHUNK_STRIDE),
            ("next", CHUNK_STRIDE),
        ),
    )


def merge_chunks_by_offsets(chunks: list[dict]) -> list[dict]:
    """Merge overlapping/touching chunks and remove duplicated overlap."""
    by_document = defaultdict(list)
    standalone = []

    for chunk in chunks:
        start = chunk.get("start_offset")
        end = chunk.get("end_offset")

        if not isinstance(start, int) or not isinstance(end, int):
            standalone.append(dict(chunk))
            continue

        by_document[chunk["document_id"]].append(chunk)

    segments = []

    for document_id, document_chunks in by_document.items():
        document_chunks.sort(
            key=lambda chunk: (
                chunk["start_offset"],
                chunk["end_offset"],
            )
        )

        merged = []

        for chunk in document_chunks:
            if not merged or chunk["start_offset"] > merged[-1]["end_offset"]:
                merged.append(
                    {
                        "id": chunk.get("id"),
                        "chunk_ids": [chunk["id"]],
                        "document_id": document_id,
                        "source": chunk["source"],
                        "text": chunk["text"],
                        "page_numbers": list(chunk.get("page_numbers") or []),
                        "start_offset": chunk["start_offset"],
                        "end_offset": chunk["end_offset"],
                        "cosine_distance": chunk.get("cosine_distance"),
                        "neighbor_chunk_ids": (
                            [chunk["id"]] if chunk.get("is_neighbor") else []
                        ),
                    }
                )
                continue

            current = merged[-1]

            overlap = current["end_offset"] - chunk["start_offset"]

            if overlap < len(chunk["text"]):
                current["text"] += chunk["text"][max(0, overlap) :]

            current["end_offset"] = max(
                current["end_offset"],
                chunk["end_offset"],
            )

            current["page_numbers"] = sorted(
                set(current["page_numbers"]) | set(chunk.get("page_numbers") or [])
            )

            current["chunk_ids"].append(chunk["id"])

            if chunk.get("is_neighbor"):
                current["neighbor_chunk_ids"].append(chunk["id"])

            distance = chunk.get("cosine_distance")

            if distance is not None:
                current_distance = current["cosine_distance"]

                if current_distance is None or distance < current_distance:
                    current["cosine_distance"] = distance

        segments.extend(merged)

    return segments + standalone


def expand_symmetric_neighbors(
    seed_chunks: list[dict],
) -> list[dict]:
    """Expand semantic seeds using previous and next neighbors."""
    neighbors = fetch_adjacent_neighbors(seed_chunks)

    return merge_chunks_by_offsets(seed_chunks + neighbors)


def expand_forward_neighbors(
    seed_chunks: list[dict],
) -> list[dict]:
    """Expand semantic seeds using only their next neighbors."""
    neighbors = fetch_forward_neighbors(seed_chunks)

    return merge_chunks_by_offsets(seed_chunks + neighbors)


def retrieve_chunks_with_forward_neighbors(
    question: str,
    k: int = 3,
) -> list[dict]:
    """Retrieve top-3 semantic chunks and expand forward by one chunk."""
    seed_chunks = retrieve_chunks(question, k=k)

    return expand_forward_neighbors(seed_chunks)


def retrieve_chunks_with_symmetric_neighbors(
    question: str,
    k: int = 10,
) -> list[dict]:
    """
    Retrieve top-k semantic chunks and expand them
    using symmetric one-hop adjacency.
    """
    seed_chunks = retrieve_chunks(question, k=k)

    return expand_symmetric_neighbors(seed_chunks)
