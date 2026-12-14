import os

import psycopg
from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector

load_dotenv(override=True)

DATABASE_URL = os.getenv("DATABASE_URL")


def get_connection():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured.")

    conn = psycopg.connect(DATABASE_URL, connect_timeout=5)
    register_vector(conn)
    return conn


def create_document(filename: str) -> int:
    """Create a document record before storing its PDF and chunks."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO documents (filename, status)
                    VALUES (%s, 'processing')
                    RETURNING id
                    """,
                    (filename,),
                )
                document_id = cursor.fetchone()[0]
        return document_id
    except psycopg.errors.UniqueViolation as exc:
        raise FileExistsError(
            f"A document named '{filename}' already exists. "
            "Document replacement is not implemented yet."
        ) from exc


def mark_document_failed(document_id: int) -> None:
    """Mark an ingestion attempt as failed if processing/storage fails."""
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (document_id,),
            )


def store_chunks(
    chunks: list[dict],
    embeddings: list[list[float]],
    document_id: int,
    storage_path: str,
):
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must be the same.")

    if not chunks:
        raise ValueError("Cannot store a document without chunks.")

    with get_connection() as conn:
        with conn.cursor() as cursor:
            # Re-running ingestion for this document replaces only its chunks.
            cursor.execute(
                "DELETE FROM chunks WHERE document_id = %s",
                (document_id,),
            )

            for chunk, embedding in zip(chunks, embeddings):
                cursor.execute(
                    """
                    INSERT INTO chunks (
                        document_id,
                        source,
                        text,
                        page_numbers,
                        start_offset,
                        end_offset,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        document_id,
                        chunk["source"],
                        chunk["text"],
                        chunk["page_numbers"],
                        chunk["start"],
                        chunk["end"],
                        Vector(embedding),
                    ),
                )

            cursor.execute(
                """
                UPDATE documents
                SET storage_path = %s,
                    status = 'active',
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (storage_path, document_id),
            )

            if cursor.rowcount != 1:
                raise LookupError(
                    f"Document {document_id} was not found while completing ingestion."
                )

    return {
        "document_id": document_id,
        "chunks_stored": len(chunks),
    }


def search_similar(query_embedding: list[float], k: int = 3) -> list[dict]:
    if k <= 0:
        return []

    query_vector = Vector(query_embedding)

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    c.id,
                    c.document_id,
                    c.source,
                    c.text,
                    c.page_numbers,
                    c.start_offset,
                    c.end_offset,
                    c.embedding <=> %s AS cosine_distance
                FROM chunks AS c
                JOIN documents AS d ON d.id = c.document_id
                WHERE d.status = 'active'
                ORDER BY c.embedding <=> %s
                LIMIT %s
                """,
                (query_vector, query_vector, k),
            )
            rows = cursor.fetchall()

    relevant_chunks = []

    for row in rows:
        (
            chunk_id,
            document_id,
            source,
            text,
            page_numbers,
            start_offset,
            end_offset,
            cosine_distance,
        ) = row

        relevant_chunks.append(
            {
                "id": chunk_id,
                "document_id": document_id,
                "source": source,
                "text": text,
                "page_numbers": page_numbers,
                "start_offset": start_offset,
                "end_offset": end_offset,
                "cosine_distance": float(cosine_distance),
            }
        )

    return relevant_chunks


def list_documents() -> list[dict]:
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT d.id, d.filename, d.status, d.created_at, COUNT(c.id)
                FROM documents AS d
                LEFT JOIN chunks AS c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """)
            rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "filename": row[1],
            "status": row[2],
            "created_at": row[3].isoformat(),
            "chunks": row[4],
        }
        for row in rows
    ]


def delete_document(document_id: int) -> str | None:
    """Delete a document row (its chunks cascade). Returns the stored PDF path."""
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM documents WHERE id = %s RETURNING storage_path",
                (document_id,),
            )
            row = cursor.fetchone()

    if row is None:
        raise LookupError(f"Document {document_id} not found.")

    return row[0]
