import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path
import pypdf

from app.pdf_processing import extract_pdf_text
from app.vector_store import get_connection

ROOT_DIR = Path(__file__).resolve().parent.parent

CORPUS_VERSION = "corpus_v1"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
CHUNKER_VERSION = "character-window-v1"

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

MANIFEST_PATH = ROOT_DIR / "eval" / CORPUS_VERSION / "manifest.json"


# --------------------------------------------------
# Hashing
# --------------------------------------------------


def calculate_sha256(content: bytes) -> str:
    """Calculate SHA-256 of byte content."""
    return hashlib.sha256(content).hexdigest()


def calculate_text_hash(text: str) -> str:
    """Calculate SHA-256 of extracted text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------
# Database
# --------------------------------------------------
def get_active_documents() -> list[dict]:
    """Fetch all active documents and their chunk counts from PostgreSQL."""

    query = """
        SELECT
            d.id,
            d.filename,
            d.storage_path,
            d.status,
            COUNT(c.id) AS chunk_count
        FROM documents d
        LEFT JOIN chunks c
            ON c.document_id = d.id
        WHERE d.status = 'active'
        GROUP BY
            d.id,
            d.filename,
            d.storage_path,
            d.status
        ORDER BY d.id;
    """

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()

        return [
            {
                "document_id": row[0],
                "filename": row[1],
                "storage_path": row[2],
                "status": row[3],
                "chunk_count": row[4],
            }
            for row in rows
        ]

    finally:
        connection.close()


# --------------------------------------------------
# Git metadata
# --------------------------------------------------


def get_git_metadata() -> dict:
    """Capture the current Git commit and working-tree status."""

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    return {"git_commit_sha": commit, "git_working_tree_dirty": bool(status)}


# --------------------------------------------------
# Manifest generation
# --------------------------------------------------


def generate_manifest() -> dict:
    """Generate the corpus manifest from active database documents."""

    documents = get_active_documents()

    if not documents:
        raise RuntimeError("No active documents found")

    storage_root = (ROOT_DIR / "storage" / "documents").resolve()

    manifest_documents = []

    for document in documents:
        filename = document["filename"]

        pdf_path = (ROOT_DIR / document["storage_path"]).resolve()

        try:
            pdf_path.relative_to(storage_root)
        except ValueError as exc:
            raise ValueError(f"Invalid storage path for {filename}:{pdf_path}") from exc

        if not pdf_path.is_file():
            raise FileExistsError(f"PDF not found for {filename}:{pdf_path}")

        pdf_bytes = pdf_path.read_bytes()

        pdf_hash = calculate_sha256(pdf_bytes)

        full_text, _, page_count = extract_pdf_text(pdf_bytes, filename)

        if not full_text.strip():
            raise ValueError(f"No extractable text found in {filename}")

        text_hash = calculate_text_hash(full_text)

        manifest_documents.append(
            {
                "filename": filename,
                "document_id": document["document_id"],
                "status":document["status"],
                "pdf_sha256": pdf_hash,
                "page_count": page_count,
                "chunk_count": document["chunk_count"],
                "extracted_text_sha256": text_hash,
            }
        )

        print(f"Processed: {filename}")

    git_metadata = get_git_metadata()

    manifest = {
        "corpus_version": CORPUS_VERSION,
        "freeze_date": date.today().isoformat(),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunker_version": CHUNKER_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "pypdf_version": pypdf.__version__,
        **git_metadata,
        "documents": manifest_documents,
    }

    return manifest


def main():
    manifest = generate_manifest()

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )
        file.write("\n")

    total_chunks = sum(document["chunk_count"] for document in manifest["documents"])

    print("\nManifest generated successfully.")
    print(f"Output: {MANIFEST_PATH}")
    print(f"Corpus version: {manifest['corpus_version']}")
    print(f"Documents: {len(manifest['documents'])}")
    print(f"Total chunks: {total_chunks}")
    print(f"Freeze date: {manifest['freeze_date']}")
    print(
        "Git working tree dirty:",
        manifest["git_working_tree_dirty"],
    )


if __name__ == "__main__":
    main()
