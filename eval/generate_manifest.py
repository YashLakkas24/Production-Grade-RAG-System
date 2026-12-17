import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path
import pypdf

from app.pdf_processing import extract_pdf_text
from app.vector_store import get_connection
import argparse
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent

CORPUS_VERSION = "corpus_v1"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
CHUNKER_VERSION = "character-window-v1"

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

MANIFEST_PATH = ROOT_DIR / "eval" / CORPUS_VERSION / "manifest.json"

# --------------------------------------------------
# Fields used for corpus integrity comparison
# --------------------------------------------------

# These fields describe the frozen corpus.
# Volatile Git metadata and freeze_date are intentionally excluded.

IDENTITY_FIELDS = [
    "corpus_version",
    "chunk_size",
    "chunk_overlap",
    "chunker_version",
    "embedding_model",
    "embedding_dimension",
    "pypdf_version",
]

DOCUMENT_IDENTITY_FIELDS = [
    "document_id",
    "filename",
    "status",
    "pdf_sha256",
    "page_count",
    "chunk_count",
    "extracted_text_sha256",
]

MISSING = object()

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
                "status": document["status"],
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


def load_existing_manifest() -> dict:
    """Load the currently frozen manifest."""

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Frozen manifest not found: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if not isinstance(manifest, dict):
        raise ValueError("Existing manifest must contain a JSON object.")

    return manifest


# --------------------------------------------------
# Comparison helpers
# --------------------------------------------------


def format_value(value) -> str:
    """Format values for readable comparison output."""

    if value is MISSING:
        return "<missing>"

    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def compare_value(expected, actual, path: str) -> list[str]:
    """Compare two values and report differences."""

    if expected == actual:
        return []

    return [
        f"{path}: frozen={format_value(expected)}," f"current={format_value(actual)} "
    ]


def index_documents(manifest: dict, label: str) -> dict:
    """Index documents by their database IDs."""

    documents = manifest.get("documents")

    if not isinstance(documents, list):
        raise ValueError(f"{label} manifest has an invalid documents field.")

    indexed = {}

    for document in documents:
        if not isinstance(document, dict):
            raise ValueError(f"{label} manifest contains an invalid document entry.")

        document_id = document.get("document_id", MISSING)

        if document_id is MISSING:
            raise ValueError(
                f"{label} manifest contains a document without document_id."
            )

        key = str(document_id)

        if key in indexed:
            raise ValueError(f"{label} manifest contains duplicate document ID: {key}")

        indexed[key] = document

    return indexed


# --------------------------------------------------
# Manifest comparison
# --------------------------------------------------


def compare_manifests(existing: dict, current: dict) -> list[str]:
    """
    Compare the current corpus against the frozen manifest.

    Ignore volatile metadata:
        - freeze_date
        - git_commit_sha
        - git_working_tree_dirty
    """

    differences = []

    for field in IDENTITY_FIELDS:
        expected = existing.get(field, MISSING)
        actual_value = current.get(field, MISSING)

        differences.extend(compare_value(expected, actual_value, field))

    old_documents = index_documents(existing, "Frozen")

    new_documents = index_documents(current, "Current")

    old_ids = set(old_documents)
    new_ids = set(new_documents)

    for document_id in sorted(old_ids - new_ids):
        filename = old_documents[document_id].get("filename", "<unknown>")

        differences.append(f"Removed document: ID={document_id}, filename={filename}")

    for document_id in sorted(new_ids - old_ids):
        filename = new_documents[document_id].get(
            "filename",
            "<unknown>",
        )

        differences.append(f"Added document: ID={document_id}, filename={filename}")

    for document_id in sorted(old_ids & new_ids):
        old_document = old_documents[document_id]
        new_document = new_documents[document_id]

        filename = old_document.get(
            "filename",
            document_id,
        )

        for field in DOCUMENT_IDENTITY_FIELDS:
            expected = old_document.get(field, MISSING)
            actual = new_document.get(field, MISSING)

            differences.extend(
                compare_value(
                    expected,
                    actual,
                    f"documents[{filename}].{field}",
                )
            )

    return differences


# --------------------------------------------------
# Atomic manifest writing
# --------------------------------------------------


def write_manifest(manifest: dict) -> None:
    """Write a manifest using an atomic replacement."""

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = MANIFEST_PATH.with_suffix(MANIFEST_PATH.suffix + ".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                manifest,
                file,
                indent=2,
                ensure_ascii=False,
            )
            file.write("\n")

        temporary_path.replace(MANIFEST_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


# --------------------------------------------------
# Summary
# --------------------------------------------------
def print_manifest_summary(manifest: dict) -> None:

    total_chunks = sum(document["chunk_count"] for document in manifest["documents"])

    print(f"Output: {MANIFEST_PATH}")
    print(f"Corpus version: {manifest['corpus_version']}")
    print(f"Documents: {len(manifest['documents'])}")
    print(f"Total chunks: {total_chunks}")
    print(f"Freeze date: {manifest['freeze_date']}")
    print(
        "Git working tree dirty:",
        manifest["git_working_tree_dirty"],
    )


def main():

    # def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate or verify the corpus manifest."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check",
        action="store_true",
        help="Verify current corpus against existing manifest",
    )
    modes.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing manifest",
    )

    args = parser.parse_args()
    if args.check:
        try:
            existing = load_existing_manifest()
            current = generate_manifest()

            differences = compare_manifests(existing, current)

            print("\n" + "=" * 60)
            print("CORPUS INTEGRITY CHECK")
            print("=" * 60)

            if differences:
                print("\n[FAIL] Corpus drift detected!\n")

                for difference in differences:
                    print(f"- {difference}")

                print("\nThe frozen manifest was NOT modified.")

                return 1

            print("\n[PASS] Corpus matches the frozen manifest.")
            print("No integrity differences detected.")
            print("The frozen manifest was NOT modified.")

            return 0

        except Exception as exc:
            print(
                f"\n[ERROR] Integrity check failed: {exc}",
                file=sys.stderr,
            )
            return 1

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

    # GENERATION MODE
    # ----------------------------------------------

    if MANIFEST_PATH.exists() and not args.force:
        print("[REFUSED] Manifest already exists.")
        print("Use --check to validate or --force to regenerate.")
        return 1

    try:
        manifest = generate_manifest()

        write_manifest(manifest)

        print("\nManifest generated successfully.")
        print_manifest_summary(manifest)

        return 0

    except Exception as exc:

        print(
            f"\n[ERROR] Manifest generation failed: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise (SystemExit(main()))
