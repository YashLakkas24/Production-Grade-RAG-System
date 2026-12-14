import hashlib
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.pdf_processing import extract_pdf_text

MANIFEST_PATH = ROOT_DIR / "eval" / "corpus_v1" / "manifest.json"
PDF_STORAGE_DIR = ROOT_DIR / "storage" / "documents"

SEARCH_TERMS = {
    "attendance": r"attendance",
    "75%": r"75\s*%",
    "BGP": r"\bBGP\b",
    "AS_PATH": r"\bAS_PATH\b",
}

CONTEXT_CHARS = 120


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_manifest() -> dict:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_pages(document: dict) -> dict:
    """
    Extract pages using the same function as ingestion.
    Verify PDF and extracted-text hashes against manifest.
    """

    document_id = document["document_id"]
    filename = document["filename"]

    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf_bytes = pdf_path.read_bytes()

    # Verify PDF identity.
    actual_pdf_hash = sha256(pdf_bytes)

    if actual_pdf_hash != document["pdf_sha256"]:
        raise ValueError("PDF SHA-256 mismatch")

    # Use the shared ingestion extractor.
    full_text, boundaries, page_count = extract_pdf_text(
        pdf_bytes,
        filename,
    )

    if page_count != document["page_count"]:
        raise ValueError("PDF page count mismatch")

    # Verify extracted text identity.
    actual_text_hash = sha256(full_text.encode("utf-8"))

    if actual_text_hash != document["extracted_text_sha256"]:
        raise ValueError("Extracted text SHA-256 mismatch")

    # Reconstruct individual pages.
    pages = {}

    for index, (page_number, start) in enumerate(boundaries):

        if index + 1 < len(boundaries):
            end = boundaries[index + 1][1]
        else:
            end = len(full_text)

        pages[page_number] = full_text[start:end].strip()

    return pages


def search_document(document: dict, patterns: dict) -> dict:
    """Search every extracted page for all requested terms."""

    pages = extract_pages(document)

    results = {term: [] for term in patterns}

    for page_number, page_text in pages.items():

        for term, pattern in patterns.items():

            for match in re.finditer(
                pattern,
                page_text,
                flags=re.IGNORECASE,
            ):

                start = max(0, match.start() - CONTEXT_CHARS)
                end = min(
                    len(page_text),
                    match.end() + CONTEXT_CHARS,
                )

                results[term].append(
                    {
                        "page": page_number,
                        "match": match.group(),
                        "context": page_text[start:end].replace("\n", " "),
                    }
                )

    return results


def main():

    manifest = load_manifest()
    documents = manifest["documents"]

    totals = {term: 0 for term in SEARCH_TERMS}

    documents_with_hits = {term: set() for term in SEARCH_TERMS}

    failed_documents = []

    print("=" * 75)
    print("CORPUS-WIDE NEGATIVE EVIDENCE SEARCH")
    print("=" * 75)

    print(f"Corpus version: {manifest['corpus_version']}")
    print(f"Manifest documents: {len(documents)}")
    print(f"Search terms: {', '.join(SEARCH_TERMS)}")

    for document in documents:

        document_id = document["document_id"]
        filename = document["filename"]

        print("\n" + "=" * 75)
        print(f"Document ID: {document_id}")
        print(f"Filename: {filename}")
        print("=" * 75)

        try:
            results = search_document(document, SEARCH_TERMS)

        except Exception as exc:
            print(f"[ERROR] Could not verify/search document: {exc}")

            failed_documents.append(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "error": str(exc),
                }
            )

            continue

        for term, hits in results.items():

            print(f"\n[{term}] Matches: {len(hits)}")

            totals[term] += len(hits)

            if hits:
                documents_with_hits[term].add(document_id)

                for hit in hits:

                    print(
                        f"\n  Page: {hit['page']}"
                        f"\n  Matched: {hit['match']}"
                        f"\n  Context: {hit['context']}"
                    )

            else:
                print("  No matches found.")

    # Final summary.
    print("\n" + "=" * 75)
    print("CORPUS SEARCH SUMMARY")
    print("=" * 75)

    for term in SEARCH_TERMS:

        print(f"\nTerm: {term}")
        print(f"Total occurrences: {totals[term]}")
        print(
            "Documents containing matches:",
            sorted(documents_with_hits[term]),
        )

        if totals[term] == 0:
            print("[NO MATCHES FOUND IN VERIFIED DOCUMENTS]")

    print("\n" + "=" * 75)
    print("SEARCH COMPLETENESS")
    print("=" * 75)

    print(f"Manifest documents: {len(documents)}")
    print(f"Successfully searched: {len(documents) - len(failed_documents)}")
    print(f"Failed documents: {len(failed_documents)}")

    if failed_documents:
        print("\n[WARNING] Corpus search is incomplete.")

        for document in failed_documents:
            print(
                f"Document {document['document_id']}: "
                f"{document['filename']} - {document['error']}"
            )
    else:
        print("\n[PASS] Every manifest document was verified and searched.")


if __name__ == "__main__":
    main()
