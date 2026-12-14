import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.pdf_processing import extract_pdf_text

MANIFEST_PATH = ROOT_DIR / "eval" / "corpus_v1" / "manifest.json"
PDF_STORAGE_DIR = ROOT_DIR / "storage" / "documents"
REPORT_PATH = ROOT_DIR / "eval" / "negative_evidence_report.json"

CONTEXT_CHARS = 120

# Search patterns grouped by the question they investigate.
# All patterns are case-insensitive regular expressions.

SEARCH_GROUPS = {
    "Q05": {
        "purpose": "Search for attendance and ESE eligibility requirements.",
        "terms": {
            "attendance": r"\battendance\b",
            "75%": r"75\s*%",
            "75 percent": r"\b75\s+percent\b|\b75\s+per\s+cent\b",
            "seventy-five percent": r"\bseventy[\s-]+five\s+percent\b",
            "minimum attendance": r"\bminimum\s+attendance\b",
            "attendance requirement": r"\battendance\s+requirement\b",
            "eligible to appear": r"\beligible\s+to\s+appear\b",
            "eligibility": r"\beligibility\b",
            "detained": r"\bdetained\b",
            "shortage of attendance": r"\bshortage\s+of\s+attendance\b",
        },
    },
    "Q23": {
        "purpose": "Search for JavaScript typeof expressions involving null.",
        "terms": {
            "typeof": r"\btypeof\b",
            "typeof null": r"\btypeof\s*\(?\s*null\s*\)?\b",
            "type of null": r"\btype\s+of\s+null\b",
        },
    },
    "Q31": {
        "purpose": "Search for BGP and autonomous-system routing-loop terminology.",
        "terms": {
            "BGP": r"\bBGP\b",
            "AS_PATH": r"\bAS_PATH\b",
            "AS PATH": r"\bAS[\s_-]+PATH\b",
            "Border Gateway Protocol": r"\bBorder\s+Gateway\s+Protocol\b",
            "autonomous system": r"\bautonomous\s+systems?\b",
            "path vector": r"\bpath[\s-]+vector\b",
            "routing loop": r"\brouting[\s-]+loops?\b",
            "route loop": r"\broute[\s-]+loops?\b",
            "loop prevention": r"\bloop[\s-]+prevention\b",
        },
    },
}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_verified_pages(document: dict) -> dict:
    """Extract and verify PDF pages against the corpus manifest."""
    document_id = document["document_id"]
    filename = document["filename"]
    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf_bytes = pdf_path.read_bytes()

    # Verify original PDF hash.
    actual_pdf_hash = sha256(pdf_bytes)

    if actual_pdf_hash != document["pdf_sha256"]:
        raise ValueError("PDF SHA-256 mismatch")

    full_text, boundaries, page_count = extract_pdf_text(
        pdf_bytes,
        filename,
    )

    if page_count != document["page_count"]:
        raise ValueError("PDF page count mismatch")

    actual_text_hash = sha256(full_text.encode("utf-8"))

    if actual_text_hash != document["extracted_text_sha256"]:
        raise ValueError("Extracted text SHA-256 mismatch")
    
    pages = {}

    for index, (page_number, start) in enumerate(boundaries):
        if index + 1 < len(boundaries):
            end = boundaries[index + 1][1]
        else:
            end = len(full_text)

        pages[page_number] = full_text[start:end].strip()

    return pages

def search_page(
    page_text: str,
    patterns: dict,
    document: dict,
    page_number: int,
) -> dict:
    """Search one page and return all term matches with context."""

    results = {term: [] for term in patterns}

    for term, pattern in patterns.items():

        for match in re.finditer(
            pattern,
            page_text,
            flags=re.IGNORECASE,
        ):

            start = max(0, match.start() - CONTEXT_CHARS)
            end = min(len(page_text), match.end() + CONTEXT_CHARS)

            results[term].append(
                {
                    "document_id": document["document_id"],
                    "filename": document["filename"],
                    "page": page_number,
                    "matched_text": match.group(),
                    "context": page_text[start:end].replace("\n", " "),
                }
            )

    return results


def build_report(manifest: dict) -> dict:
    """Search all manifest PDFs and build a machine-readable report."""

    documents = manifest["documents"]

    # Store verification status for every manifest document.
    document_status = []

    # Store matches separately for each document and question.
    document_hits = {}

    print("\n" + "=" * 75)
    print("CORPUS-WIDE NEGATIVE EVIDENCE SEARCH")
    print("=" * 75)

    print(f"Corpus version: {manifest['corpus_version']}")
    print(f"Manifest documents: {len(documents)}")

    for document in documents:

        document_id = document["document_id"]
        filename = document["filename"]
        document_key = str(document_id)

        print("\n" + "-" * 75)
        print(f"Document ID: {document_id}")
        print(f"Filename: {filename}")

        try:
            pages = extract_verified_pages(document)

            # Initialize all question and term counters.
            document_hits[document_key] = {
                question_id: {term: [] for term in config["terms"]}
                for question_id, config in SEARCH_GROUPS.items()
            }

            for page_number, page_text in pages.items():

                for question_id, config in SEARCH_GROUPS.items():

                    matches = search_page(
                        page_text,
                        config["terms"],
                        document,
                        page_number,
                    )

                    for term, hits in matches.items():
                        document_hits[document_key][question_id][term].extend(hits)

            document_status.append(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "manifest_status": document.get("status"),
                    "verified": True,
                    "page_count": document["page_count"],
                    "pages_with_extractable_text": len(pages),
                }
            )

            print(
                f"[PASS] Verified and searched {len(pages)} "
                f"pages across all three questions."
            )

        except Exception as exc:

            document_status.append(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "manifest_status": document.get("status"),
                    "verified": False,
                    "error": str(exc),
                }
            )

            print(f"[FAIL] {exc}")

    # Aggregate results question by question.
    question_reports = {}

    for question_id, config in SEARCH_GROUPS.items():

        print("\n" + "=" * 75)
        print(f"SEARCH RESULTS: {question_id}")
        print("=" * 75)

        term_reports = {}

        for term, pattern in config["terms"].items():

            all_hits = []

            for document_key in document_hits:

                all_hits.extend(document_hits[document_key][question_id][term])

            matching_documents = sorted({hit["document_id"] for hit in all_hits})

            term_reports[term] = {
                "pattern": pattern,
                "total_occurrences": len(all_hits),
                "documents_with_matches": matching_documents,
                "hits": all_hits,
            }

            print(f"\n[{term}] Matches: {len(all_hits)}")
            print(f"Documents: {matching_documents}")

            for hit in all_hits:

                print(
                    f"  Document: {hit['document_id']}"
                    f" | Page: {hit['page']}"
                    f" | Match: {hit['matched_text']}"
                )

                print(f"  Context: {hit['context']}\n")

        question_reports[question_id] = {
            "purpose": config["purpose"],
            "documents_searched": sum(
                1 for item in document_status if item["verified"]
            ),
            "terms": term_reports,
        }

    # Build final summary.
    successfully_searched = sum(1 for item in document_status if item["verified"])

    failed_documents = [item for item in document_status if not item["verified"]]

    report = {
        "report_generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_version": manifest["corpus_version"],
        "manifest_git_commit_sha": manifest.get("git_commit_sha"),
        "summary": {
            "manifest_document_count": len(documents),
            "successfully_searched": successfully_searched,
            "failed_document_count": len(failed_documents),
            "search_complete": len(failed_documents) == 0,
        },
        "documents": document_status,
        "questions": question_reports,
    }

    return report


def main() -> int:

    try:
        manifest = load_json(MANIFEST_PATH)

        if not manifest.get("documents"):
            raise ValueError("Manifest contains no documents.")

        report = build_report(manifest)

        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

        with open(REPORT_PATH, "w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )
            file.write("\n")

        print("\n" + "=" * 75)
        print("CORPUS SEARCH SUMMARY")
        print("=" * 75)

        print(f"Manifest documents: {report['summary']['manifest_document_count']}")
        print(f"Successfully searched: {report['summary']['successfully_searched']}")
        print(f"Failed documents: {report['summary']['failed_document_count']}")
        print(f"Search complete: {report['summary']['search_complete']}")

        print(f"\nJSON report saved to: {REPORT_PATH}")

        if report["summary"]["failed_document_count"] > 0:
            print("\n[WARNING] Search incomplete. Inspect failed documents.")
            return 1

        print("\n[PASS] All manifest documents were verified and searched.")
        return 0

    except Exception as exc:
        print(f"\n[FATAL ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
