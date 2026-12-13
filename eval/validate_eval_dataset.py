import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from app.pdf_processing import extract_pdf_text

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.json"
MANIFEST_PATH = ROOT_DIR / "eval" / "corpus_v1" / "manifest.json"
PDF_STORAGE_DIR = ROOT_DIR / "storage" / "documents"


def calculate_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def normalize_text(text: str) -> str:
    """
    Normalize harmless formatting differences between
    evidence text and text extracted from the PDF.
    """

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")

    # Join words split by line breaks.

    text = re.sub(r"(?<=[A-Za-z])\n(?=[a-z])", "", text)

    # Collapse remaining whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    # Remove inconsistent whitespace around punctuation.
    text = re.sub(r"\s*([,.;:!?])\s*", r"\1", text)
    return text.strip()


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_and_validate_pdf(document: dict) -> dict:
    """
    Verify the PDF against the manifest and extract
    its text page by page.

    Returns:
        {
            "pages": {page_number: extracted_text},
            "page_count": int
        }
    """

    document_id = document["document_id"]
    filename = document["filename"]

    # Ingestion stores PDFs using their database ID.
    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF missing for document ID {document_id}: {pdf_path}"
        )

    pdf_bytes = pdf_path.read_bytes()

    # Verify original PDF identity.
    actual_pdf_hash = calculate_sha256(pdf_bytes)
    expected_pdf_hash = document["pdf_sha256"]

    if actual_pdf_hash != expected_pdf_hash:
        raise ValueError(
            f"PDF SHA-256 mismatch for document ID {document_id} "
            f"({filename}). The PDF differs from the manifest."
        )

    # Use exactly the same extractor as ingestion.
    full_text, page_boundaries, page_count = extract_pdf_text(
        pdf_bytes,
        filename,
    )

    if page_count != document["page_count"]:
        raise ValueError(
            f"Page count mismatch for {filename}: "
            f"manifest={document['page_count']}, actual={page_count}"
        )

    # Verify extracted text identity.
    actual_text_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()

    expected_text_hash = document["extracted_text_sha256"]

    if actual_text_hash != expected_text_hash:
        raise ValueError(
            f"Extracted text SHA-256 mismatch for {filename}. "
            "Check the PDF or pypdf extraction version."
        )

    # Reconstruct individual page text using the offsets
    # returned by the shared PDF extractor.
    pages = {}

    for index, (page_number, start) in enumerate(page_boundaries):

        if index + 1 < len(page_boundaries):
            end = page_boundaries[index + 1][1]
        else:
            end = len(full_text)

        pages[page_number] = full_text[start:end].strip()

    return {
        "pages": pages,
        "page_count": page_count,
    }


def validate_dataset() -> int:

    dataset = load_json(DATASET_PATH)
    manifest = load_json(MANIFEST_PATH)

    errors = []
    warnings = []

    # Check corpus version.
    dataset_corpus_version = dataset.get("corpus_version")

    if dataset_corpus_version is not None and dataset_corpus_version != manifest.get(
        "corpus_version"
    ):
        errors.append("Dataset corpus_version does not match manifest corpus_version.")

    # Build document lookup.
    manifest_documents = {
        document["document_id"]: document for document in manifest["documents"]
    }

    validated_pdfs = {}

    # Validate all manifest PDFs once.
    print("\nValidating manifest PDFs...\n")

    for document_id, document in manifest_documents.items():

        try:
            validated_pdfs[document_id] = load_and_validate_pdf(document)

            print(f"[PASS] Document {document_id}: " f"{document['filename']}")

        except Exception as exc:
            errors.append(str(exc))
            print(f"[FAIL] Document {document_id}: {exc}")

    # Validate questions.
    questions = dataset.get("questions", [])

    if not questions:
        errors.append("Golden dataset contains no questions.")

    question_ids = set()
    evidence_ids = set()

    total_evidence = 0
    validated_evidence = 0

    print("\nValidating golden dataset evidence...\n")

    for question in questions:

        question_id = question.get("question_id")

        if not question_id:
            errors.append("Question found without question_id.")
            continue

        if question_id in question_ids:
            errors.append(f"Duplicate question_id: {question_id}")

        question_ids.add(question_id)

        evidence_items = question.get("evidence", [])

        if not isinstance(evidence_items, list):
            errors.append(f"{question_id}: evidence must be a list.")
            continue

        # Empty evidence is valid only for unanswerable questions.
        if not evidence_items:
            if (
                question.get("answerable") is not False
                or question.get("expected_answer") is not None
            ):
                errors.append(
                    f"{question_id}: empty evidence requires "
                    "answerable=false and expected_answer=null."
                )
            else:
                warnings.append(f"{question_id}: intentionally has no evidence.")

            continue

        if question.get("answerable") is not True:
            errors.append(f"{question_id}: evidence exists but answerable is not true.")

        for evidence in evidence_items:

            total_evidence += 1

            evidence_id = evidence.get("evidence_id")
            document_id = evidence.get("document_id")
            filename = evidence.get("filename")
            page_number = evidence.get("pdf_page")
            evidence_text = evidence.get("evidence_text")

            if not evidence_id:
                errors.append(f"{question_id}: evidence item has no evidence_id.")
                continue

            if evidence_id in evidence_ids:
                errors.append(f"Duplicate evidence_id: {evidence_id}")

            evidence_ids.add(evidence_id)

            # Check document identity.
            document = manifest_documents.get(document_id)

            if document is None:
                errors.append(
                    f"{question_id}/{evidence_id}: "
                    f"document_id {document_id} is missing from manifest."
                )
                continue

            if filename != document["filename"]:
                errors.append(
                    f"{question_id}/{evidence_id}: filename mismatch. "
                    f"Expected '{document['filename']}', got '{filename}'."
                )
                continue

            if document.get("status") != "active":
                errors.append(
                    f"{question_id}/{evidence_id}: "
                    f"document {document_id} is not active."
                )
                continue

            # Check PDF availability and page bounds.
            pdf_data = validated_pdfs.get(document_id)

            if pdf_data is None:
                errors.append(
                    f"{question_id}/{evidence_id}: " "PDF could not be validated."
                )
                continue

            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number < 1
                or page_number > pdf_data["page_count"]
            ):
                errors.append(
                    f"{question_id}/{evidence_id}: " f"invalid PDF page {page_number}."
                )
                continue

            if not isinstance(evidence_text, str) or not evidence_text.strip():
                errors.append(f"{question_id}/{evidence_id}: evidence_text is empty.")
                continue

            page_text = pdf_data["pages"].get(page_number)

            if page_text is None:
                errors.append(
                    f"{question_id}/{evidence_id}: "
                    f"page {page_number} has no extractable text."
                )
                continue

            # Compare normalized text, not raw whitespace.
            expected = normalize_text(evidence_text)
            actual = normalize_text(page_text)

            if expected not in actual:
                print("\n--- EVIDENCE DEBUG ---")
                print(f"Question: {question_id}")
                print(f"Evidence ID: {evidence_id}")
                print(f"Filename: {filename}")
                print(f"Page: {page_number}")

                print("\nGolden dataset evidence:")
                print(repr(evidence_text))

                print("\nActual extracted page text:")
                print(repr(page_text))
                print("--- END DEBUG ---\n")
                errors.append(
                    f"{question_id}/{evidence_id}: evidence text "
                    f"not found on page {page_number} of '{filename}'."
                )
                continue

            validated_evidence += 1

    # --------------------------------------------------
    # Report
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("GOLDEN DATASET VALIDATION REPORT")
    print("=" * 55)

    print(f"Corpus version: {manifest['corpus_version']}")
    print(f"Manifest documents: {len(manifest_documents)}")
    print(f"Questions: {len(questions)}")
    print(f"Evidence passages: {total_evidence}")
    print(f"Validated evidence passages: {validated_evidence}")
    print(f"Warnings: {len(warnings)}")
    print(f"Errors: {len(errors)}")

    if warnings:
        print("\nWARNINGS:")

        for warning in warnings:
            print(f"[WARNING] {warning}")

    if errors:
        print("\nERRORS:")

        for error in errors:
            print(f"[ERROR] {error}")

        print("\nValidation FAILED.")
        return 1

    print("\nValidation PASSED.")
    print("All evidence passages match their specified PDF pages.")

    return 0


if __name__ == "__main__":
    sys.exit(validate_dataset())
