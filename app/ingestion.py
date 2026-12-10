import logging
from bisect import bisect_right
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException, UploadFile
from pypdf import PdfReader

from app.embeddings import generate_embeddings
from app.vector_store import (
    create_document,
    mark_document_failed,
    store_chunks,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_STORAGE_DIR = PROJECT_ROOT / "storage" / "documents"


async def extract_text(file: UploadFile):
    # Never use the client-provided filename as a filesystem path.
    supplied_name = (file.filename or "").replace("\\", "/")
    filename = supplied_name.rsplit("/", 1)[-1].strip()

    if not filename:
        raise HTTPException(status_code=400, detail="A filename is required.")

    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")

    try:
        reader = PdfReader(BytesIO(contents))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read as a valid PDF.",
        ) from exc

    full_text = ""
    page_boundaries = []

    for pg_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text is not None:
            # PostgreSQL TEXT fields cannot contain NUL characters.
            text = text.replace("\x00", "")

        if text is None or not text.strip():
            logging.warning(
                "Page %s in %s contains no extractable text. Skipping.",
                pg_no,
                filename,
            )
            continue

        text = text.strip()
        page_boundaries.append((pg_no, len(full_text)))
        full_text += text + "\n"

    if not full_text.strip():
        raise HTTPException(
            status_code=400,
            detail="No extractable text was found in the PDF.",
        )

    chunks = split_text(full_text, page_boundaries, filename)
    embeddings = generate_embeddings(chunks)

    # Create the DB record only after PDF parsing and embedding succeeded.
    try:
        document_id = create_document(filename)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    stored_pdf_path = DOCUMENT_STORAGE_DIR / f"{document_id}.pdf"
    relative_storage_path = stored_pdf_path.relative_to(PROJECT_ROOT).as_posix()

    try:
        DOCUMENT_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        stored_pdf_path.write_bytes(contents)

        store_result = store_chunks(
            chunks,
            embeddings,
            document_id=document_id,
            storage_path=relative_storage_path,
        )
    except Exception:
        try:
            mark_document_failed(document_id)
        except Exception:
            logging.exception(
                "Could not mark document %s as failed.",
                document_id,
            )

        try:
            stored_pdf_path.unlink(missing_ok=True)
        except OSError:
            logging.exception(
                "Could not remove incomplete PDF file for document %s.",
                document_id,
            )

        raise

    return chunks, page_boundaries, store_result


def split_text(
    full_text: str,
    page_boundaries: list[tuple[int, int]],
    source: str,
    chunk_size: int = 500,
    overlap: int = 100,
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []

    page_numbers = [page for page, offset in page_boundaries]
    page_starts = [offset for page, offset in page_boundaries]

    start = 0

    while start < len(full_text):
        end = min(start + chunk_size, len(full_text))
        chunk_text = full_text[start:end]

        start_page_index = bisect_right(page_starts, start) - 1
        end_page_index = bisect_right(page_starts, end - 1) - 1

        chunk_pages = page_numbers[start_page_index : end_page_index + 1]

        chunks.append(
            {
                "text": chunk_text,
                "source": source,
                "page_numbers": chunk_pages,
                "start": start,
                "end": end,
            }
        )
        start += chunk_size - overlap

    return chunks
