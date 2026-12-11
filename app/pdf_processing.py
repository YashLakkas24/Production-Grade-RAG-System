import logging
from io import BytesIO

from pypdf import PdfReader


def extract_pdf_text(
    pdf_bytes: bytes,
    filename: str,
) -> tuple[str, list[tuple[int, int]], int]:
    """
    Extract text from a PDF using the same cleaning process
    used by the ingestion pipeline.

    Returns:
        full_text: Complete cleaned text.
        page_boundaries: Page numbers and their text offsets.
        page_count: Total number of PDF pages.
    """

    reader = PdfReader(BytesIO(pdf_bytes))
    page_count = len(reader.pages)

    full_text = ""
    page_boundaries = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text is not None:
            text = text.replace("\x00", "")

        if text is None or not text.strip():
            logging.warning(
                "Page %s in %s contains no extractable text. Skipping.",
                page_number,
                filename,
            )
            continue

        text = text.strip()

        page_boundaries.append((page_number, len(full_text)))

        full_text += text + "\n"

    return full_text, page_boundaries, page_count
