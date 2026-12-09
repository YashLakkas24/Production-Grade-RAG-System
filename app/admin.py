import logging
import os
import secrets

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile

from app.ingestion import PROJECT_ROOT, extract_text
from app.vector_store import delete_document, list_documents

load_dotenv(override=True)


def require_admin(x_api_key: str | None = Header(default=None)):
    admin_key = os.getenv("ADMIN_API_KEY")

    if not admin_key:
        raise HTTPException(status_code=503, detail="Admin access not conffigured.")

    if not x_api_key or not secrets.compare_digest(
        x_api_key.encode(), admin_key.encode()
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


@router.post("/documents")
async def upload_document(files: list[UploadFile] = File(...)):
    results = []

    for file in files:
        try:
            chunks, _, store_result = await extract_text(file)
            results.append(
                {
                    "filename": file.filename,
                    "status": "success",
                    "chunks": len(chunks),
                    **store_result,
                }
            )
        except HTTPException as exc:
            results.append(
                {
                    "filename": file.filename,
                    "status": "failed",
                    "error": exc.detail,
                }
            )

        except Exception:
            logging.exception("Failed to process %s", file.filename)

            results.append(
                {
                    "filename": file.filename,
                    "status": "failed",
                    "error": "An unexpected error occurred.",
                }
            )

        finally:
            await file.close()

    successful = sum(r["status"] == "success" for r in results)

    return {
        "total": len(results),
        "successful": successful,
        "failed": len(results) - successful,
        "results": results,
    }


@router.get("/documents")
def get_documents():
    return list_documents()


@router.delete("/documents/{document_id}")
def remove_document(document_id: int):
    try:
        storage_path = delete_document(document_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if storage_path:
        try:
            (PROJECT_ROOT / storage_path).unlink(missing_ok=True)
        except OSError:
            logging.exception("Could  delete stored PDF for document %s.", document_id)

    return {"deleted": document_id}
