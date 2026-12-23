from fastapi import FastAPI
from pydantic import BaseModel
from app.config import ENABLE_FORWARD_NEIGHBOR_EXPANSION
from app.admin import router as admin_router
from app.generation import generate_answer
from app.retrieval import retrieve_chunks_with_symmetric_neighbors, retrieve_chunks
from app.retrieval import (
    retrieve_chunks_with_forward_neighbors,
    retrieve_chunks,
)

app = FastAPI()
app.include_router(admin_router)


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
async def ask_question(request: AskRequest):
    if ENABLE_FORWARD_NEIGHBOR_EXPANSION:
        relevant_chunks = retrieve_chunks_with_forward_neighbors(
            request.question,
            k=3,
        )
    else:
        relevant_chunks = retrieve_chunks(
            request.question,
            k=3,
        )

    answer = generate_answer(request.question, relevant_chunks)

    return {
        "answer": answer,
        "sources": relevant_chunks,
    }
