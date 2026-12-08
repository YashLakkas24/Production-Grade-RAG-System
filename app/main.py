from fastapi import FastAPI
from pydantic import BaseModel

from app.admin import router as admin_router
from app.generation import generate_answer
from app.retrieval import retrieve_chunks

app = FastAPI()
app.include_router(admin_router)


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
async def ask_question(request: AskRequest):
    relevant_chunks = retrieve_chunks(request.question)
    answer = generate_answer(request.question, relevant_chunks)
    return {"answer": answer, "resources": relevant_chunks}
