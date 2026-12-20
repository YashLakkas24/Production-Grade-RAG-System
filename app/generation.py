import os

from dotenv import load_dotenv
from openai import OpenAI
from app.config import GENERATION_MODEL, GENERATION_TEMPERATURE
from app.prompts import SYSTEM_PROMPT, PROMPT_VERSION

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def generate_answer(question: str, relevant_chunks: list[dict]) -> str:
    if not relevant_chunks:
        return (
            "I could not find sufficient information "
            "in the knowledge base to answer this question."
        )

    context_parts = []
    for index, chunk in enumerate(relevant_chunks, start=1):
        context_parts.append(f"""<SOURCE id="{index}">
        Filename: {chunk['source']}
        Pages: {chunk['page_numbers']}
        <DOCUMENT_DATA>
        {chunk['text']
        }</DOCUMENT_DATA>
        </SOURCE>""")

    context = "\n\n".join(context_parts)

    user_prompt = f"""
        Retrieved knowledge base context:

        {context}

        Question:
        {question}

        Answer using the system instructions.
    """

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        temperature=GENERATION_TEMPERATURE,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    return response.choices[0].message.content
