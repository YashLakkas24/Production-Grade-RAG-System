
import os

GENERATION_MODEL = os.getenv(
    "GENERATION_MODEL",
    "gpt-4o-mini"
)

GENERATION_TEMPERATURE = float(
    os.getenv("GENERATION_TEMPERATURE", "0.1")
)
