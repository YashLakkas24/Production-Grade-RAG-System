import os
from dotenv import load_dotenv

load_dotenv(override=True)

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gpt-4o-mini")

GENERATION_TEMPERATURE = float(os.getenv("GENERATION_TEMPERATURE", "0.1"))

ENABLE_FORWARD_NEIGHBOR_EXPANSION = os.getenv(
    "ENABLE_FORWARD_NEIGHBOR_EXPANSION", "false"
).lower() in {"true", "1", "yes", "on"}
