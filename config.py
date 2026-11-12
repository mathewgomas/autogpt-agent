import os

LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://localhost:11434/v1"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5-coder:1.5b"
)

LLM_API_KEY = os.getenv(
    "LLM_API_KEY",
    "ollama"
)

GITHUB_TOKEN = os.getenv(
    "GITHUB_TOKEN",
    ""
)
