import os

LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://localhost:11434/v1"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5:0.5b"
)

LLM_API_KEY = os.getenv(
    "LLM_API_KEY",
    "ollama"
)

GITHUB_TOKEN = os.getenv(
    "GITHUB_TOKEN",
    ""
)

# Hardware-tiered model routing (CPU-optimized WSL2 profile)
FAST_MODEL = os.getenv("FAST_MODEL", "qwen2.5:0.5b")
CODER_MODEL = os.getenv("CODER_MODEL", os.getenv("LLM_MODEL", "qwen2.5-coder:1.5b"))
REVIEW_MODEL = os.getenv("REVIEW_MODEL", "qwen2.5-coder:7b")
ENABLE_DEEP_REVIEW = os.getenv("ENABLE_DEEP_REVIEW", "0").lower() in ("1", "true", "yes")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "180"))
