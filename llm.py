import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

from config import CODER_MODEL, FAST_MODEL, LLM_API_KEY, LLM_BASE_URL, REVIEW_MODEL


def apply_seed_options(kwargs: Dict[str, Any], attempt: int = 0) -> Dict[str, Any]:
    """Return request kwargs with optional deterministic seed and Ollama token-cap settings applied.

    Attempt 0 is fully greedy (temperature 0). Retries use seed + attempt and keep the
    caller's temperature, so a rejected answer is not reproduced verbatim while the
    whole run stays reproducible for a given SEED.
    """
    result = dict(kwargs)
    extra_body = dict(result.get("extra_body") or {})
    options = dict(extra_body.get("options") or {})
    max_tok = result.get("max_tokens")
    if max_tok is not None and "num_predict" not in options:
        options["num_predict"] = int(max_tok)
    options.setdefault("repeat_penalty", float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.08")))
    extra_body["options"] = options
    result["extra_body"] = extra_body

    seed_val = os.getenv("SEED") or os.getenv("LLM_SEED")
    if seed_val is not None and seed_val != "":
        retry = max(0, int(attempt))
        if retry == 0:
            result["temperature"] = 0
        result["seed"] = int(seed_val) + retry
    return result


def _build_client(timeout: float) -> OpenAI:
    return OpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        timeout=timeout,
        max_retries=0,
    )


def chat_completion(
    model: str,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 512,
    temperature: float = 0.15,
    timeout: float = 120.0,
) -> Any:
    client = _build_client(timeout)
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "frequency_penalty": 0.2,
        "extra_body": {
            "options": {
                "num_ctx": 8192
            }
        },
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    kwargs = apply_seed_options(kwargs)
    return client.chat.completions.create(**kwargs)


def planner_llm(
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 384,
) -> Any:
    """Fast 0.5B model for repository traversal, tool selection, and task decomposition."""
    return chat_completion(
        FAST_MODEL,
        messages,
        tools=tools,
        max_tokens=max_tokens,
        temperature=0.1,
        timeout=float(os.getenv("FAST_TIMEOUT", "60.0")),
    )


def coder_llm(
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 256,
    temperature: float = 0.15,
) -> Any:
    """1.5B/3B coder model for debugging, AST function rewrites, and patch generation."""
    return chat_completion(
        CODER_MODEL,
        messages,
        tools=tools,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=float(os.getenv("LLM_TIMEOUT", "180.0")),
    )


def review_llm(
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int = 512,
) -> Any:
    """7B deep review model reserved strictly for final post-test diff review."""
    return chat_completion(
        REVIEW_MODEL,
        messages,
        tools=None,
        max_tokens=max_tokens,
        temperature=0.1,
        timeout=float(os.getenv("REVIEW_TIMEOUT", "900.0")),
    )
