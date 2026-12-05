"""Z.AI OpenAI-compatible provider wrapper and episode telemetry tracker."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ZAI_DEFAULT_BASE_URL = "https://api.z.ai/api/paas/v4/"


def is_zai_model(model: Optional[str]) -> bool:
    """Return True if `model` targets Z.AI's GLM API."""
    m = (model or "").strip().lower()
    return m.startswith("glm-") or os.getenv("LLM_PROVIDER", "").strip().lower() in ("z.ai", "zai")


def resolve_provider_config(
    model: Optional[str],
    *,
    default_base_url: str = "http://127.0.0.1:11434/v1",
    default_api_key: str = "ollama",
) -> Dict[str, str]:
    """Resolve provider name, endpoint base_url, and API key for `model`."""
    resolved_model = (model or os.getenv("MODEL") or os.getenv("CODER_MODEL") or "qwen2.5-coder:3b").strip()
    if is_zai_model(resolved_model):
        endpoint = (os.getenv("ZAI_BASE_URL") or ZAI_DEFAULT_BASE_URL).strip()
        api_key = (os.getenv("ZAI_API_KEY") or "").strip()
        return {
            "provider": "z.ai",
            "model": resolved_model,
            "endpoint": endpoint,
            "api_key": api_key,
        }
    ollama_endpoint = (
        os.getenv("OLLAMA_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or default_base_url
    ).strip()
    return {
        "provider": "ollama",
        "model": resolved_model,
        "endpoint": ollama_endpoint,
        "api_key": default_api_key,
    }


def prepare_chat_kwargs(
    req_kwargs: Dict[str, Any],
    *,
    provider: str,
) -> Dict[str, Any]:
    """Sanitize chat.completions.create kwargs for Z.AI vs. local Ollama."""
    cleaned = dict(req_kwargs)
    if provider == "z.ai":
        cleaned.pop("extra_body", None)
        if os.getenv("ZAI_ENABLE_THINKING", "0").strip() != "1":
            cleaned["extra_body"] = {"thinking": {"type": "disabled"}}
        cleaned["max_tokens"] = max(int(cleaned.get("max_tokens", 1024)), 2048)
    return cleaned


@dataclass
class TurnResult:
    """Normalized single-turn LLM completion result + usage telemetry."""

    response: Optional[Any] = None
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    attempts: int = 1
    provider_error: Optional[str] = None


@dataclass
class EpisodeTracker:
    """Accumulates per-episode provider calls, latency, tokens, and fatal provider errors."""

    provider: str
    model: str
    endpoint: str
    calls: int = 0
    attempts_total: int = 0
    latency_ms_total: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    total_tokens: int = 0
    provider_error: Optional[str] = None
    turns: List[Dict[str, Any]] = field(default_factory=list)

    def record_turn(self, turn: TurnResult) -> None:
        self.calls += 1
        self.attempts_total += max(1, int(turn.attempts))
        self.latency_ms_total += max(0, int(turn.latency_ms))
        self.prompt_tokens_total += max(0, int(turn.prompt_tokens))
        self.completion_tokens_total += max(0, int(turn.completion_tokens))
        self.total_tokens += max(0, int(turn.total_tokens))
        if turn.provider_error:
            self.provider_error = turn.provider_error
        self.turns.append(
            {
                "latency_ms": turn.latency_ms,
                "prompt_tokens": turn.prompt_tokens,
                "completion_tokens": turn.completion_tokens,
                "total_tokens": turn.total_tokens,
                "attempts": turn.attempts,
                "provider_error": turn.provider_error,
            }
        )
        self.save()

    def start(self) -> None:
        self.calls_started = getattr(self, "calls_started", 0) + 1
        self.save()

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "endpoint": self.endpoint,
            "calls": self.calls,
            "calls_started": getattr(self, "calls_started", 0),
            "attempts_total": self.attempts_total,
            "latency_ms_total": self.latency_ms_total,
            "prompt_tokens_total": self.prompt_tokens_total,
            "completion_tokens_total": self.completion_tokens_total,
            "total_tokens": self.total_tokens,
            "provider_error": self.provider_error,
        }

    def save(self, path: Optional[str | Path] = None) -> None:
        target = path or os.getenv("AGENT_TELEMETRY_PATH", "").strip()
        if not target:
            return
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(self.to_metadata(), indent=2), encoding="utf-8")
        os.replace(tmp, p)


def _is_retryable_rate_limit(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return (
        "429" in msg
        or "rate limit" in msg
        or "temporarily overloaded" in msg
        or "error code: 500" in msg
        or "internalservererror" in msg
    )


def call_glm_turn(
    client: Any,
    req_kwargs: Dict[str, Any],
    *,
    provider: str = "z.ai",
    tracker: Optional[EpisodeTracker] = None,
) -> TurnResult:
    """Execute one chat completion turn with 429 exponential backoff and telemetry."""
    prepared = prepare_chat_kwargs(req_kwargs, provider=provider)
    max_retries = int(os.getenv("ZAI_MAX_RETRIES", "5")) if provider == "z.ai" else 0
    base_backoff_s = float(os.getenv("ZAI_BACKOFF_S", "3.0"))
    turn_delay_s = float(os.getenv("ZAI_TURN_DELAY_S", "1.5")) if provider == "z.ai" else 0.0

    if turn_delay_s > 0 and tracker is not None and tracker.calls > 0:
        time.sleep(turn_delay_s)

    if tracker is not None:
        tracker.start()
    t0 = time.monotonic()
    attempts = 0
    while True:
        attempts += 1
        try:
            resp = client.chat.completions.create(**prepared)
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
            turn = TurnResult(
                response=resp,
                latency_ms=latency_ms,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                attempts=attempts,
                provider_error=None,
            )
            if tracker is not None:
                tracker.record_turn(turn)
            return turn
        except Exception as exc:
            if attempts <= max_retries and _is_retryable_rate_limit(exc):
                time.sleep(min(60.0, base_backoff_s * (2 ** (attempts - 1))))
                continue
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            err_msg = f"{type(exc).__name__}: {exc}"
            turn = TurnResult(
                response=None,
                latency_ms=latency_ms,
                attempts=attempts,
                provider_error=err_msg,
            )
            if tracker is not None:
                tracker.record_turn(turn)
            raise
