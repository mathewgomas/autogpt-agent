from types import SimpleNamespace
import pytest

from benchmarks.preflight import check_model
from benchmarks.report import summarize_benchmark
from benchmarks.runner import OUTCOME_FAIL, OUTCOME_PROVIDER_ERROR, classify_outcome
from providers.zai import (
    ZAI_DEFAULT_BASE_URL,
    EpisodeTracker,
    call_glm_turn,
    prepare_chat_kwargs,
    resolve_provider_config,
)


def test_resolve_provider_config_routes_glm_to_zai(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-secret-key")
    cfg = resolve_provider_config("glm-4.7-flash")
    assert cfg["provider"] == "z.ai"
    assert cfg["endpoint"] == ZAI_DEFAULT_BASE_URL
    assert cfg["api_key"] == "test-secret-key"

    local_cfg = resolve_provider_config("qwen2.5-coder:3b")
    assert local_cfg["provider"] == "ollama"


def test_prepare_chat_kwargs_strips_ollama_options_for_zai(monkeypatch):
    monkeypatch.delenv("ZAI_ENABLE_THINKING", raising=False)
    raw = {
        "model": "glm-4.7-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 512,
        "extra_body": {"options": {"num_ctx": 8192}},
    }
    prepared = prepare_chat_kwargs(raw, provider="z.ai")
    assert "options" not in prepared["extra_body"]
    assert prepared["extra_body"] == {"thinking": {"type": "disabled"}}
    assert prepared["max_tokens"] >= 2048


def test_episode_tracker_and_call_glm_turn_capture_usage_and_errors(tmp_path):
    tracker = EpisodeTracker(provider="z.ai", model="glm-4.7-flash", endpoint=ZAI_DEFAULT_BASE_URL)
    fake_resp = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=165)
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: fake_resp))
    )
    turn = call_glm_turn(fake_client, {"model": "glm-4.7-flash", "messages": []}, tracker=tracker)
    assert turn.total_tokens == 165
    assert turn.provider_error is None

    def _boom(**kw):
        raise RuntimeError("429 Too Many Requests")

    failing_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_boom))
    )
    with pytest.raises(RuntimeError):
        call_glm_turn(failing_client, {"model": "glm-4.7-flash", "messages": []}, tracker=tracker)

    out_file = tmp_path / "telemetry.json"
    tracker.save(out_file)
    meta = tracker.to_metadata()
    assert meta["calls"] == 2
    assert meta["total_tokens"] == 165
    assert "429 Too Many Requests" in meta["provider_error"]


def test_provider_error_outcome_excluded_from_valid_pass_rate(monkeypatch):
    assert (
        classify_outcome(
            preflight_ok=True,
            baseline_ok=True,
            timed_out=False,
            agent_returncode=1,
            post_test_passed=False,
            provider_error="AuthenticationError: 401",
        )
        == OUTCOME_PROVIDER_ERROR
    )
    assert (
        classify_outcome(
            preflight_ok=True,
            baseline_ok=True,
            timed_out=False,
            agent_returncode=0,
            post_test_passed=False,
            provider_error=None,
        )
        == OUTCOME_FAIL
    )

    summary = summarize_benchmark(
        "stateful",
        [
            {"model": "glm-4.7-flash", "outcome": "PASS", "trajectory_hash": "aaa"},
            {"model": "glm-4.7-flash", "outcome": "PROVIDER_ERROR", "trajectory_hash": "bbb"},
        ],
        model="glm-4.7-flash",
    )
    assert summary["valid_runs"] == 1
    assert summary["invalid_runs"] == 1
    assert summary["pass_rate"] == 100.0


def test_preflight_check_model_zai_requires_api_key(monkeypatch):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    bad = check_model("glm-4.7-flash")
    assert bad["ok"] is False
    assert bad["cause"] == "missing_zai_api_key"

    monkeypatch.setenv("ZAI_API_KEY", "valid-key")
    good = check_model("glm-4.7-flash")
    assert good["ok"] is True


def test_model_env_overrides_coder_model_and_report_filters_by_provider(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "secret-123")
    monkeypatch.setenv("MODEL", "glm-4.7-flash")
    cfg = resolve_provider_config(None)
    assert cfg["provider"] == "z.ai"
    assert cfg["model"] == "glm-4.7-flash"

    recs = [
        {"model": "glm-4.7-flash", "provider": "ollama", "outcome": "PASS", "trajectory_hash": "old"},
        {"model": "glm-4.7-flash", "provider": "z.ai", "outcome": "FAIL", "trajectory_hash": "new"},
    ]
    zai_only = summarize_benchmark("multifile_2", recs, model="glm-4.7-flash", provider="z.ai")
    assert zai_only["valid_runs"] == 1
    assert zai_only["passes"] == 0


def test_call_glm_turn_retries_429_before_recording_success(monkeypatch):
    monkeypatch.setenv("ZAI_MAX_RETRIES", "2")
    monkeypatch.setenv("ZAI_BACKOFF_S", "0.01")
    monkeypatch.setenv("ZAI_TURN_DELAY_S", "0")
    tracker = EpisodeTracker(provider="z.ai", model="glm-4.7-flash", endpoint=ZAI_DEFAULT_BASE_URL)
    state = {"n": 0}

    def _flaky(**kw):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("RateLimitError: Error code: 429 - temporarily overloaded")
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20, total_tokens=70)
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_flaky)))
    turn = call_glm_turn(client, {"model": "glm-4.7-flash", "messages": []}, tracker=tracker)
    assert turn.attempts == 2
    assert turn.provider_error is None
    assert tracker.provider_error is None
    assert tracker.attempts_total == 2
