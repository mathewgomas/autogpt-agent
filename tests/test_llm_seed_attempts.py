from llm import apply_seed_options


def test_first_attempt_is_greedy_with_the_base_seed(monkeypatch):
    monkeypatch.setenv("SEED", "42")
    monkeypatch.delenv("LLM_SEED", raising=False)
    monkeypatch.delenv("OLLAMA_REPEAT_PENALTY", raising=False)
    assert apply_seed_options({"temperature": 0.15}, attempt=0) == {
        "temperature": 0,
        "seed": 42,
        "extra_body": {"options": {"repeat_penalty": 1.0}},
    }


def test_retries_use_a_different_seed_and_keep_the_requested_temperature(monkeypatch):
    monkeypatch.setenv("SEED", "42")
    monkeypatch.delenv("LLM_SEED", raising=False)
    monkeypatch.delenv("OLLAMA_REPEAT_PENALTY", raising=False)
    first = apply_seed_options({"temperature": 0.35}, attempt=1)
    second = apply_seed_options({"temperature": 0.35}, attempt=2)
    assert first == {
        "temperature": 0.35,
        "seed": 43,
        "extra_body": {"options": {"repeat_penalty": 1.0}},
    }
    assert second == {
        "temperature": 0.35,
        "seed": 44,
        "extra_body": {"options": {"repeat_penalty": 1.0}},
    }


def test_retry_sequence_is_reproducible(monkeypatch):
    monkeypatch.setenv("SEED", "7")
    monkeypatch.delenv("LLM_SEED", raising=False)
    monkeypatch.delenv("OLLAMA_REPEAT_PENALTY", raising=False)
    assert apply_seed_options({"temperature": 0.35}, attempt=3) == apply_seed_options(
        {"temperature": 0.35}, attempt=3
    )


def test_without_a_seed_the_attempt_is_ignored(monkeypatch):
    monkeypatch.delenv("SEED", raising=False)
    monkeypatch.delenv("LLM_SEED", raising=False)
    monkeypatch.delenv("OLLAMA_REPEAT_PENALTY", raising=False)
    original = {"temperature": 0.35, "max_tokens": 512}
    assert apply_seed_options(original, attempt=2) == {
        "temperature": 0.35,
        "max_tokens": 512,
        "extra_body": {"options": {"num_predict": 512, "repeat_penalty": 1.0}},
    }
    assert original == {"temperature": 0.35, "max_tokens": 512}
