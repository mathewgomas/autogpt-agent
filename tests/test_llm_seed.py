from llm import apply_seed_options


def test_apply_seed_options_uses_seed_and_zero_temperature(monkeypatch):
    monkeypatch.setenv("SEED", "42")
    monkeypatch.setenv("LLM_SEED", "99")

    original = {"temperature": 0.35, "max_tokens": 2048}
    result = apply_seed_options(original)

    assert result == {
        "temperature": 0,
        "max_tokens": 2048,
        "seed": 42,
    }
    assert original == {"temperature": 0.35, "max_tokens": 2048}


def test_apply_seed_options_falls_back_to_llm_seed(monkeypatch):
    monkeypatch.delenv("SEED", raising=False)
    monkeypatch.setenv("LLM_SEED", "7")

    result = apply_seed_options({"temperature": 0.15})

    assert result == {"temperature": 0, "seed": 7}


def test_apply_seed_options_preserves_request_without_seed(monkeypatch):
    monkeypatch.delenv("SEED", raising=False)
    monkeypatch.delenv("LLM_SEED", raising=False)

    original = {"temperature": 0.35, "max_tokens": 512}

    assert apply_seed_options(original) == original
    assert original == {"temperature": 0.35, "max_tokens": 512}
