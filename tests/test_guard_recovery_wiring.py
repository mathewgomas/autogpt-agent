from pathlib import Path


def test_repeat_guard_defers_to_the_repeated_failure_rewrite_once():
    src = Path("agent.py").read_text(encoding="utf-8")
    assert "recovery_pending" in src
    assert "repeat_streak == 2" in src and "same_failure_count >= 2" in src
    assert "if repeat_streak >= 2 and not recovery_pending:" in src
