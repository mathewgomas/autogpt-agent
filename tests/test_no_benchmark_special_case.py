from pathlib import Path


def test_forced_rewrite_has_no_benchmark_specific_target():
    src = Path("agent.py").read_text(encoding="utf-8")
    assert 'def allow(' not in src
    assert 'fn = "allow"' not in src
