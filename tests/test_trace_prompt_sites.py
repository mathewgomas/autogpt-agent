import ast
from pathlib import Path


def test_every_function_prompt_call_site_passes_a_trace():
    tree = ast.parse(Path("agent.py").read_text(encoding="utf-8"))
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "build_function_prompt"
    ]
    assert len(calls) >= 3
    missing = [c.lineno for c in calls if not any(k.arg == "trace" for k in c.keywords)]
    assert not missing, f"build_function_prompt calls without trace= at lines {missing}"
