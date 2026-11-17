import ast
import copy
import json
from types import SimpleNamespace

import pytest

import agent
from agent import failure_names, qualify_excerpt_names
from tools.excerpts import build_excerpt

HEAD = "import os\nfrom collections import deque\n\n\n"
FILLER = "".join(f"def filler_{i:02d}(x):\n    return x + {i}\n\n\n" for i in range(60))
TARGET = '''class Target:
    def __init__(self):
        self.items = deque()

    def allow(self, now):
        while self.items and (now - self.items[0]) > 10:
            self.items.popleft()
        self.items.append(now)
        return True

    def other(self):
        return None
'''
BIG = HEAD + FILLER + TARGET + "\n\ndef tail():\n    return 1\n"


def test_small_source_is_returned_unchanged():
    src = "def f():\n    return 1\n"
    assert build_excerpt(src, ["f"], budget=2000) == src


def test_large_source_keeps_the_wanted_method_whole_and_stays_parseable():
    out = build_excerpt(BIG, ["allow"], budget=600)
    assert len(BIG) > 600
    assert len(out) <= 600
    for expected in ("import os", "class Target:", "self.items = deque()",
                     "def allow(self, now):", "self.items.popleft()", "return True",
                     "lines omitted"):
        assert expected in out, expected
    ast.parse(out)


def test_oversized_wanted_function_is_kept_whole_even_beyond_the_budget():
    src = "def big():\n" + "    x += 1\n" * 50 + "\n\ndef other():\n    return 1\n"
    out = build_excerpt(src, ["big"], budget=100)
    assert out.count("x += 1") == 50
    ast.parse(out)


def test_unparseable_source_falls_back_to_a_head_cut():
    src = "def broken(:\n" + "x\n" * 500
    assert build_excerpt(src, ["broken"], budget=100) == src[:100]


def test_qualified_name_selects_the_right_method():
    pad = "# " + "p" * 250
    src = (
        "class Reader:\n"
        "    def load(self):\n"
        f"        {pad}\n"
        '        return "r"\n'
        "\n\n"
        "class Writer:\n"
        "    def load(self):\n"
        f"        {pad}\n"
        '        return "w"\n'
    )
    out = build_excerpt(src, ["Writer.load"], budget=450)
    assert 'return "w"' in out and 'return "r"' not in out
    assert len(out) <= 450
    ast.parse(out)


def test_failure_names_lists_assertion_calls_then_constructors():
    failure = (
        "        limiter = SlidingWindowLimiter(1, 10)\n"
        ">       assert limiter.allow(10)\n"
        "E       assert False\n"
    )
    assert failure_names(failure) == ["allow", "SlidingWindowLimiter"]


# --- runtime: the bootstrap prompt must show the failing method of a large file ---

GOAL = (
    "Fix the boundary bug in app/rate_limiter.py so the failing test passes. "
    "Leave the test files unchanged."
)

LIMITER = '''class SlidingWindowLimiter:
    def __init__(self, max_requests, window_seconds):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, now):
        while self.timestamps and (now - self.timestamps[0]) > self.window_seconds:
            self.timestamps.popleft()
        if len(self.timestamps) >= self.max_requests:
            return False
        self.timestamps.append(now)
        return True
'''

RUNTIME_FILLER = "".join(f"def filler_{i:02d}(x):\n    return x + {i}\n\n\n" for i in range(80))

RUNTIME_TESTS = '''from app.rate_limiter import SlidingWindowLimiter


def test_timestamp_expires_at_exact_window_boundary():
    limiter = SlidingWindowLimiter(max_requests=1, window_seconds=10)
    assert limiter.allow(0)
    assert not limiter.allow(5)
    assert limiter.allow(10)
'''


class StopAgent(Exception):
    pass


class RecordingClient:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        raise StopAgent


def test_bootstrap_prompt_contains_the_failing_method_of_a_large_file(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "app" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "tests" / "__init__.py").write_text("", encoding="utf-8")
    source = "from collections import deque\n\n\n" + RUNTIME_FILLER + LIMITER
    assert len(source) > 2000
    (workspace / "app" / "rate_limiter.py").write_text(source, encoding="utf-8")
    (workspace / "tests" / "test_rate_limiter.py").write_text(RUNTIME_TESTS, encoding="utf-8")

    client = RecordingClient()
    answers = iter([GOAL, str(workspace)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)

    with pytest.raises(StopAgent):
        agent.run_coding_agent()

    payload = "\n".join(str(m.get("content", "")) for m in client.calls[0]["messages"])
    section = payload.split("IMPLEMENTATION FILES")[1].split("READ-ONLY TEST EVIDENCE")[0]
    assert "self.timestamps.popleft()" in section, section
    assert "lines omitted" in section


def test_excerpt_names_qualify_ambiguous_method_from_failure_receiver():
    source = """class Reader:
    def load(self):
        return "reader"

class Writer:
    def load(self):
        return "writer"
"""
    failure = (
        "        reader = Reader()\n"
        "        writer = Writer()\n"
        ">       assert writer.load() == 'expected'\n"
    )
    names = failure_names(failure)

    assert "load" in names
    assert qualify_excerpt_names(failure, names, source) == [
        "Writer.load", "Reader", "Writer"
    ]
